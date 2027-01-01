use std::sync::atomic::Ordering;
use std::sync::Arc;
use rad_core::{
    compute_model_fingerprint, MFlashKvConfig, MFlashKvStore, MtpPrefixSnap, QwenMtpDrafter,
    SharedMFlashKv, SnapBundle, StandardLlm, StdPrefixSnap, UBTreeDrafter, UbtPrefixSnap,
};
use crate::metrics::Metrics;
use crate::std_worker::PrefixEntry;
use crate::types::GenJob;
use crate::ui_state::UiTelemetry;

pub(crate) fn open_mflash_for_std(
    model_path: &str,
    engine: &StandardLlm,
    has_ubt: bool,
    has_mtp: bool,
    metrics: &Metrics,
    ui: &UiTelemetry,
) -> Option<SharedMFlashKv> {
    if engine.tt_qwen4.is_some() {
        return None;
    }
    if std::env::var("RAD_MFLASHKV").map(|v| v == "0").unwrap_or(false) {
        return None;
    }
    let cfg = MFlashKvConfig::default();
    if cfg.ssd_dir.is_none() && cfg.ram_budget_bytes == 0 {
        return None;
    }
    let fp = compute_model_fingerprint(
        model_path,
        engine.cfg.n_layer,
        engine.cfg.n_embd,
        engine.cfg.n_head_kv,
        engine.cfg.head_dim,
        engine.kv_tq_bits as u8,
        has_ubt,
        has_mtp,
    );
    let store = MFlashKvStore::open(cfg.clone(), fp).ok()?;
    let st = store.stats();
    mflash_sync_telemetry(Some(&store), metrics, ui);
    let ssd_note = cfg
        .ssd_dir
        .as_ref()
        .map(|p| format!(", ssd={} ({} GB)", p.display(), cfg.ssd_budget_bytes / (1024 * 1024 * 1024)))
        .unwrap_or_default();
    let msg = format!(
        "MFlashKV 4 KiB tiering ready (backend={}, ram={} MB{}, entries={})",
        st.backend,
        cfg.ram_budget_bytes / (1024 * 1024),
        ssd_note,
        st.entries
    );
    eprintln!("{msg}");
    ui.push_log("info", "mflashkv", msg);
    Some(store)
}

pub(crate) fn mflash_sync_telemetry(
    mf: Option<&SharedMFlashKv>,
    metrics: &Metrics,
    ui: &UiTelemetry,
) {
    let Some(store) = mf else {
        return;
    };
    let st = store.stats();
    metrics.mflashkv_hits_total.store(st.hits, Ordering::Relaxed);
    metrics.mflashkv_misses_total.store(st.misses, Ordering::Relaxed);
    metrics.mflashkv_lookahead_hits_total.store(st.lookahead_hits, Ordering::Relaxed);
    metrics.mflashkv_blocks_read_total.store(st.blocks_read, Ordering::Relaxed);
    metrics.mflashkv_blocks_written_total.store(st.blocks_written, Ordering::Relaxed);
    metrics.mflashkv_ram_used_bytes.store(st.ram_used_bytes as u64, Ordering::Relaxed);
    metrics.mflashkv_ssd_used_bytes.store(st.ssd_used_bytes, Ordering::Relaxed);
    metrics.mflashkv_entries.store(st.entries as u64, Ordering::Relaxed);
    ui.set_mflashkv_stats(st);
}

pub(crate) fn mflash_store_entry(
    mf: Option<&SharedMFlashKv>,
    e: &PrefixEntry,
    metrics: &Metrics,
    ui: &UiTelemetry,
) {
    if let Some(store) = mf {
        let _ = store.put_snapshot(e.salt, &e.target, e.ubt.as_ref(), e.mtp.as_ref());
        mflash_sync_telemetry(Some(store), metrics, ui);
    }
}

pub(crate) fn mflash_spill_in_place(
    mf: Option<&SharedMFlashKv>,
    engine: &StandardLlm,
    ubtree: Option<&UBTreeDrafter>,
    _mtp: Option<&QwenMtpDrafter>,
    entry: PrefixEntry,
    metrics: &Metrics,
    ui: &UiTelemetry,
) {
    let Some(store) = mf else {
        return;
    };
    if !entry.target.kv_in_place {
        let bundle = Arc::new(SnapBundle {
            target: entry.target,
            ubt: entry.ubt,
            mtp: entry.mtp,
        });
        let _ = store.put_bundle(entry.salt, bundle);
        mflash_sync_telemetry(Some(store), metrics, ui);
        return;
    }
    let n_tok = entry.target.tokens.len();
    if n_tok < 64 {
        return;
    }
    let spill_max_tok = std::env::var("RAD_MFLASHKV_SPILL_MAX_TOKS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2048);
    if n_tok > spill_max_tok {
        return;
    }
    let mtp_bytes = entry
        .mtp
        .as_ref()
        .map(|m| {
            m.k_bytes.len()
                + m.v_bytes.len()
                + m.qsa_k_raw.len()
                + m.qsa_k_pool.len()
                + m.qsa_k_pool_s.len()
                + 256
        })
        .unwrap_or(0);
    let ubt_bytes = match (&entry.ubt, ubtree) {
        (Some(us), Some(dr)) if us.kv_in_place => dr.estimate_prefix_snapshot_bytes(us.ctx_len),
        (Some(us), _) => {
            us.kv_layers
                .iter()
                .map(|(k, v)| k.len() + v.len() + 32)
                .sum::<usize>()
                + 256
        }
        _ => 0,
    };
    let est_bytes = engine
        .estimate_prefix_snapshot_bytes(n_tok)
        .saturating_add(ubt_bytes)
        .saturating_add(mtp_bytes);
    let max_bytes = store.max_entry_bytes();
    if est_bytes as u64 > max_bytes {
        let need_mb = (est_bytes as u64).div_ceil(1024 * 1024);
        let budget_mb = max_bytes / (1024 * 1024);
        let msg = format!(
            "MFlashKV skipped spilling {n_tok}-tok snapshot (~{need_mb} MB exceeds {budget_mb} MB budget; raise RAD_MFLASHKV_RAM_MB or set --mflashkv-dir)"
        );
        eprintln!("{msg}");
        ui.push_log("warn", "mflashkv", msg);
        return;
    }
    let Ok(mat_target) = engine.materialize_in_place_snapshot(&entry.target) else {
        return;
    };
    let had_ubt = entry.ubt.is_some();
    let mat_ubt: Option<UbtPrefixSnap> = match (entry.ubt, ubtree) {
        (Some(us), Some(dr)) if us.kv_in_place => dr.materialize_in_place_snapshot(&us).ok(),
        (Some(us), _) if !us.kv_in_place => Some(us),
        _ => None,
    };
    if had_ubt && mat_ubt.is_none() {
        return;
    }
    let bundle = Arc::new(SnapBundle {
        target: mat_target,
        ubt: mat_ubt,
        mtp: entry.mtp,
    });
    let _ = store.put_bundle(entry.salt, bundle);
    mflash_sync_telemetry(Some(store), metrics, ui);
}

pub(crate) fn mflash_load_longer(
    mf: Option<&SharedMFlashKv>,
    salt: u64,
    prompt_ids: &[i32],
    min_tokens: usize,
    need_mtp: bool,
    need_ubt: bool,
    metrics: &Metrics,
    ui: &UiTelemetry,
) -> Option<Arc<SnapBundle>> {
    let store = mf?;
    let hit = store.load_longer_bundle(salt, prompt_ids, min_tokens, need_mtp, need_ubt);
    mflash_sync_telemetry(Some(store), metrics, ui);
    hit
}

pub(crate) fn mflash_prefetch_pending(
    mf: Option<&SharedMFlashKv>,
    pending: &[GenJob],
    spec_enabled: bool,
    has_mtp: bool,
    has_ubt: bool,
) {
    let store = match mf {
        Some(s) => s,
        None => return,
    };
    if let Some(job) = pending.first() {
        let can_spec = spec_enabled && !job.json_grammar && job.max_tokens > 1;
        let need_ubt = can_spec && has_ubt;
        let need_mtp = can_spec && !has_ubt && has_mtp;
        let _ = store.submit_prefetch(job.cache_salt, &job.prompt_ids, need_mtp, need_ubt);
    }
}

pub(crate) fn parse_mflash_cli_flag(args: &[String], idx: &mut usize) -> anyhow::Result<bool> {
    match args[*idx].as_str() {
        "--mflashkv-dir" => {
            *idx += 1;
            let v = args
                .get(*idx)
                .ok_or_else(|| anyhow::anyhow!("missing --mflashkv-dir value"))?;
            std::env::set_var("RAD_MFLASHKV_DIR", v);
            Ok(true)
        }
        "--mflashkv-ram-mb" => {
            *idx += 1;
            let v = args
                .get(*idx)
                .ok_or_else(|| anyhow::anyhow!("missing --mflashkv-ram-mb value"))?;
            std::env::set_var("RAD_MFLASHKV_RAM_MB", v);
            Ok(true)
        }
        "--mflashkv-ssd-gb" => {
            *idx += 1;
            let v = args
                .get(*idx)
                .ok_or_else(|| anyhow::anyhow!("missing --mflashkv-ssd-gb value"))?;
            std::env::set_var("RAD_MFLASHKV_SSD_GB", v);
            Ok(true)
        }
        "--mflashkv-lib" => {
            *idx += 1;
            let v = args
                .get(*idx)
                .ok_or_else(|| anyhow::anyhow!("missing --mflashkv-lib value"))?;
            std::env::set_var("RAD_MFLASHKV_LIB", v);
            Ok(true)
        }
        "--no-mflashkv" => {
            std::env::set_var("RAD_MFLASHKV", "0");
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(crate) fn mflash_help_lines() {
    println!("      --mflashkv-dir <PATH>      MFlashKV 4 KiB NVMe SSD KV block cache dir [env: RAD_MFLASHKV_DIR]");
    println!("      --mflashkv-ram-mb <MB>     MFlashKV 4 KiB RAM KV pool budget in MB [default: auto (up to 8192)] [env: RAD_MFLASHKV_RAM_MB]");
    println!("      --mflashkv-ssd-gb <GB>     MFlashKV NVMe block pool budget in GB [default: 16] [env: RAD_MFLASHKV_SSD_GB]");
    println!("      --mflashkv-lib <PATH>      Native MiniMax libmflashkv_cuda.so RDMA library [env: RAD_MFLASHKV_LIB]");
    println!("      --no-mflashkv              Disable MFlashKV 4 KiB KV prefix tiering [env: RAD_MFLASHKV=0]");
}

pub(crate) fn mflash_store_raw(
    mf: Option<&SharedMFlashKv>,
    salt: u64,
    target: &StdPrefixSnap,
    ubt: Option<&UbtPrefixSnap>,
    mtp: Option<&MtpPrefixSnap>,
    metrics: &Metrics,
    ui: &UiTelemetry,
) {
    if let Some(store) = mf {
        let _ = store.put_snapshot(salt, target, ubt, mtp);
        mflash_sync_telemetry(Some(store), metrics, ui);
    }
}
