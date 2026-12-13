use std::sync::atomic::Ordering;
use rad_core::{
    compute_model_fingerprint, MFlashKvConfig, MFlashKvStore, MtpPrefixSnap, QwenMtpDrafter,
    SharedMFlashKv, StandardLlm, StdPrefixSnap, UBTreeDrafter, UbtPrefixSnap,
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
    entry: &PrefixEntry,
    metrics: &Metrics,
    ui: &UiTelemetry,
) {
    let Some(store) = mf else {
        return;
    };
    if !entry.target.kv_in_place {
        let _ = store.put_snapshot(entry.salt, &entry.target, entry.ubt.as_ref(), entry.mtp.as_ref());
        mflash_sync_telemetry(Some(store), metrics, ui);
        return;
    }
    let n_tok = entry.target.tokens.len();
    if n_tok < 64 || n_tok > 32768 {
        return;
    }
    let Ok(mat_target) = engine.materialize_in_place_snapshot(&entry.target) else {
        return;
    };
    let mat_ubt: Option<UbtPrefixSnap> = match (&entry.ubt, ubtree) {
        (Some(us), Some(dr)) if us.kv_in_place => {
            if us.ctx_len <= dr.ctx_len {
                dr.save_prefix_snapshot(us.ctx_len).ok()
            } else {
                None
            }
        }
        (Some(us), _) if !us.kv_in_place => Some(UbtPrefixSnap {
            ctx_len: us.ctx_len,
            kv_in_place: false,
            kv_layers: us.kv_layers.clone(),
        }),
        _ => None,
    };
    if entry.ubt.is_some() && mat_ubt.is_none() {
        return;
    }
    let _ = store.put_snapshot(entry.salt, &mat_target, mat_ubt.as_ref(), entry.mtp.as_ref());
    mflash_sync_telemetry(Some(store), metrics, ui);
}

pub(crate) fn mflash_try_promote(
    mf: Option<&SharedMFlashKv>,
    sys_snaps: &mut Vec<PrefixEntry>,
    salt: u64,
    prompt_ids: &[i32],
    min_tokens: usize,
    need_mtp: bool,
    need_ubt: bool,
    metrics: &Metrics,
    ui: &UiTelemetry,
) {
    let store = match mf {
        Some(s) => s,
        None => return,
    };
    if let Some((target, ubt, mtp)) =
        store.load_longer_prefix(salt, prompt_ids, min_tokens, need_mtp, need_ubt)
    {
        let entry = PrefixEntry {
            salt,
            target,
            mtp,
            ubt,
        };
        if let Some(pos) = sys_snaps
            .iter()
            .position(|e| e.salt == entry.salt && e.target.tokens == entry.target.tokens)
        {
            sys_snaps[pos] = entry;
        } else if sys_snaps.len() >= 4 {
            if let Some((min_i, _)) = sys_snaps
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.target.tokens.len())
            {
                sys_snaps[min_i] = entry;
            }
        } else {
            sys_snaps.push(entry);
        }
    }
    mflash_sync_telemetry(Some(store), metrics, ui);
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
    println!("      --mflashkv-ram-mb <MB>     MFlashKV 4 KiB RAM KV pool budget in MB [default: 1024] [env: RAD_MFLASHKV_RAM_MB]");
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
