use rad_core::{
    compute_model_fingerprint, MFlashKvConfig, MFlashKvStore, MtpPrefixSnap, SharedMFlashKv,
    StandardLlm, StdPrefixSnap, UbtPrefixSnap,
};
use crate::std_worker::PrefixEntry;
use crate::types::GenJob;

pub(crate) fn open_mflash_for_std(
    model_path: &str,
    engine: &StandardLlm,
    has_ubt: bool,
    has_mtp: bool,
) -> Option<SharedMFlashKv> {
    if std::env::var("RAD_MFLASHKV").map(|v| v == "0").unwrap_or(false) {
        return None;
    }
    let mut cfg = MFlashKvConfig::default();
    if cfg.ssd_dir.is_none() && cfg.ram_budget_bytes == 0 {
        return None;
    }
    if cfg.ssd_dir.is_none() && std::env::var("RAD_MFLASHKV_RAM_MB").is_err() {
        cfg.ram_budget_bytes = 1024 * 1024 * 1024;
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
    MFlashKvStore::open(cfg, fp).ok()
}

pub(crate) fn mflash_store_entry(mf: Option<&SharedMFlashKv>, e: &PrefixEntry) {
    if let Some(store) = mf {
        let _ = store.put_snapshot(e.salt, &e.target, e.ubt.as_ref(), e.mtp.as_ref());
    }
}

pub(crate) fn mflash_try_promote(
    mf: Option<&SharedMFlashKv>,
    sys_snaps: &mut Vec<PrefixEntry>,
    salt: u64,
    prompt_ids: &[i32],
    need_mtp: bool,
    need_ubt: bool,
) {
    let store = match mf {
        Some(s) => s,
        None => return,
    };
    if let Some((target, ubt, mtp)) = store.load_longest_prefix(salt, prompt_ids, need_mtp, need_ubt) {
        let entry = PrefixEntry { salt, target, mtp, ubt };
        if let Some(pos) = sys_snaps.iter().position(|e| e.salt == entry.salt && e.target.tokens == entry.target.tokens) {
            sys_snaps[pos] = entry;
            return;
        }
        if sys_snaps.len() >= 4 {
            if let Some((min_i, _)) = sys_snaps.iter().enumerate().min_by_key(|(_, e)| e.target.tokens.len()) {
                sys_snaps[min_i] = entry;
            }
        } else {
            sys_snaps.push(entry);
        }
    }
}

pub(crate) fn mflash_prefetch_pending(
    mf: Option<&SharedMFlashKv>,
    pending: &[GenJob],
    need_mtp: bool,
    need_ubt: bool,
) {
    let store = match mf {
        Some(s) => s,
        None => return,
    };
    if let Some(job) = pending.first() {
        let _ = store.submit_prefetch(job.cache_salt, &job.prompt_ids, need_mtp, need_ubt);
    }
}

pub(crate) fn parse_mflash_cli_flag(args: &[String], idx: &mut usize) -> anyhow::Result<bool> {
    match args[*idx].as_str() {
        "--mflashkv-dir" => {
            *idx += 1;
            let v = args.get(*idx).ok_or_else(|| anyhow::anyhow!("missing --mflashkv-dir value"))?;
            std::env::set_var("RAD_MFLASHKV_DIR", v);
            Ok(true)
        }
        "--mflashkv-ram-mb" => {
            *idx += 1;
            let v = args.get(*idx).ok_or_else(|| anyhow::anyhow!("missing --mflashkv-ram-mb value"))?;
            std::env::set_var("RAD_MFLASHKV_RAM_MB", v);
            Ok(true)
        }
        "--mflashkv-ssd-gb" => {
            *idx += 1;
            let v = args.get(*idx).ok_or_else(|| anyhow::anyhow!("missing --mflashkv-ssd-gb value"))?;
            std::env::set_var("RAD_MFLASHKV_SSD_GB", v);
            Ok(true)
        }
        "--mflashkv-lib" => {
            *idx += 1;
            let v = args.get(*idx).ok_or_else(|| anyhow::anyhow!("missing --mflashkv-lib value"))?;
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
) {
    if let Some(store) = mf {
        let _ = store.put_snapshot(salt, target, ubt, mtp);
    }
}
