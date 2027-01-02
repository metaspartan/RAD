use anyhow::{anyhow, Result};
use rad_hip::{DevBuf, HipEvent, HipStream};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use crate::weights::{dev_alloc, dequant, q4_soa_row_bytes};

enum HostExpertBuf {
    Pinned { ptr: *mut u8, len: usize },
    Heap(Vec<u8>),
}

unsafe impl Send for HostExpertBuf {}
unsafe impl Sync for HostExpertBuf {}

impl HostExpertBuf {
    fn alloc(len: usize, allow_pinned: bool) -> Self {
        if allow_pinned && len > 0 {
            let mut ptr = std::ptr::null_mut();
            let rc = unsafe { rad_hip::hipHostMalloc(&mut ptr, len, 0) };
            if rc == rad_hip::HIP_SUCCESS && !ptr.is_null() {
                return Self::Pinned { ptr: ptr as *mut u8, len };
            }
        }
        Self::Heap(vec![0u8; len])
    }

    fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned { .. })
    }

    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Pinned { ptr, .. } => *ptr as *const u8,
            Self::Heap(v) => v.as_ptr(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Pinned { ptr, len } => unsafe { std::slice::from_raw_parts_mut(*ptr, *len) },
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
            Self::Heap(v) => v.as_slice(),
        }
    }
}

impl Drop for HostExpertBuf {
    fn drop(&mut self) {
        if let Self::Pinned { ptr, .. } = self {
            if !ptr.is_null() {
                unsafe {
                    let _ = rad_hip::hipHostFree(*ptr as *mut core::ffi::c_void);
                }
            }
        }
    }
}

pub fn ssd_stream_enabled() -> bool {
    std::env::var("RAD_SSD_STREAM")
        .ok()
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("auto"))
        .unwrap_or(false)
}

pub fn ssd_stream_disabled() -> bool {
    std::env::var("RAD_SSD_STREAM")
        .ok()
        .map(|v| v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
        .unwrap_or(false)
}

pub fn ssd_cache_mb_env() -> Option<usize> {
    std::env::var("RAD_SSD_CACHE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&mb| mb > 0)
}

pub fn max_vram_mb_env() -> Option<usize> {
    std::env::var("RAD_MAX_VRAM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&mb| mb >= 1024)
}

pub fn is_supported_raw_iq_type(ggml_type: u32) -> bool {
    matches!(ggml_type, 10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 21 | 22 | 23 | 29)
}

pub fn estimate_gguf_moe_bytes(g: &rad_gguf::GgufFile, n_layer: usize, raw_iq_ok: bool) -> (u64, u64) {
    let mut exp_bytes = 0u64;
    let mut dense_bytes = 0u64;
    for (name, t) in &g.tensors {
        if name == "per_layer_token_embd.weight" {
            continue;
        }
        let is_exp = name.ends_with(".ffn_gate_exps.weight")
            || name.ends_with(".ffn_up_exps.weight")
            || name.ends_with(".ffn_down_exps.weight");
        if is_exp {
            if raw_iq_ok && is_supported_raw_iq_type(t.ggml_type) {
                exp_bytes = exp_bytes.saturating_add(t.size);
            } else {
                let n_in = t.dims[0] as usize;
                let n_out = t.dims[1] as usize;
                let n_exp = if t.n_dims >= 3 { t.dims[2] as usize } else { 1 };
                let q4_b = (n_out as u64) * (q4_soa_row_bytes(n_in / 32) as u64) * (n_exp as u64);
                exp_bytes = exp_bytes.saturating_add(q4_b);
            }
        } else {
            let elems: u64 = t.dims[..t.n_dims as usize].iter().product();
            let est = if t.n_dims >= 2 && (t.dims[0] % 32) == 0 && !name.contains("gate_inp") && !name.contains("hc_") && !name.contains("engram_gate") {
                (elems * 9) / 16
            } else {
                elems * 4
            };
            dense_bytes = dense_bytes.saturating_add(est);
        }
    }
    let _ = n_layer;
    (exp_bytes, dense_bytes)
}

pub fn should_auto_ssd_stream(est_exp_bytes: u64, est_dense_bytes: u64) -> bool {
    if ssd_stream_disabled() {
        return false;
    }
    if ssd_stream_enabled() || ssd_cache_mb_env().is_some() {
        return true;
    }
    if est_exp_bytes == 0 {
        return false;
    }
    let cur_dev = rad_hip::get_device().unwrap_or(0);
    let (free_vram, total_vram) = rad_hip::mem_info(cur_dev)
        .map(|(f, t)| (f as u64, t as u64))
        .unwrap_or((16u64 << 30, 16u64 << 30));
    let cap_vram = max_vram_mb_env()
        .map(|mb| (mb as u64) << 20)
        .unwrap_or(total_vram);
    let eff_free = free_vram.min(cap_vram);
    let headroom = (1280u64 << 20).min(eff_free / 5);
    est_exp_bytes.saturating_add(est_dense_bytes).saturating_add(headroom) > eff_free
}

pub fn compute_post_load_vram_budget(vram_before_load: usize) -> usize {
    let cur_dev = rad_hip::get_device().unwrap_or(0);
    let (free_now, total_vram) = rad_hip::mem_info(cur_dev).unwrap_or((4usize << 30, 12usize << 30));
    let used_by_rad = vram_before_load.saturating_sub(free_now);
    let reserve = if cfg!(target_os = "macos") && total_vram <= (18usize << 30) {
        (total_vram / 5).clamp(1536usize << 20, 2560usize << 20)
    } else {
        (total_vram / 10).clamp(768usize << 20, 2048usize << 20)
    };
    let mut avail = free_now.saturating_sub(reserve);
    if let Some(max_mb) = max_vram_mb_env() {
        let cap_bytes = max_mb << 20;
        let max_for_pool = cap_bytes.saturating_sub(used_by_rad).saturating_sub(512usize << 20);
        avail = avail.min(max_for_pool);
    }
    if let Some(user_mb) = ssd_cache_mb_env() {
        let req = user_mb << 20;
        if avail >= (256usize << 20) {
            req.min(avail)
        } else {
            req
        }
    } else {
        avail.clamp(256usize << 20, 12usize << 30)
    }
}

pub fn detect_system_ram_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_s) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_s.parse::<u64>() {
                            return kb * 1024;
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(s) = std::str::from_utf8(&out.stdout) {
                if let Ok(b) = s.trim().parse::<u64>() {
                    if b > 0 {
                        return b;
                    }
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemStatusEx) -> i32;
        }
        let mut st = MemStatusEx {
            dw_length: std::mem::size_of::<MemStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 && st.ull_total_phys > 0 {
            return st.ull_total_phys;
        }
    }
    32u64 * 1024 * 1024 * 1024
}

pub fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            file.read_at(&mut buf[done..], offset + done as u64)?
        };
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            file.seek_read(&mut buf[done..], offset + done as u64)?
        };
        if n == 0 {
            let flen = file.metadata().map(|m| m.len()).unwrap_or(0);
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!("short ssd read (off={} want={} done={} flen={})", offset, buf.len(), done, flen),
            ));
        }
        done += n;
    }
    Ok(())
}

pub struct HostEmbedTable {
    file: File,
    offset: u64,
    ggml_type: u32,
    row_bytes: usize,
    n_embd: usize,
    n_vocab: usize,
    scale: f32,
    stage: Mutex<(Option<HostExpertBuf>, Vec<u8>)>,
}

impl HostEmbedTable {
    pub fn open_gguf(g: &rad_gguf::GgufFile, name: &str, scale: f32) -> Result<Self> {
        let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing gguf tensor {name}"))?;
        let (path, offset, _size, ggml_type) = g
            .tensor_file_loc(name)
            .ok_or_else(|| anyhow!("missing file loc for {name}"))?;
        let n_embd = t.dims[0] as usize;
        let n_vocab = t.dims[1] as usize;
        let (blk_e, blk_b) = rad_gguf::ggml_type_block(ggml_type);
        let row_bytes = (n_embd.div_ceil(blk_e as usize)) * (blk_b as usize);
        let file = File::open(path)?;
        Ok(Self {
            file,
            offset,
            ggml_type,
            row_bytes,
            n_embd,
            n_vocab,
            scale,
            stage: Mutex::new((None, vec![0u8; row_bytes])),
        })
    }

    pub fn lookup_batch_to_dev(&self, s: HipStream, tokens: &[i32], dst: &mut DevBuf) -> Result<()> {
        self.lookup_batch_to_raw_dev(s, tokens, dst.ptr as *mut f32)
    }

    pub fn lookup_batch_to_raw_dev(&self, s: HipStream, tokens: &[i32], dst_f32: *mut f32) -> Result<()> {
        let b = tokens.len();
        let need_bytes = b * self.n_embd * 4;
        if need_bytes == 0 {
            return Ok(());
        }
        let mut guard = self.stage.lock().unwrap();
        let (ref mut stage_opt, ref mut raw) = *guard;
        if raw.len() < self.row_bytes {
            raw.resize(self.row_bytes, 0);
        }
        let need_realloc = stage_opt.as_ref().map(|buf| buf.as_slice().len() < need_bytes).unwrap_or(true);
        if need_realloc {
            *stage_opt = Some(HostExpertBuf::alloc(need_bytes.max(self.n_embd * 4 * 16), true));
        }
        let buf = stage_opt.as_mut().unwrap();
        let host_f32 = unsafe {
            std::slice::from_raw_parts_mut(buf.as_mut_slice().as_mut_ptr() as *mut f32, b * self.n_embd)
        };
        for (ti, &tok) in tokens.iter().enumerate() {
            let tid = (tok.max(0) as usize).min(self.n_vocab.saturating_sub(1));
            let off = self.offset + (tid as u64) * (self.row_bytes as u64);
            read_exact_at(&self.file, off, &mut raw[..self.row_bytes])?;
            let row = dequant::dequant_gguf_to_f32(self.ggml_type, &raw[..self.row_bytes], self.n_embd);
            let out_row = &mut host_f32[ti * self.n_embd..(ti + 1) * self.n_embd];
            if (self.scale - 1.0).abs() > 1e-6 {
                for j in 0..self.n_embd {
                    out_row[j] = row[j] * self.scale;
                }
            } else {
                out_row.copy_from_slice(&row);
            }
        }
        unsafe {
            let rc = rad_hip::hipMemcpyAsync(
                dst_f32 as *mut core::ffi::c_void,
                buf.as_ptr() as *const core::ffi::c_void,
                need_bytes,
                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                s,
            );
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("host embed upload failed rc={rc}");
            }
            let rc_s = rad_hip::hipStreamSynchronize(s);
            if rc_s != rad_hip::HIP_SUCCESS {
                anyhow::bail!("host embed upload sync failed rc={rc_s}");
            }
        }
        Ok(())
    }
}

struct PleCacheInner {
    tick: u64,
    map: HashMap<usize, (u64, usize)>,
    slots: Vec<(usize, Vec<f32>)>,
    free: Vec<usize>,
}

pub struct SsdPleReader {
    file: File,
    table_off: u64,
    table_rows: usize,
    table_ggml_type: u32,
    row_bytes: usize,
    cache: Mutex<PleCacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl SsdPleReader {
    pub fn open(
        path: &Path,
        table_off: u64,
        table_rows: usize,
        table_ggml_type: u32,
        row_bytes: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let file = File::open(path)?;
        let cap = std::env::var("RAD_PLE_CACHE_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 256)
            .unwrap_or(65536);
        let free: Vec<usize> = (0..cap).rev().collect();
        let slots = (0..cap).map(|_| (usize::MAX, vec![0.0f32; head_dim])).collect();
        Ok(Self {
            file,
            table_off,
            table_rows,
            table_ggml_type,
            row_bytes,
            cache: Mutex::new(PleCacheInner {
                tick: 0,
                map: HashMap::with_capacity(cap.min(65536)),
                slots,
                free,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn read_row(&self, row: usize, dst: &mut [f32], decode_fn: fn(u32, &[u8], &mut [f32])) {
        if row >= self.table_rows {
            dst.fill(0.0);
            return;
        }
        {
            let mut g = self.cache.lock().unwrap();
            if let Some(&(_, slot)) = g.map.get(&row) {
                g.tick += 1;
                let t = g.tick;
                if let Some(entry) = g.map.get_mut(&row) {
                    entry.0 = t;
                }
                dst.copy_from_slice(&g.slots[slot].1[..dst.len()]);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut raw = vec![0u8; self.row_bytes];
        let off = self.table_off + (row as u64) * (self.row_bytes as u64);
        if read_exact_at(&self.file, off, &mut raw).is_ok() {
            decode_fn(self.table_ggml_type, &raw, dst);
        } else {
            dst.fill(0.0);
            return;
        }
        let mut g = self.cache.lock().unwrap();
        if g.map.contains_key(&row) {
            return;
        }
        let slot = if let Some(s) = g.free.pop() {
            s
        } else {
            let mut best_k = usize::MAX;
            let mut best_t = u64::MAX;
            let mut best_s = 0usize;
            for (&k, &(t, s)) in g.map.iter() {
                if t < best_t {
                    best_t = t;
                    best_k = k;
                    best_s = s;
                }
            }
            if best_k != usize::MAX {
                g.map.remove(&best_k);
            }
            best_s
        };
        g.tick += 1;
        let t = g.tick;
        g.slots[slot].0 = row;
        g.slots[slot].1[..dst.len()].copy_from_slice(dst);
        g.map.insert(row, (t, slot));
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }
}

#[derive(Clone)]
pub struct SsdTensorDesc {
    pub path: PathBuf,
    pub file: Arc<File>,
    pub offset: u64,
    pub ggml_type: u32,
    pub exp_src_bytes: usize,
    pub n_out: usize,
    pub n_in: usize,
}

struct MoeCacheState {
    tick: u64,
    n_slots: usize,
    map: HashMap<(usize, usize), (u64, usize)>,
    slot_owner: Vec<Option<(usize, usize)>>,
    slot_tick: Vec<u64>,
    slot_hits: Vec<u32>,
    free: Vec<usize>,
}

struct MoeRamCache {
    max_entries: usize,
    tick: u64,
    map: HashMap<(usize, usize), (u64, Arc<HostExpertBuf>)>,
}

struct MoeDmaState {
    dma_stream: HipStream,
    dma_event: HipEvent,
    compute_event: HipEvent,
    in_flight: VecDeque<Arc<HostExpertBuf>>,
}

unsafe impl Send for MoeDmaState {}

impl Drop for MoeDmaState {
    fn drop(&mut self) {
        unsafe {
            if !self.dma_stream.is_null() {
                let _ = rad_hip::hipStreamSynchronize(self.dma_stream);
                let _ = rad_hip::hipStreamDestroy(self.dma_stream);
            }
            if !self.dma_event.is_null() {
                let _ = rad_hip::hipEventDestroy(self.dma_event);
            }
            if !self.compute_event.is_null() {
                let _ = rad_hip::hipEventDestroy(self.compute_event);
            }
        }
    }
}

pub struct SsdMoePool {
    pub pool_gate: DevBuf,
    pub pool_up: DevBuf,
    pub pool_down: DevBuf,
    pub n_slots: usize,
    pub exp_gate_bytes: usize,
    pub exp_up_bytes: usize,
    pub exp_down_bytes: usize,
    pub raw_iq_types: Option<(u32, u32, u32)>,
    pub n_ff_exp: usize,
    pub n_embd: usize,
    state: Mutex<MoeCacheState>,
    ram: Mutex<MoeRamCache>,
    dma: Mutex<MoeDmaState>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl SsdMoePool {
    pub fn new(n_ff_exp: usize, n_embd: usize, budget_bytes: usize) -> Result<Arc<Self>> {
        let nblk_in = n_embd / 32;
        let nblk_ff = n_ff_exp / 32;
        let exp_gu = n_ff_exp * q4_soa_row_bytes(nblk_in);
        let exp_dn = n_embd * q4_soa_row_bytes(nblk_ff);
        let ram_budget = std::env::var("RAD_SSD_RAM_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| mb << 20)
            .unwrap_or_else(|| ((detect_system_ram_bytes() as usize * 38) / 100).min(14usize << 30));
        Self::new_inner(n_ff_exp, n_embd, exp_gu, exp_gu, exp_dn, None, budget_bytes, ram_budget)
    }

    pub fn new_raw_iq(
        n_ff_exp: usize,
        n_embd: usize,
        gate_ty: u32,
        up_ty: u32,
        down_ty: u32,
        budget_bytes: usize,
        ram_budget_bytes: usize,
    ) -> Result<Arc<Self>> {
        let (ge, gb) = rad_gguf::ggml_type_block(gate_ty);
        let (ue, ub) = rad_gguf::ggml_type_block(up_ty);
        let (de, db) = rad_gguf::ggml_type_block(down_ty);
        let exp_g = (n_embd * n_ff_exp / ge as usize) * gb as usize;
        let exp_u = (n_embd * n_ff_exp / ue as usize) * ub as usize;
        let exp_d = (n_ff_exp * n_embd / de as usize) * db as usize;
        Self::new_inner(
            n_ff_exp,
            n_embd,
            exp_g,
            exp_u,
            exp_d,
            Some((gate_ty, up_ty, down_ty)),
            budget_bytes,
            ram_budget_bytes,
        )
    }

    fn new_inner(
        n_ff_exp: usize,
        n_embd: usize,
        exp_gate_bytes: usize,
        exp_up_bytes: usize,
        exp_down_bytes: usize,
        raw_iq_types: Option<(u32, u32, u32)>,
        budget_bytes: usize,
        ram_budget: usize,
    ) -> Result<Arc<Self>> {
        let slot_bytes = exp_gate_bytes + exp_up_bytes + exp_down_bytes;
        let max_slots = (budget_bytes / slot_bytes.max(1)).clamp(16, 16384);
        let ram_max = ram_budget / slot_bytes.max(1);
        let pool_gate = dev_alloc(max_slots * exp_gate_bytes)?;
        let pool_up = dev_alloc(max_slots * exp_up_bytes)?;
        let pool_down = dev_alloc(max_slots * exp_down_bytes)?;
        let mode_str = match raw_iq_types {
            Some((gt, ut, dt)) => format!(
                "native raw {}/{}/{}",
                rad_gguf::ggml_type_name(gt),
                rad_gguf::ggml_type_name(ut),
                rad_gguf::ggml_type_name(dt),
            ),
            None => "Q4_0 SOA".to_string(),
        };
        eprintln!(
            "rad: SSD MoE expert LRU cache [{mode_str}] ({} VRAM slots [{:.1} MB] + {} RAM slots [{:.1} MB], {:.2} MB/expert)",
            max_slots,
            (max_slots * slot_bytes) as f64 / (1024.0 * 1024.0),
            ram_max,
            (ram_max * slot_bytes) as f64 / (1024.0 * 1024.0),
            slot_bytes as f64 / (1024.0 * 1024.0),
        );
        let free: Vec<usize> = (0..max_slots).rev().collect();
        let mut dma_stream: HipStream = std::ptr::null_mut();
        let mut dma_event: HipEvent = std::ptr::null_mut();
        let mut compute_event: HipEvent = std::ptr::null_mut();
        unsafe {
            let _ = rad_hip::hipStreamCreate(&mut dma_stream);
            let _ = rad_hip::hipEventCreateWithFlags(&mut dma_event, 2);
            let _ = rad_hip::hipEventCreateWithFlags(&mut compute_event, 2);
        }
        Ok(Arc::new(Self {
            pool_gate,
            pool_up,
            pool_down,
            n_slots: max_slots,
            exp_gate_bytes,
            exp_up_bytes,
            exp_down_bytes,
            raw_iq_types,
            n_ff_exp,
            n_embd,
            state: Mutex::new(MoeCacheState {
                tick: 0,
                n_slots: max_slots,
                map: HashMap::with_capacity(max_slots),
                slot_owner: vec![None; max_slots],
                slot_tick: vec![0u64; max_slots],
                slot_hits: vec![0u32; max_slots],
                free,
            }),
            ram: Mutex::new(MoeRamCache {
                max_entries: ram_max,
                tick: 0,
                map: HashMap::with_capacity(ram_max.min(8192)),
            }),
            dma: Mutex::new(MoeDmaState {
                dma_stream,
                dma_event,
                compute_event,
                in_flight: VecDeque::with_capacity(128),
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }))
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }

    pub fn ensure_batch(
        &self,
        stream: HipStream,
        layer_idx: usize,
        gate_desc: &SsdTensorDesc,
        up_desc: &SsdTensorDesc,
        down_desc: &SsdTensorDesc,
        exp_ids: &[i32],
        out_slots: &mut [i32],
    ) -> Result<()> {
        let mut unique: Vec<usize> = Vec::with_capacity(exp_ids.len());
        for &eid in exp_ids {
            let e = eid.max(0) as usize;
            if !unique.contains(&e) {
                unique.push(e);
            }
        }
        if unique.len() > self.n_slots {
            anyhow::bail!(
                "SSD MoE cache too small ({} slots) for {} unique active experts; increase --ssd-cache-mb",
                self.n_slots,
                unique.len()
            );
        }
        let mut resolved: HashMap<usize, usize> = HashMap::with_capacity(unique.len());
        let mut misses: Vec<(usize, usize)> = Vec::new();
        {
            let mut st = self.state.lock().unwrap();
            st.tick += 1;
            let now = st.tick;
            if (now & 1023) == 0 {
                for h in &mut st.slot_hits {
                    *h >>= 1;
                }
            }
            let mut pinned_slots: Vec<bool> = vec![false; st.n_slots];
            let mut to_alloc: Vec<usize> = Vec::new();
            for &e in &unique {
                if let Some(entry) = st.map.get_mut(&(layer_idx, e)) {
                    entry.0 = now;
                    let slot = entry.1;
                    st.slot_tick[slot] = now;
                    st.slot_hits[slot] = st.slot_hits[slot].saturating_add(1).min(1024);
                    pinned_slots[slot] = true;
                    resolved.insert(e, slot);
                    self.hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    to_alloc.push(e);
                    self.misses.fetch_add(1, Ordering::Relaxed);
                }
            }
            for e in to_alloc {
                let slot = if let Some(s) = st.free.pop() {
                    s
                } else {
                    let mut vic_slot = usize::MAX;
                    let mut vic_key = (u32::MAX, u64::MAX);
                    for s in 0..st.n_slots {
                        if !pinned_slots[s] {
                            let k = (st.slot_hits[s], st.slot_tick[s]);
                            if k < vic_key {
                                vic_key = k;
                                vic_slot = s;
                            }
                        }
                    }
                    if vic_slot == usize::MAX {
                        anyhow::bail!("no evictable SSD MoE cache slot");
                    }
                    if let Some(old_key) = st.slot_owner[vic_slot].take() {
                        st.map.remove(&old_key);
                    }
                    vic_slot
                };
                pinned_slots[slot] = true;
                st.slot_owner[slot] = Some((layer_idx, e));
                st.slot_tick[slot] = now;
                st.slot_hits[slot] = 1;
                st.map.insert((layer_idx, e), (now, slot));
                resolved.insert(e, slot);
                misses.push((e, slot));
            }
        }
        if !misses.is_empty() {
            let n_miss = misses.len();
            let g_b = self.exp_gate_bytes;
            let u_b = self.exp_up_bytes;
            let d_b = self.exp_down_bytes;
            let slot_b = g_b + u_b + d_b;
            let is_raw = self.raw_iq_types.is_some();
            let n_ff = self.n_ff_exp;
            let n_embd = self.n_embd;
            let mut packed: Vec<Option<Arc<HostExpertBuf>>> = vec![None; n_miss];
            let mut disk_misses: Vec<(usize, usize)> = Vec::new();
            {
                let mut rc = self.ram.lock().unwrap();
                if rc.max_entries > 0 {
                    rc.tick += 1;
                    let t = rc.tick;
                    for (mi, &(e, _)) in misses.iter().enumerate() {
                        if let Some(ent) = rc.map.get_mut(&(layer_idx, e)) {
                            ent.0 = t;
                            packed[mi] = Some(Arc::clone(&ent.1));
                        } else {
                            disk_misses.push((mi, e));
                        }
                    }
                } else {
                    for (mi, &(e, _)) in misses.iter().enumerate() {
                        disk_misses.push((mi, e));
                    }
                }
            }
            if !disk_misses.is_empty() {
                let mut loaded: Vec<(usize, usize, HostExpertBuf)> = disk_misses
                    .iter()
                    .map(|&(mi, e)| (mi, e, HostExpertBuf::alloc(slot_b, true)))
                    .collect();
                let err_slot: Mutex<Option<anyhow::Error>> = Mutex::new(None);
                std::thread::scope(|sc| {
                    for &mut (_, e, ref mut dst_buf) in &mut loaded {
                        let err_ref = &err_slot;
                        sc.spawn(move || {
                            let res = (|| -> Result<()> {
                                let dst = dst_buf.as_mut_slice();
                                if is_raw {
                                    read_exact_at(
                                        &gate_desc.file,
                                        gate_desc.offset + (e as u64) * (gate_desc.exp_src_bytes as u64),
                                        &mut dst[..g_b],
                                    )?;
                                    read_exact_at(
                                        &up_desc.file,
                                        up_desc.offset + (e as u64) * (up_desc.exp_src_bytes as u64),
                                        &mut dst[g_b..g_b + u_b],
                                    )?;
                                    read_exact_at(
                                        &down_desc.file,
                                        down_desc.offset + (e as u64) * (down_desc.exp_src_bytes as u64),
                                        &mut dst[g_b + u_b..],
                                    )?;
                                } else {
                                    let mut raw_g = vec![0u8; gate_desc.exp_src_bytes];
                                    read_exact_at(&gate_desc.file, gate_desc.offset + (e as u64) * (gate_desc.exp_src_bytes as u64), &mut raw_g)?;
                                    let qg = dequant::convert_gguf_to_q4_soa(gate_desc.ggml_type, &raw_g, n_ff, n_embd);
                                    dst[..g_b].copy_from_slice(&qg);

                                    let mut raw_u = vec![0u8; up_desc.exp_src_bytes];
                                    read_exact_at(&up_desc.file, up_desc.offset + (e as u64) * (up_desc.exp_src_bytes as u64), &mut raw_u)?;
                                    let qu = dequant::convert_gguf_to_q4_soa(up_desc.ggml_type, &raw_u, n_ff, n_embd);
                                    dst[g_b..g_b + u_b].copy_from_slice(&qu);

                                    let mut raw_d = vec![0u8; down_desc.exp_src_bytes];
                                    read_exact_at(&down_desc.file, down_desc.offset + (e as u64) * (down_desc.exp_src_bytes as u64), &mut raw_d)?;
                                    let qd = dequant::convert_gguf_to_q4_soa(down_desc.ggml_type, &raw_d, n_embd, n_ff);
                                    dst[g_b + u_b..].copy_from_slice(&qd);
                                }
                                Ok(())
                            })();
                            if let Err(err) = res {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(err);
                                }
                            }
                        });
                    }
                });
                if let Some(err) = err_slot.into_inner().unwrap() {
                    return Err(err);
                }
                let mut rc = self.ram.lock().unwrap();
                for (mi, e, buf) in loaded {
                    let arc = Arc::new(buf);
                    if rc.max_entries > 0 {
                        rc.tick += 1;
                        let t = rc.tick;
                        if rc.map.len() >= rc.max_entries && !rc.map.contains_key(&(layer_idx, e)) {
                            if let Some((&ev_k, _)) = rc.map.iter().min_by_key(|(_, (tk, _))| *tk) {
                                rc.map.remove(&ev_k);
                            }
                        }
                        rc.map.insert((layer_idx, e), (t, Arc::clone(&arc)));
                    }
                    packed[mi] = Some(arc);
                }
            }
            let mut dma = self.dma.lock().unwrap();
            let all_pinned = packed.iter().all(|p| p.as_ref().map(|b| b.is_pinned()).unwrap_or(false));
            let use_async_dma = all_pinned
                && !dma.dma_stream.is_null()
                && !dma.dma_event.is_null()
                && !dma.compute_event.is_null();
            let copy_stream = if use_async_dma {
                unsafe {
                    let _ = rad_hip::hipEventRecord(dma.compute_event, stream);
                    let _ = rad_hip::hipStreamWaitEvent(dma.dma_stream, dma.compute_event, 0);
                }
                dma.dma_stream
            } else {
                stream
            };
            for (mi, &(_, slot)) in misses.iter().enumerate() {
                let buf = packed[mi].as_ref().unwrap();
                let slice = buf.as_slice();
                unsafe {
                    let dst_g = (self.pool_gate.ptr as *mut u8).add(slot * g_b);
                    let dst_u = (self.pool_up.ptr as *mut u8).add(slot * u_b);
                    let dst_d = (self.pool_down.ptr as *mut u8).add(slot * d_b);
                    let rc1 = rad_hip::hipMemcpyAsync(dst_g as *mut core::ffi::c_void, slice.as_ptr() as *const core::ffi::c_void, g_b, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, copy_stream);
                    let rc2 = rad_hip::hipMemcpyAsync(dst_u as *mut core::ffi::c_void, slice[g_b..].as_ptr() as *const core::ffi::c_void, u_b, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, copy_stream);
                    let rc3 = rad_hip::hipMemcpyAsync(dst_d as *mut core::ffi::c_void, slice[g_b + u_b..].as_ptr() as *const core::ffi::c_void, d_b, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, copy_stream);
                    if rc1 != rad_hip::HIP_SUCCESS || rc2 != rad_hip::HIP_SUCCESS || rc3 != rad_hip::HIP_SUCCESS {
                        anyhow::bail!("SSD MoE H2D upload failed rc={rc1}/{rc2}/{rc3}");
                    }
                }
            }
            if use_async_dma {
                unsafe {
                    let rc_rec = rad_hip::hipEventRecord(dma.dma_event, dma.dma_stream);
                    let rc_wait = rad_hip::hipStreamWaitEvent(stream, dma.dma_event, 0);
                    if rc_rec != rad_hip::HIP_SUCCESS || rc_wait != rad_hip::HIP_SUCCESS {
                        anyhow::bail!("SSD MoE async dma event failed rc={rc_rec}/{rc_wait}");
                    }
                }
                for p in packed.into_iter().flatten() {
                    dma.in_flight.push_back(p);
                }
                if dma.in_flight.len() > 256 {
                    unsafe {
                        let _ = rad_hip::hipStreamSynchronize(dma.dma_stream);
                    }
                    while dma.in_flight.len() > 64 {
                        dma.in_flight.pop_front();
                    }
                }
            } else {
                unsafe {
                    let rc = rad_hip::hipStreamSynchronize(stream);
                    if rc != rad_hip::HIP_SUCCESS {
                        anyhow::bail!("SSD MoE stream sync failed rc={rc}");
                    }
                }
            }
        }
        for (i, &eid) in exp_ids.iter().enumerate() {
            let e = eid.max(0) as usize;
            out_slots[i] = *resolved.get(&e).ok_or_else(|| anyhow!("missing resolved slot for expert {e}"))? as i32;
        }
        Ok(())
    }
}

pub struct SsdMoeLayer {
    pub layer_idx: usize,
    pub pool_cell: Arc<OnceLock<Arc<SsdMoePool>>>,
    pub gate: SsdTensorDesc,
    pub up: SsdTensorDesc,
    pub down: SsdTensorDesc,
    pub prefer_raw_iq: bool,
}

impl SsdMoeLayer {
    pub fn pool(&self) -> Result<&Arc<SsdMoePool>> {
        self.pool_cell.get().ok_or_else(|| anyhow!("SSD MoE pool not finalized for layer {}", self.layer_idx))
    }
}

pub fn finalize_ssd_moe_layers(
    layers: &[&SsdMoeLayer],
    total_vram_budget: usize,
) -> Result<()> {
    if layers.is_empty() {
        return Ok(());
    }
    let total_ram_budget = std::env::var("RAD_SSD_RAM_CACHE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb << 20)
        .unwrap_or_else(|| {
            let sys_b = detect_system_ram_bytes() as usize;
            if cfg!(target_os = "macos") && sys_b <= (20usize << 30) {
                0
            } else {
                ((sys_b * 38) / 100).min(14usize << 30)
            }
        });

    let mut buckets: HashMap<(usize, usize, Option<(u32, u32, u32)>), Vec<usize>> = HashMap::new();
    for (idx, l) in layers.iter().enumerate() {
        let key = if l.prefer_raw_iq
            && (l.gate.n_in & 255) == 0
            && (l.gate.n_out & 255) == 0
            && is_supported_raw_iq_type(l.gate.ggml_type)
            && is_supported_raw_iq_type(l.up.ggml_type)
            && is_supported_raw_iq_type(l.down.ggml_type)
        {
            (l.gate.n_out, l.gate.n_in, Some((l.gate.ggml_type, l.up.ggml_type, l.down.ggml_type)))
        } else {
            (l.gate.n_out, l.gate.n_in, None)
        };
        buckets.entry(key).or_default().push(idx);
    }
    let total_layers = layers.len().max(1);
    let min_bucket = (64usize << 20).min(total_vram_budget.max(32usize << 20));
    for ((n_ff, n_embd, raw_tys), idxs) in buckets {
        let v_share = (total_vram_budget * idxs.len() / total_layers).max(min_bucket).min(total_vram_budget.max(32usize << 20));
        let r_share = total_ram_budget * idxs.len() / total_layers;
        let pool = match raw_tys {
            Some((gt, ut, dt)) => SsdMoePool::new_raw_iq(n_ff, n_embd, gt, ut, dt, v_share, r_share)?,
            None => {
                let nblk_in = n_embd / 32;
                let nblk_ff = n_ff / 32;
                let exp_gu = n_ff * q4_soa_row_bytes(nblk_in);
                let exp_dn = n_embd * q4_soa_row_bytes(nblk_ff);
                SsdMoePool::new_inner(n_ff, n_embd, exp_gu, exp_gu, exp_dn, None, v_share, r_share)?
            }
        };
        for idx in idxs {
            let _ = layers[idx].pool_cell.set(Arc::clone(&pool));
        }
    }
    Ok(())
}

pub fn build_ssd_gguf_desc(
    g: &rad_gguf::GgufFile,
    weight_name: &str,
) -> Result<(SsdTensorDesc, usize, usize, usize)> {
    let t = g.tensors.get(weight_name).ok_or_else(|| anyhow!("missing gguf tensor {weight_name}"))?;
    let (path, offset, _size, ggml_type) = g
        .tensor_file_loc(weight_name)
        .ok_or_else(|| anyhow!("missing file location for {weight_name}"))?;
    if t.n_dims < 3 {
        anyhow::bail!("expected 3D expert tensor for {weight_name}");
    }
    let n_in = t.dims[0] as usize;
    let n_out = t.dims[1] as usize;
    let n_exp = t.dims[2] as usize;
    let (blk_e, blk_b) = rad_gguf::ggml_type_block(ggml_type);
    let exp_src_bytes = (n_in * n_out / blk_e as usize) * blk_b as usize;
    let file = Arc::new(File::open(path)?);
    Ok((
        SsdTensorDesc {
            path: path.to_path_buf(),
            file,
            offset,
            ggml_type,
            exp_src_bytes,
            n_out,
            n_in,
        },
        n_exp,
        n_out,
        n_in,
    ))
}
