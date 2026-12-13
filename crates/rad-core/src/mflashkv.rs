use anyhow::{bail, Result};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use crate::arch::StdPrefixSnap;
use crate::qwen_mtp::MtpPrefixSnap;
use crate::ubtree::UbtPrefixSnap;

pub const MFLASHKV_BLOCK_BYTES: usize = 4096;
const MFLASHKV_MAGIC: [u8; 4] = *b"MFLK";
const MFLASHKV_VER: u32 = 2;
const MANIFEST_MAGIC: [u8; 4] = *b"MFLI";

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MFlashOperation {
    Read = 0,
    Write = 1,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MFlashIoCode {
    Pending = 0,
    Success = 1,
    NvmeError = 2,
    TransportError = 3,
    NotCompleted = 4,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct MFlashIoStatus {
    pub code: MFlashIoCode,
    pub nvme_sct: u8,
    pub nvme_sc: u8,
    pub reserved: u16,
}

impl Default for MFlashIoStatus {
    fn default() -> Self {
        Self {
            code: MFlashIoCode::NotCompleted,
            nvme_sct: 0,
            nvme_sc: 0,
            reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MFlashIoRequest {
    pub block_id: u64,
    pub address: *mut u8,
    pub lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MFlashRequestView {
    pub items: *const MFlashIoRequest,
    pub count: *const u32,
    pub capacity: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MFlashIoBatch {
    pub link: *mut core::ffi::c_void,
    pub requests: MFlashRequestView,
    pub results: *mut MFlashIoStatus,
}

const _: () = {
    assert!(core::mem::size_of::<MFlashIoRequest>() == 24);
    assert!(core::mem::size_of::<MFlashIoStatus>() == 64);
    assert!(core::mem::align_of::<MFlashIoStatus>() == 64);
};

#[derive(Clone, Debug)]
pub struct MFlashKvConfig {
    pub ssd_dir: Option<PathBuf>,
    pub ram_budget_bytes: usize,
    pub ssd_budget_bytes: u64,
    pub num_links: usize,
    pub native_lib: Option<PathBuf>,
}

fn detect_total_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mi = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in mi.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                if kb > 0 {
                    return Some(kb.saturating_mul(1024));
                }
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn sysctlbyname(
                name: *const core::ffi::c_char,
                oldp: *mut core::ffi::c_void,
                oldlenp: *mut usize,
                newp: *const core::ffi::c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut mem: u64 = 0;
        let mut len = core::mem::size_of::<u64>();
        let key = b"hw.memsize\0";
        let rc = unsafe {
            sysctlbyname(
                key.as_ptr() as *const core::ffi::c_char,
                &mut mem as *mut u64 as *mut core::ffi::c_void,
                &mut len,
                core::ptr::null(),
                0,
            )
        };
        if rc == 0 && mem > 0 {
            Some(mem)
        } else {
            None
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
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
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
        if ok != 0 && st.ull_total_phys > 0 {
            Some(st.ull_total_phys)
        } else {
            None
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        None
    }
}

pub struct SnapBundle {
    pub target: StdPrefixSnap,
    pub ubt: Option<UbtPrefixSnap>,
    pub mtp: Option<MtpPrefixSnap>,
}

impl SnapBundle {
    pub fn encoded_byte_size(&self) -> usize {
        fn sz_bytes(b: &[u8]) -> usize {
            8 + b.len()
        }
        fn sz_vec_bytes(vs: &[Vec<u8>]) -> usize {
            4 + vs.iter().map(|v| sz_bytes(v)).sum::<usize>()
        }
        fn sz_vec_opt_bytes(vs: &[Option<Vec<u8>>]) -> usize {
            4 + vs
                .iter()
                .map(|v| match v {
                    Some(b) => 1 + sz_bytes(b),
                    None => 1,
                })
                .sum::<usize>()
        }
        fn sz_i32s(xs: &[i32]) -> usize {
            4 + xs.len() * 4
        }
        let t = &self.target;
        let mut n = 8;
        n += sz_i32s(&t.tokens);
        n += 1;
        n += sz_vec_bytes(&t.kv_k);
        n += sz_vec_bytes(&t.kv_v);
        n += sz_vec_opt_bytes(&t.conv_states);
        n += sz_vec_opt_bytes(&t.gdn_ssm_states);
        n += sz_i32s(&t.ple_prev_tokens);
        n += sz_vec_bytes(&t.ple_conv_states);
        n += sz_bytes(&t.last_hid_host);
        n += sz_vec_bytes(&t.loop_kv_k);
        n += sz_vec_bytes(&t.loop_kv_v);
        n += sz_vec_opt_bytes(&t.loop_conv);
        n += sz_vec_opt_bytes(&t.loop_gdn);
        n += sz_vec_bytes(&t.qsa_k_raw);
        n += sz_vec_bytes(&t.qsa_k_pool);
        n += sz_vec_bytes(&t.qsa_k_pool_s);
        n += 1;
        if let Some(ref u) = self.ubt {
            n += 8 + 1 + 4;
            for (k, v) in &u.kv_layers {
                n += sz_bytes(k) + sz_bytes(v);
            }
        }
        n += 1;
        if let Some(ref m) = self.mtp {
            n += 8
                + sz_bytes(&m.k_bytes)
                + sz_bytes(&m.v_bytes)
                + sz_bytes(&m.qsa_k_raw)
                + sz_bytes(&m.qsa_k_pool)
                + sz_bytes(&m.qsa_k_pool_s);
        }
        n
    }

    pub fn padded_block_count(&self) -> u32 {
        let bytes = self.encoded_byte_size().max(1);
        bytes.div_ceil(MFLASHKV_BLOCK_BYTES) as u32
    }
}

impl Default for MFlashKvConfig {
    fn default() -> Self {
        let ssd_dir = std::env::var("RAD_MFLASHKV_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let default_ram_mb = detect_total_host_ram_bytes()
            .map(|b| ((b / (1024 * 1024)) / 4).clamp(1024, 8192) as usize)
            .unwrap_or(4096);
        let ram_mb = std::env::var("RAD_MFLASHKV_RAM_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_ram_mb);
        let ssd_gb = std::env::var("RAD_MFLASHKV_SSD_GB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(16);
        let num_links = std::env::var("RAD_MFLASHKV_LINKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 16);
        let native_lib = std::env::var("RAD_MFLASHKV_LIB")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        Self {
            ssd_dir,
            ram_budget_bytes: ram_mb.saturating_mul(1024 * 1024),
            ssd_budget_bytes: ssd_gb.saturating_mul(1024 * 1024 * 1024),
            num_links,
            native_lib,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct MFlashKvStats {
    pub enabled: bool,
    pub backend: String,
    pub native_rdma: bool,
    pub entries: usize,
    pub ram_used_bytes: usize,
    pub ram_budget_bytes: usize,
    pub ssd_used_bytes: u64,
    pub ssd_budget_bytes: u64,
    pub blocks_read: u64,
    pub blocks_written: u64,
    pub hits: u64,
    pub misses: u64,
    pub lookahead_hits: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreTier {
    Ram = 0,
    Ssd = 1,
}

#[derive(Clone, Debug)]
struct EntryMeta {
    id: u64,
    model_fp: u64,
    salt: u64,
    tokens: Vec<i32>,
    has_ubt: bool,
    has_mtp: bool,
    tier: StoreTier,
    start_block: u64,
    n_blocks: u32,
    payload_bytes: u64,
    checksum: u64,
    lru_tick: u64,
    ssd_ready: bool,
}

enum IoCmd {
    Read {
        start_block: u64,
        n_blocks: u32,
        reply: mpsc::Sender<Result<Vec<u8>>>,
    },
    WriteBundle {
        start_block: u64,
        n_blocks: u32,
        bundle: Arc<SnapBundle>,
        reply: mpsc::Sender<Result<u64>>,
    },
    Sync {
        reply: mpsc::Sender<Result<()>>,
    },
}

pub struct IoFlight {
    rx: mpsc::Receiver<Result<Vec<u8>>>,
    n_blocks: u32,
}

impl IoFlight {
    pub fn finish(self) -> Result<Vec<u8>> {
        let _ = self.n_blocks;
        self.rx
            .recv()
            .map_err(|_| anyhow::anyhow!("mflashkv link disconnected"))?
    }
}

struct WriteFlight {
    rx: mpsc::Receiver<Result<u64>>,
}

impl WriteFlight {
    fn finish(self) -> Result<u64> {
        self.rx
            .recv()
            .map_err(|_| anyhow::anyhow!("mflashkv link disconnected"))?
    }

    fn try_finish(&self) -> Option<Result<u64>> {
        match self.rx.try_recv() {
            Ok(res) => Some(res),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Some(Err(anyhow::anyhow!("mflashkv link disconnected")))
            }
        }
    }
}

struct PendingWrite {
    id: u64,
    start_block: u64,
    n_blocks: u32,
    flight: WriteFlight,
}

struct NativeRdmaBridge {
    #[cfg(target_os = "linux")]
    handle: *mut core::ffi::c_void,
    submit_fn:
        Option<unsafe extern "C" fn(*const MFlashIoBatch, u32, *mut core::ffi::c_void, u32) -> i32>,
    finish_fn:
        Option<unsafe extern "C" fn(*const MFlashIoBatch, u32, *mut core::ffi::c_void) -> i32>,
}

unsafe impl Send for NativeRdmaBridge {}
unsafe impl Sync for NativeRdmaBridge {}

impl Drop for NativeRdmaBridge {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn dlclose(handle: *mut core::ffi::c_void) -> i32;
            }
            if !self.handle.is_null() {
                unsafe {
                    let _ = dlclose(self.handle);
                }
                self.handle = core::ptr::null_mut();
            }
        }
    }
}

impl NativeRdmaBridge {
    fn try_open(path: Option<&Path>) -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            use std::ffi::CString;
            extern "C" {
                fn dlopen(
                    filename: *const core::ffi::c_char,
                    flag: i32,
                ) -> *mut core::ffi::c_void;
                fn dlsym(
                    handle: *mut core::ffi::c_void,
                    symbol: *const core::ffi::c_char,
                ) -> *mut core::ffi::c_void;
                fn dlclose(handle: *mut core::ffi::c_void) -> i32;
            }
            let p = path?;
            let cpath = CString::new(p.to_string_lossy().as_bytes()).ok()?;
            let h = unsafe { dlopen(cpath.as_ptr(), 2) };
            if h.is_null() {
                return None;
            }
            let s_name = CString::new("mflashkv_cuda_submit_batches").ok()?;
            let f_name = CString::new("mflashkv_cuda_finish_batches").ok()?;
            let sp = unsafe { dlsym(h, s_name.as_ptr()) };
            let fp = unsafe { dlsym(h, f_name.as_ptr()) };
            if sp.is_null() || fp.is_null() {
                unsafe {
                    let _ = dlclose(h);
                }
                return None;
            }
            Some(Self {
                handle: h,
                submit_fn: Some(unsafe { core::mem::transmute(sp) }),
                finish_fn: Some(unsafe { core::mem::transmute(fp) }),
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = path;
            None
        }
    }

    pub fn submit_batches(
        &self,
        batches: &[MFlashIoBatch],
        stream: *mut core::ffi::c_void,
        op: MFlashOperation,
    ) -> i32 {
        if let Some(f) = self.submit_fn {
            unsafe { f(batches.as_ptr(), batches.len() as u32, stream, op as u32) }
        } else {
            -38
        }
    }

    pub fn finish_batches(
        &self,
        batches: &[MFlashIoBatch],
        stream: *mut core::ffi::c_void,
    ) -> i32 {
        if let Some(f) = self.finish_fn {
            unsafe { f(batches.as_ptr(), batches.len() as u32, stream) }
        } else {
            -38
        }
    }
}

fn configure_block_file_os(file: &File) {
    #[cfg(target_os = "macos")]
    {
        if std::env::var("RAD_MFLASHKV_BUFFERED").map(|v| v == "1").unwrap_or(false) {
            return;
        }
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        }
        const F_NOCACHE: i32 = 48;
        unsafe {
            let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
    }
}

fn read_exact_at_os(file: &File, offset: u64, mut buf: &mut [u8]) -> Result<()> {
    let mut off = offset;
    while !buf.is_empty() {
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            file.read_at(buf, off)?
        };
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            file.seek_read(buf, off)?
        };
        if n == 0 {
            bail!("unexpected EOF reading mflashkv block at {off}");
        }
        off += n as u64;
        let tmp = buf;
        buf = &mut tmp[n..];
    }
    Ok(())
}

fn write_all_at_os(file: &File, offset: u64, mut buf: &[u8]) -> Result<()> {
    let mut off = offset;
    while !buf.is_empty() {
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            file.write_at(buf, off)?
        };
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            file.seek_write(buf, off)?
        };
        if n == 0 {
            bail!("short write on mflashkv block at {off}");
        }
        off += n as u64;
        buf = &buf[n..];
    }
    Ok(())
}

struct SsdIoPool {
    txs: Vec<mpsc::Sender<IoCmd>>,
    rr: AtomicU64,
}

impl SsdIoPool {
    fn new(block_file: &Path, num_links: usize) -> Result<Self> {
        let mut txs = Vec::with_capacity(num_links);
        for _ in 0..num_links {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(block_file)?;
            configure_block_file_os(&file);
            let (tx, rx) = mpsc::channel::<IoCmd>();
            thread::Builder::new()
                .name("mflashkv-link".into())
                .spawn(move || {
                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            IoCmd::Read {
                                start_block,
                                n_blocks,
                                reply,
                            } => {
                                let off = start_block * MFLASHKV_BLOCK_BYTES as u64;
                                let mut out =
                                    vec![0u8; n_blocks as usize * MFLASHKV_BLOCK_BYTES];
                                let res = read_exact_at_os(&file, off, &mut out).map(|()| out);
                                let _ = reply.send(res);
                            }
                            IoCmd::WriteBundle {
                                start_block,
                                n_blocks,
                                bundle,
                                reply,
                            } => {
                                let target_len = n_blocks as usize * MFLASHKV_BLOCK_BYTES;
                                let mut raw = encode_bundle_with_cap(
                                    &bundle.target,
                                    bundle.ubt.as_ref(),
                                    bundle.mtp.as_ref(),
                                    target_len,
                                );
                                let cs = fast_checksum_64(&raw);
                                if raw.len() < target_len {
                                    raw.resize(target_len, 0u8);
                                }
                                let off = start_block * MFLASHKV_BLOCK_BYTES as u64;
                                let res = write_all_at_os(&file, off, &raw).map(|()| cs);
                                let _ = reply.send(res);
                            }
                            IoCmd::Sync { reply } => {
                                let res = file.sync_data().map_err(anyhow::Error::from);
                                let _ = reply.send(res);
                            }
                        }
                    }
                })?;
            txs.push(tx);
        }
        Ok(Self {
            txs,
            rr: AtomicU64::new(0),
        })
    }

    fn submit_read(&self, start_block: u64, n_blocks: u32) -> Result<IoFlight> {
        let idx = (self.rr.fetch_add(1, Ordering::Relaxed) as usize) % self.txs.len();
        let (rtx, rrx) = mpsc::channel();
        self.txs[idx]
            .send(IoCmd::Read {
                start_block,
                n_blocks,
                reply: rtx,
            })
            .map_err(|_| anyhow::anyhow!("mflashkv submit_read failed"))?;
        Ok(IoFlight { rx: rrx, n_blocks })
    }

    fn submit_write_bundle(
        &self,
        start_block: u64,
        n_blocks: u32,
        bundle: Arc<SnapBundle>,
    ) -> Result<WriteFlight> {
        let idx = (self.rr.fetch_add(1, Ordering::Relaxed) as usize) % self.txs.len();
        let (rtx, rrx) = mpsc::channel();
        self.txs[idx]
            .send(IoCmd::WriteBundle {
                start_block,
                n_blocks,
                bundle,
                reply: rtx,
            })
            .map_err(|_| anyhow::anyhow!("mflashkv submit_write_bundle failed"))?;
        Ok(WriteFlight { rx: rrx })
    }

    fn sync_data(&self) -> Result<()> {
        if let Some(tx) = self.txs.first() {
            let (rtx, rrx) = mpsc::channel();
            tx.send(IoCmd::Sync { reply: rtx })
                .map_err(|_| anyhow::anyhow!("mflashkv sync failed"))?;
            return rrx
                .recv()
                .map_err(|_| anyhow::anyhow!("mflashkv sync disconnected"))?;
        }
        Ok(())
    }
}

struct StoreInner {
    entries: Vec<EntryMeta>,
    ram_bundles: HashMap<u64, (Arc<SnapBundle>, usize)>,
    free_ssd_spans: Vec<(u64, u32)>,
    next_ssd_block: u64,
    next_id: u64,
    tick: u64,
    ram_used_bytes: usize,
    ssd_used_bytes: u64,
    prefetch: Option<(u64, IoFlight)>,
    pending_writes: Vec<PendingWrite>,
    manifest_dirty: bool,
}

pub struct MFlashKvStore {
    cfg: MFlashKvConfig,
    model_fp: u64,
    ssd_pool: Option<SsdIoPool>,
    manifest_path: Option<PathBuf>,
    rdma: Option<NativeRdmaBridge>,
    inner: Mutex<StoreInner>,
    blocks_read: AtomicU64,
    blocks_written: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    lookahead_hits: AtomicU64,
}

impl Drop for MFlashKvStore {
    fn drop(&mut self) {
        self.flush();
    }
}

pub type SharedMFlashKv = Arc<MFlashKvStore>;

pub fn compute_model_fingerprint(
    model_path: &str,
    n_layer: usize,
    n_embd: usize,
    n_head_kv: usize,
    head_dim: usize,
    kv_tq_bits: u8,
    has_ubt: bool,
    has_mtp: bool,
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, model_path.as_bytes());
    mix(&mut h, &(n_layer as u64).to_le_bytes());
    mix(&mut h, &(n_embd as u64).to_le_bytes());
    mix(&mut h, &(n_head_kv as u64).to_le_bytes());
    mix(&mut h, &(head_dim as u64).to_le_bytes());
    mix(&mut h, &[kv_tq_bits, has_ubt as u8, has_mtp as u8]);
    h
}

fn fast_checksum_64(data: &[u8]) -> u64 {
    const P1: u64 = 0x9e3779b185ebca87;
    const P2: u64 = 0xc2b2ae3d27d4eb4f;
    const P3: u64 = 0x165667b19e3779f9;
    let mut h1: u64 = 0xcbf29ce484222325 ^ (data.len() as u64).wrapping_mul(P1);
    let mut h2: u64 = 0x84222325cbf29ce4 ^ (data.len() as u64).wrapping_mul(P2);
    let chunks = data.chunks_exact(16);
    let rem = chunks.remainder();
    for c in chunks {
        let v1 = u64::from_le_bytes(c[0..8].try_into().unwrap());
        let v2 = u64::from_le_bytes(c[8..16].try_into().unwrap());
        h1 = (h1 ^ v1.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
        h2 = (h2 ^ v2.wrapping_mul(P3)).rotate_left(27).wrapping_mul(P2);
    }
    let mut tail = rem;
    if tail.len() >= 8 {
        let v = u64::from_le_bytes(tail[0..8].try_into().unwrap());
        h1 = (h1 ^ v.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
        tail = &tail[8..];
    }
    for &b in tail {
        h2 = (h2 ^ (b as u64).wrapping_mul(P3)).rotate_left(11).wrapping_mul(P1);
    }
    let mut h = h1 ^ h2.rotate_left(17);
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^ (h >> 32)
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_bytes(out: &mut Vec<u8>, b: &[u8]) {
    push_u64(out, b.len() as u64);
    out.extend_from_slice(b);
}

fn push_vec_bytes(out: &mut Vec<u8>, vs: &[Vec<u8>]) {
    push_u32(out, vs.len() as u32);
    for v in vs {
        push_bytes(out, v);
    }
}

fn push_vec_opt_bytes(out: &mut Vec<u8>, vs: &[Option<Vec<u8>>]) {
    push_u32(out, vs.len() as u32);
    for v in vs {
        match v {
            Some(b) => {
                out.push(1);
                push_bytes(out, b);
            }
            None => out.push(0),
        }
    }
}

fn push_i32s(out: &mut Vec<u8>, xs: &[i32]) {
    push_u32(out, xs.len() as u32);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_u8(&mut self) -> Result<u8> {
        if self.pos + 1 > self.buf.len() {
            bail!("mflashkv truncated u8");
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_u32(&mut self) -> Result<u32> {
        if self.pos + 4 > self.buf.len() {
            bail!("mflashkv truncated u32");
        }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    fn read_u64(&mut self) -> Result<u64> {
        if self.pos + 8 > self.buf.len() {
            bail!("mflashkv truncated u64");
        }
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>> {
        let len = self.read_u64()? as usize;
        if self.pos + len > self.buf.len() {
            bail!("mflashkv truncated bytes");
        }
        let v = self.buf[self.pos..self.pos + len].to_vec();
        self.pos += len;
        Ok(v)
    }

    fn read_vec_bytes(&mut self) -> Result<Vec<Vec<u8>>> {
        let n = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.read_bytes()?);
        }
        Ok(out)
    }

    fn read_vec_opt_bytes(&mut self) -> Result<Vec<Option<Vec<u8>>>> {
        let n = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if self.read_u8()? != 0 {
                out.push(Some(self.read_bytes()?));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    fn read_i32s(&mut self) -> Result<Vec<i32>> {
        let n = self.read_u32()? as usize;
        if self.pos + n * 4 > self.buf.len() {
            bail!("mflashkv truncated i32s");
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let v = i32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
            self.pos += 4;
            out.push(v);
        }
        Ok(out)
    }
}

fn encode_bundle_with_cap(
    target: &StdPrefixSnap,
    ubt: Option<&UbtPrefixSnap>,
    mtp: Option<&MtpPrefixSnap>,
    cap: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(cap.max(MFLASHKV_BLOCK_BYTES));
    out.extend_from_slice(&MFLASHKV_MAGIC);
    push_u32(&mut out, MFLASHKV_VER);
    push_i32s(&mut out, &target.tokens);
    out.push(target.kv_in_place as u8);
    push_vec_bytes(&mut out, &target.kv_k);
    push_vec_bytes(&mut out, &target.kv_v);
    push_vec_opt_bytes(&mut out, &target.conv_states);
    push_vec_opt_bytes(&mut out, &target.gdn_ssm_states);
    push_i32s(&mut out, &target.ple_prev_tokens);
    push_vec_bytes(&mut out, &target.ple_conv_states);
    push_bytes(&mut out, &target.last_hid_host);
    push_vec_bytes(&mut out, &target.loop_kv_k);
    push_vec_bytes(&mut out, &target.loop_kv_v);
    push_vec_opt_bytes(&mut out, &target.loop_conv);
    push_vec_opt_bytes(&mut out, &target.loop_gdn);
    push_vec_bytes(&mut out, &target.qsa_k_raw);
    push_vec_bytes(&mut out, &target.qsa_k_pool);
    push_vec_bytes(&mut out, &target.qsa_k_pool_s);
    match ubt {
        Some(u) => {
            out.push(1);
            push_u64(&mut out, u.ctx_len as u64);
            out.push(u.kv_in_place as u8);
            push_u32(&mut out, u.kv_layers.len() as u32);
            for (k, v) in &u.kv_layers {
                push_bytes(&mut out, k);
                push_bytes(&mut out, v);
            }
        }
        None => out.push(0),
    }
    match mtp {
        Some(m) => {
            out.push(1);
            push_u64(&mut out, m.mtp_pos as u64);
            push_bytes(&mut out, &m.k_bytes);
            push_bytes(&mut out, &m.v_bytes);
            push_bytes(&mut out, &m.qsa_k_raw);
            push_bytes(&mut out, &m.qsa_k_pool);
            push_bytes(&mut out, &m.qsa_k_pool_s);
        }
        None => out.push(0),
    }
    out
}

fn decode_bundle(payload: &[u8]) -> Result<SnapBundle> {
    if payload.len() < 8 || payload[0..4] != MFLASHKV_MAGIC {
        bail!("invalid mflashkv payload magic");
    }
    let mut c = Cursor {
        buf: payload,
        pos: 4,
    };
    let ver = c.read_u32()?;
    if ver != MFLASHKV_VER {
        bail!("unsupported mflashkv payload version {ver}");
    }
    let target = StdPrefixSnap {
        tokens: c.read_i32s()?,
        kv_in_place: c.read_u8()? != 0,
        kv_k: c.read_vec_bytes()?,
        kv_v: c.read_vec_bytes()?,
        conv_states: c.read_vec_opt_bytes()?,
        gdn_ssm_states: c.read_vec_opt_bytes()?,
        ple_prev_tokens: c.read_i32s()?,
        ple_conv_states: c.read_vec_bytes()?,
        last_hid_host: c.read_bytes()?,
        loop_kv_k: c.read_vec_bytes()?,
        loop_kv_v: c.read_vec_bytes()?,
        loop_conv: c.read_vec_opt_bytes()?,
        loop_gdn: c.read_vec_opt_bytes()?,
        qsa_k_raw: c.read_vec_bytes()?,
        qsa_k_pool: c.read_vec_bytes()?,
        qsa_k_pool_s: c.read_vec_bytes()?,
    };
    let ubt = if c.read_u8()? != 0 {
        let ctx_len = c.read_u64()? as usize;
        let kv_in_place = c.read_u8()? != 0;
        let n = c.read_u32()? as usize;
        let mut kv_layers = Vec::with_capacity(n);
        for _ in 0..n {
            let k = c.read_bytes()?;
            let v = c.read_bytes()?;
            kv_layers.push((k, v));
        }
        Some(UbtPrefixSnap {
            ctx_len,
            kv_in_place,
            kv_layers,
        })
    } else {
        None
    };
    let mtp = if c.read_u8()? != 0 {
        Some(MtpPrefixSnap {
            mtp_pos: c.read_u64()? as usize,
            k_bytes: c.read_bytes()?,
            v_bytes: c.read_bytes()?,
            qsa_k_raw: c.read_bytes()?,
            qsa_k_pool: c.read_bytes()?,
            qsa_k_pool_s: c.read_bytes()?,
        })
    } else {
        None
    };
    Ok(SnapBundle { target, ubt, mtp })
}

fn push_free_span_coalesced(spans: &mut Vec<(u64, u32)>, start: u64, len: u32) {
    if len == 0 {
        return;
    }
    spans.push((start, len));
    spans.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(u64, u32)> = Vec::with_capacity(spans.len());
    for (s, l) in spans.drain(..) {
        if let Some(last) = merged.last_mut() {
            let last_end = last.0 + last.1 as u64;
            if s <= last_end {
                let new_end = last_end.max(s + l as u64);
                let new_len = new_end - last.0;
                if new_len <= u32::MAX as u64 {
                    last.1 = new_len as u32;
                    continue;
                }
            }
        }
        merged.push((s, l));
    }
    *spans = merged;
}

fn rebuild_free_spans(entries: &[EntryMeta], next_ssd_block: u64) -> Vec<(u64, u32)> {
    let mut used: Vec<(u64, u64)> = entries
        .iter()
        .filter(|e| e.tier == StoreTier::Ssd && e.n_blocks > 0)
        .map(|e| (e.start_block, e.start_block + e.n_blocks as u64))
        .collect();
    used.sort_unstable_by_key(|&(s, _)| s);
    let mut free = Vec::new();
    let mut cursor = 0u64;
    for (s, end) in used {
        if s > cursor {
            let mut gap_start = cursor;
            let mut gap_rem = s - cursor;
            while gap_rem > 0 {
                let chunk = gap_rem.min(u32::MAX as u64) as u32;
                free.push((gap_start, chunk));
                gap_start += chunk as u64;
                gap_rem -= chunk as u64;
            }
        }
        if end > cursor {
            cursor = end;
        }
    }
    if next_ssd_block > cursor {
        let mut gap_start = cursor;
        let mut gap_rem = next_ssd_block - cursor;
        while gap_rem > 0 {
            let chunk = gap_rem.min(u32::MAX as u64) as u32;
            free.push((gap_start, chunk));
            gap_start += chunk as u64;
            gap_rem -= chunk as u64;
        }
    }
    free
}

impl MFlashKvStore {
    pub fn open(cfg: MFlashKvConfig, model_fp: u64) -> Result<SharedMFlashKv> {
        let rdma = NativeRdmaBridge::try_open(cfg.native_lib.as_deref());
        let mut ssd_pool = None;
        let mut manifest_path = None;
        let mut entries = Vec::new();
        let mut free_ssd_spans = Vec::new();
        let mut next_ssd_block = 0u64;
        let mut next_id = 1u64;
        let mut ssd_used_bytes = 0u64;
        let mut max_tick = 1u64;

        if let Some(ref dir) = cfg.ssd_dir {
            std::fs::create_dir_all(dir)?;
            let blk_path = dir.join("mflashkv_blocks.bin");
            let idx_path = dir.join("mflashkv_index.bin");
            if idx_path.exists() && blk_path.exists() {
                if let Ok((loaded, nblk, nid)) = Self::load_manifest(&idx_path, model_fp) {
                    ssd_used_bytes = loaded
                        .iter()
                        .map(|e| e.n_blocks as u64 * MFLASHKV_BLOCK_BYTES as u64)
                        .sum();
                    max_tick = loaded.iter().map(|e| e.lru_tick).max().unwrap_or(1);
                    free_ssd_spans = rebuild_free_spans(&loaded, nblk);
                    entries = loaded;
                    next_ssd_block = nblk;
                    next_id = nid;
                }
            }
            ssd_pool = Some(SsdIoPool::new(&blk_path, cfg.num_links)?);
            manifest_path = Some(idx_path);
        }

        Ok(Arc::new(Self {
            cfg,
            model_fp,
            ssd_pool,
            manifest_path,
            rdma,
            inner: Mutex::new(StoreInner {
                entries,
                ram_bundles: HashMap::new(),
                free_ssd_spans,
                next_ssd_block,
                next_id,
                tick: max_tick,
                ram_used_bytes: 0,
                ssd_used_bytes,
                prefetch: None,
                pending_writes: Vec::new(),
                manifest_dirty: false,
            }),
            blocks_read: AtomicU64::new(0),
            blocks_written: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            lookahead_hits: AtomicU64::new(0),
        }))
    }

    pub fn has_native_rdma(&self) -> bool {
        self.rdma.is_some()
    }

    pub fn native_submit_batches(
        &self,
        batches: &[MFlashIoBatch],
        stream: *mut core::ffi::c_void,
        op: MFlashOperation,
    ) -> i32 {
        match self.rdma {
            Some(ref r) => r.submit_batches(batches, stream, op),
            None => -38,
        }
    }

    pub fn native_finish_batches(
        &self,
        batches: &[MFlashIoBatch],
        stream: *mut core::ffi::c_void,
    ) -> i32 {
        match self.rdma {
            Some(ref r) => r.finish_batches(batches, stream),
            None => -38,
        }
    }

    pub fn execute_native_rdma_io(
        &self,
        batches: &[MFlashIoBatch],
        stream: *mut core::ffi::c_void,
        op: MFlashOperation,
    ) -> Result<()> {
        let r = self
            .rdma
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("native RDMA bridge not loaded"))?;
        let rc = r.submit_batches(batches, stream, op);
        if rc != 0 {
            bail!("mflashkv_cuda_submit_batches failed rc={rc}");
        }
        let fc = r.finish_batches(batches, stream);
        if fc != 0 {
            bail!("mflashkv_cuda_finish_batches failed rc={fc}");
        }
        Ok(())
    }

    pub fn stats(&self) -> MFlashKvStats {
        let g = self.inner.lock().unwrap();
        let backend = match (self.rdma.is_some(), self.ssd_pool.is_some()) {
            (true, true) => "rdma+nvme-4k",
            (true, false) => "rdma-4k",
            (false, true) => "ram+nvme-4k",
            (false, false) => "ram-4k",
        };
        MFlashKvStats {
            enabled: true,
            backend: backend.to_string(),
            native_rdma: self.rdma.is_some(),
            entries: g.entries.len(),
            ram_used_bytes: g.ram_used_bytes,
            ram_budget_bytes: self.cfg.ram_budget_bytes,
            ssd_used_bytes: g.ssd_used_bytes,
            ssd_budget_bytes: self.cfg.ssd_budget_bytes,
            blocks_read: self.blocks_read.load(Ordering::Relaxed),
            blocks_written: self.blocks_written.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            lookahead_hits: self.lookahead_hits.load(Ordering::Relaxed),
        }
    }

    pub fn max_entry_bytes(&self) -> u64 {
        let ssd = if self.ssd_pool.is_some() {
            self.cfg.ssd_budget_bytes
        } else {
            0
        };
        (self.cfg.ram_budget_bytes as u64).max(ssd)
    }

    pub fn clear(&self) {
        let pending: Vec<PendingWrite> = {
            let mut g = self.inner.lock().unwrap();
            g.prefetch = None;
            g.entries.clear();
            g.ram_bundles.clear();
            g.free_ssd_spans.clear();
            g.next_ssd_block = 0;
            g.ram_used_bytes = 0;
            g.ssd_used_bytes = 0;
            g.manifest_dirty = false;
            g.pending_writes.drain(..).collect()
        };
        for pw in pending {
            let _ = pw.flight.finish();
        }
        if let Some(ref mp) = self.manifest_path {
            let _ = std::fs::remove_file(mp);
        }
    }

    fn apply_write_outcome_locked(
        g: &mut StoreInner,
        id: u64,
        start_block: u64,
        n_blocks: u32,
        outcome: Result<u64>,
    ) {
        match outcome {
            Ok(cs) => {
                if let Some(e) = g.entries.iter_mut().find(|e| e.id == id) {
                    e.checksum = cs;
                    e.ssd_ready = true;
                    g.manifest_dirty = true;
                } else {
                    push_free_span_coalesced(&mut g.free_ssd_spans, start_block, n_blocks);
                }
            }
            Err(_) => {
                if let Some(pos) = g.entries.iter().position(|e| e.id == id) {
                    let bad = g.entries.remove(pos);
                    g.ssd_used_bytes = g
                        .ssd_used_bytes
                        .saturating_sub(bad.n_blocks as u64 * MFLASHKV_BLOCK_BYTES as u64);
                    if let Some((_, bytes)) = g.ram_bundles.remove(&bad.id) {
                        g.ram_used_bytes = g.ram_used_bytes.saturating_sub(bytes);
                    }
                }
                push_free_span_coalesced(&mut g.free_ssd_spans, start_block, n_blocks);
            }
        }
    }

    fn reap_finished_writes_locked(g: &mut StoreInner, manifest_path: Option<&Path>) {
        if g.pending_writes.is_empty() {
            if g.manifest_dirty {
                if let Some(mp) = manifest_path {
                    if Self::save_manifest(mp, &g.entries, g.next_ssd_block, g.next_id).is_ok() {
                        g.manifest_dirty = false;
                    }
                }
            }
            return;
        }
        let mut still_pending = Vec::with_capacity(g.pending_writes.len());
        let mut finished: Vec<(u64, u64, u32, Result<u64>)> = Vec::new();
        for pw in g.pending_writes.drain(..) {
            match pw.flight.try_finish() {
                Some(res) => finished.push((pw.id, pw.start_block, pw.n_blocks, res)),
                None => still_pending.push(pw),
            }
        }
        g.pending_writes = still_pending;
        for (id, sb, nb, res) in finished {
            Self::apply_write_outcome_locked(g, id, sb, nb, res);
        }
        if g.manifest_dirty {
            if let Some(mp) = manifest_path {
                if Self::save_manifest(mp, &g.entries, g.next_ssd_block, g.next_id).is_ok() {
                    g.manifest_dirty = false;
                }
            }
        }
    }

    pub fn flush(&self) {
        let writes: Vec<PendingWrite> = {
            let mut g = self.inner.lock().unwrap();
            g.pending_writes.drain(..).collect()
        };
        let mut outcomes: Vec<(u64, u64, u32, Result<u64>)> = Vec::with_capacity(writes.len());
        let mut any_ok = false;
        for pw in writes {
            let res = pw.flight.finish();
            if res.is_ok() {
                any_ok = true;
            }
            outcomes.push((pw.id, pw.start_block, pw.n_blocks, res));
        }
        if any_ok {
            if let Some(ref pool) = self.ssd_pool {
                let _ = pool.sync_data();
            }
        }
        let mut g = self.inner.lock().unwrap();
        for (id, sb, nb, res) in outcomes {
            Self::apply_write_outcome_locked(&mut g, id, sb, nb, res);
        }
        if let Some(ref mp) = self.manifest_path {
            if g.manifest_dirty || !g.entries.is_empty() {
                if Self::save_manifest(mp, &g.entries, g.next_ssd_block, g.next_id).is_ok() {
                    g.manifest_dirty = false;
                }
            }
        }
    }

    fn alloc_ssd_span(g: &mut StoreInner, n_blocks: u32, max_blocks: u64) -> Option<u64> {
        if let Some(pos) = g
            .free_ssd_spans
            .iter()
            .enumerate()
            .filter(|&(_, &(_, len))| len >= n_blocks)
            .min_by_key(|&(_, &(_, len))| len)
            .map(|(i, _)| i)
        {
            let (start, len) = g.free_ssd_spans.remove(pos);
            if len > n_blocks {
                push_free_span_coalesced(
                    &mut g.free_ssd_spans,
                    start + n_blocks as u64,
                    len - n_blocks,
                );
            }
            return Some(start);
        }
        if g.next_ssd_block + n_blocks as u64 <= max_blocks {
            let start = g.next_ssd_block;
            g.next_ssd_block += n_blocks as u64;
            return Some(start);
        }
        while let Some((ev_i, _)) = g
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.tier == StoreTier::Ssd && e.ssd_ready)
            .min_by_key(|(_, e)| e.lru_tick)
        {
            let ev = g.entries.remove(ev_i);
            g.ssd_used_bytes = g
                .ssd_used_bytes
                .saturating_sub(ev.n_blocks as u64 * MFLASHKV_BLOCK_BYTES as u64);
            if let Some((_, bytes)) = g.ram_bundles.remove(&ev.id) {
                g.ram_used_bytes = g.ram_used_bytes.saturating_sub(bytes);
            }
            push_free_span_coalesced(&mut g.free_ssd_spans, ev.start_block, ev.n_blocks);
            g.manifest_dirty = true;
            if let Some(pos) = g
                .free_ssd_spans
                .iter()
                .enumerate()
                .filter(|&(_, &(_, len))| len >= n_blocks)
                .min_by_key(|&(_, &(_, len))| len)
                .map(|(i, _)| i)
            {
                let (start, len) = g.free_ssd_spans.remove(pos);
                if len > n_blocks {
                    push_free_span_coalesced(
                        &mut g.free_ssd_spans,
                        start + n_blocks as u64,
                        len - n_blocks,
                    );
                }
                return Some(start);
            }
        }
        None
    }

    fn insert_ram_bundle_locked(
        g: &mut StoreInner,
        ram_budget: usize,
        id: u64,
        bundle: Arc<SnapBundle>,
        page_bytes: usize,
    ) {
        if ram_budget == 0 || page_bytes > ram_budget {
            return;
        }
        while g.ram_used_bytes + page_bytes > ram_budget {
            let ev_id = g
                .entries
                .iter()
                .filter(|e| e.id != id && g.ram_bundles.contains_key(&e.id))
                .min_by_key(|e| e.lru_tick)
                .map(|e| e.id);
            if let Some(eid) = ev_id {
                if let Some((_, bytes)) = g.ram_bundles.remove(&eid) {
                    g.ram_used_bytes = g.ram_used_bytes.saturating_sub(bytes);
                }
                if let Some(pos) = g
                    .entries
                    .iter()
                    .position(|e| e.id == eid && e.tier == StoreTier::Ram)
                {
                    g.entries.remove(pos);
                }
            } else {
                break;
            }
        }
        if g.ram_used_bytes + page_bytes <= ram_budget {
            g.ram_bundles.insert(id, (bundle, page_bytes));
            g.ram_used_bytes += page_bytes;
        }
    }

    pub fn put_snapshot(
        &self,
        salt: u64,
        target: &StdPrefixSnap,
        ubt: Option<&UbtPrefixSnap>,
        mtp: Option<&MtpPrefixSnap>,
    ) -> Result<()> {
        if target.kv_in_place || target.tokens.len() < 64 {
            return Ok(());
        }
        if let Some(u) = ubt {
            if u.kv_in_place {
                return Ok(());
            }
        }
        let bundle = Arc::new(SnapBundle {
            target: target.clone(),
            ubt: ubt.cloned(),
            mtp: mtp.cloned(),
        });
        self.put_bundle(salt, bundle)
    }

    pub fn put_bundle(&self, salt: u64, bundle: Arc<SnapBundle>) -> Result<()> {
        if bundle.target.kv_in_place || bundle.target.tokens.len() < 64 {
            return Ok(());
        }
        if let Some(ref u) = bundle.ubt {
            if u.kv_in_place {
                return Ok(());
            }
        }
        let payload_bytes = bundle.encoded_byte_size() as u64;
        let n_blocks = bundle.padded_block_count();
        let page_bytes = n_blocks as usize * MFLASHKV_BLOCK_BYTES;
        let has_ubt = bundle.ubt.is_some();
        let has_mtp = bundle.mtp.is_some();

        let mut g = self.inner.lock().unwrap();
        Self::reap_finished_writes_locked(&mut g, self.manifest_path.as_deref());
        if g.pending_writes.len() >= 16 {
            let drained: Vec<PendingWrite> = g.pending_writes.drain(..).collect();
            drop(g);
            let mut outcomes = Vec::with_capacity(drained.len());
            for pw in drained {
                outcomes.push((pw.id, pw.start_block, pw.n_blocks, pw.flight.finish()));
            }
            g = self.inner.lock().unwrap();
            for (id, sb, nb, res) in outcomes {
                Self::apply_write_outcome_locked(&mut g, id, sb, nb, res);
            }
        }
        let mut idx = 0usize;
        while idx < g.entries.len() {
            let e = &g.entries[idx];
            let is_dup = e.model_fp == self.model_fp
                && e.salt == salt
                && e.has_ubt == has_ubt
                && e.has_mtp == has_mtp
                && (e.tokens == bundle.target.tokens
                    || (e.tokens.len() >= 16384
                        && e.tokens.len() < bundle.target.tokens.len()
                        && bundle.target.tokens.starts_with(&e.tokens)));
            if is_dup {
                let old = g.entries.remove(idx);
                if let Some((_, bytes)) = g.ram_bundles.remove(&old.id) {
                    g.ram_used_bytes = g.ram_used_bytes.saturating_sub(bytes);
                }
                if old.tier == StoreTier::Ssd {
                    g.ssd_used_bytes = g
                        .ssd_used_bytes
                        .saturating_sub(old.n_blocks as u64 * MFLASHKV_BLOCK_BYTES as u64);
                    if old.ssd_ready {
                        push_free_span_coalesced(
                            &mut g.free_ssd_spans,
                            old.start_block,
                            old.n_blocks,
                        );
                    }
                    g.manifest_dirty = true;
                }
            } else {
                idx += 1;
            }
        }

        let id = g.next_id;
        g.next_id += 1;
        g.tick += 1;
        let tick = g.tick;

        let use_ssd = self.ssd_pool.is_some()
            && self.cfg.ssd_budget_bytes >= page_bytes as u64
            && (self.cfg.ram_budget_bytes == 0
                || g.ram_used_bytes + page_bytes > self.cfg.ram_budget_bytes
                || self.cfg.ssd_dir.is_some());

        if use_ssd {
            let max_blocks = self.cfg.ssd_budget_bytes / MFLASHKV_BLOCK_BYTES as u64;
            if let Some(start_block) = Self::alloc_ssd_span(&mut g, n_blocks, max_blocks) {
                let pool = self.ssd_pool.as_ref().unwrap();
                if self.cfg.ram_budget_bytes > 0 && page_bytes <= self.cfg.ram_budget_bytes {
                    Self::insert_ram_bundle_locked(
                        &mut g,
                        self.cfg.ram_budget_bytes,
                        id,
                        Arc::clone(&bundle),
                        page_bytes,
                    );
                }
                let fl = pool.submit_write_bundle(start_block, n_blocks, Arc::clone(&bundle))?;
                g.pending_writes.push(PendingWrite {
                    id,
                    start_block,
                    n_blocks,
                    flight: fl,
                });
                g.ssd_used_bytes += page_bytes as u64;
                self.blocks_written
                    .fetch_add(n_blocks as u64, Ordering::Relaxed);
                g.entries.push(EntryMeta {
                    id,
                    model_fp: self.model_fp,
                    salt,
                    tokens: bundle.target.tokens.clone(),
                    has_ubt,
                    has_mtp,
                    tier: StoreTier::Ssd,
                    start_block,
                    n_blocks,
                    payload_bytes,
                    checksum: 0,
                    lru_tick: tick,
                    ssd_ready: false,
                });
                return Ok(());
            }
        }

        if self.cfg.ram_budget_bytes >= page_bytes {
            let tokens = bundle.target.tokens.clone();
            Self::insert_ram_bundle_locked(
                &mut g,
                self.cfg.ram_budget_bytes,
                id,
                bundle,
                page_bytes,
            );
            if g.ram_bundles.contains_key(&id) {
                self.blocks_written
                    .fetch_add(n_blocks as u64, Ordering::Relaxed);
                g.entries.push(EntryMeta {
                    id,
                    model_fp: self.model_fp,
                    salt,
                    tokens,
                    has_ubt,
                    has_mtp,
                    tier: StoreTier::Ram,
                    start_block: 0,
                    n_blocks,
                    payload_bytes,
                    checksum: 0,
                    lru_tick: tick,
                    ssd_ready: false,
                });
            }
        }
        Ok(())
    }

    fn find_best_idx(
        entries: &[EntryMeta],
        model_fp: u64,
        salt: u64,
        prompt_ids: &[i32],
        min_tokens: usize,
        need_mtp: bool,
        need_ubt: bool,
    ) -> Option<usize> {
        let n = prompt_ids.len();
        let mut best: Option<(usize, usize)> = None;
        let floor = min_tokens.max(63);
        for (i, e) in entries.iter().enumerate() {
            let len = e.tokens.len();
            if e.model_fp == model_fp
                && e.salt == salt
                && len > floor
                && len < n
                && (!need_mtp || e.has_mtp)
                && (!need_ubt || e.has_ubt)
                && prompt_ids.starts_with(&e.tokens)
            {
                if best.map(|(_, bl)| len > bl).unwrap_or(true) {
                    best = Some((i, len));
                }
            }
        }
        best.map(|(i, _)| i)
    }

    pub fn has_longer_prefix(
        &self,
        salt: u64,
        prompt_ids: &[i32],
        min_tokens: usize,
        need_mtp: bool,
        need_ubt: bool,
    ) -> bool {
        let g = self.inner.lock().unwrap();
        Self::find_best_idx(
            &g.entries,
            self.model_fp,
            salt,
            prompt_ids,
            min_tokens,
            need_mtp,
            need_ubt,
        )
        .is_some()
    }

    pub fn submit_prefetch(
        &self,
        salt: u64,
        prompt_ids: &[i32],
        need_mtp: bool,
        need_ubt: bool,
    ) -> bool {
        let pool = match self.ssd_pool {
            Some(ref p) => p,
            None => return false,
        };
        let mut g = self.inner.lock().unwrap();
        Self::reap_finished_writes_locked(&mut g, self.manifest_path.as_deref());
        let idx = match Self::find_best_idx(
            &g.entries,
            self.model_fp,
            salt,
            prompt_ids,
            0,
            need_mtp,
            need_ubt,
        ) {
            Some(i) => i,
            None => return false,
        };
        let meta = &g.entries[idx];
        if g.ram_bundles.contains_key(&meta.id) || meta.tier != StoreTier::Ssd || !meta.ssd_ready {
            return false;
        }
        if g.prefetch
            .as_ref()
            .map(|(id, _)| *id == meta.id)
            .unwrap_or(false)
        {
            return true;
        }
        if let Ok(fl) = pool.submit_read(meta.start_block, meta.n_blocks) {
            g.prefetch = Some((meta.id, fl));
            return true;
        }
        false
    }

    pub fn load_longest_bundle(
        &self,
        salt: u64,
        prompt_ids: &[i32],
        need_mtp: bool,
        need_ubt: bool,
    ) -> Option<Arc<SnapBundle>> {
        self.load_longer_bundle(salt, prompt_ids, 0, need_mtp, need_ubt)
    }

    pub fn load_longer_bundle(
        &self,
        salt: u64,
        prompt_ids: &[i32],
        min_tokens: usize,
        need_mtp: bool,
        need_ubt: bool,
    ) -> Option<Arc<SnapBundle>> {
        let (meta, flight) = {
            let mut g = self.inner.lock().unwrap();
            Self::reap_finished_writes_locked(&mut g, self.manifest_path.as_deref());
            let idx = match Self::find_best_idx(
                &g.entries,
                self.model_fp,
                salt,
                prompt_ids,
                min_tokens,
                need_mtp,
                need_ubt,
            ) {
                Some(i) => i,
                None => {
                    if min_tokens == 0 {
                        self.misses.fetch_add(1, Ordering::Relaxed);
                    }
                    return None;
                }
            };
            g.tick += 1;
            let tick = g.tick;
            g.entries[idx].lru_tick = tick;
            let meta = g.entries[idx].clone();
            if let Some((bundle, _)) = g.ram_bundles.get(&meta.id) {
                self.blocks_read
                    .fetch_add(meta.n_blocks as u64, Ordering::Relaxed);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(Arc::clone(bundle));
            }
            let pending_w: Vec<PendingWrite> = if !meta.ssd_ready {
                g.pending_writes.drain(..).collect()
            } else {
                Vec::new()
            };
            let pre = if g
                .prefetch
                .as_ref()
                .map(|(id, _)| *id == meta.id)
                .unwrap_or(false)
            {
                self.lookahead_hits.fetch_add(1, Ordering::Relaxed);
                g.prefetch.take().map(|(_, fl)| fl)
            } else {
                None
            };
            drop(g);
            let mut final_meta = meta;
            if !pending_w.is_empty() {
                let mut outcomes = Vec::with_capacity(pending_w.len());
                for pw in pending_w {
                    outcomes.push((pw.id, pw.start_block, pw.n_blocks, pw.flight.finish()));
                }
                let mut g2 = self.inner.lock().unwrap();
                for (id, sb, nb, res) in outcomes {
                    Self::apply_write_outcome_locked(&mut g2, id, sb, nb, res);
                }
                if g2.manifest_dirty {
                    if let Some(ref mp) = self.manifest_path {
                        if Self::save_manifest(mp, &g2.entries, g2.next_ssd_block, g2.next_id)
                            .is_ok()
                        {
                            g2.manifest_dirty = false;
                        }
                    }
                }
                if let Some(updated) = g2.entries.iter().find(|e| e.id == final_meta.id) {
                    final_meta = updated.clone();
                } else {
                    self.misses.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            }
            if !final_meta.ssd_ready {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let fl = match pre {
                Some(f) => Some(f),
                None => self
                    .ssd_pool
                    .as_ref()
                    .and_then(|p| p.submit_read(final_meta.start_block, final_meta.n_blocks).ok()),
            };
            (final_meta, fl)
        };

        let page_buf = match flight {
            Some(fl) => match fl.finish() {
                Ok(b) => b,
                Err(_) => {
                    self.misses.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            },
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };

        let plen = meta.payload_bytes as usize;
        if plen > page_buf.len() || fast_checksum_64(&page_buf[..plen]) != meta.checksum {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        self.blocks_read
            .fetch_add(meta.n_blocks as u64, Ordering::Relaxed);
        match decode_bundle(&page_buf[..plen]) {
            Ok(decoded) => {
                let page_bytes = meta.n_blocks as usize * MFLASHKV_BLOCK_BYTES;
                let bundle = Arc::new(decoded);
                if self.cfg.ram_budget_bytes >= page_bytes {
                    let mut g = self.inner.lock().unwrap();
                    if g.entries.iter().any(|e| e.id == meta.id)
                        && !g.ram_bundles.contains_key(&meta.id)
                    {
                        Self::insert_ram_bundle_locked(
                            &mut g,
                            self.cfg.ram_budget_bytes,
                            meta.id,
                            Arc::clone(&bundle),
                            page_bytes,
                        );
                    }
                }
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(bundle)
            }
            Err(_) => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    pub fn load_longest_prefix(
        &self,
        salt: u64,
        prompt_ids: &[i32],
        need_mtp: bool,
        need_ubt: bool,
    ) -> Option<(StdPrefixSnap, Option<UbtPrefixSnap>, Option<MtpPrefixSnap>)> {
        self.load_longer_prefix(salt, prompt_ids, 0, need_mtp, need_ubt)
    }

    pub fn load_longer_prefix(
        &self,
        salt: u64,
        prompt_ids: &[i32],
        min_tokens: usize,
        need_mtp: bool,
        need_ubt: bool,
    ) -> Option<(StdPrefixSnap, Option<UbtPrefixSnap>, Option<MtpPrefixSnap>)> {
        let b = self.load_longer_bundle(salt, prompt_ids, min_tokens, need_mtp, need_ubt)?;
        Some((b.target.clone(), b.ubt.clone(), b.mtp.clone()))
    }

    fn save_manifest(
        path: &Path,
        entries: &[EntryMeta],
        next_ssd_block: u64,
        next_id: u64,
    ) -> Result<()> {
        let mut out = Vec::with_capacity(4096);
        out.extend_from_slice(&MANIFEST_MAGIC);
        push_u32(&mut out, MFLASHKV_VER);
        push_u64(&mut out, next_ssd_block);
        push_u64(&mut out, next_id);
        let ssd_entries: Vec<&EntryMeta> = entries
            .iter()
            .filter(|e| e.tier == StoreTier::Ssd && e.ssd_ready)
            .collect();
        push_u32(&mut out, ssd_entries.len() as u32);
        for e in ssd_entries {
            push_u64(&mut out, e.id);
            push_u64(&mut out, e.model_fp);
            push_u64(&mut out, e.salt);
            push_i32s(&mut out, &e.tokens);
            out.push(e.has_ubt as u8);
            out.push(e.has_mtp as u8);
            push_u64(&mut out, e.start_block);
            push_u32(&mut out, e.n_blocks);
            push_u64(&mut out, e.payload_bytes);
            push_u64(&mut out, e.checksum);
            push_u64(&mut out, e.lru_tick);
        }
        let tmp = path.with_extension("bin.tmp");
        {
            let mut f = File::create(&tmp)?;
            f.write_all(&out)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn load_manifest(path: &Path, model_fp: u64) -> Result<(Vec<EntryMeta>, u64, u64)> {
        let mut raw = Vec::new();
        File::open(path)?.read_to_end(&mut raw)?;
        if raw.len() < 28 || raw[0..4] != MANIFEST_MAGIC {
            bail!("invalid mflashkv manifest");
        }
        let mut c = Cursor {
            buf: &raw,
            pos: 4,
        };
        let ver = c.read_u32()?;
        if ver != MFLASHKV_VER {
            bail!("unsupported manifest version {ver}");
        }
        let next_ssd_block = c.read_u64()?;
        let next_id = c.read_u64()?;
        let n = c.read_u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let e = EntryMeta {
                id: c.read_u64()?,
                model_fp: c.read_u64()?,
                salt: c.read_u64()?,
                tokens: c.read_i32s()?,
                has_ubt: c.read_u8()? != 0,
                has_mtp: c.read_u8()? != 0,
                tier: StoreTier::Ssd,
                start_block: c.read_u64()?,
                n_blocks: c.read_u32()?,
                payload_bytes: c.read_u64()?,
                checksum: c.read_u64()?,
                lru_tick: c.read_u64()?,
                ssd_ready: true,
            };
            if e.model_fp == model_fp {
                out.push(e);
            }
        }
        Ok((out, next_ssd_block, next_id.max(1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snap(tokens: Vec<i32>, payload_len: usize) -> StdPrefixSnap {
        StdPrefixSnap {
            tokens,
            kv_in_place: false,
            kv_k: vec![vec![0x5a; payload_len]],
            kv_v: vec![vec![0xa5; payload_len]],
            conv_states: vec![Some(vec![1, 2, 3, 4])],
            gdn_ssm_states: vec![None],
            ple_prev_tokens: vec![7, 8],
            ple_conv_states: vec![],
            last_hid_host: vec![0x11; 64],
            loop_kv_k: vec![],
            loop_kv_v: vec![],
            loop_conv: vec![],
            loop_gdn: vec![],
            qsa_k_raw: vec![],
            qsa_k_pool: vec![],
            qsa_k_pool_s: vec![],
        }
    }

    #[test]
    fn mflashkv_ram_tier_roundtrip_and_longer_prefix_match() {
        let cfg = MFlashKvConfig {
            ssd_dir: None,
            ram_budget_bytes: 1024 * 1024,
            ssd_budget_bytes: 0,
            num_links: 2,
            native_lib: None,
        };
        let fp = compute_model_fingerprint("test-model", 40, 2048, 2, 256, 0, true, false);
        let store = MFlashKvStore::open(cfg, fp).unwrap();
        let short_toks: Vec<i32> = (0..128).collect();
        let long_toks: Vec<i32> = (0..384).collect();
        let short_snap = dummy_snap(short_toks.clone(), 5000);
        let long_snap = dummy_snap(long_toks.clone(), 9000);
        let ubt_s = UbtPrefixSnap {
            ctx_len: 128,
            kv_in_place: false,
            kv_layers: vec![(vec![9; 256], vec![3; 256])],
        };
        let ubt_l = UbtPrefixSnap {
            ctx_len: 384,
            kv_in_place: false,
            kv_layers: vec![(vec![7; 512], vec![5; 512])],
        };
        store
            .put_snapshot(42, &short_snap, Some(&ubt_s), None)
            .unwrap();
        store
            .put_snapshot(42, &long_snap, Some(&ubt_l), None)
            .unwrap();

        let mut query = long_toks.clone();
        query.extend(384..420);
        assert!(store.has_longer_prefix(42, &query, 128, false, true));
        assert!(!store.has_longer_prefix(42, &query, 384, false, true));
        let (got_t, got_u, got_m) = store
            .load_longer_prefix(42, &query, 128, false, true)
            .unwrap();
        assert_eq!(got_t.tokens, long_toks);
        assert_eq!(got_t.kv_k[0], vec![0x5a; 9000]);
        assert_eq!(got_u.unwrap().ctx_len, 384);
        assert!(got_m.is_none());
        let st = store.stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.backend, "ram-4k");
    }

    #[test]
    fn mflashkv_ssd_drop_flush_prefetch_ram_promotion_and_span_reuse() {
        let dir = std::env::temp_dir().join(format!("rad_mflashkv_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = MFlashKvConfig {
            ssd_dir: Some(dir.clone()),
            ram_budget_bytes: 512 * 1024,
            ssd_budget_bytes: 16 * 1024 * 1024,
            num_links: 2,
            native_lib: None,
        };
        let fp = compute_model_fingerprint("ssd-model", 40, 2048, 2, 256, 0, false, false);
        let toks: Vec<i32> = (10..110).collect();
        {
            let store = MFlashKvStore::open(cfg.clone(), fp).unwrap();
            let snap = dummy_snap(toks.clone(), 6000);
            store.put_snapshot(0, &snap, None, None).unwrap();
        }
        {
            let store = MFlashKvStore::open(cfg, fp).unwrap();
            let mut query = toks.clone();
            query.extend(200..220);
            assert!(store.submit_prefetch(0, &query, false, false));
            let (got_t, _, _) = store.load_longest_prefix(0, &query, false, false).unwrap();
            assert_eq!(got_t.tokens, toks);
            assert_eq!(got_t.kv_v[0], vec![0xa5; 6000]);
            let st1 = store.stats();
            assert_eq!(st1.lookahead_hits, 1);
            assert_eq!(st1.backend, "ram+nvme-4k");
            assert!(st1.ram_used_bytes > 0);
            let (got_t2, _, _) = store.load_longest_prefix(0, &query, false, false).unwrap();
            assert_eq!(got_t2.tokens, toks);
            let st2 = store.stats();
            assert_eq!(st2.hits, 2);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mflashkv_long_context_115k_zero_copy_and_superseded_turn_cleanup() {
        let cfg = MFlashKvConfig {
            ssd_dir: None,
            ram_budget_bytes: 32 * 1024 * 1024,
            ssd_budget_bytes: 0,
            num_links: 2,
            native_lib: None,
        };
        let fp = compute_model_fingerprint("qwen4-115k", 40, 2048, 2, 256, 0, false, true);
        let store = MFlashKvStore::open(cfg, fp).unwrap();
        let a_t1: Vec<i32> = (0..115_530).collect();
        let mut a_t2 = a_t1.clone();
        a_t2.extend(115_530..115_590);
        let c_toks: Vec<i32> = (500_000..528_925).collect();

        let mtp1 = MtpPrefixSnap {
            mtp_pos: 115_529,
            k_bytes: vec![0x33; 4096],
            v_bytes: vec![0x44; 4096],
            qsa_k_raw: vec![0x55; 128],
            qsa_k_pool: vec![0x66; 256],
            qsa_k_pool_s: vec![0x77; 64],
        };
        let b1 = Arc::new(SnapBundle {
            target: dummy_snap(a_t1.clone(), 8192),
            ubt: None,
            mtp: Some(mtp1.clone()),
        });
        let enc1 = encode_bundle_with_cap(&b1.target, b1.ubt.as_ref(), b1.mtp.as_ref(), b1.encoded_byte_size());
        assert_eq!(b1.encoded_byte_size(), enc1.len());

        store.put_bundle(0, Arc::clone(&b1)).unwrap();
        let mut q_a2 = a_t2.clone();
        q_a2.push(999_999);
        let hit1 = store.load_longer_bundle(0, &q_a2, 0, true, false).unwrap();
        assert!(Arc::ptr_eq(&hit1, &b1));
        assert_eq!(hit1.target.tokens.len(), 115_530);

        let b_c = Arc::new(SnapBundle {
            target: dummy_snap(c_toks.clone(), 4096),
            ubt: None,
            mtp: Some(mtp1.clone()),
        });
        store.put_bundle(0, b_c).unwrap();
        let b2 = Arc::new(SnapBundle {
            target: dummy_snap(a_t2.clone(), 8192),
            ubt: None,
            mtp: Some(mtp1),
        });
        store.put_bundle(0, Arc::clone(&b2)).unwrap();

        let st = store.stats();
        assert_eq!(st.entries, 2);
        let mut q_a3 = a_t2.clone();
        q_a3.extend(115_590..115_621);
        let hit2 = store.load_longer_bundle(0, &q_a3, 0, true, false).unwrap();
        assert!(Arc::ptr_eq(&hit2, &b2));
        assert_eq!(hit2.target.tokens.len(), 115_590);
    }
}
