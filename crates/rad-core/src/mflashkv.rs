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
const MFLASHKV_VER: u32 = 1;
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

impl Default for MFlashKvConfig {
    fn default() -> Self {
        let ssd_dir = std::env::var("RAD_MFLASHKV_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let ram_mb = std::env::var("RAD_MFLASHKV_RAM_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1024);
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
    Write {
        start_block: u64,
        buf: Vec<u8>,
        reply: mpsc::Sender<Result<Vec<u8>>>,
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

    fn try_finish(&self) -> Option<Result<Vec<u8>>> {
        match self.rx.try_recv() {
            Ok(res) => Some(res),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Some(Err(anyhow::anyhow!("mflashkv link disconnected")))
            }
        }
    }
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
                            IoCmd::Write {
                                start_block,
                                buf,
                                reply,
                            } => {
                                let off = start_block * MFLASHKV_BLOCK_BYTES as u64;
                                let res = write_all_at_os(&file, off, &buf).map(|()| Vec::new());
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

    fn submit_write(&self, start_block: u64, padded_buf: Vec<u8>) -> Result<IoFlight> {
        let n_blocks = (padded_buf.len() / MFLASHKV_BLOCK_BYTES) as u32;
        let idx = (self.rr.fetch_add(1, Ordering::Relaxed) as usize) % self.txs.len();
        let (rtx, rrx) = mpsc::channel();
        self.txs[idx]
            .send(IoCmd::Write {
                start_block,
                buf: padded_buf,
                reply: rtx,
            })
            .map_err(|_| anyhow::anyhow!("mflashkv submit_write failed"))?;
        Ok(IoFlight { rx: rrx, n_blocks })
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
    ram_pages: HashMap<u64, Vec<u8>>,
    free_ssd_spans: Vec<(u64, u32)>,
    next_ssd_block: u64,
    next_id: u64,
    tick: u64,
    ram_used_bytes: usize,
    ssd_used_bytes: u64,
    prefetch: Option<(u64, IoFlight)>,
    pending_writes: Vec<(u64, IoFlight)>,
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

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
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

fn encode_bundle(
    target: &StdPrefixSnap,
    ubt: Option<&UbtPrefixSnap>,
    mtp: Option<&MtpPrefixSnap>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(MFLASHKV_BLOCK_BYTES * 4);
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

fn decode_bundle(
    payload: &[u8],
) -> Result<(StdPrefixSnap, Option<UbtPrefixSnap>, Option<MtpPrefixSnap>)> {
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
    Ok((target, ubt, mtp))
}

fn pad_to_4k(mut data: Vec<u8>) -> Vec<u8> {
    let rem = data.len() % MFLASHKV_BLOCK_BYTES;
    if rem != 0 {
        data.resize(data.len() + (MFLASHKV_BLOCK_BYTES - rem), 0u8);
    } else if data.is_empty() {
        data.resize(MFLASHKV_BLOCK_BYTES, 0u8);
    }
    data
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
                ram_pages: HashMap::new(),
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

    pub fn clear(&self) {
        let pending: Vec<(u64, IoFlight)> = {
            let mut g = self.inner.lock().unwrap();
            g.prefetch = None;
            g.entries.clear();
            g.ram_pages.clear();
            g.free_ssd_spans.clear();
            g.next_ssd_block = 0;
            g.ram_used_bytes = 0;
            g.ssd_used_bytes = 0;
            g.manifest_dirty = false;
            g.pending_writes.drain(..).collect()
        };
        for (_, w) in pending {
            let _ = w.finish();
        }
        if let Some(ref mp) = self.manifest_path {
            let _ = std::fs::remove_file(mp);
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
        let mut finished_ok = Vec::new();
        let mut finished_err = Vec::new();
        for (eid, fl) in g.pending_writes.drain(..) {
            match fl.try_finish() {
                Some(Ok(_)) => finished_ok.push(eid),
                Some(Err(_)) => finished_err.push(eid),
                None => still_pending.push((eid, fl)),
            }
        }
        g.pending_writes = still_pending;
        for eid in finished_ok {
            if let Some(e) = g.entries.iter_mut().find(|e| e.id == eid) {
                e.ssd_ready = true;
                g.manifest_dirty = true;
            }
        }
        for eid in finished_err {
            if let Some(pos) = g.entries.iter().position(|e| e.id == eid) {
                let bad = g.entries.remove(pos);
                g.ssd_used_bytes = g
                    .ssd_used_bytes
                    .saturating_sub(bad.n_blocks as u64 * MFLASHKV_BLOCK_BYTES as u64);
                push_free_span_coalesced(&mut g.free_ssd_spans, bad.start_block, bad.n_blocks);
            }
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
        let writes: Vec<(u64, IoFlight)> = {
            let mut g = self.inner.lock().unwrap();
            g.pending_writes.drain(..).collect()
        };
        let mut ok_ids = Vec::with_capacity(writes.len());
        let mut err_ids = Vec::new();
        for (eid, w) in writes {
            if w.finish().is_ok() {
                ok_ids.push(eid);
            } else {
                err_ids.push(eid);
            }
        }
        if !ok_ids.is_empty() {
            if let Some(ref pool) = self.ssd_pool {
                let _ = pool.sync_data();
            }
        }
        let mut g = self.inner.lock().unwrap();
        for eid in ok_ids {
            if let Some(e) = g.entries.iter_mut().find(|e| e.id == eid) {
                e.ssd_ready = true;
                g.manifest_dirty = true;
            }
        }
        for eid in err_ids {
            if let Some(pos) = g.entries.iter().position(|e| e.id == eid) {
                let bad = g.entries.remove(pos);
                g.ssd_used_bytes = g
                    .ssd_used_bytes
                    .saturating_sub(bad.n_blocks as u64 * MFLASHKV_BLOCK_BYTES as u64);
                push_free_span_coalesced(&mut g.free_ssd_spans, bad.start_block, bad.n_blocks);
            }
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
            if let Some(b) = g.ram_pages.remove(&ev.id) {
                g.ram_used_bytes = g.ram_used_bytes.saturating_sub(b.len());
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

    fn insert_ram_page_locked(g: &mut StoreInner, ram_budget: usize, id: u64, buf: Vec<u8>) {
        let page_bytes = buf.len();
        if ram_budget == 0 || page_bytes > ram_budget {
            return;
        }
        while g.ram_used_bytes + page_bytes > ram_budget {
            let ev_id = g
                .entries
                .iter()
                .filter(|e| e.id != id && g.ram_pages.contains_key(&e.id))
                .min_by_key(|e| e.lru_tick)
                .map(|e| e.id);
            if let Some(eid) = ev_id {
                if let Some(b) = g.ram_pages.remove(&eid) {
                    g.ram_used_bytes = g.ram_used_bytes.saturating_sub(b.len());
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
            g.ram_pages.insert(id, buf);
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
        let raw = encode_bundle(target, ubt, mtp);
        let payload_bytes = raw.len() as u64;
        let checksum = fnv1a_64(&raw);
        let padded = pad_to_4k(raw);
        let n_blocks = (padded.len() / MFLASHKV_BLOCK_BYTES) as u32;
        let page_bytes = padded.len();

        let mut g = self.inner.lock().unwrap();
        Self::reap_finished_writes_locked(&mut g, self.manifest_path.as_deref());
        if g.pending_writes.len() >= 16 {
            let drained: Vec<(u64, IoFlight)> = g.pending_writes.drain(..).collect();
            drop(g);
            let mut ok_ids = Vec::with_capacity(drained.len());
            for (eid, w) in drained {
                if w.finish().is_ok() {
                    ok_ids.push(eid);
                }
            }
            g = self.inner.lock().unwrap();
            for eid in ok_ids {
                if let Some(e) = g.entries.iter_mut().find(|e| e.id == eid) {
                    e.ssd_ready = true;
                    g.manifest_dirty = true;
                }
            }
        }
        if let Some(pos) = g.entries.iter().position(|e| {
            e.model_fp == self.model_fp
                && e.salt == salt
                && e.tokens == target.tokens
                && e.has_ubt == ubt.is_some()
                && e.has_mtp == mtp.is_some()
        }) {
            let old = g.entries.remove(pos);
            if let Some(b) = g.ram_pages.remove(&old.id) {
                g.ram_used_bytes = g.ram_used_bytes.saturating_sub(b.len());
            }
            if old.tier == StoreTier::Ssd {
                g.ssd_used_bytes = g
                    .ssd_used_bytes
                    .saturating_sub(old.n_blocks as u64 * MFLASHKV_BLOCK_BYTES as u64);
                push_free_span_coalesced(&mut g.free_ssd_spans, old.start_block, old.n_blocks);
                g.manifest_dirty = true;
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
                    Self::insert_ram_page_locked(
                        &mut g,
                        self.cfg.ram_budget_bytes,
                        id,
                        padded.clone(),
                    );
                }
                let fl = pool.submit_write(start_block, padded)?;
                g.pending_writes.push((id, fl));
                g.ssd_used_bytes += page_bytes as u64;
                self.blocks_written
                    .fetch_add(n_blocks as u64, Ordering::Relaxed);
                g.entries.push(EntryMeta {
                    id,
                    model_fp: self.model_fp,
                    salt,
                    tokens: target.tokens.clone(),
                    has_ubt: ubt.is_some(),
                    has_mtp: mtp.is_some(),
                    tier: StoreTier::Ssd,
                    start_block,
                    n_blocks,
                    payload_bytes,
                    checksum,
                    lru_tick: tick,
                    ssd_ready: false,
                });
                return Ok(());
            }
        }

        if self.cfg.ram_budget_bytes >= page_bytes {
            Self::insert_ram_page_locked(&mut g, self.cfg.ram_budget_bytes, id, padded);
            if g.ram_pages.contains_key(&id) {
                self.blocks_written
                    .fetch_add(n_blocks as u64, Ordering::Relaxed);
                g.entries.push(EntryMeta {
                    id,
                    model_fp: self.model_fp,
                    salt,
                    tokens: target.tokens.clone(),
                    has_ubt: ubt.is_some(),
                    has_mtp: mtp.is_some(),
                    tier: StoreTier::Ram,
                    start_block: 0,
                    n_blocks,
                    payload_bytes,
                    checksum,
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
        if g.ram_pages.contains_key(&meta.id) || meta.tier != StoreTier::Ssd || !meta.ssd_ready {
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
        let (meta, ram_hit, flight) = {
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
            if let Some(buf) = g.ram_pages.get(&meta.id) {
                (meta, Some(buf.clone()), None)
            } else {
                let pending_w: Vec<(u64, IoFlight)> = g.pending_writes.drain(..).collect();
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
                if !pending_w.is_empty() {
                    let mut ok_ids = Vec::with_capacity(pending_w.len());
                    for (eid, w) in pending_w {
                        if w.finish().is_ok() {
                            ok_ids.push(eid);
                        }
                    }
                    let mut g2 = self.inner.lock().unwrap();
                    for eid in ok_ids {
                        if let Some(e) = g2.entries.iter_mut().find(|e| e.id == eid) {
                            e.ssd_ready = true;
                            g2.manifest_dirty = true;
                        }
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
                }
                let fl = match pre {
                    Some(f) => Some(f),
                    None => self
                        .ssd_pool
                        .as_ref()
                        .and_then(|p| p.submit_read(meta.start_block, meta.n_blocks).ok()),
                };
                (meta, None, fl)
            }
        };

        let from_ssd = ram_hit.is_none();
        let page_buf = match (ram_hit, flight) {
            (Some(b), _) => b,
            (None, Some(fl)) => match fl.finish() {
                Ok(b) => b,
                Err(_) => {
                    self.misses.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            },
            _ => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };

        let plen = meta.payload_bytes as usize;
        if plen > page_buf.len() || fnv1a_64(&page_buf[..plen]) != meta.checksum {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        self.blocks_read
            .fetch_add(meta.n_blocks as u64, Ordering::Relaxed);
        match decode_bundle(&page_buf[..plen]) {
            Ok(bundle) => {
                if from_ssd && self.cfg.ram_budget_bytes >= page_buf.len() {
                    let mut g = self.inner.lock().unwrap();
                    if g.entries.iter().any(|e| e.id == meta.id) && !g.ram_pages.contains_key(&meta.id)
                    {
                        Self::insert_ram_page_locked(
                            &mut g,
                            self.cfg.ram_budget_bytes,
                            meta.id,
                            page_buf,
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
}
