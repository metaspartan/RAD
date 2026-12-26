use anyhow::{anyhow, Result};
use rad_cuda::comm::Tp2Comm;
use rad_cuda::CudaBuf;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock};
use tokenizers::normalizers::{Lowercase, NormalizerWrapper, Replace, Sequence, StripAccents, NFD, NFKC};
use tokenizers::{Normalizer, NormalizedString, Tokenizer};
use crate::safetensors::SafetensorsIndex;
use crate::weights::{load_f32_buf_replicated, Exl3Linear};

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    fn rad_uring_open(max_entries: u32, buf_bytes: usize) -> *mut core::ffi::c_void;
    fn rad_uring_buf_ptr(handle: *mut core::ffi::c_void) -> *mut u8;
    fn rad_uring_read_fixed_batch(
        handle: *mut core::ffi::c_void,
        fds: *const i32,
        offsets: *const u64,
        lens: *const u32,
        buf_offs: *const u32,
        count: u32,
    ) -> i32;
    fn rad_uring_close(handle: *mut core::ffi::c_void);
}

const URING_MAX_QD: usize = 1024;
const URING_BUF_BYTES: usize = 4 * 1024 * 1024;
const QUICK_URING_MAX_QD: usize = 1024;
const QUICK_URING_BUF_BYTES: usize = 4 * 1024 * 1024;

struct QuickUring {
    handle: *mut core::ffi::c_void,
    buf: *mut u8,
    buf_bytes: usize,
    fds: Vec<i32>,
    offsets: Vec<u64>,
    lens: Vec<u32>,
    buf_offs: Vec<u32>,
    sorted: Vec<(u64, usize)>,
    w_runs: Vec<(usize, usize, u64, usize)>,
    s_runs: Vec<(usize, usize, u64, usize)>,
}

unsafe impl Send for QuickUring {}

impl QuickUring {
    fn new() -> Self {
        let want_uring = std::env::var("RAD_ENGRAM_NO_URING").map(|v| v != "1").unwrap_or(true);
        let (handle, buf) = if want_uring {
            let h = unsafe { rad_uring_open(QUICK_URING_MAX_QD as u32, QUICK_URING_BUF_BYTES) };
            let bp = if h.is_null() { std::ptr::null_mut() } else { unsafe { rad_uring_buf_ptr(h) } };
            (h, bp)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        Self {
            handle,
            buf,
            buf_bytes: QUICK_URING_BUF_BYTES,
            fds: Vec::with_capacity(QUICK_URING_MAX_QD),
            offsets: Vec::with_capacity(QUICK_URING_MAX_QD),
            lens: Vec::with_capacity(QUICK_URING_MAX_QD),
            buf_offs: Vec::with_capacity(QUICK_URING_MAX_QD),
            sorted: Vec::with_capacity(QUICK_URING_MAX_QD),
            w_runs: Vec::with_capacity(QUICK_URING_MAX_QD),
            s_runs: Vec::with_capacity(QUICK_URING_MAX_QD),
        }
    }

    fn read_small(
        &mut self,
        shard: &EngramShardFile,
        rids: &[u64],
        out: &mut [(u64, [u8; 256], [u8; 8])],
    ) -> bool {
        let n = rids.len();
        if n == 0 {
            return true;
        }
        if self.handle.is_null() || self.buf.is_null() || !shard.is_direct || n > QUICK_URING_MAX_QD {
            return false;
        }
        let fd = shard.file.as_raw_fd();
        let align = shard.dio_align.max(512);
        let mask = align - 1;
        self.sorted.clear();
        for (i, &rid) in rids.iter().enumerate() {
            self.sorted.push((rid, i));
        }
        self.sorted.sort_unstable_by_key(|x| x.0);
        self.fds.clear();
        self.offsets.clear();
        self.lens.clear();
        self.buf_offs.clear();
        self.w_runs.clear();
        self.s_runs.clear();
        let mut cur_buf = 0usize;
        let mut rs = 0usize;
        while rs < n {
            let page_off = (shard.weight_base + self.sorted[rs].0 * 256) & !mask;
            let mut re = rs + 1;
            while re < n {
                let off_next = shard.weight_base + self.sorted[re].0 * 256;
                if (off_next & !mask) != page_off {
                    break;
                }
                re += 1;
            }
            let last_rid = self.sorted[re - 1].0;
            let end_off = shard.weight_base + last_rid * 256 + 256;
            let need = ((end_off - page_off + mask) & !mask) as usize;
            if self.fds.len() >= QUICK_URING_MAX_QD || cur_buf + need > self.buf_bytes {
                return false;
            }
            self.fds.push(fd);
            self.offsets.push(page_off);
            self.lens.push(need as u32);
            self.buf_offs.push(cur_buf as u32);
            self.w_runs.push((rs, re, page_off, cur_buf));
            cur_buf += need;
            rs = re;
        }
        let mut srs = 0usize;
        while srs < n {
            let page_off = (shard.scale_base + self.sorted[srs].0 * 8) & !mask;
            let mut sre = srs + 1;
            while sre < n {
                let off_next = shard.scale_base + self.sorted[sre].0 * 8;
                if (off_next & !mask) != page_off {
                    break;
                }
                sre += 1;
            }
            let last_rid = self.sorted[sre - 1].0;
            let end_off = shard.scale_base + last_rid * 8 + 8;
            let need = ((end_off - page_off + mask) & !mask) as usize;
            if self.fds.len() >= QUICK_URING_MAX_QD || cur_buf + need > self.buf_bytes {
                return false;
            }
            self.fds.push(fd);
            self.offsets.push(page_off);
            self.lens.push(need as u32);
            self.buf_offs.push(cur_buf as u32);
            self.s_runs.push((srs, sre, page_off, cur_buf));
            cur_buf += need;
            srs = sre;
        }
        let rc = unsafe {
            rad_uring_read_fixed_batch(
                self.handle,
                self.fds.as_ptr(),
                self.offsets.as_ptr(),
                self.lens.as_ptr(),
                self.buf_offs.as_ptr(),
                self.fds.len() as u32,
            )
        };
        if rc != 0 {
            return false;
        }
        let reg_slice = unsafe { std::slice::from_raw_parts(self.buf, self.buf_bytes) };
        for &(start, end, page_off, bo) in &self.w_runs {
            for idx in start..end {
                let (rid, orig_i) = self.sorted[idx];
                let lead = (shard.weight_base + rid * 256 - page_off) as usize;
                out[orig_i].0 = rid;
                out[orig_i].1.copy_from_slice(&reg_slice[bo + lead..bo + lead + 256]);
            }
        }
        for &(start, end, page_off, bo) in &self.s_runs {
            for idx in start..end {
                let (rid, orig_i) = self.sorted[idx];
                let lead = (shard.scale_base + rid * 8 - page_off) as usize;
                out[orig_i].2.copy_from_slice(&reg_slice[bo + lead..bo + lead + 8]);
            }
        }
        true
    }
}

impl Drop for QuickUring {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { rad_uring_close(self.handle) };
            self.handle = std::ptr::null_mut();
            self.buf = std::ptr::null_mut();
        }
    }
}

const POSIX_FADV_RANDOM: i32 = 1;
const CACHE_BUCKETS: usize = 256;

#[cfg(target_arch = "aarch64")]
const O_DIRECT_FLAG: i32 = 0x10000;
#[cfg(not(target_arch = "aarch64"))]
const O_DIRECT_FLAG: i32 = 0x4000;

#[repr(C, align(4096))]
struct AlignedIoBuf([u8; 8192]);

fn read_exact_aligned(file: &File, is_direct: bool, dio_align: u64, off: u64, dst: &mut [u8], buf: &mut AlignedIoBuf) -> std::io::Result<()> {
    if !is_direct {
        return file.read_exact_at(dst, off);
    }
    let mask = dio_align - 1;
    let a_off = off & !mask;
    let lead = (off - a_off) as usize;
    let end = lead + dst.len();
    let need = ((end as u64 + mask) & !mask) as usize;
    let mut got = 0usize;
    while got < end {
        let n = file.read_at(&mut buf.0[got..need], a_off + got as u64)?;
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "engram direct eof"));
        }
        got += n;
    }
    dst.copy_from_slice(&buf.0[lead..end]);
    Ok(())
}

const LAYER_MULTS: [[i64; 4]; 2] = [
    [76632096046245, 4839876093313, 35959672319349, 73987337458391],
    [67716810739261, 51510806800915, 30921347202721, 82619226485591],
];

pub struct EngramLayerWeights {
    pub layer_id: usize,
    pub table_idx: usize,
    pub k_weight: CudaBuf,
    pub q_weight: CudaBuf,
    pub wkv: Exl3Linear,
}

struct EngramShardFile {
    file: File,
    scale_file: File,
    is_direct: bool,
    dio_align: u64,
    weight_base: u64,
    scale_base: u64,
    primes: [i64; 24],
    offsets: [i64; 24],
    mults: [i64; 4],
}

#[derive(Clone)]
struct CacheSlot {
    tag: u64,
    w: [u8; 256],
    s: [u8; 8],
}

struct TableRowCache {
    buckets: Vec<RwLock<Vec<CacheSlot>>>,
    slot_mask: usize,
    enabled: bool,
}

impl TableRowCache {
    fn new(total_slots: usize) -> Self {
        if total_slots < CACHE_BUCKETS {
            return Self {
                buckets: Vec::new(),
                slot_mask: 0,
                enabled: false,
            };
        }
        let per_bucket = (total_slots / CACHE_BUCKETS).next_power_of_two();
        let mut buckets = Vec::with_capacity(CACHE_BUCKETS);
        for _ in 0..CACHE_BUCKETS {
            buckets.push(RwLock::new(vec![
                CacheSlot {
                    tag: 0,
                    w: [0u8; 256],
                    s: [0u8; 8],
                };
                per_bucket
            ]));
        }
        Self {
            buckets,
            slot_mask: per_bucket - 1,
            enabled: true,
        }
    }

    #[inline]
    fn locate(&self, row_id: u64) -> (usize, usize) {
        let h = row_id.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (row_id >> 29);
        let b = (h as usize) & (CACHE_BUCKETS - 1);
        let s = ((h >> 8) as usize) & self.slot_mask;
        (b, s)
    }

    fn get(&self, row_id: u64, w_out: &mut [u8; 256], s_out: &mut [u8; 8]) -> bool {
        if !self.enabled {
            return false;
        }
        let (b, s) = self.locate(row_id);
        let guard = self.buckets[b].read().unwrap();
        let slot = &guard[s];
        if slot.tag == row_id + 1 {
            w_out.copy_from_slice(&slot.w);
            s_out.copy_from_slice(&slot.s);
            true
        } else {
            false
        }
    }

    fn insert_batch(&self, items: &[(u64, [u8; 256], [u8; 8])]) {
        if !self.enabled || items.is_empty() {
            return;
        }
        if items.len() <= 64 {
            for &(rid, ref w, ref sc) in items {
                let (b, s) = self.locate(rid);
                let mut guard = self.buckets[b].write().unwrap();
                guard[s].tag = rid + 1;
                guard[s].w.copy_from_slice(w);
                guard[s].s.copy_from_slice(sc);
            }
            return;
        }
        let mut by_bucket: Vec<Vec<(usize, usize)>> = vec![Vec::new(); CACHE_BUCKETS];
        for (idx, &(rid, _, _)) in items.iter().enumerate() {
            let (b, s) = self.locate(rid);
            by_bucket[b].push((s, idx));
        }
        for (b, list) in by_bucket.into_iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let mut guard = self.buckets[b].write().unwrap();
            for (s, idx) in list {
                let (rid, ref w, ref sc) = items[idx];
                guard[s].tag = rid + 1;
                guard[s].w.copy_from_slice(w);
                guard[s].s.copy_from_slice(sc);
            }
        }
    }
}

struct PageRun {
    start: usize,
    end: usize,
    page_off: u64,
}

struct IoBatch {
    file_ptr: usize,
    scale_file_ptr: usize,
    is_direct: bool,
    dio_align: u64,
    weight_base: u64,
    scale_base: u64,
    rids_ptr: usize,
    runs_ptr: usize,
    n_runs: usize,
    out_ptr: usize,
    n_items: usize,
    cursor: AtomicUsize,
    done: AtomicUsize,
    failed: AtomicBool,
}

struct IoPoolState {
    gen: u64,
    shutdown: bool,
    batch: Option<Arc<IoBatch>>,
}

struct EngramIoPool {
    state: Arc<(Mutex<IoPoolState>, Condvar)>,
    done_cv: Arc<(Mutex<bool>, Condvar)>,
    n_workers: usize,
    workers: Vec<std::thread::JoinHandle<()>>,
    uring: *mut core::ffi::c_void,
    uring_buf: *mut u8,
}

unsafe impl Send for EngramIoPool {}

impl EngramIoPool {
    fn new(n_workers: usize) -> Self {
        let state = Arc::new((
            Mutex::new(IoPoolState {
                gen: 0,
                shutdown: false,
                batch: None,
            }),
            Condvar::new(),
        ));
        let done_cv = Arc::new((Mutex::new(false), Condvar::new()));
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let st = Arc::clone(&state);
            let dcv = Arc::clone(&done_cv);
            workers.push(std::thread::spawn(move || {
                let mut last_gen = 0u64;
                let mut abuf = AlignedIoBuf([0u8; 8192]);
                loop {
                    let batch = {
                        let (lock, cv) = &*st;
                        let mut g = lock.lock().unwrap();
                        while g.gen == last_gen && !g.shutdown {
                            g = cv.wait(g).unwrap();
                        }
                        if g.shutdown {
                            return;
                        }
                        last_gen = g.gen;
                        g.batch.clone()
                    };
                    if let Some(b) = batch {
                        let file = unsafe { &*(b.file_ptr as *const File) };
                        let scale_file = unsafe { &*(b.scale_file_ptr as *const File) };
                        let rids = unsafe { std::slice::from_raw_parts(b.rids_ptr as *const u64, b.n_items) };
                        let runs = unsafe { std::slice::from_raw_parts(b.runs_ptr as *const PageRun, b.n_runs) };
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                b.out_ptr as *mut (u64, [u8; 256], [u8; 8]),
                                b.n_items,
                            )
                        };
                        loop {
                            let ridx = b.cursor.fetch_add(1, Ordering::Relaxed);
                            if ridx >= b.n_runs {
                                break;
                            }
                            let run = &runs[ridx];
                            if !b.failed.load(Ordering::Relaxed) {
                                let last_rid = rids[run.end - 1];
                                let end_off = b.weight_base + last_rid * 256 + 256;
                                let mask = b.dio_align - 1;
                                let need = ((end_off - run.page_off + mask) & !mask) as usize;
                                let mut ok = true;
                                if b.is_direct && need <= abuf.0.len() {
                                    let mut got = 0usize;
                                    while got < need {
                                        match file.read_at(&mut abuf.0[got..need], run.page_off + got as u64) {
                                            Ok(0) | Err(_) => {
                                                ok = false;
                                                break;
                                            }
                                            Ok(n) => got += n,
                                        }
                                    }
                                    if ok {
                                        for idx in run.start..run.end {
                                            let rid = rids[idx];
                                            let lead = (b.weight_base + rid * 256 - run.page_off) as usize;
                                            let mut wbuf = [0u8; 256];
                                            wbuf.copy_from_slice(&abuf.0[lead..lead + 256]);
                                            let mut sbuf = [0u8; 8];
                                            if scale_file.read_exact_at(&mut sbuf, b.scale_base + rid * 8).is_err() {
                                                ok = false;
                                                break;
                                            }
                                            out[idx] = (rid, wbuf, sbuf);
                                        }
                                    }
                                } else {
                                    for idx in run.start..run.end {
                                        let rid = rids[idx];
                                        let mut wbuf = [0u8; 256];
                                        let mut sbuf = [0u8; 8];
                                        if read_exact_aligned(file, b.is_direct, b.dio_align, b.weight_base + rid * 256, &mut wbuf, &mut abuf).is_err()
                                            || scale_file.read_exact_at(&mut sbuf, b.scale_base + rid * 8).is_err()
                                        {
                                            ok = false;
                                            break;
                                        }
                                        out[idx] = (rid, wbuf, sbuf);
                                    }
                                }
                                if !ok {
                                    b.failed.store(true, Ordering::Release);
                                }
                            }
                            let prev = b.done.fetch_add(1, Ordering::AcqRel);
                            if prev + 1 == b.n_runs {
                                let (dl, dcond) = &*dcv;
                                let mut dg = dl.lock().unwrap();
                                *dg = true;
                                dcond.notify_all();
                            }
                        }
                    }
                }
            }));
        }
        let want_uring = std::env::var("RAD_ENGRAM_NO_URING").map(|v| v != "1").unwrap_or(true);
        let (uring, uring_buf) = if want_uring {
            let h = unsafe { rad_uring_open(URING_MAX_QD as u32, URING_BUF_BYTES) };
            let bp = if h.is_null() { std::ptr::null_mut() } else { unsafe { rad_uring_buf_ptr(h) } };
            (h, bp)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        Self {
            state,
            done_cv,
            n_workers,
            workers,
            uring,
            uring_buf,
        }
    }

    fn has_uring(&self) -> bool {
        !self.uring.is_null() && !self.uring_buf.is_null()
    }

    fn read_batch(
        &self,
        shard: &EngramShardFile,
        rids: &[u64],
        out: &mut [(u64, [u8; 256], [u8; 8])],
    ) -> Result<()> {
        let n = rids.len();
        if n == 0 {
            return Ok(());
        }
        if n <= 2 || self.n_workers == 0 {
            let mut abuf = AlignedIoBuf([0u8; 8192]);
            for (i, &rid) in rids.iter().enumerate() {
                let mut wbuf = [0u8; 256];
                let mut sbuf = [0u8; 8];
                read_exact_aligned(&shard.file, shard.is_direct, shard.dio_align, shard.weight_base + rid * 256, &mut wbuf, &mut abuf)?;
                shard.scale_file.read_exact_at(&mut sbuf, shard.scale_base + rid * 8)?;
                out[i] = (rid, wbuf, sbuf);
            }
            return Ok(());
        }
        let mask = shard.dio_align - 1;
        let mut runs: Vec<PageRun> = Vec::with_capacity(n);
        let mut rs = 0usize;
        while rs < n {
            let page_off = (shard.weight_base + rids[rs] * 256) & !mask;
            let mut re = rs + 1;
            while re < n {
                let off_next = shard.weight_base + rids[re] * 256;
                if (off_next & !mask) != page_off {
                    break;
                }
                re += 1;
            }
            runs.push(PageRun {
                start: rs,
                end: re,
                page_off,
            });
            rs = re;
        }
        let n_runs = runs.len();
        if !self.uring.is_null() && !self.uring_buf.is_null() && shard.is_direct && n_runs > 0 {
            let mut s_runs: Vec<PageRun> = Vec::with_capacity(n);
            let mut srs = 0usize;
            while srs < n {
                let s_page_off = (shard.scale_base + rids[srs] * 8) & !mask;
                let mut sre = srs + 1;
                while sre < n {
                    let off_next = shard.scale_base + rids[sre] * 8;
                    if (off_next & !mask) != s_page_off {
                        break;
                    }
                    sre += 1;
                }
                s_runs.push(PageRun {
                    start: srs,
                    end: sre,
                    page_off: s_page_off,
                });
                srs = sre;
            }
            let n_s_runs = s_runs.len();
            let w_fd = shard.file.as_raw_fd();
            let mut fds: Vec<i32> = Vec::with_capacity(URING_MAX_QD);
            let mut offsets: Vec<u64> = Vec::with_capacity(URING_MAX_QD);
            let mut lens: Vec<u32> = Vec::with_capacity(URING_MAX_QD);
            let mut buf_offs: Vec<u32> = Vec::with_capacity(URING_MAX_QD);
            let mut batch_w: Vec<(usize, usize)> = Vec::with_capacity(URING_MAX_QD);
            let mut batch_s: Vec<(usize, usize)> = Vec::with_capacity(URING_MAX_QD);
            let mut w_idx = 0usize;
            let mut s_idx = 0usize;
            let mut uring_ok = true;
            while w_idx < n_runs || s_idx < n_s_runs {
                fds.clear();
                offsets.clear();
                lens.clear();
                buf_offs.clear();
                batch_w.clear();
                batch_s.clear();
                let mut cur_buf = 0usize;
                while (w_idx < n_runs || s_idx < n_s_runs) && fds.len() < URING_MAX_QD {
                    let take_s = if s_idx < n_s_runs {
                        if w_idx >= n_runs {
                            true
                        } else {
                            s_runs[s_idx].start <= runs[w_idx].start
                        }
                    } else {
                        false
                    };
                    if take_s {
                        let srun = &s_runs[s_idx];
                        let last_rid = rids[srun.end - 1];
                        let end_off = shard.scale_base + last_rid * 8 + 8;
                        let need = ((end_off - srun.page_off + mask) & !mask) as usize;
                        if need > URING_BUF_BYTES {
                            uring_ok = false;
                            break;
                        }
                        if cur_buf + need > URING_BUF_BYTES {
                            break;
                        }
                        let bo = cur_buf;
                        fds.push(w_fd);
                        offsets.push(srun.page_off);
                        lens.push(need as u32);
                        buf_offs.push(bo as u32);
                        cur_buf += need;
                        batch_s.push((s_idx, bo));
                        s_idx += 1;
                    } else {
                        let wrun = &runs[w_idx];
                        let last_rid = rids[wrun.end - 1];
                        let end_off = shard.weight_base + last_rid * 256 + 256;
                        let need = ((end_off - wrun.page_off + mask) & !mask) as usize;
                        if need > URING_BUF_BYTES {
                            uring_ok = false;
                            break;
                        }
                        if cur_buf + need > URING_BUF_BYTES {
                            break;
                        }
                        let bo = cur_buf;
                        fds.push(w_fd);
                        offsets.push(wrun.page_off);
                        lens.push(need as u32);
                        buf_offs.push(bo as u32);
                        cur_buf += need;
                        batch_w.push((w_idx, bo));
                        w_idx += 1;
                    }
                }
                if !uring_ok || (batch_w.is_empty() && batch_s.is_empty()) {
                    uring_ok = false;
                    break;
                }
                let rc = unsafe {
                    rad_uring_read_fixed_batch(
                        self.uring,
                        fds.as_ptr(),
                        offsets.as_ptr(),
                        lens.as_ptr(),
                        buf_offs.as_ptr(),
                        fds.len() as u32,
                    )
                };
                if rc != 0 {
                    uring_ok = false;
                    break;
                }
                let reg_slice = unsafe { std::slice::from_raw_parts(self.uring_buf, URING_BUF_BYTES) };
                for &(wi, w_bo) in &batch_w {
                    let wrun = &runs[wi];
                    for idx in wrun.start..wrun.end {
                        let rid = rids[idx];
                        let lead = (shard.weight_base + rid * 256 - wrun.page_off) as usize;
                        out[idx].0 = rid;
                        out[idx].1.copy_from_slice(&reg_slice[w_bo + lead..w_bo + lead + 256]);
                    }
                }
                for &(si, s_bo) in &batch_s {
                    let srun = &s_runs[si];
                    for idx in srun.start..srun.end {
                        let rid = rids[idx];
                        let lead = (shard.scale_base + rid * 8 - srun.page_off) as usize;
                        out[idx].2.copy_from_slice(&reg_slice[s_bo + lead..s_bo + lead + 8]);
                    }
                }
            }
            if uring_ok {
                return Ok(());
            }
        }
        let batch = Arc::new(IoBatch {
            file_ptr: (&shard.file as *const File) as usize,
            scale_file_ptr: (&shard.scale_file as *const File) as usize,
            is_direct: shard.is_direct,
            dio_align: shard.dio_align,
            weight_base: shard.weight_base,
            scale_base: shard.scale_base,
            rids_ptr: rids.as_ptr() as usize,
            runs_ptr: runs.as_ptr() as usize,
            n_runs,
            out_ptr: out.as_mut_ptr() as usize,
            n_items: n,
            cursor: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
        });
        {
            let (dl, _) = &*self.done_cv;
            *dl.lock().unwrap() = false;
        }
        {
            let (lock, cv) = &*self.state;
            let mut g = lock.lock().unwrap();
            g.batch = Some(Arc::clone(&batch));
            g.gen = g.gen.wrapping_add(1);
            cv.notify_all();
        }
        {
            let (dl, dcond) = &*self.done_cv;
            let mut dg = dl.lock().unwrap();
            while !*dg {
                dg = dcond.wait(dg).unwrap();
            }
        }
        {
            let (lock, _) = &*self.state;
            lock.lock().unwrap().batch = None;
        }
        if batch.failed.load(Ordering::Acquire) {
            return Err(anyhow!("engram shard pread failed"));
        }
        Ok(())
    }
}

impl Drop for EngramIoPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.state;
            let mut g = lock.lock().unwrap();
            g.shutdown = true;
            g.batch = None;
            cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        if !self.uring.is_null() {
            unsafe { rad_uring_close(self.uring) };
            self.uring = std::ptr::null_mut();
            self.uring_buf = std::ptr::null_mut();
        }
    }
}

#[inline]
fn cpu_spin_pause() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("isb", options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::hint::spin_loop();
}

struct BulkGuard<'a>(&'a AtomicUsize);

impl<'a> Drop for BulkGuard<'a> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct EngramInner {
    token_map: Vec<i64>,
    pad_comp: i64,
    shards: Vec<EngramShardFile>,
    caches: Vec<TableRowCache>,
    io_pool: Mutex<EngramIoPool>,
    e4m3_lut: [f32; 256],
    bulk_active: AtomicUsize,
}

pub struct EngramRowBuf(Vec<u8>);

impl EngramRowBuf {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

enum PrefetchReq {
    Table {
        row_ids: Vec<u64>,
        tx: mpsc::SyncSender<Result<EngramRowBuf>>,
    },
    Warm {
        row_ids: Vec<u64>,
    },
    Shutdown,
}

pub struct EngramPrefetch {
    rx: [Option<mpsc::Receiver<Result<EngramRowBuf>>>; 2],
    pending_t1: Option<(mpsc::Sender<PrefetchReq>, Vec<u64>)>,
}

impl EngramPrefetch {
    pub fn take_table(&mut self, table_idx: usize) -> Result<EngramRowBuf> {
        if table_idx == 1 && self.rx[1].is_none() {
            if let Some((tx1_ch, r1)) = self.pending_t1.take() {
                let (tx1, rx1) = mpsc::sync_channel(1);
                let _ = tx1_ch.send(PrefetchReq::Table { row_ids: r1, tx: tx1 });
                self.rx[1] = Some(rx1);
            }
        }
        let rx = self.rx[table_idx]
            .take()
            .ok_or_else(|| anyhow!("engram prefetch table {table_idx} already consumed"))?;
        let res = rx.recv().map_err(|e| anyhow!("engram prefetch channel closed: {e}"))?;
        if table_idx == 0 {
            if let Some((tx1_ch, r1)) = self.pending_t1.take() {
                let (tx1, rx1) = mpsc::sync_channel(1);
                let _ = tx1_ch.send(PrefetchReq::Table { row_ids: r1, tx: tx1 });
                self.rx[1] = Some(rx1);
            }
        }
        res
    }
}

pub struct EngramHost {
    inner: Arc<EngramInner>,
    pf_tx: [mpsc::Sender<PrefetchReq>; 2],
    pf_threads: [Option<std::thread::JoinHandle<()>>; 2],
    apst_stop: Arc<AtomicBool>,
    apst_thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for EngramHost {
    fn drop(&mut self) {
        self.apst_stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.apst_thread.take() {
            let _ = h.join();
        }
        for tx in &self.pf_tx {
            let _ = tx.send(PrefetchReq::Shutdown);
        }
        for slot in &mut self.pf_threads {
            if let Some(h) = slot.take() {
                let _ = h.join();
            }
        }
    }
}

fn is_prime(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut d = 3i64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

pub fn generate_engram_primes() -> ([i64; 24], [i64; 24]) {
    let mut p = 16_000_001i64;
    let mut p1 = [0i64; 24];
    let mut p2 = [0i64; 24];
    let mut i = 0usize;
    while i < 24 {
        if is_prime(p) {
            p1[i] = p;
            i += 1;
        }
        p += 2;
    }
    let mut j = 0usize;
    while j < 24 {
        if is_prime(p) {
            p2[j] = p;
            j += 1;
        }
        p += 2;
    }
    (p1, p2)
}

fn build_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0..256usize {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0x0f;
        let man = b & 0x07;
        let val = if exp == 15 && man == 7 {
            0.0f32
        } else if exp == 0 {
            sign * (man as f32 / 8.0f32) * 2.0f32.powi(-6)
        } else {
            sign * (1.0f32 + man as f32 / 8.0f32) * 2.0f32.powi(exp as i32 - 7)
        };
        lut[b] = val;
    }
    lut
}

#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let b = val.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let f = b & 0x7fffff;
    if e <= 0 {
        s
    } else if e >= 31 {
        s | 0x7c00
    } else {
        s | ((e as u16) << 10) | ((f >> 13) as u16)
    }
}

#[inline]
fn decode_row_to_f16(wbuf: &[u8; 256], sbuf: &[u8; 8], lut: &[f32; 256], dst: &mut [u16]) {
    for blk in 0..8 {
        let e = sbuf[blk] as i32;
        let scale = if e == 0 { 0.0f32 } else { f32::from_bits((e as u32) << 23) };
        let base = blk * 32;
        for j in 0..32 {
            dst[base + j] = f32_to_f16(lut[wbuf[base + j] as usize] * scale);
        }
    }
}

fn open_engram_shard(path: &Path, layer_id: usize, primes: [i64; 24], mults: [i64; 4]) -> Result<EngramShardFile> {
    let mut f = File::open(path)?;
    unsafe {
        posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
    }
    let mut hlen_buf = [0u8; 8];
    f.read_exact(&mut hlen_buf)?;
    let hlen = u64::from_le_bytes(hlen_buf);
    let mut hbytes = vec![0u8; hlen as usize];
    f.read_exact(&mut hbytes)?;
    let hdr: serde_json::Value = serde_json::from_slice(&hbytes)?;
    let data_base = 8u64 + hlen;
    let wk = format!("layers.{layer_id}.engram.embed.weight");
    let sk = format!("layers.{layer_id}.engram.embed.scale");
    let w_off = hdr
        .get(&wk)
        .and_then(|v| v.get("data_offsets"))
        .and_then(|v| v.get(0))
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow!("missing {wk}"))?;
    let s_off = hdr
        .get(&sk)
        .and_then(|v| v.get("data_offsets"))
        .and_then(|v| v.get(0))
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow!("missing {sk}"))?;
    let mut offsets = [0i64; 24];
    let mut acc = 0i64;
    for i in 0..24 {
        offsets[i] = acc;
        acc += primes[i];
    }
    let want_direct = std::env::var("RAD_ENGRAM_NO_DIRECT").map(|v| v != "1").unwrap_or(true);
    let scale_file = File::open(path)?;
    unsafe {
        posix_fadvise(scale_file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
    }
    let (io_file, is_direct) = if want_direct {
        match OpenOptions::new().read(true).custom_flags(O_DIRECT_FLAG).open(path) {
            Ok(df) => (df, true),
            Err(_) => (f, false),
        }
    } else {
        (f, false)
    };
    let dio_align = if is_direct {
        let mut probe = AlignedIoBuf([0u8; 8192]);
        if io_file.read_at(&mut probe.0[..512], 0).map(|n| n == 512).unwrap_or(false) {
            512u64
        } else {
            4096u64
        }
    } else {
        4096u64
    };
    Ok(EngramShardFile {
        file: io_file,
        scale_file,
        is_direct,
        dio_align,
        weight_base: data_base + w_off,
        scale_base: data_base + s_off,
        primes,
        offsets,
        mults,
    })
}

pub fn build_compressed_token_map(tok: &Tokenizer, vocab_size: usize) -> Result<(Vec<i64>, usize)> {
    let sentinel = "\u{e000}";
    let norm = Sequence::new(vec![
        NormalizerWrapper::NFKC(NFKC),
        NormalizerWrapper::NFD(NFD),
        NormalizerWrapper::StripAccents(StripAccents),
        NormalizerWrapper::Lowercase(Lowercase),
        NormalizerWrapper::Replace(Replace::new(r"[ \t\r\n]+", " ").map_err(|e| anyhow!("{e}"))?),
        NormalizerWrapper::Replace(Replace::new(r"^ $", sentinel).map_err(|e| anyhow!("{e}"))?),
    ]);
    let mut map = vec![0i64; vocab_size];
    let mut key_to_id: HashMap<String, i64> = HashMap::with_capacity(100_000);
    let mut next_id = 0i64;
    for tid in 0..vocab_size {
        let decoded = tok.decode(&[tid as u32], false).unwrap_or_default();
        let key = if decoded.contains('\u{FFFD}') {
            tok.id_to_token(tid as u32).unwrap_or(decoded)
        } else {
            let mut ns = NormalizedString::from(decoded.as_str());
            let _ = norm.normalize(&mut ns);
            let nt = ns.get().trim().replace(sentinel, " ");
            if nt.is_empty() { decoded } else { nt }
        };
        let cid = if let Some(&existing) = key_to_id.get(&key) {
            existing
        } else {
            let id = next_id;
            next_id += 1;
            key_to_id.insert(key, id);
            id
        };
        map[tid] = cid;
    }
    Ok((map, next_id as usize))
}

fn load_precomputed_token_map(engram_dir: &Path, vocab_size: usize) -> Option<(Vec<i64>, usize)> {
    let bin_path = engram_dir.join("engram-token-map.bin");
    if let Ok(raw) = std::fs::read(&bin_path) {
        let need = vocab_size * 4;
        if raw.len() >= need + 8 && &raw[0..8] == b"DSENGR01" {
            let tail = &raw[raw.len() - need..];
            let mut map = Vec::with_capacity(vocab_size);
            let mut mx = 0i64;
            for ch in tail.chunks_exact(4) {
                let v = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as i64;
                if v > mx {
                    mx = v;
                }
                map.push(v);
            }
            return Some((map, (mx + 1) as usize));
        }
    }
    let json_path = engram_dir.join("dsv41_token_map.json");
    if let Ok(text) = std::fs::read_to_string(&json_path) {
        if let Ok(ids) = serde_json::from_str::<Vec<i64>>(&text) {
            if ids.len() == vocab_size {
                let mx = ids.iter().copied().max().unwrap_or(0);
                return Some((ids, (mx + 1) as usize));
            }
        }
    }
    None
}

impl EngramInner {
    fn compute_row_ids_seq(&self, table_idx: usize, history: &[i32], start_pos: usize, m: usize) -> Vec<u64> {
        let shard = &self.shards[table_idx];
        let mut row_ids = vec![0u64; m * 24];
        for mr in 0..m {
            let pos = start_pos + mr;
            let mut c = [self.pad_comp; 4];
            for k in 0..4 {
                if pos >= k {
                    let tid = history.get(pos - k).copied().unwrap_or(2) as usize;
                    c[k] = self.token_map.get(tid).copied().unwrap_or(self.pad_comp);
                }
            }
            let m0 = c[0].wrapping_mul(shard.mults[0]);
            let m1 = m0 ^ c[1].wrapping_mul(shard.mults[1]);
            let m2 = m1 ^ c[2].wrapping_mul(shard.mults[2]);
            let m3 = m2 ^ c[3].wrapping_mul(shard.mults[3]);
            let mixes = [m1, m2, m3];
            for ord in 0..3 {
                let mix = mixes[ord];
                for h in 0..8 {
                    let col = ord * 8 + h;
                    row_ids[mr * 24 + col] = (shard.offsets[col] + mix.rem_euclid(shard.primes[col])) as u64;
                }
            }
        }
        row_ids
    }

    fn compute_row_ids_ctx(&self, table_idx: usize, ctx4: &[[i32; 4]]) -> Vec<u64> {
        let shard = &self.shards[table_idx];
        let m = ctx4.len();
        let mut row_ids = vec![0u64; m * 24];
        for (mr, tids) in ctx4.iter().enumerate() {
            let mut c = [self.pad_comp; 4];
            for k in 0..4 {
                let tid = tids[k];
                if tid >= 0 {
                    c[k] = self.token_map.get(tid as usize).copied().unwrap_or(self.pad_comp);
                }
            }
            let m0 = c[0].wrapping_mul(shard.mults[0]);
            let m1 = m0 ^ c[1].wrapping_mul(shard.mults[1]);
            let m2 = m1 ^ c[2].wrapping_mul(shard.mults[2]);
            let m3 = m2 ^ c[3].wrapping_mul(shard.mults[3]);
            let mixes = [m1, m2, m3];
            for ord in 0..3 {
                let mix = mixes[ord];
                for h in 0..8 {
                    let col = ord * 8 + h;
                    row_ids[mr * 24 + col] = (shard.offsets[col] + mix.rem_euclid(shard.primes[col])) as u64;
                }
            }
        }
        row_ids
    }

    fn lookup_row_ids_buf(&self, table_idx: usize, row_ids: &[u64]) -> Result<EngramRowBuf> {
        Ok(EngramRowBuf(self.lookup_row_ids_packed(table_idx, row_ids)?))
    }

    fn lookup_row_ids_packed_with_quick(
        &self,
        table_idx: usize,
        row_ids: &[u64],
        quick: Option<&mut QuickUring>,
    ) -> Result<Vec<u8>> {
        let shard = &self.shards[table_idx];
        let cache = &self.caches[table_idx];
        let total_cols = row_ids.len();
        let mut out = vec![0u8; total_cols * 264];
        if total_cols == 0 {
            return Ok(out);
        }
        let mut miss_rids: Vec<u64> = Vec::new();
        let mut miss_map: HashMap<u64, usize> = HashMap::new();
        let mut col_miss_idx: Vec<u32> = Vec::new();
        if total_cols >= 512 {
            miss_rids.reserve(total_cols.min(262144));
            miss_map.reserve(total_cols.min(262144));
            col_miss_idx.resize(total_cols, u32::MAX);
            let n_t = 8usize.min(total_cols / 64).max(1);
            let ch = (total_cols + n_t - 1) / n_t;
            let mut per_t_misses: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n_t];
            std::thread::scope(|s| {
                let mut out_rem = out.as_mut_slice();
                let mut pm_iter = per_t_misses.iter_mut();
                for ti in 0..n_t {
                    let st = ti * ch;
                    if st >= total_cols {
                        break;
                    }
                    let cnt = (total_cols - st).min(ch);
                    let (out_ch, rest) = out_rem.split_at_mut(cnt * 264);
                    out_rem = rest;
                    let rslice = &row_ids[st..st + cnt];
                    let mvec = pm_iter.next().unwrap();
                    s.spawn(move || {
                        let mut wb = [0u8; 256];
                        let mut sb = [0u8; 8];
                        for (li, &rid) in rslice.iter().enumerate() {
                            if cache.get(rid, &mut wb, &mut sb) {
                                let dst = &mut out_ch[li * 264..(li + 1) * 264];
                                dst[..256].copy_from_slice(&wb);
                                dst[256..264].copy_from_slice(&sb);
                            } else {
                                mvec.push((st + li, rid));
                            }
                        }
                    });
                }
            });
            for mvec in per_t_misses {
                for (ci, rid) in mvec {
                    if let Some(&mi) = miss_map.get(&rid) {
                        col_miss_idx[ci] = mi as u32;
                    } else {
                        let mi = miss_rids.len();
                        miss_map.insert(rid, mi);
                        miss_rids.push(rid);
                        col_miss_idx[ci] = mi as u32;
                    }
                }
            }
        } else {
            let mut wbuf = [0u8; 256];
            let mut sbuf = [0u8; 8];
            for (ci, &rid) in row_ids.iter().enumerate() {
                if cache.get(rid, &mut wbuf, &mut sbuf) {
                    let dst = &mut out[ci * 264..(ci + 1) * 264];
                    dst[..256].copy_from_slice(&wbuf);
                    dst[256..264].copy_from_slice(&sbuf);
                } else {
                    if col_miss_idx.is_empty() {
                        col_miss_idx.resize(total_cols, u32::MAX);
                    }
                    if let Some(&mi) = miss_map.get(&rid) {
                        col_miss_idx[ci] = mi as u32;
                    } else {
                        let mi = miss_rids.len();
                        miss_map.insert(rid, mi);
                        miss_rids.push(rid);
                        col_miss_idx[ci] = mi as u32;
                    }
                }
            }
        }
        if miss_rids.is_empty() {
            return Ok(out);
        }
        let n_miss = miss_rids.len();
        let mut order: Vec<(u64, usize)> = miss_rids.iter().copied().enumerate().map(|(i, r)| (r, i)).collect();
        order.sort_unstable_by_key(|&(r, _)| r);
        let sorted_rids: Vec<u64> = order.iter().map(|&(r, _)| r).collect();
        let mut fetched: Vec<(u64, [u8; 256], [u8; 8])> = vec![(0u64, [0u8; 256], [0u8; 8]); n_miss];
        let is_bulk = total_cols >= 64 * 24;
        let _bulk_guard = if is_bulk {
            self.bulk_active.fetch_add(1, Ordering::Relaxed);
            Some(BulkGuard(&self.bulk_active))
        } else {
            None
        };
        let done_quick = if !is_bulk {
            if let Some(q) = quick {
                q.read_small(shard, &sorted_rids, &mut fetched)
            } else {
                false
            }
        } else {
            false
        };
        if !done_quick {
            let pool = self.io_pool.lock().unwrap();
            pool.read_batch(shard, &sorted_rids, &mut fetched)?;
        }
        if total_cols < 24576 {
            cache.insert_batch(&fetched);
        }
        let mut orig_to_sorted = vec![0usize; n_miss];
        for (s_i, &(_, orig_i)) in order.iter().enumerate() {
            orig_to_sorted[orig_i] = s_i;
        }
        for ci in 0..total_cols {
            let mi = col_miss_idx[ci];
            if mi != u32::MAX {
                let si = orig_to_sorted[mi as usize];
                let (_, ref wb, ref sb) = fetched[si];
                let dst = &mut out[ci * 264..(ci + 1) * 264];
                dst[..256].copy_from_slice(wb);
                dst[256..264].copy_from_slice(sb);
            }
        }
        Ok(out)
    }

    fn lookup_row_ids_packed(&self, table_idx: usize, row_ids: &[u64]) -> Result<Vec<u8>> {
        self.lookup_row_ids_packed_with_quick(table_idx, row_ids, None)
    }

    fn lookup_row_ids_f16(&self, table_idx: usize, row_ids: &[u64]) -> Result<Vec<u16>> {
        let shard = &self.shards[table_idx];
        let cache = &self.caches[table_idx];
        let total_cols = row_ids.len();
        let mut out = vec![0u16; total_cols * 256];
        if total_cols == 0 {
            return Ok(out);
        }
        let mut miss_rids: Vec<u64> = Vec::with_capacity(total_cols.min(262144));
        let mut miss_map: HashMap<u64, usize> = HashMap::with_capacity(total_cols.min(262144));
        let mut col_miss_idx: Vec<u32> = vec![u32::MAX; total_cols];
        if total_cols >= 512 {
            let n_t = 8usize.min(total_cols / 64).max(1);
            let ch = (total_cols + n_t - 1) / n_t;
            let lut = &self.e4m3_lut;
            let mut per_t_misses: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n_t];
            std::thread::scope(|s| {
                let mut out_rem = out.as_mut_slice();
                let mut pm_iter = per_t_misses.iter_mut();
                for ti in 0..n_t {
                    let st = ti * ch;
                    if st >= total_cols {
                        break;
                    }
                    let cnt = (total_cols - st).min(ch);
                    let (out_ch, rest) = out_rem.split_at_mut(cnt * 256);
                    out_rem = rest;
                    let rslice = &row_ids[st..st + cnt];
                    let mvec = pm_iter.next().unwrap();
                    s.spawn(move || {
                        let mut wb = [0u8; 256];
                        let mut sb = [0u8; 8];
                        for (li, &rid) in rslice.iter().enumerate() {
                            if cache.get(rid, &mut wb, &mut sb) {
                                decode_row_to_f16(&wb, &sb, lut, &mut out_ch[li * 256..(li + 1) * 256]);
                            } else {
                                mvec.push((st + li, rid));
                            }
                        }
                    });
                }
            });
            for mvec in per_t_misses {
                for (ci, rid) in mvec {
                    if let Some(&mi) = miss_map.get(&rid) {
                        col_miss_idx[ci] = mi as u32;
                    } else {
                        let mi = miss_rids.len();
                        miss_map.insert(rid, mi);
                        miss_rids.push(rid);
                        col_miss_idx[ci] = mi as u32;
                    }
                }
            }
        } else {
            let mut wbuf = [0u8; 256];
            let mut sbuf = [0u8; 8];
            for (ci, &rid) in row_ids.iter().enumerate() {
                if cache.get(rid, &mut wbuf, &mut sbuf) {
                    decode_row_to_f16(&wbuf, &sbuf, &self.e4m3_lut, &mut out[ci * 256..(ci + 1) * 256]);
                } else if let Some(&mi) = miss_map.get(&rid) {
                    col_miss_idx[ci] = mi as u32;
                } else {
                    let mi = miss_rids.len();
                    miss_map.insert(rid, mi);
                    miss_rids.push(rid);
                    col_miss_idx[ci] = mi as u32;
                }
            }
        }
        if miss_rids.is_empty() {
            return Ok(out);
        }
        let n_miss = miss_rids.len();
        let mut order: Vec<(u64, usize)> = miss_rids.iter().copied().enumerate().map(|(i, r)| (r, i)).collect();
        order.sort_unstable_by_key(|&(r, _)| r);
        let sorted_rids: Vec<u64> = order.iter().map(|&(r, _)| r).collect();
        let mut fetched: Vec<(u64, [u8; 256], [u8; 8])> = vec![(0u64, [0u8; 256], [0u8; 8]); n_miss];
        {
            let pool = self.io_pool.lock().unwrap();
            pool.read_batch(shard, &sorted_rids, &mut fetched)?;
        }
        if total_cols < 24576 {
            cache.insert_batch(&fetched);
        }
        let mut orig_to_sorted = vec![0usize; n_miss];
        for (s_i, &(_, orig_i)) in order.iter().enumerate() {
            orig_to_sorted[orig_i] = s_i;
        }
        let mut decoded_miss = vec![0u16; n_miss * 256];
        if n_miss >= 128 {
            let n_t = 8usize.min(n_miss);
            let ch = (n_miss + n_t - 1) / n_t;
            let lut = &self.e4m3_lut;
            std::thread::scope(|s| {
                for (ti, dchunk) in decoded_miss.chunks_mut(ch * 256).enumerate() {
                    let st = ti * ch;
                    let cnt = dchunk.len() / 256;
                    let fslice = &fetched[st..st + cnt];
                    s.spawn(move || {
                        for (li, &(_, ref wb, ref sb)) in fslice.iter().enumerate() {
                            decode_row_to_f16(wb, sb, lut, &mut dchunk[li * 256..(li + 1) * 256]);
                        }
                    });
                }
            });
        } else {
            for (si, &(_, ref wb, ref sb)) in fetched.iter().enumerate() {
                decode_row_to_f16(wb, sb, &self.e4m3_lut, &mut decoded_miss[si * 256..(si + 1) * 256]);
            }
        }
        for ci in 0..total_cols {
            let mi = col_miss_idx[ci];
            if mi != u32::MAX {
                let si = orig_to_sorted[mi as usize];
                out[ci * 256..(ci + 1) * 256].copy_from_slice(&decoded_miss[si * 256..(si + 1) * 256]);
            }
        }
        Ok(out)
    }
}

impl EngramHost {
    pub fn open(engram_dir: &Path, tok: Option<&Tokenizer>, vocab_size: usize, pad_token_id: usize) -> Result<Self> {
        let (token_map, comp_vocab) = match load_precomputed_token_map(engram_dir, vocab_size) {
            Some(pair) => pair,
            None => {
                let t = tok.ok_or_else(|| anyhow!("engram-token-map.bin missing and tokenizer not provided"))?;
                build_compressed_token_map(t, vocab_size)?
            }
        };
        let pad_comp = token_map.get(pad_token_id).copied().unwrap_or(0);
        let (p1, p2) = generate_engram_primes();
        let s1 = open_engram_shard(&engram_dir.join("model-00047-of-00048.safetensors"), 1, p1, LAYER_MULTS[0])?;
        let s2 = open_engram_shard(&engram_dir.join("model-00048-of-00048.safetensors"), 14, p2, LAYER_MULTS[1])?;
        let is_direct = s1.is_direct && s2.is_direct;
        let dio_align = s1.dio_align.max(s2.dio_align);
        let cache_slots = std::env::var("RAD_ENGRAM_CACHE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1 << 21);
        let io_threads = std::env::var("RAD_ENGRAM_IO_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(16)
            .clamp(4, 128);
        let c0 = TableRowCache::new(cache_slots);
        let c1 = TableRowCache::new(cache_slots);
        let io_pool_inst = EngramIoPool::new(io_threads);
        let has_uring = io_pool_inst.has_uring();
        let inner = Arc::new(EngramInner {
            token_map,
            pad_comp,
            shards: vec![s1, s2],
            caches: vec![c0, c1],
            io_pool: Mutex::new(io_pool_inst),
            e4m3_lut: build_e4m3_lut(),
            bulk_active: AtomicUsize::new(0),
        });
        let (pf_tx0, pf_rx0) = mpsc::channel::<PrefetchReq>();
        let (pf_tx1, pf_rx1) = mpsc::channel::<PrefetchReq>();
        let spawn_standing = |table_idx: usize, rx: mpsc::Receiver<PrefetchReq>, bg: Arc<EngramInner>| {
            std::thread::spawn(move || {
                let mut quick = QuickUring::new();
                let mut last_small = false;
                loop {
                    let req = if last_small && bg.bulk_active.load(Ordering::Relaxed) == 0 {
                        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2);
                        let mut got = None;
                        let mut k = 0u32;
                        loop {
                            match rx.try_recv() {
                                Ok(r) => {
                                    got = Some(r);
                                    break;
                                }
                                Err(mpsc::TryRecvError::Disconnected) => return,
                                Err(mpsc::TryRecvError::Empty) => {
                                    if bg.bulk_active.load(Ordering::Relaxed) != 0 {
                                        break;
                                    }
                                    cpu_spin_pause();
                                    k = k.wrapping_add(1);
                                    if (k & 255) == 0 && std::time::Instant::now() >= deadline {
                                        break;
                                    }
                                }
                            }
                        }
                        match got {
                            Some(r) => r,
                            None => match rx.recv() {
                                Ok(r) => r,
                                Err(_) => return,
                            },
                        }
                    } else {
                        match rx.recv() {
                            Ok(r) => r,
                            Err(_) => return,
                        }
                    };
                    match req {
                        PrefetchReq::Table { row_ids, tx } => {
                            last_small = !row_ids.is_empty() && row_ids.len() <= 64 * 24;
                            let r = bg
                                .lookup_row_ids_packed_with_quick(table_idx, &row_ids, Some(&mut quick))
                                .map(EngramRowBuf);
                            let _ = tx.send(r);
                        }
                        PrefetchReq::Warm { row_ids } => {
                            last_small = !row_ids.is_empty() && row_ids.len() <= 64 * 24;
                            let _ = bg.lookup_row_ids_packed_with_quick(table_idx, &row_ids, Some(&mut quick));
                        }
                        PrefetchReq::Shutdown => break,
                    }
                }
            })
        };
        let th0 = spawn_standing(0, pf_rx0, Arc::clone(&inner));
        let th1 = spawn_standing(1, pf_rx1, Arc::clone(&inner));
        let apst_stop = Arc::new(AtomicBool::new(false));
        let want_apst = is_direct && std::env::var("RAD_ENGRAM_NO_APST").map(|v| v != "1").unwrap_or(true);
        let apst_thread = if want_apst {
            let stop_f = Arc::clone(&apst_stop);
            let bg = Arc::clone(&inner);
            Some(std::thread::spawn(move || {
                let mut kbuf = AlignedIoBuf([0u8; 8192]);
                let len = (bg.shards[0].dio_align.max(512) as usize).min(4096);
                while !stop_f.load(Ordering::Relaxed) {
                    let _ = bg.shards[0].file.read_at(&mut kbuf.0[..len], 0);
                    for _ in 0..5 {
                        if stop_f.load(Ordering::Relaxed) {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                }
            }))
        } else {
            None
        };
        println!("[engram] opened tables (compressed_vocab={comp_vocab}, cache_slots={cache_slots}, io_threads={io_threads}, direct={is_direct}, dio_align={dio_align}, uring={has_uring}, dual_standing=true, apst={want_apst})");
        Ok(Self {
            inner,
            pf_tx: [pf_tx0, pf_tx1],
            pf_threads: [Some(th0), Some(th1)],
            apst_stop,
            apst_thread,
        })
    }

    pub fn start_prefetch_seq(&self, history: &[i32], start_pos: usize, m: usize) -> EngramPrefetch {
        let r0 = self.inner.compute_row_ids_seq(0, history, start_pos, m);
        let r1 = self.inner.compute_row_ids_seq(1, history, start_pos, m);
        let (tx0, rx0) = mpsc::sync_channel(1);
        let (tx1, rx1) = mpsc::sync_channel(1);
        let _ = self.pf_tx[0].send(PrefetchReq::Table { row_ids: r0, tx: tx0 });
        let _ = self.pf_tx[1].send(PrefetchReq::Table { row_ids: r1, tx: tx1 });
        EngramPrefetch {
            rx: [Some(rx0), Some(rx1)],
            pending_t1: None,
        }
    }

    pub fn start_prefetch_ctx(&self, ctx4: &[[i32; 4]]) -> EngramPrefetch {
        let r0 = self.inner.compute_row_ids_ctx(0, ctx4);
        let r1 = self.inner.compute_row_ids_ctx(1, ctx4);
        let (tx0, rx0) = mpsc::sync_channel(1);
        let (tx1, rx1) = mpsc::sync_channel(1);
        let _ = self.pf_tx[0].send(PrefetchReq::Table { row_ids: r0, tx: tx0 });
        let _ = self.pf_tx[1].send(PrefetchReq::Table { row_ids: r1, tx: tx1 });
        EngramPrefetch {
            rx: [Some(rx0), Some(rx1)],
            pending_t1: None,
        }
    }

    pub fn start_prefetch_ctx_staged(&self, ctx4: &[[i32; 4]]) -> EngramPrefetch {
        let r0 = self.inner.compute_row_ids_ctx(0, ctx4);
        let r1 = self.inner.compute_row_ids_ctx(1, ctx4);
        let (tx0, rx0) = mpsc::sync_channel(1);
        let _ = self.pf_tx[0].send(PrefetchReq::Table { row_ids: r0, tx: tx0 });
        EngramPrefetch {
            rx: [Some(rx0), None],
            pending_t1: Some((self.pf_tx[1].clone(), r1)),
        }
    }

    pub fn warm_table0_only_ctx(&self, ctx4: &[[i32; 4]]) {
        if ctx4.is_empty() {
            return;
        }
        let r0 = self.inner.compute_row_ids_ctx(0, ctx4);
        let _ = self.pf_tx[0].send(PrefetchReq::Warm { row_ids: r0 });
    }

    pub fn warm_table0_ctx(&self, ctx4: &[[i32; 4]]) {
        if ctx4.is_empty() {
            return;
        }
        let r0 = self.inner.compute_row_ids_ctx(0, ctx4);
        let r1 = self.inner.compute_row_ids_ctx(1, ctx4);
        let _ = self.pf_tx[0].send(PrefetchReq::Warm { row_ids: r0 });
        let _ = self.pf_tx[1].send(PrefetchReq::Warm { row_ids: r1 });
    }

    #[allow(dead_code)]
    pub fn lookup_batch_ctx_f16(&self, table_idx: usize, ctx4: &[[i32; 4]]) -> Result<Vec<u16>> {
        let row_ids = self.inner.compute_row_ids_ctx(table_idx, ctx4);
        self.inner.lookup_row_ids_f16(table_idx, &row_ids)
    }

    #[allow(dead_code)]
    pub fn lookup_batch_f16(&self, table_idx: usize, history: &[i32], start_pos: usize, m: usize) -> Result<Vec<u16>> {
        let row_ids = self.inner.compute_row_ids_seq(table_idx, history, start_pos, m);
        self.inner.lookup_row_ids_f16(table_idx, &row_ids)
    }
}

impl EngramLayerWeights {
    pub fn load(
        mut idx: Option<&mut SafetensorsIndex>,
        layer_id: usize,
        table_idx: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Self> {
        let p = format!("layers.{layer_id}.engram");
        Ok(Self {
            layer_id,
            table_idx,
            k_weight: load_f32_buf_replicated(idx.as_deref_mut(), &format!("{p}.k_weight"), comm)?,
            q_weight: load_f32_buf_replicated(idx.as_deref_mut(), &format!("{p}.q_weight"), comm)?,
            wkv: Exl3Linear::load_replicated_fp8_quantized(idx.as_deref_mut(), &format!("{p}.wkv"), comm)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engram_primes_match_config() {
        let (p1, p2) = generate_engram_primes();
        assert_eq!(p1.iter().sum::<i64>(), 384_006_168);
        assert_eq!(p2.iter().sum::<i64>(), 384_016_682);
    }

    #[test]
    fn e4m3_lut_exact_values() {
        let lut = build_e4m3_lut();
        assert_eq!(lut[0x38], 1.0);
        assert_eq!(lut[0xb8], -1.0);
        assert_eq!(lut[0x40], 2.0);
    }

    #[test]
    fn row_cache_hit_and_overwrite() {
        let c = TableRowCache::new(1024);
        let mut w = [0u8; 256];
        let mut s = [0u8; 8];
        assert!(!c.get(42, &mut w, &mut s));
        let mut w_in = [7u8; 256];
        w_in[0] = 99;
        let s_in = [127u8; 8];
        c.insert_batch(&[(42, w_in, s_in)]);
        assert!(c.get(42, &mut w, &mut s));
        assert_eq!(w[0], 99);
        assert_eq!(s[0], 127);
    }
}
