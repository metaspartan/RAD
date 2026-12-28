use anyhow::{anyhow, Result};
use rad_cuda::comm::Tp2Comm;
use rad_cuda::CudaBuf;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use tokenizers::normalizers::{Lowercase, NormalizerWrapper, Replace, Sequence, StripAccents, NFD, NFKC};
use tokenizers::{Normalizer, NormalizedString, Tokenizer};
use crate::safetensors::SafetensorsIndex;
use crate::weights::{load_f32_buf_replicated, Exl3Linear};

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    #[allow(dead_code)]
    fn rad_uring_open(max_entries: u32, buf_bytes: usize) -> *mut core::ffi::c_void;
    fn rad_uring_open_single(max_entries: u32, buf_bytes: usize) -> *mut core::ffi::c_void;
    fn rad_uring_buf_ptr(handle: *mut core::ffi::c_void) -> *mut u8;
    fn rad_uring_read_fixed_batch(
        handle: *mut core::ffi::c_void,
        fds: *const i32,
        offsets: *const u64,
        lens: *const u32,
        buf_offs: *const u32,
        count: u32,
    ) -> i32;
    fn rad_uring_read_fixed_stream(
        handle: *mut core::ffi::c_void,
        fds: *const i32,
        offsets: *const u64,
        lens: *const u32,
        op_copy_beg: *const u32,
        op_copy_end: *const u32,
        copy_dst_offs: *const u64,
        copy_leads: *const u16,
        copy_lens: *const u16,
        dst_base: *mut u8,
        total_ops: u32,
        max_inflight: u32,
        slot_bytes: u32,
    ) -> i32;
    fn rad_uring_close(handle: *mut core::ffi::c_void);
}

#[cfg(target_os = "linux")]
extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

const URING_MAX_QD: usize = 512;
const URING_BUF_BYTES: usize = 2 * 1024 * 1024;
const QUICK_URING_MAX_QD: usize = 4096;
const QUICK_URING_BUF_BYTES: usize = 8 * 1024 * 1024;

struct QuickUring {
    handle: *mut core::ffi::c_void,
    buf: *mut u8,
    buf_bytes: usize,
    max_qd: usize,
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
        let (handle, buf, buf_bytes, max_qd) = if want_uring {
            let h = unsafe { rad_uring_open_single(QUICK_URING_MAX_QD as u32, QUICK_URING_BUF_BYTES) };
            if !h.is_null() {
                (h, unsafe { rad_uring_buf_ptr(h) }, QUICK_URING_BUF_BYTES, QUICK_URING_MAX_QD)
            } else {
                let h2 = unsafe { rad_uring_open_single(2048, 4 * 1024 * 1024) };
                let bp2 = if h2.is_null() { std::ptr::null_mut() } else { unsafe { rad_uring_buf_ptr(h2) } };
                (h2, bp2, 4 * 1024 * 1024, 2048)
            }
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut(), QUICK_URING_BUF_BYTES, QUICK_URING_MAX_QD)
        };
        Self {
            handle,
            buf,
            buf_bytes,
            max_qd,
            fds: Vec::with_capacity(max_qd),
            offsets: Vec::with_capacity(max_qd),
            lens: Vec::with_capacity(max_qd),
            buf_offs: Vec::with_capacity(max_qd),
            sorted: Vec::with_capacity(max_qd),
            w_runs: Vec::with_capacity(max_qd),
            s_runs: Vec::with_capacity(max_qd),
        }
    }

    fn read_small(
        &mut self,
        shard: &EngramShardFile,
        rids: &[u64],
        out: &mut [std::mem::MaybeUninit<(u64, [u8; 256], [u8; 8])>],
    ) -> bool {
        let n = rids.len();
        if n == 0 {
            return true;
        }
        if self.handle.is_null() || self.buf.is_null() || !shard.is_direct || n > self.max_qd {
            return false;
        }
        let fd = shard.file.as_raw_fd();
        let s_fd = shard.scale_file.as_raw_fd();
        let align = shard.dio_align.max(512);
        let mask = align - 1;
        self.sorted.clear();
        let mut is_sorted = true;
        let mut prev_rid = 0u64;
        for (i, &rid) in rids.iter().enumerate() {
            if i > 0 && rid < prev_rid {
                is_sorted = false;
            }
            prev_rid = rid;
            self.sorted.push((rid, i));
        }
        if !is_sorted {
            self.sorted.sort_unstable_by_key(|x| x.0);
        }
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
            if self.fds.len() >= self.max_qd || cur_buf + need > self.buf_bytes {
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
        let s_align_mask = if shard.scale_is_direct { mask } else { 4095u64 };
        let mut srs = 0usize;
        while srs < n {
            let first_off = shard.scale_base + self.sorted[srs].0 * 8;
            let page_group = first_off & !s_align_mask;
            let mut sre = srs + 1;
            while sre < n {
                let off_next = shard.scale_base + self.sorted[sre].0 * 8;
                if (off_next & !s_align_mask) != page_group {
                    break;
                }
                sre += 1;
            }
            let last_rid = self.sorted[sre - 1].0;
            let end_off = shard.scale_base + last_rid * 8 + 8;
            let (read_off, need) = if shard.scale_is_direct {
                (page_group, ((end_off - page_group + mask) & !mask) as usize)
            } else {
                (first_off, (end_off - first_off) as usize)
            };
            if self.fds.len() >= self.max_qd || cur_buf + need > self.buf_bytes {
                return false;
            }
            self.fds.push(s_fd);
            self.offsets.push(read_off);
            self.lens.push(need as u32);
            self.buf_offs.push(cur_buf as u32);
            self.s_runs.push((srs, sre, read_off, cur_buf));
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
                unsafe {
                    let p = out[orig_i].as_mut_ptr();
                    std::ptr::addr_of_mut!((*p).0).write(rid);
                    std::ptr::copy_nonoverlapping(
                        reg_slice.as_ptr().add(bo + lead),
                        std::ptr::addr_of_mut!((*p).1) as *mut u8,
                        256,
                    );
                }
            }
        }
        for &(start, end, page_off, bo) in &self.s_runs {
            for idx in start..end {
                let (rid, orig_i) = self.sorted[idx];
                let lead = (shard.scale_base + rid * 8 - page_off) as usize;
                unsafe {
                    let p = out[orig_i].as_mut_ptr();
                    std::ptr::copy_nonoverlapping(
                        reg_slice.as_ptr().add(bo + lead),
                        std::ptr::addr_of_mut!((*p).2) as *mut u8,
                        8,
                    );
                }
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
    scale_is_direct: bool,
    dio_align: u64,
    weight_base: u64,
    scale_base: u64,
    primes: [i64; 24],
    offsets: [i64; 24],
    mults: [i64; 4],
}

struct CacheSlot {
    seq: AtomicU64,
    tag: AtomicU64,
    data: [AtomicU64; 33],
}

impl CacheSlot {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            tag: AtomicU64::new(0),
            data: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

struct TableRowCache {
    slots: Vec<Vec<CacheSlot>>,
    write_locks: Vec<Mutex<()>>,
    slot_mask: usize,
    enabled: bool,
}

impl TableRowCache {
    fn new(total_slots: usize) -> Self {
        if total_slots < CACHE_BUCKETS {
            return Self {
                slots: Vec::new(),
                write_locks: Vec::new(),
                slot_mask: 0,
                enabled: false,
            };
        }
        let per_bucket = (total_slots / CACHE_BUCKETS).next_power_of_two();
        let mut slots = Vec::with_capacity(CACHE_BUCKETS);
        let mut write_locks = Vec::with_capacity(CACHE_BUCKETS);
        for _ in 0..CACHE_BUCKETS {
            let mut v = Vec::with_capacity(per_bucket);
            for _ in 0..per_bucket {
                v.push(CacheSlot::new());
            }
            slots.push(v);
            write_locks.push(Mutex::new(()));
        }
        Self {
            slots,
            write_locks,
            slot_mask: per_bucket - 1,
            enabled: true,
        }
    }

    #[inline]
    fn locate(&self, row_id: u64) -> (usize, usize) {
        let h = row_id.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (row_id >> 29);
        let b = (h as usize) & (CACHE_BUCKETS - 1);
        let s = (((h >> 8) as usize) & self.slot_mask) & !1usize;
        (b, s)
    }

    #[inline]
    fn try_read_into_ptr(slot: &CacheSlot, want: u64, dst_ptr: *mut u8) -> bool {
        for _ in 0..2 {
            let s1 = slot.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                continue;
            }
            if slot.tag.load(Ordering::Relaxed) != want {
                let s2 = slot.seq.load(Ordering::Acquire);
                if s1 == s2 {
                    return false;
                }
                continue;
            }
            for i in 0..33 {
                let v = slot.data[i].load(Ordering::Relaxed);
                let b = v.to_ne_bytes();
                unsafe {
                    std::ptr::copy_nonoverlapping(b.as_ptr(), dst_ptr.add(i * 8), 8);
                }
            }
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = slot.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return true;
            }
        }
        false
    }

    fn get_into_uninit(&self, row_id: u64, dst: &mut [std::mem::MaybeUninit<u8>]) -> bool {
        if !self.enabled {
            return false;
        }
        let (b, s) = self.locate(row_id);
        let want = row_id + 1;
        let bucket = &self.slots[b];
        let ptr = dst.as_mut_ptr() as *mut u8;
        if Self::try_read_into_ptr(&bucket[s], want, ptr) {
            return true;
        }
        let s1 = s | 1;
        if s1 <= self.slot_mask && Self::try_read_into_ptr(&bucket[s1], want, ptr) {
            return true;
        }
        false
    }

    #[inline]
    fn get_into(&self, row_id: u64, dst: &mut [u8]) -> bool {
        if !self.enabled {
            return false;
        }
        let (b, s) = self.locate(row_id);
        let want = row_id + 1;
        let bucket = &self.slots[b];
        let ptr = dst.as_mut_ptr();
        if Self::try_read_into_ptr(&bucket[s], want, ptr) {
            return true;
        }
        let s1 = s | 1;
        if s1 <= self.slot_mask && Self::try_read_into_ptr(&bucket[s1], want, ptr) {
            return true;
        }
        false
    }

    fn get(&self, row_id: u64, w_out: &mut [u8; 256], s_out: &mut [u8; 8]) -> bool {
        let mut tmp = [0u8; 264];
        if self.get_into(row_id, &mut tmp) {
            w_out.copy_from_slice(&tmp[..256]);
            s_out.copy_from_slice(&tmp[256..264]);
            true
        } else {
            false
        }
    }

    #[inline]
    fn store_slot(bucket: &[CacheSlot], s: usize, slot_mask: usize, rid: u64, w: &[u8; 256], sc: &[u8; 8]) {
        let tag = rid + 1;
        let s1 = s | 1;
        let t0 = bucket[s].tag.load(Ordering::Relaxed);
        let dst = if t0 == tag || t0 == 0 || s1 > slot_mask {
            s
        } else {
            let t1 = bucket[s1].tag.load(Ordering::Relaxed);
            if t1 == tag || t1 == 0 {
                s1
            } else if ((rid ^ (rid >> 7)) & 1) == 0 {
                s
            } else {
                s1
            }
        };
        let slot = &bucket[dst];
        let seq0 = slot.seq.load(Ordering::Relaxed);
        slot.seq.store(seq0.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        slot.tag.store(tag, Ordering::Relaxed);
        for i in 0..32 {
            let v = u64::from_ne_bytes([
                w[i * 8], w[i * 8 + 1], w[i * 8 + 2], w[i * 8 + 3],
                w[i * 8 + 4], w[i * 8 + 5], w[i * 8 + 6], w[i * 8 + 7],
            ]);
            slot.data[i].store(v, Ordering::Relaxed);
        }
        slot.data[32].store(u64::from_ne_bytes(*sc), Ordering::Relaxed);
        slot.seq.store(seq0.wrapping_add(2), Ordering::Release);
    }

    fn insert_batch(&self, items: &[(u64, [u8; 256], [u8; 8])]) {
        if !self.enabled || items.is_empty() {
            return;
        }
        if items.len() <= 512 {
            for &(rid, ref w, ref sc) in items {
                let (b, s) = self.locate(rid);
                let _g = self.write_locks[b].lock().unwrap();
                Self::store_slot(&self.slots[b], s, self.slot_mask, rid, w, sc);
            }
            return;
        }
        let cap = items.len() / CACHE_BUCKETS + 16;
        let mut by_bucket: Vec<Vec<(usize, usize)>> = (0..CACHE_BUCKETS)
            .map(|_| Vec::with_capacity(cap))
            .collect();
        for (idx, &(rid, _, _)) in items.iter().enumerate() {
            let (b, s) = self.locate(rid);
            by_bucket[b].push((s, idx));
        }
        let buckets_per_t = CACHE_BUCKETS / 8;
        let slots = &self.slots;
        let write_locks = &self.write_locks;
        let smask = self.slot_mask;
        std::thread::scope(|scope| {
            for (ti, bchunk) in by_bucket.chunks(buckets_per_t).enumerate() {
                let b_base = ti * buckets_per_t;
                scope.spawn(move || {
                    for (off, list) in bchunk.iter().enumerate() {
                        if list.is_empty() {
                            continue;
                        }
                        let b = b_base + off;
                        let _g = write_locks[b].lock().unwrap();
                        let bucket = &slots[b];
                        for &(s, idx) in list {
                            let (rid, ref w, ref sc) = items[idx];
                            Self::store_slot(bucket, s, smask, rid, w, sc);
                        }
                    }
                });
            }
        });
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
    scale_is_direct: bool,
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

struct ScaleBatch {
    scale_file_ptr: usize,
    scale_base: u64,
    rids_ptr: usize,
    scales_ptr: usize,
    n_items: usize,
    chunk_size: usize,
    n_chunks: usize,
    cursor: AtomicUsize,
    done: AtomicUsize,
    failed: AtomicBool,
}

enum IoPoolJob {
    Full(Arc<IoBatch>),
    ScalesOnly(Arc<ScaleBatch>),
}

impl Clone for IoPoolJob {
    fn clone(&self) -> Self {
        match self {
            IoPoolJob::Full(b) => IoPoolJob::Full(Arc::clone(b)),
            IoPoolJob::ScalesOnly(b) => IoPoolJob::ScalesOnly(Arc::clone(b)),
        }
    }
}

struct IoPoolState {
    gen: u64,
    shutdown: bool,
    batch: Option<IoPoolJob>,
}

struct UringSliceJob {
    shard_ptr: usize,
    rids_ptr: usize,
    out_ptr: usize,
    len: usize,
    max_inflight: usize,
    include_scales: bool,
}

struct UringBatch {
    slices: Vec<Option<UringSliceJob>>,
    active: usize,
    done: AtomicUsize,
    failed: AtomicBool,
}

struct UringPoolState {
    gen: u64,
    shutdown: bool,
    batch: Option<Arc<UringBatch>>,
}

struct UringLane {
    handle: *mut core::ffi::c_void,
    buf: *mut u8,
    buf_bytes: usize,
    fds: Vec<i32>,
    offsets: Vec<u64>,
    lens: Vec<u32>,
    buf_offs: Vec<u32>,
    op_copy_beg: Vec<u32>,
    op_copy_end: Vec<u32>,
    copy_dst_offs: Vec<u64>,
    copy_leads: Vec<u16>,
    copy_lens: Vec<u16>,
    w_runs: Vec<PageRun>,
    s_runs: Vec<PageRun>,
    batch_w: Vec<(usize, usize)>,
    batch_s: Vec<(usize, usize)>,
}

unsafe impl Send for UringLane {}

impl UringLane {
    fn open_single() -> Option<Self> {
        let h = unsafe { rad_uring_open_single(URING_MAX_QD as u32, URING_BUF_BYTES) };
        if h.is_null() {
            return None;
        }
        let bp = unsafe { rad_uring_buf_ptr(h) };
        if bp.is_null() {
            unsafe { rad_uring_close(h) };
            return None;
        }
        Some(Self {
            handle: h,
            buf: bp,
            buf_bytes: URING_BUF_BYTES,
            fds: Vec::with_capacity(4096),
            offsets: Vec::with_capacity(4096),
            lens: Vec::with_capacity(4096),
            buf_offs: Vec::with_capacity(URING_MAX_QD),
            op_copy_beg: Vec::with_capacity(4096),
            op_copy_end: Vec::with_capacity(4096),
            copy_dst_offs: Vec::with_capacity(4096),
            copy_leads: Vec::with_capacity(4096),
            copy_lens: Vec::with_capacity(4096),
            w_runs: Vec::with_capacity(4096),
            s_runs: Vec::with_capacity(4096),
            batch_w: Vec::with_capacity(URING_MAX_QD),
            batch_s: Vec::with_capacity(URING_MAX_QD),
        })
    }

    fn read_chunk_batch(
        &mut self,
        shard: &EngramShardFile,
        rids: &[u64],
        out: &mut [std::mem::MaybeUninit<(u64, [u8; 256], [u8; 8])>],
        max_qd: usize,
        include_scales: bool,
    ) -> bool {
        let mask = shard.dio_align.max(512) - 1;
        let n_runs = self.w_runs.len();
        let n_s_runs = if include_scales { self.s_runs.len() } else { 0 };
        let w_fd = shard.file.as_raw_fd();
        let s_fd = shard.scale_file.as_raw_fd();
        let batch_qd = max_qd.clamp(64, URING_MAX_QD);
        let mut w_idx = 0usize;
        let mut s_idx = 0usize;
        let mut uring_ok = true;
        while w_idx < n_runs || s_idx < n_s_runs {
            self.fds.clear();
            self.offsets.clear();
            self.lens.clear();
            self.buf_offs.clear();
            self.batch_w.clear();
            self.batch_s.clear();
            let mut cur_buf = 0usize;
            while (w_idx < n_runs || s_idx < n_s_runs) && self.fds.len() < batch_qd {
                let take_s = if s_idx < n_s_runs {
                    if w_idx >= n_runs {
                        true
                    } else {
                        self.s_runs[s_idx].start <= self.w_runs[w_idx].start
                    }
                } else {
                    false
                };
                if take_s {
                    let s_end = self.s_runs[s_idx].end;
                    let s_page_off = self.s_runs[s_idx].page_off;
                    let last_rid = rids[s_end - 1];
                    let end_off = shard.scale_base + last_rid * 8 + 8;
                    let need = ((end_off - s_page_off + mask) & !mask) as usize;
                    if need > self.buf_bytes {
                        uring_ok = false;
                        break;
                    }
                    if cur_buf + need > self.buf_bytes {
                        break;
                    }
                    let bo = cur_buf;
                    self.fds.push(s_fd);
                    self.offsets.push(s_page_off);
                    self.lens.push(need as u32);
                    self.buf_offs.push(bo as u32);
                    cur_buf += need;
                    self.batch_s.push((s_idx, bo));
                    s_idx += 1;
                } else {
                    let w_end = self.w_runs[w_idx].end;
                    let w_page_off = self.w_runs[w_idx].page_off;
                    let last_rid = rids[w_end - 1];
                    let end_off = shard.weight_base + last_rid * 256 + 256;
                    let need = ((end_off - w_page_off + mask) & !mask) as usize;
                    if need > self.buf_bytes {
                        uring_ok = false;
                        break;
                    }
                    if cur_buf + need > self.buf_bytes {
                        break;
                    }
                    let bo = cur_buf;
                    self.fds.push(w_fd);
                    self.offsets.push(w_page_off);
                    self.lens.push(need as u32);
                    self.buf_offs.push(bo as u32);
                    cur_buf += need;
                    self.batch_w.push((w_idx, bo));
                    w_idx += 1;
                }
            }
            if !uring_ok || (self.batch_w.is_empty() && self.batch_s.is_empty()) {
                uring_ok = false;
                break;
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
                uring_ok = false;
                break;
            }
            let reg_slice = unsafe { std::slice::from_raw_parts(self.buf, self.buf_bytes) };
            for &(wi, w_bo) in &self.batch_w {
                let wrun = &self.w_runs[wi];
                for idx in wrun.start..wrun.end {
                    let rid = rids[idx];
                    let lead = (shard.weight_base + rid * 256 - wrun.page_off) as usize;
                    unsafe {
                        let p = out[idx].as_mut_ptr();
                        std::ptr::addr_of_mut!((*p).0).write(rid);
                        std::ptr::copy_nonoverlapping(
                            reg_slice.as_ptr().add(w_bo + lead),
                            std::ptr::addr_of_mut!((*p).1) as *mut u8,
                            256,
                        );
                    }
                }
            }
            for &(si, s_bo) in &self.batch_s {
                let srun = &self.s_runs[si];
                for idx in srun.start..srun.end {
                    let rid = rids[idx];
                    let lead = (shard.scale_base + rid * 8 - srun.page_off) as usize;
                    unsafe {
                        let p = out[idx].as_mut_ptr();
                        std::ptr::copy_nonoverlapping(
                            reg_slice.as_ptr().add(s_bo + lead),
                            std::ptr::addr_of_mut!((*p).2) as *mut u8,
                            8,
                        );
                    }
                }
            }
        }
        uring_ok
    }

    fn read_chunk_stream(
        &mut self,
        shard: &EngramShardFile,
        rids: &[u64],
        out: &mut [std::mem::MaybeUninit<(u64, [u8; 256], [u8; 8])>],
        max_inflight: usize,
        include_scales: bool,
    ) -> bool {
        let n = rids.len();
        if n == 0 {
            return true;
        }
        if self.handle.is_null() || self.buf.is_null() || !shard.is_direct {
            return false;
        }
        let align = shard.dio_align.max(512);
        let mask = align - 1;
        self.w_runs.clear();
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
            self.w_runs.push(PageRun {
                start: rs,
                end: re,
                page_off,
            });
            rs = re;
        }
        let n_runs = self.w_runs.len();
        if n_runs == 0 {
            return true;
        }
        self.s_runs.clear();
        if include_scales {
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
                self.s_runs.push(PageRun {
                    start: srs,
                    end: sre,
                    page_off: s_page_off,
                });
                srs = sre;
            }
        }
        let n_s_runs = self.s_runs.len();
        for (slot, &rid) in out.iter_mut().zip(rids.iter()) {
            unsafe {
                std::ptr::addr_of_mut!((*slot.as_mut_ptr()).0).write(rid);
            }
        }
        let slot_bytes: u32 = if align <= 2048 { 4096 } else { 8192 };
        let elem_stride = std::mem::size_of::<(u64, [u8; 256], [u8; 8])>();
        let base_ptr = out.as_mut_ptr() as *mut (u64, [u8; 256], [u8; 8]);
        let w_field_off = unsafe { std::ptr::addr_of!((*base_ptr).1) as usize - base_ptr as usize };
        let s_field_off = unsafe { std::ptr::addr_of!((*base_ptr).2) as usize - base_ptr as usize };
        let w_fd = shard.file.as_raw_fd();
        let s_fd = shard.scale_file.as_raw_fd();
        self.fds.clear();
        self.offsets.clear();
        self.lens.clear();
        self.op_copy_beg.clear();
        self.op_copy_end.clear();
        self.copy_dst_offs.clear();
        self.copy_leads.clear();
        self.copy_lens.clear();
        let mut can_stream = align <= 4096;
        let mut w_idx = 0usize;
        let mut s_idx = 0usize;
        while can_stream && (w_idx < n_runs || s_idx < n_s_runs) {
            let take_s = if s_idx < n_s_runs {
                if w_idx >= n_runs {
                    true
                } else {
                    self.s_runs[s_idx].start <= self.w_runs[w_idx].start
                }
            } else {
                false
            };
            if take_s {
                let s_start = self.s_runs[s_idx].start;
                let s_end = self.s_runs[s_idx].end;
                let s_page_off = self.s_runs[s_idx].page_off;
                let last_rid = rids[s_end - 1];
                let end_off = shard.scale_base + last_rid * 8 + 8;
                let need = ((end_off - s_page_off + mask) & !mask) as usize;
                if need > slot_bytes as usize {
                    can_stream = false;
                    break;
                }
                let beg = self.copy_dst_offs.len() as u32;
                for idx in s_start..s_end {
                    let rid = rids[idx];
                    let lead = (shard.scale_base + rid * 8 - s_page_off) as usize;
                    if lead + 8 > slot_bytes as usize {
                        can_stream = false;
                        break;
                    }
                    self.copy_dst_offs.push((idx * elem_stride + s_field_off) as u64);
                    self.copy_leads.push(lead as u16);
                    self.copy_lens.push(8u16);
                }
                if !can_stream {
                    break;
                }
                let end = self.copy_dst_offs.len() as u32;
                self.fds.push(s_fd);
                self.offsets.push(s_page_off);
                self.lens.push(need as u32);
                self.op_copy_beg.push(beg);
                self.op_copy_end.push(end);
                s_idx += 1;
            } else {
                let w_start = self.w_runs[w_idx].start;
                let w_end = self.w_runs[w_idx].end;
                let w_page_off = self.w_runs[w_idx].page_off;
                let last_rid = rids[w_end - 1];
                let end_off = shard.weight_base + last_rid * 256 + 256;
                let need = ((end_off - w_page_off + mask) & !mask) as usize;
                if need > slot_bytes as usize {
                    can_stream = false;
                    break;
                }
                let beg = self.copy_dst_offs.len() as u32;
                for idx in w_start..w_end {
                    let rid = rids[idx];
                    let lead = (shard.weight_base + rid * 256 - w_page_off) as usize;
                    if lead + 256 > slot_bytes as usize {
                        can_stream = false;
                        break;
                    }
                    self.copy_dst_offs.push((idx * elem_stride + w_field_off) as u64);
                    self.copy_leads.push(lead as u16);
                    self.copy_lens.push(256u16);
                }
                if !can_stream {
                    break;
                }
                let end = self.copy_dst_offs.len() as u32;
                self.fds.push(w_fd);
                self.offsets.push(w_page_off);
                self.lens.push(need as u32);
                self.op_copy_beg.push(beg);
                self.op_copy_end.push(end);
                w_idx += 1;
            }
        }
        if can_stream {
            let rc = unsafe {
                rad_uring_read_fixed_stream(
                    self.handle,
                    self.fds.as_ptr(),
                    self.offsets.as_ptr(),
                    self.lens.as_ptr(),
                    self.op_copy_beg.as_ptr(),
                    self.op_copy_end.as_ptr(),
                    self.copy_dst_offs.as_ptr(),
                    self.copy_leads.as_ptr(),
                    self.copy_lens.as_ptr(),
                    base_ptr as *mut u8,
                    self.fds.len() as u32,
                    max_inflight as u32,
                    slot_bytes,
                )
            };
            if rc == 0 {
                return true;
            }
            if rc != -5 {
                return false;
            }
        }
        self.read_chunk_batch(shard, rids, out, max_inflight, include_scales)
    }
}

impl Drop for UringLane {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { rad_uring_close(self.handle) };
            self.handle = std::ptr::null_mut();
            self.buf = std::ptr::null_mut();
        }
    }
}

struct EngramIoPool {
    state: Arc<(Mutex<IoPoolState>, Condvar)>,
    done_cv: Arc<(Mutex<bool>, Condvar)>,
    n_workers: usize,
    workers: Vec<std::thread::JoinHandle<()>>,
    uring_state: Arc<(Mutex<UringPoolState>, Condvar)>,
    uring_done_cv: Arc<(Mutex<bool>, Condvar)>,
    uring_workers: Vec<std::thread::JoinHandle<()>>,
    uring_total_qd: usize,
    scales_scratch: Vec<[u8; 8]>,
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
                let mut s_abuf = AlignedIoBuf([0u8; 8192]);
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
                    match batch {
                        Some(IoPoolJob::Full(b)) => {
                            loop {
                                let ridx = b.cursor.fetch_add(1, Ordering::Relaxed);
                                if ridx >= b.n_runs {
                                    break;
                                }
                                if !b.failed.load(Ordering::Relaxed) {
                                    let file = unsafe { &*(b.file_ptr as *const File) };
                                    let scale_file = unsafe { &*(b.scale_file_ptr as *const File) };
                                    let rids = unsafe { std::slice::from_raw_parts(b.rids_ptr as *const u64, b.n_items) };
                                    let runs = unsafe { std::slice::from_raw_parts(b.runs_ptr as *const PageRun, b.n_runs) };
                                    let out_base = b.out_ptr as *mut std::mem::MaybeUninit<(u64, [u8; 256], [u8; 8])>;
                                    let run = &runs[ridx];
                                    let last_rid = rids[run.end - 1];
                                    let end_off = b.weight_base + last_rid * 256 + 256;
                                    let mask = b.dio_align - 1;
                                    let need = ((end_off - run.page_off + mask) & !mask) as usize;
                                    let mut ok = true;
                                    if b.is_direct && need <= abuf.0.len() {
                                        let end_need = (end_off - run.page_off) as usize;
                                        let mut got = 0usize;
                                        while got < end_need {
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
                                                if read_exact_aligned(scale_file, b.scale_is_direct, b.dio_align, b.scale_base + rid * 8, &mut sbuf, &mut s_abuf).is_err() {
                                                    ok = false;
                                                    break;
                                                }
                                                unsafe {
                                                    (*out_base.add(idx)).write((rid, wbuf, sbuf));
                                                }
                                            }
                                        }
                                    } else {
                                        for idx in run.start..run.end {
                                            let rid = rids[idx];
                                            let mut wbuf = [0u8; 256];
                                            let mut sbuf = [0u8; 8];
                                            if read_exact_aligned(file, b.is_direct, b.dio_align, b.weight_base + rid * 256, &mut wbuf, &mut abuf).is_err()
                                                || read_exact_aligned(scale_file, b.scale_is_direct, b.dio_align, b.scale_base + rid * 8, &mut sbuf, &mut s_abuf).is_err()
                                            {
                                                ok = false;
                                                break;
                                            }
                                            unsafe {
                                                (*out_base.add(idx)).write((rid, wbuf, sbuf));
                                            }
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
                        Some(IoPoolJob::ScalesOnly(sb)) => {
                            loop {
                                let cidx = sb.cursor.fetch_add(1, Ordering::Relaxed);
                                if cidx >= sb.n_chunks {
                                    break;
                                }
                                if !sb.failed.load(Ordering::Relaxed) {
                                    let scale_file = unsafe { &*(sb.scale_file_ptr as *const File) };
                                    let rids = unsafe { std::slice::from_raw_parts(sb.rids_ptr as *const u64, sb.n_items) };
                                    let scales_base = sb.scales_ptr as *mut [u8; 8];
                                    let start = cidx * sb.chunk_size;
                                    let end = (start + sb.chunk_size).min(sb.n_items);
                                    for idx in start..end {
                                        let rid = rids[idx];
                                        let dst = unsafe { &mut *scales_base.add(idx) };
                                        if scale_file.read_exact_at(dst, sb.scale_base + rid * 8).is_err() {
                                            sb.failed.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                }
                                let prev = sb.done.fetch_add(1, Ordering::AcqRel);
                                if prev + 1 == sb.n_chunks {
                                    let (dl, dcond) = &*dcv;
                                    let mut dg = dl.lock().unwrap();
                                    *dg = true;
                                    dcond.notify_all();
                                }
                            }
                        }
                        None => {}
                    }
                }
            }));
        }
        let want_uring = std::env::var("RAD_ENGRAM_NO_URING").map(|v| v != "1").unwrap_or(true);
        let want_lanes = std::env::var("RAD_ENGRAM_URING_LANES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 8);
        let uring_total_qd = std::env::var("RAD_ENGRAM_URING_QD")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1024)
            .clamp(64, 2048);
        let uring_state = Arc::new((
            Mutex::new(UringPoolState {
                gen: 0,
                shutdown: false,
                batch: None,
            }),
            Condvar::new(),
        ));
        let uring_done_cv = Arc::new((Mutex::new(false), Condvar::new()));
        let mut uring_workers = Vec::with_capacity(if want_uring { want_lanes } else { 0 });
        if want_uring {
            for lane_id in 0..want_lanes {
                let ust = Arc::clone(&uring_state);
                let udcv = Arc::clone(&uring_done_cv);
                let (init_tx, init_rx) = mpsc::sync_channel::<bool>(1);
                let h = std::thread::spawn(move || {
                    let Some(mut lane) = UringLane::open_single() else {
                        let _ = init_tx.send(false);
                        return;
                    };
                    let _ = init_tx.send(true);
                    let mut last_gen = 0u64;
                    loop {
                        let batch = {
                            let (lock, cv) = &*ust;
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
                            if let Some(Some(job)) = b.slices.get(lane_id) {
                                let shard = unsafe { &*(job.shard_ptr as *const EngramShardFile) };
                                let rids = unsafe { std::slice::from_raw_parts(job.rids_ptr as *const u64, job.len) };
                                let out = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        job.out_ptr as *mut std::mem::MaybeUninit<(u64, [u8; 256], [u8; 8])>,
                                        job.len,
                                    )
                                };
                                let ok = lane.read_chunk_stream(
                                    shard,
                                    rids,
                                    out,
                                    job.max_inflight,
                                    job.include_scales,
                                );
                                if !ok {
                                    b.failed.store(true, Ordering::Release);
                                }
                                let prev = b.done.fetch_add(1, Ordering::AcqRel);
                                if prev + 1 == b.active {
                                    let (dl, dcond) = &*udcv;
                                    let mut dg = dl.lock().unwrap();
                                    *dg = true;
                                    dcond.notify_all();
                                }
                            }
                        }
                    }
                });
                if init_rx.recv().unwrap_or(false) {
                    uring_workers.push(h);
                } else {
                    let _ = h.join();
                    break;
                }
            }
        }
        Self {
            state,
            done_cv,
            n_workers,
            workers,
            uring_state,
            uring_done_cv,
            uring_workers,
            uring_total_qd,
            scales_scratch: Vec::new(),
        }
    }

    fn has_uring(&self) -> bool {
        !self.uring_workers.is_empty()
    }

    fn uring_lane_count(&self) -> usize {
        self.uring_workers.len()
    }

    fn read_batch(
        &mut self,
        shard: &EngramShardFile,
        rids: &[u64],
        out: &mut [std::mem::MaybeUninit<(u64, [u8; 256], [u8; 8])>],
    ) -> Result<()> {
        let n = rids.len();
        if n == 0 {
            return Ok(());
        }
        if n <= 2 || self.n_workers == 0 {
            let mut abuf = AlignedIoBuf([0u8; 8192]);
            let mut s_abuf = AlignedIoBuf([0u8; 8192]);
            for (i, &rid) in rids.iter().enumerate() {
                let mut wbuf = [0u8; 256];
                let mut sbuf = [0u8; 8];
                read_exact_aligned(&shard.file, shard.is_direct, shard.dio_align, shard.weight_base + rid * 256, &mut wbuf, &mut abuf)?;
                read_exact_aligned(&shard.scale_file, shard.scale_is_direct, shard.dio_align, shard.scale_base + rid * 8, &mut sbuf, &mut s_abuf)?;
                out[i].write((rid, wbuf, sbuf));
            }
            return Ok(());
        }
        if !self.uring_workers.is_empty() && shard.is_direct {
            let n_lanes = self.uring_workers.len();
            let active_lanes = if n >= 256 && n_lanes >= 2 {
                n_lanes.min(n / 64).max(1)
            } else {
                1
            };
            let lane_qd = (self.uring_total_qd / active_lanes).clamp(64, URING_MAX_QD);
            let include_scales = shard.scale_is_direct;
            let chunk = (n + active_lanes - 1) / active_lanes;
            let mut slices: Vec<Option<UringSliceJob>> = (0..n_lanes).map(|_| None).collect();
            let mut actual_active = 0usize;
            for li in 0..active_lanes {
                let st = li * chunk;
                if st >= n {
                    break;
                }
                let cnt = (n - st).min(chunk);
                if cnt == 0 {
                    break;
                }
                slices[li] = Some(UringSliceJob {
                    shard_ptr: (shard as *const EngramShardFile) as usize,
                    rids_ptr: unsafe { rids.as_ptr().add(st) } as usize,
                    out_ptr: unsafe { out.as_mut_ptr().add(st) } as usize,
                    len: cnt,
                    max_inflight: lane_qd,
                    include_scales,
                });
                actual_active += 1;
            }
            let uring_batch = Arc::new(UringBatch {
                slices,
                active: actual_active,
                done: AtomicUsize::new(0),
                failed: AtomicBool::new(false),
            });
            {
                let (dl, _) = &*self.uring_done_cv;
                *dl.lock().unwrap() = false;
            }
            {
                let (lock, cv) = &*self.uring_state;
                let mut g = lock.lock().unwrap();
                g.batch = Some(Arc::clone(&uring_batch));
                g.gen = g.gen.wrapping_add(1);
                cv.notify_all();
            }
            let mut scale_ok = true;
            if !include_scales {
                self.scales_scratch.resize(n, [0u8; 8]);
                if n >= 256 && self.n_workers > 0 {
                    let chunk_size = (n / (self.n_workers * 4)).clamp(16, 64);
                    let n_chunks = (n + chunk_size - 1) / chunk_size;
                    let scale_batch = Arc::new(ScaleBatch {
                        scale_file_ptr: (&shard.scale_file as *const File) as usize,
                        scale_base: shard.scale_base,
                        rids_ptr: rids.as_ptr() as usize,
                        scales_ptr: self.scales_scratch.as_mut_ptr() as usize,
                        n_items: n,
                        chunk_size,
                        n_chunks,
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
                        g.batch = Some(IoPoolJob::ScalesOnly(Arc::clone(&scale_batch)));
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
                    scale_ok = !scale_batch.failed.load(Ordering::Acquire);
                } else {
                    for (idx, &rid) in rids.iter().enumerate() {
                        if shard.scale_file.read_exact_at(&mut self.scales_scratch[idx], shard.scale_base + rid * 8).is_err() {
                            scale_ok = false;
                            break;
                        }
                    }
                }
            }
            {
                let (dl, dcond) = &*self.uring_done_cv;
                let mut dg = dl.lock().unwrap();
                while !*dg {
                    dg = dcond.wait(dg).unwrap();
                }
            }
            {
                let (lock, _) = &*self.uring_state;
                lock.lock().unwrap().batch = None;
            }
            let uring_ok = !uring_batch.failed.load(Ordering::Acquire);
            if uring_ok && scale_ok {
                if !include_scales {
                    for (o, sc) in out.iter_mut().zip(self.scales_scratch.iter()) {
                        unsafe {
                            std::ptr::addr_of_mut!((*o.as_mut_ptr()).2).write(*sc);
                        }
                    }
                    if self.scales_scratch.capacity() > 262144 {
                        self.scales_scratch = Vec::new();
                    }
                }
                return Ok(());
            }
            if !scale_ok {
                return Err(anyhow!("engram scale pread failed"));
            }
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
        let batch = Arc::new(IoBatch {
            file_ptr: (&shard.file as *const File) as usize,
            scale_file_ptr: (&shard.scale_file as *const File) as usize,
            is_direct: shard.is_direct,
            scale_is_direct: shard.scale_is_direct,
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
            g.batch = Some(IoPoolJob::Full(Arc::clone(&batch)));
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
            let (lock, cv) = &*self.uring_state;
            let mut g = lock.lock().unwrap();
            g.shutdown = true;
            g.batch = None;
            cv.notify_all();
        }
        for w in self.uring_workers.drain(..) {
            let _ = w.join();
        }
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

const BULK_MAX_READY: usize = 2;

struct BulkSlotPermit {
    budget: Arc<(Mutex<(usize, bool)>, Condvar)>,
}

impl Drop for BulkSlotPermit {
    fn drop(&mut self) {
        let should_trim = {
            let (lock, cv) = &*self.budget;
            let mut g = lock.lock().unwrap();
            g.0 = g.0.saturating_sub(1);
            cv.notify_all();
            g.0 == 0
        };
        #[cfg(target_os = "linux")]
        if should_trim {
            unsafe {
                malloc_trim(0);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = should_trim;
    }
}

pub struct EngramRowBuf {
    data: Vec<u8>,
    _permit: Option<BulkSlotPermit>,
}

impl EngramRowBuf {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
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

enum BulkReq {
    #[allow(dead_code)]
    Table {
        table_idx: usize,
        row_ids: Vec<u64>,
        tx: mpsc::SyncSender<Result<EngramRowBuf>>,
        cancel: Arc<AtomicBool>,
    },
    Seq {
        table_idx: usize,
        seq: Arc<Vec<i32>>,
        start_pos: usize,
        m: usize,
        tx: mpsc::SyncSender<Result<EngramRowBuf>>,
        cancel: Arc<AtomicBool>,
    },
    Ctx {
        table_idx: usize,
        ctx4: Arc<Vec<[i32; 4]>>,
        tx: mpsc::SyncSender<Result<EngramRowBuf>>,
        cancel: Arc<AtomicBool>,
    },
    Shutdown,
}

enum CacheInsReq {
    Insert {
        table_idx: usize,
        fetched: Vec<(u64, [u8; 256], [u8; 8])>,
    },
}

pub struct EngramPrefetch {
    rx: [Option<mpsc::Receiver<Result<EngramRowBuf>>>; 2],
    pending_t1: Option<(mpsc::Sender<PrefetchReq>, Vec<u64>)>,
    cancel: Option<(Arc<AtomicBool>, Arc<(Mutex<(usize, bool)>, Condvar)>)>,
}

impl Drop for EngramPrefetch {
    fn drop(&mut self) {
        self.rx[0] = None;
        self.rx[1] = None;
        self.pending_t1 = None;
        if let Some((flag, budget)) = self.cancel.take() {
            flag.store(true, Ordering::Release);
            let _g = budget.0.lock().unwrap();
            budget.1.notify_all();
        }
    }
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
    bulk_tx: mpsc::Sender<BulkReq>,
    bulk_thread: Option<std::thread::JoinHandle<()>>,
    bulk_budget: Arc<(Mutex<(usize, bool)>, Condvar)>,
    cache_ins_tx: Option<mpsc::SyncSender<CacheInsReq>>,
    cache_ins_stop: Arc<AtomicBool>,
    cache_ins_thread: Option<std::thread::JoinHandle<()>>,
    fast_tx: [mpsc::Sender<PrefetchReq>; 2],
    fast_threads: [Option<std::thread::JoinHandle<()>>; 2],
    apst_stop: Arc<AtomicBool>,
    apst_thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for EngramHost {
    fn drop(&mut self) {
        self.apst_stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.apst_thread.take() {
            let _ = h.join();
        }
        {
            let (lock, cv) = &*self.bulk_budget;
            let mut g = lock.lock().unwrap();
            g.1 = true;
            cv.notify_all();
        }
        let _ = self.bulk_tx.send(BulkReq::Shutdown);
        if let Some(h) = self.bulk_thread.take() {
            let _ = h.join();
        }
        self.cache_ins_stop.store(true, Ordering::Relaxed);
        drop(self.cache_ins_tx.take());
        if let Some(h) = self.cache_ins_thread.take() {
            let _ = h.join();
        }
        for tx in &self.fast_tx {
            let _ = tx.send(PrefetchReq::Shutdown);
        }
        for slot in &mut self.fast_threads {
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
        let scale = if e == 0 || e == 255 { 0.0f32 } else { f32::from_bits((e as u32) << 23) };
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
    let want_scale_direct = std::env::var("RAD_ENGRAM_SCALE_DIRECT")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let (scale_file, scale_is_direct) = if want_scale_direct {
        match OpenOptions::new().read(true).custom_flags(O_DIRECT_FLAG).open(path) {
            Ok(df) => (df, true),
            Err(_) => {
                let sf = File::open(path)?;
                unsafe {
                    posix_fadvise(sf.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
                }
                (sf, false)
            }
        }
    } else {
        let sf = File::open(path)?;
        unsafe {
            posix_fadvise(sf.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
        }
        (sf, false)
    };
    let (io_file, is_direct) = if want_direct {
        match OpenOptions::new().read(true).custom_flags(O_DIRECT_FLAG).open(path) {
            Ok(df) => (df, true),
            Err(_) => (f, false),
        }
    } else {
        (f, false)
    };
    let dio_align = if is_direct || scale_is_direct {
        let probe_f = if is_direct { &io_file } else { &scale_file };
        let mut probe = AlignedIoBuf([0u8; 8192]);
        if probe_f.read_at(&mut probe.0[..512], 0).map(|n| n == 512).unwrap_or(false) {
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
        scale_is_direct,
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

fn parse_engram_aux_token_map(raw: &[u8], vocab_size: usize) -> Option<(Vec<i64>, usize)> {
    if raw.len() < 8 {
        return None;
    }
    let hlen = u64::from_le_bytes(raw[0..8].try_into().ok()?) as usize;
    let data_base = 8usize.checked_add(hlen)?;
    if data_base > raw.len() {
        return None;
    }
    let hdr: serde_json::Value = serde_json::from_slice(&raw[8..data_base]).ok()?;
    let tm = hdr.get("token_map")?;
    let dtype = tm.get("dtype")?.as_str()?;
    let offs = tm.get("data_offsets")?.as_array()?;
    if offs.len() != 2 {
        return None;
    }
    let a = data_base.checked_add(offs[0].as_u64()? as usize)?;
    let b = data_base.checked_add(offs[1].as_u64()? as usize)?;
    if a > b || b > raw.len() {
        return None;
    }
    let slice = &raw[a..b];
    let mut map = Vec::with_capacity(vocab_size);
    let mut mx = 0i64;
    match dtype {
        "I32" => {
            if slice.len() != vocab_size * 4 {
                return None;
            }
            for ch in slice.chunks_exact(4) {
                let v = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as i64;
                if v > mx {
                    mx = v;
                }
                map.push(v);
            }
        }
        "U32" => {
            if slice.len() != vocab_size * 4 {
                return None;
            }
            for ch in slice.chunks_exact(4) {
                let v = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as i64;
                if v > mx {
                    mx = v;
                }
                map.push(v);
            }
        }
        "I64" => {
            if slice.len() != vocab_size * 8 {
                return None;
            }
            for ch in slice.chunks_exact(8) {
                let v = i64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
                if v > mx {
                    mx = v;
                }
                map.push(v);
            }
        }
        _ => return None,
    }
    Some((map, (mx + 1) as usize))
}

fn load_precomputed_token_map(
    engram_dir: &Path,
    model_dir: Option<&Path>,
    vocab_size: usize,
) -> Option<(Vec<i64>, usize, String)> {
    let mut aux_candidates = vec![engram_dir.join("engram_aux.safetensors")];
    if let Some(mdir) = model_dir {
        aux_candidates.push(mdir.join("engram").join("engram_aux.safetensors"));
        aux_candidates.push(mdir.join("engram_aux.safetensors"));
    }
    for aux_path in aux_candidates {
        if let Ok(raw) = std::fs::read(&aux_path) {
            if let Some((map, cv)) = parse_engram_aux_token_map(&raw, vocab_size) {
                return Some((map, cv, format!("engram_aux.safetensors:{}", aux_path.display())));
            }
        }
    }
    let mut bin_candidates = vec![engram_dir.join("engram-token-map.bin")];
    if let Some(mdir) = model_dir {
        bin_candidates.push(mdir.join("engram").join("engram-token-map.bin"));
    }
    for bin_path in bin_candidates {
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
                return Some((map, (mx + 1) as usize, format!("engram-token-map.bin:{}", bin_path.display())));
            }
        }
    }
    let json_path = engram_dir.join("dsv41_token_map.json");
    if let Ok(text) = std::fs::read_to_string(&json_path) {
        if let Ok(ids) = serde_json::from_str::<Vec<i64>>(&text) {
            if ids.len() == vocab_size {
                let mx = ids.iter().copied().max().unwrap_or(0);
                return Some((ids, (mx + 1) as usize, format!("dsv41_token_map.json:{}", json_path.display())));
            }
        }
    }
    None
}

impl EngramInner {
    fn compute_row_ids_seq(&self, table_idx: usize, history: &[i32], start_pos: usize, m: usize) -> Vec<u64> {
        let shard = &self.shards[table_idx];
        let mut row_ids = vec![0u64; m * 24];
        if m >= 1024 {
            let n_t = 8usize.min(m / 256).max(1);
            let ch = (m + n_t - 1) / n_t;
            let token_map = self.token_map.as_slice();
            let pad_comp = self.pad_comp;
            std::thread::scope(|s| {
                let mut rem = row_ids.as_mut_slice();
                for ti in 0..n_t {
                    let st = ti * ch;
                    if st >= m {
                        break;
                    }
                    let cnt = (m - st).min(ch);
                    let (out_ch, rest) = rem.split_at_mut(cnt * 24);
                    rem = rest;
                    s.spawn(move || {
                        for local_mr in 0..cnt {
                            let pos = start_pos + st + local_mr;
                            let mut c = [pad_comp; 4];
                            for k in 0..4 {
                                if pos >= k {
                                    let tid = history.get(pos - k).copied().unwrap_or(2) as usize;
                                    c[k] = token_map.get(tid).copied().unwrap_or(pad_comp);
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
                                    out_ch[local_mr * 24 + col] = (shard.offsets[col] + mix.rem_euclid(shard.primes[col])) as u64;
                                }
                            }
                        }
                    });
                }
            });
            return row_ids;
        }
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

    #[allow(dead_code)]
    fn lookup_row_ids_buf(&self, table_idx: usize, row_ids: &[u64]) -> Result<EngramRowBuf> {
        Ok(EngramRowBuf {
            data: self.lookup_row_ids_packed(table_idx, row_ids)?,
            _permit: None,
        })
    }

    fn lookup_row_ids_packed_core(
        &self,
        table_idx: usize,
        row_ids: &[u64],
        quick: Option<&mut QuickUring>,
        defer_cache: bool,
    ) -> Result<(Vec<u8>, Vec<(u64, [u8; 256], [u8; 8])>)> {
        let shard = &self.shards[table_idx];
        let cache = &self.caches[table_idx];
        let total_cols = row_ids.len();
        if total_cols == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let total_bytes = total_cols * 264;
        let mut out_raw: Vec<std::mem::MaybeUninit<u8>> = Vec::with_capacity(total_bytes);
        unsafe {
            out_raw.set_len(total_bytes);
        }
        let mut sorted_rids: Vec<u64>;
        let mut col_miss_idx: Vec<u32>;
        if total_cols >= 2048 {
            let n_t = 8usize.min(total_cols / 256).max(1);
            let ch = (total_cols + n_t - 1) / n_t;
            let mut per_t_misses: Vec<Vec<(u64, u32)>> = vec![Vec::new(); n_t];
            let mut per_t_max: Vec<u64> = vec![0u64; n_t];
            std::thread::scope(|s| {
                let mut out_rem = out_raw.as_mut_slice();
                let mut pm_iter = per_t_misses.iter_mut();
                let mut mx_iter = per_t_max.iter_mut();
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
                    let mx_out = mx_iter.next().unwrap();
                    s.spawn(move || {
                        let mut lmax = 0u64;
                        for (li, &rid) in rslice.iter().enumerate() {
                            let dst = &mut out_ch[li * 264..(li + 1) * 264];
                            if !cache.get_into_uninit(rid, dst) {
                                mvec.push((rid, (st + li) as u32));
                                if rid > lmax {
                                    lmax = rid;
                                }
                            }
                        }
                        *mx_out = lmax;
                    });
                }
            });
            let total_miss: usize = per_t_misses.iter().map(|v| v.len()).sum();
            if total_miss == 0 {
                let out = unsafe {
                    let mut md = std::mem::ManuallyDrop::new(out_raw);
                    Vec::from_raw_parts(md.as_mut_ptr() as *mut u8, md.len(), md.capacity())
                };
                return Ok((out, Vec::new()));
            }
            col_miss_idx = vec![u32::MAX; total_cols];
            if total_cols >= 4096 && total_miss >= 1024 {
                let max_rid = per_t_max.into_iter().max().unwrap_or(0);
                let span = (max_rid / 8) + 1;
                let bcap = total_miss / 8 + 64;
                let mut buckets: Vec<Vec<(u64, u32)>> = (0..8)
                    .map(|_| Vec::with_capacity(bcap))
                    .collect();
                for mvec in per_t_misses {
                    for (rid, ci) in mvec {
                        let bi = ((rid / span) as usize).min(7);
                        buckets[bi].push((rid, ci));
                    }
                }
                let mut uniq_counts = [0usize; 8];
                std::thread::scope(|s| {
                    for (bvec, ucnt) in buckets.iter_mut().zip(uniq_counts.iter_mut()) {
                        s.spawn(move || {
                            if bvec.is_empty() {
                                return;
                            }
                            bvec.sort_unstable_by_key(|&(rid, _)| rid);
                            let mut u = 1usize;
                            let mut prev = bvec[0].0;
                            for &(rid, _) in &bvec[1..] {
                                if rid != prev {
                                    prev = rid;
                                    u += 1;
                                }
                            }
                            *ucnt = u;
                        });
                    }
                });
                let total_uniq: usize = uniq_counts.iter().sum();
                sorted_rids = Vec::with_capacity(total_uniq);
                for bvec in buckets {
                    if bvec.is_empty() {
                        continue;
                    }
                    let mut first = true;
                    let mut prev = 0u64;
                    let mut cur_si = 0u32;
                    for (rid, ci) in bvec {
                        if first || rid != prev {
                            cur_si = sorted_rids.len() as u32;
                            sorted_rids.push(rid);
                            prev = rid;
                            first = false;
                        }
                        col_miss_idx[ci as usize] = cur_si;
                    }
                }
            } else {
                let mut flat: Vec<(u64, u32)> = Vec::with_capacity(total_miss);
                for mvec in per_t_misses {
                    flat.extend_from_slice(&mvec);
                }
                flat.sort_unstable_by_key(|&(rid, _)| rid);
                sorted_rids = Vec::with_capacity(total_miss);
                let mut first = true;
                let mut prev = 0u64;
                let mut cur_si = 0u32;
                for (rid, ci) in flat {
                    if first || rid != prev {
                        cur_si = sorted_rids.len() as u32;
                        sorted_rids.push(rid);
                        prev = rid;
                        first = false;
                    }
                    col_miss_idx[ci as usize] = cur_si;
                }
            }
        } else {
            let mut flat: Vec<(u64, u32)> = Vec::new();
            for (ci, &rid) in row_ids.iter().enumerate() {
                let dst = &mut out_raw[ci * 264..(ci + 1) * 264];
                if !cache.get_into_uninit(rid, dst) {
                    flat.push((rid, ci as u32));
                }
            }
            if flat.is_empty() {
                let out = unsafe {
                    let mut md = std::mem::ManuallyDrop::new(out_raw);
                    Vec::from_raw_parts(md.as_mut_ptr() as *mut u8, md.len(), md.capacity())
                };
                return Ok((out, Vec::new()));
            }
            flat.sort_unstable_by_key(|&(rid, _)| rid);
            col_miss_idx = vec![u32::MAX; total_cols];
            sorted_rids = Vec::with_capacity(flat.len());
            let mut first = true;
            let mut prev = 0u64;
            let mut cur_si = 0u32;
            for (rid, ci) in flat {
                if first || rid != prev {
                    cur_si = sorted_rids.len() as u32;
                    sorted_rids.push(rid);
                    prev = rid;
                    first = false;
                }
                col_miss_idx[ci as usize] = cur_si;
            }
        }
        let n_miss = sorted_rids.len();
        let mut fetched_raw: Vec<std::mem::MaybeUninit<(u64, [u8; 256], [u8; 8])>> = Vec::with_capacity(n_miss);
        unsafe {
            fetched_raw.set_len(n_miss);
        }
        let is_bulk = total_cols > 64 * 24;
        let _bulk_guard = if is_bulk {
            self.bulk_active.fetch_add(1, Ordering::Relaxed);
            Some(BulkGuard(&self.bulk_active))
        } else {
            None
        };
        let done_quick = if !is_bulk {
            if let Some(q) = quick {
                q.read_small(shard, &sorted_rids, &mut fetched_raw)
            } else {
                false
            }
        } else {
            false
        };
        if !done_quick {
            let mut pool = self.io_pool.lock().unwrap();
            pool.read_batch(shard, &sorted_rids, &mut fetched_raw)?;
        }
        let fetched: Vec<(u64, [u8; 256], [u8; 8])> = unsafe {
            let mut md = std::mem::ManuallyDrop::new(fetched_raw);
            Vec::from_raw_parts(
                md.as_mut_ptr() as *mut (u64, [u8; 256], [u8; 8]),
                md.len(),
                md.capacity(),
            )
        };
        if total_cols >= 4096 {
            let n_t = 8usize;
            let ch = (total_cols + n_t - 1) / n_t;
            let fetched_ref = fetched.as_slice();
            std::thread::scope(|s| {
                let mut out_rem = out_raw.as_mut_slice();
                let mut cm_rem = col_miss_idx.as_slice();
                for _ in 0..n_t {
                    if cm_rem.is_empty() {
                        break;
                    }
                    let cnt = cm_rem.len().min(ch);
                    let (out_ch, o_rest) = out_rem.split_at_mut(cnt * 264);
                    let (cm_ch, c_rest) = cm_rem.split_at(cnt);
                    out_rem = o_rest;
                    cm_rem = c_rest;
                    s.spawn(move || {
                        for (li, &si) in cm_ch.iter().enumerate() {
                            if si != u32::MAX {
                                let (_, ref wb, ref sb) = fetched_ref[si as usize];
                                unsafe {
                                    let dst_ptr = out_ch.as_mut_ptr().add(li * 264) as *mut u8;
                                    std::ptr::copy_nonoverlapping(wb.as_ptr(), dst_ptr, 256);
                                    std::ptr::copy_nonoverlapping(sb.as_ptr(), dst_ptr.add(256), 8);
                                }
                            }
                        }
                    });
                }
            });
        } else {
            for (ci, &si) in col_miss_idx.iter().enumerate() {
                if si != u32::MAX {
                    let (_, ref wb, ref sb) = fetched[si as usize];
                    unsafe {
                        let dst_ptr = out_raw.as_mut_ptr().add(ci * 264) as *mut u8;
                        std::ptr::copy_nonoverlapping(wb.as_ptr(), dst_ptr, 256);
                        std::ptr::copy_nonoverlapping(sb.as_ptr(), dst_ptr.add(256), 8);
                    }
                }
            }
        }
        let out = unsafe {
            let mut md = std::mem::ManuallyDrop::new(out_raw);
            Vec::from_raw_parts(md.as_mut_ptr() as *mut u8, md.len(), md.capacity())
        };
        if defer_cache {
            Ok((out, fetched))
        } else {
            if fetched.len() <= 262144 {
                cache.insert_batch(&fetched);
            }
            Ok((out, Vec::new()))
        }
    }

    fn lookup_row_ids_packed_with_quick(
        &self,
        table_idx: usize,
        row_ids: &[u64],
        quick: Option<&mut QuickUring>,
    ) -> Result<Vec<u8>> {
        self.lookup_row_ids_packed_core(table_idx, row_ids, quick, false)
            .map(|(data, _)| data)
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
        let mut fetched_raw: Vec<std::mem::MaybeUninit<(u64, [u8; 256], [u8; 8])>> = Vec::with_capacity(n_miss);
        unsafe {
            fetched_raw.set_len(n_miss);
        }
        {
            let mut pool = self.io_pool.lock().unwrap();
            pool.read_batch(shard, &sorted_rids, &mut fetched_raw)?;
        }
        let fetched: Vec<(u64, [u8; 256], [u8; 8])> = unsafe {
            let mut md = std::mem::ManuallyDrop::new(fetched_raw);
            Vec::from_raw_parts(
                md.as_mut_ptr() as *mut (u64, [u8; 256], [u8; 8]),
                md.len(),
                md.capacity(),
            )
        };
        let mut orig_to_sorted = vec![0usize; n_miss];
        for (s_i, &(_, orig_i)) in order.iter().enumerate() {
            orig_to_sorted[orig_i] = s_i;
        }
        if total_cols <= 64 * 24 {
            cache.insert_batch(&fetched);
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
    #[allow(dead_code)]
    pub fn open(engram_dir: &Path, tok: Option<&Tokenizer>, vocab_size: usize, pad_token_id: usize) -> Result<Self> {
        Self::open_with_model_dir(engram_dir, None, tok, vocab_size, pad_token_id)
    }

    pub fn open_with_model_dir(
        engram_dir: &Path,
        model_dir: Option<&Path>,
        tok: Option<&Tokenizer>,
        vocab_size: usize,
        pad_token_id: usize,
    ) -> Result<Self> {
        let (token_map, comp_vocab, token_map_src) = match load_precomputed_token_map(engram_dir, model_dir, vocab_size) {
            Some(triple) => triple,
            None => {
                let t = tok.ok_or_else(|| anyhow!("engram token_map missing and tokenizer not provided"))?;
                let (m, cv) = build_compressed_token_map(t, vocab_size)?;
                eprintln!("[engram] WARNING: engram_aux.safetensors not found, using tokenizer normalizer fallback (compressed_vocab={cv})");
                (m, cv, "fallback_tokenizer_normalizer".to_string())
            }
        };
        let pad_comp = token_map.get(pad_token_id).copied().unwrap_or(0);
        let (p1, p2) = generate_engram_primes();
        let s1 = open_engram_shard(&engram_dir.join("model-00047-of-00048.safetensors"), 1, p1, LAYER_MULTS[0])?;
        let s2 = open_engram_shard(&engram_dir.join("model-00048-of-00048.safetensors"), 14, p2, LAYER_MULTS[1])?;
        let is_direct = s1.is_direct && s2.is_direct;
        let scale_direct = s1.scale_is_direct && s2.scale_is_direct;
        let dio_align = s1.dio_align.max(s2.dio_align);
        let cache_slots = std::env::var("RAD_ENGRAM_CACHE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1 << 19);
        let io_threads = std::env::var("RAD_ENGRAM_IO_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(32)
            .clamp(4, 128);
        let bulk_max_ready = std::env::var("RAD_ENGRAM_BULK_MAX_READY")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(BULK_MAX_READY)
            .clamp(2, 6);
        let c0 = TableRowCache::new(cache_slots);
        let c1 = TableRowCache::new(cache_slots);
        let io_pool_inst = EngramIoPool::new(io_threads);
        let has_uring = io_pool_inst.has_uring();
        let uring_lanes = io_pool_inst.uring_lane_count();
        let inner = Arc::new(EngramInner {
            token_map,
            pad_comp,
            shards: vec![s1, s2],
            caches: vec![c0, c1],
            io_pool: Mutex::new(io_pool_inst),
            e4m3_lut: build_e4m3_lut(),
            bulk_active: AtomicUsize::new(0),
        });
        let bulk_budget = Arc::new((Mutex::new((0usize, false)), Condvar::new()));
        let (bulk_tx, bulk_rx) = mpsc::channel::<BulkReq>();
        let (cache_ins_tx, cache_ins_rx) = mpsc::sync_channel::<CacheInsReq>(1);
        let cache_ins_stop = Arc::new(AtomicBool::new(false));
        let cache_ins_th = {
            let bg = Arc::clone(&inner);
            let stop_f = Arc::clone(&cache_ins_stop);
            std::thread::spawn(move || {
                while let Ok(req) = cache_ins_rx.recv() {
                    if stop_f.load(Ordering::Relaxed) {
                        break;
                    }
                    match req {
                        CacheInsReq::Insert { table_idx, fetched } => {
                            bg.caches[table_idx].insert_batch(&fetched);
                        }
                    }
                }
            })
        };
        let bulk_th = {
            let bg = Arc::clone(&inner);
            let budget = Arc::clone(&bulk_budget);
            let ins_tx = cache_ins_tx.clone();
            std::thread::spawn(move || {
                let mut quick = QuickUring::new();
                while let Ok(req) = bulk_rx.recv() {
                    match req {
                        BulkReq::Table { table_idx, row_ids, tx, cancel } => {
                            if cancel.load(Ordering::Acquire) {
                                continue;
                            }
                            let permit = {
                                let (lock, cv) = &*budget;
                                let mut g = lock.lock().unwrap();
                                while g.0 >= bulk_max_ready && !g.1 && !cancel.load(Ordering::Acquire) {
                                    g = cv.wait(g).unwrap();
                                }
                                if g.1 || cancel.load(Ordering::Acquire) {
                                    None
                                } else {
                                    g.0 += 1;
                                    Some(BulkSlotPermit { budget: Arc::clone(&budget) })
                                }
                            };
                            let Some(permit) = permit else {
                                continue;
                            };
                            match bg.lookup_row_ids_packed_core(table_idx, &row_ids, Some(&mut quick), true) {
                                Ok((data, fetched)) => {
                                    let sent_ok = tx.send(Ok(EngramRowBuf { data, _permit: Some(permit) })).is_ok();
                                    if sent_ok && !fetched.is_empty() && fetched.len() <= 262144 {
                                        let _ = ins_tx.try_send(CacheInsReq::Insert { table_idx, fetched });
                                    }
                                }
                                Err(e) => {
                                    let _ = tx.send(Err(e));
                                }
                            }
                        }
                        BulkReq::Seq { table_idx, seq, start_pos, m, tx, cancel } => {
                            if cancel.load(Ordering::Acquire) {
                                continue;
                            }
                            let permit = {
                                let (lock, cv) = &*budget;
                                let mut g = lock.lock().unwrap();
                                while g.0 >= bulk_max_ready && !g.1 && !cancel.load(Ordering::Acquire) {
                                    g = cv.wait(g).unwrap();
                                }
                                if g.1 || cancel.load(Ordering::Acquire) {
                                    None
                                } else {
                                    g.0 += 1;
                                    Some(BulkSlotPermit { budget: Arc::clone(&budget) })
                                }
                            };
                            let Some(permit) = permit else {
                                continue;
                            };
                            let row_ids = bg.compute_row_ids_seq(table_idx, &seq, start_pos, m);
                            match bg.lookup_row_ids_packed_core(table_idx, &row_ids, Some(&mut quick), true) {
                                Ok((data, fetched)) => {
                                    let sent_ok = tx.send(Ok(EngramRowBuf { data, _permit: Some(permit) })).is_ok();
                                    if sent_ok && !fetched.is_empty() && fetched.len() <= 262144 {
                                        let _ = ins_tx.try_send(CacheInsReq::Insert { table_idx, fetched });
                                    }
                                }
                                Err(e) => {
                                    let _ = tx.send(Err(e));
                                }
                            }
                        }
                        BulkReq::Ctx { table_idx, ctx4, tx, cancel } => {
                            if cancel.load(Ordering::Acquire) {
                                continue;
                            }
                            let permit = {
                                let (lock, cv) = &*budget;
                                let mut g = lock.lock().unwrap();
                                while g.0 >= bulk_max_ready && !g.1 && !cancel.load(Ordering::Acquire) {
                                    g = cv.wait(g).unwrap();
                                }
                                if g.1 || cancel.load(Ordering::Acquire) {
                                    None
                                } else {
                                    g.0 += 1;
                                    Some(BulkSlotPermit { budget: Arc::clone(&budget) })
                                }
                            };
                            let Some(permit) = permit else {
                                continue;
                            };
                            let row_ids = bg.compute_row_ids_ctx(table_idx, &ctx4);
                            match bg.lookup_row_ids_packed_core(table_idx, &row_ids, Some(&mut quick), true) {
                                Ok((data, fetched)) => {
                                    let sent_ok = tx.send(Ok(EngramRowBuf { data, _permit: Some(permit) })).is_ok();
                                    if sent_ok && !fetched.is_empty() && fetched.len() <= 262144 {
                                        let _ = ins_tx.try_send(CacheInsReq::Insert { table_idx, fetched });
                                    }
                                }
                                Err(e) => {
                                    let _ = tx.send(Err(e));
                                }
                            }
                        }
                        BulkReq::Shutdown => break,
                    }
                }
            })
        };
        let spawn_standing = |table_idx: usize, rx: mpsc::Receiver<PrefetchReq>, bg: Arc<EngramInner>| {
            std::thread::spawn(move || {
                let mut quick = QuickUring::new();
                let mut last_small = false;
                let mut pending_tables: std::collections::VecDeque<PrefetchReq> = std::collections::VecDeque::new();
                loop {
                    let first = if let Some(t) = pending_tables.pop_front() {
                        t
                    } else if last_small && bg.bulk_active.load(Ordering::Relaxed) == 0 {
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
                    let mut shutdown = false;
                    let mut warm_ids: Option<Vec<u64>> = None;
                    for item in std::iter::once(first).chain(std::iter::from_fn(|| rx.try_recv().ok())) {
                        match item {
                            PrefetchReq::Table { row_ids, tx } => {
                                pending_tables.push_back(PrefetchReq::Table { row_ids, tx });
                            }
                            PrefetchReq::Warm { row_ids } => {
                                if pending_tables.is_empty() {
                                    if let Some(ref mut acc) = warm_ids {
                                        if acc.len() + row_ids.len() <= 48 * 24 {
                                            acc.extend_from_slice(&row_ids);
                                        } else {
                                            *acc = row_ids;
                                        }
                                    } else {
                                        warm_ids = Some(row_ids);
                                    }
                                }
                            }
                            PrefetchReq::Shutdown => {
                                shutdown = true;
                                break;
                            }
                        }
                    }
                    if shutdown {
                        break;
                    }
                    let req = if let Some(t) = pending_tables.pop_front() {
                        t
                    } else if let Some(row_ids) = warm_ids {
                        PrefetchReq::Warm { row_ids }
                    } else {
                        continue;
                    };
                    match req {
                        PrefetchReq::Table { row_ids, tx } => {
                            last_small = !row_ids.is_empty() && row_ids.len() <= 64 * 24;
                            match bg.lookup_row_ids_packed_core(table_idx, &row_ids, Some(&mut quick), true) {
                                Ok((data, fetched)) => {
                                    let sent_ok = tx.send(Ok(EngramRowBuf { data, _permit: None })).is_ok();
                                    if sent_ok && !fetched.is_empty() && fetched.len() <= 262144 {
                                        bg.caches[table_idx].insert_batch(&fetched);
                                    }
                                }
                                Err(e) => {
                                    let _ = tx.send(Err(e));
                                }
                            }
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
        let (fast_tx0, fast_rx0) = mpsc::channel::<PrefetchReq>();
        let (fast_tx1, fast_rx1) = mpsc::channel::<PrefetchReq>();
        let fth0 = spawn_standing(0, fast_rx0, Arc::clone(&inner));
        let fth1 = spawn_standing(1, fast_rx1, Arc::clone(&inner));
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
        println!("[engram] opened tables (token_map={token_map_src}, compressed_vocab={comp_vocab}, cache_slots={cache_slots}, io_threads={io_threads}, direct={is_direct}, scale_direct={scale_direct}, dio_align={dio_align}, uring={has_uring}, uring_lanes={uring_lanes}, bulk_max_ready={bulk_max_ready}, bulk_fifo=true, apst={want_apst})");
        Ok(Self {
            inner,
            bulk_tx,
            bulk_thread: Some(bulk_th),
            bulk_budget,
            cache_ins_tx: Some(cache_ins_tx),
            cache_ins_stop,
            cache_ins_thread: Some(cache_ins_th),
            fast_tx: [fast_tx0, fast_tx1],
            fast_threads: [Some(fth0), Some(fth1)],
            apst_stop,
            apst_thread,
        })
    }

    #[allow(dead_code)]
    fn enqueue_bulk_fifo(&self, r0: Vec<u64>, r1: Vec<u64>) -> EngramPrefetch {
        let (tx0, rx0) = mpsc::sync_channel(1);
        let (tx1, rx1) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let _ = self.bulk_tx.send(BulkReq::Table {
            table_idx: 0,
            row_ids: r0,
            tx: tx0,
            cancel: Arc::clone(&cancel),
        });
        let _ = self.bulk_tx.send(BulkReq::Table {
            table_idx: 1,
            row_ids: r1,
            tx: tx1,
            cancel: Arc::clone(&cancel),
        });
        EngramPrefetch {
            rx: [Some(rx0), Some(rx1)],
            pending_t1: None,
            cancel: Some((cancel, Arc::clone(&self.bulk_budget))),
        }
    }

    pub fn start_prefetch_seq(&self, history: &[i32], start_pos: usize, m: usize) -> EngramPrefetch {
        let lo = start_pos.saturating_sub(3);
        let rel_start = start_pos - lo;
        let need_end = start_pos + m;
        let copy_lo = lo.min(history.len());
        let copy_hi = need_end.min(history.len());
        let mut seq = Vec::with_capacity(rel_start + m);
        seq.extend_from_slice(&history[copy_lo..copy_hi]);
        let target_len = rel_start + m;
        if seq.len() < target_len {
            seq.resize(target_len, 2i32);
        }
        let seq = Arc::new(seq);
        let (tx0, rx0) = mpsc::sync_channel(1);
        let (tx1, rx1) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let _ = self.bulk_tx.send(BulkReq::Seq {
            table_idx: 0,
            seq: Arc::clone(&seq),
            start_pos: rel_start,
            m,
            tx: tx0,
            cancel: Arc::clone(&cancel),
        });
        let _ = self.bulk_tx.send(BulkReq::Seq {
            table_idx: 1,
            seq,
            start_pos: rel_start,
            m,
            tx: tx1,
            cancel: Arc::clone(&cancel),
        });
        EngramPrefetch {
            rx: [Some(rx0), Some(rx1)],
            pending_t1: None,
            cancel: Some((cancel, Arc::clone(&self.bulk_budget))),
        }
    }

    pub fn start_prefetch_ctx(&self, ctx4: &[[i32; 4]]) -> EngramPrefetch {
        if ctx4.len() >= 64 {
            let ctx_arc = Arc::new(ctx4.to_vec());
            let (tx0, rx0) = mpsc::sync_channel(1);
            let (tx1, rx1) = mpsc::sync_channel(1);
            let cancel = Arc::new(AtomicBool::new(false));
            let _ = self.bulk_tx.send(BulkReq::Ctx {
                table_idx: 0,
                ctx4: Arc::clone(&ctx_arc),
                tx: tx0,
                cancel: Arc::clone(&cancel),
            });
            let _ = self.bulk_tx.send(BulkReq::Ctx {
                table_idx: 1,
                ctx4: ctx_arc,
                tx: tx1,
                cancel: Arc::clone(&cancel),
            });
            return EngramPrefetch {
                rx: [Some(rx0), Some(rx1)],
                pending_t1: None,
                cancel: Some((cancel, Arc::clone(&self.bulk_budget))),
            };
        }
        let r0 = self.inner.compute_row_ids_ctx(0, ctx4);
        let r1 = self.inner.compute_row_ids_ctx(1, ctx4);
        let (tx0, rx0) = mpsc::sync_channel(1);
        let (tx1, rx1) = mpsc::sync_channel(1);
        let _ = self.fast_tx[0].send(PrefetchReq::Table { row_ids: r0, tx: tx0 });
        let _ = self.fast_tx[1].send(PrefetchReq::Table { row_ids: r1, tx: tx1 });
        EngramPrefetch {
            rx: [Some(rx0), Some(rx1)],
            pending_t1: None,
            cancel: None,
        }
    }

    pub fn start_prefetch_ctx_staged(&self, ctx4: &[[i32; 4]]) -> EngramPrefetch {
        if ctx4.len() >= 64 {
            return self.start_prefetch_ctx(ctx4);
        }
        let r0 = self.inner.compute_row_ids_ctx(0, ctx4);
        let r1 = self.inner.compute_row_ids_ctx(1, ctx4);
        static STAGED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let staged = *STAGED.get_or_init(|| std::env::var("RAD_ENGRAM_STAGED").map(|v| v != "0").unwrap_or(true));
        if !staged {
            let (tx0, rx0) = mpsc::sync_channel(1);
            let (tx1, rx1) = mpsc::sync_channel(1);
            let _ = self.fast_tx[0].send(PrefetchReq::Table { row_ids: r0, tx: tx0 });
            let _ = self.fast_tx[1].send(PrefetchReq::Table { row_ids: r1, tx: tx1 });
            return EngramPrefetch {
                rx: [Some(rx0), Some(rx1)],
                pending_t1: None,
                cancel: None,
            };
        }
        let (tx0, rx0) = mpsc::sync_channel(1);
        let tx1 = self.fast_tx[1].clone();
        let _ = self.fast_tx[0].send(PrefetchReq::Table { row_ids: r0, tx: tx0 });
        EngramPrefetch {
            rx: [Some(rx0), None],
            pending_t1: Some((tx1, r1)),
            cancel: None,
        }
    }

    pub fn warm_table0_only_ctx(&self, ctx4: &[[i32; 4]]) {
        if ctx4.is_empty() {
            return;
        }
        static WARM_T0_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let t0_only = *WARM_T0_ONLY.get_or_init(|| {
            std::env::var("RAD_ENGRAM_WARM_T0_ONLY")
                .map(|v| v != "0" && v.to_lowercase() != "false")
                .unwrap_or(true)
        });
        if t0_only {
            let r0 = self.inner.compute_row_ids_ctx(0, ctx4);
            let _ = self.fast_tx[0].send(PrefetchReq::Warm { row_ids: r0 });
        } else {
            self.warm_table0_ctx(ctx4);
        }
    }

    pub fn warm_table0_ctx(&self, ctx4: &[[i32; 4]]) {
        if ctx4.is_empty() {
            return;
        }
        let r0 = self.inner.compute_row_ids_ctx(0, ctx4);
        let r1 = self.inner.compute_row_ids_ctx(1, ctx4);
        let _ = self.fast_tx[0].send(PrefetchReq::Warm { row_ids: r0 });
        let _ = self.fast_tx[1].send(PrefetchReq::Warm { row_ids: r1 });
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
    fn parses_engram_aux_safetensors_token_map() {
        let hdr = br#"{"token_map":{"dtype":"I32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(hdr);
        for v in [0i32, 7, 2, 11] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let (map, cv) = parse_engram_aux_token_map(&raw, 4).unwrap();
        assert_eq!(map, vec![0, 7, 2, 11]);
        assert_eq!(cv, 12);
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

    #[test]
    fn row_cache_parallel_insert_batch() {
        let c = TableRowCache::new(16384);
        let mut items = Vec::with_capacity(1200);
        for i in 0..1200u64 {
            let mut wb = [0u8; 256];
            wb[0] = (i & 0xff) as u8;
            wb[255] = ((i >> 8) & 0xff) as u8;
            let sb = [(i % 251) as u8; 8];
            items.push((i * 17 + 3, wb, sb));
        }
        c.insert_batch(&items);
        let mut w = [0u8; 256];
        let mut s = [0u8; 8];
        let mut hits = 0usize;
        for &(rid, ref wb, ref sb) in &items {
            if c.get(rid, &mut w, &mut s) {
                assert_eq!(&w[..], &wb[..]);
                assert_eq!(&s[..], &sb[..]);
                hits += 1;
            }
        }
        assert!(hits > 1100);
    }

    #[test]
    fn aligned_scale_and_weight_reads_exact() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let path = dir.join(format!("rad_engram_dio_test_{pid}.bin"));
        let w_base = 508u64;
        let s_base = 508u64 + 64 * 256;
        let total_len = (s_base + 64 * 8) as usize;
        let mut blob = vec![0u8; total_len];
        for (i, b) in blob.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xff) as u8;
        }
        std::fs::write(&path, &blob).unwrap();
        let f = File::open(&path).unwrap();
        let mut abuf = AlignedIoBuf([0u8; 8192]);
        for rid in [0u64, 1, 2, 15, 63] {
            let mut w = [0u8; 256];
            let mut s = [0u8; 8];
            let wo = (w_base + rid * 256) as usize;
            let so = (s_base + rid * 8) as usize;
            read_exact_aligned(&f, true, 512, wo as u64, &mut w, &mut abuf).unwrap();
            read_exact_aligned(&f, true, 512, so as u64, &mut s, &mut abuf).unwrap();
            assert_eq!(&w[..], &blob[wo..wo + 256]);
            assert_eq!(&s[..], &blob[so..so + 8]);
        }
        let _ = std::fs::remove_file(&path);
    }
}
