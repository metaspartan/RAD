use anyhow::{anyhow, Result};
use memmap2::Mmap;
use rad_hip::{DevBuf, HipStream};
use std::fs::File;
use crate::arch::config::LlmConfig;
use crate::arch::ops_ext;
use crate::weights::{dev_alloc, dev_copy_from, GpuLinear, LinearFormat, WeightSource};

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct PleMlxShardGpuDesc {
    row_start: u64,
    row_count: u64,
    w_gpu_addr: u64,
    s_gpu_addr: u64,
    b_gpu_addr: u64,
    w_row_bytes: u32,
    s_row_bytes: u32,
    b_row_bytes: u32,
    s_dtype: u32,
    bits: u32,
    group_size: u32,
    fp8_scale: f32,
    pad0: u32,
}

#[cfg(target_os = "macos")]
extern "C" {
    fn rad_mtl_register_nocopy(ptr: *const core::ffi::c_void, len: usize) -> i32;
    fn rad_mtl_unregister_nocopy(ptr: *const core::ffi::c_void);
    fn rad_mtl_ple_fill_mlx_descs(
        w_ptrs: *const *const core::ffi::c_void,
        s_ptrs: *const *const core::ffi::c_void,
        b_ptrs: *const *const core::ffi::c_void,
        descs: *mut PleMlxShardGpuDesc,
        n_shards: i32,
    ) -> i32;
    fn rad_mtl_ple_ngram_gather_mlx(
        s: HipStream,
        d_tokens: *const i32,
        d_prev: *const i32,
        d_mult: *const u64,
        d_voc: *const u64,
        d_offs: *const u64,
        d_shards: *const core::ffi::c_void,
        d_dst: *mut f32,
        mmap_ptrs: *const *const core::ffi::c_void,
        n_mmaps: i32,
        b: i32,
        ngram_size: i32,
        heads_per_ngram: i32,
        n_heads: i32,
        head_dim: i32,
        eos_token_id: i32,
        n_shards: i32,
    ) -> i32;
    fn rad_mtl_ple_ngram_gather_gguf(
        s: HipStream,
        d_tokens: *const i32,
        d_prev: *const i32,
        d_mult: *const u64,
        d_voc: *const u64,
        d_offs: *const u64,
        mmap_ptr: *const core::ffi::c_void,
        d_dst: *mut f32,
        b: i32,
        ngram_size: i32,
        heads_per_ngram: i32,
        n_heads: i32,
        head_dim: i32,
        eos_token_id: i32,
        ggml_type: i32,
        table_rows: u64,
        row_bytes: u64,
        table_off: u64,
    ) -> i32;
    fn rad_llm_ple_mix(
        s: HipStream,
        d_key: *const f32,
        streams: *mut f32,
        d_val: *const f32,
        norm_key: *const f32,
        norm_query: *const f32,
        norm_conv: *const f32,
        conv_w: *const f32,
        conv_state: *mut f32,
        d_gv: *mut f32,
        d_gv_norm: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
        kern: i32,
        dil: i32,
        eps: f32,
        fuse_conv: i32,
    ) -> i32;
}

#[cfg(not(target_os = "macos"))]
type PleRocmRegFn = unsafe extern "C" fn(
    *const core::ffi::c_void,
    usize,
    *mut *mut core::ffi::c_void,
    *mut *mut core::ffi::c_void,
) -> i32;

#[cfg(not(target_os = "macos"))]
type PleRocmUnregFn = unsafe extern "C" fn(*mut core::ffi::c_void);

#[cfg(not(target_os = "macos"))]
type PleRocmGatherGgufFn = unsafe extern "C" fn(
    HipStream,
    *const i32,
    *const i32,
    *const u64,
    *const u64,
    *const u64,
    *const core::ffi::c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    u64,
    u64,
) -> i32;

#[cfg(not(target_os = "macos"))]
#[derive(Clone, Copy)]
struct PleRocmSyms {
    reg: PleRocmRegFn,
    unreg: PleRocmUnregFn,
    gather_gguf: PleRocmGatherGgufFn,
}

#[cfg(target_os = "linux")]
unsafe fn lookup_ple_rocm_syms() -> Option<PleRocmSyms> {
    extern "C" {
        fn dlsym(handle: *mut core::ffi::c_void, symbol: *const i8) -> *mut core::ffi::c_void;
    }
    let p_reg = dlsym(core::ptr::null_mut(), b"rad_rocm_ple_register_host\0".as_ptr() as *const i8);
    let p_unreg = dlsym(core::ptr::null_mut(), b"rad_rocm_ple_unregister_host\0".as_ptr() as *const i8);
    let p_g = dlsym(core::ptr::null_mut(), b"rad_rocm_ple_ngram_gather_gguf\0".as_ptr() as *const i8);
    if p_reg.is_null() || p_unreg.is_null() || p_g.is_null() {
        return None;
    }
    Some(PleRocmSyms {
        reg: core::mem::transmute::<*mut core::ffi::c_void, PleRocmRegFn>(p_reg),
        unreg: core::mem::transmute::<*mut core::ffi::c_void, PleRocmUnregFn>(p_unreg),
        gather_gguf: core::mem::transmute::<*mut core::ffi::c_void, PleRocmGatherGgufFn>(p_g),
    })
}

#[cfg(target_os = "windows")]
unsafe fn lookup_ple_rocm_syms() -> Option<PleRocmSyms> {
    extern "system" {
        fn GetModuleHandleA(name: *const u8) -> *mut core::ffi::c_void;
        fn GetProcAddress(module: *mut core::ffi::c_void, name: *const u8) -> *const core::ffi::c_void;
    }
    let h = GetModuleHandleA(b"rad_ops.dll\0".as_ptr());
    if h.is_null() {
        return None;
    }
    let p_reg = GetProcAddress(h, b"rad_rocm_ple_register_host\0".as_ptr());
    let p_unreg = GetProcAddress(h, b"rad_rocm_ple_unregister_host\0".as_ptr());
    let p_g = GetProcAddress(h, b"rad_rocm_ple_ngram_gather_gguf\0".as_ptr());
    if p_reg.is_null() || p_unreg.is_null() || p_g.is_null() {
        return None;
    }
    Some(PleRocmSyms {
        reg: core::mem::transmute::<*const core::ffi::c_void, PleRocmRegFn>(p_reg),
        unreg: core::mem::transmute::<*const core::ffi::c_void, PleRocmUnregFn>(p_unreg),
        gather_gguf: core::mem::transmute::<*const core::ffi::c_void, PleRocmGatherGgufFn>(p_g),
    })
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
unsafe fn lookup_ple_rocm_syms() -> Option<PleRocmSyms> {
    None
}

#[cfg(not(target_os = "macos"))]
fn get_ple_rocm_syms() -> Option<PleRocmSyms> {
    static SYMS: std::sync::OnceLock<Option<PleRocmSyms>> = std::sync::OnceLock::new();
    *SYMS.get_or_init(|| unsafe { lookup_ple_rocm_syms() })
}

#[cfg(not(target_os = "macos"))]
type PleMixFn = unsafe extern "C" fn(
    HipStream,
    *const f32,
    *mut f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    i32,
) -> i32;

#[cfg(target_os = "linux")]
unsafe fn lookup_ple_mix_sym() -> Option<PleMixFn> {
    extern "C" {
        fn dlsym(handle: *mut core::ffi::c_void, symbol: *const i8) -> *mut core::ffi::c_void;
    }
    let p = dlsym(core::ptr::null_mut(), b"rad_llm_ple_mix\0".as_ptr() as *const i8);
    if p.is_null() { None } else { Some(core::mem::transmute::<*mut core::ffi::c_void, PleMixFn>(p)) }
}

#[cfg(target_os = "windows")]
unsafe fn lookup_ple_mix_sym() -> Option<PleMixFn> {
    extern "system" {
        fn GetModuleHandleA(name: *const u8) -> *mut core::ffi::c_void;
        fn GetProcAddress(module: *mut core::ffi::c_void, name: *const u8) -> *const core::ffi::c_void;
    }
    let h = GetModuleHandleA(b"rad_ops.dll\0".as_ptr());
    if h.is_null() {
        return None;
    }
    let p = GetProcAddress(h, b"rad_llm_ple_mix\0".as_ptr());
    if p.is_null() { None } else { Some(core::mem::transmute::<*const core::ffi::c_void, PleMixFn>(p)) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn call_ple_mix(
    s: HipStream,
    d_key: *const f32,
    streams: *mut f32,
    d_val: *const f32,
    norm_key: *const f32,
    norm_query: *const f32,
    norm_conv: *const f32,
    conv_w: *const f32,
    conv_state: *mut f32,
    d_gv: *mut f32,
    d_gv_norm: *mut f32,
    n_embd: i32,
    hc_mult: i32,
    b: i32,
    kern: i32,
    dil: i32,
    eps: f32,
    fuse_conv: i32,
) -> i32 {
    #[cfg(target_os = "macos")]
    {
        rad_llm_ple_mix(
            s, d_key, streams, d_val, norm_key, norm_query, norm_conv,
            conv_w, conv_state, d_gv, d_gv_norm, n_embd, hc_mult, b, kern, dil, eps, fuse_conv,
        )
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        static FN_PTR: std::sync::OnceLock<Option<PleMixFn>> = std::sync::OnceLock::new();
        if let Some(f) = *FN_PTR.get_or_init(|| lookup_ple_mix_sym()) {
            f(
                s, d_key, streams, d_val, norm_key, norm_query, norm_conv,
                conv_w, conv_state, d_gv, d_gv_norm, n_embd, hc_mult, b, kern, dil, eps, fuse_conv,
            )
        } else {
            1
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = (s, d_key, streams, d_val, norm_key, norm_query, norm_conv, conv_w, conv_state, d_gv, d_gv_norm, n_embd, hc_mult, b, kern, dil, eps, fuse_conv);
        1
    }
}

const IQ4NL_LUT: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn dequant_ple_row(ggml_type: u32, row_bytes: &[u8], out: &mut [f32]) {
    match ggml_type {
        20 => {
            let nblk = out.len() / 32;
            for b in 0..nblk {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    dst[j] = d * (IQ4NL_LUT[(byte & 0x0f) as usize] as f32);
                    dst[j + 16] = d * (IQ4NL_LUT[(byte >> 4) as usize] as f32);
                }
            }
        }
        8 => {
            let nblk = out.len() / 32;
            for b in 0..nblk {
                let blk = &row_bytes[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    dst[j] = d * (qs[j] as i8 as f32);
                }
            }
        }
        2 => {
            let nblk = out.len() / 32;
            for b in 0..nblk {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    dst[j] = d * (((byte & 0x0f) as i32 - 8) as f32);
                    dst[j + 16] = d * (((byte >> 4) as i32 - 8) as f32);
                }
            }
        }
        7 => {
            let nblk = out.len() / 32;
            for b in 0..nblk {
                let blk = &row_bytes[b * 24..(b + 1) * 24];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let b0 = (qs[j] & 0x0f) as u32 | (((qh >> j) & 1) << 4);
                    let b1 = (qs[j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
                    dst[j] = d * (b0 as f32) + m;
                    dst[j + 16] = d * (b1 as f32) + m;
                }
            }
        }
        30 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
                *dst = bf16_to_f32(bits);
            }
        }
        1 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
                *dst = f16_to_f32(bits);
            }
        }
        0 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let o = i * 4;
                *dst = f32::from_le_bytes([row_bytes[o], row_bytes[o + 1], row_bytes[o + 2], row_bytes[o + 3]]);
            }
        }
        _ => {
            let vals = crate::weights::dequant::dequant_gguf_to_f32(ggml_type, row_bytes, out.len());
            let n = vals.len().min(out.len());
            out[..n].copy_from_slice(&vals[..n]);
            if n < out.len() {
                out[n..].fill(0.0);
            }
        }
    }
}

pub struct PleLayer {
    pub layer_idx: usize,
    pub key_proj: GpuLinear,
    pub value_proj: GpuLinear,
    pub norm_key: DevBuf,
    pub norm_query: DevBuf,
    pub norm_conv: DevBuf,
    pub conv_w: DevBuf,
    pub conv_state: DevBuf,
    pub tree_gv_norm: Option<DevBuf>,
}

struct MlxPleShard {
    row_start: usize,
    row_count: usize,
    w_mmap: usize,
    w_off: usize,
    w_row_bytes: usize,
    s_mmap: usize,
    s_off: usize,
    s_row_bytes: usize,
    b_mmap: usize,
    b_off: usize,
    b_row_bytes: usize,
    s_dtype: u8,
    bits: usize,
    group_size: usize,
    fp8_scale: f32,
    codebook: [f32; 16],
}

enum PleTable {
    Gguf {
        mmap: Mmap,
        table_off: usize,
        table_rows: usize,
        table_ggml_type: u32,
        row_bytes: usize,
    },
    GgufStream(crate::weights::ssd_stream::SsdPleReader),
    MlxShards {
        mmaps: Vec<Mmap>,
        shards: Vec<MlxPleShard>,
        total_rows: usize,
    },
}

impl PleTable {
    fn touch_slice(data: &[u8]) {
        let len = data.len();
        if len == 0 {
            return;
        }
        let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let chunk = (len + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            for c in data.chunks(chunk.max(4096)) {
                sc.spawn(move || {
                    let mut acc = 0u64;
                    let mut i = 0usize;
                    while i < c.len() {
                        acc = acc.wrapping_add(c[i] as u64);
                        i += 4096;
                    }
                    std::hint::black_box(acc);
                });
            }
        });
    }

    fn prefault(&self) {
        match self {
            Self::Gguf { mmap, table_off, table_rows, row_bytes, .. } => {
                let len = (*table_rows).saturating_mul(*row_bytes);
                let ram = crate::weights::ssd_stream::detect_system_ram_bytes() as usize;
                let skip = crate::weights::ssd_stream::ssd_stream_enabled()
                    || std::env::var("RAD_PLE_NO_PREFAULT").ok().as_deref() == Some("1")
                    || len > (ram / 2);
                if skip {
                    #[cfg(unix)]
                    {
                        let end = (*table_off).saturating_add(len).min(mmap.len());
                        if *table_off < end {
                            let _ = mmap.advise_range(memmap2::Advice::Random, *table_off, end - *table_off);
                        }
                    }
                    return;
                }
                let end = (*table_off).saturating_add(len).min(mmap.len());
                if *table_off < end {
                    #[cfg(unix)]
                    let _ = mmap.advise_range(memmap2::Advice::WillNeed, *table_off, end - *table_off);
                    Self::touch_slice(&mmap[*table_off..end]);
                }
            }
            Self::GgufStream(_) => {}
            Self::MlxShards { mmaps, shards, .. } => {
                let ram = crate::weights::ssd_stream::detect_system_ram_bytes() as usize;
                let total_bytes: usize = shards
                    .iter()
                    .map(|sh| {
                        sh.row_count
                            .saturating_mul(sh.w_row_bytes + sh.s_row_bytes + sh.b_row_bytes)
                    })
                    .sum();
                let skip = crate::weights::ssd_stream::ssd_stream_enabled()
                    || std::env::var("RAD_PLE_NO_PREFAULT").ok().as_deref() == Some("1")
                    || total_bytes > (ram / 2);
                if skip {
                    #[cfg(unix)]
                    for sh in shards {
                        let w_len = sh.row_count.saturating_mul(sh.w_row_bytes);
                        let wm = &mmaps[sh.w_mmap];
                        let w_end = sh.w_off.saturating_add(w_len).min(wm.len());
                        if sh.w_off < w_end {
                            let _ = wm.advise_range(memmap2::Advice::Random, sh.w_off, w_end - sh.w_off);
                        }
                    }
                    return;
                }
                for sh in shards {
                    let w_len = sh.row_count.saturating_mul(sh.w_row_bytes);
                    let wm = &mmaps[sh.w_mmap];
                    let w_end = sh.w_off.saturating_add(w_len).min(wm.len());
                    if sh.w_off < w_end {
                        #[cfg(unix)]
                        let _ = wm.advise_range(memmap2::Advice::WillNeed, sh.w_off, w_end - sh.w_off);
                        Self::touch_slice(&wm[sh.w_off..w_end]);
                    }
                    if sh.s_row_bytes > 0 {
                        let s_len = sh.row_count.saturating_mul(sh.s_row_bytes);
                        let sm = &mmaps[sh.s_mmap];
                        let s_end = sh.s_off.saturating_add(s_len).min(sm.len());
                        if sh.s_off < s_end {
                            #[cfg(unix)]
                            let _ = sm.advise_range(memmap2::Advice::WillNeed, sh.s_off, s_end - sh.s_off);
                            Self::touch_slice(&sm[sh.s_off..s_end]);
                        }
                    }
                    if sh.b_row_bytes > 0 {
                        let b_len = sh.row_count.saturating_mul(sh.b_row_bytes);
                        let bm = &mmaps[sh.b_mmap];
                        let b_end = sh.b_off.saturating_add(b_len).min(bm.len());
                        if sh.b_off < b_end {
                            #[cfg(unix)]
                            let _ = bm.advise_range(memmap2::Advice::WillNeed, sh.b_off, b_end - sh.b_off);
                            Self::touch_slice(&bm[sh.b_off..b_end]);
                        }
                    }
                }
            }
        }
    }

    #[cfg(unix)]
    fn advise_random_all(&self) {
        match self {
            Self::Gguf { mmap, table_off, table_rows, row_bytes, .. } => {
                let len = (*table_rows).saturating_mul(*row_bytes);
                let end = (*table_off).saturating_add(len).min(mmap.len());
                if *table_off < end {
                    let _ = mmap.advise_range(memmap2::Advice::Random, *table_off, end - *table_off);
                }
            }
            Self::MlxShards { mmaps, shards, .. } => {
                for sh in shards {
                    let w_len = sh.row_count.saturating_mul(sh.w_row_bytes);
                    let wm = &mmaps[sh.w_mmap];
                    let w_end = sh.w_off.saturating_add(w_len).min(wm.len());
                    if sh.w_off < w_end {
                        let _ = wm.advise_range(memmap2::Advice::Random, sh.w_off, w_end - sh.w_off);
                    }
                }
            }
            Self::GgufStream(_) => {}
        }
    }

    #[cfg(unix)]
    fn advise_rows_willneed(&self, rows: &[usize]) {
        match self {
            Self::Gguf { mmap, table_off, table_rows, row_bytes, .. } => {
                for &row in rows {
                    if row < *table_rows {
                        let bo = table_off + row * row_bytes;
                        let end = (bo + row_bytes).min(mmap.len());
                        if bo < end {
                            let _ = mmap.advise_range(memmap2::Advice::WillNeed, bo, end - bo);
                        }
                    }
                }
            }
            Self::MlxShards { mmaps, shards, total_rows } => {
                if shards.is_empty() {
                    return;
                }
                for &row in rows {
                    if row >= *total_rows {
                        continue;
                    }
                    let si = shards.partition_point(|s| s.row_start + s.row_count <= row);
                    if si >= shards.len() {
                        continue;
                    }
                    let sh = &shards[si];
                    let lr = row - sh.row_start;
                    let wm = &mmaps[sh.w_mmap];
                    let bo = sh.w_off + lr * sh.w_row_bytes;
                    let end = (bo + sh.w_row_bytes).min(wm.len());
                    if bo < end {
                        let _ = wm.advise_range(memmap2::Advice::WillNeed, bo, end - bo);
                    }
                }
            }
            Self::GgufStream(_) => {}
        }
    }

    fn read_row_raw(&self, row: usize, dst: &mut [u8]) {
        if let Self::Gguf { mmap, table_off, table_rows, row_bytes, .. } = self {
            if row < *table_rows {
                let bo = table_off + row * row_bytes;
                dst.copy_from_slice(&mmap[bo..bo + row_bytes]);
            } else {
                dst.fill(0);
            }
        } else {
            dst.fill(0);
        }
    }

    fn read_row(&self, row: usize, dst: &mut [f32]) {
        match self {
            Self::Gguf { mmap, table_off, table_rows, table_ggml_type, row_bytes } => {
                if row < *table_rows {
                    let bo = table_off + row * row_bytes;
                    let bytes = &mmap[bo..bo + row_bytes];
                    dequant_ple_row(*table_ggml_type, bytes, dst);
                } else {
                    dst.fill(0.0);
                }
            }
            Self::GgufStream(reader) => {
                reader.read_row(row, dst, dequant_ple_row);
            }
            Self::MlxShards { mmaps, shards, total_rows } => {
                if row >= *total_rows || shards.is_empty() {
                    dst.fill(0.0);
                    return;
                }
                let si = shards.partition_point(|s| s.row_start + s.row_count <= row);
                if si >= shards.len() {
                    dst.fill(0.0);
                    return;
                }
                let sh = &shards[si];
                let lr = row - sh.row_start;
                let cols = dst.len();
                let wb = &mmaps[sh.w_mmap][sh.w_off + lr * sh.w_row_bytes..sh.w_off + (lr + 1) * sh.w_row_bytes];
                if sh.bits == 0 {
                    if sh.s_dtype == 1 {
                        for (i, d) in dst.iter_mut().enumerate() {
                            *d = bf16_to_f32(u16::from_le_bytes([wb[i * 2], wb[i * 2 + 1]]));
                        }
                    } else if sh.s_dtype == 2 {
                        for (i, d) in dst.iter_mut().enumerate() {
                            *d = f16_to_f32(u16::from_le_bytes([wb[i * 2], wb[i * 2 + 1]]));
                        }
                    } else if sh.s_dtype == 3 {
                        let sc = sh.fp8_scale;
                        for (i, d) in dst.iter_mut().enumerate() {
                            *d = crate::weights::dequant::fp8_e4m3_to_f32(wb[i]) * sc;
                        }
                    } else if sh.s_dtype == 4 {
                        let sb = &mmaps[sh.s_mmap][sh.s_off + lr * sh.s_row_bytes..sh.s_off + (lr + 1) * sh.s_row_bytes];
                        let sc = bf16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
                        let pairs = cols / 2;
                        for j in 0..pairs {
                            let byte = wb[j];
                            dst[j * 2] = sc * (((byte & 0x0f) as f32) - 7.5f32);
                            dst[j * 2 + 1] = sc * (((byte >> 4) as f32) - 7.5f32);
                        }
                    } else if sh.s_dtype == 5 {
                        let sb = &mmaps[sh.s_mmap][sh.s_off + lr * sh.s_row_bytes..sh.s_off + (lr + 1) * sh.s_row_bytes];
                        let sc = f16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
                        let pairs = cols / 2;
                        for j in 0..pairs {
                            let byte = wb[j];
                            dst[j * 2] = sc * sh.codebook[(byte & 0x0f) as usize];
                            dst[j * 2 + 1] = sc * sh.codebook[(byte >> 4) as usize];
                        }
                    } else {
                        for (i, d) in dst.iter_mut().enumerate() {
                            let o = i * 4;
                            *d = f32::from_le_bytes([wb[o], wb[o + 1], wb[o + 2], wb[o + 3]]);
                        }
                    }
                    return;
                }
                let sb = &mmaps[sh.s_mmap][sh.s_off + lr * sh.s_row_bytes..sh.s_off + (lr + 1) * sh.s_row_bytes];
                let bb = &mmaps[sh.b_mmap][sh.b_off + lr * sh.b_row_bytes..sh.b_off + (lr + 1) * sh.b_row_bytes];
                let decode_sb = |raw: &[u8], idx: usize, dt: u8| -> f32 {
                    match dt {
                        1 => bf16_to_f32(u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]])),
                        2 => f16_to_f32(u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]])),
                        _ => {
                            let o = idx * 4;
                            f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]])
                        }
                    }
                };
                let bits = sh.bits;
                let gs = sh.group_size.max(1);
                if bits == 4 && (cols & 7) == 0 && (gs & 7) == 0 {
                    let n_grp = cols / gs;
                    let words_per_grp = gs / 8;
                    for g in 0..n_grp {
                        let sc = decode_sb(sb, g, sh.s_dtype);
                        let bi = decode_sb(bb, g, sh.s_dtype);
                        let base_c = g * gs;
                        let base_w = g * words_per_grp;
                        for wj in 0..words_per_grp {
                            let wi = (base_w + wj) * 4;
                            let w0 = u32::from_le_bytes([wb[wi], wb[wi + 1], wb[wi + 2], wb[wi + 3]]);
                            let dc = base_c + wj * 8;
                            dst[dc] = ((w0 & 0x0f) as f32) * sc + bi;
                            dst[dc + 1] = (((w0 >> 4) & 0x0f) as f32) * sc + bi;
                            dst[dc + 2] = (((w0 >> 8) & 0x0f) as f32) * sc + bi;
                            dst[dc + 3] = (((w0 >> 12) & 0x0f) as f32) * sc + bi;
                            dst[dc + 4] = (((w0 >> 16) & 0x0f) as f32) * sc + bi;
                            dst[dc + 5] = (((w0 >> 20) & 0x0f) as f32) * sc + bi;
                            dst[dc + 6] = (((w0 >> 24) & 0x0f) as f32) * sc + bi;
                            dst[dc + 7] = (((w0 >> 28) & 0x0f) as f32) * sc + bi;
                        }
                    }
                    return;
                }
                let mask = ((1u32 << bits) - 1) as u32;
                for c in 0..cols {
                    let bit_pos = c * bits;
                    let wi = bit_pos / 32;
                    let bo = bit_pos % 32;
                    let w0 = u32::from_le_bytes([wb[wi * 4], wb[wi * 4 + 1], wb[wi * 4 + 2], wb[wi * 4 + 3]]);
                    let q = if bo + bits <= 32 {
                        (w0 >> bo) & mask
                    } else {
                        let w1 = u32::from_le_bytes([wb[(wi + 1) * 4], wb[(wi + 1) * 4 + 1], wb[(wi + 1) * 4 + 2], wb[(wi + 1) * 4 + 3]]);
                        ((w0 >> bo) | (w1 << (32 - bo))) & mask
                    };
                    let g = c / gs;
                    let sc = decode_sb(sb, g, sh.s_dtype);
                    let bi = decode_sb(bb, g, sh.s_dtype);
                    dst[c] = (q as f32) * sc + bi;
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
enum GpuPleTableKind {
    Mlx {
        d_shards: DevBuf,
        n_shards: i32,
    },
    Gguf {
        mmap_ptr: *const core::ffi::c_void,
        ggml_type: i32,
        table_rows: u64,
        row_bytes: u64,
        table_off: u64,
    },
}

#[cfg(target_os = "macos")]
struct GpuPleMtl {
    registered_ptrs: Vec<*const core::ffi::c_void>,
    d_tokens: DevBuf,
    d_prev: DevBuf,
    d_mult: DevBuf,
    d_voc: DevBuf,
    d_offs: DevBuf,
    kind: GpuPleTableKind,
}

#[cfg(target_os = "macos")]
impl Drop for GpuPleMtl {
    fn drop(&mut self) {
        for &p in &self.registered_ptrs {
            unsafe {
                rad_mtl_unregister_nocopy(p);
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn try_init_gpu_ple_mtl(
    table: &PleTable,
    multipliers: &[u64],
    head_vocab_sizes: &[u64],
    head_offsets: &[u64],
    max_batch: usize,
    n_prev: usize,
) -> Option<GpuPleMtl> {
    if std::env::var("RAD_PLE_GPU").map(|v| v == "0").unwrap_or(false) {
        return None;
    }
    let mut registered_ptrs: Vec<*const core::ffi::c_void> = Vec::new();
    let kind = match table {
        PleTable::MlxShards { mmaps, shards, .. } => {
            if shards.is_empty() || mmaps.is_empty() {
                return None;
            }
            if shards.iter().any(|sh| sh.bits == 0 && sh.s_dtype == 5) {
                return None;
            }
            for mm in mmaps {
                let p = mm.as_ptr() as *const core::ffi::c_void;
                let rc = unsafe { rad_mtl_register_nocopy(p, mm.len()) };
                if rc != 0 {
                    for &rp in &registered_ptrs {
                        unsafe { rad_mtl_unregister_nocopy(rp); }
                    }
                    return None;
                }
                registered_ptrs.push(p);
            }
            let n_shards = shards.len();
            let mut w_ptrs: Vec<*const core::ffi::c_void> = Vec::with_capacity(n_shards);
            let mut s_ptrs: Vec<*const core::ffi::c_void> = Vec::with_capacity(n_shards);
            let mut b_ptrs: Vec<*const core::ffi::c_void> = Vec::with_capacity(n_shards);
            let mut descs: Vec<PleMlxShardGpuDesc> = Vec::with_capacity(n_shards);
            for sh in shards {
                let wp = unsafe { mmaps[sh.w_mmap].as_ptr().add(sh.w_off) as *const core::ffi::c_void };
                let sp = if sh.s_row_bytes > 0 {
                    unsafe { mmaps[sh.s_mmap].as_ptr().add(sh.s_off) as *const core::ffi::c_void }
                } else {
                    wp
                };
                let bp = if sh.b_row_bytes > 0 {
                    unsafe { mmaps[sh.b_mmap].as_ptr().add(sh.b_off) as *const core::ffi::c_void }
                } else {
                    wp
                };
                w_ptrs.push(wp);
                s_ptrs.push(sp);
                b_ptrs.push(bp);
                descs.push(PleMlxShardGpuDesc {
                    row_start: sh.row_start as u64,
                    row_count: sh.row_count as u64,
                    w_gpu_addr: 0,
                    s_gpu_addr: 0,
                    b_gpu_addr: 0,
                    w_row_bytes: sh.w_row_bytes as u32,
                    s_row_bytes: sh.s_row_bytes as u32,
                    b_row_bytes: sh.b_row_bytes as u32,
                    s_dtype: sh.s_dtype as u32,
                    bits: sh.bits as u32,
                    group_size: sh.group_size as u32,
                    fp8_scale: sh.fp8_scale,
                    pad0: 0,
                });
            }
            let rc = unsafe {
                rad_mtl_ple_fill_mlx_descs(
                    w_ptrs.as_ptr(),
                    s_ptrs.as_ptr(),
                    b_ptrs.as_ptr(),
                    descs.as_mut_ptr(),
                    n_shards as i32,
                )
            };
            if rc != 0 {
                for &rp in &registered_ptrs {
                    unsafe { rad_mtl_unregister_nocopy(rp); }
                }
                return None;
            }
            let d_bytes = n_shards * core::mem::size_of::<PleMlxShardGpuDesc>();
            let mut d_shards = match dev_alloc(d_bytes.max(64)) {
                Ok(b) => b,
                Err(_) => {
                    for &rp in &registered_ptrs {
                        unsafe { rad_mtl_unregister_nocopy(rp); }
                    }
                    return None;
                }
            };
            let raw = unsafe { core::slice::from_raw_parts(descs.as_ptr() as *const u8, d_bytes) };
            if dev_copy_from(&mut d_shards, raw, None).is_err() {
                for &rp in &registered_ptrs {
                    unsafe { rad_mtl_unregister_nocopy(rp); }
                }
                return None;
            }
            GpuPleTableKind::Mlx {
                d_shards,
                n_shards: n_shards as i32,
            }
        }
        PleTable::Gguf { mmap, table_off, table_rows, table_ggml_type, row_bytes } => {
            if !matches!(*table_ggml_type, 0 | 1 | 2 | 8 | 20 | 30) {
                return None;
            }
            let p = mmap.as_ptr() as *const core::ffi::c_void;
            let rc = unsafe { rad_mtl_register_nocopy(p, mmap.len()) };
            if rc != 0 {
                return None;
            }
            registered_ptrs.push(p);
            GpuPleTableKind::Gguf {
                mmap_ptr: p,
                ggml_type: *table_ggml_type as i32,
                table_rows: *table_rows as u64,
                row_bytes: *row_bytes as u64,
                table_off: *table_off as u64,
            }
        }
        PleTable::GgufStream(_) => return None,
    };
    let cleanup = |ptrs: &[*const core::ffi::c_void]| {
        for &rp in ptrs {
            unsafe { rad_mtl_unregister_nocopy(rp); }
        }
    };
    let d_tokens = match dev_alloc((max_batch.max(64)) * 4) {
        Ok(b) => b,
        Err(_) => { cleanup(&registered_ptrs); return None; }
    };
    let d_prev = match dev_alloc((n_prev.max(8)) * 4) {
        Ok(b) => b,
        Err(_) => { cleanup(&registered_ptrs); return None; }
    };
    let mut d_mult = match dev_alloc((multipliers.len().max(4)) * 8) {
        Ok(b) => b,
        Err(_) => { cleanup(&registered_ptrs); return None; }
    };
    let mut d_voc = match dev_alloc((head_vocab_sizes.len().max(4)) * 8) {
        Ok(b) => b,
        Err(_) => { cleanup(&registered_ptrs); return None; }
    };
    let mut d_offs = match dev_alloc((head_offsets.len().max(4)) * 8) {
        Ok(b) => b,
        Err(_) => { cleanup(&registered_ptrs); return None; }
    };
    let rm = unsafe { core::slice::from_raw_parts(multipliers.as_ptr() as *const u8, multipliers.len() * 8) };
    let rv = unsafe { core::slice::from_raw_parts(head_vocab_sizes.as_ptr() as *const u8, head_vocab_sizes.len() * 8) };
    let ro = unsafe { core::slice::from_raw_parts(head_offsets.as_ptr() as *const u8, head_offsets.len() * 8) };
    if dev_copy_from(&mut d_mult, rm, None).is_err()
        || dev_copy_from(&mut d_voc, rv, None).is_err()
        || dev_copy_from(&mut d_offs, ro, None).is_err()
    {
        cleanup(&registered_ptrs);
        return None;
    }
    Some(GpuPleMtl {
        registered_ptrs,
        d_tokens,
        d_prev,
        d_mult,
        d_voc,
        d_offs,
        kind,
    })
}

#[cfg(not(target_os = "macos"))]
struct GpuPleRocm {
    reg_ptr: *mut core::ffi::c_void,
    table_dev: *mut core::ffi::c_void,
    ggml_type: i32,
    table_rows: u64,
    row_bytes: u64,
    d_tokens: DevBuf,
    d_prev: DevBuf,
    d_mult: DevBuf,
    d_voc: DevBuf,
    d_offs: DevBuf,
    syms: PleRocmSyms,
}

#[cfg(not(target_os = "macos"))]
impl Drop for GpuPleRocm {
    fn drop(&mut self) {
        if !self.reg_ptr.is_null() {
            unsafe {
                (self.syms.unreg)(self.reg_ptr);
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn try_init_gpu_ple_rocm(
    table: &PleTable,
    multipliers: &[u64],
    head_vocab_sizes: &[u64],
    head_offsets: &[u64],
    max_batch: usize,
    n_prev: usize,
) -> Option<GpuPleRocm> {
    if std::env::var("RAD_PLE_GPU").map(|v| v == "0").unwrap_or(false) {
        return None;
    }
    let syms = get_ple_rocm_syms()?;
    let (mmap_ptr, reg_len, ggml_type, table_rows, row_bytes) = match table {
        PleTable::Gguf { mmap, table_off, table_rows, table_ggml_type, row_bytes } => {
            if !matches!(*table_ggml_type, 0 | 1 | 2 | 8 | 20 | 30) {
                return None;
            }
            let len = (*table_rows).saturating_mul(*row_bytes);
            if len == 0 || *table_off >= mmap.len() || *table_off + len > mmap.len() {
                return None;
            }
            let p = unsafe { mmap.as_ptr().add(*table_off) as *const core::ffi::c_void };
            (p, len, *table_ggml_type as i32, *table_rows as u64, *row_bytes as u64)
        }
        _ => return None,
    };
    let mut reg_ptr: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut table_dev: *mut core::ffi::c_void = core::ptr::null_mut();
    let rc = unsafe { (syms.reg)(mmap_ptr, reg_len, &mut reg_ptr, &mut table_dev) };
    if rc != 0 || reg_ptr.is_null() || table_dev.is_null() {
        return None;
    }
    let cleanup = |rp: *mut core::ffi::c_void| {
        if !rp.is_null() {
            unsafe { (syms.unreg)(rp); }
        }
    };
    let d_tokens = match dev_alloc((max_batch.max(64)) * 4) {
        Ok(b) => b,
        Err(_) => { cleanup(reg_ptr); return None; }
    };
    let d_prev = match dev_alloc((n_prev.max(8)) * 4) {
        Ok(b) => b,
        Err(_) => { cleanup(reg_ptr); return None; }
    };
    let mut d_mult = match dev_alloc((multipliers.len().max(4)) * 8) {
        Ok(b) => b,
        Err(_) => { cleanup(reg_ptr); return None; }
    };
    let mut d_voc = match dev_alloc((head_vocab_sizes.len().max(4)) * 8) {
        Ok(b) => b,
        Err(_) => { cleanup(reg_ptr); return None; }
    };
    let mut d_offs = match dev_alloc((head_offsets.len().max(4)) * 8) {
        Ok(b) => b,
        Err(_) => { cleanup(reg_ptr); return None; }
    };
    let rm = unsafe { core::slice::from_raw_parts(multipliers.as_ptr() as *const u8, multipliers.len() * 8) };
    let rv = unsafe { core::slice::from_raw_parts(head_vocab_sizes.as_ptr() as *const u8, head_vocab_sizes.len() * 8) };
    let ro = unsafe { core::slice::from_raw_parts(head_offsets.as_ptr() as *const u8, head_offsets.len() * 8) };
    if dev_copy_from(&mut d_mult, rm, None).is_err()
        || dev_copy_from(&mut d_voc, rv, None).is_err()
        || dev_copy_from(&mut d_offs, ro, None).is_err()
    {
        cleanup(reg_ptr);
        return None;
    }
    Some(GpuPleRocm {
        reg_ptr,
        table_dev,
        ggml_type,
        table_rows,
        row_bytes,
        d_tokens,
        d_prev,
        d_mult,
        d_voc,
        d_offs,
        syms,
    })
}

pub struct PleState {
    #[cfg(target_os = "macos")]
    gpu_ple: Option<GpuPleMtl>,
    #[cfg(not(target_os = "macos"))]
    gpu_ple_rocm: Option<GpuPleRocm>,
    table: PleTable,
    pub head_dim: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub ple_embed_dim: usize,
    pub conv_kernel: usize,
    pub conv_dilation: usize,
    pub conv_hist: usize,
    pub eos_token_id: i32,
    pub n_embd: usize,
    pub hc_mult: usize,
    pub hc_dim: usize,
    multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    prev_tokens: Vec<i32>,
    host_emb: Vec<f32>,
    host_raw: Vec<u8>,
    raw_row_bytes: usize,
    raw_tok_bytes: usize,
    use_raw_iq4nl: bool,
    #[allow(dead_code)]
    prefaulted: bool,
    pub layers: Vec<PleLayer>,
    d_ple_emb: DevBuf,
    d_ple_raw: Option<DevBuf>,
    d_key: DevBuf,
    d_val: DevBuf,
    d_key_norm: DevBuf,
    d_q_norm: DevBuf,
    d_gv: DevBuf,
    d_gv_norm: DevBuf,
}

unsafe impl Send for PleState {}

impl PleState {
    pub fn try_load(
        src: &WeightSource,
        cfg: &LlmConfig,
        lin_fmt: LinearFormat,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        if std::env::var("RAD_NO_PLE").map(|v| v == "1").unwrap_or(false) {
            return Ok(None);
        }
        if cfg.ple_layers.is_empty() {
            return Ok(None);
        }
        match src {
            WeightSource::Gguf(g, _, _) => Self::try_load_gguf(src, g, cfg, lin_fmt, max_batch),
            WeightSource::Safetensors { st, config, .. } => Self::try_load_st(src, st, config, cfg, lin_fmt, max_batch),
            WeightSource::Rad(rad, path, _) => Self::try_load_rad(src, rad, path, cfg, lin_fmt, max_batch),
        }
    }

    fn try_load_rad(
        src: &WeightSource,
        rad: &crate::weights::radfile::RadFile,
        path: &std::path::Path,
        cfg: &LlmConfig,
        lin_fmt: LinearFormat,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        let info = match rad.ple_table_info() {
            Some(i) => i,
            None => return Ok(None),
        };
        let s_dtype = match info.dtype {
            crate::weights::radfile::RAD_BF16 => 1u8,
            crate::weights::radfile::RAD_F16 => 2u8,
            crate::weights::radfile::RAD_F8E4M3 => 3u8,
            _ => return Ok(None),
        };
        let elem_b = if s_dtype == 3 { 1usize } else { 2usize };
        let f = File::open(path)?;
        let mm = unsafe { Mmap::map(&f)? };
        let w_row_bytes = info.head_dim * elem_b;
        let shards = vec![MlxPleShard {
            row_start: 0,
            row_count: info.rows,
            w_mmap: 0,
            w_off: info.data_offset as usize,
            w_row_bytes,
            s_mmap: 0,
            s_off: 0,
            s_row_bytes: 0,
            b_mmap: 0,
            b_off: 0,
            b_row_bytes: 0,
            s_dtype,
            bits: 0,
            group_size: 0,
            fp8_scale: info.scale_value,
            codebook: [0.0; 16],
        }];
        let table = PleTable::MlxShards {
            mmaps: vec![mm],
            shards,
            total_rows: info.rows,
        };
        #[cfg(unix)]
        table.advise_random_all();
        let l0 = format!("blk.{}", info.layer);
        let multipliers: Vec<u64> = rad
            .load_i64(&format!("{l0}.ple_mult"))?
            .into_iter()
            .map(|v| v as u64)
            .collect();
        let head_offsets: Vec<u64> = rad
            .load_i64(&format!("{l0}.ple_offsets"))?
            .into_iter()
            .map(|v| v as u64)
            .collect();
        let head_vocab_sizes: Vec<u64> = rad
            .load_i64(&format!("{l0}.ple_vocab_sizes"))?
            .into_iter()
            .map(|v| v as u64)
            .collect();
        let ngram_size = info.ngram_size.max(3);
        let n_heads = head_offsets.len().max(1);
        let heads_per_ngram = n_heads / (ngram_size - 1).max(1);
        let head_dim = info.head_dim;
        let ple_embed_dim = n_heads * head_dim;
        let conv_kernel = info.conv_kernel.max(4);
        let conv_dilation = info.dilation.max(ngram_size);
        let conv_hist = (conv_kernel - 1) * conv_dilation;
        let eos_token_id = info.eos_id;
        let n_embd = cfg.n_embd;
        let hc_mult = cfg.hc_mult.max(1);
        let hc_dim = n_embd * hc_mult;
        let mut layers = Vec::with_capacity(cfg.ple_layers.len());
        for &li in &cfg.ple_layers {
            let lp = format!("blk.{li}");
            if !src.has_tensor(&format!("{lp}.ple_key.weight")) {
                continue;
            }
            let conv_name = if src.has_tensor(&format!("{lp}.ple_conv1d.weight")) {
                format!("{lp}.ple_conv1d.weight")
            } else {
                format!("{lp}.ple_conv.weight")
            };
            let st_bytes = conv_hist * hc_dim * 4;
            let mut conv_state = dev_alloc(st_bytes)?;
            dev_copy_from(&mut conv_state, &vec![0u8; st_bytes], None)?;
            layers.push(PleLayer {
                layer_idx: li,
                key_proj: src.load_linear_gpu(&format!("{lp}.ple_key.weight"), None, lin_fmt)?,
                value_proj: src.load_linear_gpu(&format!("{lp}.ple_value.weight"), None, lin_fmt)?,
                norm_key: src.load_f32_dev(&format!("{lp}.ple_norm_key.weight"))?,
                norm_query: src.load_f32_dev(&format!("{lp}.ple_norm_query.weight"))?,
                norm_conv: src.load_f32_dev(&format!("{lp}.ple_norm_conv.weight"))?,
                conv_w: src.load_f32_dev(&conv_name)?,
                conv_state,
                tree_gv_norm: None,
            });
        }
        if layers.is_empty() {
            return Ok(None);
        }
        let n_prev = ngram_size - 1;
        #[cfg(target_os = "macos")]
        let gpu_ple = try_init_gpu_ple_mtl(&table, &multipliers, &head_vocab_sizes, &head_offsets, max_batch, n_prev);
        #[cfg(not(target_os = "macos"))]
        let gpu_ple_rocm = try_init_gpu_ple_rocm(&table, &multipliers, &head_vocab_sizes, &head_offsets, max_batch, n_prev);
        Ok(Some(Self {
            #[cfg(target_os = "macos")]
            gpu_ple,
            #[cfg(not(target_os = "macos"))]
            gpu_ple_rocm,
            table,
            head_dim,
            ngram_size,
            heads_per_ngram,
            n_heads,
            ple_embed_dim,
            conv_kernel,
            conv_dilation,
            conv_hist,
            eos_token_id,
            n_embd,
            hc_mult,
            hc_dim,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            prev_tokens: vec![eos_token_id; n_prev],
            host_emb: vec![0.0f32; max_batch * ple_embed_dim],
            host_raw: Vec::new(),
            raw_row_bytes: 0,
            raw_tok_bytes: 0,
            use_raw_iq4nl: false,
            prefaulted: false,
            layers,
            d_ple_emb: dev_alloc(max_batch * ple_embed_dim * 4)?,
            d_ple_raw: None,
            d_key: dev_alloc(max_batch * hc_dim * 4)?,
            d_val: dev_alloc(max_batch * n_embd * 4)?,
            d_key_norm: dev_alloc(max_batch * hc_dim * 4)?,
            d_q_norm: dev_alloc(max_batch * hc_dim * 4)?,
            d_gv: dev_alloc(max_batch * hc_dim * 4)?,
            d_gv_norm: dev_alloc(max_batch * hc_dim * 4)?,
        }))
    }

    fn try_load_gguf(
        src: &WeightSource,
        g: &rad_gguf::GgufFile,
        cfg: &LlmConfig,
        lin_fmt: LinearFormat,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        if !g.has_tensor("per_layer_token_embd.weight") {
            return Ok(None);
        }
        let p = cfg.arch_name.as_str();
        let t = g
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or_else(|| anyhow!("missing per_layer_token_embd.weight"))?;
        let shard_path = g
            .tensor_shard_path("per_layer_token_embd.weight")
            .ok_or_else(|| anyhow!("missing shard path for per_layer_token_embd.weight"))?;
        let head_dim = t.dims[0] as usize;
        let table_rows = t.dims[1] as usize;
        let table_off = t.offset as usize;
        let table_ggml_type = t.ggml_type;
        let (blk_elems, blk_bytes) = rad_gguf::ggml_type_block(table_ggml_type);
        let row_bytes = ((head_dim as u64).div_ceil(blk_elems) * blk_bytes) as usize;
        let table_bytes = (table_rows as u64).saturating_mul(row_bytes as u64);
        let sys_ram = crate::weights::ssd_stream::detect_system_ram_bytes();
        let use_ssd_ple = !crate::weights::ssd_stream::ssd_stream_disabled()
            && (crate::weights::ssd_stream::ssd_stream_enabled()
                || table_bytes > (sys_ram * 85 / 100));
        let mut prefaulted = false;
        let table = if use_ssd_ple {
            eprintln!(
                "rad: PLE n-gram table streaming directly from SSD ({:.2} GB on disk, {:.1} GB RAM, bounded LRU row cache)",
                table_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                sys_ram as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            PleTable::GgufStream(crate::weights::ssd_stream::SsdPleReader::open(
                shard_path,
                t.offset,
                table_rows,
                table_ggml_type,
                row_bytes,
                head_dim,
            )?)
        } else {
            let f = File::open(shard_path)?;
            let mmap = unsafe { Mmap::map(&f)? };
            let t_mm = PleTable::Gguf { mmap, table_off, table_rows, table_ggml_type, row_bytes };
            if table_bytes <= (sys_ram * 40 / 100) {
                t_mm.prefault();
                prefaulted = true;
            } else {
                #[cfg(unix)]
                t_mm.advise_random_all();
                eprintln!(
                    "rad: PLE n-gram table demand-paged via OS mmap ({:.2} GB on disk, {:.1} GB RAM)",
                    table_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    sys_ram as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            t_mm
        };

        let ngram_size = cfg.ple_ngram_size.max(3);
        let heads_per_ngram = g.kv_u64(&format!("{p}.ple.heads_per_ngram")).unwrap_or(8) as usize;
        let n_heads = (ngram_size - 1) * heads_per_ngram;
        let ple_embed_dim = n_heads * head_dim;
        let conv_kernel = cfg.ple_conv_kernel.max(4);
        let conv_dilation = ngram_size;
        let conv_hist = (conv_kernel - 1) * conv_dilation;
        let eos_token_id = g
            .kv_u64(&format!("{p}.ple.eos_token_id"))
            .map(|v| v as i32)
            .unwrap_or_else(|| cfg.eos_token_ids.first().copied().unwrap_or(248044));
        let multipliers = g
            .kv_u64_arr(&format!("{p}.ple.layer_multipliers"))
            .ok_or_else(|| anyhow!("missing {p}.ple.layer_multipliers"))?;
        let head_offsets = g
            .kv_u64_arr(&format!("{p}.ple.head_offsets"))
            .ok_or_else(|| anyhow!("missing {p}.ple.head_offsets"))?;
        let head_vocab_sizes = g
            .kv_u64_arr(&format!("{p}.ple.head_vocab_sizes"))
            .ok_or_else(|| anyhow!("missing {p}.ple.head_vocab_sizes"))?;

        let n_embd = cfg.n_embd;
        let hc_mult = cfg.hc_mult.max(1);
        let hc_dim = n_embd * hc_mult;
        let mut layers = Vec::with_capacity(cfg.ple_layers.len());
        for &li in &cfg.ple_layers {
            let lp = format!("blk.{li}");
            if !src.has_tensor(&format!("{lp}.ple_key.weight")) {
                continue;
            }
            let st_bytes = conv_hist * hc_dim * 4;
            let mut conv_state = dev_alloc(st_bytes)?;
            dev_copy_from(&mut conv_state, &vec![0u8; st_bytes], None)?;
            layers.push(PleLayer {
                layer_idx: li,
                key_proj: src.load_linear_gpu(&format!("{lp}.ple_key.weight"), None, lin_fmt)?,
                value_proj: src.load_linear_gpu(&format!("{lp}.ple_value.weight"), None, lin_fmt)?,
                norm_key: src.load_f32_dev(&format!("{lp}.ple_norm_key.weight"))?,
                norm_query: src.load_f32_dev(&format!("{lp}.ple_norm_query.weight"))?,
                norm_conv: src.load_f32_dev(&format!("{lp}.ple_norm_conv.weight"))?,
                conv_w: src.load_f32_dev(&format!("{lp}.ple_conv1d.weight"))?,
                conv_state,
                tree_gv_norm: None,
            });
        }
        if layers.is_empty() {
            return Ok(None);
        }
        let n_prev = ngram_size - 1;
        let raw_row_bytes = (head_dim / 32) * 18;
        let raw_tok_bytes = n_heads * raw_row_bytes;
        let use_raw_iq4nl = !cfg!(target_os = "macos")
            && std::env::var("RAD_PLE_GPU_DEQUANT").map(|v| v != "0").unwrap_or(true)
            && (head_dim & 31) == 0
            && (ple_embed_dim & 31) == 0
            && matches!(table, PleTable::Gguf { table_ggml_type: 20, row_bytes, .. } if row_bytes == raw_row_bytes)
            && layers.iter().all(|l| matches!(l.key_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && matches!(l.value_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0));
        #[cfg(target_os = "macos")]
        let gpu_ple = try_init_gpu_ple_mtl(&table, &multipliers, &head_vocab_sizes, &head_offsets, max_batch, n_prev);
        #[cfg(not(target_os = "macos"))]
        let gpu_ple_rocm = try_init_gpu_ple_rocm(&table, &multipliers, &head_vocab_sizes, &head_offsets, max_batch, n_prev);
        #[cfg(not(target_os = "macos"))]
        let use_raw_iq4nl = use_raw_iq4nl && gpu_ple_rocm.is_none();
        let host_raw = if use_raw_iq4nl { vec![0u8; max_batch * raw_tok_bytes] } else { Vec::new() };
        let d_ple_raw = if use_raw_iq4nl { Some(dev_alloc(max_batch * raw_tok_bytes)?) } else { None };
        Ok(Some(Self {
            #[cfg(target_os = "macos")]
            gpu_ple,
            #[cfg(not(target_os = "macos"))]
            gpu_ple_rocm,
            table,
            head_dim,
            ngram_size,
            heads_per_ngram,
            n_heads,
            ple_embed_dim,
            conv_kernel,
            conv_dilation,
            conv_hist,
            eos_token_id,
            n_embd,
            hc_mult,
            hc_dim,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            prev_tokens: vec![eos_token_id; n_prev],
            host_emb: vec![0.0f32; max_batch * ple_embed_dim],
            host_raw,
            raw_row_bytes,
            raw_tok_bytes,
            use_raw_iq4nl,
            prefaulted,
            layers,
            d_ple_emb: dev_alloc(max_batch * ple_embed_dim * 4)?,
            d_ple_raw,
            d_key: dev_alloc(max_batch * hc_dim * 4)?,
            d_val: dev_alloc(max_batch * n_embd * 4)?,
            d_key_norm: dev_alloc(max_batch * hc_dim * 4)?,
            d_q_norm: dev_alloc(max_batch * hc_dim * 4)?,
            d_gv: dev_alloc(max_batch * hc_dim * 4)?,
            d_gv_norm: dev_alloc(max_batch * hc_dim * 4)?,
        }))
    }

    fn try_load_st(
        src: &WeightSource,
        st: &crate::safetensors::ShardedSafetensors,
        root_cfg: &serde_json::Value,
        cfg: &LlmConfig,
        lin_fmt: LinearFormat,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        let lp = &cfg.layer_prefix;
        let first_li = match cfg.ple_layers.first() {
            Some(&li) => li,
            None => return Ok(None),
        };
        let p0 = format!("{lp}{first_li}.ple");
        let pe_pref = if st.has_tensor(&format!("{p0}.ple_embedding.layer_multipliers")) {
            Some(format!("{p0}.ple_embedding"))
        } else if st.has_tensor(&format!("{p0}.layer_multipliers")) {
            Some(p0.clone())
        } else {
            None
        };
        let fp8_ple_scale = if let Some(ref pref) = pe_pref {
            let sk = format!("{pref}.ngram_embedding.weight_scale");
            if st.has_tensor(&sk) {
                src.load_f32(&sk).ok().and_then(|v| v.first().copied()).unwrap_or(1.0f32)
            } else {
                1.0f32
            }
        } else {
            1.0f32
        };
        let tc = root_cfg.get("text_config").unwrap_or(root_cfg);
        let n_parts = tc.get("split_ngram_parts").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let mut path_to_mmap: std::collections::HashMap<std::path::PathBuf, usize> = std::collections::HashMap::new();
        let mut mmaps: Vec<Mmap> = Vec::new();
        let mut get_mmap = |p: &std::path::Path| -> Result<usize> {
            if let Some(&idx) = path_to_mmap.get(p) {
                return Ok(idx);
            }
            let f = File::open(p)?;
            let mm = unsafe { Mmap::map(&f)? };
            let idx = mmaps.len();
            mmaps.push(mm);
            path_to_mmap.insert(p.to_path_buf(), idx);
            Ok(idx)
        };
        let mut shards: Vec<MlxPleShard> = Vec::with_capacity(n_parts);
        let mut total_rows = 0usize;
        let mut head_dim = 0usize;
        if let Some(ref pref) = pe_pref {
        for si in 0..n_parts {
            let mlx_pref = format!("{pref}.ngram_embedding.shards.{si}");
            let hf_name = format!("{pref}.ngram_embedding.shard_{si}.weight");
            let w_key = if st.has_tensor(&format!("{mlx_pref}.weight")) {
                format!("{mlx_pref}.weight")
            } else if st.has_tensor(&hf_name) {
                hf_name
            } else {
                break;
            };
            let (wp, w_off, wt) = st.tensor_file_loc(&w_key)?;
            let w_mmap = get_mmap(wp)?;
            let row_count = wt.shape[0];
            let s_key = format!("{mlx_pref}.scales");
            let b_key = format!("{mlx_pref}.biases");
            if wt.dtype == "U32" && st.has_tensor(&s_key) && st.has_tensor(&b_key) {
                let (sp, s_off, st_t) = st.tensor_file_loc(&s_key)?;
                let (bp, b_off, bt_t) = st.tensor_file_loc(&b_key)?;
                let s_mmap = get_mmap(sp)?;
                let b_mmap = get_mmap(bp)?;
                let (bits, def_gs) = src.mlx_quant_for(&w_key);
                let cols = (wt.shape[1] * 32) / bits.max(1);
                let s_cols = st_t.shape[1];
                let gs = if s_cols > 0 { cols / s_cols } else { def_gs };
                let s_dtype = match st_t.dtype.as_str() {
                    "BF16" => 1u8,
                    "F16" => 2u8,
                    _ => 0u8,
                };
                let elem_b = if s_dtype == 0 { 4usize } else { 2usize };
                let _ = bt_t;
                if head_dim == 0 {
                    head_dim = cols;
                }
                shards.push(MlxPleShard {
                    row_start: total_rows,
                    row_count,
                    w_mmap,
                    w_off,
                    w_row_bytes: wt.shape[1] * 4,
                    s_mmap,
                    s_off,
                    s_row_bytes: s_cols * elem_b,
                    b_mmap,
                    b_off,
                    b_row_bytes: s_cols * elem_b,
                    s_dtype,
                    bits,
                    group_size: gs,
                    fp8_scale: 1.0,
                    codebook: [0.0; 16],
                });
            } else {
                let cols = wt.shape[1];
                let s_dtype = match wt.dtype.as_str() {
                    "BF16" => 1u8,
                    "F16" => 2u8,
                    "F8_E4M3" => 3u8,
                    _ => 0u8,
                };
                let elem_b = match s_dtype {
                    3 => 1usize,
                    1 | 2 => 2usize,
                    _ => 4usize,
                };
                if head_dim == 0 {
                    head_dim = cols;
                }
                shards.push(MlxPleShard {
                    row_start: total_rows,
                    row_count,
                    w_mmap,
                    w_off,
                    w_row_bytes: cols * elem_b,
                    s_mmap: w_mmap,
                    s_off: w_off,
                    s_row_bytes: 0,
                    b_mmap: w_mmap,
                    b_off: w_off,
                    b_row_bytes: 0,
                    s_dtype,
                    bits: 0,
                    group_size: 1,
                    fp8_scale: fp8_ple_scale,
                    codebook: [0.0; 16],
                });
            }
            total_rows += row_count;
        }
        }
        if shards.is_empty() && pe_pref.is_some() {
            let mirai_dir = st.dir.join("ngram-int4");
            if mirai_dir.is_dir() {
                let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&mirai_dir)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.file_name()
                            .and_then(|s| s.to_str())
                            .map(|s| s.starts_with("shard_") && s.ends_with(".safetensors"))
                            .unwrap_or(false)
                    })
                    .collect();
                files.sort();
                for fp in files {
                    let sf = crate::safetensors::SafetensorsFile::open(&fp)?;
                    let (_, c_off, ct) = sf.tensor_file_loc("codes")?;
                    let (_, s_off, st_t) = sf.tensor_file_loc("scales")?;
                    let row_count = ct.shape[0];
                    let packed_cols = ct.shape[1];
                    let cols = packed_cols * 2;
                    let w_mmap = get_mmap(&fp)?;
                    if head_dim == 0 {
                        head_dim = cols;
                    }
                    let _ = st_t;
                    shards.push(MlxPleShard {
                        row_start: total_rows,
                        row_count,
                        w_mmap,
                        w_off: c_off,
                        w_row_bytes: packed_cols,
                        s_mmap: w_mmap,
                        s_off,
                        s_row_bytes: 2,
                        b_mmap: w_mmap,
                        b_off: s_off,
                        b_row_bytes: 0,
                        s_dtype: 4,
                        bits: 0,
                        group_size: 1,
                        fp8_scale: 1.0,
                        codebook: [0.0; 16],
                    });
                    total_rows += row_count;
                }
            }
        }
        let mut ext_offsets: Option<Vec<u64>> = None;
        let mut ext_vocab_sizes: Option<Vec<u64>> = None;
        let mut ext_multipliers: Option<Vec<u64>> = None;
        let mut ext_eos: Option<i32> = None;
        if shards.is_empty() {
            let mut cand_dirs: Vec<std::path::PathBuf> = Vec::new();
            if let Ok(d) = std::env::var("RAD_PLE_DIR") {
                if !d.is_empty() {
                    cand_dirs.push(std::path::PathBuf::from(d));
                }
            }
            cand_dirs.push(st.dir.clone());
            cand_dirs.push(st.dir.join("ple"));
            cand_dirs.push(st.dir.join("ngram4"));
            for md in cand_dirs {
                let mf = md.join("ngram_manifest.json");
                if !mf.is_file() {
                    continue;
                }
                let raw = std::fs::read_to_string(&mf)?;
                let mj: serde_json::Value = serde_json::from_str(&raw)?;
                if let Some(arr) = mj.get("tables").and_then(|v| v.as_array()) {
                    let mut entries: Vec<(usize, usize, &serde_json::Value)> = arr
                        .iter()
                        .enumerate()
                        .map(|(idx, e)| {
                            let ord = e.get("ngram_order").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
                            let hd = e.get("head").and_then(|v| v.as_u64()).unwrap_or(idx as u64) as usize;
                            (ord, hd, e)
                        })
                        .collect();
                    entries.sort_by_key(|&(o, h, _)| (o, h));
                    let mut offs = Vec::with_capacity(entries.len());
                    let mut vocs = Vec::with_capacity(entries.len());
                    for (_, _, e) in entries {
                        let shard_rel = match e.get("shard").and_then(|v| v.as_str()) {
                            Some(s) => s,
                            None => continue,
                        };
                        let fp = md.join(shard_rel);
                        if !fp.is_file() {
                            shards.clear();
                            break;
                        }
                        let c_name = e.get("codes_tensor").and_then(|v| v.as_str()).unwrap_or("codes");
                        let s_name = e.get("scale_tensor").and_then(|v| v.as_str()).unwrap_or("scale");
                        let cb_name = e.get("codebook_tensor").and_then(|v| v.as_str()).unwrap_or("codebook");
                        let sf = crate::safetensors::SafetensorsFile::open(&fp)?;
                        let (_, c_off, ct) = sf.tensor_file_loc(c_name)?;
                        let (_, s_off, _) = sf.tensor_file_loc(s_name)?;
                        let (_, cb_off, cb_t) = sf.tensor_file_loc(cb_name)?;
                        let row_count = ct.shape[0];
                        let packed_cols = ct.shape[1];
                        let cols = packed_cols * 2;
                        let w_mmap = get_mmap(&fp)?;
                        let mut cb = [0.0f32; 16];
                        let cb_n = cb_t.shape.first().copied().unwrap_or(0).min(16);
                        let cb_elem = if cb_t.dtype == "F16" || cb_t.dtype == "BF16" { 2usize } else { 4usize };
                        let mut cb_buf = vec![0u8; cb_n * cb_elem];
                        {
                            use std::io::{Read, Seek, SeekFrom};
                            let mut cf = File::open(&fp)?;
                            cf.seek(SeekFrom::Start(cb_off as u64))?;
                            cf.read_exact(&mut cb_buf)?;
                        }
                        for i in 0..cb_n {
                            cb[i] = match cb_t.dtype.as_str() {
                                "F16" => f16_to_f32(u16::from_le_bytes([cb_buf[i * 2], cb_buf[i * 2 + 1]])),
                                "BF16" => bf16_to_f32(u16::from_le_bytes([cb_buf[i * 2], cb_buf[i * 2 + 1]])),
                                _ => f32::from_le_bytes([cb_buf[i * 4], cb_buf[i * 4 + 1], cb_buf[i * 4 + 2], cb_buf[i * 4 + 3]]),
                            };
                        }
                        if head_dim == 0 {
                            head_dim = cols;
                        }
                        offs.push(total_rows as u64);
                        vocs.push(row_count as u64);
                        shards.push(MlxPleShard {
                            row_start: total_rows,
                            row_count,
                            w_mmap,
                            w_off: c_off,
                            w_row_bytes: packed_cols,
                            s_mmap: w_mmap,
                            s_off,
                            s_row_bytes: 2,
                            b_mmap: w_mmap,
                            b_off: s_off,
                            b_row_bytes: 0,
                            s_dtype: 5,
                            bits: 0,
                            group_size: 1,
                            fp8_scale: 1.0,
                            codebook: cb,
                        });
                        total_rows += row_count;
                    }
                    if !shards.is_empty() {
                        ext_offsets = Some(offs);
                        ext_vocab_sizes = Some(vocs);
                        if pe_pref.is_none() {
                            ext_multipliers = Some(vec![23703573157769, 20109073645365, 8052911324071]);
                        }
                        break;
                    }
                }
            }
        }
        let find_ple_gguf = || -> Option<std::path::PathBuf> {
            if let Ok(gp) = std::env::var("RAD_PLE_GGUF") {
                let gp = gp.trim();
                if !gp.is_empty() {
                    let p = std::path::PathBuf::from(gp);
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
            let mut dirs = vec![st.dir.clone()];
            if let Some(parent) = st.dir.parent() {
                if let Ok(rd) = std::fs::read_dir(parent) {
                    let mut sibs: Vec<std::path::PathBuf> = rd
                        .filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| p.is_dir() && p != &st.dir)
                        .collect();
                    sibs.sort();
                    dirs.extend(sibs);
                }
            }
            for dir in dirs {
                let Ok(rd) = std::fs::read_dir(&dir) else { continue };
                let mut files: Vec<std::path::PathBuf> = rd
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.is_file()
                            && p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")).unwrap_or(false)
                            && !p.file_name().and_then(|s| s.to_str()).map(|s| s.contains("00002-of-") || s.contains("00003-of-") || s.starts_with("mtp-")).unwrap_or(false)
                    })
                    .collect();
                files.sort();
                for fp in files {
                    if let Ok(g) = rad_gguf::GgufFile::open(&fp) {
                        if g.has_tensor("per_layer_token_embd.weight") {
                            return Some(fp);
                        }
                    }
                }
            }
            None
        };
        let table = if !shards.is_empty() && head_dim > 0 {
            let t = PleTable::MlxShards { mmaps, shards, total_rows };
            t.prefault();
            t
        } else if let Some(gp) = find_ple_gguf() {
            let g = rad_gguf::GgufFile::open(&gp)?;
            if !g.has_tensor("per_layer_token_embd.weight") {
                return Ok(None);
            }
            let p = g.kv_str("general.architecture").unwrap_or("qwen4exp").to_string();
            let t = g
                .tensors
                .get("per_layer_token_embd.weight")
                .ok_or_else(|| anyhow!("missing per_layer_token_embd.weight"))?;
            let shard_path = g
                .tensor_shard_path("per_layer_token_embd.weight")
                .ok_or_else(|| anyhow!("missing shard path for per_layer_token_embd.weight"))?;
            head_dim = t.dims[0] as usize;
            let table_rows = t.dims[1] as usize;
            let table_off = t.offset as usize;
            let table_ggml_type = t.ggml_type;
            let (blk_elems, blk_bytes) = rad_gguf::ggml_type_block(table_ggml_type);
            let row_bytes = ((head_dim as u64).div_ceil(blk_elems) * blk_bytes) as usize;
            let table_bytes = (table_rows as u64).saturating_mul(row_bytes as u64);
            let sys_ram = crate::weights::ssd_stream::detect_system_ram_bytes();
            let use_ssd_ple = crate::weights::ssd_stream::ssd_stream_enabled()
                || table_bytes > (sys_ram * 40 / 100);
            ext_multipliers = g.kv_u64_arr(&format!("{p}.ple.layer_multipliers"));
            ext_offsets = g.kv_u64_arr(&format!("{p}.ple.head_offsets"));
            ext_vocab_sizes = g.kv_u64_arr(&format!("{p}.ple.head_vocab_sizes"));
            ext_eos = g.kv_u64(&format!("{p}.ple.eos_token_id")).map(|v| v as i32);
            if use_ssd_ple {
                PleTable::GgufStream(crate::weights::ssd_stream::SsdPleReader::open(
                    shard_path,
                    t.offset,
                    table_rows,
                    table_ggml_type,
                    row_bytes,
                    head_dim,
                )?)
            } else {
                let f = File::open(shard_path)?;
                let mmap = unsafe { Mmap::map(&f)? };
                let t_mm = PleTable::Gguf { mmap, table_off, table_rows, table_ggml_type, row_bytes };
                t_mm.prefault();
                t_mm
            }
        } else {
            return Ok(None);
        };
        let multipliers: Vec<u64> = if let Some(ref pref) = pe_pref {
            src.load_i64(&format!("{pref}.layer_multipliers"))?.into_iter().map(|v| v as u64).collect()
        } else {
            ext_multipliers.ok_or_else(|| anyhow!("missing ple layer_multipliers"))?
        };
        let head_offsets: Vec<u64> = if let Some(ref pref) = pe_pref {
            src.load_i64(&format!("{pref}.ngram_heads_offsets"))?
                .into_iter()
                .map(|v| v as u64)
                .collect()
        } else {
            ext_offsets.ok_or_else(|| anyhow!("missing ple head_offsets"))?
        };
        let head_vocab_sizes: Vec<u64> = if let Some(ref pref) = pe_pref {
            src.load_i64(&format!("{pref}.ngram_heads_vocab_sizes"))?
                .into_iter()
                .map(|v| v as u64)
                .collect()
        } else {
            ext_vocab_sizes.ok_or_else(|| anyhow!("missing ple head_vocab_sizes"))?
        };
        let ngram_size = cfg.ple_ngram_size.max(3);
        let heads_per_ngram = tc.get("heads_per_ngram").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
        let n_heads = (ngram_size - 1) * heads_per_ngram;
        let ple_embed_dim = n_heads * head_dim;
        let conv_kernel = cfg.ple_conv_kernel.max(4);
        let conv_dilation = ngram_size;
        let conv_hist = (conv_kernel - 1) * conv_dilation;
        let eos_token_id = ext_eos.unwrap_or_else(|| {
            tc.get("eos_token_id")
                .or_else(|| root_cfg.get("eos_token_id"))
                .and_then(|v| v.as_i64().or_else(|| v.as_array().and_then(|a| a.last()).and_then(|x| x.as_i64())))
                .map(|v| v as i32)
                .unwrap_or_else(|| cfg.eos_token_ids.first().copied().unwrap_or(248044))
        });
        let norm_off = cfg.norm_weight_offset;
        let load_norm_plus = |name: &str| -> Result<DevBuf> {
            if norm_off == 0.0 {
                return src.load_f32_dev(name);
            }
            let mut v = src.load_f32(name)?;
            for x in &mut v {
                *x += norm_off;
            }
            crate::weights::upload_f32(&v)
        };
        let n_embd = cfg.n_embd;
        let hc_mult = cfg.hc_mult.max(1);
        let hc_dim = n_embd * hc_mult;
        let mut layers = Vec::with_capacity(cfg.ple_layers.len());
        for &li in &cfg.ple_layers {
            let pl = format!("{lp}{li}.ple");
            if !src.has_tensor(&format!("{pl}.key_proj.weight")) {
                continue;
            }
            let st_bytes = conv_hist * hc_dim * 4;
            let mut conv_state = dev_alloc(st_bytes)?;
            dev_copy_from(&mut conv_state, &vec![0u8; st_bytes], None)?;
            let conv_w_name = if src.has_tensor(&format!("{pl}.conv1d.weight")) {
                format!("{pl}.conv1d.weight")
            } else {
                format!("{pl}.conv1d_weight")
            };
            layers.push(PleLayer {
                layer_idx: li,
                key_proj: src.load_linear_gpu(&format!("{pl}.key_proj.weight"), None, lin_fmt)?,
                value_proj: src.load_linear_gpu(&format!("{pl}.value_proj.weight"), None, lin_fmt)?,
                norm_key: load_norm_plus(&format!("{pl}.norm_key.weight"))?,
                norm_query: load_norm_plus(&format!("{pl}.norm_query.weight"))?,
                norm_conv: load_norm_plus(&format!("{pl}.norm_conv.weight"))?,
                conv_w: src.load_f32_dev(&conv_w_name)?,
                conv_state,
                tree_gv_norm: None,
            });
        }
        if layers.is_empty() {
            return Ok(None);
        }
        let n_prev = ngram_size - 1;
        #[cfg(target_os = "macos")]
        let gpu_ple = try_init_gpu_ple_mtl(&table, &multipliers, &head_vocab_sizes, &head_offsets, max_batch, n_prev);
        #[cfg(not(target_os = "macos"))]
        let gpu_ple_rocm = try_init_gpu_ple_rocm(&table, &multipliers, &head_vocab_sizes, &head_offsets, max_batch, n_prev);
        Ok(Some(Self {
            #[cfg(target_os = "macos")]
            gpu_ple,
            #[cfg(not(target_os = "macos"))]
            gpu_ple_rocm,
            table,
            head_dim,
            ngram_size,
            heads_per_ngram,
            n_heads,
            ple_embed_dim,
            conv_kernel,
            conv_dilation,
            conv_hist,
            eos_token_id,
            n_embd,
            hc_mult,
            hc_dim,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            prev_tokens: vec![eos_token_id; n_prev],
            host_emb: vec![0.0f32; max_batch * ple_embed_dim],
            host_raw: Vec::new(),
            raw_row_bytes: 0,
            raw_tok_bytes: 0,
            use_raw_iq4nl: false,
            prefaulted: false,
            layers,
            d_ple_emb: dev_alloc(max_batch * ple_embed_dim * 4)?,
            d_ple_raw: None,
            d_key: dev_alloc(max_batch * hc_dim * 4)?,
            d_val: dev_alloc(max_batch * n_embd * 4)?,
            d_key_norm: dev_alloc(max_batch * hc_dim * 4)?,
            d_q_norm: dev_alloc(max_batch * hc_dim * 4)?,
            d_gv: dev_alloc(max_batch * hc_dim * 4)?,
            d_gv_norm: dev_alloc(max_batch * hc_dim * 4)?,
        }))
    }

    pub fn has_layer(&self, li: usize) -> bool {
        self.layers.iter().any(|l| l.layer_idx == li)
    }

    pub fn n_prev(&self) -> usize {
        self.ngram_size.saturating_sub(1)
    }

    pub fn ple_dim(&self) -> usize {
        self.ple_embed_dim
    }

    pub fn gather_host_bf16_into(&self, tokens: &[i32], prev_tokens: &[i32], out: &mut [u16]) {
        let b = tokens.len();
        if b == 0 {
            return;
        }
        let dim = self.ple_embed_dim;
        debug_assert!(out.len() >= b * dim);
        let out = &mut out[..b * dim];
        let n_prev = self.ngram_size.saturating_sub(1);
        let to_bf16 = |x: f32| -> u16 {
            let u = x.to_bits();
            let lsb = (u >> 16) & 1;
            (u.wrapping_add(0x7FFFu32 + lsb) >> 16) as u16
        };
        if b >= 64 {
            let n_thr = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(32)
                .min((b + 31) / 32)
                .max(1);
            let rows_per_thr = (b + n_thr - 1) / n_thr;
            let table = &self.table;
            let ngram_size = self.ngram_size;
            let heads_per_ngram = self.heads_per_ngram;
            let head_dim = self.head_dim;
            let eos_token_id = self.eos_token_id;
            let multipliers = &self.multipliers;
            let head_vocab_sizes = &self.head_vocab_sizes;
            let head_offsets = &self.head_offsets;
            std::thread::scope(|sc| {
                for (ti, chunk) in out.chunks_mut(rows_per_thr * dim).enumerate() {
                    let row_start = ti * rows_per_thr;
                    let row_cnt = chunk.len() / dim;
                    sc.spawn(move || {
                        let mut ctx = vec![eos_token_id; ngram_size];
                        let mut row_f32 = vec![0.0f32; dim];
                        for li in 0..row_cnt {
                            let i = row_start + li;
                            ctx[0] = tokens[i];
                            let mut cut = false;
                            for shift in 1..ngram_size {
                                let t = if cut {
                                    -1
                                } else if i >= shift {
                                    tokens[i - shift]
                                } else {
                                    let need_back = shift - i;
                                    if need_back <= n_prev && need_back <= prev_tokens.len() {
                                        prev_tokens[prev_tokens.len() - need_back]
                                    } else {
                                        -1
                                    }
                                };
                                if t < 0 || t == eos_token_id {
                                    cut = true;
                                    ctx[shift] = eos_token_id;
                                } else {
                                    ctx[shift] = t;
                                }
                            }
                            Self::fill_row_into(
                                table,
                                ngram_size,
                                heads_per_ngram,
                                head_dim,
                                multipliers,
                                head_vocab_sizes,
                                head_offsets,
                                &mut row_f32,
                                &ctx,
                            );
                            let dst = &mut chunk[li * dim..(li + 1) * dim];
                            for (d, &v) in dst.iter_mut().zip(row_f32.iter()) {
                                *d = to_bf16(v);
                            }
                        }
                    });
                }
            });
        } else {
            let mut ctx = vec![self.eos_token_id; self.ngram_size];
            let mut row_f32 = vec![0.0f32; dim];
            for i in 0..b {
                ctx[0] = tokens[i];
                let mut cut = false;
                for shift in 1..self.ngram_size {
                    let t = if cut {
                        -1
                    } else if i >= shift {
                        tokens[i - shift]
                    } else {
                        let need_back = shift - i;
                        if need_back <= n_prev && need_back <= prev_tokens.len() {
                            prev_tokens[prev_tokens.len() - need_back]
                        } else {
                            -1
                        }
                    };
                    if t < 0 || t == self.eos_token_id {
                        cut = true;
                        ctx[shift] = self.eos_token_id;
                    } else {
                        ctx[shift] = t;
                    }
                }
                Self::fill_row_into(
                    &self.table,
                    self.ngram_size,
                    self.heads_per_ngram,
                    self.head_dim,
                    &self.multipliers,
                    &self.head_vocab_sizes,
                    &self.head_offsets,
                    &mut row_f32,
                    &ctx,
                );
                let dst = &mut out[i * dim..(i + 1) * dim];
                for (d, &v) in dst.iter_mut().zip(row_f32.iter()) {
                    *d = to_bf16(v);
                }
            }
        }
    }

    pub fn gather_host_bf16(&self, tokens: &[i32], prev_tokens: &[i32]) -> Vec<u16> {
        let b = tokens.len();
        if b == 0 {
            return Vec::new();
        }
        let dim = self.ple_embed_dim;
        let total = b * dim;
        let mut out = Vec::<u16>::with_capacity(total);
        unsafe {
            out.set_len(total);
        }
        self.gather_host_bf16_into(tokens, prev_tokens, &mut out);
        out
    }

    pub fn gather_tree_host_bf16(&self, tokens: &[i32], parents: &[i32], prev_tokens: &[i32]) -> Vec<u16> {
        let b = tokens.len();
        if b == 0 {
            return Vec::new();
        }
        let dim = self.ple_embed_dim;
        let mut out = vec![0u16; b * dim];
        let n_prev = self.ngram_size.saturating_sub(1);
        let mut ctx = vec![self.eos_token_id; self.ngram_size];
        let mut row_f32 = vec![0.0f32; dim];
        let to_bf16 = |x: f32| -> u16 {
            let u = x.to_bits();
            let lsb = (u >> 16) & 1;
            (u.wrapping_add(0x7FFFu32 + lsb) >> 16) as u16
        };
        for i in 0..b {
            ctx[0] = tokens[i];
            let mut cut = false;
            let mut cur = i as i32;
            for shift in 1..self.ngram_size {
                if cur >= 0 {
                    cur = parents[cur as usize];
                } else {
                    cur -= 1;
                }
                let t = if cut {
                    -1
                } else if cur >= 0 {
                    tokens[cur as usize]
                } else {
                    let back = (-cur) as usize;
                    if back <= n_prev && back <= prev_tokens.len() {
                        prev_tokens[prev_tokens.len() - back]
                    } else {
                        -1
                    }
                };
                if t < 0 || t == self.eos_token_id {
                    cut = true;
                    ctx[shift] = self.eos_token_id;
                } else {
                    ctx[shift] = t;
                }
            }
            Self::fill_row_into(
                &self.table,
                self.ngram_size,
                self.heads_per_ngram,
                self.head_dim,
                &self.multipliers,
                &self.head_vocab_sizes,
                &self.head_offsets,
                &mut row_f32,
                &ctx,
            );
            let dst = &mut out[i * dim..(i + 1) * dim];
            for (d, &v) in dst.iter_mut().zip(row_f32.iter()) {
                *d = to_bf16(v);
            }
        }
        out
    }

    pub fn reset(&mut self, s: HipStream) -> Result<()> {
        for v in &mut self.prev_tokens {
            *v = self.eos_token_id;
        }
        let n_f32 = (self.conv_hist * self.hc_dim) as i32;
        for l in &mut self.layers {
            unsafe {
                crate::ops::rad_zero_f32(s, l.conv_state.ptr as *mut f32, n_f32);
            }
        }
        Ok(())
    }

    pub fn ensure_tree_bufs(&mut self, max_nodes: usize) -> Result<bool> {
        let cap = max_nodes.max(64);
        let need = cap * self.hc_dim * 4;
        let mut realloc = false;
        for l in &mut self.layers {
            if l.tree_gv_norm.as_ref().map(|b| b.len < need).unwrap_or(true) {
                l.tree_gv_norm = Some(dev_alloc(need)?);
                realloc = true;
            }
        }
        Ok(realloc)
    }

    fn fill_row_into(
        table: &PleTable,
        ngram_size: usize,
        heads_per_ngram: usize,
        head_dim: usize,
        multipliers: &[u64],
        head_vocab_sizes: &[u64],
        head_offsets: &[u64],
        dst_row: &mut [f32],
        ctx: &[i32],
    ) {
        for n in 2..=ngram_size {
            let mut mixed = (ctx[0] as u64).wrapping_mul(multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(multipliers[j]);
            }
            let h_base = (n - 2) * heads_per_ngram;
            for g in 0..heads_per_ngram {
                let h_i = h_base + g;
                let row = ((mixed % head_vocab_sizes[h_i]) + head_offsets[h_i]) as usize;
                let dst = &mut dst_row[h_i * head_dim..(h_i + 1) * head_dim];
                table.read_row(row, dst);
            }
        }
    }

    fn fill_row_raw_into(
        table: &PleTable,
        ngram_size: usize,
        heads_per_ngram: usize,
        raw_row_bytes: usize,
        multipliers: &[u64],
        head_vocab_sizes: &[u64],
        head_offsets: &[u64],
        dst_row: &mut [u8],
        ctx: &[i32],
    ) {
        for n in 2..=ngram_size {
            let mut mixed = (ctx[0] as u64).wrapping_mul(multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(multipliers[j]);
            }
            let h_base = (n - 2) * heads_per_ngram;
            for g in 0..heads_per_ngram {
                let h_i = h_base + g;
                let row = ((mixed % head_vocab_sizes[h_i]) + head_offsets[h_i]) as usize;
                let dst = &mut dst_row[h_i * raw_row_bytes..(h_i + 1) * raw_row_bytes];
                table.read_row_raw(row, dst);
            }
        }
    }

    fn quantize_ple_q8(&self, s: HipStream, xq_ptr: *mut core::ffi::c_void, b: usize) {
        if self.use_raw_iq4nl {
            if let Some(ref d_raw) = self.d_ple_raw {
                unsafe {
                    if ops_ext::rad_llm_ple_dequant_iq4nl_q8(s, d_raw.ptr as *const u8, xq_ptr, self.ple_embed_dim as i32, b as i32) == 0 {
                        return;
                    }
                }
            }
        }
        unsafe {
            crate::ops::rad_quantize_q8_1(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.ple_embed_dim as i32, b as i32);
        }
    }

    fn fill_row_for_ctx(&mut self, tok_idx: usize, ctx: &[i32]) {
        if self.use_raw_iq4nl {
            let base_off = tok_idx * self.raw_tok_bytes;
            let dst_row = &mut self.host_raw[base_off..base_off + self.raw_tok_bytes];
            Self::fill_row_raw_into(
                &self.table,
                self.ngram_size,
                self.heads_per_ngram,
                self.raw_row_bytes,
                &self.multipliers,
                &self.head_vocab_sizes,
                &self.head_offsets,
                dst_row,
                ctx,
            );
            return;
        }
        let base_off = tok_idx * self.ple_embed_dim;
        let dst_row = &mut self.host_emb[base_off..base_off + self.ple_embed_dim];
        Self::fill_row_into(
            &self.table,
            self.ngram_size,
            self.heads_per_ngram,
            self.head_dim,
            &self.multipliers,
            &self.head_vocab_sizes,
            &self.head_offsets,
            dst_row,
            ctx,
        );
    }

    pub fn prepare_seq(&mut self, s: HipStream, tokens: &[i32], advance_prev: bool) -> Result<()> {
        let b = tokens.len();
        if b == 0 {
            return Ok(());
        }
        let n_prev = self.ngram_size - 1;
        #[cfg(target_os = "macos")]
        if !self.use_raw_iq4nl {
            if let Some(ref mut gp) = self.gpu_ple {
                if b * 4 <= gp.d_tokens.len && n_prev * 4 <= gp.d_prev.len {
                    let tok_raw = unsafe { core::slice::from_raw_parts(tokens.as_ptr() as *const u8, b * 4) };
                    let prev_raw = unsafe { core::slice::from_raw_parts(self.prev_tokens.as_ptr() as *const u8, n_prev * 4) };
                    dev_copy_from(&mut gp.d_tokens, tok_raw, Some(s))?;
                    dev_copy_from(&mut gp.d_prev, prev_raw, Some(s))?;
                    let rc = match gp.kind {
                        GpuPleTableKind::Mlx { ref d_shards, n_shards } => unsafe {
                            rad_mtl_ple_ngram_gather_mlx(
                                s,
                                gp.d_tokens.ptr as *const i32,
                                gp.d_prev.ptr as *const i32,
                                gp.d_mult.ptr as *const u64,
                                gp.d_voc.ptr as *const u64,
                                gp.d_offs.ptr as *const u64,
                                d_shards.ptr,
                                self.d_ple_emb.ptr as *mut f32,
                                gp.registered_ptrs.as_ptr(),
                                gp.registered_ptrs.len() as i32,
                                b as i32,
                                self.ngram_size as i32,
                                self.heads_per_ngram as i32,
                                self.n_heads as i32,
                                self.head_dim as i32,
                                self.eos_token_id,
                                n_shards,
                            )
                        },
                        GpuPleTableKind::Gguf { mmap_ptr, ggml_type, table_rows, row_bytes, table_off } => unsafe {
                            rad_mtl_ple_ngram_gather_gguf(
                                s,
                                gp.d_tokens.ptr as *const i32,
                                gp.d_prev.ptr as *const i32,
                                gp.d_mult.ptr as *const u64,
                                gp.d_voc.ptr as *const u64,
                                gp.d_offs.ptr as *const u64,
                                mmap_ptr,
                                self.d_ple_emb.ptr as *mut f32,
                                b as i32,
                                self.ngram_size as i32,
                                self.heads_per_ngram as i32,
                                self.n_heads as i32,
                                self.head_dim as i32,
                                self.eos_token_id,
                                ggml_type,
                                table_rows,
                                row_bytes,
                                table_off,
                            )
                        },
                    };
                    if rc == 0 {
                        if advance_prev {
                            if b >= n_prev {
                                self.prev_tokens.copy_from_slice(&tokens[b - n_prev..b]);
                            } else {
                                self.prev_tokens.rotate_left(b);
                                let keep = n_prev - b;
                                self.prev_tokens[keep..].copy_from_slice(tokens);
                            }
                        }
                        return Ok(());
                    }
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        if !self.use_raw_iq4nl {
            if let Some(ref mut gp) = self.gpu_ple_rocm {
                if b * 4 <= gp.d_tokens.len && n_prev * 4 <= gp.d_prev.len {
                    let tok_raw = unsafe { core::slice::from_raw_parts(tokens.as_ptr() as *const u8, b * 4) };
                    let prev_raw = unsafe { core::slice::from_raw_parts(self.prev_tokens.as_ptr() as *const u8, n_prev * 4) };
                    dev_copy_from(&mut gp.d_tokens, tok_raw, Some(s))?;
                    dev_copy_from(&mut gp.d_prev, prev_raw, Some(s))?;
                    let rc = unsafe {
                        (gp.syms.gather_gguf)(
                            s,
                            gp.d_tokens.ptr as *const i32,
                            gp.d_prev.ptr as *const i32,
                            gp.d_mult.ptr as *const u64,
                            gp.d_voc.ptr as *const u64,
                            gp.d_offs.ptr as *const u64,
                            gp.table_dev,
                            self.d_ple_emb.ptr as *mut f32,
                            b as i32,
                            self.ngram_size as i32,
                            self.heads_per_ngram as i32,
                            self.n_heads as i32,
                            self.head_dim as i32,
                            self.eos_token_id,
                            gp.ggml_type,
                            gp.table_rows,
                            gp.row_bytes,
                        )
                    };
                    if rc == 0 {
                        if advance_prev {
                            if b >= n_prev {
                                self.prev_tokens.copy_from_slice(&tokens[b - n_prev..b]);
                            } else {
                                self.prev_tokens.rotate_left(b);
                                let keep = n_prev - b;
                                self.prev_tokens[keep..].copy_from_slice(tokens);
                            }
                        }
                        return Ok(());
                    }
                }
            }
        }
        let prev_snap = self.prev_tokens.clone();
        #[cfg(unix)]
        if !self.prefaulted && b >= 4 && b <= 256 && !matches!(self.table, PleTable::GgufStream(_)) {
            let mut pf_rows = Vec::with_capacity(b * self.n_heads);
            let mut ctx = vec![self.eos_token_id; self.ngram_size];
            for i in 0..b {
                ctx[0] = tokens[i];
                let mut cut = false;
                for shift in 1..self.ngram_size {
                    let t = if cut {
                        -1
                    } else if i >= shift {
                        tokens[i - shift]
                    } else {
                        let need_back = shift - i;
                        if need_back <= n_prev { prev_snap[n_prev - need_back] } else { -1 }
                    };
                    if t < 0 || t == self.eos_token_id {
                        cut = true;
                        ctx[shift] = self.eos_token_id;
                    } else {
                        ctx[shift] = t;
                    }
                }
                for n in 2..=self.ngram_size {
                    let mut mixed = (ctx[0] as u64).wrapping_mul(self.multipliers[0]);
                    for j in 1..n {
                        mixed ^= (ctx[j] as u64).wrapping_mul(self.multipliers[j]);
                    }
                    let h_base = (n - 2) * self.heads_per_ngram;
                    for g in 0..self.heads_per_ngram {
                        let h_i = h_base + g;
                        pf_rows.push(((mixed % self.head_vocab_sizes[h_i]) + self.head_offsets[h_i]) as usize);
                    }
                }
            }
            self.table.advise_rows_willneed(&pf_rows);
        }
        if self.use_raw_iq4nl {
            let need_raw = b * self.raw_tok_bytes;
            if self.host_raw.len() < need_raw {
                self.host_raw.resize(need_raw, 0);
            }
            if b >= 64 {
                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(8)
                    .min((b + 31) / 32)
                    .max(1);
                let rows_per_thr = (b + n_thr - 1) / n_thr;
                let table = &self.table;
                let ngram_size = self.ngram_size;
                let heads_per_ngram = self.heads_per_ngram;
                let raw_row_bytes = self.raw_row_bytes;
                let raw_tok_bytes = self.raw_tok_bytes;
                let eos_token_id = self.eos_token_id;
                let multipliers = &self.multipliers;
                let head_vocab_sizes = &self.head_vocab_sizes;
                let head_offsets = &self.head_offsets;
                let prev_ref = &prev_snap;
                std::thread::scope(|sc| {
                    for (ti, chunk) in self.host_raw[..need_raw].chunks_mut(rows_per_thr * raw_tok_bytes).enumerate() {
                        let row_start = ti * rows_per_thr;
                        let row_cnt = chunk.len() / raw_tok_bytes;
                        sc.spawn(move || {
                            let mut ctx = vec![eos_token_id; ngram_size];
                            for li in 0..row_cnt {
                                let i = row_start + li;
                                ctx[0] = tokens[i];
                                let mut cut = false;
                                for shift in 1..ngram_size {
                                    let t = if cut {
                                        -1
                                    } else if i >= shift {
                                        tokens[i - shift]
                                    } else {
                                        let need_back = shift - i;
                                        if need_back <= n_prev { prev_ref[n_prev - need_back] } else { -1 }
                                    };
                                    if t < 0 || t == eos_token_id {
                                        cut = true;
                                        ctx[shift] = eos_token_id;
                                    } else {
                                        ctx[shift] = t;
                                    }
                                }
                                let dst_row = &mut chunk[li * raw_tok_bytes..(li + 1) * raw_tok_bytes];
                                Self::fill_row_raw_into(table, ngram_size, heads_per_ngram, raw_row_bytes, multipliers, head_vocab_sizes, head_offsets, dst_row, &ctx);
                            }
                        });
                    }
                });
            } else {
                let mut ctx = vec![self.eos_token_id; self.ngram_size];
                for i in 0..b {
                    ctx[0] = tokens[i];
                    let mut cut = false;
                    for shift in 1..self.ngram_size {
                        let t = if cut {
                            -1
                        } else if i >= shift {
                            tokens[i - shift]
                        } else {
                            let need_back = shift - i;
                            if need_back <= n_prev { prev_snap[n_prev - need_back] } else { -1 }
                        };
                        if t < 0 || t == self.eos_token_id {
                            cut = true;
                            ctx[shift] = self.eos_token_id;
                        } else {
                            ctx[shift] = t;
                        }
                    }
                    self.fill_row_for_ctx(i, &ctx);
                }
            }
            if advance_prev {
                if b >= n_prev {
                    self.prev_tokens.copy_from_slice(&tokens[b - n_prev..b]);
                } else {
                    self.prev_tokens.rotate_left(b);
                    let keep = n_prev - b;
                    self.prev_tokens[keep..].copy_from_slice(tokens);
                }
            }
            if let Some(ref mut d_raw) = self.d_ple_raw {
                dev_copy_from(d_raw, &self.host_raw[..need_raw], Some(s))?;
            }
            return Ok(());
        }
        let need = b * self.ple_embed_dim;
        if self.host_emb.len() < need {
            self.host_emb.resize(need, 0.0);
        }
        if b >= 64 {
            let n_thr = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min((b + 31) / 32)
                .max(1);
            let rows_per_thr = (b + n_thr - 1) / n_thr;
            let table = &self.table;
            let ngram_size = self.ngram_size;
            let heads_per_ngram = self.heads_per_ngram;
            let head_dim = self.head_dim;
            let ple_embed_dim = self.ple_embed_dim;
            let eos_token_id = self.eos_token_id;
            let multipliers = &self.multipliers;
            let head_vocab_sizes = &self.head_vocab_sizes;
            let head_offsets = &self.head_offsets;
            let prev_ref = &prev_snap;
            std::thread::scope(|sc| {
                for (ti, chunk) in self.host_emb[..need].chunks_mut(rows_per_thr * ple_embed_dim).enumerate() {
                    let row_start = ti * rows_per_thr;
                    let row_cnt = chunk.len() / ple_embed_dim;
                    sc.spawn(move || {
                        let mut ctx = vec![eos_token_id; ngram_size];
                        for li in 0..row_cnt {
                            let i = row_start + li;
                            ctx[0] = tokens[i];
                            let mut cut = false;
                            for shift in 1..ngram_size {
                                let t = if cut {
                                    -1
                                } else if i >= shift {
                                    tokens[i - shift]
                                } else {
                                    let need_back = shift - i;
                                    if need_back <= n_prev {
                                        prev_ref[n_prev - need_back]
                                    } else {
                                        -1
                                    }
                                };
                                if t < 0 || t == eos_token_id {
                                    cut = true;
                                    ctx[shift] = eos_token_id;
                                } else {
                                    ctx[shift] = t;
                                }
                            }
                            let dst_row = &mut chunk[li * ple_embed_dim..(li + 1) * ple_embed_dim];
                            Self::fill_row_into(
                                table,
                                ngram_size,
                                heads_per_ngram,
                                head_dim,
                                multipliers,
                                head_vocab_sizes,
                                head_offsets,
                                dst_row,
                                &ctx,
                            );
                        }
                    });
                }
            });
        } else {
            let mut ctx = vec![self.eos_token_id; self.ngram_size];
            for i in 0..b {
                ctx[0] = tokens[i];
                let mut cut = false;
                for shift in 1..self.ngram_size {
                    let t = if cut {
                        -1
                    } else if i >= shift {
                        tokens[i - shift]
                    } else {
                        let need_back = shift - i;
                        if need_back <= n_prev {
                            prev_snap[n_prev - need_back]
                        } else {
                            -1
                        }
                    };
                    if t < 0 || t == self.eos_token_id {
                        cut = true;
                        ctx[shift] = self.eos_token_id;
                    } else {
                        ctx[shift] = t;
                    }
                }
                self.fill_row_for_ctx(i, &ctx);
            }
        }
        if advance_prev {
            if b >= n_prev {
                self.prev_tokens.copy_from_slice(&tokens[b - n_prev..b]);
            } else {
                self.prev_tokens.rotate_left(b);
                let keep = n_prev - b;
                self.prev_tokens[keep..].copy_from_slice(tokens);
            }
        }
        let raw = unsafe { std::slice::from_raw_parts(self.host_emb.as_ptr() as *const u8, need * 4) };
        dev_copy_from(&mut self.d_ple_emb, raw, Some(s))?;
        Ok(())
    }

    pub fn prepare_tree(&mut self, s: HipStream, tokens: &[i32], parents: &[i32]) -> Result<()> {
        let b = tokens.len();
        if b == 0 {
            return Ok(());
        }
        let need = b * self.ple_embed_dim;
        if self.use_raw_iq4nl {
            let need_raw = b * self.raw_tok_bytes;
            if self.host_raw.len() < need_raw {
                self.host_raw.resize(need_raw, 0);
            }
        } else if self.host_emb.len() < need {
            self.host_emb.resize(need, 0.0);
        }
        let n_prev = self.ngram_size - 1;
        let mut ctx = vec![self.eos_token_id; self.ngram_size];
        let prev_snap = self.prev_tokens.clone();
        for i in 0..b {
            ctx[0] = tokens[i];
            let mut cut = false;
            let mut cur = i as i32;
            for shift in 1..self.ngram_size {
                if cur >= 0 {
                    cur = parents[cur as usize];
                } else {
                    cur -= 1;
                }
                let t = if cut {
                    -1
                } else if cur >= 0 {
                    tokens[cur as usize]
                } else {
                    let back = (-cur) as usize;
                    if back <= n_prev {
                        prev_snap[n_prev - back]
                    } else {
                        -1
                    }
                };
                if t < 0 || t == self.eos_token_id {
                    cut = true;
                    ctx[shift] = self.eos_token_id;
                } else {
                    ctx[shift] = t;
                }
            }
            self.fill_row_for_ctx(i, &ctx);
        }
        if self.use_raw_iq4nl {
            let need_raw = b * self.raw_tok_bytes;
            if let Some(ref mut d_raw) = self.d_ple_raw {
                dev_copy_from(d_raw, &self.host_raw[..need_raw], Some(s))?;
            }
            return Ok(());
        }
        let raw = unsafe { std::slice::from_raw_parts(self.host_emb.as_ptr() as *const u8, need * 4) };
        dev_copy_from(&mut self.d_ple_emb, raw, Some(s))?;
        Ok(())
    }

    pub fn apply_seq(
        &self,
        s: HipStream,
        li: usize,
        streams: &DevBuf,
        xq_ptr: *mut core::ffi::c_void,
        b: usize,
        eps: f32,
    ) -> Result<()> {
        let layer = match self.layers.iter().find(|l| l.layer_idx == li) {
            Some(l) => l,
            None => return Ok(()),
        };
        let can_pq = matches!(layer.key_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(layer.value_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if can_pq {
            self.quantize_ple_q8(s, xq_ptr, b);
            layer.key_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_val.ptr as *mut f32, b)?;
        } else {
            layer.key_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_val.ptr as *mut f32, b)?;
        }
        let mut mix_fused = false;
        let mut conv_fused = false;
        {
            let fuse_conv = if b == 1 { 1 } else { 0 };
            let rc = unsafe {
                call_ple_mix(
                    s,
                    self.d_key.ptr as *const f32,
                    streams.ptr as *mut f32,
                    self.d_val.ptr as *const f32,
                    layer.norm_key.ptr as *const f32,
                    layer.norm_query.ptr as *const f32,
                    layer.norm_conv.ptr as *const f32,
                    layer.conv_w.ptr as *const f32,
                    layer.conv_state.ptr as *mut f32,
                    self.d_gv.ptr as *mut f32,
                    self.d_gv_norm.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    self.conv_kernel as i32,
                    self.conv_dilation as i32,
                    eps,
                    fuse_conv,
                )
            };
            if rc == 0 {
                mix_fused = true;
                conv_fused = fuse_conv != 0;
            }
        }
        unsafe {
            if !mix_fused {
                ops_ext::rad_llm_hc_group_rmsnorm(
                    s,
                    self.d_key.ptr as *const f32,
                    layer.norm_key.ptr as *const f32,
                    self.d_key_norm.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    eps,
                );
                ops_ext::rad_llm_hc_group_rmsnorm(
                    s,
                    streams.ptr as *const f32,
                    layer.norm_query.ptr as *const f32,
                    self.d_q_norm.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    eps,
                );
                ops_ext::rad_llm_ple_gate_val(
                    s,
                    self.d_key_norm.ptr as *const f32,
                    self.d_q_norm.ptr as *const f32,
                    self.d_val.ptr as *const f32,
                    self.d_gv.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                );
                ops_ext::rad_llm_hc_group_rmsnorm(
                    s,
                    self.d_gv.ptr as *const f32,
                    layer.norm_conv.ptr as *const f32,
                    self.d_gv_norm.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    eps,
                );
            }
            if !conv_fused {
                ops_ext::rad_llm_ple_conv_add(
                    s,
                    self.d_gv.ptr as *const f32,
                    self.d_gv_norm.ptr as *const f32,
                    layer.conv_w.ptr as *const f32,
                    layer.conv_state.ptr as *mut f32,
                    streams.ptr as *mut f32,
                    self.hc_dim as i32,
                    self.conv_kernel as i32,
                    self.conv_dilation as i32,
                    b as i32,
                );
            }
        }
        Ok(())
    }

    pub fn apply_tree(
        &self,
        s: HipStream,
        li: usize,
        streams: &DevBuf,
        xq_ptr: *mut core::ffi::c_void,
        d_parent: *const i32,
        b: usize,
        eps: f32,
    ) -> Result<()> {
        let layer = match self.layers.iter().find(|l| l.layer_idx == li) {
            Some(l) => l,
            None => return Ok(()),
        };
        let gv_norm_dst = layer
            .tree_gv_norm
            .as_ref()
            .map(|b| b.ptr as *mut f32)
            .unwrap_or(self.d_gv_norm.ptr as *mut f32);
        let can_pq = matches!(layer.key_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(layer.value_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if can_pq {
            self.quantize_ple_q8(s, xq_ptr, b);
            layer.key_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_val.ptr as *mut f32, b)?;
        } else {
            layer.key_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_val.ptr as *mut f32, b)?;
        }
        let mut mix_fused = false;
        {
            let rc = unsafe {
                call_ple_mix(
                    s,
                    self.d_key.ptr as *const f32,
                    streams.ptr as *mut f32,
                    self.d_val.ptr as *const f32,
                    layer.norm_key.ptr as *const f32,
                    layer.norm_query.ptr as *const f32,
                    layer.norm_conv.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    self.d_gv.ptr as *mut f32,
                    gv_norm_dst,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    self.conv_kernel as i32,
                    self.conv_dilation as i32,
                    eps,
                    0,
                )
            };
            if rc == 0 {
                mix_fused = true;
            }
        }
        unsafe {
            if !mix_fused {
                ops_ext::rad_llm_hc_group_rmsnorm(
                    s,
                    self.d_key.ptr as *const f32,
                    layer.norm_key.ptr as *const f32,
                    self.d_key_norm.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    eps,
                );
                ops_ext::rad_llm_hc_group_rmsnorm(
                    s,
                    streams.ptr as *const f32,
                    layer.norm_query.ptr as *const f32,
                    self.d_q_norm.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    eps,
                );
                ops_ext::rad_llm_ple_gate_val(
                    s,
                    self.d_key_norm.ptr as *const f32,
                    self.d_q_norm.ptr as *const f32,
                    self.d_val.ptr as *const f32,
                    self.d_gv.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                );
                ops_ext::rad_llm_hc_group_rmsnorm(
                    s,
                    self.d_gv.ptr as *const f32,
                    layer.norm_conv.ptr as *const f32,
                    gv_norm_dst,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    eps,
                );
            }
            ops_ext::rad_llm_ple_conv_add_tree(
                s,
                self.d_gv.ptr as *const f32,
                gv_norm_dst as *const f32,
                layer.conv_w.ptr as *const f32,
                layer.conv_state.ptr as *const f32,
                d_parent,
                streams.ptr as *mut f32,
                self.hc_dim as i32,
                self.conv_kernel as i32,
                self.conv_dilation as i32,
                b as i32,
            );
        }
        Ok(())
    }

    pub fn commit_tree_gpu(&self, s: HipStream, d_path: *const i32, n_acc: usize) {
        if n_acc == 0 {
            return;
        }
        for l in &self.layers {
            if let Some(ref saved) = l.tree_gv_norm {
                unsafe {
                    ops_ext::rad_llm_ple_conv_commit(
                        s,
                        saved.ptr as *const f32,
                        d_path,
                        l.conv_state.ptr as *mut f32,
                        self.hc_dim as i32,
                        self.conv_hist as i32,
                        n_acc as i32,
                    );
                }
            }
        }
    }

    pub fn commit_tree_cpu(&mut self, acc_tokens: &[i32]) {
        let n_acc = acc_tokens.len();
        if n_acc == 0 {
            return;
        }
        let n_prev = self.prev_tokens.len();
        if n_acc >= n_prev {
            self.prev_tokens.copy_from_slice(&acc_tokens[n_acc - n_prev..n_acc]);
        } else {
            self.prev_tokens.rotate_left(n_acc);
            let keep = n_prev - n_acc;
            self.prev_tokens[keep..].copy_from_slice(acc_tokens);
        }
    }

    pub fn commit_tree(&mut self, s: HipStream, d_path: *const i32, acc_tokens: &[i32]) {
        self.commit_tree_gpu(s, d_path, acc_tokens.len());
        self.commit_tree_cpu(acc_tokens);
    }

    pub fn slot_bytes(&self) -> usize {
        self.layers.len() * self.conv_hist * self.hc_dim * 4
    }

    pub fn alloc_slot_state(&self) -> Result<(Vec<i32>, Vec<DevBuf>)> {
        let prev = vec![self.eos_token_id; self.ngram_size - 1];
        let st_bytes = self.conv_hist * self.hc_dim * 4;
        let zeros = vec![0u8; st_bytes];
        let mut convs = Vec::with_capacity(self.layers.len());
        for _ in &self.layers {
            let mut buf = dev_alloc(st_bytes)?;
            dev_copy_from(&mut buf, &zeros, None)?;
            convs.push(buf);
        }
        Ok((prev, convs))
    }

    pub fn swap_slot(&mut self, slot_prev: &mut Vec<i32>, slot_convs: &mut Vec<DevBuf>) {
        std::mem::swap(&mut self.prev_tokens, slot_prev);
        for (l, sc) in self.layers.iter_mut().zip(slot_convs.iter_mut()) {
            std::mem::swap(&mut l.conv_state, sc);
        }
    }

    pub fn save_host_state(&self) -> Result<(Vec<i32>, Vec<Vec<u8>>)> {
        let mut convs = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let mut buf = vec![0u8; l.conv_state.len];
            crate::weights::dev_copy_to_host(&l.conv_state, &mut buf)?;
            convs.push(buf);
        }
        Ok((self.prev_tokens.clone(), convs))
    }

    pub fn restore_host_state(&mut self, prev: &[i32], convs: &[Vec<u8>]) -> Result<()> {
        self.prev_tokens.clear();
        self.prev_tokens.extend_from_slice(prev);
        for (l, src) in self.layers.iter_mut().zip(convs.iter()) {
            dev_copy_from(&mut l.conv_state, src, None)?;
        }
        Ok(())
    }

    pub fn layer_slot_idx(&self, li: usize) -> Option<usize> {
        self.layers.iter().position(|l| l.layer_idx == li)
    }

    pub fn fill_multi_slot(&mut self, tok_idx: usize, tok: i32, prev: Option<&mut Vec<i32>>) {
        if self.use_raw_iq4nl {
            let need_raw = (tok_idx + 1) * self.raw_tok_bytes;
            if self.host_raw.len() < need_raw {
                self.host_raw.resize(need_raw, 0);
            }
        } else {
            let need = (tok_idx + 1) * self.ple_embed_dim;
            if self.host_emb.len() < need {
                self.host_emb.resize(need, 0.0);
            }
        }
        let n_prev = self.ngram_size - 1;
        let mut ctx = vec![self.eos_token_id; self.ngram_size];
        ctx[0] = tok;
        {
            let p_slice: &[i32] = match prev.as_deref() {
                Some(v) => v,
                None => &self.prev_tokens,
            };
            let mut cut = false;
            for shift in 1..self.ngram_size {
                let t = if cut || shift > n_prev { -1 } else { p_slice[n_prev - shift] };
                if t < 0 || t == self.eos_token_id {
                    cut = true;
                    ctx[shift] = self.eos_token_id;
                } else {
                    ctx[shift] = t;
                }
            }
        }
        self.fill_row_for_ctx(tok_idx, &ctx);
        let p_mut: &mut Vec<i32> = match prev {
            Some(v) => v,
            None => &mut self.prev_tokens,
        };
        if n_prev >= 1 {
            p_mut.rotate_left(1);
            p_mut[n_prev - 1] = tok;
        }
    }

    pub fn upload_multi_emb(&mut self, s: HipStream, b: usize) -> Result<()> {
        if self.use_raw_iq4nl {
            let need_raw = b * self.raw_tok_bytes;
            if let Some(ref mut d_raw) = self.d_ple_raw {
                dev_copy_from(d_raw, &self.host_raw[..need_raw], Some(s))?;
            }
            return Ok(());
        }
        let need = b * self.ple_embed_dim;
        let raw = unsafe { std::slice::from_raw_parts(self.host_emb.as_ptr() as *const u8, need * 4) };
        dev_copy_from(&mut self.d_ple_emb, raw, Some(s))?;
        Ok(())
    }

    pub fn apply_multi(
        &self,
        s: HipStream,
        li: usize,
        streams: &DevBuf,
        xq_ptr: *mut core::ffi::c_void,
        conv_ptrs: &[*mut f32],
        eps: f32,
    ) -> Result<()> {
        let layer = match self.layers.iter().find(|l| l.layer_idx == li) {
            Some(l) => l,
            None => return Ok(()),
        };
        let b = conv_ptrs.len();
        let can_pq = matches!(layer.key_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(layer.value_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if can_pq {
            self.quantize_ple_q8(s, xq_ptr, b);
            layer.key_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_val.ptr as *mut f32, b)?;
        } else {
            layer.key_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_val.ptr as *mut f32, b)?;
        }
        unsafe {
            ops_ext::rad_llm_hc_group_rmsnorm(
                s,
                self.d_key.ptr as *const f32,
                layer.norm_key.ptr as *const f32,
                self.d_key_norm.ptr as *mut f32,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
                eps,
            );
            ops_ext::rad_llm_hc_group_rmsnorm(
                s,
                streams.ptr as *const f32,
                layer.norm_query.ptr as *const f32,
                self.d_q_norm.ptr as *mut f32,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
                eps,
            );
            ops_ext::rad_llm_ple_gate_val(
                s,
                self.d_key_norm.ptr as *const f32,
                self.d_q_norm.ptr as *const f32,
                self.d_val.ptr as *const f32,
                self.d_gv.ptr as *mut f32,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
            );
            ops_ext::rad_llm_hc_group_rmsnorm(
                s,
                self.d_gv.ptr as *const f32,
                layer.norm_conv.ptr as *const f32,
                self.d_gv_norm.ptr as *mut f32,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
                eps,
            );
            for (u, &cst_ptr) in conv_ptrs.iter().enumerate() {
                let off = u * self.hc_dim;
                ops_ext::rad_llm_ple_conv_add(
                    s,
                    (self.d_gv.ptr as *const f32).add(off),
                    (self.d_gv_norm.ptr as *const f32).add(off),
                    layer.conv_w.ptr as *const f32,
                    cst_ptr,
                    (streams.ptr as *mut f32).add(off),
                    self.hc_dim as i32,
                    self.conv_kernel as i32,
                    self.conv_dilation as i32,
                    1,
                );
            }
        }
        Ok(())
    }

    pub fn fill_multi_chain_slot(&mut self, base_off: usize, chain: &[i32], prev: Option<&[i32]>) {
        if self.use_raw_iq4nl {
            let need_raw = (base_off + chain.len()) * self.raw_tok_bytes;
            if self.host_raw.len() < need_raw {
                self.host_raw.resize(need_raw, 0);
            }
        } else {
            let need = (base_off + chain.len()) * self.ple_embed_dim;
            if self.host_emb.len() < need {
                self.host_emb.resize(need, 0.0);
            }
        }
        let n_prev = self.ngram_size - 1;
        let mut ctx = vec![self.eos_token_id; self.ngram_size];
        for j in 0..chain.len() {
            ctx[0] = chain[j];
            let p_slice: &[i32] = match prev {
                Some(v) => v,
                None => &self.prev_tokens,
            };
            let mut cut = false;
            for shift in 1..self.ngram_size {
                let t = if cut {
                    -1
                } else if shift <= j {
                    chain[j - shift]
                } else {
                    let rem = shift - j;
                    if rem > n_prev { -1 } else { p_slice[n_prev - rem] }
                };
                if t < 0 || t == self.eos_token_id {
                    cut = true;
                    ctx[shift] = self.eos_token_id;
                } else {
                    ctx[shift] = t;
                }
            }
            self.fill_row_for_ctx(base_off + j, &ctx);
        }
    }

    pub fn apply_multi_chains(
        &self,
        s: HipStream,
        li: usize,
        streams: &DevBuf,
        xq_ptr: *mut core::ffi::c_void,
        conv_ptrs: &[*mut f32],
        offsets: &[usize],
        lengths: &[usize],
        d_parent: *const i32,
        b: usize,
        eps: f32,
    ) -> Result<()> {
        self.apply_multi_chains_dev(s, li, streams, xq_ptr, conv_ptrs, None, offsets, lengths, d_parent, b, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_multi_chains_dev(
        &self,
        s: HipStream,
        li: usize,
        streams: &DevBuf,
        xq_ptr: *mut core::ffi::c_void,
        conv_ptrs: &[*mut f32],
        d_conv_ptrs: Option<*const *const f32>,
        offsets: &[usize],
        lengths: &[usize],
        d_parent: *const i32,
        b: usize,
        eps: f32,
    ) -> Result<()> {
        self.apply_multi_chains_dev_ol(s, li, streams, xq_ptr, conv_ptrs, d_conv_ptrs, None, offsets, lengths, d_parent, b, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_multi_chains_dev_ol(
        &self,
        s: HipStream,
        li: usize,
        streams: &DevBuf,
        xq_ptr: *mut core::ffi::c_void,
        conv_ptrs: &[*mut f32],
        d_conv_ptrs: Option<*const *const f32>,
        d_offs_lens: Option<(*const i32, *const i32, usize)>,
        offsets: &[usize],
        lengths: &[usize],
        d_parent: *const i32,
        b: usize,
        eps: f32,
    ) -> Result<()> {
        let layer = match self.layers.iter().find(|l| l.layer_idx == li) {
            Some(l) => l,
            None => return Ok(()),
        };
        let gv_norm_dst = layer
            .tree_gv_norm
            .as_ref()
            .map(|buf| buf.ptr as *mut f32)
            .unwrap_or(self.d_gv_norm.ptr as *mut f32);
        let can_pq = matches!(layer.key_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(layer.value_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if can_pq {
            self.quantize_ple_q8(s, xq_ptr, b);
            layer.key_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_val.ptr as *mut f32, b)?;
        } else {
            layer.key_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_val.ptr as *mut f32, b)?;
        }
        unsafe {
            ops_ext::rad_llm_hc_group_rmsnorm(s, self.d_key.ptr as *const f32, layer.norm_key.ptr as *const f32, self.d_key_norm.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32, eps);
            ops_ext::rad_llm_hc_group_rmsnorm(s, streams.ptr as *const f32, layer.norm_query.ptr as *const f32, self.d_q_norm.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32, eps);
            ops_ext::rad_llm_ple_gate_val(s, self.d_key_norm.ptr as *const f32, self.d_q_norm.ptr as *const f32, self.d_val.ptr as *const f32, self.d_gv.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32);
            ops_ext::rad_llm_hc_group_rmsnorm(s, self.d_gv.ptr as *const f32, layer.norm_conv.ptr as *const f32, gv_norm_dst, self.n_embd as i32, self.hc_mult as i32, b as i32, eps);
            let nu = offsets.len();
            let mut batched = false;
            if nu >= 1 && nu <= 256 {
                let mut offs_i = vec![0i32; nu];
                let mut lens_i = vec![0i32; nu];
                let mut max_ku = 0i32;
                for u in 0..nu {
                    offs_i[u] = offsets[u] as i32;
                    lens_i[u] = lengths[u] as i32;
                    if lens_i[u] > max_ku { max_ku = lens_i[u]; }
                }
                let (c_arg, offs_arg, lens_arg, nu_arg, max_ku_arg) = match (d_conv_ptrs, d_offs_lens) {
                    (Some(dp), Some((d_off, d_len, cap_mk))) => (dp, d_off, d_len, -(1000 + nu as i32), cap_mk as i32),
                    (Some(dp), None) => (dp, offs_i.as_ptr(), lens_i.as_ptr(), -(nu as i32), max_ku),
                    (None, _) => (conv_ptrs.as_ptr() as *const *const f32, offs_i.as_ptr(), lens_i.as_ptr(), nu as i32, max_ku),
                };
                batched = ops_ext::rad_llm_ple_conv_add_tree_multi(
                    s,
                    self.d_gv.ptr as *const f32,
                    gv_norm_dst as *const f32,
                    layer.conv_w.ptr as *const f32,
                    c_arg,
                    offs_arg,
                    lens_arg,
                    d_parent,
                    streams.ptr as *mut f32,
                    self.hc_dim as i32,
                    self.conv_kernel as i32,
                    self.conv_dilation as i32,
                    nu_arg,
                    max_ku_arg,
                ) == 0;
            }
            if !batched {
                for u in 0..conv_ptrs.len() {
                    let off_e = offsets[u] * self.hc_dim;
                    ops_ext::rad_llm_ple_conv_add_tree(
                        s,
                        (self.d_gv.ptr as *const f32).add(off_e),
                        (gv_norm_dst as *const f32).add(off_e),
                        layer.conv_w.ptr as *const f32,
                        conv_ptrs[u] as *const f32,
                        d_parent,
                        (streams.ptr as *mut f32).add(off_e),
                        self.hc_dim as i32,
                        self.conv_kernel as i32,
                        self.conv_dilation as i32,
                        lengths[u] as i32,
                    );
                }
            }
        }
        Ok(())
    }

    pub fn commit_multi_chain_gpu(&self, s: HipStream, pidx: usize, d_path: *const i32, conv_ptr: *mut f32, off: usize, n_acc: usize) {
        if n_acc == 0 {
            return;
        }
        if let Some(ref saved) = self.layers[pidx].tree_gv_norm {
            unsafe {
                ops_ext::rad_llm_ple_conv_commit(
                    s,
                    (saved.ptr as *const f32).add(off * self.hc_dim),
                    d_path,
                    conv_ptr,
                    self.hc_dim as i32,
                    self.conv_hist as i32,
                    n_acc as i32,
                );
            }
        }
    }

    pub fn commit_multi_chains_gpu(&self, s: HipStream, pidx: usize, d_path: *const i32, conv_ptrs: &[*mut f32], offs: &[i32], accs: &[i32]) -> bool {
        if conv_ptrs.is_empty() || conv_ptrs.len() > 256 {
            return false;
        }
        if let Some(ref saved) = self.layers[pidx].tree_gv_norm {
            unsafe {
                ops_ext::rad_llm_ple_conv_commit_multi(
                    s, saved.ptr as *const f32, d_path,
                    conv_ptrs.as_ptr(), offs.as_ptr(), accs.as_ptr(),
                    self.hc_dim as i32, self.conv_hist as i32, conv_ptrs.len() as i32,
                ) == 0
            }
        } else {
            true
        }
    }

    pub fn commit_prev_slice(prev: &mut Vec<i32>, acc_tokens: &[i32]) {
        let n_acc = acc_tokens.len();
        if n_acc == 0 {
            return;
        }
        let n_prev = prev.len();
        if n_acc >= n_prev {
            prev.copy_from_slice(&acc_tokens[n_acc - n_prev..n_acc]);
        } else {
            prev.rotate_left(n_acc);
            let keep = n_prev - n_acc;
            prev[keep..].copy_from_slice(acc_tokens);
        }
    }

    pub fn apply_multi_prefill(
        &self,
        s: HipStream,
        li: usize,
        streams: &DevBuf,
        xq_ptr: *mut core::ffi::c_void,
        conv_ptrs: &[*mut f32],
        offsets: &[usize],
        lengths: &[usize],
        b: usize,
        eps: f32,
    ) -> Result<()> {
        let layer = match self.layers.iter().find(|l| l.layer_idx == li) {
            Some(l) => l,
            None => return Ok(()),
        };
        let can_pq = matches!(layer.key_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(layer.value_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if can_pq {
            self.quantize_ple_q8(s, xq_ptr, b);
            layer.key_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_val.ptr as *mut f32, b)?;
        } else {
            layer.key_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_val.ptr as *mut f32, b)?;
        }
        unsafe {
            ops_ext::rad_llm_hc_group_rmsnorm(s, self.d_key.ptr as *const f32, layer.norm_key.ptr as *const f32, self.d_key_norm.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32, eps);
            ops_ext::rad_llm_hc_group_rmsnorm(s, streams.ptr as *const f32, layer.norm_query.ptr as *const f32, self.d_q_norm.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32, eps);
            ops_ext::rad_llm_ple_gate_val(s, self.d_key_norm.ptr as *const f32, self.d_q_norm.ptr as *const f32, self.d_val.ptr as *const f32, self.d_gv.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32);
            ops_ext::rad_llm_hc_group_rmsnorm(s, self.d_gv.ptr as *const f32, layer.norm_conv.ptr as *const f32, self.d_gv_norm.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32, eps);
            for u in 0..conv_ptrs.len() {
                let off_e = offsets[u] * self.hc_dim;
                ops_ext::rad_llm_ple_conv_add(
                    s,
                    (self.d_gv.ptr as *const f32).add(off_e),
                    (self.d_gv_norm.ptr as *const f32).add(off_e),
                    layer.conv_w.ptr as *const f32,
                    conv_ptrs[u],
                    (streams.ptr as *mut f32).add(off_e),
                    self.hc_dim as i32,
                    self.conv_kernel as i32,
                    self.conv_dilation as i32,
                    lengths[u] as i32,
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_multi_mixed(
        &self,
        s: HipStream,
        li: usize,
        streams: &DevBuf,
        xq_ptr: *mut core::ffi::c_void,
        dec_conv_ptrs: &[*mut f32],
        dec_offsets: &[usize],
        dec_lengths: &[usize],
        b_dec: usize,
        d_parent: *const i32,
        pf_conv_ptrs: &[*mut f32],
        pf_offsets: &[usize],
        pf_lengths: &[usize],
        b: usize,
        eps: f32,
    ) -> Result<()> {
        let layer = match self.layers.iter().find(|l| l.layer_idx == li) {
            Some(l) => l,
            None => return Ok(()),
        };
        let can_pq = matches!(layer.key_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(layer.value_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if can_pq {
            self.quantize_ple_q8(s, xq_ptr, b);
            layer.key_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul_prequant(s, xq_ptr, self.d_ple_emb.ptr as *const f32, self.d_val.ptr as *mut f32, b)?;
        } else {
            layer.key_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_key.ptr as *mut f32, b)?;
            layer.value_proj.matmul(s, self.d_ple_emb.ptr as *const f32, xq_ptr, self.d_val.ptr as *mut f32, b)?;
        }
        unsafe {
            ops_ext::rad_llm_hc_group_rmsnorm(s, self.d_key.ptr as *const f32, layer.norm_key.ptr as *const f32, self.d_key_norm.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32, eps);
            ops_ext::rad_llm_hc_group_rmsnorm(s, streams.ptr as *const f32, layer.norm_query.ptr as *const f32, self.d_q_norm.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32, eps);
            ops_ext::rad_llm_ple_gate_val(s, self.d_key_norm.ptr as *const f32, self.d_q_norm.ptr as *const f32, self.d_val.ptr as *const f32, self.d_gv.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32);
            ops_ext::rad_llm_hc_group_rmsnorm(s, self.d_gv.ptr as *const f32, layer.norm_conv.ptr as *const f32, self.d_gv_norm.ptr as *mut f32, self.n_embd as i32, self.hc_mult as i32, b as i32, eps);
            if b_dec > 0 {
                if let Some(ref tbuf) = layer.tree_gv_norm {
                    rad_hip::hipMemcpyAsync(tbuf.ptr, self.d_gv_norm.ptr, b_dec * self.hc_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
                let nu = dec_offsets.len();
                let mut offs_i = vec![0i32; nu];
                let mut lens_i = vec![0i32; nu];
                let mut max_ku = 0i32;
                for u in 0..nu {
                    offs_i[u] = dec_offsets[u] as i32;
                    lens_i[u] = dec_lengths[u] as i32;
                    if lens_i[u] > max_ku { max_ku = lens_i[u]; }
                }
                let batched = nu >= 1 && nu <= 256 && ops_ext::rad_llm_ple_conv_add_tree_multi(
                    s,
                    self.d_gv.ptr as *const f32,
                    self.d_gv_norm.ptr as *const f32,
                    layer.conv_w.ptr as *const f32,
                    dec_conv_ptrs.as_ptr() as *const *const f32,
                    offs_i.as_ptr(),
                    lens_i.as_ptr(),
                    d_parent,
                    streams.ptr as *mut f32,
                    self.hc_dim as i32,
                    self.conv_kernel as i32,
                    self.conv_dilation as i32,
                    nu as i32,
                    max_ku,
                ) == 0;
                if !batched {
                    for u in 0..nu {
                        let off_e = dec_offsets[u] * self.hc_dim;
                        ops_ext::rad_llm_ple_conv_add_tree(
                            s,
                            (self.d_gv.ptr as *const f32).add(off_e),
                            (self.d_gv_norm.ptr as *const f32).add(off_e),
                            layer.conv_w.ptr as *const f32,
                            dec_conv_ptrs[u] as *const f32,
                            d_parent,
                            (streams.ptr as *mut f32).add(off_e),
                            self.hc_dim as i32,
                            self.conv_kernel as i32,
                            self.conv_dilation as i32,
                            dec_lengths[u] as i32,
                        );
                    }
                }
            }
            for u in 0..pf_conv_ptrs.len() {
                let off_e = pf_offsets[u] * self.hc_dim;
                ops_ext::rad_llm_ple_conv_add(
                    s,
                    (self.d_gv.ptr as *const f32).add(off_e),
                    (self.d_gv_norm.ptr as *const f32).add(off_e),
                    layer.conv_w.ptr as *const f32,
                    pf_conv_ptrs[u],
                    (streams.ptr as *mut f32).add(off_e),
                    self.hc_dim as i32,
                    self.conv_kernel as i32,
                    self.conv_dilation as i32,
                    pf_lengths[u] as i32,
                );
            }
        }
        Ok(())
    }
}
