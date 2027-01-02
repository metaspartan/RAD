use crate::arch::ops_ext;
use crate::ops;
use anyhow::{anyhow, Result};
use base64::Engine;
use image::imageops::FilterType;
use rad_gguf::GgufFile;
use rad_hip::{DevBuf, HipError, HipStream};
use std::path::Path;

fn he(e: HipError) -> anyhow::Error {
    anyhow!("hip error rc={e}")
}

fn load_raw(g: &GgufFile, name: &str) -> Result<DevBuf> {
    let bytes = g.tensor_bytes(name).ok_or_else(|| anyhow!("missing vision tensor {name}"))?;
    let mut b = DevBuf::new(bytes.len()).map_err(he)?;
    b.copy_from(bytes, None).map_err(he)?;
    Ok(b)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        let bits = sign | (((e + 127) as u32) << 23) | (m << 13);
        f32::from_bits(bits)
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7fffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (14 - exp);
        sign | ((m + 1) >> 1) as u16
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        let r = mant + 0x1000;
        if (r & 0x800000) != 0 {
            let e2 = exp + 1;
            if e2 >= 31 {
                sign | 0x7c00
            } else {
                sign | ((e2 as u16) << 10)
            }
        } else {
            sign | ((exp as u16) << 10) | ((r >> 13) as u16)
        }
    }
}

fn load_tensor_f32_host(g: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing vision tensor {name}"))?;
    let bytes = g.tensor_bytes(name).ok_or_else(|| anyhow!("missing vision tensor bytes {name}"))?;
    match t.ggml_type {
        0 => {
            let n = bytes.len() / 4;
            let mut out = vec![0.0f32; n];
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, n * 4);
            }
            Ok(out)
        }
        1 => {
            let n = bytes.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let h = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                out.push(f16_to_f32(h));
            }
            Ok(out)
        }
        30 => {
            let n = bytes.len() / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let b = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]) as u32;
                out.push(f32::from_bits(b << 16));
            }
            Ok(out)
        }
        other => {
            let n_elems: usize = t.dims.iter().map(|&d| d as usize).product();
            if n_elems == 0 {
                return Err(anyhow!("unsupported vision tensor type {other} for {name}"));
            }
            Ok(crate::weights::dequant::dequant_gguf_to_f32(other, bytes, n_elems))
        }
    }
}

fn load_f32_dev_opt(g: &GgufFile, name: &str) -> Result<Option<DevBuf>> {
    if g.tensors.contains_key(name) {
        Ok(Some(load_f32_dev(g, name)?))
    } else {
        Ok(None)
    }
}

fn upload_f32_slice(vals: &[f32]) -> Result<DevBuf> {
    let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    let mut b = DevBuf::new(raw.len().max(4)).map_err(he)?;
    b.copy_from(raw, None).map_err(he)?;
    Ok(b)
}

fn permute_rope2d_norm_rows(w: &[f32], n_head: usize, dh: usize, cols: usize) -> Vec<f32> {
    let half_d = dh / 2;
    let quarter_d = dh / 4;
    let mut out = vec![0.0f32; w.len()];
    for h in 0..n_head {
        let hbase = h * dh;
        for m in 0..quarter_d {
            let pairs = [
                (hbase + 2 * m, hbase + m),
                (hbase + 2 * m + 1, hbase + half_d + m),
                (hbase + half_d + 2 * m, hbase + quarter_d + m),
                (hbase + half_d + 2 * m + 1, hbase + half_d + quarter_d + m),
            ];
            for (src_r, dst_r) in pairs {
                out[dst_r * cols..(dst_r + 1) * cols].copy_from_slice(&w[src_r * cols..(src_r + 1) * cols]);
            }
        }
    }
    out
}

fn upload_f16_from_f32(vals: &[f32]) -> Result<DevBuf> {
    let mut raw = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    let mut b = DevBuf::new(raw.len().max(4)).map_err(he)?;
    b.copy_from(&raw, None).map_err(he)?;
    Ok(b)
}

fn load_f16_dev(g: &GgufFile, name: &str) -> Result<DevBuf> {
    let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing vision tensor {name}"))?;
    if t.ggml_type == 1 {
        load_raw(g, name)
    } else {
        let vals = load_tensor_f32_host(g, name)?;
        upload_f16_from_f32(&vals)
    }
}

fn load_f32_dev(g: &GgufFile, name: &str) -> Result<DevBuf> {
    let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing vision tensor {name}"))?;
    if t.ggml_type == 0 {
        load_raw(g, name)
    } else {
        let vals = load_tensor_f32_host(g, name)?;
        let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        let mut b = DevBuf::new(raw.len().max(4)).map_err(he)?;
        b.copy_from(raw, None).map_err(he)?;
        Ok(b)
    }
}

fn permute_rope2d_norm_row_bytes(w: &[u8], n_head: usize, dh: usize, row_bytes: usize) -> Vec<u8> {
    let half_d = dh / 2;
    let quarter_d = dh / 4;
    let mut out = vec![0u8; w.len()];
    for h in 0..n_head {
        let hbase = h * dh;
        for m in 0..quarter_d {
            let pairs = [
                (hbase + 2 * m, hbase + m),
                (hbase + 2 * m + 1, hbase + half_d + m),
                (hbase + half_d + 2 * m, hbase + quarter_d + m),
                (hbase + half_d + 2 * m + 1, hbase + half_d + quarter_d + m),
            ];
            for (src_r, dst_r) in pairs {
                out[dst_r * row_bytes..(dst_r + 1) * row_bytes]
                    .copy_from_slice(&w[src_r * row_bytes..(src_r + 1) * row_bytes]);
            }
        }
    }
    out
}

enum VitWeight {
    F16(DevBuf),
    Q8_0(DevBuf),
}

fn load_vit_weight(g: &GgufFile, name: &str, k_dim: usize) -> Result<VitWeight> {
    let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing vision tensor {name}"))?;
    if t.ggml_type == 8 && (k_dim & 31) == 0 {
        Ok(VitWeight::Q8_0(load_raw(g, name)?))
    } else {
        Ok(VitWeight::F16(load_f16_dev(g, name)?))
    }
}

fn load_vit_weight_permuted_rope2d(g: &GgufFile, name: &str, n_head: usize, dh: usize, cols: usize) -> Result<VitWeight> {
    let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing vision tensor {name}"))?;
    if t.ggml_type == 8 && (cols & 31) == 0 {
        let bytes = g.tensor_bytes(name).ok_or_else(|| anyhow!("missing vision tensor bytes {name}"))?;
        let row_bytes = (cols / 32) * 34;
        if bytes.len() == n_head * dh * row_bytes {
            let perm = permute_rope2d_norm_row_bytes(bytes, n_head, dh, row_bytes);
            let mut b = DevBuf::new(perm.len().max(4)).map_err(he)?;
            b.copy_from(&perm, None).map_err(he)?;
            return Ok(VitWeight::Q8_0(b));
        }
    }
    let wf = load_tensor_f32_host(g, name)?;
    let wp = permute_rope2d_norm_rows(&wf, n_head, dh, cols);
    Ok(VitWeight::F16(upload_f16_from_f32(&wp)?))
}

unsafe fn vit_gemm_bias(
    s: HipStream,
    w: &VitWeight,
    bias: *const f32,
    x: *const f32,
    xq: *mut core::ffi::c_void,
    y: *mut f32,
    n: i32,
    k: i32,
    b: i32,
) {
    match w {
        VitWeight::F16(buf) => {
            ops::rad_gemm_f16_bias(s, buf.ptr as *const u16, bias, x, y, n, k, b);
        }
        VitWeight::Q8_0(buf) => {
            let used_fp8 = b >= 64
                && ops_ext::rad_llm_gemm_q8_f32_try(s, buf.ptr as *const u8, x, y, n, k, b) == 0;
            if !used_fp8 {
                ops::rad_quantize_q8_1(s, x, xq, k, b);
                ops::rad_gemm_q8_0_sudot4(s, buf.ptr as *const u8, xq, y, n, k, b);
            }
            if !bias.is_null() {
                ops_ext::rad_llm_add_bias(s, y, bias, n, b);
            }
        }
    }
}

fn split_qkv_vit(g: &GgufFile, w_name: &str, b_name: &str, n_embd: usize) -> Result<(VitWeight, DevBuf, VitWeight, DevBuf, VitWeight, DevBuf)> {
    let w_t = g.tensors.get(w_name).ok_or_else(|| anyhow!("missing vision tensor {w_name}"))?;
    let w_bytes = g.tensor_bytes(w_name).ok_or_else(|| anyhow!("missing vision tensor bytes {w_name}"))?;
    let chunk_elems = n_embd * n_embd;
    let (wq, wk, wv) = if w_t.ggml_type == 8 && (n_embd & 31) == 0 {
        let cb = n_embd * (n_embd / 32) * 34;
        if w_bytes.len() < cb * 3 {
            return Err(anyhow!("vision qkv weight {w_name} too short"));
        }
        let mut q = DevBuf::new(cb).map_err(he)?;
        let mut k = DevBuf::new(cb).map_err(he)?;
        let mut v = DevBuf::new(cb).map_err(he)?;
        q.copy_from(&w_bytes[0..cb], None).map_err(he)?;
        k.copy_from(&w_bytes[cb..2 * cb], None).map_err(he)?;
        v.copy_from(&w_bytes[2 * cb..3 * cb], None).map_err(he)?;
        (VitWeight::Q8_0(q), VitWeight::Q8_0(k), VitWeight::Q8_0(v))
    } else if w_t.ggml_type == 1 {
        let cb = chunk_elems * 2;
        if w_bytes.len() < cb * 3 {
            return Err(anyhow!("vision qkv weight {w_name} too short"));
        }
        let mut q = DevBuf::new(cb).map_err(he)?;
        let mut k = DevBuf::new(cb).map_err(he)?;
        let mut v = DevBuf::new(cb).map_err(he)?;
        q.copy_from(&w_bytes[0..cb], None).map_err(he)?;
        k.copy_from(&w_bytes[cb..2 * cb], None).map_err(he)?;
        v.copy_from(&w_bytes[2 * cb..3 * cb], None).map_err(he)?;
        (VitWeight::F16(q), VitWeight::F16(k), VitWeight::F16(v))
    } else {
        let vals = load_tensor_f32_host(g, w_name)?;
        if vals.len() < chunk_elems * 3 {
            return Err(anyhow!("vision qkv weight {w_name} too short"));
        }
        (
            VitWeight::F16(upload_f16_from_f32(&vals[0..chunk_elems])?),
            VitWeight::F16(upload_f16_from_f32(&vals[chunk_elems..2 * chunk_elems])?),
            VitWeight::F16(upload_f16_from_f32(&vals[2 * chunk_elems..3 * chunk_elems])?),
        )
    };
    let b_vals = load_tensor_f32_host(g, b_name)?;
    if b_vals.len() < n_embd * 3 {
        return Err(anyhow!("vision qkv bias {b_name} too short"));
    }
    let mk_b = |sl: &[f32]| -> Result<DevBuf> {
        let raw = unsafe { std::slice::from_raw_parts(sl.as_ptr() as *const u8, sl.len() * 4) };
        let mut b = DevBuf::new(raw.len()).map_err(he)?;
        b.copy_from(raw, None).map_err(he)?;
        Ok(b)
    };
    Ok((
        wq,
        mk_b(&b_vals[0..n_embd])?,
        wk,
        mk_b(&b_vals[n_embd..2 * n_embd])?,
        wv,
        mk_b(&b_vals[2 * n_embd..3 * n_embd])?,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionKind {
    Inkling,
    Qwen3Vl,
    MuseGlimmer,
}

struct VitLayer {
    ln1_w: DevBuf,
    ln1_b: DevBuf,
    ln2_w: DevBuf,
    ln2_b: DevBuf,
    ls1_w: Option<DevBuf>,
    ls2_w: Option<DevBuf>,
    wq: VitWeight,
    bq: DevBuf,
    wk: VitWeight,
    bk: DevBuf,
    wv: VitWeight,
    bv: DevBuf,
    wo: VitWeight,
    bo: DevBuf,
    ffn_up_w: VitWeight,
    ffn_up_b: DevBuf,
    ffn_dn_w: VitWeight,
    ffn_dn_b: DevBuf,
}

struct VitScratch {
    patches_buf: DevBuf,
    dyn_pos_buf: DevBuf,
    cos_buf: DevBuf,
    sin_buf: DevBuf,
    fwd_idx_buf: DevBuf,
    cu_seq_buf: DevBuf,
    cu_seq_win_buf: DevBuf,
    x: DevBuf,
    h: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    attn_out: DevBuf,
    o_out: DevBuf,
    ff_mid: DevBuf,
    merged: DevBuf,
    proj_mid: DevBuf,
    proj_mid2: DevBuf,
    proj_out: DevBuf,
    xq_buf: DevBuf,
}

pub struct VisionEncoder {
    pub kind: VisionKind,
    pub image_size: usize,
    pub patch_size: usize,
    pub grid_size: usize,
    pub n_patches: usize,
    pub n_tokens: usize,
    pub out_tokens: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub dh: usize,
    pub n_layers: usize,
    pub proj_dim: usize,
    pub merge_size: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub sparse_factor: usize,
    pub swap_pos_wh: bool,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    class_embd: Option<DevBuf>,
    class_pos_embd: Option<DevBuf>,
    patch_embd: DevBuf,
    patch_bias: Option<DevBuf>,
    pos_embd: Option<DevBuf>,
    pos_embd_host: Vec<f32>,
    pos_grid_orig: usize,
    pre_ln_w: Option<DevBuf>,
    pre_ln_b: Option<DevBuf>,
    post_ln_w: Option<DevBuf>,
    post_ln_b: Option<DevBuf>,
    layers: Vec<VitLayer>,
    mm0: Option<VitWeight>,
    mm0_dim: usize,
    mm1: VitWeight,
    mm1_b: Option<DevBuf>,
    mm2: VitWeight,
    mm2_b: Option<DevBuf>,
    stream: HipStream,
    embed_cache: Vec<(u64, Vec<f32>, usize)>,
}

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

struct StreamSyncGuard(HipStream);

impl Drop for StreamSyncGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = rad_hip::hipStreamSynchronize(self.0);
            }
        }
    }
}

fn fold_temporal_patch_weight(raw: &[f32], n_embd: usize, patch_size: usize, c_first: bool) -> Vec<f32> {
    let p2 = patch_size * patch_size;
    let patch_dim = 3 * p2;
    if raw.len() != n_embd * patch_dim * 2 {
        return raw.to_vec();
    }
    let mut summed = vec![0.0f32; n_embd * patch_dim];
    for r in 0..n_embd {
        let srow = &raw[r * patch_dim * 2..(r + 1) * patch_dim * 2];
        let drow = &mut summed[r * patch_dim..(r + 1) * patch_dim];
        if c_first {
            for c in 0..3 {
                let t0 = (c * 2) * p2;
                let t1 = (c * 2 + 1) * p2;
                let db = c * p2;
                for j in 0..p2 {
                    drow[db + j] = srow[t0 + j] + srow[t1 + j];
                }
            }
        } else {
            for j in 0..patch_dim {
                drow[j] = srow[j] + srow[patch_dim + j];
            }
        }
    }
    summed
}

pub fn qwen3vl_grid_dims(
    orig_w: u32,
    orig_h: u32,
    patch_size: usize,
    merge_size: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize, usize, usize, usize, usize) {
    let ps = patch_size.max(1);
    let ms = merge_size.max(1);
    let factor = ps * ms;
    let max_px = max_pixels.max(factor * factor);
    let min_px = min_pixels.min(max_px);
    let (tw, th) = smart_resize_qwen3vl(orig_w, orig_h, factor, min_px, max_px);
    let nx = tw / ps;
    let ny = th / ps;
    let bx_n = nx / ms;
    let by_n = ny / ms;
    (tw, th, nx, ny, bx_n, by_n)
}

fn smart_resize_qwen3vl(orig_w: u32, orig_h: u32, factor: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let factor = factor.max(1);
    let max_px = max_pixels.max(factor * factor);
    let min_px = min_pixels.min(max_px);
    let w = (orig_w as f64).max(1.0);
    let h = (orig_h as f64).max(1.0);
    let f = factor as f64;
    let mut h_bar = ((h / f).round() as isize).max(1) as usize * factor;
    let mut w_bar = ((w / f).round() as isize).max(1) as usize * factor;
    if h_bar.saturating_mul(w_bar) > max_px {
        let beta = (h * w / (max_px as f64)).sqrt();
        h_bar = ((h / beta / f).floor() as isize).max(1) as usize * factor;
        w_bar = ((w / beta / f).floor() as isize).max(1) as usize * factor;
    } else if h_bar.saturating_mul(w_bar) < min_px {
        let beta = ((min_px as f64) / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as isize).max(1) as usize * factor;
        w_bar = ((w * beta / f).ceil() as isize).max(1) as usize * factor;
    }
    w_bar = w_bar.max(factor);
    h_bar = h_bar.max(factor);
    while w_bar.saturating_mul(h_bar) > max_px {
        if w_bar >= h_bar && w_bar > factor {
            w_bar -= factor;
        } else if h_bar > factor {
            h_bar -= factor;
        } else {
            break;
        }
    }
    (w_bar, h_bar)
}

impl Drop for VisionEncoder {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                let _ = rad_hip::hipStreamSynchronize(self.stream);
                let _ = rad_hip::hipStreamDestroy(self.stream);
            }
            self.stream = std::ptr::null_mut();
        }
    }
}

unsafe impl Send for VisionEncoder {}

impl VisionEncoder {
    pub fn load(path: &Path) -> Result<Self> {
        if crate::weights::radfile::is_rad_file(path) {
            return Self::load_rad(path);
        }
        let is_hf = path.is_dir()
            || path
                .extension()
                .and_then(|s| s.to_str())
                .map(|e| e.eq_ignore_ascii_case("safetensors"))
                .unwrap_or(false);
        if is_hf {
            return Self::load_hf(path);
        }
        let g = GgufFile::open(path)?;
        let proj_type = g
            .kv_str("clip.vision.projector_type")
            .or_else(|| g.kv_str("clip.projector_type"))
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_muse_glimmer = proj_type == "muse-glimmer-1.5"
            || proj_type == "muse-glimmer"
            || proj_type == "muse_glimmer_1_5"
            || proj_type == "muse_glimmer";
        let swap_pos_wh = proj_type == "muse-glimmer" || proj_type == "muse_glimmer";
        let is_qwen3vl = !is_muse_glimmer
            && (proj_type == "qwen3vl_merger"
                || (!g.tensors.contains_key("v.class_embd")
                    && g.tensors.contains_key("v.blk.0.attn_qkv.weight")
                    && g.tensors.contains_key("mm.0.weight")));

        let kind = if is_muse_glimmer {
            VisionKind::MuseGlimmer
        } else if is_qwen3vl {
            VisionKind::Qwen3Vl
        } else {
            VisionKind::Inkling
        };
        let image_size = g
            .kv_u64("clip.vision.image_size")
            .unwrap_or(if is_muse_glimmer { 896 } else if is_qwen3vl { 768 } else { 640 }) as usize;
        let patch_size = g
            .kv_u64("clip.vision.patch_size")
            .unwrap_or(if is_muse_glimmer { 14 } else if is_qwen3vl { 16 } else { 20 }) as usize;
        let n_embd = g
            .kv_u64("clip.vision.embedding_length")
            .unwrap_or(if is_muse_glimmer { 1536 } else if is_qwen3vl { 1152 } else { 1024 }) as usize;
        let n_ff = g
            .kv_u64("clip.vision.feed_forward_length")
            .unwrap_or(if is_muse_glimmer { 8960 } else if is_qwen3vl { 4304 } else { 4096 }) as usize;
        let n_layers = g
            .kv_u64("clip.vision.block_count")
            .unwrap_or(if is_muse_glimmer { 50 } else if is_qwen3vl { 27 } else { 23 }) as usize;
        let n_head = g.kv_u64("clip.vision.attention.head_count").unwrap_or(16) as usize;
        let proj_dim = g
            .kv_u64("clip.vision.projection_dim")
            .unwrap_or(if is_muse_glimmer { 6656 } else if is_qwen3vl { 2048 } else { 2304 }) as usize;
        let merge_size = g.kv_u64("clip.vision.spatial_merge_size").unwrap_or(2).max(1) as usize;
        let eps = g
            .kv_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(if is_qwen3vl { 1e-6 } else { 1e-5 });
        let rope_theta = g.kv_f32("clip.vision.rope.freq_base").unwrap_or(10000.0);
        let sparse_factor = g.kv_u64("clip.vision.muse_glimmer_sparse_factor").unwrap_or(4).max(1) as usize;
        if patch_size == 0 || n_head == 0 || n_embd == 0 || n_embd % n_head != 0 {
            return Err(anyhow!("invalid vision dimensions patch_size={patch_size} n_embd={n_embd} n_head={n_head}"));
        }
        let grid_size = image_size / patch_size;
        let n_patches = grid_size * grid_size;
        let n_tokens = if is_qwen3vl || is_muse_glimmer { n_patches } else { n_patches + 1 };
        let out_tokens = (grid_size / merge_size) * (grid_size / merge_size);
        let dh = n_embd / n_head;
        if (is_qwen3vl || is_muse_glimmer) && (dh < 4 || (dh % 4) != 0) {
            return Err(anyhow!("invalid vision head dim dh={dh} for 2d rope"));
        }

        let mean = g
            .kv_f32_arr("clip.vision.image_mean")
            .filter(|v| v.len() >= 3)
            .map(|v| [v[0], v[1], v[2]])
            .unwrap_or([0.5, 0.5, 0.5]);
        let std = g
            .kv_f32_arr("clip.vision.image_std")
            .filter(|v| v.len() >= 3)
            .map(|v| [v[0], v[1], v[2]])
            .unwrap_or([0.5, 0.5, 0.5]);

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = |s: &str| format!("v.blk.{i}.{s}");
            let (wq, bq, wk, bk, wv, bv) = if is_muse_glimmer {
                let bq_f = load_tensor_f32_host(&g, &p("attn_q.bias"))?;
                let bk_f = load_tensor_f32_host(&g, &p("attn_k.bias"))?;
                let bq_p = permute_rope2d_norm_rows(&bq_f, n_head, dh, 1);
                let bk_p = permute_rope2d_norm_rows(&bk_f, n_head, dh, 1);
                (
                    load_vit_weight_permuted_rope2d(&g, &p("attn_q.weight"), n_head, dh, n_embd)?,
                    upload_f32_slice(&bq_p)?,
                    load_vit_weight_permuted_rope2d(&g, &p("attn_k.weight"), n_head, dh, n_embd)?,
                    upload_f32_slice(&bk_p)?,
                    load_vit_weight(&g, &p("attn_v.weight"), n_embd)?,
                    load_f32_dev(&g, &p("attn_v.bias"))?,
                )
            } else if g.tensors.contains_key(&p("attn_qkv.weight")) {
                split_qkv_vit(&g, &p("attn_qkv.weight"), &p("attn_qkv.bias"), n_embd)?
            } else {
                (
                    load_vit_weight(&g, &p("attn_q.weight"), n_embd)?,
                    load_f32_dev(&g, &p("attn_q.bias"))?,
                    load_vit_weight(&g, &p("attn_k.weight"), n_embd)?,
                    load_f32_dev(&g, &p("attn_k.bias"))?,
                    load_vit_weight(&g, &p("attn_v.weight"), n_embd)?,
                    load_f32_dev(&g, &p("attn_v.bias"))?,
                )
            };
            layers.push(VitLayer {
                ln1_w: load_f32_dev(&g, &p("ln1.weight"))?,
                ln1_b: load_f32_dev(&g, &p("ln1.bias"))?,
                ln2_w: load_f32_dev(&g, &p("ln2.weight"))?,
                ln2_b: load_f32_dev(&g, &p("ln2.bias"))?,
                ls1_w: if is_qwen3vl || is_muse_glimmer { load_f32_dev_opt(&g, &p("ls1.weight"))? } else { Some(load_f32_dev(&g, &p("ls1.weight"))?) },
                ls2_w: if is_qwen3vl || is_muse_glimmer { load_f32_dev_opt(&g, &p("ls2.weight"))? } else { Some(load_f32_dev(&g, &p("ls2.weight"))?) },
                wq,
                bq,
                wk,
                bk,
                wv,
                bv,
                wo: load_vit_weight(&g, &p("attn_out.weight"), n_embd)?,
                bo: load_f32_dev(&g, &p("attn_out.bias"))?,
                ffn_up_w: load_vit_weight(&g, &p("ffn_up.weight"), n_embd)?,
                ffn_up_b: load_f32_dev(&g, &p("ffn_up.bias"))?,
                ffn_dn_w: load_vit_weight(&g, &p("ffn_down.weight"), n_ff)?,
                ffn_dn_b: load_f32_dev(&g, &p("ffn_down.bias"))?,
            });
        }

        let patch_embd = if (is_qwen3vl || is_muse_glimmer) && g.tensors.contains_key("v.patch_embd.weight.1") {
            let mut w0 = load_tensor_f32_host(&g, "v.patch_embd.weight")?;
            let w1 = load_tensor_f32_host(&g, "v.patch_embd.weight.1")?;
            if w0.len() != w1.len() {
                return Err(anyhow!("patch_embd.weight and patch_embd.weight.1 size mismatch"));
            }
            for (a, &b) in w0.iter_mut().zip(w1.iter()) {
                *a += b;
            }
            upload_f16_from_f32(&w0)?
        } else {
            load_f16_dev(&g, "v.patch_embd.weight")?
        };
        let patch_bias = load_f32_dev_opt(&g, "v.patch_embd.bias")?;

        let merged_dim_init = merge_size * merge_size * n_embd;
        let (class_embd, class_pos_embd, pos_embd, pos_embd_host, pos_grid_orig, pre_ln_w, pre_ln_b, post_ln_w, post_ln_b, mm0, mm0_dim, mm1, mm1_b, mm2, mm2_b) =
            if is_muse_glimmer {
                let pe_host = load_tensor_f32_host(&g, "v.position_embd.weight")?;
                let n_pos_orig = pe_host.len() / n_embd;
                let gs_orig = (n_pos_orig as f64).sqrt().round() as usize;
                if gs_orig == 0 || gs_orig * gs_orig != n_pos_orig {
                    return Err(anyhow!("non-square muse_glimmer position_embd rows={n_pos_orig}"));
                }
                let mm0_dim = g
                    .tensors
                    .get("mm.0.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .unwrap_or(4096) as usize;
                (
                    None,
                    None,
                    None,
                    pe_host,
                    gs_orig,
                    load_f32_dev_opt(&g, "v.pre_ln.weight")?,
                    load_f32_dev_opt(&g, "v.pre_ln.bias")?,
                    load_f32_dev_opt(&g, "v.post_ln.weight")?,
                    load_f32_dev_opt(&g, "v.post_ln.bias")?,
                    Some(load_vit_weight(&g, "mm.0.weight", merged_dim_init)?),
                    mm0_dim,
                    load_vit_weight(&g, "mm.1.weight", mm0_dim)?,
                    load_f32_dev_opt(&g, "mm.1.bias")?,
                    load_vit_weight(&g, "mm.2.weight", mm0_dim)?,
                    load_f32_dev_opt(&g, "mm.2.bias")?,
                )
            } else if is_qwen3vl {
                let pe_host = load_tensor_f32_host(&g, "v.position_embd.weight")?;
                let n_pos_orig = pe_host.len() / n_embd;
                let gs_orig = (n_pos_orig as f64).sqrt().round() as usize;
                if gs_orig == 0 || gs_orig * gs_orig != n_pos_orig {
                    return Err(anyhow!("non-square qwen3vl position_embd rows={n_pos_orig}"));
                }
                (
                    None,
                    None,
                    None,
                    pe_host,
                    gs_orig,
                    load_f32_dev_opt(&g, "v.pre_ln.weight")?,
                    load_f32_dev_opt(&g, "v.pre_ln.bias")?,
                    load_f32_dev_opt(&g, "v.post_ln.weight")?,
                    load_f32_dev_opt(&g, "v.post_ln.bias")?,
                    None,
                    0,
                    load_vit_weight(&g, "mm.0.weight", merged_dim_init)?,
                    Some(load_f32_dev(&g, "mm.0.bias")?),
                    load_vit_weight(&g, "mm.2.weight", merged_dim_init)?,
                    Some(load_f32_dev(&g, "mm.2.bias")?),
                )
            } else {
                (
                    Some(load_f32_dev(&g, "v.class_embd")?),
                    Some(load_f32_dev(&g, "v.class_position_embd.weight")?),
                    Some(load_f32_dev(&g, "v.position_embd.weight")?),
                    Vec::new(),
                    grid_size,
                    Some(load_f32_dev(&g, "v.pre_ln.weight")?),
                    Some(load_f32_dev(&g, "v.pre_ln.bias")?),
                    None,
                    None,
                    None,
                    0,
                    load_vit_weight(&g, "mm.1.weight", merged_dim_init)?,
                    None,
                    load_vit_weight(&g, "mm.2.weight", merged_dim_init)?,
                    None,
                )
            };

        extern "C" {
            fn hipStreamCreate(s: *mut HipStream) -> i32;
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe { hipStreamCreate(&mut stream) };

        Ok(Self {
            kind,
            image_size,
            patch_size,
            grid_size,
            n_patches,
            n_tokens,
            out_tokens,
            n_embd,
            n_ff,
            n_head,
            dh,
            n_layers,
            proj_dim,
            merge_size,
            eps,
            rope_theta,
            sparse_factor,
            swap_pos_wh,
            mean,
            std,
            class_embd,
            class_pos_embd,
            patch_embd,
            patch_bias,
            pos_embd,
            pos_embd_host,
            pos_grid_orig,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            layers,
            mm0,
            mm0_dim,
            mm1,
            mm1_b,
            mm2,
            mm2_b,
            stream,
            embed_cache: Vec::new(),
        })
    }

    pub fn load_rad(path: &Path) -> Result<Self> {
        let rad = crate::weights::radfile::RadFile::open(path)?;
        let vm = rad
            .vision_meta()
            .ok_or_else(|| anyhow!("no embedded vision tower in {}", path.display()))?;
        let is_muse_glimmer = vm.arch.to_ascii_lowercase().contains("muse")
            || rad.has_raw_tensor("v.mlp.fc1.weight");
        let kind = if is_muse_glimmer {
            VisionKind::MuseGlimmer
        } else {
            VisionKind::Qwen3Vl
        };
        let n_embd = vm.hidden_size;
        let n_ff = vm.intermediate_size;
        let n_layers = vm.n_layers;
        let n_head = vm.n_heads.max(1);
        if n_embd == 0 || n_embd % n_head != 0 {
            return Err(anyhow!("invalid rad vision dimensions n_embd={n_embd} n_head={n_head}"));
        }
        let dh = n_embd / n_head;
        if dh < 4 || (dh % 4) != 0 {
            return Err(anyhow!("invalid rad vision head dim dh={dh} for 2d rope"));
        }
        let patch_size = vm.patch_size.max(1);
        let merge_size = vm.spatial_merge_size.max(1);
        let image_size = vm.image_size.max(patch_size);
        let proj_dim = vm.out_hidden_size;
        let eps = rad
            .kv_f64("vision_config.layer_norm_eps")
            .or_else(|| rad.kv_f64("vision_config.rms_norm_eps"))
            .map(|v| v as f32)
            .unwrap_or(if is_muse_glimmer { 1e-5 } else { 1e-6 });
        let rope_theta = rad
            .kv_f64("vision_config.rope_parameters.rope_theta")
            .or_else(|| rad.kv_f64("vision_config.rope_theta"))
            .map(|v| v as f32)
            .unwrap_or(10000.0);
        let swap_pos_wh = !rad.kv_bool("vision_config.use_ij_pos_encoding").unwrap_or(true);
        let sparse_factor = rad
            .kv_str_list(&["vision_config.layer_types"])
            .iter()
            .position(|s| s.contains("full"))
            .map(|idx| idx + 1)
            .unwrap_or(4)
            .max(1);
        let load_rad_f32_dev = |name: &str| -> Result<DevBuf> {
            let v = rad.load_f32(name)?;
            upload_f32_slice(&v)
        };
        let load_rad_f32_dev_opt = |name: &str| -> Result<Option<DevBuf>> {
            if rad.has_raw_tensor(name) {
                Ok(Some(load_rad_f32_dev(name)?))
            } else {
                Ok(None)
            }
        };
        let upload_q8_or_f16 = |f: &[f32], rows: usize, cols: usize| -> Result<VitWeight> {
            if (cols & 31) == 0 && rows * cols == f.len() {
                let nblk = cols / 32;
                let mut q8 = vec![0u8; rows * nblk * 34];
                for r in 0..rows {
                    for b in 0..nblk {
                        let mut blk = [0.0f32; 32];
                        blk.copy_from_slice(&f[r * cols + b * 32..r * cols + (b + 1) * 32]);
                        let off = (r * nblk + b) * 34;
                        crate::weights::dequant::quantize_32_to_q8_0(&blk, &mut q8[off..off + 34]);
                    }
                }
                let mut b = DevBuf::new(q8.len().max(4)).map_err(he)?;
                b.copy_from(&q8, None).map_err(he)?;
                Ok(VitWeight::Q8_0(b))
            } else {
                Ok(VitWeight::F16(upload_f16_from_f32(f)?))
            }
        };
        let load_rad_vit_w = |name: &str, k_dim: usize| -> Result<VitWeight> {
            if (k_dim & 31) == 0 {
                let (q8, _, _) = rad.load_q8_0(name)?;
                let mut b = DevBuf::new(q8.len().max(4)).map_err(he)?;
                b.copy_from(&q8, None).map_err(he)?;
                Ok(VitWeight::Q8_0(b))
            } else {
                let f = rad.load_f32(name)?;
                Ok(VitWeight::F16(upload_f16_from_f32(&f)?))
            }
        };

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = |s: &str| format!("v.blk.{i}.{s}");
            let qkv_w = rad.load_f32(&p("qkv.weight"))?;
            let qkv_b = if rad.has_raw_tensor(&p("qkv.bias")) {
                rad.load_f32(&p("qkv.bias"))?
            } else {
                vec![0.0f32; 3 * n_embd]
            };
            let chunk_w = n_embd * n_embd;
            let (wq_raw, wk_raw, wv_raw) = (
                &qkv_w[0..chunk_w],
                &qkv_w[chunk_w..2 * chunk_w],
                &qkv_w[2 * chunk_w..3 * chunk_w],
            );
            let (bq_raw, bk_raw, bv_raw) = (
                &qkv_b[0..n_embd],
                &qkv_b[n_embd..2 * n_embd],
                &qkv_b[2 * n_embd..3 * n_embd],
            );
            let (wq, bq, wk, bk) = if is_muse_glimmer {
                let wqp = permute_rope2d_norm_rows(wq_raw, n_head, dh, n_embd);
                let wkp = permute_rope2d_norm_rows(wk_raw, n_head, dh, n_embd);
                let bqp = permute_rope2d_norm_rows(bq_raw, n_head, dh, 1);
                let bkp = permute_rope2d_norm_rows(bk_raw, n_head, dh, 1);
                (
                    upload_q8_or_f16(&wqp, n_embd, n_embd)?,
                    upload_f32_slice(&bqp)?,
                    upload_q8_or_f16(&wkp, n_embd, n_embd)?,
                    upload_f32_slice(&bkp)?,
                )
            } else {
                (
                    upload_q8_or_f16(wq_raw, n_embd, n_embd)?,
                    upload_f32_slice(bq_raw)?,
                    upload_q8_or_f16(wk_raw, n_embd, n_embd)?,
                    upload_f32_slice(bk_raw)?,
                )
            };
            let wv = upload_q8_or_f16(wv_raw, n_embd, n_embd)?;
            let bv = upload_f32_slice(bv_raw)?;
            let zeros_e = || upload_f32_slice(&vec![0.0f32; n_embd]);
            let zeros_ff = || upload_f32_slice(&vec![0.0f32; n_ff]);
            let bo = load_rad_f32_dev_opt(&p("proj.bias"))?.map(Ok).unwrap_or_else(zeros_e)?;
            let ffn_up_b = load_rad_f32_dev_opt(&p("fc1.bias"))?.map(Ok).unwrap_or_else(zeros_ff)?;
            let ffn_dn_b = load_rad_f32_dev_opt(&p("fc2.bias"))?.map(Ok).unwrap_or_else(zeros_e)?;
            layers.push(VitLayer {
                ln1_w: load_rad_f32_dev(&p("norm1.weight"))?,
                ln1_b: load_rad_f32_dev_opt(&p("norm1.bias"))?.map(Ok).unwrap_or_else(zeros_e)?,
                ln2_w: load_rad_f32_dev(&p("norm2.weight"))?,
                ln2_b: load_rad_f32_dev_opt(&p("norm2.bias"))?.map(Ok).unwrap_or_else(zeros_e)?,
                ls1_w: None,
                ls2_w: None,
                wq,
                bq,
                wk,
                bk,
                wv,
                bv,
                wo: load_rad_vit_w(&p("proj.weight"), n_embd)?,
                bo,
                ffn_up_w: load_rad_vit_w(&p("fc1.weight"), n_embd)?,
                ffn_up_b,
                ffn_dn_w: load_rad_vit_w(&p("fc2.weight"), n_ff)?,
                ffn_dn_b,
            });
        }

        let patch_raw = rad.load_f32("v.patch.weight")?;
        let patch_c_first = rad
            .entry("v.patch.weight")
            .map(|e| !(e.shape.len() == 5 && e.shape[1] == 2 && e.shape[2] == 3))
            .unwrap_or(true);
        let patch_f = fold_temporal_patch_weight(&patch_raw, n_embd, patch_size, patch_c_first);
        let patch_embd = upload_f16_from_f32(&patch_f)?;
        let patch_bias = load_rad_f32_dev_opt("v.patch.bias")?;
        let pos_embd_host = rad.load_f32("v.pos.weight")?;
        let n_pos_orig = pos_embd_host.len() / n_embd.max(1);
        let pos_grid_orig = (n_pos_orig as f64).sqrt().round() as usize;
        if pos_grid_orig == 0 || pos_grid_orig * pos_grid_orig != n_pos_orig {
            return Err(anyhow!("non-square rad vision position_embd rows={n_pos_orig}"));
        }
        let grid_size = image_size / patch_size;
        let n_patches = grid_size * grid_size;
        let n_tokens = n_patches;
        let out_tokens = (grid_size / merge_size) * (grid_size / merge_size);
        let merged_dim = merge_size * merge_size * n_embd;

        let (pre_ln_w, pre_ln_b, post_ln_w, post_ln_b, mm0, mm0_dim, mm1, mm1_b, mm2, mm2_b) =
            if is_muse_glimmer {
                let mm0_shape = rad
                    .entry("v.mlp.fc1.weight")
                    .map(|e| e.shape[0] as usize)
                    .unwrap_or(4096);
                (
                    load_rad_f32_dev_opt("v.lnpre.weight")?,
                    load_rad_f32_dev_opt("v.lnpre.bias")?,
                    load_rad_f32_dev_opt("v.lnpost.weight")?,
                    load_rad_f32_dev_opt("v.lnpost.bias")?,
                    Some(load_rad_vit_w("v.mlp.fc1.weight", merged_dim)?),
                    mm0_shape,
                    load_rad_vit_w("v.mlp.fc2.weight", mm0_shape)?,
                    load_rad_f32_dev_opt("v.mlp.fc2.bias")?,
                    load_rad_vit_w("v.proj.weight", mm0_shape)?,
                    load_rad_f32_dev_opt("v.proj.bias")?,
                )
            } else {
                (
                    None,
                    None,
                    load_rad_f32_dev_opt("v.merger.norm.weight")?,
                    load_rad_f32_dev_opt("v.merger.norm.bias")?,
                    None,
                    0,
                    load_rad_vit_w("v.merger.fc1.weight", merged_dim)?,
                    load_rad_f32_dev_opt("v.merger.fc1.bias")?,
                    load_rad_vit_w("v.merger.fc2.weight", merged_dim)?,
                    load_rad_f32_dev_opt("v.merger.fc2.bias")?,
                )
            };

        extern "C" {
            fn hipStreamCreate(s: *mut HipStream) -> i32;
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe { hipStreamCreate(&mut stream) };

        Ok(Self {
            kind,
            image_size,
            patch_size,
            grid_size,
            n_patches,
            n_tokens,
            out_tokens,
            n_embd,
            n_ff,
            n_head,
            dh,
            n_layers,
            proj_dim,
            merge_size,
            eps,
            rope_theta,
            sparse_factor,
            swap_pos_wh,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            class_embd: None,
            class_pos_embd: None,
            patch_embd,
            patch_bias,
            pos_embd: None,
            pos_embd_host,
            pos_grid_orig,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            layers,
            mm0,
            mm0_dim,
            mm1,
            mm1_b,
            mm2,
            mm2_b,
            stream,
            embed_cache: Vec::new(),
        })
    }

    pub fn load_hf(path: &Path) -> Result<Self> {
        let src = crate::weights::WeightSource::open_filtered(path, Some("vision"))?;
        let base_dir = src.base_dir();
        let cfg_path = base_dir.join("config.json");
        let cfg_val: serde_json::Value = if cfg_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&cfg_path)?).unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::Value::Null
        };
        let proc_path = base_dir.join("processor_config.json");
        let proc_val: serde_json::Value = if proc_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&proc_path)?).unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::Value::Null
        };
        let vc = cfg_val.get("vision_config").unwrap_or(&cfg_val);
        let tc = cfg_val.get("text_config").unwrap_or(&cfg_val);
        let vp = if src.has_tensor("model.vision_tower.layers.0.norm1.weight") {
            "model.vision_tower."
        } else if src.has_tensor("vision_tower.layers.0.norm1.weight") {
            "vision_tower."
        } else {
            return Err(anyhow!("unsupported safetensors vision layout in {}", path.display()));
        };
        let ap = if src.has_tensor("model.vision_adapter.fc1.weight") {
            "model.vision_adapter."
        } else {
            "vision_adapter."
        };
        let pp = if src.has_tensor("model.vision_projection.weight") {
            "model.vision_projection"
        } else {
            "vision_projection"
        };

        let patch_size = vc.get("patch_size").and_then(|v| v.as_u64()).unwrap_or(14).max(1) as usize;
        let n_embd = vc.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(1536) as usize;
        let n_ff = vc.get("intermediate_size").and_then(|v| v.as_u64()).unwrap_or(8960) as usize;
        let n_layers = vc.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
        let n_head = vc.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(16).max(1) as usize;
        let merge_size = vc.get("merge_size").and_then(|v| v.as_u64()).unwrap_or(2).max(1) as usize;
        if n_embd == 0 || n_embd % n_head != 0 || (n_embd / n_head) < 4 || ((n_embd / n_head) % 4) != 0 {
            return Err(anyhow!("invalid hf vision dimensions n_embd={n_embd} n_head={n_head}"));
        }
        let eps = vc.get("layer_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32;
        let rope_theta = vc
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| vc.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32;
        let swap_pos_wh = !vc.get("use_ij_pos_encoding").and_then(|v| v.as_bool()).unwrap_or(true);
        let sparse_factor = vc
            .get("layer_types")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                arr.iter()
                    .position(|e| e.as_str().map(|s| s.contains("full")).unwrap_or(false))
                    .map(|idx| idx + 1)
            })
            .unwrap_or(4)
            .max(1);
        let proj_dim = src
            .tensor_shape(&format!("{pp}.weight"))
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or_else(|| tc.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(6656) as usize);
        let mm0_dim = src
            .tensor_shape(&format!("{ap}fc1.weight"))
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or_else(|| cfg_val.get("projector_hidden_size").and_then(|v| v.as_u64()).unwrap_or(4096) as usize);

        let pe_host = src.load_f32(&format!("{vp}patch_embedder.position_embedding_table.weight"))?;
        let n_pos_orig = pe_host.len() / n_embd.max(1);
        let pos_grid_orig = (n_pos_orig as f64).sqrt().round() as usize;
        if pos_grid_orig * pos_grid_orig != n_pos_orig || pos_grid_orig == 0 {
            return Err(anyhow!("non-square hf muse_glimmer position_embd rows={n_pos_orig}"));
        }
        let image_size = (pos_grid_orig * 2 * patch_size).max(896);
        let grid_size = image_size / patch_size;
        let n_patches = grid_size * grid_size;
        let n_tokens = n_patches;
        let out_tokens = (grid_size / merge_size) * (grid_size / merge_size);
        let dh = n_embd / n_head.max(1);

        let ip = proc_val.get("image_processor").unwrap_or(&proc_val);
        let read_rgb = |key: &str| -> [f32; 3] {
            ip.get(key)
                .and_then(|v| v.as_array())
                .filter(|a| a.len() >= 3)
                .map(|a| [
                    a[0].as_f64().unwrap_or(0.5) as f32,
                    a[1].as_f64().unwrap_or(0.5) as f32,
                    a[2].as_f64().unwrap_or(0.5) as f32,
                ])
                .unwrap_or([0.5, 0.5, 0.5])
        };
        let mean = read_rgb("image_mean");
        let std = read_rgb("image_std");

        let load_vit_src = |name: &str| -> Result<VitWeight> {
            let vals = src.load_f32(name)?;
            Ok(VitWeight::F16(upload_f16_from_f32(&vals)?))
        };
        let load_f32_src_opt = |name: &str| -> Result<Option<DevBuf>> {
            if src.has_tensor(name) {
                Ok(Some(src.load_f32_dev(name)?))
            } else {
                Ok(None)
            }
        };
        let load_f32_src_or_zero = |name: &str, len: usize| -> Result<DevBuf> {
            if src.has_tensor(name) {
                src.load_f32_dev(name)
            } else {
                upload_f32_slice(&vec![0.0f32; len])
            }
        };

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = |s: &str| format!("{vp}layers.{i}.{s}");
            let wo_w_name = if src.has_tensor(&p("attn.proj.weight")) {
                p("attn.proj.weight")
            } else {
                p("attn.o_proj.weight")
            };
            let wo_b_name = if src.has_tensor(&p("attn.proj.bias")) {
                p("attn.proj.bias")
            } else {
                p("attn.o_proj.bias")
            };
            layers.push(VitLayer {
                ln1_w: src.load_f32_dev(&p("norm1.weight"))?,
                ln1_b: load_f32_src_or_zero(&p("norm1.bias"), n_embd)?,
                ln2_w: src.load_f32_dev(&p("norm2.weight"))?,
                ln2_b: load_f32_src_or_zero(&p("norm2.bias"), n_embd)?,
                ls1_w: load_f32_src_opt(&p("ls1.gamma"))?,
                ls2_w: load_f32_src_opt(&p("ls2.gamma"))?,
                wq: load_vit_src(&p("attn.q_proj.weight"))?,
                bq: load_f32_src_or_zero(&p("attn.q_proj.bias"), n_embd)?,
                wk: load_vit_src(&p("attn.k_proj.weight"))?,
                bk: load_f32_src_or_zero(&p("attn.k_proj.bias"), n_embd)?,
                wv: load_vit_src(&p("attn.v_proj.weight"))?,
                bv: load_f32_src_or_zero(&p("attn.v_proj.bias"), n_embd)?,
                wo: load_vit_src(&wo_w_name)?,
                bo: load_f32_src_or_zero(&wo_b_name, n_embd)?,
                ffn_up_w: load_vit_src(&p("mlp.fc1.weight"))?,
                ffn_up_b: load_f32_src_or_zero(&p("mlp.fc1.bias"), n_ff)?,
                ffn_dn_w: load_vit_src(&p("mlp.fc2.weight"))?,
                ffn_dn_b: load_f32_src_or_zero(&p("mlp.fc2.bias"), n_embd)?,
            });
        }

        let pw_name = format!("{vp}patch_embedder.patch_embedding.weight");
        let pw_raw = src.load_f32(&pw_name)?;
        let pw_c_first = src
            .tensor_shape(&pw_name)
            .ok()
            .map(|sh| !(sh.len() == 5 && sh[1] == 2 && sh[2] == 3))
            .unwrap_or(true);
        let pw_folded = fold_temporal_patch_weight(&pw_raw, n_embd, patch_size, pw_c_first);
        let patch_embd = upload_f16_from_f32(&pw_folded)?;
        let patch_bias = load_f32_src_opt(&format!("{vp}patch_embedder.patch_embedding.bias"))?;
        let pre_ln_w = load_f32_src_opt(&format!("{vp}ln_pre.weight"))?;
        let pre_ln_b = load_f32_src_opt(&format!("{vp}ln_pre.bias"))?;
        let post_ln_w = load_f32_src_opt(&format!("{vp}ln_post.weight"))?;
        let post_ln_b = load_f32_src_opt(&format!("{vp}ln_post.bias"))?;
        let mm0 = Some(load_vit_src(&format!("{ap}fc1.weight"))?);
        let mm1 = load_vit_src(&format!("{ap}fc2.weight"))?;
        let mm1_b = load_f32_src_opt(&format!("{ap}fc2.bias"))?;
        let mm2 = load_vit_src(&format!("{pp}.weight"))?;
        let mm2_b = load_f32_src_opt(&format!("{pp}.bias"))?;

        extern "C" {
            fn hipStreamCreate(s: *mut HipStream) -> i32;
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe { hipStreamCreate(&mut stream) };

        Ok(Self {
            kind: VisionKind::MuseGlimmer,
            image_size,
            patch_size,
            grid_size,
            n_patches,
            n_tokens,
            out_tokens,
            n_embd,
            n_ff,
            n_head,
            dh,
            n_layers,
            proj_dim,
            merge_size,
            eps,
            rope_theta,
            sparse_factor,
            swap_pos_wh,
            mean,
            std,
            class_embd: None,
            class_pos_embd: None,
            patch_embd,
            patch_bias,
            pos_embd: None,
            pos_embd_host: pe_host,
            pos_grid_orig,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            layers,
            mm0,
            mm0_dim,
            mm1,
            mm1_b,
            mm2,
            mm2_b,
            stream,
            embed_cache: Vec::new(),
        })
    }

    fn alloc_scratch(&self, need_tokens: usize, cu_win_len: usize) -> Result<VitScratch> {
        let cap = need_tokens.max(1);
        let patch_dim = 3 * self.patch_size * self.patch_size;
        let merged_dim = self.merge_size * self.merge_size * self.n_embd;
        let mid_dim = merged_dim.max(self.mm0_dim);
        let cap_out = (cap / (self.merge_size * self.merge_size)).max(self.out_tokens).max(1);
        let max_k = self.n_embd.max(self.n_ff).max(merged_dim).max(self.mm0_dim);
        let xq_bytes = cap * ((max_k + 31) / 32) * 40;
        Ok(VitScratch {
            patches_buf: DevBuf::new(cap * patch_dim * 4).map_err(he)?,
            dyn_pos_buf: DevBuf::new(cap * self.n_embd * 4).map_err(he)?,
            cos_buf: DevBuf::new(cap * self.dh * 4).map_err(he)?,
            sin_buf: DevBuf::new(cap * self.dh * 4).map_err(he)?,
            fwd_idx_buf: DevBuf::new(cap * 4).map_err(he)?,
            cu_seq_buf: DevBuf::new(16).map_err(he)?,
            cu_seq_win_buf: DevBuf::new(cu_win_len.max(4) * 4).map_err(he)?,
            x: DevBuf::new(cap * self.n_embd * 4).map_err(he)?,
            h: DevBuf::new(cap * self.n_embd * 4).map_err(he)?,
            q: DevBuf::new(cap * self.n_embd * 4).map_err(he)?,
            k: DevBuf::new(cap * self.n_embd * 4).map_err(he)?,
            v: DevBuf::new(cap * self.n_embd * 4).map_err(he)?,
            attn_out: DevBuf::new(cap * self.n_embd * 4).map_err(he)?,
            o_out: DevBuf::new(cap * self.n_embd * 4).map_err(he)?,
            ff_mid: DevBuf::new(cap * self.n_ff * 4).map_err(he)?,
            merged: DevBuf::new(cap_out * merged_dim * 4).map_err(he)?,
            proj_mid: DevBuf::new(cap_out * mid_dim * 4).map_err(he)?,
            proj_mid2: DevBuf::new(cap_out * mid_dim * 4).map_err(he)?,
            proj_out: DevBuf::new(cap_out * self.proj_dim * 4).map_err(he)?,
            xq_buf: DevBuf::new(xq_bytes.max(64)).map_err(he)?,
        })
    }

    pub fn hash_data_url(url: &str) -> u64 {
        fnv1a64(url.as_bytes())
    }

    pub fn encode_image_path(&mut self, path: &Path) -> Result<Vec<f32>> {
        let (v, _) = self.encode_image_path_dynamic(path)?;
        Ok(v)
    }

    pub fn encode_image_path_dynamic(&mut self, path: &Path) -> Result<(Vec<f32>, usize)> {
        let bytes = std::fs::read(path)?;
        self.encode_image_bytes_dynamic(&bytes)
    }

    pub fn encode_data_url(&mut self, url: &str) -> Result<Vec<f32>> {
        let (v, _) = self.encode_data_url_dynamic(url)?;
        Ok(v)
    }

    pub fn encode_data_url_dynamic(&mut self, url: &str) -> Result<(Vec<f32>, usize)> {
        let key = Self::hash_data_url(url);
        if let Some(pos) = self.embed_cache.iter().position(|(k, _, _)| *k == key) {
            let entry = self.embed_cache.remove(pos);
            let out = (entry.1.clone(), entry.2);
            self.embed_cache.push(entry);
            return Ok(out);
        }
        let out = if let Some((_, b64)) = url.split_once("base64,") {
            let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim())?;
            self.encode_image_bytes_dynamic(&bytes)?
        } else {
            let p = Path::new(url.strip_prefix("file://").unwrap_or(url));
            if p.exists() {
                self.encode_image_path_dynamic(p)?
            } else {
                return Err(anyhow!("unsupported image url (provide local path or data:image/...;base64,...)"));
            }
        };
        if self.embed_cache.len() >= 16 {
            self.embed_cache.remove(0);
        }
        self.embed_cache.push((key, out.0.clone(), out.1));
        Ok(out)
    }

    pub fn encode_image_bytes(&mut self, bytes: &[u8]) -> Result<Vec<f32>> {
        let (v, _) = self.encode_image_bytes_dynamic(bytes)?;
        Ok(v)
    }

    pub fn encode_image_bytes_dynamic(&mut self, bytes: &[u8]) -> Result<(Vec<f32>, usize)> {
        let key = fnv1a64(bytes);
        if let Some(pos) = self.embed_cache.iter().position(|(k, _, _)| *k == key) {
            let entry = self.embed_cache.remove(pos);
            let out = (entry.1.clone(), entry.2);
            self.embed_cache.push(entry);
            return Ok(out);
        }
        let out = match self.kind {
            VisionKind::Inkling => {
                let v = self.encode_inkling_bytes(bytes)?;
                let n = self.out_tokens;
                (v, n)
            }
            VisionKind::Qwen3Vl => self.encode_qwen3vl_bytes(bytes)?,
            VisionKind::MuseGlimmer => self.encode_muse_glimmer_bytes(bytes)?,
        };
        if self.embed_cache.len() >= 16 {
            self.embed_cache.remove(0);
        }
        self.embed_cache.push((key, out.0.clone(), out.1));
        Ok(out)
    }

    fn make_norm_lut(&self) -> [[f32; 256]; 3] {
        let mut lut = [[0.0f32; 256]; 3];
        for c in 0..3 {
            let inv = 1.0 / (255.0 * self.std[c]);
            let off = -self.mean[c] / self.std[c];
            for v in 0..256 {
                lut[c][v] = (v as f32) * inv + off;
            }
        }
        lut
    }

    fn encode_inkling_bytes(&mut self, bytes: &[u8]) -> Result<Vec<f32>> {
        let decoded = image::load_from_memory(bytes)?;
        let img = if decoded.width() == self.image_size as u32 && decoded.height() == self.image_size as u32 {
            decoded.to_rgb8()
        } else {
            decoded
                .resize_exact(self.image_size as u32, self.image_size as u32, FilterType::Triangle)
                .to_rgb8()
        };
        let raw = img.as_raw();
        let ps = self.patch_size;
        let gs = self.grid_size;
        let patch_dim = 3 * ps * ps;
        let lut = self.make_norm_lut();
        let mut patches = vec![0.0f32; self.n_patches * patch_dim];
        let isz = self.image_size;
        for py in 0..gs {
            for px in 0..gs {
                let p_idx = py * gs + px;
                let base = p_idx * patch_dim;
                for c in 0..3 {
                    let lc = &lut[c];
                    let cbase = base + c * ps * ps;
                    for dy in 0..ps {
                        let yrow = (py * ps + dy) * isz + px * ps;
                        let drow = cbase + dy * ps;
                        for dx in 0..ps {
                            patches[drow + dx] = lc[raw[(yrow + dx) * 3 + c] as usize];
                        }
                    }
                }
            }
        }
        self.encode_inkling_patches(&patches)
    }

    fn encode_inkling_patches(&mut self, patches: &[f32]) -> Result<Vec<f32>> {
        let mut sc = self.alloc_scratch(self.n_tokens, 4)?;
        let _sync_guard = StreamSyncGuard(self.stream);
        let e = self.n_embd as i32;
        let nt = self.n_tokens as i32;
        let np = self.n_patches as i32;
        let patch_dim = (3 * self.patch_size * self.patch_size) as i32;
        let merged_dim = (self.merge_size * self.merge_size * self.n_embd) as i32;
        let pbytes = unsafe { std::slice::from_raw_parts(patches.as_ptr() as *const u8, patches.len() * 4) };
        sc.patches_buf.copy_from(pbytes, Some(self.stream)).map_err(he)?;

        let class_embd = self.class_embd.as_ref().ok_or_else(|| anyhow!("missing class_embd"))?;
        let class_pos_embd = self.class_pos_embd.as_ref().ok_or_else(|| anyhow!("missing class_pos_embd"))?;
        let pos_embd = self.pos_embd.as_ref().ok_or_else(|| anyhow!("missing pos_embd"))?;
        let pre_ln_w = self.pre_ln_w.as_ref().ok_or_else(|| anyhow!("missing pre_ln_w"))?;
        let pre_ln_b = self.pre_ln_b.as_ref().ok_or_else(|| anyhow!("missing pre_ln_b"))?;

        unsafe {
            ops::rad_vec_add(self.stream, class_embd.ptr as *const f32, class_pos_embd.ptr as *const f32, sc.x.ptr as *mut f32, e);
            let x_patches = (sc.x.ptr as *mut f32).add(self.n_embd);
            ops::rad_gemm_f16_bias(self.stream, self.patch_embd.ptr as *const u16, std::ptr::null(), sc.patches_buf.ptr as *const f32, x_patches, e, patch_dim, np);
            ops::rad_vec_add(self.stream, x_patches as *const f32, pos_embd.ptr as *const f32, x_patches, np * e);
            ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, pre_ln_w.ptr as *const f32, pre_ln_b.ptr as *const f32, sc.x.ptr as *mut f32, e, nt, self.eps);

            for l in &self.layers {
                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, l.ln1_w.ptr as *const f32, l.ln1_b.ptr as *const f32, sc.h.ptr as *mut f32, e, nt, self.eps);
                vit_gemm_bias(self.stream, &l.wq, l.bq.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.q.ptr as *mut f32, e, e, nt);
                vit_gemm_bias(self.stream, &l.wk, l.bk.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.k.ptr as *mut f32, e, e, nt);
                vit_gemm_bias(self.stream, &l.wv, l.bv.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.v.ptr as *mut f32, e, e, nt);
                ops::rad_vit_attn_f32(self.stream, sc.q.ptr as *const f32, sc.k.ptr as *const f32, sc.v.ptr as *const f32, sc.attn_out.ptr as *mut f32, nt, self.n_head as i32, self.dh as i32);
                vit_gemm_bias(self.stream, &l.wo, l.bo.ptr as *const f32, sc.attn_out.ptr as *const f32, sc.xq_buf.ptr, sc.o_out.ptr as *mut f32, e, e, nt);
                if let Some(ref ls1) = l.ls1_w {
                    ops::rad_ls_res_add_f32(self.stream, sc.x.ptr as *mut f32, sc.o_out.ptr as *const f32, ls1.ptr as *const f32, e, nt);
                } else {
                    ops::rad_vec_add(self.stream, sc.x.ptr as *const f32, sc.o_out.ptr as *const f32, sc.x.ptr as *mut f32, nt * e);
                }

                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, l.ln2_w.ptr as *const f32, l.ln2_b.ptr as *const f32, sc.h.ptr as *mut f32, e, nt, self.eps);
                #[cfg(target_os = "macos")]
                let used_ane_mlp = match (&l.ffn_up_w, &l.ffn_dn_w) {
                    (VitWeight::F16(up_b), VitWeight::F16(dn_b)) => ops::rad_ane_vit_mlp_f16(
                        self.stream,
                        up_b.ptr as *const u16,
                        l.ffn_up_b.ptr as *const f32,
                        dn_b.ptr as *const u16,
                        l.ffn_dn_b.ptr as *const f32,
                        sc.h.ptr as *const f32,
                        sc.o_out.ptr as *mut f32,
                        e,
                        self.n_ff as i32,
                        nt,
                    ) != 0,
                    _ => false,
                };
                #[cfg(not(target_os = "macos"))]
                let used_ane_mlp = false;
                if !used_ane_mlp {
                    vit_gemm_bias(self.stream, &l.ffn_up_w, l.ffn_up_b.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.ff_mid.ptr as *mut f32, self.n_ff as i32, e, nt);
                    ops::rad_gelu_f32(self.stream, sc.ff_mid.ptr as *mut f32, self.n_tokens * self.n_ff);
                    vit_gemm_bias(self.stream, &l.ffn_dn_w, l.ffn_dn_b.ptr as *const f32, sc.ff_mid.ptr as *const f32, sc.xq_buf.ptr, sc.o_out.ptr as *mut f32, e, self.n_ff as i32, nt);
                }
                if let Some(ref ls2) = l.ls2_w {
                    ops::rad_ls_res_add_f32(self.stream, sc.x.ptr as *mut f32, sc.o_out.ptr as *const f32, ls2.ptr as *const f32, e, nt);
                } else {
                    ops::rad_vec_add(self.stream, sc.x.ptr as *const f32, sc.o_out.ptr as *const f32, sc.x.ptr as *mut f32, nt * e);
                }
            }

            ops::rad_vit_merge_2x2(self.stream, (sc.x.ptr as *const f32).add(self.n_embd), sc.merged.ptr as *mut f32, self.grid_size as i32, self.grid_size as i32, e);
            vit_gemm_bias(self.stream, &self.mm1, std::ptr::null(), sc.merged.ptr as *const f32, sc.xq_buf.ptr, sc.proj_mid.ptr as *mut f32, merged_dim, merged_dim, self.out_tokens as i32);
            ops::rad_gelu_f32(self.stream, sc.proj_mid.ptr as *mut f32, self.out_tokens * (merged_dim as usize));
            vit_gemm_bias(self.stream, &self.mm2, std::ptr::null(), sc.proj_mid.ptr as *const f32, sc.xq_buf.ptr, sc.proj_out.ptr as *mut f32, self.proj_dim as i32, merged_dim, self.out_tokens as i32);
            let sync_rc = rad_hip::hipStreamSynchronize(self.stream);
            if sync_rc != rad_hip::HIP_SUCCESS {
                return Err(he(sync_rc));
            }
        }

        let total_f32 = self.out_tokens * self.proj_dim;
        let mut out = vec![0.0f32; total_f32];
        let rc = unsafe {
            rad_hip::hipMemcpy(out.as_mut_ptr() as *mut core::ffi::c_void, sc.proj_out.ptr, total_f32 * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST)
        };
        if rc != rad_hip::HIP_SUCCESS {
            return Err(he(rc));
        }
        Ok(out)
    }

    fn encode_qwen3vl_bytes(&mut self, bytes: &[u8]) -> Result<(Vec<f32>, usize)> {
        let decoded = image::load_from_memory(bytes)?;
        let ps = self.patch_size;
        let ms = self.merge_size;
        let factor = ps * ms;
        let max_pixels = std::env::var("RAD_VISION_MAX_PIXELS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1_048_576)
            .clamp(factor * factor, 4_194_304);
        let min_pixels = (factor * factor * 4).min(max_pixels);
        let (tw, th, nx, ny, bx_n, by_n) = qwen3vl_grid_dims(decoded.width(), decoded.height(), ps, ms, min_pixels, max_pixels);
        let img = if decoded.width() == tw as u32 && decoded.height() == th as u32 {
            decoded.to_rgb8()
        } else {
            decoded.resize_exact(tw as u32, th as u32, FilterType::CatmullRom).to_rgb8()
        };
        let raw = img.as_raw();
        let n_pos = nx * ny;
        let n_out = bx_n * by_n;
        let patch_dim = 3 * ps * ps;
        let e = self.n_embd;
        let dh = self.dh;
        let half_d = dh / 2;
        let quarter_d = dh / 4;

        let mut sc = self.alloc_scratch(n_pos, 4)?;
        let _sync_guard = StreamSyncGuard(self.stream);

        let lut = self.make_norm_lut();
        let mut patches = vec![0.0f32; n_pos * patch_dim];
        let mut dyn_pos = vec![0.0f32; n_pos * e];
        let mut cos_tbl = vec![1.0f32; n_pos * dh];
        let mut sin_tbl = vec![0.0f32; n_pos * dh];

        let mut inv_freq = vec![0.0f64; quarter_d];
        for m in 0..quarter_d {
            inv_freq[m] = 10000.0f64.powf(-2.0 * (m as f64) / (half_d as f64));
        }

        let og = self.pos_grid_orig;
        let mut ptr = 0usize;
        for by in 0..by_n {
            for bx in 0..bx_n {
                for dy in 0..ms {
                    for dx in 0..ms {
                        let py = by * ms + dy;
                        let px = bx * ms + dx;
                        let pbase = ptr * patch_dim;
                        for c in 0..3 {
                            let lc = &lut[c];
                            let cbase = pbase + c * ps * ps;
                            for ky in 0..ps {
                                let yrow = (py * ps + ky) * tw + px * ps;
                                let drow = cbase + ky * ps;
                                for kx in 0..ps {
                                    patches[drow + kx] = lc[raw[(yrow + kx) * 3 + c] as usize];
                                }
                            }
                        }

                        let fy = if ny > 1 { (py as f64) * ((og - 1) as f64) / ((ny - 1) as f64) } else { 0.0 };
                        let fx = if nx > 1 { (px as f64) * ((og - 1) as f64) / ((nx - 1) as f64) } else { 0.0 };
                        let y0 = (fy.floor() as usize).min(og - 1);
                        let x0 = (fx.floor() as usize).min(og - 1);
                        let y1 = (y0 + 1).min(og - 1);
                        let x1 = (x0 + 1).min(og - 1);
                        let wy = (fy - (y0 as f64)) as f32;
                        let wx = (fx - (x0 as f64)) as f32;
                        let w00 = (1.0 - wy) * (1.0 - wx);
                        let w01 = (1.0 - wy) * wx;
                        let w10 = wy * (1.0 - wx);
                        let w11 = wy * wx;
                        let r00 = (y0 * og + x0) * e;
                        let r01 = (y0 * og + x1) * e;
                        let r10 = (y1 * og + x0) * e;
                        let r11 = (y1 * og + x1) * e;
                        let dst = &mut dyn_pos[ptr * e..(ptr + 1) * e];
                        for d in 0..e {
                            dst[d] = w00 * self.pos_embd_host[r00 + d]
                                + w01 * self.pos_embd_host[r01 + d]
                                + w10 * self.pos_embd_host[r10 + d]
                                + w11 * self.pos_embd_host[r11 + d];
                        }

                        let rbase = ptr * dh;
                        for m in 0..quarter_d {
                            let ay = (py as f64) * inv_freq[m];
                            cos_tbl[rbase + m] = ay.cos() as f32;
                            sin_tbl[rbase + m] = ay.sin() as f32;
                            let ax = (px as f64) * inv_freq[m];
                            cos_tbl[rbase + quarter_d + m] = ax.cos() as f32;
                            sin_tbl[rbase + quarter_d + m] = ax.sin() as f32;
                        }
                        ptr += 1;
                    }
                }
            }
        }

        let fwd_idx: Vec<i32> = (0..n_pos as i32).collect();
        let cu_seq: [i32; 2] = [0, n_pos as i32];

        unsafe {
            let pbytes = std::slice::from_raw_parts(patches.as_ptr() as *const u8, patches.len() * 4);
            sc.patches_buf.copy_from(pbytes, Some(self.stream)).map_err(he)?;
            let pos_bytes = std::slice::from_raw_parts(dyn_pos.as_ptr() as *const u8, dyn_pos.len() * 4);
            sc.dyn_pos_buf.copy_from(pos_bytes, Some(self.stream)).map_err(he)?;
            let cos_bytes = std::slice::from_raw_parts(cos_tbl.as_ptr() as *const u8, cos_tbl.len() * 4);
            sc.cos_buf.copy_from(cos_bytes, Some(self.stream)).map_err(he)?;
            let sin_bytes = std::slice::from_raw_parts(sin_tbl.as_ptr() as *const u8, sin_tbl.len() * 4);
            sc.sin_buf.copy_from(sin_bytes, Some(self.stream)).map_err(he)?;
            let fwd_bytes = std::slice::from_raw_parts(fwd_idx.as_ptr() as *const u8, fwd_idx.len() * 4);
            sc.fwd_idx_buf.copy_from(fwd_bytes, Some(self.stream)).map_err(he)?;
            let cu_bytes = std::slice::from_raw_parts(cu_seq.as_ptr() as *const u8, 8);
            sc.cu_seq_buf.copy_from(cu_bytes, Some(self.stream)).map_err(he)?;

            let ei = e as i32;
            let nti = n_pos as i32;
            let pdim = patch_dim as i32;
            let merged_dim = (ms * ms * e) as i32;
            let pb = self.patch_bias.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
            ops::rad_gemm_f16_bias(self.stream, self.patch_embd.ptr as *const u16, pb, sc.patches_buf.ptr as *const f32, sc.x.ptr as *mut f32, ei, pdim, nti);
            ops::rad_vec_add(self.stream, sc.x.ptr as *const f32, sc.dyn_pos_buf.ptr as *const f32, sc.x.ptr as *mut f32, nti * ei);
            if let (Some(ref pw), Some(ref pb2)) = (&self.pre_ln_w, &self.pre_ln_b) {
                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, pw.ptr as *const f32, pb2.ptr as *const f32, sc.x.ptr as *mut f32, ei, nti, self.eps);
            }

            for l in &self.layers {
                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, l.ln1_w.ptr as *const f32, l.ln1_b.ptr as *const f32, sc.h.ptr as *mut f32, ei, nti, self.eps);
                vit_gemm_bias(self.stream, &l.wq, l.bq.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.q.ptr as *mut f32, ei, ei, nti);
                vit_gemm_bias(self.stream, &l.wk, l.bk.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.k.ptr as *mut f32, ei, ei, nti);
                vit_gemm_bias(self.stream, &l.wv, l.bv.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.v.ptr as *mut f32, ei, ei, nti);
                let rrc = ops_ext::rad_3d_rope2d(
                    self.stream,
                    sc.q.ptr as *mut f32,
                    sc.k.ptr as *mut f32,
                    sc.cos_buf.ptr as *const f32,
                    sc.sin_buf.ptr as *const f32,
                    nti,
                    0,
                    self.n_head as i32,
                    dh as i32,
                );
                if rrc != 0 {
                    return Err(anyhow!("vision rad_3d_rope2d failed rc={rrc}"));
                }
                let arc = ops_ext::rad_3d_varlen_attn(
                    self.stream,
                    sc.q.ptr as *const f32,
                    sc.k.ptr as *const f32,
                    sc.v.ptr as *const f32,
                    sc.attn_out.ptr as *mut f32,
                    sc.fwd_idx_buf.ptr as *const i32,
                    sc.fwd_idx_buf.ptr as *const i32,
                    sc.cu_seq_buf.ptr as *const i32,
                    1,
                    nti,
                    self.n_head as i32,
                    dh as i32,
                    0,
                    self.n_head as i32,
                );
                if arc != 0 {
                    return Err(anyhow!("vision rad_3d_varlen_attn failed rc={arc}"));
                }
                vit_gemm_bias(self.stream, &l.wo, l.bo.ptr as *const f32, sc.attn_out.ptr as *const f32, sc.xq_buf.ptr, sc.o_out.ptr as *mut f32, ei, ei, nti);
                if let Some(ref ls1) = l.ls1_w {
                    ops::rad_ls_res_add_f32(self.stream, sc.x.ptr as *mut f32, sc.o_out.ptr as *const f32, ls1.ptr as *const f32, ei, nti);
                } else {
                    ops::rad_vec_add(self.stream, sc.x.ptr as *const f32, sc.o_out.ptr as *const f32, sc.x.ptr as *mut f32, nti * ei);
                }

                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, l.ln2_w.ptr as *const f32, l.ln2_b.ptr as *const f32, sc.h.ptr as *mut f32, ei, nti, self.eps);
                vit_gemm_bias(self.stream, &l.ffn_up_w, l.ffn_up_b.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.ff_mid.ptr as *mut f32, self.n_ff as i32, ei, nti);
                let grc = ops_ext::rad_3d_gelu(self.stream, sc.ff_mid.ptr as *const f32, sc.ff_mid.ptr as *mut f32, (n_pos * self.n_ff) as i32, 1);
                if grc != 0 {
                    return Err(anyhow!("vision rad_3d_gelu failed rc={grc}"));
                }
                vit_gemm_bias(self.stream, &l.ffn_dn_w, l.ffn_dn_b.ptr as *const f32, sc.ff_mid.ptr as *const f32, sc.xq_buf.ptr, sc.o_out.ptr as *mut f32, ei, self.n_ff as i32, nti);
                if let Some(ref ls2) = l.ls2_w {
                    ops::rad_ls_res_add_f32(self.stream, sc.x.ptr as *mut f32, sc.o_out.ptr as *const f32, ls2.ptr as *const f32, ei, nti);
                } else {
                    ops::rad_vec_add(self.stream, sc.x.ptr as *const f32, sc.o_out.ptr as *const f32, sc.x.ptr as *mut f32, nti * ei);
                }
            }

            if let (Some(ref pw), Some(ref pb2)) = (&self.post_ln_w, &self.post_ln_b) {
                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, pw.ptr as *const f32, pb2.ptr as *const f32, sc.x.ptr as *mut f32, ei, nti, self.eps);
            }

            let b1 = self.mm1_b.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
            let b2 = self.mm2_b.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
            vit_gemm_bias(self.stream, &self.mm1, b1, sc.x.ptr as *const f32, sc.xq_buf.ptr, sc.proj_mid.ptr as *mut f32, merged_dim, merged_dim, n_out as i32);
            ops::rad_gelu_f32(self.stream, sc.proj_mid.ptr as *mut f32, n_out * (merged_dim as usize));
            vit_gemm_bias(self.stream, &self.mm2, b2, sc.proj_mid.ptr as *const f32, sc.xq_buf.ptr, sc.proj_out.ptr as *mut f32, self.proj_dim as i32, merged_dim, n_out as i32);
            let sync_rc = rad_hip::hipStreamSynchronize(self.stream);
            if sync_rc != rad_hip::HIP_SUCCESS {
                return Err(he(sync_rc));
            }
        }

        let total_f32 = n_out * self.proj_dim;
        let mut out = vec![0.0f32; total_f32];
        let rc = unsafe {
            rad_hip::hipMemcpy(out.as_mut_ptr() as *mut core::ffi::c_void, sc.proj_out.ptr, total_f32 * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST)
        };
        if rc != rad_hip::HIP_SUCCESS {
            return Err(he(rc));
        }
        Ok((out, n_out))
    }

    fn encode_muse_glimmer_bytes(&mut self, bytes: &[u8]) -> Result<(Vec<f32>, usize)> {
        let decoded = image::load_from_memory(bytes)?;
        let ps = self.patch_size;
        let ms = self.merge_size;
        let factor = ps * ms;
        let default_max = self.image_size * self.image_size;
        let max_pixels = std::env::var("RAD_VISION_MAX_PIXELS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_max)
            .clamp(factor * factor, 4_194_304);
        let min_pixels = (factor * factor * 4).min(max_pixels);
        let (tw, th, grid_w, grid_h, out_w, out_h) = qwen3vl_grid_dims(decoded.width(), decoded.height(), ps, ms, min_pixels, max_pixels);
        let img = if decoded.width() == tw as u32 && decoded.height() == th as u32 {
            decoded.to_rgb8()
        } else {
            decoded.resize_exact(tw as u32, th as u32, FilterType::CatmullRom).to_rgb8()
        };
        let raw = img.as_raw();
        let n_pos = grid_w * grid_h;
        let n_out = out_w * out_h;
        let patch_dim = 3 * ps * ps;
        let e = self.n_embd;
        let dh = self.dh;
        let half_d = dh / 2;
        let quarter_d = dh / 4;
        let og = self.pos_grid_orig;

        let win = og;
        let nwin_h = (grid_h + win - 1) / win;
        let nwin_w = (grid_w + win - 1) / win;
        let mut sp_perm = Vec::with_capacity(n_pos);
        let mut cu_seq_win = Vec::with_capacity(nwin_h * nwin_w + 1);
        cu_seq_win.push(0i32);
        for wy in 0..nwin_h {
            for wx in 0..nwin_w {
                let mut cnt = 0i32;
                for hh in 0..win {
                    for ww in 0..win {
                        let gy = wy * win + hh;
                        let gx = wx * win + ww;
                        if gy < grid_h && gx < grid_w {
                            sp_perm.push(gy * grid_w + gx);
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let prev = *cu_seq_win.last().unwrap();
                    cu_seq_win.push(prev + cnt);
                }
            }
        }
        let n_win = (cu_seq_win.len() - 1) as i32;
        let mut sc = self.alloc_scratch(n_pos, cu_seq_win.len())?;
        let _sync_guard = StreamSyncGuard(self.stream);
        let mut inv_perm = vec![0usize; n_pos];
        for (i, &orig) in sp_perm.iter().enumerate() {
            inv_perm[orig] = i;
        }

        let pos_w_out = if self.swap_pos_wh { grid_h } else { grid_w };
        let pos_h_out = if self.swap_pos_wh { grid_w } else { grid_h };
        let lut = self.make_norm_lut();
        let mut patches = vec![0.0f32; n_pos * patch_dim];
        let mut dyn_pos = vec![0.0f32; n_pos * e];
        let mut cos_tbl = vec![1.0f32; n_pos * dh];
        let mut sin_tbl = vec![0.0f32; n_pos * dh];

        let mut inv_freq = vec![0.0f64; quarter_d];
        let theta = self.rope_theta as f64;
        for m in 0..quarter_d {
            inv_freq[m] = theta.powf(-2.0 * (m as f64) / (half_d as f64));
        }

        for (i, &orig) in sp_perm.iter().enumerate() {
            let py = orig / grid_w;
            let px = orig % grid_w;
            let pbase = i * patch_dim;
            for c in 0..3 {
                let lc = &lut[c];
                let cbase = pbase + c * ps * ps;
                for ky in 0..ps {
                    let yrow = (py * ps + ky) * tw + px * ps;
                    let drow = cbase + ky * ps;
                    for kx in 0..ps {
                        patches[drow + kx] = lc[raw[(yrow + kx) * 3 + c] as usize];
                    }
                }
            }

            let ux = orig % pos_w_out;
            let uy = orig / pos_w_out;
            let fx = (((ux as f64) + 0.5) * (og as f64) / (pos_w_out as f64) - 0.5).clamp(0.0, (og - 1) as f64);
            let fy = (((uy as f64) + 0.5) * (og as f64) / (pos_h_out as f64) - 0.5).clamp(0.0, (og - 1) as f64);
            let x0 = (fx.floor() as usize).min(og - 1);
            let y0 = (fy.floor() as usize).min(og - 1);
            let x1 = (x0 + 1).min(og - 1);
            let y1 = (y0 + 1).min(og - 1);
            let wx = (fx - (x0 as f64)) as f32;
            let wy = (fy - (y0 as f64)) as f32;
            let w00 = (1.0 - wy) * (1.0 - wx);
            let w01 = (1.0 - wy) * wx;
            let w10 = wy * (1.0 - wx);
            let w11 = wy * wx;
            let r00 = (y0 * og + x0) * e;
            let r01 = (y0 * og + x1) * e;
            let r10 = (y1 * og + x0) * e;
            let r11 = (y1 * og + x1) * e;
            let dst = &mut dyn_pos[i * e..(i + 1) * e];
            for d in 0..e {
                dst[d] = w00 * self.pos_embd_host[r00 + d]
                    + w01 * self.pos_embd_host[r01 + d]
                    + w10 * self.pos_embd_host[r10 + d]
                    + w11 * self.pos_embd_host[r11 + d];
            }

            let rw = (px + 1) as f64;
            let rh = (py + 1) as f64;
            let rbase = i * dh;
            for m in 0..quarter_d {
                let aw = rw * inv_freq[m];
                cos_tbl[rbase + m] = aw.cos() as f32;
                sin_tbl[rbase + m] = aw.sin() as f32;
                let ah = rh * inv_freq[m];
                cos_tbl[rbase + quarter_d + m] = ah.cos() as f32;
                sin_tbl[rbase + quarter_d + m] = ah.sin() as f32;
            }
        }

        let fwd_idx: Vec<i32> = (0..n_pos as i32).collect();
        let cu_seq_full: [i32; 2] = [0, n_pos as i32];
        let mm0 = self.mm0.as_ref().ok_or_else(|| anyhow!("missing muse_glimmer mm.0.weight"))?;

        unsafe {
            let pbytes = std::slice::from_raw_parts(patches.as_ptr() as *const u8, patches.len() * 4);
            sc.patches_buf.copy_from(pbytes, Some(self.stream)).map_err(he)?;
            let pos_bytes = std::slice::from_raw_parts(dyn_pos.as_ptr() as *const u8, dyn_pos.len() * 4);
            sc.dyn_pos_buf.copy_from(pos_bytes, Some(self.stream)).map_err(he)?;
            let cos_bytes = std::slice::from_raw_parts(cos_tbl.as_ptr() as *const u8, cos_tbl.len() * 4);
            sc.cos_buf.copy_from(cos_bytes, Some(self.stream)).map_err(he)?;
            let sin_bytes = std::slice::from_raw_parts(sin_tbl.as_ptr() as *const u8, sin_tbl.len() * 4);
            sc.sin_buf.copy_from(sin_bytes, Some(self.stream)).map_err(he)?;
            let fwd_bytes = std::slice::from_raw_parts(fwd_idx.as_ptr() as *const u8, fwd_idx.len() * 4);
            sc.fwd_idx_buf.copy_from(fwd_bytes, Some(self.stream)).map_err(he)?;
            let cu_full_bytes = std::slice::from_raw_parts(cu_seq_full.as_ptr() as *const u8, 8);
            sc.cu_seq_buf.copy_from(cu_full_bytes, Some(self.stream)).map_err(he)?;
            let cu_win_bytes = std::slice::from_raw_parts(cu_seq_win.as_ptr() as *const u8, cu_seq_win.len() * 4);
            sc.cu_seq_win_buf.copy_from(cu_win_bytes, Some(self.stream)).map_err(he)?;

            let ei = e as i32;
            let nti = n_pos as i32;
            let pdim = patch_dim as i32;
            let pb = self.patch_bias.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
            ops::rad_gemm_f16_bias(self.stream, self.patch_embd.ptr as *const u16, pb, sc.patches_buf.ptr as *const f32, sc.x.ptr as *mut f32, ei, pdim, nti);
            ops::rad_vec_add(self.stream, sc.x.ptr as *const f32, sc.dyn_pos_buf.ptr as *const f32, sc.x.ptr as *mut f32, nti * ei);
            if let (Some(ref pw), Some(ref pb2)) = (&self.pre_ln_w, &self.pre_ln_b) {
                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, pw.ptr as *const f32, pb2.ptr as *const f32, sc.x.ptr as *mut f32, ei, nti, self.eps);
            }

            let sf = self.sparse_factor;
            for (il, l) in self.layers.iter().enumerate() {
                let is_global = (il == self.n_layers - 1) || ((il + 1) % sf == 0);
                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, l.ln1_w.ptr as *const f32, l.ln1_b.ptr as *const f32, sc.h.ptr as *mut f32, ei, nti, self.eps);
                vit_gemm_bias(self.stream, &l.wq, l.bq.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.q.ptr as *mut f32, ei, ei, nti);
                vit_gemm_bias(self.stream, &l.wk, l.bk.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.k.ptr as *mut f32, ei, ei, nti);
                vit_gemm_bias(self.stream, &l.wv, l.bv.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.v.ptr as *mut f32, ei, ei, nti);
                let rrc = ops_ext::rad_3d_rope2d(
                    self.stream,
                    sc.q.ptr as *mut f32,
                    sc.k.ptr as *mut f32,
                    sc.cos_buf.ptr as *const f32,
                    sc.sin_buf.ptr as *const f32,
                    nti,
                    0,
                    self.n_head as i32,
                    dh as i32,
                );
                if rrc != 0 {
                    return Err(anyhow!("vision rad_3d_rope2d failed rc={rrc}"));
                }
                let (cu_ptr, n_seq) = if is_global {
                    (sc.cu_seq_buf.ptr as *const i32, 1i32)
                } else {
                    (sc.cu_seq_win_buf.ptr as *const i32, n_win)
                };
                let arc = ops_ext::rad_3d_varlen_attn(
                    self.stream,
                    sc.q.ptr as *const f32,
                    sc.k.ptr as *const f32,
                    sc.v.ptr as *const f32,
                    sc.attn_out.ptr as *mut f32,
                    sc.fwd_idx_buf.ptr as *const i32,
                    sc.fwd_idx_buf.ptr as *const i32,
                    cu_ptr,
                    n_seq,
                    nti,
                    self.n_head as i32,
                    dh as i32,
                    0,
                    self.n_head as i32,
                );
                if arc != 0 {
                    return Err(anyhow!("vision rad_3d_varlen_attn failed rc={arc}"));
                }
                vit_gemm_bias(self.stream, &l.wo, l.bo.ptr as *const f32, sc.attn_out.ptr as *const f32, sc.xq_buf.ptr, sc.o_out.ptr as *mut f32, ei, ei, nti);
                if let Some(ref ls1) = l.ls1_w {
                    ops::rad_ls_res_add_f32(self.stream, sc.x.ptr as *mut f32, sc.o_out.ptr as *const f32, ls1.ptr as *const f32, ei, nti);
                } else {
                    ops::rad_vec_add(self.stream, sc.x.ptr as *const f32, sc.o_out.ptr as *const f32, sc.x.ptr as *mut f32, nti * ei);
                }

                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, l.ln2_w.ptr as *const f32, l.ln2_b.ptr as *const f32, sc.h.ptr as *mut f32, ei, nti, self.eps);
                vit_gemm_bias(self.stream, &l.ffn_up_w, l.ffn_up_b.ptr as *const f32, sc.h.ptr as *const f32, sc.xq_buf.ptr, sc.ff_mid.ptr as *mut f32, self.n_ff as i32, ei, nti);
                let grc = ops_ext::rad_3d_gelu(self.stream, sc.ff_mid.ptr as *const f32, sc.ff_mid.ptr as *mut f32, (n_pos * self.n_ff) as i32, 0);
                if grc != 0 {
                    return Err(anyhow!("vision rad_3d_gelu failed rc={grc}"));
                }
                vit_gemm_bias(self.stream, &l.ffn_dn_w, l.ffn_dn_b.ptr as *const f32, sc.ff_mid.ptr as *const f32, sc.xq_buf.ptr, sc.o_out.ptr as *mut f32, ei, self.n_ff as i32, nti);
                if let Some(ref ls2) = l.ls2_w {
                    ops::rad_ls_res_add_f32(self.stream, sc.x.ptr as *mut f32, sc.o_out.ptr as *const f32, ls2.ptr as *const f32, ei, nti);
                } else {
                    ops::rad_vec_add(self.stream, sc.x.ptr as *const f32, sc.o_out.ptr as *const f32, sc.x.ptr as *mut f32, nti * ei);
                }
            }

            if let (Some(ref pw), Some(ref pb2)) = (&self.post_ln_w, &self.post_ln_b) {
                ops::rad_layernorm_f32(self.stream, sc.x.ptr as *const f32, pw.ptr as *const f32, pb2.ptr as *const f32, sc.x.ptr as *mut f32, ei, nti, self.eps);
            }
            let sync_rc = rad_hip::hipStreamSynchronize(self.stream);
            if sync_rc != rad_hip::HIP_SUCCESS {
                return Err(he(sync_rc));
            }
        }

        let mut x_host = vec![0.0f32; n_pos * e];
        let rc_x = unsafe {
            rad_hip::hipMemcpy(x_host.as_mut_ptr() as *mut core::ffi::c_void, sc.x.ptr, x_host.len() * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST)
        };
        if rc_x != rad_hip::HIP_SUCCESS {
            return Err(he(rc_x));
        }

        let ms2 = ms * ms;
        let merged_dim = ms2 * e;
        let mut merged_host = vec![0.0f32; n_out * merged_dim];
        for oy in 0..out_h {
            for ox in 0..out_w {
                let o = oy * out_w + ox;
                let dst = &mut merged_host[o * merged_dim..(o + 1) * merged_dim];
                for ry in 0..ms {
                    for rx in 0..ms {
                        let s = ry * ms + rx;
                        let orig = (oy * ms + ry) * grid_w + (ox * ms + rx);
                        let src_i = inv_perm[orig];
                        let src = &x_host[src_i * e..(src_i + 1) * e];
                        for c in 0..e {
                            dst[c * ms2 + s] = src[c];
                        }
                    }
                }
            }
        }

        let mbytes = unsafe { std::slice::from_raw_parts(merged_host.as_ptr() as *const u8, merged_host.len() * 4) };
        sc.merged.copy_from(mbytes, Some(self.stream)).map_err(he)?;

        let mm0_d = self.mm0_dim as i32;
        let n_out_i = n_out as i32;
        let b1 = self.mm1_b.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
        let b2 = self.mm2_b.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
        unsafe {
            vit_gemm_bias(self.stream, mm0, std::ptr::null(), sc.merged.ptr as *const f32, sc.xq_buf.ptr, sc.proj_mid.ptr as *mut f32, mm0_d, merged_dim as i32, n_out_i);
            let g0 = ops_ext::rad_3d_gelu(self.stream, sc.proj_mid.ptr as *const f32, sc.proj_mid.ptr as *mut f32, (n_out * self.mm0_dim) as i32, 0);
            if g0 != 0 {
                return Err(anyhow!("vision mm0 gelu failed rc={g0}"));
            }
            vit_gemm_bias(self.stream, &self.mm1, b1, sc.proj_mid.ptr as *const f32, sc.xq_buf.ptr, sc.proj_mid2.ptr as *mut f32, mm0_d, mm0_d, n_out_i);
            let g1 = ops_ext::rad_3d_gelu(self.stream, sc.proj_mid2.ptr as *const f32, sc.proj_mid2.ptr as *mut f32, (n_out * self.mm0_dim) as i32, 0);
            if g1 != 0 {
                return Err(anyhow!("vision mm1 gelu failed rc={g1}"));
            }
            vit_gemm_bias(self.stream, &self.mm2, b2, sc.proj_mid2.ptr as *const f32, sc.xq_buf.ptr, sc.proj_out.ptr as *mut f32, self.proj_dim as i32, mm0_d, n_out_i);
            let sync_rc = rad_hip::hipStreamSynchronize(self.stream);
            if sync_rc != rad_hip::HIP_SUCCESS {
                return Err(he(sync_rc));
            }
        }

        let total_f32 = n_out * self.proj_dim;
        let mut out = vec![0.0f32; total_f32];
        let rc = unsafe {
            rad_hip::hipMemcpy(out.as_mut_ptr() as *mut core::ffi::c_void, sc.proj_out.ptr, total_f32 * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST)
        };
        if rc != rad_hip::HIP_SUCCESS {
            return Err(he(rc));
        }
        Ok((out, n_out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_invariants_across_resolutions() {
        let cases: &[(u32, u32)] = &[
            (512, 512),
            (640, 384),
            (768, 608),
            (784, 616),
            (768, 612),
            (1024, 816),
            (5120, 4080),
            (1920, 1080),
            (3840, 2160),
            (1, 1),
            (15, 17),
            (50000, 16),
            (16, 50000),
        ];
        for &(ps, ms, max_px) in &[(16usize, 2usize, 1_048_576usize), (14usize, 2usize, 896usize * 896usize)] {
            let factor = ps * ms;
            let min_px = (factor * factor * 4).min(max_px);
            for &(w, h) in cases {
                let (tw, th, nx, ny, bx_n, by_n) = qwen3vl_grid_dims(w, h, ps, ms, min_px, max_px);
                assert!(tw >= factor && th >= factor, "({w}x{h}) ps={ps} -> {tw}x{th}");
                assert_eq!(tw % factor, 0, "({w}x{h}) tw={tw} not div by {factor}");
                assert_eq!(th % factor, 0, "({w}x{h}) th={th} not div by {factor}");
                assert!(tw * th <= max_px, "({w}x{h}) {tw}x{th} exceeds max_px={max_px}");
                assert_eq!(nx % ms, 0, "odd merge grid nx={nx} for ({w}x{h})");
                assert_eq!(ny % ms, 0, "odd merge grid ny={ny} for ({w}x{h})");
                assert_eq!(bx_n * ms, nx);
                assert_eq!(by_n * ms, ny);
                assert!(bx_n >= 1 && by_n >= 1);
            }
        }
    }

    #[test]
    fn fold_temporal_patch_weight_layouts() {
        let ps = 2usize;
        let p2 = ps * ps;
        let patch_dim = 3 * p2;
        let n_embd = 2usize;
        let mut raw_c_first = vec![0.0f32; n_embd * patch_dim * 2];
        for r in 0..n_embd {
            for c in 0..3 {
                for t in 0..2 {
                    for j in 0..p2 {
                        raw_c_first[r * 2 * patch_dim + (c * 2 + t) * p2 + j] =
                            (r * 100 + c * 10 + j) as f32 + if t == 0 { 1.0 } else { 2.0 };
                    }
                }
            }
        }
        let folded_cf = fold_temporal_patch_weight(&raw_c_first, n_embd, ps, true);
        assert_eq!(folded_cf.len(), n_embd * patch_dim);
        for r in 0..n_embd {
            for c in 0..3 {
                for j in 0..p2 {
                    let expected = 2.0 * (r * 100 + c * 10 + j) as f32 + 3.0;
                    assert_eq!(folded_cf[r * patch_dim + c * p2 + j], expected);
                }
            }
        }

        let mut raw_t_first = vec![0.0f32; n_embd * patch_dim * 2];
        for r in 0..n_embd {
            for t in 0..2 {
                for c in 0..3 {
                    for j in 0..p2 {
                        raw_t_first[r * 2 * patch_dim + t * patch_dim + c * p2 + j] =
                            (r * 100 + c * 10 + j) as f32 + if t == 0 { 1.0 } else { 2.0 };
                    }
                }
            }
        }
        let folded_tf = fold_temporal_patch_weight(&raw_t_first, n_embd, ps, false);
        assert_eq!(folded_tf, folded_cf);

        let unchanged = fold_temporal_patch_weight(&folded_cf, n_embd, ps, true);
        assert_eq!(unchanged, folded_cf);
    }

    #[test]
    fn permute_rope2d_rows_and_bytes_match() {
        let n_head = 2usize;
        let dh = 8usize;
        let cols = 4usize;
        let mut wf = vec![0.0f32; n_head * dh * cols];
        for r in 0..(n_head * dh) {
            for c in 0..cols {
                wf[r * cols + c] = (r * 10 + c) as f32;
            }
        }
        let pf = permute_rope2d_norm_rows(&wf, n_head, dh, cols);
        let row_bytes = cols * 4;
        let wb: Vec<u8> = wf.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pb = permute_rope2d_norm_row_bytes(&wb, n_head, dh, row_bytes);
        let pf_bytes: Vec<u8> = pf.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(pb, pf_bytes);
        assert_eq!(pf[0 * cols], wf[0 * cols]);
        assert_eq!(pf[1 * cols], wf[2 * cols]);
        assert_eq!(pf[2 * cols], wf[4 * cols]);
        assert_eq!(pf[3 * cols], wf[6 * cols]);
        assert_eq!(pf[4 * cols], wf[1 * cols]);
        assert_eq!(pf[5 * cols], wf[3 * cols]);
        assert_eq!(pf[6 * cols], wf[5 * cols]);
        assert_eq!(pf[7 * cols], wf[7 * cols]);
    }
}
