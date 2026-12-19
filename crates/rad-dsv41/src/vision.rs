use anyhow::{anyhow, Result};
use base64::Engine as _;
use image::imageops::FilterType;
use image::{Rgb, RgbImage};
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaBuf, CudaFail, CudaStream};
use serde_json::Value;

use crate::config::VisionConfig;
use crate::cuda_ops;
use crate::safetensors::SafetensorsIndex;

pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

pub struct VitBlockWeights {
    pub norm1: CudaBuf,
    pub wqkv_w: CudaBuf,
    pub wqkv_b: CudaBuf,
    pub wo_w: CudaBuf,
    pub wo_b: CudaBuf,
    pub norm2: CudaBuf,
    pub mlp_w1: CudaBuf,
    pub mlp_w2: CudaBuf,
}

pub struct Dsv41Vision {
    pub cfg: VisionConfig,
    pub llm_dim: usize,
    pub patch_w: CudaBuf,
    pub patch_b: CudaBuf,
    pub blocks: Vec<VitBlockWeights>,
    pub norm: CudaBuf,
    pub aligner_w1: CudaBuf,
    pub aligner_b1: CudaBuf,
    pub aligner_w2: CudaBuf,
    pub aligner_b2: CudaBuf,
    pub image_start: CudaBuf,
    pub image_newline: CudaBuf,
    pub image_end: CudaBuf,
}

fn load_vis_raw_to_r0(idx: Option<&mut SafetensorsIndex>, name: &str, comm: &mut Tp2Comm) -> Result<Option<CudaBuf>> {
    let world = comm.world_size();
    let owner = comm.is_weights_owner();
    let bytes_opt = if world > 1 {
        if owner && comm.rank == 0 {
            let idx = idx.ok_or_else(|| anyhow!("weights owner missing safetensors index"))?;
            Some(idx.get_tensor(name)?.1.to_vec())
        } else if owner {
            let idx = idx.ok_or_else(|| anyhow!("weights owner missing safetensors index"))?;
            let raw = idx.get_tensor(name)?.1.to_vec();
            comm.send_bytes(&raw)?;
            None
        } else if comm.rank == 0 {
            Some(comm.recv_bytes()?)
        } else {
            None
        }
    } else {
        let idx = idx.ok_or_else(|| anyhow!("missing safetensors index"))?;
        Some(idx.get_tensor(name)?.1.to_vec())
    };
    if let Some(raw) = bytes_opt {
        let mut buf = CudaBuf::new(raw.len()).map_err(CudaFail)?;
        buf.copy_from(&raw, None).map_err(CudaFail)?;
        Ok(Some(buf))
    } else {
        Ok(None)
    }
}

fn dequant_affine_bf16_buf(w: &[u8], sc: &[u8], bi: &[u8], n: usize, k: usize, bits: usize) -> Result<CudaBuf> {
    let mut dw = CudaBuf::new(w.len().max(16)).map_err(CudaFail)?;
    dw.copy_from(w, None).map_err(CudaFail)?;
    let mut dsc = CudaBuf::new(sc.len().max(16)).map_err(CudaFail)?;
    dsc.copy_from(sc, None).map_err(CudaFail)?;
    let mut dbi = CudaBuf::new(bi.len().max(16)).map_err(CudaFail)?;
    dbi.copy_from(bi, None).map_err(CudaFail)?;
    let out = CudaBuf::new(n * k * 2).map_err(CudaFail)?;
    unsafe {
        cuda_ops::rad_cuda_janght_affine_dequant_bf16(
            dw.ptr,
            dsc.ptr,
            dbi.ptr,
            out.ptr,
            n as i32,
            k as i32,
            bits as i32,
            std::ptr::null_mut(),
        );
    }
    rad_cuda::sync_device().map_err(CudaFail)?;
    Ok(out)
}

fn load_vis_linear_to_r0(idx: Option<&mut SafetensorsIndex>, prefix: &str, comm: &mut Tp2Comm) -> Result<Option<CudaBuf>> {
    let world = comm.world_size();
    let owner = comm.is_weights_owner();
    if world > 1 && !owner && comm.rank != 0 {
        return Ok(None);
    }
    if world > 1 && !owner && comm.rank == 0 {
        let meta = comm.recv_u64_slice()?;
        if meta[0] == 0 {
            let raw = comm.recv_bytes()?;
            let mut buf = CudaBuf::new(raw.len()).map_err(CudaFail)?;
            buf.copy_from(&raw, None).map_err(CudaFail)?;
            return Ok(Some(buf));
        }
        let n = meta[1] as usize;
        let k = meta[2] as usize;
        let bits = meta[3] as usize;
        let w = comm.recv_bytes()?;
        let sc = comm.recv_bytes()?;
        let bi = comm.recv_bytes()?;
        return Ok(Some(dequant_affine_bf16_buf(&w, &sc, &bi, n, k, bits)?));
    }
    let idx = idx.ok_or_else(|| anyhow!("weights owner missing safetensors index"))?;
    if idx.is_affine_g64(prefix) {
        let (wm, wb) = idx.get_tensor(&format!("{prefix}.weight"))?;
        let n = wm.shape[0];
        let w_cols = wm.shape[1];
        let w = wb.to_vec();
        let (sm, sb) = idx.get_tensor(&format!("{prefix}.scales"))?;
        let k = sm.shape[1] * 64;
        let sc = sb.to_vec();
        let bi = idx.get_tensor(&format!("{prefix}.biases"))?.1.to_vec();
        let bits = (w_cols * 32) / k;
        if world > 1 && comm.rank != 0 {
            comm.send_u64_slice(&[1, n as u64, k as u64, bits as u64])?;
            comm.send_bytes(&w)?;
            comm.send_bytes(&sc)?;
            comm.send_bytes(&bi)?;
            return Ok(None);
        }
        return Ok(Some(dequant_affine_bf16_buf(&w, &sc, &bi, n, k, bits)?));
    }
    let raw = idx.get_tensor(&format!("{prefix}.weight"))?.1.to_vec();
    if world > 1 && comm.rank != 0 {
        comm.send_u64_slice(&[0, 0, 0, 0])?;
        comm.send_bytes(&raw)?;
        return Ok(None);
    }
    let mut buf = CudaBuf::new(raw.len()).map_err(CudaFail)?;
    buf.copy_from(&raw, None).map_err(CudaFail)?;
    Ok(Some(buf))
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7fff);
    (bits.wrapping_add(round) >> 16) as u16
}

pub fn hash_bytes(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn decode_image_url(url: &str) -> Option<Vec<u8>> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (_, payload) = rest.split_once(',')?;
        let cleaned: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        return base64::engine::general_purpose::STANDARD.decode(cleaned).ok();
    }
    if let Some(path) = trimmed.strip_prefix("file://") {
        return std::fs::read(path).ok();
    }
    None
}

pub fn extract_content_and_images(m: &Value, images: &mut Vec<Vec<u8>>) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut s = String::new();
            for item in arr {
                let kind = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if kind == "image_url" || kind == "input_image" {
                    let url = item
                        .get("image_url")
                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())));
                    if let Some(u) = url {
                        if let Some(bytes) = decode_image_url(u) {
                            images.push(bytes);
                            s.push_str(IMAGE_PLACEHOLDER);
                        }
                    }
                } else if kind == "image" {
                    if let Some(src) = item.get("source") {
                        if let Some(b64) = src.get("data").and_then(|v| v.as_str()) {
                            let cleaned: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
                            if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(cleaned) {
                                images.push(bytes);
                                s.push_str(IMAGE_PLACEHOLDER);
                            }
                        } else if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
                            if let Some(bytes) = decode_image_url(u) {
                                images.push(bytes);
                                s.push_str(IMAGE_PLACEHOLDER);
                            }
                        }
                    } else if let Some(u) = item.get("image").and_then(|v| v.as_str()) {
                        if let Some(bytes) = decode_image_url(u) {
                            images.push(bytes);
                            s.push_str(IMAGE_PLACEHOLDER);
                        }
                    }
                } else if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    s.push_str(t);
                }
            }
            s
        }
        Some(v) if !v.is_null() => v.to_string(),
        _ => String::new(),
    }
}

pub fn plan_image_grid(orig_w: usize, orig_h: usize, cfg: &VisionConfig) -> (usize, usize, usize, usize, usize) {
    let patch = cfg.patch_size.max(1);
    let ratio = cfg.downsample_ratio.max(1);
    let max_tokens = cfg.max_image_tokens.max(16);
    let min_pixels = cfg.min_pixels;

    let mut w = orig_w.max(1);
    let mut h = orig_h.max(1);
    if w * h < min_pixels {
        let scale = (min_pixels as f64 / (w * h) as f64).sqrt();
        w = ((w as f64) * scale).floor().max(1.0) as usize;
        h = ((h as f64) * scale).floor().max(1.0) as usize;
    }

    let calc = |tw: usize, th: usize| -> (usize, usize, usize, usize, usize) {
        let n_vit_w = tw.div_ceil(patch).max(1);
        let n_vit_h = th.div_ceil(patch).max(1);
        let n_llm_w = n_vit_w.div_ceil(ratio).max(1);
        let n_llm_h = n_vit_h.div_ceil(ratio).max(1);
        let span = n_llm_h * (n_llm_w + 1) + 2;
        (n_vit_h, n_vit_w, n_llm_h, n_llm_w, span)
    };

    let res = calc(w, h);
    if res.4 <= max_tokens {
        return res;
    }

    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let mut best = calc(patch, patch);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let tw = ((w as f64) * mid).floor().max(patch as f64) as usize;
        let th = ((h as f64) * mid).floor().max(patch as f64) as usize;
        let cand = calc(tw, th);
        if cand.4 <= max_tokens {
            best = cand;
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

fn preprocess_image(img_bytes: &[u8], cfg: &VisionConfig) -> Result<(Vec<u16>, usize, usize, usize, usize)> {
    let img = image::load_from_memory(img_bytes)
        .map_err(|e| anyhow!("image decode failed: {e}"))?
        .to_rgb8();
    let orig_w = img.width() as usize;
    let orig_h = img.height() as usize;
    let (n_vit_h, n_vit_w, n_llm_h, n_llm_w, _) = plan_image_grid(orig_w, orig_h, cfg);
    let patch = cfg.patch_size;
    let target_w = (n_vit_w * patch) as u32;
    let target_h = (n_vit_h * patch) as u32;

    let scale = (target_w as f64 / orig_w as f64).min(target_h as f64 / orig_h as f64);
    let fit_w = ((orig_w as f64 * scale).round() as u32).clamp(1, target_w);
    let fit_h = ((orig_h as f64 * scale).round() as u32).clamp(1, target_h);
    let resized = image::imageops::resize(&img, fit_w, fit_h, FilterType::CatmullRom);

    let mut canvas = RgbImage::from_pixel(target_w, target_h, Rgb([127, 127, 127]));
    let off_x = (target_w - fit_w) / 2;
    let off_y = (target_h - fit_h) / 2;
    image::imageops::overlay(&mut canvas, &resized, off_x as i64, off_y as i64);

    let n_patches = n_vit_h * n_vit_w;
    let patch_elems = 3 * patch * patch;
    let mut patches = vec![0u16; n_patches * patch_elems];
    let raw = canvas.as_raw();
    let stride = target_w as usize * 3;
    for ph in 0..n_vit_h {
        for pw in 0..n_vit_w {
            let p_idx = ph * n_vit_w + pw;
            let dst = &mut patches[p_idx * patch_elems..(p_idx + 1) * patch_elems];
            for py in 0..patch {
                let y = ph * patch + py;
                let row_off = y * stride + pw * patch * 3;
                for px in 0..patch {
                    let pix = row_off + px * 3;
                    for c in 0..3 {
                        let v = (raw[pix + c] as f32 / 255.0 - 0.5) / 0.5;
                        dst[c * patch * patch + py * patch + px] = f32_to_bf16(v);
                    }
                }
            }
        }
    }
    Ok((patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w))
}

impl Dsv41Vision {
    pub fn load(
        mut idx: Option<&mut SafetensorsIndex>,
        cfg: VisionConfig,
        llm_dim: usize,
        comm: &mut Tp2Comm,
    ) -> Result<Option<Self>> {
        let has_vis = if comm.world_size() > 1 && !comm.is_weights_owner() {
            comm.recv_u64_slice()?[0] != 0
        } else {
            let h = idx
                .as_ref()
                .map(|i| i.contains("vision.patch_embed.proj.weight"))
                .unwrap_or(false);
            if comm.world_size() > 1 {
                comm.send_u64_slice(&[if h { 1 } else { 0 }])?;
            }
            h
        };
        if !has_vis {
            return Ok(None);
        }
        let patch_w = load_vis_linear_to_r0(idx.as_deref_mut(), "vision.patch_embed.proj", comm)?;
        let patch_b = load_vis_raw_to_r0(idx.as_deref_mut(), "vision.patch_embed.proj.bias", comm)?;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("vision.blocks.{l}");
            let norm1 = load_vis_raw_to_r0(idx.as_deref_mut(), &format!("{p}.norm1.weight"), comm)?;
            let wqkv_w = load_vis_linear_to_r0(idx.as_deref_mut(), &format!("{p}.attn.wqkv"), comm)?;
            let wqkv_b = load_vis_raw_to_r0(idx.as_deref_mut(), &format!("{p}.attn.wqkv.bias"), comm)?;
            let wo_w = load_vis_linear_to_r0(idx.as_deref_mut(), &format!("{p}.attn.wo"), comm)?;
            let wo_b = load_vis_raw_to_r0(idx.as_deref_mut(), &format!("{p}.attn.wo.bias"), comm)?;
            let norm2 = load_vis_raw_to_r0(idx.as_deref_mut(), &format!("{p}.norm2.weight"), comm)?;
            let mlp_w1 = load_vis_linear_to_r0(idx.as_deref_mut(), &format!("{p}.mlp.w1"), comm)?;
            let mlp_w2 = load_vis_linear_to_r0(idx.as_deref_mut(), &format!("{p}.mlp.w2"), comm)?;
            if comm.rank == 0 {
                blocks.push(VitBlockWeights {
                    norm1: norm1.unwrap(),
                    wqkv_w: wqkv_w.unwrap(),
                    wqkv_b: wqkv_b.unwrap(),
                    wo_w: wo_w.unwrap(),
                    wo_b: wo_b.unwrap(),
                    norm2: norm2.unwrap(),
                    mlp_w1: mlp_w1.unwrap(),
                    mlp_w2: mlp_w2.unwrap(),
                });
            }
        }
        let norm = load_vis_raw_to_r0(idx.as_deref_mut(), "vision.norm.weight", comm)?;
        let aligner_w1 = load_vis_linear_to_r0(idx.as_deref_mut(), "aligner.w1", comm)?;
        let aligner_b1 = load_vis_raw_to_r0(idx.as_deref_mut(), "aligner.w1.bias", comm)?;
        let aligner_w2 = load_vis_linear_to_r0(idx.as_deref_mut(), "aligner.w2", comm)?;
        let aligner_b2 = load_vis_raw_to_r0(idx.as_deref_mut(), "aligner.w2.bias", comm)?;
        let image_start = load_vis_raw_to_r0(idx.as_deref_mut(), "image_start", comm)?;
        let image_newline = load_vis_raw_to_r0(idx.as_deref_mut(), "image_newline", comm)?;
        let image_end = load_vis_raw_to_r0(idx.as_deref_mut(), "image_end", comm)?;
        if comm.rank != 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            cfg,
            llm_dim,
            patch_w: patch_w.unwrap(),
            patch_b: patch_b.unwrap(),
            blocks,
            norm: norm.unwrap(),
            aligner_w1: aligner_w1.unwrap(),
            aligner_b1: aligner_b1.unwrap(),
            aligner_w2: aligner_w2.unwrap(),
            aligner_b2: aligner_b2.unwrap(),
            image_start: image_start.unwrap(),
            image_newline: image_newline.unwrap(),
            image_end: image_end.unwrap(),
        }))
    }

    pub fn encode_image(&self, img_bytes: &[u8]) -> Result<(Vec<u8>, usize)> {
        let (patches, nh, nw, n_llm_h, n_llm_w) = preprocess_image(img_bytes, &self.cfg)?;
        let n = nh * nw;
        let d = self.cfg.hidden_size;
        let heads = self.cfg.num_attention_heads;
        let hd = d / heads;
        let inter = self.cfg.intermediate_size;
        let patch_k = 3 * self.cfg.patch_size * self.cfg.patch_size;
        let cells = n_llm_h * n_llm_w;
        let span_tokens = n_llm_h * (n_llm_w + 1) + 2;
        let d_llm = self.llm_dim;
        let eps = 1e-6f32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let stream: CudaStream = std::ptr::null_mut();

        let mut d_patches = CudaBuf::new(patches.len() * 2).map_err(CudaFail)?;
        let patch_raw = unsafe { std::slice::from_raw_parts(patches.as_ptr() as *const u8, patches.len() * 2) };
        d_patches.copy_from(patch_raw, None).map_err(CudaFail)?;

        let d_x = CudaBuf::new(n * d * 2).map_err(CudaFail)?;
        let d_normed = CudaBuf::new(n * d * 2).map_err(CudaFail)?;
        let d_qkv = CudaBuf::new(n * 3 * d * 2).map_err(CudaFail)?;
        let d_attn = CudaBuf::new(n * d * 2).map_err(CudaFail)?;
        let d_gu = CudaBuf::new(n * 2 * inter * 2).map_err(CudaFail)?;
        let d_act = CudaBuf::new(n * inter * 2).map_err(CudaFail)?;
        let d_cos = CudaBuf::new(n * (hd / 2) * 4).map_err(CudaFail)?;
        let d_sin = CudaBuf::new(n * (hd / 2) * 4).map_err(CudaFail)?;

        unsafe {
            cuda_ops::rad_cuda_vis_gemm_bias_bf16(
                d_patches.ptr,
                self.patch_w.ptr,
                self.patch_b.ptr,
                d_x.ptr,
                n as i32,
                patch_k as i32,
                d as i32,
                0,
                stream,
            );
            cuda_ops::rad_cuda_vis_rope2d_table(
                d_cos.ptr,
                d_sin.ptr,
                nh as i32,
                nw as i32,
                self.cfg.rope_theta,
                stream,
            );
            for blk in &self.blocks {
                cuda_ops::rad_cuda_vis_rmsnorm_bf16(d_x.ptr, blk.norm1.ptr, d_normed.ptr, n as i32, d as i32, eps, stream);
                cuda_ops::rad_cuda_vis_gemm_bias_bf16(
                    d_normed.ptr,
                    blk.wqkv_w.ptr,
                    blk.wqkv_b.ptr,
                    d_qkv.ptr,
                    n as i32,
                    d as i32,
                    (3 * d) as i32,
                    0,
                    stream,
                );
                cuda_ops::rad_cuda_vis_qkv_rope_bf16(
                    d_qkv.ptr,
                    d_cos.ptr,
                    d_sin.ptr,
                    n as i32,
                    heads as i32,
                    hd as i32,
                    stream,
                );
                cuda_ops::rad_cuda_vis_attn_bf16(d_qkv.ptr, d_attn.ptr, n as i32, heads as i32, scale, stream);
                cuda_ops::rad_cuda_vis_gemm_bias_bf16(
                    d_attn.ptr,
                    blk.wo_w.ptr,
                    blk.wo_b.ptr,
                    d_x.ptr,
                    n as i32,
                    d as i32,
                    d as i32,
                    1,
                    stream,
                );
                cuda_ops::rad_cuda_vis_rmsnorm_bf16(d_x.ptr, blk.norm2.ptr, d_normed.ptr, n as i32, d as i32, eps, stream);
                cuda_ops::rad_cuda_vis_gemm_bias_bf16(
                    d_normed.ptr,
                    blk.mlp_w1.ptr,
                    std::ptr::null(),
                    d_gu.ptr,
                    n as i32,
                    d as i32,
                    (2 * inter) as i32,
                    0,
                    stream,
                );
                cuda_ops::rad_cuda_vis_swiglu_bf16(d_gu.ptr, d_act.ptr, n as i32, inter as i32, stream);
                cuda_ops::rad_cuda_vis_gemm_bias_bf16(
                    d_act.ptr,
                    blk.mlp_w2.ptr,
                    std::ptr::null(),
                    d_x.ptr,
                    n as i32,
                    inter as i32,
                    d as i32,
                    1,
                    stream,
                );
            }
            cuda_ops::rad_cuda_vis_rmsnorm_bf16(d_x.ptr, self.norm.ptr, d_normed.ptr, n as i32, d as i32, eps, stream);
        }

        let d_unfold = CudaBuf::new(cells * 9 * d * 2).map_err(CudaFail)?;
        let d_a1 = CudaBuf::new(cells * d_llm * 2).map_err(CudaFail)?;
        let d_a2 = CudaBuf::new(cells * d_llm * 2).map_err(CudaFail)?;
        let d_span = CudaBuf::new(span_tokens * d_llm * 2).map_err(CudaFail)?;

        unsafe {
            cuda_ops::rad_cuda_vis_unfold3x3_bf16(
                d_normed.ptr,
                d_unfold.ptr,
                nh as i32,
                nw as i32,
                n_llm_h as i32,
                n_llm_w as i32,
                d as i32,
                stream,
            );
            cuda_ops::rad_cuda_vis_gemm_bias_bf16(
                d_unfold.ptr,
                self.aligner_w1.ptr,
                self.aligner_b1.ptr,
                d_a1.ptr,
                cells as i32,
                (9 * d) as i32,
                d_llm as i32,
                0,
                stream,
            );
            cuda_ops::rad_cuda_vis_gelu_bf16(d_a1.ptr, (cells * d_llm) as i32, stream);
            cuda_ops::rad_cuda_vis_gemm_bias_bf16(
                d_a1.ptr,
                self.aligner_w2.ptr,
                self.aligner_b2.ptr,
                d_a2.ptr,
                cells as i32,
                d_llm as i32,
                d_llm as i32,
                0,
                stream,
            );
            cuda_ops::rad_cuda_vis_build_span_bf16(
                d_a2.ptr,
                self.image_start.ptr,
                self.image_newline.ptr,
                self.image_end.ptr,
                d_span.ptr,
                n_llm_h as i32,
                n_llm_w as i32,
                d_llm as i32,
                stream,
            );
        }
        rad_cuda::sync_device().map_err(CudaFail)?;
        let mut out_bytes = vec![0u8; span_tokens * d_llm * 2];
        d_span.copy_to_host(&mut out_bytes).map_err(CudaFail)?;
        Ok((out_bytes, span_tokens))
    }
}
