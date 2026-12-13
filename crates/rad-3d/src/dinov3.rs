use std::path::Path;
use anyhow::{bail, Context, Result};
use image::imageops::FilterType;
use rad_core::arch::ops_ext::{
    rad_3d_gelu, rad_3d_layernorm_adaln, rad_3d_rope2d, rad_flux_bidir_attn,
    rad_flux_gated_res_add, rad_llm_act_mul_q8,
};
use rad_core::weights::{upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use crate::gpu_util::{dev_alloc, hip_memcpy_d2h, hip_stream_sync};

struct DinoBlock {
    norm1_w: DevBuf,
    norm1_b: DevBuf,
    norm2_w: DevBuf,
    norm2_b: DevBuf,
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    o_proj: GpuLinear,
    ls1: DevBuf,
    ls2: DevBuf,
    mlp_gate: Option<GpuLinear>,
    mlp_up: GpuLinear,
    mlp_down: GpuLinear,
}

pub struct DinoV3Encoder {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub num_registers: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub inter_size: usize,
    cls_token: Vec<f32>,
    register_tokens: Vec<f32>,
    patch_weight: Vec<f32>,
    patch_bias: Vec<f32>,
    blocks: Vec<DinoBlock>,
    norm_w: DevBuf,
    norm_b: DevBuf,
}

impl DinoV3Encoder {
    pub fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path).with_context(|| format!("open dinov3 {}", path.display()))?;
        let patch_sh = src.tensor_shape("embeddings.patch_embeddings.weight")?;
        if patch_sh.len() != 4 {
            bail!("unexpected dinov3 patch_embeddings shape: {:?}", patch_sh);
        }
        let hidden_size = patch_sh[0];
        let patch_size = patch_sh[2];
        let reg_sh = src.tensor_shape("embeddings.register_tokens").unwrap_or_else(|_| vec![1, 0, hidden_size]);
        let num_registers = if reg_sh.len() >= 2 { reg_sh[1] } else { 0 };
        let head_dim = 64;
        let num_heads = hidden_size / head_dim;

        let mut num_layers = 0usize;
        while src.has_tensor(&format!("layer.{num_layers}.norm1.weight")) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("no dinov3 layers found in {}", path.display());
        }

        let up_sh = src.tensor_shape("layer.0.mlp.up_proj.weight")?;
        let inter_size = up_sh[0];

        let cls_token = src.load_f32("embeddings.cls_token")?;
        let register_tokens = if num_registers > 0 {
            src.load_f32("embeddings.register_tokens")?
        } else {
            Vec::new()
        };
        let patch_weight = src.load_f32("embeddings.patch_embeddings.weight")?;
        let patch_bias = src.load_f32("embeddings.patch_embeddings.bias")?;

        let lin_fmt = LinearFormat::Q8_0;
        let mut blocks = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("layer.{i}");
            let norm1_w = upload_f32(&src.load_f32(&format!("{p}.norm1.weight"))?)?;
            let norm1_b = upload_f32(&src.load_f32(&format!("{p}.norm1.bias"))?)?;
            let norm2_w = upload_f32(&src.load_f32(&format!("{p}.norm2.weight"))?)?;
            let norm2_b = upload_f32(&src.load_f32(&format!("{p}.norm2.bias"))?)?;
            let q_proj = src.load_linear_gpu(&format!("{p}.attention.q_proj.weight"), Some(&format!("{p}.attention.q_proj.bias")), lin_fmt)?;
            let k_bias_name = format!("{p}.attention.k_proj.bias");
            let k_proj = src.load_linear_gpu(
                &format!("{p}.attention.k_proj.weight"),
                if src.has_tensor(&k_bias_name) { Some(k_bias_name.as_str()) } else { None },
                lin_fmt,
            )?;
            let v_proj = src.load_linear_gpu(&format!("{p}.attention.v_proj.weight"), Some(&format!("{p}.attention.v_proj.bias")), lin_fmt)?;
            let o_proj = src.load_linear_gpu(&format!("{p}.attention.o_proj.weight"), Some(&format!("{p}.attention.o_proj.bias")), lin_fmt)?;
            let ls1 = upload_f32(&src.load_f32(&format!("{p}.layer_scale1.lambda1"))?)?;
            let ls2 = upload_f32(&src.load_f32(&format!("{p}.layer_scale2.lambda1"))?)?;
            let gate_w = format!("{p}.mlp.gate_proj.weight");
            let mlp_gate = if src.has_tensor(&gate_w) {
                let gate_b = format!("{p}.mlp.gate_proj.bias");
                Some(src.load_linear_gpu(
                    &gate_w,
                    if src.has_tensor(&gate_b) { Some(gate_b.as_str()) } else { None },
                    lin_fmt,
                )?)
            } else {
                None
            };
            let mlp_up = src.load_linear_gpu(&format!("{p}.mlp.up_proj.weight"), Some(&format!("{p}.mlp.up_proj.bias")), lin_fmt)?;
            let mlp_down = src.load_linear_gpu(&format!("{p}.mlp.down_proj.weight"), Some(&format!("{p}.mlp.down_proj.bias")), lin_fmt)?;
            blocks.push(DinoBlock {
                norm1_w,
                norm1_b,
                norm2_w,
                norm2_b,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                ls1,
                ls2,
                mlp_gate,
                mlp_up,
                mlp_down,
            });
        }
        let norm_w = upload_f32(&src.load_f32("norm.weight")?)?;
        let norm_b = upload_f32(&src.load_f32("norm.bias")?)?;
        eprintln!(
            "[rad-3d] DINOv3 loaded: layers={}, hidden={}, heads={}, inter={}, gated={}",
            blocks.len(),
            hidden_size,
            num_heads,
            inter_size,
            blocks[0].mlp_gate.is_some()
        );
        Ok(Self {
            hidden_size,
            num_heads,
            head_dim,
            patch_size,
            num_registers,
            rope_theta: 100.0,
            eps: 1e-5,
            inter_size,
            cls_token,
            register_tokens,
            patch_weight,
            patch_bias,
            blocks,
            norm_w,
            norm_b,
        })
    }

    pub fn preprocess_image(img_bytes: &[u8], image_size: usize, premultiply_black: bool) -> Result<Vec<f32>> {
        let dyn_img = image::load_from_memory(img_bytes).context("decode input image for 3D")?;
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut has_alpha = false;
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
        for y in 0..h {
            for x in 0..w {
                let a = rgba.get_pixel(x, y)[3];
                if a < 250 {
                    has_alpha = true;
                }
                if a > 204 {
                    if x < min_x { min_x = x; }
                    if y < min_y { min_y = y; }
                    if x > max_x { max_x = x; }
                    if y > max_y { max_y = y; }
                }
            }
        }
        let cropped = if has_alpha && max_x > min_x && max_y > min_y {
            let bw = max_x - min_x + 1;
            let bh = max_y - min_y + 1;
            let side = bw.max(bh);
            let cx = (min_x + max_x) as i32 / 2;
            let cy = (min_y + max_y) as i32 / 2;
            let x0 = cx - (side as i32) / 2;
            let y0 = cy - (side as i32) / 2;
            let mut sq = image::RgbaImage::from_pixel(side, side, image::Rgba([0, 0, 0, 0]));
            for sy in 0..side {
                let src_y = y0 + sy as i32;
                if src_y < 0 || src_y >= h as i32 {
                    continue;
                }
                for sx in 0..side {
                    let src_x = x0 + sx as i32;
                    if src_x < 0 || src_x >= w as i32 {
                        continue;
                    }
                    sq.put_pixel(sx, sy, *rgba.get_pixel(src_x as u32, src_y as u32));
                }
            }
            sq
        } else {
            rgba
        };
        let mut rgb_img = image::RgbImage::new(cropped.width(), cropped.height());
        for (x, y, p) in cropped.enumerate_pixels() {
            let af = if has_alpha { p[3] as f32 / 255.0 } else { 1.0 };
            let bg = if premultiply_black { 0.0 } else { 255.0 };
            let r = (p[0] as f32 * af + bg * (1.0 - af)).clamp(0.0, 255.0) as u8;
            let g = (p[1] as f32 * af + bg * (1.0 - af)).clamp(0.0, 255.0) as u8;
            let b = (p[2] as f32 * af + bg * (1.0 - af)).clamp(0.0, 255.0) as u8;
            rgb_img.put_pixel(x, y, image::Rgb([r, g, b]));
        }
        let resized = image::imageops::resize(&rgb_img, image_size as u32, image_size as u32, FilterType::Lanczos3);
        let mean = [0.485f32, 0.456f32, 0.406f32];
        let std = [0.229f32, 0.224f32, 0.225f32];
        let mut chw = vec![0.0f32; 3 * image_size * image_size];
        for y in 0..image_size {
            for x in 0..image_size {
                let p = resized.get_pixel(x as u32, y as u32);
                for c in 0..3 {
                    chw[c * image_size * image_size + y * image_size + x] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
                }
            }
        }
        Ok(chw)
    }

    fn build_rope_2d(&self, gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
        let qd = self.head_dim / 4;
        let inv_freq: Vec<f32> = (0..qd)
            .map(|k| 1.0f32 / self.rope_theta.powf((4.0 * k as f32) / (self.head_dim as f32)))
            .collect();
        let n_patch = gh * gw;
        let mut cos_tbl = vec![0.0f32; n_patch * self.head_dim];
        let mut sin_tbl = vec![0.0f32; n_patch * self.head_dim];
        let two_pi = 2.0f32 * std::f32::consts::PI;
        for py in 0..gh {
            let cy = ((py as f32 + 0.5) / gh as f32) * 2.0 - 1.0;
            for px in 0..gw {
                let cx = ((px as f32 + 0.5) / gw as f32) * 2.0 - 1.0;
                let base = (py * gw + px) * self.head_dim;
                for k in 0..qd {
                    let ay = two_pi * cy * inv_freq[k];
                    let ax = two_pi * cx * inv_freq[k];
                    let (sy, cyv) = ay.sin_cos();
                    let (sx, cxv) = ax.sin_cos();
                    cos_tbl[base + k] = cyv;
                    sin_tbl[base + k] = sy;
                    cos_tbl[base + qd + k] = cxv;
                    sin_tbl[base + qd + k] = sx;
                    cos_tbl[base + 2 * qd + k] = cyv;
                    sin_tbl[base + 2 * qd + k] = sy;
                    cos_tbl[base + 3 * qd + k] = cxv;
                    sin_tbl[base + 3 * qd + k] = sx;
                }
            }
        }
        (cos_tbl, sin_tbl)
    }

    pub fn encode(
        &self,
        stream: HipStream,
        img_bytes: &[u8],
        image_size: usize,
        premultiply_black: bool,
        multi_layers_1idx: Option<&[usize]>,
        use_learned_final_norm: bool,
    ) -> Result<(DevBuf, usize, usize)> {
        let chw = Self::preprocess_image(img_bytes, image_size, premultiply_black)?;
        let ps = self.patch_size;
        let gh = image_size / ps;
        let gw = image_size / ps;
        let n_patch = gh * gw;
        let n_prefix = 1 + self.num_registers;
        let n_tokens = n_prefix + n_patch;
        let d = self.hidden_size;

        let mut tokens_h = vec![0.0f32; n_tokens * d];
        tokens_h[..d].copy_from_slice(&self.cls_token[..d]);
        if self.num_registers > 0 {
            tokens_h[d..n_prefix * d].copy_from_slice(&self.register_tokens[..self.num_registers * d]);
        }
        let p_in = 3 * ps * ps;
        let mut patches_flat = vec![0.0f32; n_patch * p_in];
        for py in 0..gh {
            for px in 0..gw {
                let row = (py * gw + px) * p_in;
                for c in 0..3 {
                    for ky in 0..ps {
                        let iy = py * ps + ky;
                        for kx in 0..ps {
                            let ix = px * ps + kx;
                            patches_flat[row + (c * ps + ky) * ps + kx] = chw[c * image_size * image_size + iy * image_size + ix];
                        }
                    }
                }
            }
        }
        for p in 0..n_patch {
            let xrow = &patches_flat[p * p_in..(p + 1) * p_in];
            let out_row = &mut tokens_h[(n_prefix + p) * d..(n_prefix + p + 1) * d];
            for co in 0..d {
                let wrow = &self.patch_weight[co * p_in..(co + 1) * p_in];
                let mut acc = self.patch_bias[co];
                for k in 0..p_in {
                    acc += xrow[k] * wrow[k];
                }
                out_row[co] = acc;
            }
        }

        let (cos_h, sin_h) = self.build_rope_2d(gh, gw);
        let d_cos = upload_f32(&cos_h)?;
        let d_sin = upload_f32(&sin_h)?;
        let d_x = upload_f32(&tokens_h)?;
        let d_norm = dev_alloc(n_tokens * d * 4)?;
        let d_q = dev_alloc(n_tokens * d * 4)?;
        let d_k = dev_alloc(n_tokens * d * 4)?;
        let d_v = dev_alloc(n_tokens * d * 4)?;
        let d_attn = dev_alloc(n_tokens * d * 4)?;
        let d_proj = dev_alloc(n_tokens * d * 4)?;
        let d_up = dev_alloc(n_tokens * self.inter_size * 4)?;
        let d_gate = dev_alloc(n_tokens * self.inter_size * 4)?;
        let d_ff = dev_alloc(n_tokens * d * 4)?;
        let d_q8 = dev_alloc(n_tokens * (d.max(self.inter_size) / 32) * 40 + 1024)?;

        let mut captured: Vec<Vec<f32>> = Vec::new();
        let d_tmp_out = dev_alloc(n_tokens * d * 4)?;

        for (li, blk) in self.blocks.iter().enumerate() {
            unsafe {
                rad_3d_layernorm_adaln(
                    stream,
                    d_x.ptr as *const f32,
                    blk.norm1_w.ptr as *const f32,
                    blk.norm1_b.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_norm.ptr as *mut f32,
                    n_tokens as i32,
                    d as i32,
                    self.eps,
                    0,
                );
            }
            blk.q_proj.matmul(stream, d_norm.ptr as *const f32, d_q8.ptr, d_q.ptr as *mut f32, n_tokens)?;
            blk.k_proj.matmul(stream, d_norm.ptr as *const f32, d_q8.ptr, d_k.ptr as *mut f32, n_tokens)?;
            blk.v_proj.matmul(stream, d_norm.ptr as *const f32, d_q8.ptr, d_v.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_3d_rope2d(
                    stream,
                    d_q.ptr as *mut f32,
                    d_k.ptr as *mut f32,
                    d_cos.ptr as *const f32,
                    d_sin.ptr as *const f32,
                    n_tokens as i32,
                    n_prefix as i32,
                    self.num_heads as i32,
                    self.head_dim as i32,
                );
                rad_flux_bidir_attn(
                    stream,
                    d_q.ptr as *const f32,
                    d_k.ptr as *const f32,
                    d_v.ptr as *const f32,
                    d_attn.ptr as *mut f32,
                    n_tokens as i32,
                    self.num_heads as i32,
                    self.head_dim as i32,
                );
            }
            blk.o_proj.matmul(stream, d_attn.ptr as *const f32, d_q8.ptr, d_proj.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_flux_gated_res_add(
                    stream,
                    d_x.ptr as *mut f32,
                    d_proj.ptr as *const f32,
                    std::ptr::null(),
                    blk.ls1.ptr as *const f32,
                    d as i32,
                    n_tokens as i32,
                );
                rad_3d_layernorm_adaln(
                    stream,
                    d_x.ptr as *const f32,
                    blk.norm2_w.ptr as *const f32,
                    blk.norm2_b.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_norm.ptr as *mut f32,
                    n_tokens as i32,
                    d as i32,
                    self.eps,
                    0,
                );
            }
            if let Some(ref gate_lin) = blk.mlp_gate {
                gate_lin.matmul(stream, d_norm.ptr as *const f32, d_q8.ptr, d_gate.ptr as *mut f32, n_tokens)?;
                blk.mlp_up.matmul(stream, d_norm.ptr as *const f32, d_q8.ptr, d_up.ptr as *mut f32, n_tokens)?;
                unsafe {
                    rad_llm_act_mul_q8(
                        stream,
                        d_gate.ptr as *const f32,
                        d_up.ptr as *const f32,
                        d_up.ptr as *mut f32,
                        std::ptr::null_mut(),
                        self.inter_size as i32,
                        n_tokens as i32,
                        0,
                        0,
                    );
                }
            } else {
                blk.mlp_up.matmul(stream, d_norm.ptr as *const f32, d_q8.ptr, d_up.ptr as *mut f32, n_tokens)?;
                unsafe {
                    rad_3d_gelu(stream, d_up.ptr as *const f32, d_up.ptr as *mut f32, (n_tokens * self.inter_size) as i32, 0);
                }
            }
            blk.mlp_down.matmul(stream, d_up.ptr as *const f32, d_q8.ptr, d_ff.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_flux_gated_res_add(
                    stream,
                    d_x.ptr as *mut f32,
                    d_ff.ptr as *const f32,
                    std::ptr::null(),
                    blk.ls2.ptr as *const f32,
                    d as i32,
                    n_tokens as i32,
                );
            }

            if let Some(layers) = multi_layers_1idx {
                let depth_1 = li + 1;
                if layers.contains(&depth_1) {
                    unsafe {
                        rad_3d_layernorm_adaln(
                            stream,
                            d_x.ptr as *const f32,
                            self.norm_w.ptr as *const f32,
                            self.norm_b.ptr as *const f32,
                            std::ptr::null(),
                            std::ptr::null(),
                            d_tmp_out.ptr as *mut f32,
                            n_tokens as i32,
                            d as i32,
                            self.eps,
                            0,
                        );
                    }
                    hip_stream_sync(stream)?;
                    let mut host = vec![0.0f32; n_tokens * d];
                    hip_memcpy_d2h(host.as_mut_ptr() as *mut u8, d_tmp_out.ptr, host.len() * 4)?;
                    captured.push(host);
                }
            }
        }

        if let Some(layers) = multi_layers_1idx {
            let n_cap = captured.len();
            if n_cap != layers.len() {
                bail!("dinov3 captured {} layers, expected {}", n_cap, layers.len());
            }
            let out_dim = d * n_cap;
            let mut cat = vec![0.0f32; n_tokens * out_dim];
            for t in 0..n_tokens {
                for (ci, feat) in captured.iter().enumerate() {
                    let dst = t * out_dim + ci * d;
                    let src_s = t * d;
                    cat[dst..dst + d].copy_from_slice(&feat[src_s..src_s + d]);
                }
            }
            let out_dev = upload_f32(&cat)?;
            return Ok((out_dev, n_tokens, out_dim));
        }

        let d_out = dev_alloc(n_tokens * d * 4)?;
        unsafe {
            rad_3d_layernorm_adaln(
                stream,
                d_x.ptr as *const f32,
                if use_learned_final_norm { self.norm_w.ptr as *const f32 } else { std::ptr::null() },
                if use_learned_final_norm { self.norm_b.ptr as *const f32 } else { std::ptr::null() },
                std::ptr::null(),
                std::ptr::null(),
                d_out.ptr as *mut f32,
                n_tokens as i32,
                d as i32,
                self.eps,
                0,
            );
        }
        hip_stream_sync(stream)?;
        Ok((d_out, n_tokens, d))
    }
}
