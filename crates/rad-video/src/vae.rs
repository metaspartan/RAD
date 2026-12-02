use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::H3VaeConfig;
use crate::dit::build_rope_3d;

struct VaeVitBlock {
    norm1: DevBuf,
    norm2: DevBuf,
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    to_out: GpuLinear,
    ff_in: GpuLinear,
    ff_out: GpuLinear,
    is_swiglu: bool,
    scale1: DevBuf,
    scale2: DevBuf,
}

pub struct H3Vae3D {
    pub cfg: H3VaeConfig,
    proj_in: GpuLinear,
    proj_out: GpuLinear,
    norm_out: DevBuf,
    d_reg: DevBuf,
    has_reg: bool,
    d_ones: DevBuf,
    blocks: Vec<VaeVitBlock>,
    stream: HipStream,
    scratch_seq: usize,
    scratch_ntok: usize,
    d_in: DevBuf,
    d_states: DevBuf,
    d_norm: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_attn: DevBuf,
    d_proj: DevBuf,
    d_ff: DevBuf,
    d_ff_act: DevBuf,
    d_xq: DevBuf,
    d_cos: DevBuf,
    d_sin: DevBuf,
    d_rgb: DevBuf,
    rope_key: Option<(usize, usize, usize, usize)>,
}

unsafe impl Send for H3Vae3D {}

impl H3Vae3D {
    pub fn load(path: &Path, prefer_q4: bool) -> Result<Self> {
        let cfg_path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).join("config.json")
        };
        let cfg = H3VaeConfig::from_json_file(&cfg_path);
        let src = WeightSource::open(path)?;
        let lin_fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let d = cfg.decoder_hidden();
        let proj_in = src.load_linear_first_of(&["decoder.proj_in.weight"], &["decoder.proj_in.bias"], LinearFormat::F32)?;
        let proj_out = src.load_linear_first_of(&["decoder.proj_out.weight"], &["decoder.proj_out.bias"], LinearFormat::F32)?;
        let norm_out = src
            .load_f32_dev_first(&["decoder.norm_out.weight"])
            .or_else(|_| upload_f32(&vec![1.0f32; d]))?;
        let n_reg = cfg.decoder_num_register_tokens;
        let reg_vec = if src.has_tensor("decoder.register_tokens") {
            src.load_f32("decoder.register_tokens")?
        } else {
            vec![0.0f32; n_reg.max(1) * d]
        };
        let has_reg = n_reg > 0 && reg_vec.len() >= n_reg * d;
        let d_reg = upload_f32(&reg_vec)?;
        let d_ones = upload_f32(&vec![1.0f32; cfg.decoder_attention_head_dim])?;
        let mut blocks = Vec::with_capacity(cfg.decoder_num_layers);
        for i in 0..cfg.decoder_num_layers {
            let p = format!("decoder.transformer_blocks.{i}");
            let norm1 = src.load_f32_dev_first(&[&format!("{p}.norm1.weight")]).or_else(|_| upload_f32(&vec![1.0f32; d]))?;
            let norm2 = src.load_f32_dev_first(&[&format!("{p}.norm2.weight")]).or_else(|_| upload_f32(&vec![1.0f32; d]))?;
            let to_q = src.load_linear_first_of(&[&format!("{p}.attn.to_q.weight")], &[&format!("{p}.attn.to_q.bias")], lin_fmt)?;
            let to_k = src.load_linear_first_of(&[&format!("{p}.attn.to_k.weight")], &[&format!("{p}.attn.to_k.bias")], lin_fmt)?;
            let to_v = src.load_linear_first_of(&[&format!("{p}.attn.to_v.weight")], &[&format!("{p}.attn.to_v.bias")], lin_fmt)?;
            let to_out = src.load_linear_first_of(&[&format!("{p}.attn.to_out.0.weight")], &[&format!("{p}.attn.to_out.0.bias")], lin_fmt)?;
            let ff_in = src.load_linear_first_of(&[&format!("{p}.ff.net.0.proj.weight")], &[&format!("{p}.ff.net.0.proj.bias")], lin_fmt)?;
            let ff_out = src.load_linear_first_of(&[&format!("{p}.ff.net.2.weight")], &[&format!("{p}.ff.net.2.bias")], lin_fmt)?;
            let is_swiglu = ff_in.n_out == ff_out.n_in * 2;
            let scale1 = src.load_f32_dev_first(&[&format!("{p}.scale1")]).or_else(|_| upload_f32(&vec![1.0f32; d]))?;
            let scale2 = src.load_f32_dev_first(&[&format!("{p}.scale2")]).or_else(|_| upload_f32(&vec![1.0f32; d]))?;
            blocks.push(VaeVitBlock { norm1, norm2, to_q, to_k, to_v, to_out, ff_in, ff_out, is_swiglu, scale1, scale2 });
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipStreamCreate failed rc={rc}"));
            }
        }
        Ok(Self {
            cfg,
            proj_in,
            proj_out,
            norm_out,
            d_reg,
            has_reg,
            d_ones,
            blocks,
            stream,
            scratch_seq: 0,
            scratch_ntok: 0,
            d_in: dev_alloc(16)?,
            d_states: dev_alloc(16)?,
            d_norm: dev_alloc(16)?,
            d_q: dev_alloc(16)?,
            d_k: dev_alloc(16)?,
            d_v: dev_alloc(16)?,
            d_attn: dev_alloc(16)?,
            d_proj: dev_alloc(16)?,
            d_ff: dev_alloc(16)?,
            d_ff_act: dev_alloc(16)?,
            d_xq: dev_alloc(16)?,
            d_cos: dev_alloc(16)?,
            d_sin: dev_alloc(16)?,
            d_rgb: dev_alloc(16)?,
            rope_key: None,
        })
    }

    fn ensure_scratch(&mut self, seq: usize, n_tok: usize) -> Result<()> {
        let d = self.cfg.decoder_hidden();
        let ff_max = self.blocks.iter().map(|b| b.ff_in.n_out).max().unwrap_or(d * self.cfg.decoder_ffn_mult);
        let ff_inner = self.blocks.iter().map(|b| b.ff_out.n_in).max().unwrap_or(d * self.cfg.decoder_ffn_mult);
        if seq > self.scratch_seq {
            let max_q8 = d.max(ff_max).max(ff_inner);
            self.d_states = dev_alloc(seq * d * 4)?;
            self.d_norm = dev_alloc(seq * d * 4)?;
            self.d_q = dev_alloc(seq * d * 4)?;
            self.d_k = dev_alloc(seq * d * 4)?;
            self.d_v = dev_alloc(seq * d * 4)?;
            self.d_attn = dev_alloc(seq * d * 4)?;
            self.d_proj = dev_alloc(seq * d * 4)?;
            self.d_ff = dev_alloc(seq * ff_max * 4)?;
            self.d_ff_act = dev_alloc(seq * ff_inner * 4)?;
            self.d_xq = dev_alloc(seq * (max_q8 / 32).max(1) * 36)?;
            self.d_cos = dev_alloc(seq * (self.cfg.decoder_attention_head_dim / 2) * 4)?;
            self.d_sin = dev_alloc(seq * (self.cfg.decoder_attention_head_dim / 2) * 4)?;
            self.scratch_seq = seq;
            self.rope_key = None;
        }
        if n_tok > self.scratch_ntok {
            let c = self.cfg.latent_channels;
            let out_dim = self.proj_out.n_out;
            self.d_in = dev_alloc(n_tok * c * 4)?;
            self.d_rgb = dev_alloc(n_tok * out_dim * 4)?;
            self.scratch_ntok = n_tok;
        }
        Ok(())
    }

    pub fn decode_frames(
        &mut self,
        latents: &[f32],
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<(Vec<Vec<u8>>, usize, usize)> {
        let c = self.cfg.latent_channels;
        let n_tok = f_lat * h_lat * w_lat;
        let mut tok_in = vec![0.0f32; n_tok * c];
        for t in 0..f_lat {
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let tidx = (t * h_lat + y) * w_lat + x;
                    for ch in 0..c {
                        let v = latents[(((ch * f_lat + t) * h_lat + y) * w_lat) + x];
                        let mean = self.cfg.latents_mean.get(ch).copied().unwrap_or(0.0);
                        let std = self.cfg.latents_std.get(ch).copied().unwrap_or(1.0);
                        tok_in[tidx * c + ch] = v * std + mean;
                    }
                }
            }
        }

        let d = self.cfg.decoder_hidden();
        let nh = self.cfg.decoder_num_attention_heads as i32;
        let hd = self.cfg.decoder_attention_head_dim as i32;
        let n_reg = self.cfg.decoder_num_register_tokens;
        let seq = n_reg + n_tok;
        self.ensure_scratch(seq, n_tok)?;
        let s = self.stream;

        let rkey = (f_lat, h_lat, w_lat, n_reg);
        if self.rope_key != Some(rkey) {
            let (cos, sin) = build_rope_3d(f_lat, h_lat, w_lat, n_reg, self.cfg.decoder_attention_head_dim, self.cfg.decoder_rope_theta);
            let cos_raw = unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) };
            let sin_raw = unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) };
            dev_copy_from(&mut self.d_cos, cos_raw, Some(s))?;
            dev_copy_from(&mut self.d_sin, sin_raw, Some(s))?;
            self.rope_key = Some(rkey);
        }

        let in_raw = unsafe { std::slice::from_raw_parts(tok_in.as_ptr() as *const u8, tok_in.len() * 4) };
        dev_copy_from(&mut self.d_in, in_raw, Some(s))?;
        if self.has_reg {
            let rc = unsafe {
                rad_hip::hipMemcpyAsync(
                    self.d_states.ptr,
                    self.d_reg.ptr,
                    n_reg * d * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    s,
                )
            };
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipMemcpyAsync reg_tokens failed rc={rc}"));
            }
        }
        let vid_ptr = unsafe { (self.d_states.ptr as *mut f32).add(n_reg * d) };
        self.proj_in.matmul(s, self.d_in.ptr as *const f32, self.d_xq.ptr, vid_ptr, n_tok)?;

        for blk in &self.blocks {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.d_states.ptr as *const f32, blk.norm1.ptr as *const f32, self.d_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.decoder_norm_eps, 0.0);
                ops::rad_quantize_q8_1(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, d as i32, seq as i32);
            }
            blk.to_q.matmul_prequant(s, self.d_xq.ptr, self.d_norm.ptr as *const f32, self.d_q.ptr as *mut f32, seq)?;
            blk.to_k.matmul_prequant(s, self.d_xq.ptr, self.d_norm.ptr as *const f32, self.d_k.ptr as *mut f32, seq)?;
            blk.to_v.matmul_prequant(s, self.d_xq.ptr, self.d_norm.ptr as *const f32, self.d_v.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(s, self.d_q.ptr as *mut f32, self.d_k.ptr as *mut f32, self.d_ones.ptr as *const f32, self.d_ones.ptr as *const f32, self.d_cos.ptr as *const f32, self.d_sin.ptr as *const f32, seq as i32, nh, hd, self.cfg.decoder_norm_eps);
                ops_ext::rad_flux_bidir_attn(s, self.d_q.ptr as *const f32, self.d_k.ptr as *const f32, self.d_v.ptr as *const f32, self.d_attn.ptr as *mut f32, seq as i32, nh, hd);
            }
            blk.to_out.matmul(s, self.d_attn.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, self.d_states.ptr as *mut f32, self.d_proj.ptr as *const f32, std::ptr::null(), blk.scale1.ptr as *const f32, d as i32, seq as i32);
                ops_ext::rad_llm_rmsnorm(s, self.d_states.ptr as *const f32, blk.norm2.ptr as *const f32, self.d_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.decoder_norm_eps, 0.0);
            }
            blk.ff_in.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_ff.ptr as *mut f32, seq)?;
            if blk.is_swiglu {
                let need_q8 = matches!(blk.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
                unsafe { ops_ext::rad_flux_swiglu_split(s, self.d_ff.ptr as *const f32, self.d_ff_act.ptr as *mut f32, self.d_xq.ptr, blk.ff_out.n_in as i32, seq as i32, need_q8); }
                if need_q8 != 0 {
                    blk.ff_out.matmul_prequant(s, self.d_xq.ptr, self.d_ff_act.ptr as *const f32, self.d_proj.ptr as *mut f32, seq)?;
                } else {
                    blk.ff_out.matmul(s, self.d_ff_act.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, seq)?;
                }
            } else {
                unsafe { ops_ext::rad_flux_silu(s, self.d_ff.ptr as *const f32, self.d_ff_act.ptr as *mut f32, (seq * blk.ff_out.n_in) as i32); }
                blk.ff_out.matmul(s, self.d_ff_act.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, seq)?;
            }
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, self.d_states.ptr as *mut f32, self.d_proj.ptr as *const f32, std::ptr::null(), blk.scale2.ptr as *const f32, d as i32, seq as i32);
            }
        }

        let out_dim = self.proj_out.n_out;
        let vid_src = unsafe { (self.d_states.ptr as *const f32).add(n_reg * d) };
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, vid_src, self.norm_out.ptr as *const f32, self.d_norm.ptr as *mut f32, d as i32, n_tok as i32, self.cfg.decoder_norm_eps, 0.0);
        }
        self.proj_out.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_rgb.ptr as *mut f32, n_tok)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let mut h_rgb = vec![0.0f32; n_tok * out_dim];
        let raw = unsafe { std::slice::from_raw_parts_mut(h_rgb.as_mut_ptr() as *mut u8, h_rgb.len() * 4) };
        dev_copy_to_host(&self.d_rgb, raw)?;

        let sd = self.cfg.spatial_downsample;
        let td = self.cfg.temporal_downsample;
        let out_h = h_lat * sd;
        let out_w = w_lat * sd;
        let out_f = f_lat * td;
        let mut frames = vec![vec![0u8; out_h * out_w * 3]; out_f];
        let expected_patch = td * sd * sd * 3;
        if out_dim >= expected_patch {
            for ft in 0..f_lat {
                for yh in 0..h_lat {
                    for xw in 0..w_lat {
                        let tidx = (ft * h_lat + yh) * w_lat + xw;
                        let p = &h_rgb[tidx * out_dim..(tidx + 1) * out_dim];
                        for dt in 0..td {
                            let fidx = ft * td + dt;
                            for dy in 0..sd {
                                let py = yh * sd + dy;
                                for dx in 0..sd {
                                    let px = xw * sd + dx;
                                    let base = ((dt * sd + dy) * sd + dx) * 3;
                                    let off = (py * out_w + px) * 3;
                                    for ch in 0..3 {
                                        let v = (p[base + ch] * 0.5 + 0.5).clamp(0.0, 1.0);
                                        frames[fidx][off + ch] = (v * 255.0).round() as u8;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok((frames, out_w, out_h))
    }
}
