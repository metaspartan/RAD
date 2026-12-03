use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::H3TransformerConfig;

fn hash_f32_slice(data: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let step = (bytes.len() / 256).max(1);
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x100000001b3);
        i += step;
    }
    h ^ (bytes.len() as u64)
}

struct H3AttnBlock {
    norm1: DevBuf,
    norm2: DevBuf,
    adaln: Option<GpuLinear>,
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    to_out: GpuLinear,
    norm_q: DevBuf,
    norm_k: DevBuf,
    ff_in: GpuLinear,
    ff_out: GpuLinear,
    is_swiglu: bool,
}

pub struct H3DiT {
    pub cfg: H3TransformerConfig,
    proj_in: GpuLinear,
    proj_out: GpuLinear,
    ctx_emb: GpuLinear,
    time_lin1: GpuLinear,
    time_lin2: GpuLinear,
    refiner_blocks: Vec<H3AttnBlock>,
    refiner_final_norm: Option<DevBuf>,
    blocks: Vec<H3AttnBlock>,
    norm_out: DevBuf,
    norm_out_lin: GpuLinear,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_mod6: DevBuf,
    buf_mod6_all: DevBuf,
    buf_norm_out_mod: DevBuf,
    scratch_cap: usize,
    buf_states: DevBuf,
    buf_vid_proj: DevBuf,
    buf_norm: DevBuf,
    buf_q: DevBuf,
    buf_k: DevBuf,
    buf_v: DevBuf,
    buf_attn: DevBuf,
    buf_proj: DevBuf,
    buf_ff_in: DevBuf,
    buf_ff_act: DevBuf,
    buf_ff_out: DevBuf,
    buf_xq: DevBuf,
    buf_cos: DevBuf,
    buf_sin: DevBuf,
    buf_out_patch: DevBuf,
    buf_lat_patch: DevBuf,
    buf_vel_cond: DevBuf,
    buf_txt_cache: DevBuf,
    buf_uncond_cache: DevBuf,
    rope_cache_key: Option<(usize, usize, usize, usize)>,
    txt_cache_key: Option<(usize, u64)>,
    uncond_cache_key: Option<(usize, u64)>,
    step_cache_key: Option<(u32, usize)>,
}

unsafe impl Send for H3DiT {}

fn load_h3_block(
    src: &WeightSource,
    prefix: &str,
    with_adaln: bool,
    hidden: usize,
    hd: usize,
    lin_fmt: LinearFormat,
) -> Result<H3AttnBlock> {
    let norm1 = src
        .load_f32_dev_first(&[&format!("{prefix}.norm1.weight")])
        .or_else(|_| upload_f32(&vec![1.0f32; hidden]))?;
    let norm2 = src
        .load_f32_dev_first(&[&format!("{prefix}.norm2.weight")])
        .or_else(|_| upload_f32(&vec![1.0f32; hidden]))?;
    let adaln = if with_adaln {
        Some(src.load_linear_first_of(
            &[&format!("{prefix}.adaln_proj.linear.weight"), &format!("{prefix}.adaln_proj.weight")],
            &[&format!("{prefix}.adaln_proj.linear.bias"), &format!("{prefix}.adaln_proj.bias")],
            LinearFormat::Bf16,
        )?)
    } else {
        None
    };
    let to_q = src.load_linear_first_of(&[&format!("{prefix}.attn.to_q.weight")], &[&format!("{prefix}.attn.to_q.bias")], lin_fmt)?;
    let to_k = src.load_linear_first_of(&[&format!("{prefix}.attn.to_k.weight")], &[&format!("{prefix}.attn.to_k.bias")], lin_fmt)?;
    let to_v = src.load_linear_first_of(&[&format!("{prefix}.attn.to_v.weight")], &[&format!("{prefix}.attn.to_v.bias")], lin_fmt)?;
    let to_out = src.load_linear_first_of(&[&format!("{prefix}.attn.to_out.0.weight"), &format!("{prefix}.attn.to_out.weight")], &[&format!("{prefix}.attn.to_out.0.bias")], lin_fmt)?;
    let norm_q = src
        .load_f32_dev_first(&[&format!("{prefix}.attn.norm_q.weight")])
        .or_else(|_| upload_f32(&vec![1.0f32; hd]))?;
    let norm_k = src
        .load_f32_dev_first(&[&format!("{prefix}.attn.norm_k.weight")])
        .or_else(|_| upload_f32(&vec![1.0f32; hd]))?;
    let ff_in = src.load_linear_first_of(&[&format!("{prefix}.ff.net.0.proj.weight")], &[&format!("{prefix}.ff.net.0.proj.bias")], lin_fmt)?;
    let ff_out = src.load_linear_first_of(&[&format!("{prefix}.ff.net.2.weight")], &[&format!("{prefix}.ff.net.2.bias")], lin_fmt)?;
    let is_swiglu = ff_in.n_out == ff_out.n_in * 2;
    Ok(H3AttnBlock { norm1, norm2, adaln, to_q, to_k, to_v, to_out, norm_q, norm_k, ff_in, ff_out, is_swiglu })
}

pub fn sinusoidal_t_embed(t_scaled: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_max = (10000.0f32).ln();
    for i in 0..half {
        let freq = (-log_max * (i as f32) / (half.max(1) as f32)).exp();
        let ang = t_scaled * freq;
        out[i] = ang.cos();
        out[half + i] = ang.sin();
    }
    out
}

pub fn build_rope_3d(
    f_lat: usize,
    hp: usize,
    wp: usize,
    txt_len: usize,
    hd: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let d_t = half / 3;
    let d_h = half / 3;
    let d_w = half - d_t - d_h;
    let vid_len = f_lat * hp * wp;
    let total = txt_len + vid_len;
    let mut cos = vec![1.0f32; total * half];
    let mut sin = vec![0.0f32; total * half];
    let mut inv_t = vec![0.0f32; d_t];
    let mut inv_h = vec![0.0f32; d_h];
    let mut inv_w = vec![0.0f32; d_w];
    for i in 0..d_t { inv_t[i] = 1.0 / theta.powf((2 * i) as f32 / (2 * d_t).max(1) as f32); }
    for i in 0..d_h { inv_h[i] = 1.0 / theta.powf((2 * i) as f32 / (2 * d_h).max(1) as f32); }
    for i in 0..d_w { inv_w[i] = 1.0 / theta.powf((2 * i) as f32 / (2 * d_w).max(1) as f32); }
    for ti in 0..txt_len {
        let p = ti as f32;
        let base = ti * half;
        for i in 0..d_t { let a = p * inv_t[i]; cos[base + i] = a.cos(); sin[base + i] = a.sin(); }
    }
    let mut idx = txt_len;
    for t in 0..f_lat {
        for y in 0..hp {
            for x in 0..wp {
                let base = idx * half;
                let ft = t as f32;
                let fy = y as f32;
                let fx = x as f32;
                for i in 0..d_t { let a = ft * inv_t[i]; cos[base + i] = a.cos(); sin[base + i] = a.sin(); }
                for i in 0..d_h { let a = fy * inv_h[i]; cos[base + d_t + i] = a.cos(); sin[base + d_t + i] = a.sin(); }
                for i in 0..d_w { let a = fx * inv_w[i]; cos[base + d_t + d_h + i] = a.cos(); sin[base + d_t + d_h + i] = a.sin(); }
                idx += 1;
            }
        }
    }
    (cos, sin)
}

pub fn patchify_3d(latents: &[f32], c: usize, f: usize, h: usize, w: usize, pt: usize, ph: usize, pw: usize) -> Vec<f32> {
    let ft = f / pt;
    let hp = h / ph;
    let wp = w / pw;
    let pdim = c * pt * ph * pw;
    let mut out = vec![0.0f32; ft * hp * wp * pdim];
    let mut tok = 0usize;
    for t0 in 0..ft {
        for y0 in 0..hp {
            for x0 in 0..wp {
                let mut k = 0usize;
                for ch in 0..c {
                    for dt in 0..pt {
                        for dy in 0..ph {
                            for dx in 0..pw {
                                let src_idx = (((ch * f + (t0 * pt + dt)) * h + (y0 * ph + dy)) * w) + (x0 * pw + dx);
                                out[tok * pdim + k] = latents[src_idx];
                                k += 1;
                            }
                        }
                    }
                }
                tok += 1;
            }
        }
    }
    out
}

pub fn unpatchify_3d(patches: &[f32], c: usize, f: usize, h: usize, w: usize, pt: usize, ph: usize, pw: usize) -> Vec<f32> {
    let ft = f / pt;
    let hp = h / ph;
    let wp = w / pw;
    let pdim = c * pt * ph * pw;
    let mut out = vec![0.0f32; c * f * h * w];
    let mut tok = 0usize;
    for t0 in 0..ft {
        for y0 in 0..hp {
            for x0 in 0..wp {
                let mut k = 0usize;
                for ch in 0..c {
                    for dt in 0..pt {
                        for dy in 0..ph {
                            for dx in 0..pw {
                                let dst_idx = (((ch * f + (t0 * pt + dt)) * h + (y0 * ph + dy)) * w) + (x0 * pw + dx);
                                out[dst_idx] = patches[tok * pdim + k];
                                k += 1;
                            }
                        }
                    }
                }
                tok += 1;
            }
        }
    }
    out
}

impl H3DiT {
    pub fn load(path: &Path, prefer_q4: bool) -> Result<Self> {
        let cfg_path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).join("config.json")
        };
        let cfg = H3TransformerConfig::from_json_file(&cfg_path);
        let src = WeightSource::open(path)?;
        let lin_fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let proj_in = src.load_linear_first_of(&["proj_in.weight"], &["proj_in.bias"], LinearFormat::F32)?;
        let proj_out = src.load_linear_first_of(&["proj_out.weight"], &["proj_out.bias"], LinearFormat::F32)?;
        let ctx_emb = src.load_linear_first_of(&["context_embedder.weight"], &["context_embedder.bias"], lin_fmt)?;
        let time_lin1 = src.load_linear_first_of(&["time_embedder.linear_1.weight"], &["time_embedder.linear_1.bias"], LinearFormat::F32)?;
        let time_lin2 = src.load_linear_first_of(&["time_embedder.linear_2.weight"], &["time_embedder.linear_2.bias"], LinearFormat::F32)?;
        let mut refiner_blocks = Vec::with_capacity(cfg.num_refiner_layers);
        for i in 0..cfg.num_refiner_layers {
            let p = format!("token_refiner.refiner_blocks.{i}");
            if src.has_tensor(&format!("{p}.attn.to_q.weight")) {
                refiner_blocks.push(load_h3_block(&src, &p, false, cfg.hidden_size, cfg.attention_head_dim, lin_fmt)?);
            }
        }
        let refiner_final_norm = if src.has_tensor("token_refiner.final_norm.weight") {
            Some(src.load_f32_dev("token_refiner.final_norm.weight")?)
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{i}");
            blocks.push(load_h3_block(&src, &p, true, cfg.hidden_size, cfg.attention_head_dim, lin_fmt)?);
        }
        let norm_out = src
            .load_f32_dev_first(&["norm_out.norm.weight"])
            .or_else(|_| upload_f32(&vec![1.0f32; cfg.hidden_size]))?;
        let norm_out_lin = src.load_linear_first_of(&["norm_out.linear.weight"], &["norm_out.linear.bias"], LinearFormat::F32)?;
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipStreamCreate failed rc={rc}"));
            }
        }
        let d = cfg.hidden_size;
        let tdim = cfg.time_embed_dim;
        let n_blk = blocks.len().max(1);
        Ok(Self {
            buf_tsin: dev_alloc(cfg.freq_dim.max(256) * 4)?,
            buf_th: dev_alloc(cfg.time_embed_hidden_dim.max(d) * 4)?,
            buf_temb: dev_alloc(tdim.max(d) * 4)?,
            buf_mod6: dev_alloc(6 * d * 4)?,
            buf_mod6_all: dev_alloc(n_blk * 6 * d * 4)?,
            buf_norm_out_mod: dev_alloc(2 * d * 4)?,
            scratch_cap: 0,
            buf_states: dev_alloc(16)?,
            buf_vid_proj: dev_alloc(16)?,
            buf_norm: dev_alloc(16)?,
            buf_q: dev_alloc(16)?,
            buf_k: dev_alloc(16)?,
            buf_v: dev_alloc(16)?,
            buf_attn: dev_alloc(16)?,
            buf_proj: dev_alloc(16)?,
            buf_ff_in: dev_alloc(16)?,
            buf_ff_act: dev_alloc(16)?,
            buf_ff_out: dev_alloc(16)?,
            buf_xq: dev_alloc(16)?,
            buf_cos: dev_alloc(16)?,
            buf_sin: dev_alloc(16)?,
            buf_out_patch: dev_alloc(16)?,
            buf_lat_patch: dev_alloc(16)?,
            buf_vel_cond: dev_alloc(16)?,
            buf_txt_cache: dev_alloc(16)?,
            buf_uncond_cache: dev_alloc(16)?,
            rope_cache_key: None,
            txt_cache_key: None,
            uncond_cache_key: None,
            step_cache_key: None,
            cfg,
            proj_in,
            proj_out,
            ctx_emb,
            time_lin1,
            time_lin2,
            refiner_blocks,
            refiner_final_norm,
            blocks,
            norm_out,
            norm_out_lin,
            stream,
        })
    }

    fn ensure_scratch(&mut self, seq: usize) -> Result<()> {
        if seq <= self.scratch_cap {
            return Ok(());
        }
        let d = self.cfg.hidden_size;
        let qdim = self.cfg.num_attention_heads * self.cfg.attention_head_dim;
        let ff_max = self.cfg.ffn_dim * 2;
        let max_q8 = d.max(qdim).max(ff_max).max(self.cfg.text_dim);
        self.buf_states = dev_alloc(seq * d * 4)?;
        self.buf_vid_proj = dev_alloc(seq * d * 4)?;
        self.buf_norm = dev_alloc(seq * d * 4)?;
        self.buf_q = dev_alloc(seq * qdim * 4)?;
        self.buf_k = dev_alloc(seq * qdim * 4)?;
        self.buf_v = dev_alloc(seq * qdim * 4)?;
        self.buf_attn = dev_alloc(seq * qdim * 4)?;
        self.buf_proj = dev_alloc(seq * d * 4)?;
        self.buf_ff_in = dev_alloc(seq * ff_max * 4)?;
        self.buf_ff_act = dev_alloc(seq * self.cfg.ffn_dim * 4)?;
        self.buf_ff_out = dev_alloc(seq * d * 4)?;
        self.buf_xq = dev_alloc(seq * (max_q8 / 32).max(1) * 40)?;
        self.buf_cos = dev_alloc(seq * (self.cfg.attention_head_dim / 2) * 4)?;
        self.buf_sin = dev_alloc(seq * (self.cfg.attention_head_dim / 2) * 4)?;
        let pbytes = seq * self.cfg.patch_in_dim().max(96) * 4;
        self.buf_out_patch = dev_alloc(pbytes)?;
        self.buf_lat_patch = dev_alloc(pbytes)?;
        self.buf_vel_cond = dev_alloc(pbytes)?;
        self.buf_txt_cache = dev_alloc(seq * d * 4)?;
        self.buf_uncond_cache = dev_alloc(seq * d * 4)?;
        self.rope_cache_key = None;
        self.txt_cache_key = None;
        self.uncond_cache_key = None;
        self.step_cache_key = None;
        self.scratch_cap = seq;
        Ok(())
    }

    fn prepare_txt_cache(&mut self, txt_emb: &[f32], txt_len: usize, use_uncond_slot: bool) -> Result<()> {
        let d = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads as i32;
        let hd = self.cfg.attention_head_dim as i32;
        let s = self.stream;
        let txt_key = (txt_len, hash_f32_slice(txt_emb));
        let cached = if use_uncond_slot { self.uncond_cache_key == Some(txt_key) } else { self.txt_cache_key == Some(txt_key) };
        let cache_ptr = if use_uncond_slot { self.buf_uncond_cache.ptr } else { self.buf_txt_cache.ptr };
        if cached {
            let rc = unsafe {
                rad_hip::hipMemcpyAsync(self.buf_states.ptr, cache_ptr, txt_len * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s)
            };
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipMemcpyAsync txt_cache failed rc={rc}"));
            }
            return Ok(());
        }
        let txt_raw = unsafe { std::slice::from_raw_parts(txt_emb.as_ptr() as *const u8, txt_emb.len() * 4) };
        dev_copy_from(&mut self.buf_ff_in, txt_raw, Some(s))?;
        self.ctx_emb.matmul(s, self.buf_ff_in.ptr as *const f32, self.buf_xq.ptr, self.buf_states.ptr as *mut f32, txt_len)?;
        for rb in &self.refiner_blocks {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.buf_states.ptr as *const f32, rb.norm1.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, txt_len as i32, self.cfg.norm_eps, 0.0);
                ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d as i32, txt_len as i32);
            }
            rb.to_q.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, txt_len)?;
            rb.to_k.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_k.ptr as *mut f32, txt_len)?;
            rb.to_v.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_v.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(s, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, rb.norm_q.ptr as *const f32, rb.norm_k.ptr as *const f32, self.buf_cos.ptr as *const f32, self.buf_sin.ptr as *const f32, txt_len as i32, nh, hd, self.cfg.qk_norm_eps);
                ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, self.buf_v.ptr as *const f32, self.buf_attn.ptr as *mut f32, txt_len as i32, nh, hd);
            }
            rb.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_proj.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, self.buf_states.ptr as *mut f32, self.buf_proj.ptr as *const f32, d as i32, txt_len as i32);
                ops_ext::rad_llm_rmsnorm(s, self.buf_states.ptr as *const f32, rb.norm2.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, txt_len as i32, self.cfg.norm_eps, 0.0);
            }
            rb.ff_in.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_in.ptr as *mut f32, txt_len)?;
            let need_q8 = matches!(rb.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
            if rb.is_swiglu {
                unsafe { ops_ext::rad_flux_swiglu_split(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, self.buf_xq.ptr, rb.ff_out.n_in as i32, txt_len as i32, need_q8); }
                if need_q8 != 0 {
                    rb.ff_out.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_act.ptr as *const f32, self.buf_ff_out.ptr as *mut f32, txt_len)?;
                } else {
                    rb.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_out.ptr as *mut f32, txt_len)?;
                }
            } else {
                unsafe { ops_ext::rad_flux_silu(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, (txt_len * rb.ff_out.n_in) as i32); }
                rb.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_out.ptr as *mut f32, txt_len)?;
            }
            unsafe { ops_ext::rad_llm_res_add_batch(s, self.buf_states.ptr as *mut f32, self.buf_ff_out.ptr as *const f32, d as i32, txt_len as i32); }
        }
        if let Some(ref rfn) = self.refiner_final_norm {
            unsafe { ops_ext::rad_llm_rmsnorm(s, self.buf_states.ptr as *const f32, rfn.ptr as *const f32, self.buf_states.ptr as *mut f32, d as i32, txt_len as i32, self.cfg.norm_eps, 0.0); }
        }
        let rc = unsafe {
            rad_hip::hipMemcpyAsync(cache_ptr, self.buf_states.ptr, txt_len * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s)
        };
        if rc == rad_hip::HIP_SUCCESS {
            if use_uncond_slot {
                self.uncond_cache_key = Some(txt_key);
            } else {
                self.txt_cache_key = Some(txt_key);
            }
        }
        Ok(())
    }

    fn forward_step_gpu(
        &mut self,
        lat_patch_ptr: *const f32,
        out_vel_ptr: *mut f32,
        vid_len: usize,
        txt_emb: &[f32],
        txt_len: usize,
        use_uncond_slot: bool,
        sigma: f32,
    ) -> Result<()> {
        let seq = txt_len + vid_len;
        let d = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads as i32;
        let hd = self.cfg.attention_head_dim as i32;
        let s = self.stream;

        let step_key = (sigma.to_bits(), vid_len);
        let reuse_step = self.step_cache_key == Some(step_key);
        if !reuse_step {
            let tsin = sinusoidal_t_embed(sigma * 1000.0, self.cfg.freq_dim);
            let tsin_raw = unsafe { std::slice::from_raw_parts(tsin.as_ptr() as *const u8, tsin.len() * 4) };
            dev_copy_from(&mut self.buf_tsin, tsin_raw, Some(s))?;
            self.time_lin1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
            unsafe { ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, self.time_lin1.n_out as i32); }
            self.time_lin2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;
        }

        self.prepare_txt_cache(txt_emb, txt_len, use_uncond_slot)?;

        let vid_dst = unsafe { (self.buf_states.ptr as *mut f32).add(txt_len * d) };
        if reuse_step {
            let rc = unsafe {
                rad_hip::hipMemcpyAsync(vid_dst as *mut core::ffi::c_void, self.buf_vid_proj.ptr, vid_len * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s)
            };
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipMemcpyAsync vid_proj failed rc={rc}"));
            }
        } else {
            self.proj_in.matmul(s, lat_patch_ptr, self.buf_xq.ptr, vid_dst, vid_len)?;
            let rc = unsafe {
                rad_hip::hipMemcpyAsync(self.buf_vid_proj.ptr, vid_dst as *const core::ffi::c_void, vid_len * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s)
            };
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipMemcpyAsync vid_proj save failed rc={rc}"));
            }
        }

        for (bi, blk) in self.blocks.iter().enumerate() {
            let mod6_ptr = if blk.adaln.is_some() {
                let slot = unsafe { (self.buf_mod6_all.ptr as *mut f32).add(bi * 6 * d) };
                if !reuse_step {
                    blk.adaln.as_ref().unwrap().matmul(s, self.buf_temb.ptr as *const f32, self.buf_xq.ptr, slot, 1)?;
                }
                slot as *const f32
            } else {
                self.buf_mod6.ptr as *const f32
            };
            let fused_q8 = !cfg!(target_os = "macos") && (d & 31) == 0 && d <= 8192;
            unsafe {
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, self.buf_states.ptr as *const f32, mod6_ptr, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, d as i32, seq as i32, self.cfg.norm_eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, self.buf_states.ptr as *const f32, mod6_ptr, self.buf_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.norm_eps, 0);
                    ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d as i32, seq as i32);
                }
            }
            blk.to_q.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, seq)?;
            blk.to_k.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_k.ptr as *mut f32, seq)?;
            blk.to_v.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_v.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(s, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, blk.norm_q.ptr as *const f32, blk.norm_k.ptr as *const f32, self.buf_cos.ptr as *const f32, self.buf_sin.ptr as *const f32, seq as i32, nh, hd, self.cfg.qk_norm_eps);
                ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, self.buf_v.ptr as *const f32, self.buf_attn.ptr as *mut f32, seq as i32, nh, hd);
            }
            blk.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_proj.ptr as *mut f32, seq)?;
            let gate_msa = unsafe { mod6_ptr.add(2 * d) };
            let mod_mlp = unsafe { mod6_ptr.add(3 * d) };
            let gate_mlp = unsafe { mod6_ptr.add(5 * d) };
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, self.buf_states.ptr as *mut f32, self.buf_proj.ptr as *const f32, std::ptr::null(), gate_msa, d as i32, seq as i32);
                if fused_q8 && matches!(blk.ff_in.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                    ops_ext::rad_flux_adaln_mod_q8(s, self.buf_states.ptr as *const f32, mod_mlp, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, d as i32, seq as i32, self.cfg.norm_eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, self.buf_states.ptr as *const f32, mod_mlp, self.buf_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.norm_eps, 0);
                }
            }
            if fused_q8 && matches!(blk.ff_in.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                blk.ff_in.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_ff_in.ptr as *mut f32, seq)?;
            } else {
                blk.ff_in.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_in.ptr as *mut f32, seq)?;
            }
            let need_q8 = matches!(blk.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
            if blk.is_swiglu {
                unsafe { ops_ext::rad_flux_swiglu_split(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, self.buf_xq.ptr, blk.ff_out.n_in as i32, seq as i32, need_q8); }
                if need_q8 != 0 {
                    blk.ff_out.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_act.ptr as *const f32, self.buf_ff_out.ptr as *mut f32, seq)?;
                } else {
                    blk.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_out.ptr as *mut f32, seq)?;
                }
            } else {
                unsafe { ops_ext::rad_flux_silu(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, (seq * blk.ff_out.n_in) as i32); }
                blk.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_out.ptr as *mut f32, seq)?;
            }
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, self.buf_states.ptr as *mut f32, self.buf_ff_out.ptr as *const f32, std::ptr::null(), gate_mlp, d as i32, seq as i32);
            }
        }

        if !reuse_step {
            self.norm_out_lin.matmul(s, self.buf_temb.ptr as *const f32, self.buf_xq.ptr, self.buf_norm_out_mod.ptr as *mut f32, 1)?;
            self.step_cache_key = Some(step_key);
        }
        let vid_src = unsafe { (self.buf_states.ptr as *const f32).add(txt_len * d) };
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, vid_src, self.norm_out.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, vid_len as i32, self.cfg.final_norm_eps, 0.0);
            ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, self.buf_norm_out_mod.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, vid_len as i32, self.cfg.final_norm_eps, 0);
        }
        self.proj_out.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, out_vel_ptr, vid_len)?;
        Ok(())
    }

    pub fn denoise_latents(
        &mut self,
        latents: &[f32],
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        txt_emb: &[f32],
        uncond_emb: Option<&[f32]>,
        txt_len: usize,
        sigmas: &[f32],
        guidance: f32,
    ) -> Result<Vec<f32>> {
        let [pt, ph, pw] = self.cfg.patch_size;
        let ft = f_lat / pt;
        let hp = h_lat / ph;
        let wp = w_lat / pw;
        let vid_len = ft * hp * wp;
        let seq = txt_len + vid_len;
        let pdim = self.cfg.patch_in_dim();
        let n_el = vid_len * pdim;
        self.ensure_scratch(seq,)?;
        let s = self.stream;

        let rope_key = (ft, hp, wp, txt_len);
        if self.rope_cache_key != Some(rope_key) {
            let (cos, sin) = build_rope_3d(ft, hp, wp, txt_len, self.cfg.attention_head_dim, self.cfg.rope_theta);
            let cos_raw = unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) };
            let sin_raw = unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) };
            dev_copy_from(&mut self.buf_cos, cos_raw, Some(s))?;
            dev_copy_from(&mut self.buf_sin, sin_raw, Some(s))?;
            self.rope_cache_key = Some(rope_key);
        }

        let patches = patchify_3d(latents, self.cfg.in_channels, f_lat, h_lat, w_lat, pt, ph, pw);
        let p_raw = unsafe { std::slice::from_raw_parts(patches.as_ptr() as *const u8, patches.len() * 4) };
        dev_copy_from(&mut self.buf_lat_patch, p_raw, Some(s))?;

        let steps = sigmas.len().saturating_sub(1);
        for i in 0..steps {
            let sigma = sigmas[i];
            let dt = sigmas[i + 1] - sigma;
            self.step_cache_key = None;
            let lat_ptr = self.buf_lat_patch.ptr as *const f32;
            if let Some(uc) = uncond_emb {
                let vc_ptr = self.buf_vel_cond.ptr as *mut f32;
                let vu_ptr = self.buf_out_patch.ptr as *mut f32;
                self.forward_step_gpu(lat_ptr, vc_ptr, vid_len, txt_emb, txt_len, false, sigma)?;
                self.forward_step_gpu(lat_ptr, vu_ptr, vid_len, uc, txt_len, true, sigma)?;
                unsafe {
                    ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, vu_ptr as *const f32, dt * (1.0 - guidance), n_el as i32);
                    ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, vc_ptr as *const f32, dt * guidance, n_el as i32);
                }
            } else {
                let v_ptr = self.buf_out_patch.ptr as *mut f32;
                self.forward_step_gpu(lat_ptr, v_ptr, vid_len, txt_emb, txt_len, false, sigma)?;
                unsafe {
                    ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, v_ptr as *const f32, dt, n_el as i32);
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let mut h_patches = vec![0.0f32; n_el];
        let raw = unsafe { std::slice::from_raw_parts_mut(h_patches.as_mut_ptr() as *mut u8, h_patches.len() * 4) };
        dev_copy_to_host(&self.buf_lat_patch, raw)?;
        Ok(unpatchify_3d(&h_patches, self.cfg.in_channels, f_lat, h_lat, w_lat, pt, ph, pw))
    }

    pub fn forward_step(
        &mut self,
        latents: &[f32],
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        txt_emb: &[f32],
        txt_len: usize,
        sigma: f32,
    ) -> Result<Vec<f32>> {
        let [pt, ph, pw] = self.cfg.patch_size;
        let ft = f_lat / pt;
        let hp = h_lat / ph;
        let wp = w_lat / pw;
        let vid_len = ft * hp * wp;
        let seq = txt_len + vid_len;
        self.ensure_scratch(seq)?;
        let s = self.stream;

        let rope_key = (ft, hp, wp, txt_len);
        if self.rope_cache_key != Some(rope_key) {
            let (cos, sin) = build_rope_3d(ft, hp, wp, txt_len, self.cfg.attention_head_dim, self.cfg.rope_theta);
            let cos_raw = unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) };
            let sin_raw = unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) };
            dev_copy_from(&mut self.buf_cos, cos_raw, Some(s))?;
            dev_copy_from(&mut self.buf_sin, sin_raw, Some(s))?;
            self.rope_cache_key = Some(rope_key);
        }

        let patches = patchify_3d(latents, self.cfg.in_channels, f_lat, h_lat, w_lat, pt, ph, pw);
        let p_raw = unsafe { std::slice::from_raw_parts(patches.as_ptr() as *const u8, patches.len() * 4) };
        dev_copy_from(&mut self.buf_lat_patch, p_raw, Some(s))?;
        let lat_ptr = self.buf_lat_patch.ptr as *const f32;
        let out_ptr = self.buf_out_patch.ptr as *mut f32;
        self.step_cache_key = None;
        self.forward_step_gpu(lat_ptr, out_ptr, vid_len, txt_emb, txt_len, false, sigma)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let mut h_patches = vec![0.0f32; vid_len * self.cfg.patch_in_dim()];
        let raw = unsafe { std::slice::from_raw_parts_mut(h_patches.as_mut_ptr() as *mut u8, h_patches.len() * 4) };
        dev_copy_to_host(&self.buf_out_patch, raw)?;
        Ok(unpatchify_3d(&h_patches, self.cfg.in_channels, f_lat, h_lat, w_lat, pt, ph, pw))
    }
}
