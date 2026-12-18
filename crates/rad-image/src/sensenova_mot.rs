use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::Flux3Config;
use crate::scheduler::sinusoidal_timestep_embed;

struct MotLayer {
    in_norm_txt: DevBuf,
    post_norm_txt: DevBuf,
    q_txt: GpuLinear,
    k_txt: GpuLinear,
    v_txt: GpuLinear,
    o_txt: GpuLinear,
    qn_txt: Option<DevBuf>,
    kn_txt: Option<DevBuf>,
    gate_txt: GpuLinear,
    up_txt: GpuLinear,
    down_txt: GpuLinear,
    in_norm_gen: DevBuf,
    post_norm_gen: DevBuf,
    q_gen: GpuLinear,
    k_gen: GpuLinear,
    v_gen: GpuLinear,
    o_gen: GpuLinear,
    qn_gen: Option<DevBuf>,
    kn_gen: Option<DevBuf>,
    gate_gen: GpuLinear,
    up_gen: GpuLinear,
    down_gen: GpuLinear,
}

pub struct SenseNovaMotDiT {
    pub cfg: Flux3Config,
    n_kv_heads: usize,
    mlp_dim: usize,
    embed_tokens: Option<DevBuf>,
    embed_vocab: usize,
    patch_w: DevBuf,
    patch_b: DevBuf,
    dense_w: DevBuf,
    dense_b: DevBuf,
    t_lin1: GpuLinear,
    t_lin2: GpuLinear,
    ns_lin1: Option<GpuLinear>,
    ns_lin2: Option<GpuLinear>,
    layers: Vec<MotLayer>,
    norm_gen: DevBuf,
    head_conv1_w: DevBuf,
    head_conv1_b: DevBuf,
    head_conv2_w: DevBuf,
    head_conv2_b: DevBuf,
    stream: HipStream,
    txt_kv_k: Vec<DevBuf>,
    txt_kv_v: Vec<DevBuf>,
    txt_kv_key: Option<(usize, usize)>,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_nemb: DevBuf,
    scratch_cap: usize,
    buf_x: DevBuf,
    buf_norm: DevBuf,
    buf_q: DevBuf,
    buf_k: DevBuf,
    buf_v: DevBuf,
    buf_k_full: DevBuf,
    buf_v_full: DevBuf,
    buf_attn: DevBuf,
    buf_ff_g: DevBuf,
    buf_ff_u: DevBuf,
    buf_xq: DevBuf,
}

impl SenseNovaMotDiT {
    pub fn load(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let cfg = Flux3Config::from_source(&src)?;
        let fmt = if prefer_q4 && !src.is_gguf() { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let lpfx = if src.has_tensor("language_model.model.layers.0.self_attn.q_proj_mot_gen.weight") {
            "language_model.model."
        } else {
            "model."
        };
        let fpfx = if src.has_tensor("fm_modules.fm_head.conv1.weight") {
            "fm_modules."
        } else {
            ""
        };
        let (embed_tokens, embed_vocab) = if src.has_tensor(&format!("{lpfx}embed_tokens.weight")) {
            let sh = src.tensor_shape(&format!("{lpfx}embed_tokens.weight"))?;
            let v = sh.first().copied().unwrap_or(0);
            (Some(src.load_f32_dev(&format!("{lpfx}embed_tokens.weight"))?), v)
        } else {
            (None, 0)
        };
        let patch_w = src.load_f32_dev(&format!("{fpfx}vision_model_mot_gen.embeddings.patch_embedding.weight"))?;
        let patch_b = src.load_f32_dev(&format!("{fpfx}vision_model_mot_gen.embeddings.patch_embedding.bias"))?;
        let dense_w = src.load_f32_dev(&format!("{fpfx}vision_model_mot_gen.embeddings.dense_embedding.weight"))?;
        let dense_b = src.load_f32_dev(&format!("{fpfx}vision_model_mot_gen.embeddings.dense_embedding.bias"))?;
        let t_lin1 = src.load_linear_gpu(&format!("{fpfx}timestep_embedder.mlp.0.weight"), Some(&format!("{fpfx}timestep_embedder.mlp.0.bias")), LinearFormat::F32)?;
        let t_lin2 = src.load_linear_gpu(&format!("{fpfx}timestep_embedder.mlp.2.weight"), Some(&format!("{fpfx}timestep_embedder.mlp.2.bias")), LinearFormat::F32)?;
        let (ns_lin1, ns_lin2) = if src.has_tensor(&format!("{fpfx}noise_scale_embedder.mlp.0.weight")) {
            (
                Some(src.load_linear_gpu(&format!("{fpfx}noise_scale_embedder.mlp.0.weight"), Some(&format!("{fpfx}noise_scale_embedder.mlp.0.bias")), LinearFormat::F32)?),
                Some(src.load_linear_gpu(&format!("{fpfx}noise_scale_embedder.mlp.2.weight"), Some(&format!("{fpfx}noise_scale_embedder.mlp.2.bias")), LinearFormat::F32)?),
            )
        } else {
            (None, None)
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let bp = format!("{lpfx}layers.{i}");
            layers.push(MotLayer {
                in_norm_txt: src.load_f32_dev(&format!("{bp}.input_layernorm.weight"))?,
                post_norm_txt: src.load_f32_dev(&format!("{bp}.post_attention_layernorm.weight"))?,
                q_txt: src.load_linear_gpu(&format!("{bp}.self_attn.q_proj.weight"), None, fmt)?,
                k_txt: src.load_linear_gpu(&format!("{bp}.self_attn.k_proj.weight"), None, fmt)?,
                v_txt: src.load_linear_gpu(&format!("{bp}.self_attn.v_proj.weight"), None, fmt)?,
                o_txt: src.load_linear_gpu(&format!("{bp}.self_attn.o_proj.weight"), None, fmt)?,
                qn_txt: src.first_existing(&[&format!("{bp}.self_attn.q_norm.weight")]).map(|k| src.load_f32_dev(k)).transpose()?,
                kn_txt: src.first_existing(&[&format!("{bp}.self_attn.k_norm.weight")]).map(|k| src.load_f32_dev(k)).transpose()?,
                gate_txt: src.load_linear_gpu(&format!("{bp}.mlp.gate_proj.weight"), None, fmt)?,
                up_txt: src.load_linear_gpu(&format!("{bp}.mlp.up_proj.weight"), None, fmt)?,
                down_txt: src.load_linear_gpu(&format!("{bp}.mlp.down_proj.weight"), None, fmt)?,
                in_norm_gen: src.load_f32_dev(&format!("{bp}.input_layernorm_mot_gen.weight"))?,
                post_norm_gen: src.load_f32_dev(&format!("{bp}.post_attention_layernorm_mot_gen.weight"))?,
                q_gen: src.load_linear_gpu(&format!("{bp}.self_attn.q_proj_mot_gen.weight"), None, fmt)?,
                k_gen: src.load_linear_gpu(&format!("{bp}.self_attn.k_proj_mot_gen.weight"), None, fmt)?,
                v_gen: src.load_linear_gpu(&format!("{bp}.self_attn.v_proj_mot_gen.weight"), None, fmt)?,
                o_gen: src.load_linear_gpu(&format!("{bp}.self_attn.o_proj_mot_gen.weight"), None, fmt)?,
                qn_gen: src.first_existing(&[&format!("{bp}.self_attn.q_norm_hw_mot_gen.weight"), &format!("{bp}.self_attn.q_norm_mot_gen.weight")]).map(|k| src.load_f32_dev(k)).transpose()?,
                kn_gen: src.first_existing(&[&format!("{bp}.self_attn.k_norm_hw_mot_gen.weight"), &format!("{bp}.self_attn.k_norm_mot_gen.weight")]).map(|k| src.load_f32_dev(k)).transpose()?,
                gate_gen: src.load_linear_gpu(&format!("{bp}.mlp_mot_gen.gate_proj.weight"), None, fmt)?,
                up_gen: src.load_linear_gpu(&format!("{bp}.mlp_mot_gen.up_proj.weight"), None, fmt)?,
                down_gen: src.load_linear_gpu(&format!("{bp}.mlp_mot_gen.down_proj.weight"), None, fmt)?,
            });
        }
        let norm_gen = src.load_f32_dev_first(&[&format!("{lpfx}norm_mot_gen.weight"), &format!("{lpfx}norm.weight")])?;
        let head_conv1_w = src.load_f32_dev(&format!("{fpfx}fm_head.conv1.weight"))?;
        let head_conv1_b = src.load_f32_dev(&format!("{fpfx}fm_head.conv1.bias"))?;
        let head_conv2_w = src.load_f32_dev(&format!("{fpfx}fm_head.conv2.weight"))?;
        let head_conv2_b = src.load_f32_dev(&format!("{fpfx}fm_head.conv2.bias"))?;

        let dim = cfg.inner_dim();
        let n_kv_heads = (layers[0].k_gen.n_out / cfg.attention_head_dim).max(1);
        let mlp_dim = layers[0].gate_gen.n_out;
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        let init_cap = 1536usize;
        let max_q8 = dim.max(mlp_dim);
        let txt_kv_k = (0..layers.len()).map(|_| dev_alloc(512 * dim * 4)).collect::<Result<Vec<_>>>()?;
        let txt_kv_v = (0..layers.len()).map(|_| dev_alloc(512 * dim * 4)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            n_kv_heads,
            mlp_dim,
            embed_tokens,
            embed_vocab,
            patch_w,
            patch_b,
            dense_w,
            dense_b,
            t_lin1,
            t_lin2,
            ns_lin1,
            ns_lin2,
            layers,
            norm_gen,
            head_conv1_w,
            head_conv1_b,
            head_conv2_w,
            head_conv2_b,
            stream,
            txt_kv_k,
            txt_kv_v,
            txt_kv_key: None,
            buf_tsin: dev_alloc(cfg.timestep_channels * 4)?,
            buf_th: dev_alloc(dim * 4)?,
            buf_temb: dev_alloc(dim * 4)?,
            buf_nemb: dev_alloc(dim * 4)?,
            scratch_cap: init_cap,
            buf_x: dev_alloc(init_cap * dim * 4)?,
            buf_norm: dev_alloc(init_cap * dim * 4)?,
            buf_q: dev_alloc(init_cap * dim * 4)?,
            buf_k: dev_alloc(init_cap * dim * 4)?,
            buf_v: dev_alloc(init_cap * dim * 4)?,
            buf_k_full: dev_alloc(init_cap * dim * 4)?,
            buf_v_full: dev_alloc(init_cap * dim * 4)?,
            buf_attn: dev_alloc(init_cap * dim * 4)?,
            buf_ff_g: dev_alloc(init_cap * mlp_dim * 4)?,
            buf_ff_u: dev_alloc(init_cap * mlp_dim * 4)?,
            buf_xq: dev_alloc(init_cap * (max_q8 / 32) * 40)?,
            cfg,
        })
    }

    pub fn stream(&self) -> HipStream {
        self.stream
    }

    pub fn reset_txt_cache(&mut self) {
        self.txt_kv_key = None;
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<()> {
        if seq_len <= self.scratch_cap {
            return Ok(());
        }
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.mlp_dim;
        let max_q8 = dim.max(mlp_dim);
        let empty = || DevBuf { ptr: std::ptr::null_mut(), len: 0 };
        self.buf_x = empty();
        self.buf_norm = empty();
        self.buf_q = empty();
        self.buf_k = empty();
        self.buf_v = empty();
        self.buf_k_full = empty();
        self.buf_v_full = empty();
        self.buf_attn = empty();
        self.buf_ff_g = empty();
        self.buf_ff_u = empty();
        self.buf_xq = empty();
        self.scratch_cap = 0;
        self.buf_x = dev_alloc(seq_len * dim * 4)?;
        self.buf_norm = dev_alloc(seq_len * dim * 4)?;
        self.buf_q = dev_alloc(seq_len * dim * 4)?;
        self.buf_k = dev_alloc(seq_len * dim * 4)?;
        self.buf_v = dev_alloc(seq_len * dim * 4)?;
        self.buf_k_full = dev_alloc(seq_len * dim * 4)?;
        self.buf_v_full = dev_alloc(seq_len * dim * 4)?;
        self.buf_attn = dev_alloc(seq_len * dim * 4)?;
        self.buf_ff_g = dev_alloc(seq_len * mlp_dim * 4)?;
        self.buf_ff_u = dev_alloc(seq_len * mlp_dim * 4)?;
        self.buf_xq = dev_alloc(seq_len * (max_q8 / 32) * 40)?;
        self.scratch_cap = seq_len;
        Ok(())
    }

    fn expand_kv(&self, s: HipStream, src: *const f32, dst: *mut f32, seq_len: usize) {
        let nh = self.cfg.num_attention_heads;
        let nkv = self.n_kv_heads;
        let dh = self.cfg.attention_head_dim;
        let gqa = (nh / nkv).max(1);
        for t in 0..seq_len {
            for kh in 0..nkv {
                let sp = unsafe { src.add((t * nkv + kh) * dh) as *const core::ffi::c_void };
                for r in 0..gqa {
                    let dp = unsafe { dst.add((t * nh + kh * gqa + r) * dh) as *mut core::ffi::c_void };
                    unsafe {
                        rad_hip::hipMemcpyAsync(dp, sp, dh * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                }
            }
        }
    }

    pub fn prefill_prompt_tokens(&mut self, token_ids: &[i32], d_txt_cos: &DevBuf, d_txt_sin: &DevBuf) -> Result<usize> {
        let txt_len = token_ids.len().max(1);
        let dim = self.cfg.inner_dim();
        let nh = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;
        self.ensure_scratch(txt_len)?;
        let s = self.stream;
        if let Some(ref emb) = self.embed_tokens {
            let mut x_host = vec![0.0f32; txt_len * dim];
            for (ti, &tok) in token_ids.iter().enumerate() {
                let id = (tok.max(0) as usize).min(self.embed_vocab.saturating_sub(1));
                let row_ptr = unsafe { (emb.ptr as *const u8).add(id * dim * 4) };
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        (self.buf_x.ptr as *mut u8).add(ti * dim * 4) as *mut core::ffi::c_void,
                        row_ptr as *const core::ffi::c_void,
                        dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                }
            }
            let _ = &mut x_host;
        }
        for (li, lyr) in self.layers.iter().enumerate() {
            if self.txt_kv_k[li].len < txt_len * dim * 4 {
                self.txt_kv_k[li] = dev_alloc(txt_len * dim * 4)?;
                self.txt_kv_v[li] = dev_alloc(txt_len * dim * 4)?;
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.buf_x.ptr as *const f32, lyr.in_norm_txt.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0.0);
            }
            lyr.q_txt.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, txt_len)?;
            lyr.k_txt.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_k.ptr as *mut f32, txt_len)?;
            lyr.v_txt.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_v.ptr as *mut f32, txt_len)?;
            self.expand_kv(s, self.buf_k.ptr as *const f32, self.txt_kv_k[li].ptr as *mut f32, txt_len);
            self.expand_kv(s, self.buf_v.ptr as *const f32, self.txt_kv_v[li].ptr as *mut f32, txt_len);
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(
                    s,
                    self.buf_q.ptr as *mut f32,
                    self.txt_kv_k[li].ptr as *mut f32,
                    lyr.qn_txt.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null()),
                    lyr.kn_txt.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null()),
                    d_txt_cos.ptr as *const f32,
                    d_txt_sin.ptr as *const f32,
                    txt_len as i32,
                    nh as i32,
                    dh as i32,
                    eps,
                );
                ops_ext::rad_flux_cross_attn(
                    s,
                    self.buf_q.ptr as *const f32,
                    self.txt_kv_k[li].ptr as *const f32,
                    self.txt_kv_v[li].ptr as *const f32,
                    self.buf_attn.ptr as *mut f32,
                    txt_len as i32,
                    txt_len as i32,
                    nh as i32,
                    dh as i32,
                    1,
                );
            }
            lyr.o_txt.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, self.buf_x.ptr as *mut f32, self.buf_norm.ptr as *const f32, dim as i32, txt_len as i32);
                ops_ext::rad_llm_rmsnorm(s, self.buf_x.ptr as *const f32, lyr.post_norm_txt.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0.0);
            }
            lyr.gate_txt.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_g.ptr as *mut f32, txt_len)?;
            lyr.up_txt.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_u.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, self.buf_ff_g.ptr as *const f32, self.buf_ff_u.ptr as *const f32, self.buf_ff_u.ptr as *mut f32, std::ptr::null_mut(), self.mlp_dim as i32, txt_len as i32, 0, 0);
            }
            lyr.down_txt.matmul(s, self.buf_ff_u.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, self.buf_x.ptr as *mut f32, self.buf_norm.ptr as *const f32, dim as i32, txt_len as i32);
            }
        }
        self.txt_kv_key = Some((token_ids.as_ptr() as usize, txt_len));
        Ok(txt_len)
    }

    pub fn forward_pixel_step(
        &mut self,
        d_rgb_chw: &DevBuf,
        height: usize,
        width: usize,
        txt_len: usize,
        t_val: f32,
        d_img_cos: &DevBuf,
        d_img_sin: &DevBuf,
        d_vel_rgb_chw: &mut DevBuf,
    ) -> Result<()> {
        let th = height / 32;
        let tw = width / 32;
        let img_len = th * tw;
        let total_kv = txt_len + img_len;
        let dim = self.cfg.inner_dim();
        let nh = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;
        self.ensure_scratch(total_kv)?;
        let s = self.stream;

        let h16 = height / 16;
        let w16 = width / 16;
        let d_p16 = dev_alloc(1024 * h16 * w16 * 4)?;
        let d_p32 = dev_alloc(dim * img_len * 4)?;
        unsafe {
            ops_ext::rad_vae_conv2d(s, d_rgb_chw.ptr as *const f32, self.patch_w.ptr as *const f32, self.patch_b.ptr as *const f32, d_p16.ptr as *mut f32, 3, 1024, height as i32, width as i32, h16 as i32, w16 as i32, 16, 16, 16, 0);
            ops_ext::rad_flux_silu(s, d_p16.ptr as *const f32, d_p16.ptr as *mut f32, (1024 * h16 * w16) as i32);
            ops_ext::rad_vae_conv2d(s, d_p16.ptr as *const f32, self.dense_w.ptr as *const f32, self.dense_b.ptr as *const f32, d_p32.ptr as *mut f32, 1024, dim as i32, h16 as i32, w16 as i32, th as i32, tw as i32, 2, 2, 2, 0);
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut chw_h = vec![0.0f32; dim * img_len];
        dev_copy_to_host(&d_p32, unsafe { std::slice::from_raw_parts_mut(chw_h.as_mut_ptr() as *mut u8, chw_h.len() * 4) })?;
        let mut seq_h = vec![0.0f32; img_len * dim];
        for sp in 0..img_len {
            for c in 0..dim {
                seq_h[sp * dim + c] = chw_h[c * img_len + sp];
            }
        }
        let raw_seq = unsafe { std::slice::from_raw_parts(seq_h.as_ptr() as *const u8, seq_h.len() * 4) };
        dev_copy_from(&mut self.buf_x, raw_seq, Some(s))?;

        let sin_t = sinusoidal_timestep_embed(t_val * 1000.0, self.cfg.timestep_channels);
        let raw_t = unsafe { std::slice::from_raw_parts(sin_t.as_ptr() as *const u8, sin_t.len() * 4) };
        dev_copy_from(&mut self.buf_tsin, raw_t, Some(s))?;
        self.t_lin1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
        unsafe { ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, dim as i32); }
        self.t_lin2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;
        if let (Some(ref n1), Some(ref n2)) = (&self.ns_lin1, &self.ns_lin2) {
            let ns = ((img_len as f32 / 64.0).sqrt().clamp(1.0, 16.0)) / 16.0;
            let sin_ns = sinusoidal_timestep_embed(ns * 1000.0, self.cfg.timestep_channels);
            let raw_ns = unsafe { std::slice::from_raw_parts(sin_ns.as_ptr() as *const u8, sin_ns.len() * 4) };
            dev_copy_from(&mut self.buf_tsin, raw_ns, Some(s))?;
            n1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
            unsafe { ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, dim as i32); }
            n2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_nemb.ptr as *mut f32, 1)?;
            unsafe {
                ops::rad_vec_add(s, self.buf_temb.ptr as *const f32, self.buf_nemb.ptr as *const f32, self.buf_temb.ptr as *mut f32, dim as i32);
            }
        }
        unsafe {
            ops_ext::rad_llm_add_bias(s, self.buf_x.ptr as *mut f32, self.buf_temb.ptr as *const f32, dim as i32, img_len as i32);
        }

        for (li, lyr) in self.layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.buf_x.ptr as *const f32, lyr.in_norm_gen.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 0.0);
            }
            lyr.q_gen.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, img_len)?;
            lyr.k_gen.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_k.ptr as *mut f32, img_len)?;
            lyr.v_gen.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_v.ptr as *mut f32, img_len)?;
            let kf_ptr = self.buf_k_full.ptr as *mut f32;
            let vf_ptr = self.buf_v_full.ptr as *mut f32;
            unsafe {
                rad_hip::hipMemcpyAsync(kf_ptr as *mut core::ffi::c_void, self.txt_kv_k[li].ptr, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                rad_hip::hipMemcpyAsync(vf_ptr as *mut core::ffi::c_void, self.txt_kv_v[li].ptr, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            let img_k_dst = unsafe { kf_ptr.add(txt_len * dim) };
            let img_v_dst = unsafe { vf_ptr.add(txt_len * dim) };
            self.expand_kv(s, self.buf_k.ptr as *const f32, img_k_dst, img_len);
            self.expand_kv(s, self.buf_v.ptr as *const f32, img_v_dst, img_len);
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(
                    s,
                    self.buf_q.ptr as *mut f32,
                    img_k_dst,
                    lyr.qn_gen.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null()),
                    lyr.kn_gen.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null()),
                    d_img_cos.ptr as *const f32,
                    d_img_sin.ptr as *const f32,
                    img_len as i32,
                    nh as i32,
                    dh as i32,
                    eps,
                );
                ops_ext::rad_flux_cross_attn(
                    s,
                    self.buf_q.ptr as *const f32,
                    kf_ptr,
                    vf_ptr,
                    self.buf_attn.ptr as *mut f32,
                    img_len as i32,
                    total_kv as i32,
                    nh as i32,
                    dh as i32,
                    0,
                );
            }
            lyr.o_gen.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, img_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, self.buf_x.ptr as *mut f32, self.buf_norm.ptr as *const f32, dim as i32, img_len as i32);
                ops_ext::rad_llm_rmsnorm(s, self.buf_x.ptr as *const f32, lyr.post_norm_gen.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 0.0);
            }
            lyr.gate_gen.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_g.ptr as *mut f32, img_len)?;
            lyr.up_gen.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_u.ptr as *mut f32, img_len)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, self.buf_ff_g.ptr as *const f32, self.buf_ff_u.ptr as *const f32, self.buf_ff_u.ptr as *mut f32, std::ptr::null_mut(), self.mlp_dim as i32, img_len as i32, 0, 0);
            }
            lyr.down_gen.matmul(s, self.buf_ff_u.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, img_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, self.buf_x.ptr as *mut f32, self.buf_norm.ptr as *const f32, dim as i32, img_len as i32);
            }
        }

        unsafe {
            ops_ext::rad_llm_rmsnorm(s, self.buf_x.ptr as *const f32, self.norm_gen.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 0.0);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut h_norm = vec![0.0f32; img_len * dim];
        dev_copy_to_host(&self.buf_norm, unsafe { std::slice::from_raw_parts_mut(h_norm.as_mut_ptr() as *mut u8, h_norm.len() * 4) })?;
        let ps1 = pixel_shuffle_seq_to_chw(&h_norm, th, tw, dim, 2);
        let d_s1 = upload_f32(&ps1)?;
        let d_c1 = dev_alloc(1024 * h16 * w16 * 4)?;
        unsafe {
            ops_ext::rad_vae_conv2d(s, d_s1.ptr as *const f32, self.head_conv1_w.ptr as *const f32, self.head_conv1_b.ptr as *const f32, d_c1.ptr as *mut f32, 1024, 1024, h16 as i32, w16 as i32, h16 as i32, w16 as i32, 3, 3, 1, 1);
            ops_ext::rad_flux_silu(s, d_c1.ptr as *const f32, d_c1.ptr as *mut f32, (1024 * h16 * w16) as i32);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut h_c1 = vec![0.0f32; 1024 * h16 * w16];
        dev_copy_to_host(&d_c1, unsafe { std::slice::from_raw_parts_mut(h_c1.as_mut_ptr() as *mut u8, h_c1.len() * 4) })?;
        let ps2 = pixel_shuffle_chw(&h_c1, 1024, h16, w16, 2);
        let h8 = h16 * 2;
        let w8 = w16 * 2;
        let d_s2 = upload_f32(&ps2)?;
        let d_c2 = dev_alloc(192 * h8 * w8 * 4)?;
        unsafe {
            ops_ext::rad_vae_conv2d(s, d_s2.ptr as *const f32, self.head_conv2_w.ptr as *const f32, self.head_conv2_b.ptr as *const f32, d_c2.ptr as *mut f32, 256, 192, h8 as i32, w8 as i32, h8 as i32, w8 as i32, 3, 3, 1, 1);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut h_c2 = vec![0.0f32; 192 * h8 * w8];
        dev_copy_to_host(&d_c2, unsafe { std::slice::from_raw_parts_mut(h_c2.as_mut_ptr() as *mut u8, h_c2.len() * 4) })?;
        let rgb_chw = pixel_shuffle_chw(&h_c2, 192, h8, w8, 8);
        let raw_rgb = unsafe { std::slice::from_raw_parts(rgb_chw.as_ptr() as *const u8, rgb_chw.len() * 4) };
        dev_copy_from(d_vel_rgb_chw, raw_rgb, Some(s))?;
        Ok(())
    }
}

fn pixel_shuffle_seq_to_chw(seq: &[f32], h: usize, w: usize, c_in: usize, r: usize) -> Vec<f32> {
    let c_out = c_in / (r * r);
    let oh = h * r;
    let ow = w * r;
    let mut out = vec![0.0f32; c_out * oh * ow];
    for y in 0..h {
        for x in 0..w {
            let tok = &seq[(y * w + x) * c_in..(y * w + x + 1) * c_in];
            for co in 0..c_out {
                for dy in 0..r {
                    for dx in 0..r {
                        let ci = (co * r + dy) * r + dx;
                        out[(co * oh + y * r + dy) * ow + (x * r + dx)] = tok[ci];
                    }
                }
            }
        }
    }
    out
}

fn pixel_shuffle_chw(src: &[f32], c_in: usize, h: usize, w: usize, r: usize) -> Vec<f32> {
    let c_out = c_in / (r * r);
    let oh = h * r;
    let ow = w * r;
    let mut out = vec![0.0f32; c_out * oh * ow];
    let hw = h * w;
    for co in 0..c_out {
        for dy in 0..r {
            for dx in 0..r {
                let ci = (co * r + dy) * r + dx;
                let s_ch = &src[ci * hw..(ci + 1) * hw];
                for y in 0..h {
                    let oy = y * r + dy;
                    for x in 0..w {
                        out[(co * oh + oy) * ow + (x * r + dx)] = s_ch[y * w + x];
                    }
                }
            }
        }
    }
    out
}
