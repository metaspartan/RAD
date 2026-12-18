use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::Flux3Config;
use crate::scheduler::sinusoidal_timestep_embed;

struct ZImageBlock {
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    to_out: GpuLinear,
    norm_q: DevBuf,
    norm_k: DevBuf,
    attn_norm1: DevBuf,
    attn_norm2: DevBuf,
    ffn_norm1: DevBuf,
    ffn_norm2: DevBuf,
    w13: GpuLinear,
    w2: GpuLinear,
    adaln_mod: Option<GpuLinear>,
}

fn load_zimage_block(src: &WeightSource, prefix: &str, dim: usize, fmt: LinearFormat, has_mod: bool) -> Result<ZImageBlock> {
    let qkv_key = format!("{prefix}.attention.qkv.weight");
    let (to_q, to_k, to_v, to_out, norm_q, norm_k) = if src.has_tensor(&qkv_key) {
        (
            src.load_linear_gpu_sliced(&qkv_key, None, fmt, Some(&[0..dim]), None, false)?,
            src.load_linear_gpu_sliced(&qkv_key, None, fmt, Some(&[dim..2 * dim]), None, false)?,
            src.load_linear_gpu_sliced(&qkv_key, None, fmt, Some(&[2 * dim..3 * dim]), None, false)?,
            src.load_linear_gpu(&format!("{prefix}.attention.out.weight"), None, fmt)?,
            src.load_f32_dev(&format!("{prefix}.attention.q_norm.weight"))?,
            src.load_f32_dev(&format!("{prefix}.attention.k_norm.weight"))?,
        )
    } else {
        (
            src.load_linear_gpu(&format!("{prefix}.attention.to_q.weight"), None, fmt)?,
            src.load_linear_gpu(&format!("{prefix}.attention.to_k.weight"), None, fmt)?,
            src.load_linear_gpu(&format!("{prefix}.attention.to_v.weight"), None, fmt)?,
            src.load_linear_gpu(&format!("{prefix}.attention.to_out.0.weight"), None, fmt)?,
            src.load_f32_dev(&format!("{prefix}.attention.norm_q.weight"))?,
            src.load_f32_dev(&format!("{prefix}.attention.norm_k.weight"))?,
        )
    };
    let adaln_mod = if has_mod {
        Some(src.load_linear_gpu(
            &format!("{prefix}.adaLN_modulation.0.weight"),
            Some(&format!("{prefix}.adaLN_modulation.0.bias")),
            LinearFormat::F32,
        )?)
    } else {
        None
    };
    let w1_key = format!("{prefix}.feed_forward.w1.weight");
    let w3_key = format!("{prefix}.feed_forward.w3.weight");
    Ok(ZImageBlock {
        to_q,
        to_k,
        to_v,
        to_out,
        norm_q,
        norm_k,
        attn_norm1: src.load_f32_dev(&format!("{prefix}.attention_norm1.weight"))?,
        attn_norm2: src.load_f32_dev(&format!("{prefix}.attention_norm2.weight"))?,
        ffn_norm1: src.load_f32_dev(&format!("{prefix}.ffn_norm1.weight"))?,
        ffn_norm2: src.load_f32_dev(&format!("{prefix}.ffn_norm2.weight"))?,
        w13: src.load_linear_gpu_concat(&[&w1_key, &w3_key], fmt)?,
        w2: src.load_linear_gpu(&format!("{prefix}.feed_forward.w2.weight"), None, fmt)?,
        adaln_mod,
    })
}

pub struct ZImageDiT {
    pub cfg: Flux3Config,
    x_emb: GpuLinear,
    cap_norm: DevBuf,
    cap_emb: GpuLinear,
    x_pad_token: DevBuf,
    cap_pad_token: DevBuf,
    t_lin1: GpuLinear,
    t_lin2: GpuLinear,
    noise_refiner: Vec<ZImageBlock>,
    context_refiner: Vec<ZImageBlock>,
    layers: Vec<ZImageBlock>,
    final_mod: GpuLinear,
    final_lin: GpuLinear,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_temb_silu: DevBuf,
    buf_mod: DevBuf,
    buf_eff_w: DevBuf,
    buf_final_scale: DevBuf,
    scratch_cap: usize,
    buf_states: DevBuf,
    buf_norm: DevBuf,
    buf_q: DevBuf,
    buf_k: DevBuf,
    buf_v: DevBuf,
    buf_attn: DevBuf,
    buf_ff_in: DevBuf,
    buf_ff_act: DevBuf,
    buf_xq: DevBuf,
    buf_cap_cache: DevBuf,
    cap_cache_key: Option<(usize, usize)>,
    step_graph: Option<((usize, usize, usize, usize, usize, usize, usize, usize), rad_hip::CapturedGraph)>,
    step_graph_warmed: Option<(usize, usize, usize, usize, usize, usize, usize, usize)>,
    step_graph_failed: bool,
}

impl ZImageDiT {
    pub fn load(path: &Path, prefer_q4: bool) -> Result<Self> {
        Self::load_with_lora(path, prefer_q4, None)
    }

    pub fn load_with_lora(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let cfg = Flux3Config::from_source(&src)?;
        let fmt = if prefer_q4 && !src.is_gguf() { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let dim = cfg.inner_dim();
        let mlp_dim = cfg.mlp_inner_dim();

        let x_emb = src.load_linear_first_of(
            &["all_x_embedder.2-1.weight", "x_embedder.weight"],
            &["all_x_embedder.2-1.bias", "x_embedder.bias"],
            LinearFormat::F32,
        )?;
        let cap_norm = src.load_f32_dev("cap_embedder.0.weight")?;
        let cap_emb = src.load_linear_gpu("cap_embedder.1.weight", Some("cap_embedder.1.bias"), LinearFormat::F32)?;
        let x_pad_token = src.load_f32_dev("x_pad_token")?;
        let cap_pad_token = src.load_f32_dev("cap_pad_token")?;
        let t_lin1 = src.load_linear_gpu("t_embedder.mlp.0.weight", Some("t_embedder.mlp.0.bias"), LinearFormat::F32)?;
        let t_lin2 = src.load_linear_gpu("t_embedder.mlp.2.weight", Some("t_embedder.mlp.2.bias"), LinearFormat::F32)?;

        let mut noise_refiner = Vec::with_capacity(cfg.num_refiner_layers);
        let mut context_refiner = Vec::with_capacity(cfg.num_refiner_layers);
        for i in 0..cfg.num_refiner_layers {
            noise_refiner.push(load_zimage_block(&src, &format!("noise_refiner.{i}"), dim, fmt, true)?);
            context_refiner.push(load_zimage_block(&src, &format!("context_refiner.{i}"), dim, fmt, false)?);
        }
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(load_zimage_block(&src, &format!("layers.{i}"), dim, fmt, true)?);
        }
        let final_mod = src.load_linear_first_of(
            &["all_final_layer.2-1.adaLN_modulation.1.weight", "final_layer.adaLN_modulation.1.weight"],
            &["all_final_layer.2-1.adaLN_modulation.1.bias", "final_layer.adaLN_modulation.1.bias"],
            LinearFormat::F32,
        )?;
        let final_lin = src.load_linear_first_of(
            &["all_final_layer.2-1.linear.weight", "final_layer.linear.weight"],
            &["all_final_layer.2-1.linear.bias", "final_layer.linear.bias"],
            LinearFormat::F32,
        )?;

        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        let init_cap = 1280usize;
        let max_q8_dim = dim.max(mlp_dim).max(cfg.joint_attention_dim);
        Ok(Self {
            x_emb,
            cap_norm,
            cap_emb,
            x_pad_token,
            cap_pad_token,
            t_lin1,
            t_lin2,
            noise_refiner,
            context_refiner,
            layers,
            final_mod,
            final_lin,
            stream,
            buf_tsin: dev_alloc(cfg.timestep_channels * 4)?,
            buf_th: dev_alloc(1024 * 4)?,
            buf_temb: dev_alloc(cfg.adaln_dim * 4)?,
            buf_temb_silu: dev_alloc(cfg.adaln_dim * 4)?,
            buf_mod: dev_alloc(4 * dim * 4)?,
            buf_eff_w: dev_alloc(dim * 4)?,
            buf_final_scale: dev_alloc(dim * 4)?,
            scratch_cap: init_cap,
            buf_states: dev_alloc(init_cap * dim * 4)?,
            buf_norm: dev_alloc(init_cap * dim * 4)?,
            buf_q: dev_alloc(init_cap * dim * 4)?,
            buf_k: dev_alloc(init_cap * dim * 4)?,
            buf_v: dev_alloc(init_cap * dim * 4)?,
            buf_attn: dev_alloc(init_cap * dim * 4)?,
            buf_ff_in: dev_alloc(init_cap * mlp_dim * 2 * 4)?,
            buf_ff_act: dev_alloc(init_cap * mlp_dim * 4)?,
            buf_xq: dev_alloc(init_cap * (max_q8_dim / 32) * 40)?,
            buf_cap_cache: dev_alloc(544 * dim * 4)?,
            cap_cache_key: None,
            step_graph: None,
            step_graph_warmed: None,
            step_graph_failed: false,
            cfg,
        })
    }

    pub fn stream(&self) -> HipStream {
        self.stream
    }

    pub fn reset_txt_cache(&mut self) {
        self.cap_cache_key = None;
        self.step_graph = None;
        self.step_graph_warmed = None;
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<()> {
        if seq_len <= self.scratch_cap {
            return Ok(());
        }
        self.step_graph = None;
        self.step_graph_warmed = None;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let max_q8_dim = dim.max(mlp_dim).max(self.cfg.joint_attention_dim);
        let empty = || DevBuf { ptr: std::ptr::null_mut(), len: 0 };
        self.buf_states = empty();
        self.buf_norm = empty();
        self.buf_q = empty();
        self.buf_k = empty();
        self.buf_v = empty();
        self.buf_attn = empty();
        self.buf_ff_in = empty();
        self.buf_ff_act = empty();
        self.buf_xq = empty();
        self.scratch_cap = 0;
        self.buf_states = dev_alloc(seq_len * dim * 4)?;
        self.buf_norm = dev_alloc(seq_len * dim * 4)?;
        self.buf_q = dev_alloc(seq_len * dim * 4)?;
        self.buf_k = dev_alloc(seq_len * dim * 4)?;
        self.buf_v = dev_alloc(seq_len * dim * 4)?;
        self.buf_attn = dev_alloc(seq_len * dim * 4)?;
        self.buf_ff_in = dev_alloc(seq_len * mlp_dim * 2 * 4)?;
        self.buf_ff_act = dev_alloc(seq_len * mlp_dim * 4)?;
        self.buf_xq = dev_alloc(seq_len * (max_q8_dim / 32) * 40)?;
        self.scratch_cap = seq_len;
        Ok(())
    }

    fn run_block(
        s: HipStream,
        blk: &ZImageBlock,
        x_ptr: *mut f32,
        seq_len: usize,
        dim: usize,
        mlp_dim: usize,
        n_head: usize,
        dh: usize,
        eps: f32,
        cos_ptr: *const f32,
        sin_ptr: *const f32,
        temb_ptr: *const f32,
        mod_ptr: *mut f32,
        eff_w: *mut f32,
        norm: *mut f32,
        q: *mut f32,
        k: *mut f32,
        v: *mut f32,
        attn: *mut f32,
        ff_in: *mut f32,
        ff_act: *mut f32,
        xq: *mut core::ffi::c_void,
    ) -> Result<()> {
        let has_mod = blk.adaln_mod.is_some();
        let can_fuse_q8 = dim <= 8192
            && (dim & 31) == 0
            && matches!(blk.to_q.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(blk.w13.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if let Some(ref mlin) = blk.adaln_mod {
            mlin.matmul(s, temb_ptr, xq, mod_ptr, 1)?;
            unsafe {
                ops_ext::rad_flux_vec_op(s, blk.attn_norm1.ptr as *const f32, mod_ptr, eff_w, dim as i32, 0);
                if can_fuse_q8 {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(s, x_ptr, std::ptr::null(), std::ptr::null(), eff_w, norm, xq, dim as i32, seq_len as i32, eps, 0.0, 1);
                } else {
                    ops_ext::rad_llm_rmsnorm(s, x_ptr, eff_w, norm, dim as i32, seq_len as i32, eps, 0.0);
                    ops::rad_quantize_q8_1(s, norm, xq, dim as i32, seq_len as i32);
                }
            }
        } else {
            unsafe {
                if can_fuse_q8 {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(s, x_ptr, std::ptr::null(), std::ptr::null(), blk.attn_norm1.ptr as *const f32, norm, xq, dim as i32, seq_len as i32, eps, 0.0, 1);
                } else {
                    ops_ext::rad_llm_rmsnorm(s, x_ptr, blk.attn_norm1.ptr as *const f32, norm, dim as i32, seq_len as i32, eps, 0.0);
                    ops::rad_quantize_q8_1(s, norm, xq, dim as i32, seq_len as i32);
                }
            }
        }
        blk.to_q.matmul_prequant(s, xq, norm, q, seq_len)?;
        blk.to_k.matmul_prequant(s, xq, norm, k, seq_len)?;
        blk.to_v.matmul_prequant(s, xq, norm, v, seq_len)?;
        unsafe {
            ops_ext::rad_flux_qk_norm_rope(s, q, k, blk.norm_q.ptr as *const f32, blk.norm_k.ptr as *const f32, cos_ptr, sin_ptr, seq_len as i32, n_head as i32, dh as i32, eps);
            ops_ext::rad_flux_bidir_attn(s, q, k, v, attn, seq_len as i32, n_head as i32, dh as i32);
        }
        blk.to_out.matmul(s, attn, xq, norm, seq_len)?;
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, norm, blk.attn_norm2.ptr as *const f32, norm, dim as i32, seq_len as i32, eps, 0.0);
            if has_mod {
                let gate_msa = mod_ptr.add(dim);
                ops_ext::rad_flux_gated_res_add(s, x_ptr, norm, std::ptr::null(), gate_msa, -(dim as i32), seq_len as i32);
            } else {
                ops_ext::rad_llm_res_add_batch(s, x_ptr, norm, dim as i32, seq_len as i32);
            }
        }

        if has_mod {
            unsafe {
                let scale_mlp = mod_ptr.add(2 * dim);
                ops_ext::rad_flux_vec_op(s, blk.ffn_norm1.ptr as *const f32, scale_mlp, eff_w, dim as i32, 0);
                if can_fuse_q8 {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(s, x_ptr, std::ptr::null(), std::ptr::null(), eff_w, norm, xq, dim as i32, seq_len as i32, eps, 0.0, 1);
                } else {
                    ops_ext::rad_llm_rmsnorm(s, x_ptr, eff_w, norm, dim as i32, seq_len as i32, eps, 0.0);
                    ops::rad_quantize_q8_1(s, norm, xq, dim as i32, seq_len as i32);
                }
            }
        } else {
            unsafe {
                if can_fuse_q8 {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(s, x_ptr, std::ptr::null(), std::ptr::null(), blk.ffn_norm1.ptr as *const f32, norm, xq, dim as i32, seq_len as i32, eps, 0.0, 1);
                } else {
                    ops_ext::rad_llm_rmsnorm(s, x_ptr, blk.ffn_norm1.ptr as *const f32, norm, dim as i32, seq_len as i32, eps, 0.0);
                    ops::rad_quantize_q8_1(s, norm, xq, dim as i32, seq_len as i32);
                }
            }
        }
        blk.w13.matmul_prequant(s, xq, norm, ff_in, seq_len)?;
        let need_q8 = matches!(blk.w2.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
        unsafe {
            ops_ext::rad_flux_swiglu_split(s, ff_in, ff_act, xq, mlp_dim as i32, seq_len as i32, need_q8);
        }
        if need_q8 != 0 {
            blk.w2.matmul_prequant(s, xq, ff_act, norm, seq_len)?;
        } else {
            blk.w2.matmul(s, ff_act, xq, norm, seq_len)?;
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, norm, blk.ffn_norm2.ptr as *const f32, norm, dim as i32, seq_len as i32, eps, 0.0);
            if has_mod {
                let gate_mlp = mod_ptr.add(3 * dim);
                ops_ext::rad_flux_gated_res_add(s, x_ptr, norm, std::ptr::null(), gate_mlp, -(dim as i32), seq_len as i32);
            } else {
                ops_ext::rad_llm_res_add_batch(s, x_ptr, norm, dim as i32, seq_len as i32);
            }
        }
        Ok(())
    }

    fn enqueue_step_cached(
        &self,
        s: HipStream,
        d_img_in: &DevBuf,
        img_ori_len: usize,
        img_pad_len: usize,
        cap_pad_len: usize,
        d_img_cos: &DevBuf,
        d_img_sin: &DevBuf,
        d_uni_cos: &DevBuf,
        d_uni_sin: &DevBuf,
        d_out_ptr: *mut f32,
    ) -> Result<()> {
        let total_len = img_pad_len + cap_pad_len;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        self.t_lin1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, self.t_lin1.n_out as i32);
        }
        self.t_lin2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;

        let x_ptr = self.buf_states.ptr as *mut f32;
        let cap_ptr = unsafe { x_ptr.add(img_pad_len * dim) };

        self.x_emb.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, x_ptr, img_ori_len)?;
        for p in img_ori_len..img_pad_len {
            unsafe {
                rad_hip::hipMemcpyAsync(
                    x_ptr.add(p * dim) as *mut core::ffi::c_void,
                    self.x_pad_token.ptr,
                    dim * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    s,
                );
            }
        }
        for blk in &self.noise_refiner {
            Self::run_block(
                s, blk, x_ptr, img_pad_len, dim, mlp_dim, n_head, dh, eps,
                d_img_cos.ptr as *const f32, d_img_sin.ptr as *const f32,
                self.buf_temb.ptr as *const f32, self.buf_mod.ptr as *mut f32, self.buf_eff_w.ptr as *mut f32,
                self.buf_norm.ptr as *mut f32, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                self.buf_v.ptr as *mut f32, self.buf_attn.ptr as *mut f32,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32,
                self.buf_xq.ptr,
            )?;
        }
        unsafe {
            rad_hip::hipMemcpyAsync(
                cap_ptr as *mut core::ffi::c_void,
                self.buf_cap_cache.ptr,
                cap_pad_len * dim * 4,
                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                s,
            );
        }
        for blk in &self.layers {
            Self::run_block(
                s, blk, x_ptr, total_len, dim, mlp_dim, n_head, dh, eps,
                d_uni_cos.ptr as *const f32, d_uni_sin.ptr as *const f32,
                self.buf_temb.ptr as *const f32, self.buf_mod.ptr as *mut f32, self.buf_eff_w.ptr as *mut f32,
                self.buf_norm.ptr as *mut f32, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                self.buf_v.ptr as *mut f32, self.buf_attn.ptr as *mut f32,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32,
                self.buf_xq.ptr,
            )?;
        }
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_temb.ptr as *const f32, self.buf_temb_silu.ptr as *mut f32, self.cfg.adaln_dim as i32);
        }
        self.final_mod.matmul(s, self.buf_temb_silu.ptr as *const f32, self.buf_xq.ptr, self.buf_final_scale.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_adaln_mod(
                s,
                x_ptr,
                self.buf_final_scale.ptr as *const f32,
                self.buf_norm.ptr as *mut f32,
                dim as i32,
                img_ori_len as i32,
                1e-6,
                2,
            );
        }
        self.final_lin.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out_ptr, img_ori_len)?;
        Ok(())
    }

    pub fn forward(
        &mut self,
        d_img_in: &DevBuf,
        img_ori_len: usize,
        d_cap_in: &DevBuf,
        cap_ori_len: usize,
        sigma: f32,
        d_cap_cos: &DevBuf,
        d_cap_sin: &DevBuf,
        d_img_cos: &DevBuf,
        d_img_sin: &DevBuf,
        d_uni_cos: &DevBuf,
        d_uni_sin: &DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<()> {
        let img_pad_len = ((img_ori_len + 31) / 32) * 32;
        let cap_pad_len = ((cap_ori_len + 31) / 32) * 32;
        let total_len = img_pad_len + cap_pad_len;
        self.ensure_scratch(total_len)?;

        let s = self.stream;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        let t_scaled = (1.0f32 - sigma) * 1000.0f32;
        let sin_emb = sinusoidal_timestep_embed(t_scaled, self.cfg.timestep_channels);
        let raw_sin = unsafe { std::slice::from_raw_parts(sin_emb.as_ptr() as *const u8, sin_emb.len() * 4) };
        dev_copy_from(&mut self.buf_tsin, raw_sin, Some(s))?;

        let cap_key = (d_cap_in.ptr as usize, cap_ori_len);
        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        if !cfg!(target_os = "macos") && !no_graph && !self.step_graph_failed && self.cap_cache_key == Some(cap_key) {
            let gkey = (
                d_img_in.ptr as usize, img_ori_len, cap_pad_len,
                d_img_cos.ptr as usize, d_img_sin.ptr as usize,
                d_uni_cos.ptr as usize, d_uni_sin.ptr as usize,
                d_out.ptr as usize,
            );
            if self.step_graph.as_ref().map(|(k, _)| *k != gkey).unwrap_or(false) {
                self.step_graph = None;
            }
            if self.step_graph.is_none() {
                if self.step_graph_warmed != Some(gkey) {
                    self.step_graph_warmed = Some(gkey);
                    self.enqueue_step_cached(s, d_img_in, img_ori_len, img_pad_len, cap_pad_len, d_img_cos, d_img_sin, d_uni_cos, d_uni_sin, d_out.ptr as *mut f32)?;
                    return Ok(());
                }
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let out_ptr = d_out.ptr as *mut f32;
                let mut cap_ok = false;
                let cap = unsafe {
                    rad_hip::CapturedGraph::capture(|gs| {
                        if self.enqueue_step_cached(gs, d_img_in, img_ori_len, img_pad_len, cap_pad_len, d_img_cos, d_img_sin, d_uni_cos, d_uni_sin, out_ptr).is_ok() {
                            cap_ok = true;
                        }
                    })
                };
                if let (true, Ok(g)) = (cap_ok, cap) {
                    self.step_graph = Some((gkey, g));
                } else {
                    self.step_graph_failed = true;
                }
            }
            if let Some((_, ref g)) = self.step_graph {
                g.launch_on(s).map_err(rad_hip::HipFail)?;
                return Ok(());
            }
        }
        if self.cap_cache_key == Some(cap_key) {
            return self.enqueue_step_cached(s, d_img_in, img_ori_len, img_pad_len, cap_pad_len, d_img_cos, d_img_sin, d_uni_cos, d_uni_sin, d_out.ptr as *mut f32);
        }

        self.t_lin1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, self.t_lin1.n_out as i32);
        }
        self.t_lin2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;

        let x_ptr = self.buf_states.ptr as *mut f32;
        let cap_ptr = unsafe { x_ptr.add(img_pad_len * dim) };

        self.x_emb.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, x_ptr, img_ori_len)?;
        for p in img_ori_len..img_pad_len {
            unsafe {
                rad_hip::hipMemcpyAsync(
                    x_ptr.add(p * dim) as *mut core::ffi::c_void,
                    self.x_pad_token.ptr,
                    dim * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    s,
                );
            }
        }
        for blk in &self.noise_refiner {
            Self::run_block(
                s, blk, x_ptr, img_pad_len, dim, mlp_dim, n_head, dh, eps,
                d_img_cos.ptr as *const f32, d_img_sin.ptr as *const f32,
                self.buf_temb.ptr as *const f32, self.buf_mod.ptr as *mut f32, self.buf_eff_w.ptr as *mut f32,
                self.buf_norm.ptr as *mut f32, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                self.buf_v.ptr as *mut f32, self.buf_attn.ptr as *mut f32,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32,
                self.buf_xq.ptr,
            )?;
        }

        if self.cap_cache_key == Some(cap_key) {
            unsafe {
                rad_hip::hipMemcpyAsync(
                    cap_ptr as *mut core::ffi::c_void,
                    self.buf_cap_cache.ptr,
                    cap_pad_len * dim * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    s,
                );
            }
        } else {
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    s,
                    d_cap_in.ptr as *const f32,
                    self.cap_norm.ptr as *const f32,
                    self.buf_norm.ptr as *mut f32,
                    self.cfg.joint_attention_dim as i32,
                    cap_ori_len as i32,
                    eps,
                    0.0,
                );
            }
            self.cap_emb.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, cap_ptr, cap_ori_len)?;
            for p in cap_ori_len..cap_pad_len {
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        cap_ptr.add(p * dim) as *mut core::ffi::c_void,
                        self.cap_pad_token.ptr,
                        dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                }
            }
            for blk in &self.context_refiner {
                Self::run_block(
                    s, blk, cap_ptr, cap_pad_len, dim, mlp_dim, n_head, dh, eps,
                    d_cap_cos.ptr as *const f32, d_cap_sin.ptr as *const f32,
                    self.buf_temb.ptr as *const f32, self.buf_mod.ptr as *mut f32, self.buf_eff_w.ptr as *mut f32,
                    self.buf_norm.ptr as *mut f32, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                    self.buf_v.ptr as *mut f32, self.buf_attn.ptr as *mut f32,
                    self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32,
                    self.buf_xq.ptr,
                )?;
            }
            if cap_pad_len <= 544 {
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        self.buf_cap_cache.ptr,
                        cap_ptr as *const core::ffi::c_void,
                        cap_pad_len * dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                }
                self.cap_cache_key = Some(cap_key);
            }
        }

        for blk in &self.layers {
            Self::run_block(
                s, blk, x_ptr, total_len, dim, mlp_dim, n_head, dh, eps,
                d_uni_cos.ptr as *const f32, d_uni_sin.ptr as *const f32,
                self.buf_temb.ptr as *const f32, self.buf_mod.ptr as *mut f32, self.buf_eff_w.ptr as *mut f32,
                self.buf_norm.ptr as *mut f32, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                self.buf_v.ptr as *mut f32, self.buf_attn.ptr as *mut f32,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32,
                self.buf_xq.ptr,
            )?;
        }

        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_temb.ptr as *const f32, self.buf_temb_silu.ptr as *mut f32, self.cfg.adaln_dim as i32);
        }
        self.final_mod.matmul(s, self.buf_temb_silu.ptr as *const f32, self.buf_xq.ptr, self.buf_final_scale.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_adaln_mod(
                s,
                x_ptr,
                self.buf_final_scale.ptr as *const f32,
                self.buf_norm.ptr as *mut f32,
                dim as i32,
                img_ori_len as i32,
                1e-6,
                2,
            );
        }
        self.final_lin.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out.ptr as *mut f32, img_ori_len)?;
        self.step_graph_warmed = Some((
            d_img_in.ptr as usize, img_ori_len, cap_pad_len,
            d_img_cos.ptr as usize, d_img_sin.ptr as usize,
            d_uni_cos.ptr as usize, d_uni_sin.ptr as usize,
            d_out.ptr as usize,
        ));
        Ok(())
    }
}
