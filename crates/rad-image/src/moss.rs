use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::Flux3Config;
use crate::scheduler::sinusoidal_timestep_embed;

struct MossTextBlock {
    norm1: DevBuf,
    norm2: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    qkv: GpuLinear,
    proj: GpuLinear,
    ffn_gate: GpuLinear,
    ffn_up: GpuLinear,
    ffn_down: GpuLinear,
}

struct MossBlock {
    norm1: DevBuf,
    norm2: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    q: GpuLinear,
    k: GpuLinear,
    v: GpuLinear,
    o: GpuLinear,
    ffn_up_gate: GpuLinear,
    ffn_down: GpuLinear,
}

pub struct MossImageDiT {
    pub cfg: Flux3Config,
    video_embedder: GpuLinear,
    time_lin1: GpuLinear,
    time_lin2: GpuLinear,
    shared_mod: GpuLinear,
    head_mod: GpuLinear,
    final_norm: DevBuf,
    final_linear: GpuLinear,
    text_proj: GpuLinear,
    text_blocks: Vec<MossTextBlock>,
    layers: Vec<MossBlock>,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_mod6: DevBuf,
    buf_mod2: DevBuf,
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
    buf_txt_cache: DevBuf,
    txt_cache_key: Option<(usize, usize)>,
    step_graph: Option<((usize, usize, usize, usize, usize, usize, bool), rad_hip::CapturedGraph)>,
    step_graph_warmed: Option<(usize, usize, usize, usize, usize, usize, bool)>,
    step_graph_failed: bool,
}

impl MossImageDiT {
    pub fn load(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let cfg = Flux3Config::from_source(&src)?;
        let fmt = if prefer_q4 && !src.is_gguf() { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let dim = cfg.inner_dim();
        let ffn_dim = cfg.mlp_inner_dim();
        let pfx = if src.has_tensor("model.diffusion_model.video_embedder.weight") {
            "model.diffusion_model."
        } else if src.has_tensor("diffusion_model.video_embedder.weight") {
            "diffusion_model."
        } else {
            ""
        };
        let video_embedder = src.load_linear_gpu(
            &format!("{pfx}video_embedder.weight"),
            Some(&format!("{pfx}video_embedder.bias")),
            LinearFormat::F32,
        )?;
        let time_lin1 = src.load_linear_gpu(
            &format!("{pfx}time_embedding.0.weight"),
            Some(&format!("{pfx}time_embedding.0.bias")),
            LinearFormat::F32,
        )?;
        let time_lin2 = src.load_linear_gpu(
            &format!("{pfx}time_embedding.2.weight"),
            Some(&format!("{pfx}time_embedding.2.bias")),
            LinearFormat::F32,
        )?;
        let shared_mod = src.load_linear_gpu(
            &format!("{pfx}shared_block_modulation.weight"),
            Some(&format!("{pfx}shared_block_modulation.bias")),
            LinearFormat::F32,
        )?;
        let head_mod = src.load_linear_gpu(
            &format!("{pfx}video_head_modulation.weight"),
            Some(&format!("{pfx}video_head_modulation.bias")),
            LinearFormat::F32,
        )?;
        let final_norm = src.load_f32_dev(&format!("{pfx}final_norm_video.weight"))?;
        let final_linear = src.load_linear_gpu(
            &format!("{pfx}final_linear_video.weight"),
            None,
            LinearFormat::F32,
        )?;
        let text_proj = src.load_linear_gpu(
            &format!("{pfx}text_embedder.proj.weight"),
            Some(&format!("{pfx}text_embedder.proj.bias")),
            fmt,
        )?;
        let mut text_blocks = Vec::new();
        for i in 0..cfg.num_refiner_layers {
            let bp = format!("{pfx}text_embedder.blocks.{i}");
            if !src.has_tensor(&format!("{bp}.qkv.weight")) {
                break;
            }
            text_blocks.push(MossTextBlock {
                norm1: src.load_f32_dev(&format!("{bp}.norm1.weight"))?,
                norm2: src.load_f32_dev(&format!("{bp}.norm2.weight"))?,
                q_norm: src.load_f32_dev(&format!("{bp}.q_norm.weight"))?,
                k_norm: src.load_f32_dev(&format!("{bp}.k_norm.weight"))?,
                qkv: src.load_linear_gpu(&format!("{bp}.qkv.weight"), Some(&format!("{bp}.qkv.bias")), fmt)?,
                proj: src.load_linear_gpu(&format!("{bp}.proj.weight"), Some(&format!("{bp}.proj.bias")), fmt)?,
                ffn_gate: src.load_linear_gpu(&format!("{bp}.ffn_gate.weight"), Some(&format!("{bp}.ffn_gate.bias")), fmt)?,
                ffn_up: src.load_linear_gpu(&format!("{bp}.ffn_up.weight"), Some(&format!("{bp}.ffn_up.bias")), fmt)?,
                ffn_down: src.load_linear_gpu(&format!("{bp}.ffn_down.weight"), Some(&format!("{bp}.ffn_down.bias")), fmt)?,
            });
        }
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let bp = format!("{pfx}layers.{i}");
            layers.push(MossBlock {
                norm1: src.load_f32_dev(&format!("{bp}.norm1.weight"))?,
                norm2: src.load_f32_dev(&format!("{bp}.norm2.weight"))?,
                q_norm: src.load_f32_dev(&format!("{bp}.q_norm.weight"))?,
                k_norm: src.load_f32_dev(&format!("{bp}.k_norm.weight"))?,
                q: src.load_linear_gpu(&format!("{bp}.proj.q.weight"), None, fmt)?,
                k: src.load_linear_gpu(&format!("{bp}.proj.k.weight"), None, fmt)?,
                v: src.load_linear_gpu(&format!("{bp}.proj.v.weight"), None, fmt)?,
                o: src.load_linear_gpu(&format!("{bp}.proj.o.weight"), None, fmt)?,
                ffn_up_gate: src.load_linear_gpu(&format!("{bp}.proj.ffn_up_gate.weight"), None, fmt)?,
                ffn_down: src.load_linear_gpu(&format!("{bp}.proj.ffn_down.weight"), None, fmt)?,
            });
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        let init_cap = 1536usize;
        let max_q8 = dim.max(ffn_dim * 2).max(cfg.joint_attention_dim);
        Ok(Self {
            video_embedder,
            time_lin1,
            time_lin2,
            shared_mod,
            head_mod,
            final_norm,
            final_linear,
            text_proj,
            text_blocks,
            layers,
            stream,
            buf_tsin: dev_alloc(cfg.timestep_channels * 4)?,
            buf_th: dev_alloc(dim * 4)?,
            buf_temb: dev_alloc(dim * 4)?,
            buf_mod6: dev_alloc(dim * 6 * 4)?,
            buf_mod2: dev_alloc(dim * 2 * 4)?,
            scratch_cap: init_cap,
            buf_states: dev_alloc(init_cap * dim * 4)?,
            buf_norm: dev_alloc(init_cap * dim * 4)?,
            buf_q: dev_alloc(init_cap * dim * 3 * 4)?,
            buf_k: dev_alloc(init_cap * dim * 4)?,
            buf_v: dev_alloc(init_cap * dim * 4)?,
            buf_attn: dev_alloc(init_cap * dim * 4)?,
            buf_ff_in: dev_alloc(init_cap * ffn_dim * 2 * 4)?,
            buf_ff_act: dev_alloc(init_cap * ffn_dim * 4)?,
            buf_xq: dev_alloc(init_cap * (max_q8 / 32) * 40)?,
            buf_txt_cache: dev_alloc(1024 * dim * 4)?,
            txt_cache_key: None,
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
        self.txt_cache_key = None;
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
        let ffn_dim = self.cfg.mlp_inner_dim();
        let max_q8 = dim.max(ffn_dim * 2).max(self.cfg.joint_attention_dim);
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
        self.buf_q = dev_alloc(seq_len * dim * 3 * 4)?;
        self.buf_k = dev_alloc(seq_len * dim * 4)?;
        self.buf_v = dev_alloc(seq_len * dim * 4)?;
        self.buf_attn = dev_alloc(seq_len * dim * 4)?;
        self.buf_ff_in = dev_alloc(seq_len * ffn_dim * 2 * 4)?;
        self.buf_ff_act = dev_alloc(seq_len * ffn_dim * 4)?;
        self.buf_xq = dev_alloc(seq_len * (max_q8 / 32) * 40)?;
        self.scratch_cap = seq_len;
        Ok(())
    }

    fn run_text_refiner(
        &mut self,
        d_txt_in: &DevBuf,
        txt_len: usize,
        d_txt_cos: &DevBuf,
        d_txt_sin: &DevBuf,
    ) -> Result<()> {
        let s = self.stream;
        let dim = self.cfg.inner_dim();
        let ffn_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;
        if self.buf_txt_cache.len < txt_len * dim * 4 {
            self.buf_txt_cache = dev_alloc(txt_len * dim * 4)?;
        }
        let dst = self.buf_txt_cache.ptr as *mut f32;
        self.text_proj.matmul(s, d_txt_in.ptr as *const f32, self.buf_xq.ptr, dst, txt_len)?;
        for blk in &self.text_blocks {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, dst, blk.norm1.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0.0);
            }
            blk.qkv.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, txt_len)?;
            let qkv_base = self.buf_q.ptr as *const f32;
            let q_p = self.buf_ff_in.ptr as *mut f32;
            let k_p = self.buf_k.ptr as *mut f32;
            let v_p = self.buf_v.ptr as *mut f32;
            for t in 0..txt_len {
                unsafe {
                    let row = qkv_base.add(t * dim * 3);
                    rad_hip::hipMemcpyAsync(q_p.add(t * dim) as *mut core::ffi::c_void, row as *const core::ffi::c_void, dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    rad_hip::hipMemcpyAsync(k_p.add(t * dim) as *mut core::ffi::c_void, row.add(dim) as *const core::ffi::c_void, dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    rad_hip::hipMemcpyAsync(v_p.add(t * dim) as *mut core::ffi::c_void, row.add(dim * 2) as *const core::ffi::c_void, dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
            }
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(s, q_p, k_p, blk.q_norm.ptr as *const f32, blk.k_norm.ptr as *const f32, d_txt_cos.ptr as *const f32, d_txt_sin.ptr as *const f32, txt_len as i32, n_head as i32, dh as i32, eps);
                ops_ext::rad_flux_bidir_attn(s, q_p, k_p, v_p, self.buf_attn.ptr as *mut f32, txt_len as i32, n_head as i32, dh as i32);
            }
            blk.proj.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, dst, self.buf_norm.ptr as *const f32, dim as i32, txt_len as i32);
                ops_ext::rad_llm_rmsnorm(s, dst, blk.norm2.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0.0);
            }
            blk.ffn_gate.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_in.ptr as *mut f32, txt_len)?;
            blk.ffn_up.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_act.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_llm_situ_mul(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, (txt_len * ffn_dim) as i32, 4.0);
            }
            blk.ffn_down.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, dst, self.buf_norm.ptr as *const f32, dim as i32, txt_len as i32);
            }
        }
        Ok(())
    }

    fn enqueue_step_body(
        &self,
        s: HipStream,
        d_img_in: &DevBuf,
        img_len: usize,
        txt_len: usize,
        d_joint_cos: &DevBuf,
        d_joint_sin: &DevBuf,
        d_out_ptr: *mut f32,
        skip_layer_22: bool,
    ) -> Result<()> {
        let total_len = img_len + txt_len;
        let dim = self.cfg.inner_dim();
        let ffn_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        self.time_lin1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, dim as i32);
        }
        self.time_lin2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_temb.ptr as *const f32, self.buf_th.ptr as *mut f32, dim as i32);
        }
        self.shared_mod.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_mod6.ptr as *mut f32, 1)?;
        self.head_mod.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_mod2.ptr as *mut f32, 1)?;

        let img_ptr = self.buf_states.ptr as *mut f32;
        let txt_ptr = unsafe { img_ptr.add(img_len * dim) };
        self.video_embedder.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, img_ptr, img_len)?;
        unsafe {
            rad_hip::hipMemcpyAsync(txt_ptr as *mut core::ffi::c_void, self.buf_txt_cache.ptr, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
        }

        let mod_a = self.buf_mod6.ptr as *const f32;
        let gate_a = unsafe { mod_a.add(2 * dim) };
        let mod_f = unsafe { mod_a.add(3 * dim) };
        let gate_f = unsafe { mod_a.add(5 * dim) };
        let fused_q8 = !cfg!(target_os = "macos") && (dim & 31) == 0 && dim <= 8192;

        for (li, blk) in self.layers.iter().enumerate() {
            if skip_layer_22 && li == 22 {
                continue;
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, img_ptr, blk.norm1.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, total_len as i32, eps, 0.0);
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, self.buf_norm.ptr as *const f32, mod_a, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, total_len as i32, eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, mod_a, self.buf_norm.ptr as *mut f32, dim as i32, total_len as i32, eps, 0);
                    ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, dim as i32, total_len as i32);
                }
            }
            blk.q.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, total_len)?;
            blk.k.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_k.ptr as *mut f32, total_len)?;
            blk.v.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_v.ptr as *mut f32, total_len)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(
                    s,
                    self.buf_q.ptr as *mut f32,
                    self.buf_k.ptr as *mut f32,
                    blk.q_norm.ptr as *const f32,
                    blk.k_norm.ptr as *const f32,
                    d_joint_cos.ptr as *const f32,
                    d_joint_sin.ptr as *const f32,
                    total_len as i32,
                    n_head as i32,
                    dh as i32,
                    eps,
                );
                ops_ext::rad_flux_bidir_attn(
                    s,
                    self.buf_q.ptr as *const f32,
                    self.buf_k.ptr as *const f32,
                    self.buf_v.ptr as *const f32,
                    self.buf_attn.ptr as *mut f32,
                    total_len as i32,
                    n_head as i32,
                    dh as i32,
                );
            }
            blk.o.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, total_len)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, img_ptr, self.buf_norm.ptr as *const f32, std::ptr::null(), gate_a, dim as i32, total_len as i32);
                ops_ext::rad_llm_rmsnorm(s, img_ptr, blk.norm2.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, total_len as i32, eps, 0.0);
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, self.buf_norm.ptr as *const f32, mod_f, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, total_len as i32, eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, mod_f, self.buf_norm.ptr as *mut f32, dim as i32, total_len as i32, eps, 0);
                    ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, dim as i32, total_len as i32);
                }
            }
            blk.ffn_up_gate.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_ff_in.ptr as *mut f32, total_len)?;
            for t in 0..total_len {
                unsafe {
                    let row = (self.buf_ff_in.ptr as *const f32).add(t * ffn_dim * 2);
                    let up = row;
                    let gate = row.add(ffn_dim);
                    let dst = (self.buf_ff_act.ptr as *mut f32).add(t * ffn_dim);
                    ops_ext::rad_llm_situ_mul(s, gate, up, dst, ffn_dim as i32, 4.0);
                }
            }
            blk.ffn_down.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, total_len)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, img_ptr, self.buf_norm.ptr as *const f32, std::ptr::null(), gate_f, dim as i32, total_len as i32);
            }
        }

        unsafe {
            ops_ext::rad_llm_rmsnorm(s, img_ptr, self.final_norm.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 0.0);
            ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, self.buf_mod2.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 0);
        }
        self.final_linear.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out_ptr, img_len)?;
        let _ = upload_f32;
        Ok(())
    }

    pub fn forward(
        &mut self,
        d_img_in: &DevBuf,
        img_len: usize,
        d_txt_in: &DevBuf,
        txt_len: usize,
        sigma: f32,
        d_txt_cos: &DevBuf,
        d_txt_sin: &DevBuf,
        d_joint_cos: &DevBuf,
        d_joint_sin: &DevBuf,
        d_out: &mut DevBuf,
        skip_layer_22: bool,
    ) -> Result<()> {
        let total_len = img_len + txt_len;
        self.ensure_scratch(total_len)?;
        let txt_key = (d_txt_in.ptr as usize, txt_len);
        if self.txt_cache_key != Some(txt_key) {
            self.step_graph = None;
            self.step_graph_warmed = None;
            self.run_text_refiner(d_txt_in, txt_len, d_txt_cos, d_txt_sin)?;
            self.txt_cache_key = Some(txt_key);
        }
        let s = self.stream;
        let sin_emb = sinusoidal_timestep_embed(sigma * 1000.0, self.cfg.timestep_channels);
        let raw_sin = unsafe { std::slice::from_raw_parts(sin_emb.as_ptr() as *const u8, sin_emb.len() * 4) };
        dev_copy_from(&mut self.buf_tsin, raw_sin, Some(s))?;

        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        if !cfg!(target_os = "macos") && !no_graph && !self.step_graph_failed {
            let gkey = (
                d_img_in.ptr as usize, img_len, txt_len,
                d_joint_cos.ptr as usize, d_joint_sin.ptr as usize, d_out.ptr as usize,
                skip_layer_22,
            );
            if self.step_graph.as_ref().map(|(k, _)| *k != gkey).unwrap_or(false) {
                self.step_graph = None;
            }
            if self.step_graph.is_none() {
                if self.step_graph_warmed != Some(gkey) {
                    self.step_graph_warmed = Some(gkey);
                    return self.enqueue_step_body(s, d_img_in, img_len, txt_len, d_joint_cos, d_joint_sin, d_out.ptr as *mut f32, skip_layer_22);
                }
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let out_ptr = d_out.ptr as *mut f32;
                let mut cap_ok = false;
                let cap = unsafe {
                    rad_hip::CapturedGraph::capture(|gs| {
                        if self.enqueue_step_body(gs, d_img_in, img_len, txt_len, d_joint_cos, d_joint_sin, out_ptr, skip_layer_22).is_ok() {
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
        self.enqueue_step_body(s, d_img_in, img_len, txt_len, d_joint_cos, d_joint_sin, d_out.ptr as *mut f32, skip_layer_22)
    }
}
