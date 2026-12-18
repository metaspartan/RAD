use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::Flux3Config;
use crate::scheduler::sinusoidal_timestep_embed;

struct Qwen21Block {
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    to_out: GpuLinear,
    norm_q: DevBuf,
    norm_k: DevBuf,
    ff_gate_up: GpuLinear,
    ff_out: GpuLinear,
}

fn load_qwen21_block(src: &WeightSource, pfx: &str, i: usize, fmt: LinearFormat) -> Result<Qwen21Block> {
    let bp = format!("{pfx}transformer_blocks.{i}");
    let gu_key = format!("{bp}.img_mlp.gate_up.weight");
    let ff_gate_up = if src.has_tensor(&gu_key) {
        src.load_linear_gpu(&gu_key, None, fmt)?
    } else {
        let g_key = format!("{bp}.img_mlp.gate_layer.weight");
        let u_key = format!("{bp}.img_mlp.proj.weight");
        src.load_linear_gpu_concat(&[&g_key, &u_key], fmt)?
    };
    Ok(Qwen21Block {
        to_q: src.load_linear_gpu(&format!("{bp}.attn.to_q.weight"), None, fmt)?,
        to_k: src.load_linear_gpu(&format!("{bp}.attn.to_k.weight"), None, fmt)?,
        to_v: src.load_linear_gpu(&format!("{bp}.attn.to_v.weight"), None, fmt)?,
        to_out: src.load_linear_gpu(&format!("{bp}.attn.to_out.0.weight"), None, fmt)?,
        norm_q: src.load_f32_dev(&format!("{bp}.attn.norm_q.weight"))?,
        norm_k: src.load_f32_dev(&format!("{bp}.attn.norm_k.weight"))?,
        ff_gate_up,
        ff_out: src.load_linear_gpu(&format!("{bp}.img_mlp.out.weight"), None, fmt)?,
    })
}

pub struct Qwen21DiT {
    pub cfg: Flux3Config,
    img_in: GpuLinear,
    txt_norm: DevBuf,
    txt_in1: GpuLinear,
    txt_in2: GpuLinear,
    t_lin1: GpuLinear,
    t_lin2: GpuLinear,
    modulation: GpuLinear,
    blocks: Vec<Qwen21Block>,
    norm_out_lin: GpuLinear,
    proj_out: GpuLinear,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_temb_silu: DevBuf,
    buf_mod_zero: DevBuf,
    buf_mod_t: DevBuf,
    buf_norm_out_scale: DevBuf,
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
    prefix_k: Vec<DevBuf>,
    prefix_v: Vec<DevBuf>,
    prefix_cap: usize,
    prefix_key: Option<(usize, usize)>,
    step_graph: Option<((usize, usize, usize, usize, usize, usize), rad_hip::CapturedGraph)>,
    step_graph_warmed: Option<(usize, usize, usize, usize, usize, usize)>,
    step_graph_failed: bool,
}

impl Qwen21DiT {
    pub fn load(path: &Path, prefer_q4: bool) -> Result<Self> {
        Self::load_with_lora(path, prefer_q4, None)
    }

    pub fn load_with_lora(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let cfg = Flux3Config::from_source(&src)?;
        let fmt = if prefer_q4 && !src.is_gguf() { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let dim = cfg.inner_dim();
        let mlp_dim = cfg.mlp_inner_dim();
        let pfx = if src.has_tensor("model.diffusion_model.txt_in.text_norm.weight") {
            "model.diffusion_model."
        } else {
            ""
        };

        let img_in = src.load_linear_gpu(&format!("{pfx}img_in.weight"), None, LinearFormat::F32)?;
        let txt_norm = src.load_f32_dev(&format!("{pfx}txt_in.text_norm.weight"))?;
        let txt_in1 = src.load_linear_gpu(&format!("{pfx}txt_in.in_layer.weight"), None, LinearFormat::F32)?;
        let txt_in2 = src.load_linear_gpu(&format!("{pfx}txt_in.out_layer.weight"), None, LinearFormat::F32)?;
        let t_lin1 = src.load_linear_gpu(&format!("{pfx}time_text_embed.timestep_embedder.linear_1.weight"), None, LinearFormat::F32)?;
        let t_lin2 = src.load_linear_gpu(&format!("{pfx}time_text_embed.timestep_embedder.linear_2.weight"), None, LinearFormat::F32)?;
        let modulation = src.load_linear_gpu(&format!("{pfx}modulation.1.weight"), None, LinearFormat::F32)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(load_qwen21_block(&src, pfx, i, fmt)?);
        }
        let norm_out_lin = src.load_linear_gpu(&format!("{pfx}norm_out.linear.weight"), None, LinearFormat::F32)?;
        let proj_out = src.load_linear_gpu(&format!("{pfx}proj_out.weight"), None, LinearFormat::F32)?;

        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }

        let init_cap = 1280usize;
        let max_q8_dim = dim.max(mlp_dim);
        let mut buf_tsin = dev_alloc(cfg.timestep_channels * 4)?;
        let buf_th = dev_alloc(dim * 4)?;
        let buf_temb = dev_alloc(dim * 4)?;
        let buf_temb_silu = dev_alloc(dim * 4)?;
        let buf_mod_zero = dev_alloc(4 * dim * 4)?;
        let buf_xq = dev_alloc(init_cap * (max_q8_dim / 32) * 40)?;

        let sin0 = sinusoidal_timestep_embed(0.0, cfg.timestep_channels);
        let raw0 = unsafe { std::slice::from_raw_parts(sin0.as_ptr() as *const u8, sin0.len() * 4) };
        dev_copy_from(&mut buf_tsin, raw0, Some(stream))?;
        t_lin1.matmul(stream, buf_tsin.ptr as *const f32, buf_xq.ptr, buf_th.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(stream, buf_th.ptr as *const f32, buf_th.ptr as *mut f32, dim as i32);
        }
        t_lin2.matmul(stream, buf_th.ptr as *const f32, buf_xq.ptr, buf_temb.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(stream, buf_temb.ptr as *const f32, buf_temb_silu.ptr as *mut f32, dim as i32);
        }
        modulation.matmul(stream, buf_temb_silu.ptr as *const f32, buf_xq.ptr, buf_mod_zero.ptr as *mut f32, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(stream) };

        let prefix_cap = 128usize;
        let mut prefix_k = Vec::with_capacity(cfg.num_layers);
        let mut prefix_v = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            prefix_k.push(dev_alloc(prefix_cap * dim * 4)?);
            prefix_v.push(dev_alloc(prefix_cap * dim * 4)?);
        }

        Ok(Self {
            img_in,
            txt_norm,
            txt_in1,
            txt_in2,
            t_lin1,
            t_lin2,
            modulation,
            blocks,
            norm_out_lin,
            proj_out,
            stream,
            buf_tsin,
            buf_th,
            buf_temb,
            buf_temb_silu,
            buf_mod_zero,
            buf_mod_t: dev_alloc(4 * dim * 4)?,
            buf_norm_out_scale: dev_alloc(dim * 4)?,
            scratch_cap: init_cap,
            buf_states: dev_alloc(init_cap * dim * 4)?,
            buf_norm: dev_alloc(init_cap * dim * 4)?,
            buf_q: dev_alloc(init_cap * dim * 4)?,
            buf_k: dev_alloc(init_cap * dim * 4)?,
            buf_v: dev_alloc(init_cap * dim * 4)?,
            buf_attn: dev_alloc(init_cap * dim * 4)?,
            buf_ff_in: dev_alloc(init_cap * mlp_dim * 2 * 4)?,
            buf_ff_act: dev_alloc(init_cap * mlp_dim * 4)?,
            buf_xq,
            prefix_k,
            prefix_v,
            prefix_cap,
            prefix_key: None,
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
        self.prefix_key = None;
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
        let max_q8_dim = dim.max(mlp_dim);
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

    fn ensure_prefix_cap(&mut self, txt_len: usize) -> Result<()> {
        if txt_len <= self.prefix_cap {
            return Ok(());
        }
        let dim = self.cfg.inner_dim();
        let nl = self.cfg.num_layers;
        self.prefix_k.clear();
        self.prefix_v.clear();
        for _ in 0..nl {
            self.prefix_k.push(dev_alloc(txt_len * dim * 4)?);
            self.prefix_v.push(dev_alloc(txt_len * dim * 4)?);
        }
        self.prefix_cap = txt_len;
        self.prefix_key = None;
        Ok(())
    }

    fn run_mlp(
        s: HipStream,
        blk: &Qwen21Block,
        norm: *const f32,
        seq_len: usize,
        dim: usize,
        mlp_dim: usize,
        ff_in: *mut f32,
        ff_act: *mut f32,
        out: *mut f32,
        xq: *mut core::ffi::c_void,
        xq_ready: bool,
    ) -> Result<()> {
        if !xq_ready {
            unsafe {
                ops::rad_quantize_q8_1(s, norm, xq, dim as i32, seq_len as i32);
            }
        }
        let need_q8 = matches!(blk.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
        blk.ff_gate_up.matmul_prequant(s, xq, norm, ff_in, seq_len)?;
        unsafe {
            ops_ext::rad_flux_swiglu_split(s, ff_in, ff_act, xq, mlp_dim as i32, seq_len as i32, need_q8);
        }
        if need_q8 != 0 {
            blk.ff_out.matmul_prequant(s, xq, ff_act, out, seq_len)?;
        } else {
            blk.ff_out.matmul(s, ff_act, xq, out, seq_len)?;
        }
        Ok(())
    }

    fn prefill_prefix(&mut self, d_txt_in: &DevBuf, txt_len: usize, d_txt_cos: &DevBuf, d_txt_sin: &DevBuf) -> Result<()> {
        self.ensure_prefix_cap(txt_len)?;
        let s = self.stream;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        let x_ptr = self.buf_states.ptr as *mut f32;
        let norm_ptr = self.buf_norm.ptr as *mut f32;
        let txt_in_dim = self.cfg.joint_attention_dim;
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, d_txt_in.ptr as *const f32, self.txt_norm.ptr as *const f32, norm_ptr, txt_in_dim as i32, txt_len as i32, eps, 1.0);
        }
        self.txt_in1.matmul(s, norm_ptr, self.buf_xq.ptr, x_ptr, txt_len)?;
        unsafe {
            ops_ext::rad_flux_vec_op(s, x_ptr, std::ptr::null(), x_ptr, (txt_len * dim) as i32, 1);
        }
        self.txt_in2.matmul(s, x_ptr, self.buf_xq.ptr, norm_ptr, txt_len)?;
        unsafe {
            rad_hip::hipMemcpyAsync(x_ptr as *mut core::ffi::c_void, norm_ptr as *const core::ffi::c_void, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
        }

        let mod0 = self.buf_mod_zero.ptr as *const f32;
        let scale1 = mod0;
        let gate1 = unsafe { mod0.add(dim) };
        let scale2 = unsafe { mod0.add(2 * dim) };
        let gate2 = unsafe { mod0.add(3 * dim) };

        let fused_q8 = !cfg!(target_os = "macos") && (dim & 31) == 0 && dim <= 8192;
        for (li, blk) in self.blocks.iter().enumerate() {
            unsafe {
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, x_ptr, scale1, norm_ptr, self.buf_xq.ptr, dim as i32, txt_len as i32, eps, 2, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, x_ptr, scale1, norm_ptr, dim as i32, txt_len as i32, eps, 2);
                    ops::rad_quantize_q8_1(s, norm_ptr, self.buf_xq.ptr, dim as i32, txt_len as i32);
                }
            }
            blk.to_q.matmul_prequant(s, self.buf_xq.ptr, norm_ptr, self.buf_q.ptr as *mut f32, txt_len)?;
            blk.to_k.matmul_prequant(s, self.buf_xq.ptr, norm_ptr, self.buf_k.ptr as *mut f32, txt_len)?;
            blk.to_v.matmul_prequant(s, self.buf_xq.ptr, norm_ptr, self.buf_v.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(
                    s,
                    self.buf_q.ptr as *mut f32,
                    self.buf_k.ptr as *mut f32,
                    blk.norm_q.ptr as *const f32,
                    blk.norm_k.ptr as *const f32,
                    d_txt_cos.ptr as *const f32,
                    d_txt_sin.ptr as *const f32,
                    txt_len as i32,
                    n_head as i32,
                    dh as i32,
                    -eps,
                );
                rad_hip::hipMemcpyAsync(self.prefix_k[li].ptr, self.buf_k.ptr, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                rad_hip::hipMemcpyAsync(self.prefix_v[li].ptr, self.buf_v.ptr, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                ops_ext::rad_flux_cross_attn(
                    s,
                    self.buf_q.ptr as *const f32,
                    self.buf_k.ptr as *const f32,
                    self.buf_v.ptr as *const f32,
                    self.buf_attn.ptr as *mut f32,
                    txt_len as i32,
                    txt_len as i32,
                    n_head as i32,
                    dh as i32,
                    1,
                );
            }
            blk.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, norm_ptr, txt_len)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, x_ptr, norm_ptr, std::ptr::null(), gate1, -(dim as i32), txt_len as i32);
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, x_ptr, scale2, norm_ptr, self.buf_xq.ptr, dim as i32, txt_len as i32, eps, 2, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, x_ptr, scale2, norm_ptr, dim as i32, txt_len as i32, eps, 2);
                }
            }
            Self::run_mlp(
                s, blk, norm_ptr, txt_len, dim, mlp_dim,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32,
                self.buf_attn.ptr as *mut f32, self.buf_xq.ptr, fused_q8,
            )?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, x_ptr, self.buf_attn.ptr as *const f32, std::ptr::null(), gate2, -(dim as i32), txt_len as i32);
            }
        }
        self.prefix_key = Some((d_txt_in.ptr as usize, txt_len));
        Ok(())
    }

    fn enqueue_step_body(
        &self,
        s: HipStream,
        d_img_in: &DevBuf,
        img_len: usize,
        txt_len: usize,
        d_img_cos: &DevBuf,
        d_img_sin: &DevBuf,
        d_out_ptr: *mut f32,
    ) -> Result<()> {
        let total_kv = txt_len + img_len;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        self.t_lin1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, dim as i32);
        }
        self.t_lin2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_temb.ptr as *const f32, self.buf_temb_silu.ptr as *mut f32, dim as i32);
        }
        self.modulation.matmul(s, self.buf_temb_silu.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_t.ptr as *mut f32, 1)?;
        self.norm_out_lin.matmul(s, self.buf_temb_silu.ptr as *const f32, self.buf_xq.ptr, self.buf_norm_out_scale.ptr as *mut f32, 1)?;

        let x_ptr = self.buf_states.ptr as *mut f32;
        let norm_ptr = self.buf_norm.ptr as *mut f32;
        self.img_in.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, x_ptr, img_len)?;

        let modt = self.buf_mod_t.ptr as *const f32;
        let scale1 = modt;
        let gate1 = unsafe { modt.add(dim) };
        let scale2 = unsafe { modt.add(2 * dim) };
        let gate2 = unsafe { modt.add(3 * dim) };

        let k_full = self.buf_k.ptr as *mut f32;
        let v_full = self.buf_v.ptr as *mut f32;
        let k_img = unsafe { k_full.add(txt_len * dim) };
        let v_img = unsafe { v_full.add(txt_len * dim) };

        let fused_q8 = !cfg!(target_os = "macos") && (dim & 31) == 0 && dim <= 8192;
        for (li, blk) in self.blocks.iter().enumerate() {
            unsafe {
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, x_ptr, scale1, norm_ptr, self.buf_xq.ptr, dim as i32, img_len as i32, eps, 2, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, x_ptr, scale1, norm_ptr, dim as i32, img_len as i32, eps, 2);
                    ops::rad_quantize_q8_1(s, norm_ptr, self.buf_xq.ptr, dim as i32, img_len as i32);
                }
            }
            blk.to_q.matmul_prequant(s, self.buf_xq.ptr, norm_ptr, self.buf_q.ptr as *mut f32, img_len)?;
            blk.to_k.matmul_prequant(s, self.buf_xq.ptr, norm_ptr, k_img, img_len)?;
            blk.to_v.matmul_prequant(s, self.buf_xq.ptr, norm_ptr, v_img, img_len)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(
                    s,
                    self.buf_q.ptr as *mut f32,
                    k_img,
                    blk.norm_q.ptr as *const f32,
                    blk.norm_k.ptr as *const f32,
                    d_img_cos.ptr as *const f32,
                    d_img_sin.ptr as *const f32,
                    img_len as i32,
                    n_head as i32,
                    dh as i32,
                    -eps,
                );
                rad_hip::hipMemcpyAsync(k_full as *mut core::ffi::c_void, self.prefix_k[li].ptr, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                rad_hip::hipMemcpyAsync(v_full as *mut core::ffi::c_void, self.prefix_v[li].ptr, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                ops_ext::rad_flux_cross_attn(
                    s,
                    self.buf_q.ptr as *const f32,
                    k_full,
                    v_full,
                    self.buf_attn.ptr as *mut f32,
                    img_len as i32,
                    total_kv as i32,
                    n_head as i32,
                    dh as i32,
                    0,
                );
            }
            blk.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, norm_ptr, img_len)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, x_ptr, norm_ptr, std::ptr::null(), gate1, -(dim as i32), img_len as i32);
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, x_ptr, scale2, norm_ptr, self.buf_xq.ptr, dim as i32, img_len as i32, eps, 2, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, x_ptr, scale2, norm_ptr, dim as i32, img_len as i32, eps, 2);
                }
            }
            Self::run_mlp(
                s, blk, norm_ptr, img_len, dim, mlp_dim,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32,
                self.buf_attn.ptr as *mut f32, self.buf_xq.ptr, fused_q8,
            )?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, x_ptr, self.buf_attn.ptr as *const f32, std::ptr::null(), gate2, -(dim as i32), img_len as i32);
            }
        }

        unsafe {
            ops_ext::rad_flux_adaln_mod(
                s,
                x_ptr,
                self.buf_norm_out_scale.ptr as *const f32,
                norm_ptr,
                dim as i32,
                img_len as i32,
                eps,
                2,
            );
        }
        self.proj_out.matmul(s, norm_ptr, self.buf_xq.ptr, d_out_ptr, img_len)?;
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
        d_img_cos: &DevBuf,
        d_img_sin: &DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<()> {
        let total_kv = txt_len + img_len;
        self.ensure_scratch(total_kv)?;

        if self.prefix_key != Some((d_txt_in.ptr as usize, txt_len)) {
            self.step_graph = None;
            self.step_graph_warmed = None;
            self.prefill_prefix(d_txt_in, txt_len, d_txt_cos, d_txt_sin)?;
        }

        let s = self.stream;
        let sin_emb = sinusoidal_timestep_embed(sigma * 1000.0, self.cfg.timestep_channels);
        let raw_sin = unsafe { std::slice::from_raw_parts(sin_emb.as_ptr() as *const u8, sin_emb.len() * 4) };
        dev_copy_from(&mut self.buf_tsin, raw_sin, Some(s))?;

        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        if !cfg!(target_os = "macos") && !no_graph && !self.step_graph_failed {
            let gkey = (
                d_img_in.ptr as usize, img_len, txt_len,
                d_img_cos.ptr as usize, d_img_sin.ptr as usize, d_out.ptr as usize,
            );
            if self.step_graph.as_ref().map(|(k, _)| *k != gkey).unwrap_or(false) {
                self.step_graph = None;
            }
            if self.step_graph.is_none() {
                if self.step_graph_warmed != Some(gkey) {
                    self.step_graph_warmed = Some(gkey);
                    return self.enqueue_step_body(s, d_img_in, img_len, txt_len, d_img_cos, d_img_sin, d_out.ptr as *mut f32);
                }
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let out_ptr = d_out.ptr as *mut f32;
                let mut cap_ok = false;
                let cap = unsafe {
                    rad_hip::CapturedGraph::capture(|gs| {
                        if self.enqueue_step_body(gs, d_img_in, img_len, txt_len, d_img_cos, d_img_sin, out_ptr).is_ok() {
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
        self.enqueue_step_body(s, d_img_in, img_len, txt_len, d_img_cos, d_img_sin, d_out.ptr as *mut f32)
    }
}
