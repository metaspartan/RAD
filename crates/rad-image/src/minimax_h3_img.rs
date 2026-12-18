use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::Flux3Config;
use crate::scheduler::sinusoidal_timestep_embed;

struct H3ImgRefinerBlock {
    norm1: DevBuf,
    norm2: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    qkv: GpuLinear,
    out_proj: GpuLinear,
    fc1: GpuLinear,
    fc2: GpuLinear,
}

struct H3ImgBlock {
    norm1: DevBuf,
    norm2: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    adaln_proj: GpuLinear,
    qkv: GpuLinear,
    out_proj: GpuLinear,
    fc1: GpuLinear,
    fc2: GpuLinear,
}

pub struct MiniMaxH3ImageDiT {
    pub cfg: Flux3Config,
    attn_dim: usize,
    mlp_dim: usize,
    is_pruned_adaln: bool,
    adaln_t_table: Option<Vec<f32>>,
    adaln_rank: usize,
    video_patch_proj: GpuLinear,
    condition_proj: GpuLinear,
    time_in: Option<GpuLinear>,
    time_out: Option<GpuLinear>,
    refiner: Vec<H3ImgRefinerBlock>,
    refiner_norm: Option<DevBuf>,
    blocks: Vec<H3ImgBlock>,
    final_norm: DevBuf,
    final_adaln: GpuLinear,
    pdd_heads: Vec<GpuLinear>,
    fused_pdd_out: Option<GpuLinear>,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_mod18: DevBuf,
    buf_fmod2: DevBuf,
    scratch_cap: usize,
    buf_states: DevBuf,
    buf_norm: DevBuf,
    buf_qkv: DevBuf,
    buf_q: DevBuf,
    buf_k: DevBuf,
    buf_v: DevBuf,
    buf_attn: DevBuf,
    buf_ff_in: DevBuf,
    buf_ff_act: DevBuf,
    buf_xq: DevBuf,
    buf_txt_cache: DevBuf,
    txt_cache_key: Option<(usize, usize)>,
    step_graph: Option<((usize, usize, usize, usize, usize, usize, usize), rad_hip::CapturedGraph)>,
    step_graph_warmed: Option<(usize, usize, usize, usize, usize, usize, usize)>,
    step_graph_failed: bool,
}

fn load_qkv_or_split(src: &WeightSource, qkv_w: &str, q_w: &str, k_w: &str, v_w: &str, fmt: LinearFormat) -> Result<GpuLinear> {
    if src.has_tensor(qkv_w) {
        src.load_linear_gpu(qkv_w, None, fmt)
    } else {
        src.load_linear_gpu_concat(&[q_w, k_w, v_w], fmt)
    }
}

impl MiniMaxH3ImageDiT {
    pub fn load(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let cfg = Flux3Config::from_source(&src)?;
        let fmt = if prefer_q4 && !src.is_gguf() { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let pfx = if src.has_tensor("model.diffusion_model.blocks.0.attn.qkv_proj.weight") {
            "model.diffusion_model."
        } else if src.has_tensor("diffusion_model.blocks.0.attn.qkv_proj.weight") {
            "diffusion_model."
        } else {
            ""
        };
        let is_native = src.has_tensor(&format!("{pfx}blocks.0.attn.qkv_proj.weight"));
        let is_pruned_adaln = src.has_tensor(&format!("{pfx}adaln_t_table"));
        let (adaln_t_table, adaln_rank) = if is_pruned_adaln {
            let sh = src.tensor_shape(&format!("{pfx}adaln_t_table"))?;
            let rk = sh.get(1).copied().unwrap_or(8);
            (Some(src.load_f32(&format!("{pfx}adaln_t_table"))?), rk)
        } else {
            (None, 0)
        };
        let video_patch_proj = src.load_linear_first_of(
            &[&format!("{pfx}video_patch_proj.weight"), &format!("{pfx}proj_in.weight")],
            &[&format!("{pfx}video_patch_proj.bias"), &format!("{pfx}proj_in.bias")],
            LinearFormat::F32,
        )?;
        let condition_proj = src.load_linear_first_of(
            &[&format!("{pfx}condition_proj.weight"), &format!("{pfx}context_embedder.weight")],
            &[&format!("{pfx}condition_proj.bias"), &format!("{pfx}context_embedder.bias")],
            fmt,
        )?;
        let (time_in, time_out) = if !is_pruned_adaln {
            (
                Some(src.load_linear_first_of(
                    &[&format!("{pfx}time_embedder.proj_in.weight"), &format!("{pfx}time_embedder.linear_1.weight")],
                    &[&format!("{pfx}time_embedder.proj_in.bias"), &format!("{pfx}time_embedder.linear_1.bias")],
                    LinearFormat::F32,
                )?),
                Some(src.load_linear_first_of(
                    &[&format!("{pfx}time_embedder.proj_out.weight"), &format!("{pfx}time_embedder.linear_2.weight")],
                    &[&format!("{pfx}time_embedder.proj_out.bias"), &format!("{pfx}time_embedder.linear_2.bias")],
                    LinearFormat::F32,
                )?),
            )
        } else {
            (None, None)
        };

        let mut refiner = Vec::new();
        for i in 0..cfg.num_refiner_layers {
            let bp = if is_native {
                format!("{pfx}token_refiner.blocks.{i}")
            } else {
                format!("{pfx}token_refiner.refiner_blocks.{i}")
            };
            if !src.has_tensor(&format!("{bp}.norm1.weight")) {
                break;
            }
            refiner.push(H3ImgRefinerBlock {
                norm1: src.load_f32_dev(&format!("{bp}.norm1.weight"))?,
                norm2: src.load_f32_dev(&format!("{bp}.norm2.weight"))?,
                q_norm: src.load_f32_dev_first(&[&format!("{bp}.attn.q_norm.weight"), &format!("{bp}.attn.norm_q.weight")])?,
                k_norm: src.load_f32_dev_first(&[&format!("{bp}.attn.k_norm.weight"), &format!("{bp}.attn.norm_k.weight")])?,
                qkv: load_qkv_or_split(
                    &src,
                    &format!("{bp}.attn.qkv_proj.weight"),
                    &format!("{bp}.attn.to_q.weight"),
                    &format!("{bp}.attn.to_k.weight"),
                    &format!("{bp}.attn.to_v.weight"),
                    fmt,
                )?,
                out_proj: src.load_linear_first_of(
                    &[&format!("{bp}.attn.out_proj.weight"), &format!("{bp}.attn.to_out.0.weight")],
                    &[],
                    fmt,
                )?,
                fc1: src.load_linear_first_of(
                    &[&format!("{bp}.mlp.fc1.weight"), &format!("{bp}.ff.net.0.proj.weight")],
                    &[],
                    fmt,
                )?,
                fc2: src.load_linear_first_of(
                    &[&format!("{bp}.mlp.fc2.weight"), &format!("{bp}.ff.net.2.weight")],
                    &[],
                    fmt,
                )?,
            });
        }
        let refiner_norm = if src.has_tensor(&format!("{pfx}token_refiner.final_norm.weight")) {
            Some(src.load_f32_dev(&format!("{pfx}token_refiner.final_norm.weight"))?)
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let bp = if is_native {
                format!("{pfx}blocks.{i}")
            } else {
                format!("{pfx}transformer_blocks.{i}")
            };
            let adaln_fmt = if is_pruned_adaln { LinearFormat::F32 } else { LinearFormat::Bf16 };
            blocks.push(H3ImgBlock {
                norm1: src.load_f32_dev(&format!("{bp}.norm1.weight"))?,
                norm2: src.load_f32_dev(&format!("{bp}.norm2.weight"))?,
                q_norm: src.load_f32_dev_first(&[&format!("{bp}.attn.q_norm.weight"), &format!("{bp}.attn.norm_q.weight")])?,
                k_norm: src.load_f32_dev_first(&[&format!("{bp}.attn.k_norm.weight"), &format!("{bp}.attn.norm_k.weight")])?,
                adaln_proj: src.load_linear_first_of(
                    &[&format!("{bp}.adaln_proj.linear.weight"), &format!("{bp}.adaln_proj.weight")],
                    &[&format!("{bp}.adaln_proj.linear.bias"), &format!("{bp}.adaln_proj.bias")],
                    adaln_fmt,
                )?,
                qkv: load_qkv_or_split(
                    &src,
                    &format!("{bp}.attn.qkv_proj.weight"),
                    &format!("{bp}.attn.to_q.weight"),
                    &format!("{bp}.attn.to_k.weight"),
                    &format!("{bp}.attn.to_v.weight"),
                    fmt,
                )?,
                out_proj: src.load_linear_first_of(
                    &[&format!("{bp}.attn.out_proj.weight"), &format!("{bp}.attn.to_out.0.weight")],
                    &[],
                    fmt,
                )?,
                fc1: src.load_linear_first_of(
                    &[&format!("{bp}.mlp.fc1.weight"), &format!("{bp}.ff.net.0.proj.weight")],
                    &[],
                    fmt,
                )?,
                fc2: src.load_linear_first_of(
                    &[&format!("{bp}.mlp.fc2.weight"), &format!("{bp}.ff.net.2.weight")],
                    &[],
                    fmt,
                )?,
            });
        }
        let final_norm = src.load_f32_dev_first(&[&format!("{pfx}final_layer.norm.weight"), &format!("{pfx}norm_out.norm.weight")])?;
        let final_adaln = src.load_linear_first_of(
            &[&format!("{pfx}final_layer.adaln_proj.linear.weight"), &format!("{pfx}norm_out.linear.weight")],
            &[&format!("{pfx}final_layer.adaln_proj.linear.bias"), &format!("{pfx}norm_out.linear.bias")],
            LinearFormat::F32,
        )?;
        let mut pdd_heads = Vec::new();
        for hi in 0..6 {
            let kn = format!("{pfx}pdd_proj_out.{hi}.weight");
            if src.has_tensor(&kn) {
                pdd_heads.push(src.load_linear_gpu(&kn, Some(&format!("{pfx}pdd_proj_out.{hi}.bias")), LinearFormat::F32)?);
            }
        }
        let fused_pdd_out = if pdd_heads.is_empty() {
            Some(src.load_linear_first_of(
                &[&format!("{pfx}final_layer.video_out.weight"), &format!("{pfx}proj_out.weight")],
                &[&format!("{pfx}final_layer.video_out.bias"), &format!("{pfx}proj_out.bias")],
                LinearFormat::F32,
            )?)
        } else {
            None
        };

        let dim = blocks[0].out_proj.n_out;
        let attn_dim = blocks[0].out_proj.n_in;
        let mlp_dim = blocks[0].fc2.n_in;
        let mod_out = blocks[0].adaln_proj.n_out.max(dim * 18);

        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        let init_cap = 1536usize;
        let max_q8 = dim.max(attn_dim).max(mlp_dim).max(cfg.joint_attention_dim);
        Ok(Self {
            attn_dim,
            mlp_dim,
            is_pruned_adaln,
            adaln_t_table,
            adaln_rank,
            video_patch_proj,
            condition_proj,
            time_in,
            time_out,
            refiner,
            refiner_norm,
            blocks,
            final_norm,
            final_adaln,
            pdd_heads,
            fused_pdd_out,
            stream,
            buf_tsin: dev_alloc(cfg.timestep_channels.max(adaln_rank).max(16) * 4)?,
            buf_th: dev_alloc(dim * 4)?,
            buf_temb: dev_alloc(dim.max(adaln_rank).max(16) * 4)?,
            buf_mod18: dev_alloc(mod_out * 4)?,
            buf_fmod2: dev_alloc(dim * 2 * 4)?,
            scratch_cap: init_cap,
            buf_states: dev_alloc(init_cap * dim * 4)?,
            buf_norm: dev_alloc(init_cap * dim * 4)?,
            buf_qkv: dev_alloc(init_cap * attn_dim * 3 * 4)?,
            buf_q: dev_alloc(init_cap * attn_dim * 4)?,
            buf_k: dev_alloc(init_cap * attn_dim * 4)?,
            buf_v: dev_alloc(init_cap * attn_dim * 4)?,
            buf_attn: dev_alloc(init_cap * attn_dim * 4)?,
            buf_ff_in: dev_alloc(init_cap * mlp_dim * 2 * 4)?,
            buf_ff_act: dev_alloc(init_cap * mlp_dim * 4)?,
            buf_xq: dev_alloc(init_cap * (max_q8 / 32) * 40)?,
            buf_txt_cache: dev_alloc(512 * dim * 4)?,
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
        let dim = self.blocks[0].out_proj.n_out;
        let attn_dim = self.attn_dim;
        let mlp_dim = self.mlp_dim;
        let max_q8 = dim.max(attn_dim).max(mlp_dim).max(self.cfg.joint_attention_dim);
        let empty = || DevBuf { ptr: std::ptr::null_mut(), len: 0 };
        self.buf_states = empty();
        self.buf_norm = empty();
        self.buf_qkv = empty();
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
        self.buf_qkv = dev_alloc(seq_len * attn_dim * 3 * 4)?;
        self.buf_q = dev_alloc(seq_len * attn_dim * 4)?;
        self.buf_k = dev_alloc(seq_len * attn_dim * 4)?;
        self.buf_v = dev_alloc(seq_len * attn_dim * 4)?;
        self.buf_attn = dev_alloc(seq_len * attn_dim * 4)?;
        self.buf_ff_in = dev_alloc(seq_len * mlp_dim * 2 * 4)?;
        self.buf_ff_act = dev_alloc(seq_len * mlp_dim * 4)?;
        self.buf_xq = dev_alloc(seq_len * (max_q8 / 32) * 40)?;
        self.scratch_cap = seq_len;
        Ok(())
    }

    fn split_qkv(&self, s: HipStream, seq_len: usize) {
        let ad = self.attn_dim;
        let src = self.buf_qkv.ptr as *const f32;
        let q = self.buf_q.ptr as *mut f32;
        let k = self.buf_k.ptr as *mut f32;
        let v = self.buf_v.ptr as *mut f32;
        for t in 0..seq_len {
            unsafe {
                let row = src.add(t * ad * 3);
                rad_hip::hipMemcpyAsync(q.add(t * ad) as *mut core::ffi::c_void, row as *const core::ffi::c_void, ad * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                rad_hip::hipMemcpyAsync(k.add(t * ad) as *mut core::ffi::c_void, row.add(ad) as *const core::ffi::c_void, ad * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                rad_hip::hipMemcpyAsync(v.add(t * ad) as *mut core::ffi::c_void, row.add(ad * 2) as *const core::ffi::c_void, ad * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
        }
    }

    fn run_text_refiner(&mut self, d_txt_in: &DevBuf, txt_len: usize) -> Result<()> {
        let s = self.stream;
        let dim = self.blocks[0].out_proj.n_out;
        let nh = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;
        if self.buf_txt_cache.len < txt_len * dim * 4 {
            self.buf_txt_cache = dev_alloc(txt_len * dim * 4)?;
        }
        let dst = self.buf_txt_cache.ptr as *mut f32;
        self.condition_proj.matmul(s, d_txt_in.ptr as *const f32, self.buf_xq.ptr, dst, txt_len)?;
        for blk in &self.refiner {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, dst, blk.norm1.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0.0);
            }
            blk.qkv.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_qkv.ptr as *mut f32, txt_len)?;
            self.split_qkv(s, txt_len);
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.buf_q.ptr as *const f32, blk.q_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, dh as i32, (txt_len * nh) as i32, eps, 0.0);
                ops_ext::rad_llm_rmsnorm(s, self.buf_k.ptr as *const f32, blk.k_norm.ptr as *const f32, self.buf_k.ptr as *mut f32, dh as i32, (txt_len * nh) as i32, eps, 0.0);
                ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, self.buf_v.ptr as *const f32, self.buf_attn.ptr as *mut f32, txt_len as i32, nh as i32, dh as i32);
            }
            blk.out_proj.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, dst, self.buf_norm.ptr as *const f32, dim as i32, txt_len as i32);
                ops_ext::rad_llm_rmsnorm(s, dst, blk.norm2.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0.0);
            }
            blk.fc1.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_in.ptr as *mut f32, txt_len)?;
            let need_q8 = matches!(blk.fc2.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
            unsafe {
                ops_ext::rad_flux_swiglu_split(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, self.buf_xq.ptr, self.mlp_dim as i32, txt_len as i32, need_q8);
            }
            if need_q8 != 0 {
                blk.fc2.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_act.ptr as *const f32, self.buf_norm.ptr as *mut f32, txt_len)?;
            } else {
                blk.fc2.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, txt_len)?;
            }
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, dst, self.buf_norm.ptr as *const f32, dim as i32, txt_len as i32);
            }
        }
        if let Some(ref rn) = self.refiner_norm {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, dst, rn.ptr as *const f32, dst, dim as i32, txt_len as i32, eps, 0.0);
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
        step_idx: usize,
        d_joint_cos: &DevBuf,
        d_joint_sin: &DevBuf,
        d_out_ptr: *mut f32,
    ) -> Result<()> {
        let total_len = txt_len + img_len;
        let dim = self.blocks[0].out_proj.n_out;
        let nh = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        if !self.is_pruned_adaln {
            if let (Some(ref t1), Some(ref t2)) = (&self.time_in, &self.time_out) {
                t1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
                unsafe {
                    ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, t1.n_out as i32);
                }
                t2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;
            }
        }

        let txt_ptr = self.buf_states.ptr as *mut f32;
        let img_ptr = unsafe { txt_ptr.add(txt_len * dim) };
        unsafe {
            rad_hip::hipMemcpyAsync(txt_ptr as *mut core::ffi::c_void, self.buf_txt_cache.ptr, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
        }
        self.video_patch_proj.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, img_ptr, img_len)?;

        let mod_base = self.buf_mod18.ptr as *const f32;
        let mod_img_a = mod_base;
        let gate_img_a = unsafe { mod_img_a.add(2 * dim) };
        let mod_img_f = unsafe { mod_img_a.add(3 * dim) };
        let gate_img_f = unsafe { mod_img_a.add(5 * dim) };
        let has_3mod = self.blocks[0].adaln_proj.n_out >= dim * 12;
        let mod_txt_a = if has_3mod { unsafe { mod_base.add(6 * dim) } } else { mod_img_a };
        let gate_txt_a = unsafe { mod_txt_a.add(2 * dim) };
        let mod_txt_f = unsafe { mod_txt_a.add(3 * dim) };
        let gate_txt_f = unsafe { mod_txt_a.add(5 * dim) };
        let norm_txt = self.buf_norm.ptr as *mut f32;
        let norm_img = unsafe { norm_txt.add(txt_len * dim) };
        let res_txt = self.buf_norm.ptr as *const f32;
        let res_img = unsafe { res_txt.add(txt_len * dim) };

        for blk in &self.blocks {
            blk.adaln_proj.matmul(s, self.buf_temb.ptr as *const f32, self.buf_xq.ptr, self.buf_mod18.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, txt_ptr, blk.norm1.ptr as *const f32, norm_txt, dim as i32, total_len as i32, eps, 0.0);
                ops_ext::rad_flux_adaln_mod(s, norm_txt, mod_txt_a, norm_txt, dim as i32, txt_len as i32, eps, 0);
                ops_ext::rad_flux_adaln_mod(s, norm_img, mod_img_a, norm_img, dim as i32, img_len as i32, eps, 0);
            }
            blk.qkv.matmul(s, norm_txt, self.buf_xq.ptr, self.buf_qkv.ptr as *mut f32, total_len)?;
            self.split_qkv(s, total_len);
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(s, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, blk.q_norm.ptr as *const f32, blk.k_norm.ptr as *const f32, d_joint_cos.ptr as *const f32, d_joint_sin.ptr as *const f32, total_len as i32, nh as i32, dh as i32, eps);
                ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, self.buf_v.ptr as *const f32, self.buf_attn.ptr as *mut f32, total_len as i32, nh as i32, dh as i32);
            }
            blk.out_proj.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, norm_txt, total_len)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, txt_ptr, res_txt, std::ptr::null(), gate_txt_a, dim as i32, txt_len as i32);
                ops_ext::rad_flux_gated_res_add(s, img_ptr, res_img, std::ptr::null(), gate_img_a, dim as i32, img_len as i32);
                ops_ext::rad_llm_rmsnorm(s, txt_ptr, blk.norm2.ptr as *const f32, norm_txt, dim as i32, total_len as i32, eps, 0.0);
                ops_ext::rad_flux_adaln_mod(s, norm_txt, mod_txt_f, norm_txt, dim as i32, txt_len as i32, eps, 0);
                ops_ext::rad_flux_adaln_mod(s, norm_img, mod_img_f, norm_img, dim as i32, img_len as i32, eps, 0);
            }
            blk.fc1.matmul(s, norm_txt, self.buf_xq.ptr, self.buf_ff_in.ptr as *mut f32, total_len)?;
            let need_q8 = matches!(blk.fc2.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
            unsafe {
                ops_ext::rad_flux_swiglu_split(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, self.buf_xq.ptr, self.mlp_dim as i32, total_len as i32, need_q8);
            }
            if need_q8 != 0 {
                blk.fc2.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_act.ptr as *const f32, norm_txt, total_len)?;
            } else {
                blk.fc2.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, norm_txt, total_len)?;
            }
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, txt_ptr, res_txt, std::ptr::null(), gate_txt_f, dim as i32, txt_len as i32);
                ops_ext::rad_flux_gated_res_add(s, img_ptr, res_img, std::ptr::null(), gate_img_f, dim as i32, img_len as i32);
            }
        }

        self.final_adaln.matmul(s, self.buf_temb.ptr as *const f32, self.buf_xq.ptr, self.buf_fmod2.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, img_ptr, self.final_norm.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 0.0);
            ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, self.buf_fmod2.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 0);
        }
        if !self.pdd_heads.is_empty() {
            let hi = step_idx.min(self.pdd_heads.len() - 1);
            self.pdd_heads[hi].matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out_ptr, img_len)?;
        } else if let Some(ref fpo) = self.fused_pdd_out {
            let patch_ch = self.cfg.in_channels;
            if fpo.n_out == patch_ch * 6 {
                let hi = step_idx.min(5);
                fpo.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, img_len)?;
                let src = self.buf_q.ptr as *const f32;
                for t in 0..img_len {
                    unsafe {
                        rad_hip::hipMemcpyAsync(
                            d_out_ptr.add(t * patch_ch) as *mut core::ffi::c_void,
                            src.add(t * fpo.n_out + hi * patch_ch) as *const core::ffi::c_void,
                            patch_ch * 4,
                            rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                            s,
                        );
                    }
                }
            } else {
                fpo.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out_ptr, img_len)?;
            }
        }
        Ok(())
    }

    pub fn forward(
        &mut self,
        d_img_in: &DevBuf,
        img_len: usize,
        d_txt_in: &DevBuf,
        txt_len: usize,
        sigma: f32,
        step_idx: usize,
        d_joint_cos: &DevBuf,
        d_joint_sin: &DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<()> {
        let total_len = txt_len + img_len;
        self.ensure_scratch(total_len)?;
        let txt_key = (d_txt_in.ptr as usize, txt_len);
        if self.txt_cache_key != Some(txt_key) {
            self.step_graph = None;
            self.step_graph_warmed = None;
            self.run_text_refiner(d_txt_in, txt_len)?;
            self.txt_cache_key = Some(txt_key);
        }
        let s = self.stream;
        if let Some(ref tbl) = self.adaln_t_table {
            let n_rows = tbl.len() / self.adaln_rank.max(1);
            let idx = ((sigma.clamp(0.0, 1.0) * ((n_rows.saturating_sub(1)) as f32)).round() as usize).min(n_rows.saturating_sub(1));
            let row = &tbl[idx * self.adaln_rank..(idx + 1) * self.adaln_rank];
            let raw = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4) };
            dev_copy_from(&mut self.buf_temb, raw, Some(s))?;
        } else {
            let sin_emb = sinusoidal_timestep_embed(sigma * 1000.0, self.cfg.timestep_channels);
            let raw_sin = unsafe { std::slice::from_raw_parts(sin_emb.as_ptr() as *const u8, sin_emb.len() * 4) };
            dev_copy_from(&mut self.buf_tsin, raw_sin, Some(s))?;
        }

        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        let head_slot = if !self.pdd_heads.is_empty() || self.fused_pdd_out.as_ref().map(|f| f.n_out == self.cfg.in_channels * 6).unwrap_or(false) {
            step_idx.min(5)
        } else {
            0
        };
        if !cfg!(target_os = "macos") && !no_graph && !self.step_graph_failed && head_slot == 0 {
            let gkey = (
                d_img_in.ptr as usize, img_len, txt_len,
                d_joint_cos.ptr as usize, d_joint_sin.ptr as usize, d_out.ptr as usize,
                head_slot,
            );
            if self.step_graph.as_ref().map(|(k, _)| *k != gkey).unwrap_or(false) {
                self.step_graph = None;
            }
            if self.step_graph.is_none() {
                if self.step_graph_warmed != Some(gkey) {
                    self.step_graph_warmed = Some(gkey);
                    return self.enqueue_step_body(s, d_img_in, img_len, txt_len, step_idx, d_joint_cos, d_joint_sin, d_out.ptr as *mut f32);
                }
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let out_ptr = d_out.ptr as *mut f32;
                let mut cap_ok = false;
                let cap = unsafe {
                    rad_hip::CapturedGraph::capture(|gs| {
                        if self.enqueue_step_body(gs, d_img_in, img_len, txt_len, step_idx, d_joint_cos, d_joint_sin, out_ptr).is_ok() {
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
        self.enqueue_step_body(s, d_img_in, img_len, txt_len, step_idx, d_joint_cos, d_joint_sin, d_out.ptr as *mut f32)
    }
}

struct VitVaeBlock {
    norm1: DevBuf,
    norm2: DevBuf,
    q_norm: Option<DevBuf>,
    k_norm: Option<DevBuf>,
    qkv: GpuLinear,
    out_proj: GpuLinear,
    w1: GpuLinear,
    w2: GpuLinear,
}

pub struct MiniMaxH3ImageVae {
    hidden: usize,
    n_heads: usize,
    head_dim: usize,
    n_reg: usize,
    latent_ch: usize,
    spatial_down: usize,
    rope_theta: f32,
    rope_ratio: f32,
    proj_in: GpuLinear,
    reg_tokens: Option<DevBuf>,
    blocks: Vec<VitVaeBlock>,
    norm_out: DevBuf,
    proj_out: GpuLinear,
    stream: HipStream,
}

impl MiniMaxH3ImageVae {
    pub fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let pfx = if src.has_tensor("decoder.x_embedder.weight") {
            "decoder."
        } else if src.has_tensor("decoder.proj_in.weight") {
            "decoder."
        } else {
            ""
        };
        let proj_in = src.load_linear_first_of(
            &[&format!("{pfx}x_embedder.weight"), &format!("{pfx}proj_in.weight")],
            &[&format!("{pfx}x_embedder.bias"), &format!("{pfx}proj_in.bias")],
            LinearFormat::F32,
        )?;
        let hidden = proj_in.n_out;
        let latent_ch = proj_in.n_in;
        let head_dim = 64usize;
        let n_heads = (hidden / head_dim).max(1);
        let reg_tokens = if let Some(rk) = src.first_existing(&[&format!("{pfx}register_tokens"), &format!("{pfx}reg_tokens")]) {
            Some(src.load_f32_dev(rk)?)
        } else {
            None
        };
        let n_reg = reg_tokens.as_ref().map(|r| r.len / (hidden * 4)).unwrap_or(0);
        let mut blocks = Vec::new();
        for i in 0..48 {
            let nat = format!("{pfx}blocks.{i}");
            let dif = format!("{pfx}transformer_blocks.{i}");
            let bp = if src.has_tensor(&format!("{nat}.norm1.weight")) {
                nat
            } else if src.has_tensor(&format!("{dif}.norm1.weight")) {
                dif
            } else {
                break;
            };
            let qkv = load_qkv_or_split(
                &src,
                &format!("{bp}.attn.to_qkv.weight"),
                &format!("{bp}.attn.to_q.weight"),
                &format!("{bp}.attn.to_k.weight"),
                &format!("{bp}.attn.to_v.weight"),
                LinearFormat::Q8_0,
            )?;
            let out_proj = src.load_linear_first_of(
                &[&format!("{bp}.attn.to_out.0.weight"), &format!("{bp}.attn.proj.weight")],
                &[&format!("{bp}.attn.to_out.0.bias"), &format!("{bp}.attn.proj.bias")],
                LinearFormat::Q8_0,
            )?;
            let w1 = src.load_linear_first_of(
                &[&format!("{bp}.ff.w1.weight"), &format!("{bp}.ff.net.0.proj.weight")],
                &[],
                LinearFormat::Q8_0,
            )?;
            let w2 = src.load_linear_first_of(
                &[&format!("{bp}.ff.w2.weight"), &format!("{bp}.ff.net.2.weight")],
                &[],
                LinearFormat::Q8_0,
            )?;
            let q_norm = src.first_existing(&[&format!("{bp}.attn.norm_q.weight"), &format!("{bp}.attn.q_norm.weight")]).map(|k| src.load_f32_dev(k)).transpose()?;
            let k_norm = src.first_existing(&[&format!("{bp}.attn.norm_k.weight"), &format!("{bp}.attn.k_norm.weight")]).map(|k| src.load_f32_dev(k)).transpose()?;
            blocks.push(VitVaeBlock {
                norm1: src.load_f32_dev(&format!("{bp}.norm1.weight"))?,
                norm2: src.load_f32_dev(&format!("{bp}.norm2.weight"))?,
                q_norm,
                k_norm,
                qkv,
                out_proj,
                w1,
                w2,
            });
        }
        let norm_out = src.load_f32_dev_first(&[&format!("{pfx}norm_out.weight"), &format!("{pfx}final_norm.weight")])?;
        let proj_out = src.load_linear_first_of(
            &[&format!("{pfx}proj_out.weight"), &format!("{pfx}final_layer.weight")],
            &[&format!("{pfx}proj_out.bias"), &format!("{pfx}final_layer.bias")],
            LinearFormat::F32,
        )?;
        let spatial_down = (((proj_out.n_out / 3) as f32).sqrt().round() as usize).max(8);
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        Ok(Self {
            hidden,
            n_heads,
            head_dim,
            n_reg,
            latent_ch,
            spatial_down,
            rope_theta: 100.0,
            rope_ratio: 0.5,
            proj_in,
            reg_tokens,
            blocks,
            norm_out,
            proj_out,
            stream,
        })
    }

    pub fn decode_to_rgb(&self, d_latents_seq: &DevBuf, lat_h: usize, lat_w: usize) -> Result<(Vec<u8>, usize, usize)> {
        let s = self.stream;
        let n_img = lat_h * lat_w;
        let seq_len = self.n_reg + n_img;
        let d = self.hidden;
        let mlp = self.blocks.first().map(|b| b.w2.n_in).unwrap_or(d * 4);
        let mut buf_x = dev_alloc(seq_len * d * 4)?;
        let buf_n = dev_alloc(seq_len * d * 4)?;
        let buf_qkv = dev_alloc(seq_len * d * 3 * 4)?;
        let buf_q = dev_alloc(seq_len * d * 4)?;
        let buf_k = dev_alloc(seq_len * d * 4)?;
        let buf_v = dev_alloc(seq_len * d * 4)?;
        let buf_a = dev_alloc(seq_len * d * 4)?;
        let buf_ff = dev_alloc(seq_len * mlp * 2 * 4)?;
        let buf_fa = dev_alloc(seq_len * mlp * 4)?;
        let buf_xq = dev_alloc(seq_len * (d.max(mlp) / 32) * 40)?;
        if let Some(ref reg) = self.reg_tokens {
            unsafe {
                rad_hip::hipMemcpyAsync(buf_x.ptr, reg.ptr, self.n_reg * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
        }
        let img_dst = unsafe { (buf_x.ptr as *mut f32).add(self.n_reg * d) };
        self.proj_in.matmul(s, d_latents_seq.ptr as *const f32, buf_xq.ptr, img_dst, n_img)?;
        let rot_dim = ((self.head_dim as f32 * self.rope_ratio).round() as usize) & !3;
        let mut cos_h = vec![1.0f32; seq_len * self.head_dim];
        let mut sin_h = vec![0.0f32; seq_len * self.head_dim];
        let half_ax = rot_dim / 4;
        for y in 0..lat_h {
            for x in 0..lat_w {
                let t = self.n_reg + y * lat_w + x;
                for i in 0..half_ax {
                    let freq = 1.0f32 / self.rope_theta.powf((2 * i) as f32 / (half_ax * 2).max(1) as f32);
                    let ay = (y as f32) * freq;
                    let ax = (x as f32) * freq;
                    cos_h[t * self.head_dim + i * 2] = ay.cos();
                    cos_h[t * self.head_dim + i * 2 + 1] = ay.cos();
                    sin_h[t * self.head_dim + i * 2] = ay.sin();
                    sin_h[t * self.head_dim + i * 2 + 1] = ay.sin();
                    let off = half_ax * 2 + i * 2;
                    cos_h[t * self.head_dim + off] = ax.cos();
                    cos_h[t * self.head_dim + off + 1] = ax.cos();
                    sin_h[t * self.head_dim + off] = ax.sin();
                    sin_h[t * self.head_dim + off + 1] = ax.sin();
                }
            }
        }
        let d_cos = upload_f32(&cos_h)?;
        let d_sin = upload_f32(&sin_h)?;
        let _ = self.latent_ch;

        for blk in &self.blocks {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, buf_x.ptr as *const f32, blk.norm1.ptr as *const f32, buf_n.ptr as *mut f32, d as i32, seq_len as i32, 1e-6, 0.0);
            }
            blk.qkv.matmul(s, buf_n.ptr as *const f32, buf_xq.ptr, buf_qkv.ptr as *mut f32, seq_len)?;
            for t in 0..seq_len {
                unsafe {
                    let row = (buf_qkv.ptr as *const f32).add(t * d * 3);
                    rad_hip::hipMemcpyAsync((buf_q.ptr as *mut f32).add(t * d) as *mut core::ffi::c_void, row as *const core::ffi::c_void, d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    rad_hip::hipMemcpyAsync((buf_k.ptr as *mut f32).add(t * d) as *mut core::ffi::c_void, row.add(d) as *const core::ffi::c_void, d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    rad_hip::hipMemcpyAsync((buf_v.ptr as *mut f32).add(t * d) as *mut core::ffi::c_void, row.add(d * 2) as *const core::ffi::c_void, d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
            }
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(
                    s,
                    buf_q.ptr as *mut f32,
                    buf_k.ptr as *mut f32,
                    blk.q_norm.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null()),
                    blk.k_norm.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null()),
                    d_cos.ptr as *const f32,
                    d_sin.ptr as *const f32,
                    seq_len as i32,
                    self.n_heads as i32,
                    self.head_dim as i32,
                    1e-6,
                );
                ops_ext::rad_flux_bidir_attn(s, buf_q.ptr as *const f32, buf_k.ptr as *const f32, buf_v.ptr as *const f32, buf_a.ptr as *mut f32, seq_len as i32, self.n_heads as i32, self.head_dim as i32);
            }
            blk.out_proj.matmul(s, buf_a.ptr as *const f32, buf_xq.ptr, buf_n.ptr as *mut f32, seq_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, buf_x.ptr as *mut f32, buf_n.ptr as *const f32, d as i32, seq_len as i32);
                ops_ext::rad_llm_rmsnorm(s, buf_x.ptr as *const f32, blk.norm2.ptr as *const f32, buf_n.ptr as *mut f32, d as i32, seq_len as i32, 1e-6, 0.0);
            }
            blk.w1.matmul(s, buf_n.ptr as *const f32, buf_xq.ptr, buf_ff.ptr as *mut f32, seq_len)?;
            unsafe {
                ops_ext::rad_flux_swiglu_split(s, buf_ff.ptr as *const f32, buf_fa.ptr as *mut f32, buf_xq.ptr, mlp as i32, seq_len as i32, 1);
            }
            blk.w2.matmul_prequant(s, buf_xq.ptr, buf_fa.ptr as *const f32, buf_n.ptr as *mut f32, seq_len)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, buf_x.ptr as *mut f32, buf_n.ptr as *const f32, d as i32, seq_len as i32);
            }
        }
        let img_ptr = unsafe { (buf_x.ptr as *const f32).add(self.n_reg * d) };
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, img_ptr, self.norm_out.ptr as *const f32, buf_n.ptr as *mut f32, d as i32, n_img as i32, 1e-6, 0.0);
        }
        let out_ch = self.proj_out.n_out;
        let d_rgb = dev_alloc(n_img * out_ch * 4)?;
        self.proj_out.matmul(s, buf_n.ptr as *const f32, buf_xq.ptr, d_rgb.ptr as *mut f32, n_img)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut host = vec![0.0f32; n_img * out_ch];
        dev_copy_to_host(&d_rgb, unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) })?;
        let sd = self.spatial_down;
        let out_h = lat_h * sd;
        let out_w = lat_w * sd;
        let mut rgb = vec![0u8; out_h * out_w * 3];
        for py in 0..lat_h {
            for px in 0..lat_w {
                let tok = &host[(py * lat_w + px) * out_ch..(py * lat_w + px + 1) * out_ch];
                for dy in 0..sd {
                    for dx in 0..sd {
                        let oy = py * sd + dy;
                        let ox = px * sd + dx;
                        let p_idx = (dy * sd + dx) * 3;
                        for c in 0..3 {
                            let v = tok.get(p_idx + c).copied().unwrap_or(0.0);
                            let u = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                            rgb[(oy * out_w + ox) * 3 + c] = u;
                        }
                    }
                }
            }
        }
        let _ = &mut buf_x;
        Ok((rgb, out_w, out_h))
    }
}
