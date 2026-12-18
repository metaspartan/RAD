use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::Flux3Config;
use crate::scheduler::sinusoidal_timestep_embed;

struct Krea2FusionBlock {
    prenorm: DevBuf,
    postnorm: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    to_gate: GpuLinear,
    to_out: GpuLinear,
    ff_gate: GpuLinear,
    ff_up: GpuLinear,
    ff_down: GpuLinear,
}

struct Krea2Block {
    prenorm: DevBuf,
    postnorm: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    mod_table: DevBuf,
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    to_gate: GpuLinear,
    to_out: GpuLinear,
    ff_gate: GpuLinear,
    ff_up: GpuLinear,
    ff_down: GpuLinear,
}

pub struct Krea2DiT {
    pub cfg: Flux3Config,
    n_kv_heads: usize,
    fusion_dim: usize,
    fusion_heads: usize,
    fusion_mlp: usize,
    img_in: GpuLinear,
    time_lin1: GpuLinear,
    time_lin2: GpuLinear,
    time_mod_proj: GpuLinear,
    layerwise_blocks: Vec<Krea2FusionBlock>,
    projector: GpuLinear,
    refiner_blocks: Vec<Krea2FusionBlock>,
    txt_norm: DevBuf,
    txt_lin1: GpuLinear,
    txt_lin2: GpuLinear,
    blocks: Vec<Krea2Block>,
    final_norm: DevBuf,
    final_mod_table: DevBuf,
    final_linear: GpuLinear,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_tmod6: DevBuf,
    buf_bmod6: DevBuf,
    buf_fmod2: DevBuf,
    scratch_cap: usize,
    buf_states: DevBuf,
    buf_norm: DevBuf,
    buf_q: DevBuf,
    buf_k: DevBuf,
    buf_v: DevBuf,
    buf_k_exp: DevBuf,
    buf_v_exp: DevBuf,
    buf_gate: DevBuf,
    buf_attn: DevBuf,
    buf_ff_g: DevBuf,
    buf_ff_u: DevBuf,
    buf_xq: DevBuf,
    buf_txt_cache: DevBuf,
    txt_cache_key: Option<(usize, usize)>,
    step_graph: Option<((usize, usize, usize, usize, usize, usize), rad_hip::CapturedGraph)>,
    step_graph_warmed: Option<(usize, usize, usize, usize, usize, usize)>,
    step_graph_failed: bool,
}

fn load_fusion_block(src: &WeightSource, pfx: &str, kind: &str, idx: usize, fmt: LinearFormat) -> Result<Krea2FusionBlock> {
    let nat = format!("{pfx}txtfusion.{kind}.{idx}");
    let dif = format!("{pfx}text_fusion.{kind}.{idx}");
    let is_nat = src.has_tensor(&format!("{nat}.attn.wq.weight"));
    if is_nat {
        Ok(Krea2FusionBlock {
            prenorm: src.load_f32_dev(&format!("{nat}.prenorm.scale"))?,
            postnorm: src.load_f32_dev(&format!("{nat}.postnorm.scale"))?,
            q_norm: src.load_f32_dev(&format!("{nat}.attn.qknorm.qnorm.scale"))?,
            k_norm: src.load_f32_dev(&format!("{nat}.attn.qknorm.knorm.scale"))?,
            to_q: src.load_linear_gpu(&format!("{nat}.attn.wq.weight"), None, fmt)?,
            to_k: src.load_linear_gpu(&format!("{nat}.attn.wk.weight"), None, fmt)?,
            to_v: src.load_linear_gpu(&format!("{nat}.attn.wv.weight"), None, fmt)?,
            to_gate: src.load_linear_gpu(&format!("{nat}.attn.gate.weight"), None, fmt)?,
            to_out: src.load_linear_gpu(&format!("{nat}.attn.wo.weight"), None, fmt)?,
            ff_gate: src.load_linear_gpu(&format!("{nat}.mlp.gate.weight"), None, fmt)?,
            ff_up: src.load_linear_gpu(&format!("{nat}.mlp.up.weight"), None, fmt)?,
            ff_down: src.load_linear_gpu(&format!("{nat}.mlp.down.weight"), None, fmt)?,
        })
    } else {
        Ok(Krea2FusionBlock {
            prenorm: src.load_f32_dev(&format!("{dif}.norm1.weight"))?,
            postnorm: src.load_f32_dev(&format!("{dif}.norm2.weight"))?,
            q_norm: src.load_f32_dev(&format!("{dif}.attn.norm_q.weight"))?,
            k_norm: src.load_f32_dev(&format!("{dif}.attn.norm_k.weight"))?,
            to_q: src.load_linear_gpu(&format!("{dif}.attn.to_q.weight"), None, fmt)?,
            to_k: src.load_linear_gpu(&format!("{dif}.attn.to_k.weight"), None, fmt)?,
            to_v: src.load_linear_gpu(&format!("{dif}.attn.to_v.weight"), None, fmt)?,
            to_gate: src.load_linear_gpu(&format!("{dif}.attn.to_gate.weight"), None, fmt)?,
            to_out: src.load_linear_gpu(&format!("{dif}.attn.to_out.0.weight"), None, fmt)?,
            ff_gate: src.load_linear_gpu(&format!("{dif}.ff.gate.weight"), None, fmt)?,
            ff_up: src.load_linear_gpu(&format!("{dif}.ff.up.weight"), None, fmt)?,
            ff_down: src.load_linear_gpu(&format!("{dif}.ff.down.weight"), None, fmt)?,
        })
    }
}

fn load_main_block(src: &WeightSource, pfx: &str, idx: usize, fmt: LinearFormat) -> Result<Krea2Block> {
    let nat = format!("{pfx}blocks.{idx}");
    let dif = format!("{pfx}transformer_blocks.{idx}");
    let is_nat = src.has_tensor(&format!("{nat}.attn.wq.weight"));
    if is_nat {
        Ok(Krea2Block {
            prenorm: src.load_f32_dev(&format!("{nat}.prenorm.scale"))?,
            postnorm: src.load_f32_dev(&format!("{nat}.postnorm.scale"))?,
            q_norm: src.load_f32_dev(&format!("{nat}.attn.qknorm.qnorm.scale"))?,
            k_norm: src.load_f32_dev(&format!("{nat}.attn.qknorm.knorm.scale"))?,
            mod_table: src.load_f32_dev(&format!("{nat}.mod.lin"))?,
            to_q: src.load_linear_gpu(&format!("{nat}.attn.wq.weight"), None, fmt)?,
            to_k: src.load_linear_gpu(&format!("{nat}.attn.wk.weight"), None, fmt)?,
            to_v: src.load_linear_gpu(&format!("{nat}.attn.wv.weight"), None, fmt)?,
            to_gate: src.load_linear_gpu(&format!("{nat}.attn.gate.weight"), None, fmt)?,
            to_out: src.load_linear_gpu(&format!("{nat}.attn.wo.weight"), None, fmt)?,
            ff_gate: src.load_linear_gpu(&format!("{nat}.mlp.gate.weight"), None, fmt)?,
            ff_up: src.load_linear_gpu(&format!("{nat}.mlp.up.weight"), None, fmt)?,
            ff_down: src.load_linear_gpu(&format!("{nat}.mlp.down.weight"), None, fmt)?,
        })
    } else {
        Ok(Krea2Block {
            prenorm: src.load_f32_dev(&format!("{dif}.norm1.weight"))?,
            postnorm: src.load_f32_dev(&format!("{dif}.norm2.weight"))?,
            q_norm: src.load_f32_dev(&format!("{dif}.attn.norm_q.weight"))?,
            k_norm: src.load_f32_dev(&format!("{dif}.attn.norm_k.weight"))?,
            mod_table: src.load_f32_dev(&format!("{dif}.scale_shift_table"))?,
            to_q: src.load_linear_gpu(&format!("{dif}.attn.to_q.weight"), None, fmt)?,
            to_k: src.load_linear_gpu(&format!("{dif}.attn.to_k.weight"), None, fmt)?,
            to_v: src.load_linear_gpu(&format!("{dif}.attn.to_v.weight"), None, fmt)?,
            to_gate: src.load_linear_gpu(&format!("{dif}.attn.to_gate.weight"), None, fmt)?,
            to_out: src.load_linear_gpu(&format!("{dif}.attn.to_out.0.weight"), None, fmt)?,
            ff_gate: src.load_linear_gpu(&format!("{dif}.ff.gate.weight"), None, fmt)?,
            ff_up: src.load_linear_gpu(&format!("{dif}.ff.up.weight"), None, fmt)?,
            ff_down: src.load_linear_gpu(&format!("{dif}.ff.down.weight"), None, fmt)?,
        })
    }
}

impl Krea2DiT {
    pub fn load(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let cfg = Flux3Config::from_source(&src)?;
        let fmt = if prefer_q4 && !src.is_gguf() { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let pfx = if src.has_tensor("model.diffusion_model.first.weight") || src.has_tensor("model.diffusion_model.img_in.weight") {
            "model.diffusion_model."
        } else if src.has_tensor("diffusion_model.first.weight") || src.has_tensor("diffusion_model.img_in.weight") {
            "diffusion_model."
        } else {
            ""
        };
        let img_in = src.load_linear_first_of(
            &[&format!("{pfx}first.weight"), &format!("{pfx}img_in.weight")],
            &[&format!("{pfx}first.bias"), &format!("{pfx}img_in.bias")],
            LinearFormat::F32,
        )?;
        let time_lin1 = src.load_linear_first_of(
            &[&format!("{pfx}tmlp.0.weight"), &format!("{pfx}time_embed.linear_1.weight")],
            &[&format!("{pfx}tmlp.0.bias"), &format!("{pfx}time_embed.linear_1.bias")],
            LinearFormat::F32,
        )?;
        let time_lin2 = src.load_linear_first_of(
            &[&format!("{pfx}tmlp.2.weight"), &format!("{pfx}time_embed.linear_2.weight")],
            &[&format!("{pfx}tmlp.2.bias"), &format!("{pfx}time_embed.linear_2.bias")],
            LinearFormat::F32,
        )?;
        let time_mod_proj = src.load_linear_first_of(
            &[&format!("{pfx}tmod.weight"), &format!("{pfx}time_mod_proj.weight")],
            &[&format!("{pfx}tmod.bias"), &format!("{pfx}time_mod_proj.bias")],
            LinearFormat::F32,
        )?;
        let mut layerwise_blocks = Vec::new();
        for i in 0..2 {
            if src.has_tensor(&format!("{pfx}txtfusion.layerwise_blocks.{i}.attn.wq.weight"))
                || src.has_tensor(&format!("{pfx}text_fusion.layerwise_blocks.{i}.attn.to_q.weight"))
            {
                layerwise_blocks.push(load_fusion_block(&src, pfx, "layerwise_blocks", i, fmt)?);
            }
        }
        let projector = src.load_linear_first_of(
            &[&format!("{pfx}txtfusion.projector.weight"), &format!("{pfx}text_fusion.projector.weight")],
            &[],
            LinearFormat::F32,
        )?;
        let mut refiner_blocks = Vec::new();
        for i in 0..2 {
            if src.has_tensor(&format!("{pfx}txtfusion.refiner_blocks.{i}.attn.wq.weight"))
                || src.has_tensor(&format!("{pfx}text_fusion.refiner_blocks.{i}.attn.to_q.weight"))
            {
                refiner_blocks.push(load_fusion_block(&src, pfx, "refiner_blocks", i, fmt)?);
            }
        }
        let txt_norm = src.load_f32_dev_first(&[&format!("{pfx}txtmlp.0.scale"), &format!("{pfx}txt_in.norm.weight")])?;
        let txt_lin1 = src.load_linear_first_of(
            &[&format!("{pfx}txtmlp.1.weight"), &format!("{pfx}txt_in.linear_1.weight")],
            &[&format!("{pfx}txtmlp.1.bias"), &format!("{pfx}txt_in.linear_1.bias")],
            fmt,
        )?;
        let txt_lin2 = src.load_linear_first_of(
            &[&format!("{pfx}txtmlp.3.weight"), &format!("{pfx}txt_in.linear_2.weight")],
            &[&format!("{pfx}txtmlp.3.bias"), &format!("{pfx}txt_in.linear_2.bias")],
            fmt,
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(load_main_block(&src, pfx, i, fmt)?);
        }
        let final_norm = src.load_f32_dev_first(&[&format!("{pfx}last.norm.scale"), &format!("{pfx}final_layer.norm.weight")])?;
        let final_mod_table = src.load_f32_dev_first(&[&format!("{pfx}last.modulation.lin"), &format!("{pfx}final_layer.scale_shift_table")])?;
        let final_linear = src.load_linear_first_of(
            &[&format!("{pfx}last.linear.weight"), &format!("{pfx}final_layer.linear.weight")],
            &[&format!("{pfx}last.linear.bias"), &format!("{pfx}final_layer.linear.bias")],
            LinearFormat::F32,
        )?;

        let dim = cfg.inner_dim();
        let mlp_dim = blocks[0].ff_gate.n_out;
        let n_kv_heads = (blocks[0].to_k.n_out / cfg.attention_head_dim).max(1);
        let fusion_dim = txt_lin1.n_in;
        let fusion_heads = (fusion_dim / 128).max(1);
        let fusion_mlp = layerwise_blocks.first().map(|b| b.ff_gate.n_out).unwrap_or(6912);

        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        let init_cap = 1536usize;
        let max_q8 = dim.max(mlp_dim).max(fusion_dim).max(fusion_mlp);
        Ok(Self {
            n_kv_heads,
            fusion_dim,
            fusion_heads,
            fusion_mlp,
            img_in,
            time_lin1,
            time_lin2,
            time_mod_proj,
            layerwise_blocks,
            projector,
            refiner_blocks,
            txt_norm,
            txt_lin1,
            txt_lin2,
            blocks,
            final_norm,
            final_mod_table,
            final_linear,
            stream,
            buf_tsin: dev_alloc(cfg.timestep_channels * 4)?,
            buf_th: dev_alloc(dim * 4)?,
            buf_temb: dev_alloc(dim * 4)?,
            buf_tmod6: dev_alloc(dim * 6 * 4)?,
            buf_bmod6: dev_alloc(dim * 6 * 4)?,
            buf_fmod2: dev_alloc(dim * 2 * 4)?,
            scratch_cap: init_cap,
            buf_states: dev_alloc(init_cap * dim * 4)?,
            buf_norm: dev_alloc(init_cap * dim * 4)?,
            buf_q: dev_alloc(init_cap * dim * 4)?,
            buf_k: dev_alloc(init_cap * dim * 4)?,
            buf_v: dev_alloc(init_cap * dim * 4)?,
            buf_k_exp: dev_alloc(init_cap * dim * 4)?,
            buf_v_exp: dev_alloc(init_cap * dim * 4)?,
            buf_gate: dev_alloc(init_cap * dim * 4)?,
            buf_attn: dev_alloc(init_cap * dim * 4)?,
            buf_ff_g: dev_alloc(init_cap * mlp_dim * 4)?,
            buf_ff_u: dev_alloc(init_cap * mlp_dim * 4)?,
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
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.blocks[0].ff_gate.n_out;
        let max_q8 = dim.max(mlp_dim).max(self.fusion_dim).max(self.fusion_mlp);
        let empty = || DevBuf { ptr: std::ptr::null_mut(), len: 0 };
        self.buf_states = empty();
        self.buf_norm = empty();
        self.buf_q = empty();
        self.buf_k = empty();
        self.buf_v = empty();
        self.buf_k_exp = empty();
        self.buf_v_exp = empty();
        self.buf_gate = empty();
        self.buf_attn = empty();
        self.buf_ff_g = empty();
        self.buf_ff_u = empty();
        self.buf_xq = empty();
        self.scratch_cap = 0;
        self.buf_states = dev_alloc(seq_len * dim * 4)?;
        self.buf_norm = dev_alloc(seq_len * dim * 4)?;
        self.buf_q = dev_alloc(seq_len * dim * 4)?;
        self.buf_k = dev_alloc(seq_len * dim * 4)?;
        self.buf_v = dev_alloc(seq_len * dim * 4)?;
        self.buf_k_exp = dev_alloc(seq_len * dim * 4)?;
        self.buf_v_exp = dev_alloc(seq_len * dim * 4)?;
        self.buf_gate = dev_alloc(seq_len * dim * 4)?;
        self.buf_attn = dev_alloc(seq_len * dim * 4)?;
        self.buf_ff_g = dev_alloc(seq_len * mlp_dim * 4)?;
        self.buf_ff_u = dev_alloc(seq_len * mlp_dim * 4)?;
        self.buf_xq = dev_alloc(seq_len * (max_q8 / 32) * 40)?;
        self.scratch_cap = seq_len;
        Ok(())
    }

    fn expand_gqa_kv(&self, s: HipStream, src_kv: *const f32, dst_kv: *mut f32, seq_len: usize) {
        let n_head = self.cfg.num_attention_heads;
        let n_kv = self.n_kv_heads;
        let dh = self.cfg.attention_head_dim;
        let gqa = (n_head / n_kv).max(1);
        if gqa == 1 {
            unsafe {
                rad_hip::hipMemcpyAsync(dst_kv as *mut core::ffi::c_void, src_kv as *const core::ffi::c_void, seq_len * n_head * dh * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            return;
        }
        for t in 0..seq_len {
            for kh in 0..n_kv {
                let s_ptr = unsafe { src_kv.add((t * n_kv + kh) * dh) as *const core::ffi::c_void };
                for r in 0..gqa {
                    let h = kh * gqa + r;
                    let d_ptr = unsafe { dst_kv.add((t * n_head + h) * dh) as *mut core::ffi::c_void };
                    unsafe {
                        rad_hip::hipMemcpyAsync(d_ptr, s_ptr, dh * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                }
            }
        }
    }

    fn run_fusion_block(&self, s: HipStream, blk: &Krea2FusionBlock, x: *mut f32, seq_len: usize) -> Result<()> {
        let dim = self.fusion_dim;
        let nh = self.fusion_heads;
        let dh = dim / nh;
        let mlp = self.fusion_mlp;
        let eps = self.cfg.eps;
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, x, blk.prenorm.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, seq_len as i32, eps, 1.0);
        }
        blk.to_q.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, seq_len)?;
        blk.to_k.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_k.ptr as *mut f32, seq_len)?;
        blk.to_v.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_v.ptr as *mut f32, seq_len)?;
        blk.to_gate.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_gate.ptr as *mut f32, seq_len)?;
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, self.buf_q.ptr as *const f32, blk.q_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, dh as i32, (seq_len * nh) as i32, eps, 1.0);
            ops_ext::rad_llm_rmsnorm(s, self.buf_k.ptr as *const f32, blk.k_norm.ptr as *const f32, self.buf_k.ptr as *mut f32, dh as i32, (seq_len * nh) as i32, eps, 1.0);
            ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, self.buf_v.ptr as *const f32, self.buf_attn.ptr as *mut f32, seq_len as i32, nh as i32, dh as i32);
            ops_ext::rad_llm_elem_gate_mul(s, self.buf_attn.ptr as *mut f32, self.buf_gate.ptr as *const f32, dim as i32, seq_len as i32);
        }
        blk.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, seq_len)?;
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, x, self.buf_norm.ptr as *const f32, dim as i32, seq_len as i32);
            ops_ext::rad_llm_rmsnorm(s, x, blk.postnorm.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, seq_len as i32, eps, 1.0);
        }
        blk.ff_gate.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_g.ptr as *mut f32, seq_len)?;
        blk.ff_up.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_u.ptr as *mut f32, seq_len)?;
        unsafe {
            ops_ext::rad_llm_act_mul_q8(s, self.buf_ff_g.ptr as *const f32, self.buf_ff_u.ptr as *const f32, self.buf_ff_u.ptr as *mut f32, std::ptr::null_mut(), mlp as i32, seq_len as i32, 0, 0);
        }
        blk.ff_down.matmul(s, self.buf_ff_u.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, seq_len)?;
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, x, self.buf_norm.ptr as *const f32, dim as i32, seq_len as i32);
        }
        Ok(())
    }

    fn prepare_text_cache(&mut self, d_txt_in: &DevBuf, txt_len: usize) -> Result<()> {
        let s = self.stream;
        let dim = self.cfg.inner_dim();
        let fdim = self.fusion_dim;
        let n_layers = self.projector.n_in.max(1);
        if self.buf_txt_cache.len < txt_len * dim * 4 {
            self.buf_txt_cache = dev_alloc(txt_len * dim * 4)?;
        }
        let work_len = txt_len.max(n_layers);
        self.ensure_scratch(work_len)?;
        let collapsed = dev_alloc(txt_len * fdim * 4)?;
        if d_txt_in.len >= txt_len * n_layers * fdim * 4 && !self.layerwise_blocks.is_empty() {
            let per_tok = dev_alloc(n_layers * fdim * 4)?;
            let mut w_proj = vec![0.0f32; n_layers];
            let proj_h = dev_alloc(fdim * 4)?;
            let _ = (&mut w_proj, &proj_h);
            for t in 0..txt_len {
                unsafe {
                    let src_t = (d_txt_in.ptr as *const f32).add(t * n_layers * fdim);
                    rad_hip::hipMemcpyAsync(per_tok.ptr, src_t as *const core::ffi::c_void, n_layers * fdim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
                for blk in &self.layerwise_blocks {
                    self.run_fusion_block(s, blk, per_tok.ptr as *mut f32, n_layers)?;
                }
                let mut host_tok = vec![0.0f32; n_layers * fdim];
                unsafe { rad_hip::hipStreamSynchronize(s) };
                rad_core::weights::dev_copy_to_host(&per_tok, unsafe { std::slice::from_raw_parts_mut(host_tok.as_mut_ptr() as *mut u8, host_tok.len() * 4) })?;
                let mut trans = vec![0.0f32; fdim * n_layers];
                for l in 0..n_layers {
                    for d in 0..fdim {
                        trans[d * n_layers + l] = host_tok[l * fdim + d];
                    }
                }
                let d_tr = upload_f32(&trans)?;
                let dst_t = unsafe { (collapsed.ptr as *mut f32).add(t * fdim) };
                self.projector.matmul(s, d_tr.ptr as *const f32, self.buf_xq.ptr, dst_t, fdim)?;
            }
        } else {
            unsafe {
                rad_hip::hipMemcpyAsync(collapsed.ptr, d_txt_in.ptr, txt_len * fdim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
        }
        for blk in &self.refiner_blocks {
            self.run_fusion_block(s, blk, collapsed.ptr as *mut f32, txt_len)?;
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, collapsed.ptr as *const f32, self.txt_norm.ptr as *const f32, self.buf_norm.ptr as *mut f32, fdim as i32, txt_len as i32, self.cfg.eps, 1.0);
        }
        self.txt_lin1.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_states.ptr as *mut f32, txt_len)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_states.ptr as *const f32, self.buf_states.ptr as *mut f32, (txt_len * dim) as i32);
        }
        self.txt_lin2.matmul(s, self.buf_states.ptr as *const f32, self.buf_xq.ptr, self.buf_txt_cache.ptr as *mut f32, txt_len)?;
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
    ) -> Result<()> {
        let total_len = txt_len + img_len;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.blocks[0].ff_gate.n_out;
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
        self.time_mod_proj.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_tmod6.ptr as *mut f32, 1)?;

        let txt_ptr = self.buf_states.ptr as *mut f32;
        let img_ptr = unsafe { txt_ptr.add(txt_len * dim) };
        unsafe {
            rad_hip::hipMemcpyAsync(txt_ptr as *mut core::ffi::c_void, self.buf_txt_cache.ptr, txt_len * dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
        }
        self.img_in.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, img_ptr, img_len)?;

        let bmod = self.buf_bmod6.ptr as *mut f32;
        let gate_a = unsafe { (bmod as *const f32).add(2 * dim) };
        let mod_f = unsafe { (bmod as *const f32).add(3 * dim) };
        let gate_f = unsafe { (bmod as *const f32).add(5 * dim) };
        let fused_q8 = !cfg!(target_os = "macos") && (dim & 31) == 0 && dim <= 8192;

        for blk in &self.blocks {
            unsafe {
                ops::rad_vec_add(s, self.buf_tmod6.ptr as *const f32, blk.mod_table.ptr as *const f32, bmod, (6 * dim) as i32);
                ops_ext::rad_llm_rmsnorm(s, txt_ptr, blk.prenorm.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, total_len as i32, eps, 1.0);
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, self.buf_norm.ptr as *const f32, bmod, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, total_len as i32, eps, 1, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, bmod, self.buf_norm.ptr as *mut f32, dim as i32, total_len as i32, eps, 1);
                    ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, dim as i32, total_len as i32);
                }
            }
            blk.to_q.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, total_len)?;
            blk.to_k.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_k.ptr as *mut f32, total_len)?;
            blk.to_v.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_v.ptr as *mut f32, total_len)?;
            blk.to_gate.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_gate.ptr as *mut f32, total_len)?;
            self.expand_gqa_kv(s, self.buf_k.ptr as *const f32, self.buf_k_exp.ptr as *mut f32, total_len);
            self.expand_gqa_kv(s, self.buf_v.ptr as *const f32, self.buf_v_exp.ptr as *mut f32, total_len);
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.buf_q.ptr as *const f32, blk.q_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, dh as i32, (total_len * n_head) as i32, eps, 1.0);
                ops_ext::rad_llm_rmsnorm(s, self.buf_k_exp.ptr as *const f32, blk.k_norm.ptr as *const f32, self.buf_k_exp.ptr as *mut f32, dh as i32, (total_len * n_head) as i32, eps, 1.0);
                ops_ext::rad_flux_qk_norm_rope(s, self.buf_q.ptr as *mut f32, self.buf_k_exp.ptr as *mut f32, std::ptr::null(), std::ptr::null(), d_joint_cos.ptr as *const f32, d_joint_sin.ptr as *const f32, total_len as i32, n_head as i32, dh as i32, eps);
                ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, self.buf_k_exp.ptr as *const f32, self.buf_v_exp.ptr as *const f32, self.buf_attn.ptr as *mut f32, total_len as i32, n_head as i32, dh as i32);
                ops_ext::rad_llm_elem_gate_mul(s, self.buf_attn.ptr as *mut f32, self.buf_gate.ptr as *const f32, dim as i32, total_len as i32);
            }
            blk.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, total_len)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, txt_ptr, self.buf_norm.ptr as *const f32, std::ptr::null(), gate_a, dim as i32, total_len as i32);
                ops_ext::rad_llm_rmsnorm(s, txt_ptr, blk.postnorm.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, total_len as i32, eps, 1.0);
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, self.buf_norm.ptr as *const f32, mod_f, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, total_len as i32, eps, 1, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, mod_f, self.buf_norm.ptr as *mut f32, dim as i32, total_len as i32, eps, 1);
                    ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, dim as i32, total_len as i32);
                }
            }
            blk.ff_gate.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_ff_g.ptr as *mut f32, total_len)?;
            blk.ff_up.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_ff_u.ptr as *mut f32, total_len)?;
            let need_q8 = matches!(blk.ff_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, self.buf_ff_g.ptr as *const f32, self.buf_ff_u.ptr as *const f32, self.buf_ff_u.ptr as *mut f32, self.buf_xq.ptr, mlp_dim as i32, total_len as i32, 0, need_q8);
            }
            if need_q8 != 0 {
                blk.ff_down.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_u.ptr as *const f32, self.buf_norm.ptr as *mut f32, total_len)?;
            } else {
                blk.ff_down.matmul(s, self.buf_ff_u.ptr as *const f32, self.buf_xq.ptr, self.buf_norm.ptr as *mut f32, total_len)?;
            }
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, txt_ptr, self.buf_norm.ptr as *const f32, std::ptr::null(), gate_f, dim as i32, total_len as i32);
            }
        }

        unsafe {
            let fmod = self.buf_fmod2.ptr as *mut f32;
            ops::rad_vec_add(s, self.buf_temb.ptr as *const f32, self.final_mod_table.ptr as *const f32, fmod, dim as i32);
            ops::rad_vec_add(s, self.buf_temb.ptr as *const f32, (self.final_mod_table.ptr as *const f32).add(dim), fmod.add(dim), dim as i32);
            ops_ext::rad_llm_rmsnorm(s, img_ptr, self.final_norm.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 1.0);
            ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, fmod, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 1);
        }
        self.final_linear.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out_ptr, img_len)?;
        Ok(())
    }

    pub fn forward(
        &mut self,
        d_img_in: &DevBuf,
        img_len: usize,
        d_txt_in: &DevBuf,
        txt_len: usize,
        sigma: f32,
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
            self.prepare_text_cache(d_txt_in, txt_len)?;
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
            );
            if self.step_graph.as_ref().map(|(k, _)| *k != gkey).unwrap_or(false) {
                self.step_graph = None;
            }
            if self.step_graph.is_none() {
                if self.step_graph_warmed != Some(gkey) {
                    self.step_graph_warmed = Some(gkey);
                    return self.enqueue_step_body(s, d_img_in, img_len, txt_len, d_joint_cos, d_joint_sin, d_out.ptr as *mut f32);
                }
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let out_ptr = d_out.ptr as *mut f32;
                let mut cap_ok = false;
                let cap = unsafe {
                    rad_hip::CapturedGraph::capture(|gs| {
                        if self.enqueue_step_body(gs, d_img_in, img_len, txt_len, d_joint_cos, d_joint_sin, out_ptr).is_ok() {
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
        self.enqueue_step_body(s, d_img_in, img_len, txt_len, d_joint_cos, d_joint_sin, d_out.ptr as *mut f32)
    }
}
