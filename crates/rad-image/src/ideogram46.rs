use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::weights::{dev_alloc, dev_copy_from, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::Flux3Config;
use crate::scheduler::sinusoidal_timestep_embed;

struct Ideo46Block {
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    to_out: GpuLinear,
    norm_q: Option<DevBuf>,
    norm_k: Option<DevBuf>,
    ada_lin: GpuLinear,
    ff_gate: GpuLinear,
    ff_up: Option<GpuLinear>,
    ff_down: GpuLinear,
}

pub struct Ideogram46DiT {
    pub cfg: Flux3Config,
    x_embedder: GpuLinear,
    ref_embedder: Option<GpuLinear>,
    txt_embedder: GpuLinear,
    time_lin1: GpuLinear,
    time_lin2: GpuLinear,
    blocks: Vec<Ideo46Block>,
    norm_out_lin: GpuLinear,
    proj_out: GpuLinear,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_mod: DevBuf,
    buf_norm_out: DevBuf,
    scratch_cap: usize,
    buf_states: DevBuf,
    buf_norm: DevBuf,
    buf_q: DevBuf,
    buf_k: DevBuf,
    buf_v: DevBuf,
    buf_attn: DevBuf,
    buf_ff_g: DevBuf,
    buf_ff_u: DevBuf,
    buf_ff_act: DevBuf,
    buf_xq: DevBuf,
}

fn load_first_linear(src: &WeightSource, names: &[(&str, Option<&str>)], fmt: LinearFormat) -> Result<GpuLinear> {
    for (w, b) in names {
        if src.has_tensor(w) {
            return src.load_linear_gpu(w, *b, fmt);
        }
    }
    anyhow::bail!("ideogram46: missing tensor among {:?}", names.iter().map(|(w, _)| *w).collect::<Vec<_>>())
}

fn load_opt_linear(src: &WeightSource, names: &[(&str, Option<&str>)], fmt: LinearFormat) -> Option<GpuLinear> {
    for (w, b) in names {
        if src.has_tensor(w) {
            if let Ok(lin) = src.load_linear_gpu(w, *b, fmt) {
                return Some(lin);
            }
        }
    }
    None
}

fn load_opt_f32(src: &WeightSource, names: &[&str]) -> Option<DevBuf> {
    for n in names {
        if src.has_tensor(n) {
            if let Ok(b) = src.load_f32_dev(n) {
                return Some(b);
            }
        }
    }
    None
}

impl Ideogram46DiT {
    pub fn load(dit_path: &Path, prefer_q4: bool, _lora_spec: Option<&str>) -> Result<Self> {
        let src = WeightSource::open(dit_path)?;
        let cfg = Flux3Config::from_source(&src)?;
        let fmt = if prefer_q4 && !src.is_gguf() { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let dim = cfg.inner_dim();
        let mlp_dim = cfg.mlp_inner_dim();
        let adaln_dim = cfg.adaln_dim.max(512);
        let pfx = if src.has_tensor("model.diffusion_model.transformer_blocks.0.attn.to_q.weight") {
            "model.diffusion_model."
        } else if src.has_tensor("diffusion_model.transformer_blocks.0.attn.to_q.weight") {
            "diffusion_model."
        } else {
            ""
        };
        let w = |s: &str| format!("{pfx}{s}");
        let x_embedder = load_first_linear(
            &src,
            &[
                (&w("x_embedder.weight"), Some(&w("x_embedder.bias"))),
                (&w("img_in.weight"), Some(&w("img_in.bias"))),
            ],
            LinearFormat::Q8_0,
        )?;
        let ref_embedder = load_opt_linear(
            &src,
            &[
                (&w("ref_x_embedder.weight"), Some(&w("ref_x_embedder.bias"))),
                (&w("ref_embedder.weight"), Some(&w("ref_embedder.bias"))),
            ],
            LinearFormat::Q8_0,
        );
        let txt_embedder = load_first_linear(
            &src,
            &[
                (&w("llm_embedder.weight"), Some(&w("llm_embedder.bias"))),
                (&w("context_embedder.weight"), Some(&w("context_embedder.bias"))),
                (&w("context_embedder.linear.weight"), Some(&w("context_embedder.linear.bias"))),
                (&w("txt_in.weight"), Some(&w("txt_in.bias"))),
            ],
            LinearFormat::Q8_0,
        )?;
        let time_lin1 = load_first_linear(
            &src,
            &[
                (&w("time_embed.0.weight"), Some(&w("time_embed.0.bias"))),
                (&w("time_text_embed.timestep_embedder.linear_1.weight"), Some(&w("time_text_embed.timestep_embedder.linear_1.bias"))),
                (&w("time_in.in_layer.weight"), Some(&w("time_in.in_layer.bias"))),
            ],
            LinearFormat::Q8_0,
        )?;
        let time_lin2 = load_first_linear(
            &src,
            &[
                (&w("time_embed.2.weight"), Some(&w("time_embed.2.bias"))),
                (&w("time_text_embed.timestep_embedder.linear_2.weight"), Some(&w("time_text_embed.timestep_embedder.linear_2.bias"))),
                (&w("time_in.out_layer.weight"), Some(&w("time_in.out_layer.bias"))),
            ],
            LinearFormat::Q8_0,
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let bp = if src.has_tensor(&w(&format!("transformer_blocks.{i}.attn.to_q.weight")))
                || src.has_tensor(&w(&format!("transformer_blocks.{i}.attn.qkv.weight")))
            {
                w(&format!("transformer_blocks.{i}"))
            } else {
                w(&format!("blocks.{i}"))
            };
            let qkv_name = format!("{bp}.attn.qkv.weight");
            let (to_q, to_k, to_v) = if src.has_tensor(&qkv_name) {
                (
                    src.load_linear_gpu_sliced(&qkv_name, None, fmt, Some(&[0..dim]), None, false)?,
                    src.load_linear_gpu_sliced(&qkv_name, None, fmt, Some(&[dim..2 * dim]), None, false)?,
                    src.load_linear_gpu_sliced(&qkv_name, None, fmt, Some(&[2 * dim..3 * dim]), None, false)?,
                )
            } else {
                (
                    load_first_linear(&src, &[(&format!("{bp}.attn.to_q.weight"), Some(&format!("{bp}.attn.to_q.bias"))), (&format!("{bp}.attn.q_proj.weight"), None)], fmt)?,
                    load_first_linear(&src, &[(&format!("{bp}.attn.to_k.weight"), Some(&format!("{bp}.attn.to_k.bias"))), (&format!("{bp}.attn.k_proj.weight"), None)], fmt)?,
                    load_first_linear(&src, &[(&format!("{bp}.attn.to_v.weight"), Some(&format!("{bp}.attn.to_v.bias"))), (&format!("{bp}.attn.v_proj.weight"), None)], fmt)?,
                )
            };
            let to_out = load_first_linear(
                &src,
                &[
                    (&format!("{bp}.attn.to_out.0.weight"), Some(&format!("{bp}.attn.to_out.0.bias"))),
                    (&format!("{bp}.attn.out_proj.weight"), Some(&format!("{bp}.attn.out_proj.bias"))),
                    (&format!("{bp}.attn.proj.weight"), Some(&format!("{bp}.attn.proj.bias"))),
                ],
                fmt,
            )?;
            let norm_q = load_opt_f32(&src, &[&format!("{bp}.attn.norm_q.weight"), &format!("{bp}.attn.q_norm.weight")]);
            let norm_k = load_opt_f32(&src, &[&format!("{bp}.attn.norm_k.weight"), &format!("{bp}.attn.k_norm.weight")]);
            let ada_lin = load_first_linear(
                &src,
                &[
                    (&format!("{bp}.adaLN_modulation.1.weight"), Some(&format!("{bp}.adaLN_modulation.1.bias"))),
                    (&format!("{bp}.norm1.linear.weight"), Some(&format!("{bp}.norm1.linear.bias"))),
                    (&format!("{bp}.modulation.lin.weight"), Some(&format!("{bp}.modulation.lin.bias"))),
                ],
                LinearFormat::Q8_0,
            )?;
            let ff_up = load_opt_linear(
                &src,
                &[
                    (&format!("{bp}.ff.up_proj.weight"), None),
                    (&format!("{bp}.mlp.up_proj.weight"), None),
                    (&format!("{bp}.feed_forward.w3.weight"), None),
                ],
                fmt,
            );
            let ff_gate = load_first_linear(
                &src,
                &[
                    (&format!("{bp}.ff.gate_proj.weight"), None),
                    (&format!("{bp}.mlp.gate_proj.weight"), None),
                    (&format!("{bp}.feed_forward.w1.weight"), None),
                    (&format!("{bp}.ff.linear_in.weight"), None),
                    (&format!("{bp}.mlp.gate_up_proj.weight"), None),
                ],
                fmt,
            )?;
            let ff_down = load_first_linear(
                &src,
                &[
                    (&format!("{bp}.ff.down_proj.weight"), None),
                    (&format!("{bp}.mlp.down_proj.weight"), None),
                    (&format!("{bp}.feed_forward.w2.weight"), None),
                    (&format!("{bp}.ff.linear_out.weight"), None),
                ],
                fmt,
            )?;
            blocks.push(Ideo46Block {
                to_q,
                to_k,
                to_v,
                to_out,
                norm_q,
                norm_k,
                ada_lin,
                ff_gate,
                ff_up,
                ff_down,
            });
        }
        let norm_out_lin = load_first_linear(
            &src,
            &[
                (&w("norm_out.linear.weight"), Some(&w("norm_out.linear.bias"))),
                (&w("final_layer.adaLN_modulation.1.weight"), Some(&w("final_layer.adaLN_modulation.1.bias"))),
            ],
            LinearFormat::Q8_0,
        )?;
        let proj_out = load_first_linear(
            &src,
            &[
                (&w("proj_out.weight"), Some(&w("proj_out.bias"))),
                (&w("final_layer.linear.weight"), Some(&w("final_layer.linear.bias"))),
            ],
            LinearFormat::Q8_0,
        )?;
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            rad_hip::hipStreamCreate(&mut stream);
        }
        let init_cap = 2048usize;
        let max_q8_dim = dim.max(mlp_dim * 2).max(cfg.joint_attention_dim).max(adaln_dim);
        let q8_row_bytes = ((max_q8_dim + 31) / 32) * 40;
        Ok(Self {
            cfg,
            x_embedder,
            ref_embedder,
            txt_embedder,
            time_lin1,
            time_lin2,
            blocks,
            norm_out_lin,
            proj_out,
            stream,
            buf_tsin: dev_alloc(256 * 4)?,
            buf_th: dev_alloc(adaln_dim.max(dim) * 4)?,
            buf_temb: dev_alloc(adaln_dim.max(dim) * 4)?,
            buf_mod: dev_alloc(dim * 6 * 4)?,
            buf_norm_out: dev_alloc(dim * 2 * 4)?,
            scratch_cap: init_cap,
            buf_states: dev_alloc(init_cap * dim * 4)?,
            buf_norm: dev_alloc(init_cap * dim * 4)?,
            buf_q: dev_alloc(init_cap * dim * 4)?,
            buf_k: dev_alloc(init_cap * dim * 4)?,
            buf_v: dev_alloc(init_cap * dim * 4)?,
            buf_attn: dev_alloc(init_cap * dim * 4)?,
            buf_ff_g: dev_alloc(init_cap * mlp_dim * 2 * 4)?,
            buf_ff_u: dev_alloc(init_cap * mlp_dim * 4)?,
            buf_ff_act: dev_alloc(init_cap * mlp_dim * 4)?,
            buf_xq: dev_alloc(init_cap * q8_row_bytes)?,
        })
    }

    pub fn stream(&self) -> HipStream {
        self.stream
    }

    pub fn reset_txt_cache(&mut self) {}

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<()> {
        if seq_len <= self.scratch_cap {
            return Ok(());
        }
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let max_q8_dim = dim.max(mlp_dim * 2).max(self.cfg.joint_attention_dim).max(self.cfg.adaln_dim);
        let q8_row_bytes = ((max_q8_dim + 31) / 32) * 40;
        let cap = seq_len.next_power_of_two();
        self.buf_states = dev_alloc(cap * dim * 4)?;
        self.buf_norm = dev_alloc(cap * dim * 4)?;
        self.buf_q = dev_alloc(cap * dim * 4)?;
        self.buf_k = dev_alloc(cap * dim * 4)?;
        self.buf_v = dev_alloc(cap * dim * 4)?;
        self.buf_attn = dev_alloc(cap * dim * 4)?;
        self.buf_ff_g = dev_alloc(cap * mlp_dim * 2 * 4)?;
        self.buf_ff_u = dev_alloc(cap * mlp_dim * 4)?;
        self.buf_ff_act = dev_alloc(cap * mlp_dim * 4)?;
        self.buf_xq = dev_alloc(cap * q8_row_bytes)?;
        self.scratch_cap = cap;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        d_img_in: &DevBuf,
        img_len: usize,
        d_txt_in: &DevBuf,
        txt_len: usize,
        d_ref_in: Option<(&DevBuf, usize)>,
        sigma: f32,
        d_joint_cos: &DevBuf,
        d_joint_sin: &DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<()> {
        let ref_len = d_ref_in.map(|(_, l)| l).unwrap_or(0);
        let total = txt_len + ref_len + img_len;
        self.ensure_scratch(total)?;
        let s = self.stream;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        let sin_emb = sinusoidal_timestep_embed(sigma * 1000.0, self.cfg.timestep_channels);
        let sin_raw = unsafe { std::slice::from_raw_parts(sin_emb.as_ptr() as *const u8, sin_emb.len() * 4) };
        dev_copy_from(&mut self.buf_tsin, sin_raw, Some(s))?;
        self.time_lin1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, self.time_lin1.n_out as i32);
        }
        self.time_lin2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_temb.ptr as *const f32, self.buf_th.ptr as *mut f32, self.time_lin2.n_out as i32);
        }

        let states_ptr = self.buf_states.ptr as *mut f32;
        self.txt_embedder.matmul(s, d_txt_in.ptr as *const f32, self.buf_xq.ptr, states_ptr, txt_len)?;
        if let Some((ref_buf, rl)) = d_ref_in {
            let ref_dst = unsafe { states_ptr.add(txt_len * dim) };
            if let Some(ref re) = self.ref_embedder {
                re.matmul(s, ref_buf.ptr as *const f32, self.buf_xq.ptr, ref_dst, rl)?;
            } else {
                self.x_embedder.matmul(s, ref_buf.ptr as *const f32, self.buf_xq.ptr, ref_dst, rl)?;
            }
        }
        let img_dst = unsafe { states_ptr.add((txt_len + ref_len) * dim) };
        self.x_embedder.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, img_dst, img_len)?;

        for blk in &self.blocks {
            blk.ada_lin.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_mod.ptr as *mut f32, 1)?;
            let mod_ptr = self.buf_mod.ptr as *const f32;
            let gate_msa = unsafe { mod_ptr.add(2 * dim) };
            let mod_mlp = unsafe { mod_ptr.add(3 * dim) };
            let gate_mlp = unsafe { mod_ptr.add(5 * dim) };

            unsafe {
                ops_ext::rad_flux_adaln_mod(s, states_ptr, mod_ptr, self.buf_norm.ptr as *mut f32, dim as i32, total as i32, eps, 0);
            }
            blk.to_q.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, total)?;
            blk.to_k.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_k.ptr as *mut f32, total)?;
            blk.to_v.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_v.ptr as *mut f32, total)?;
            if let (Some(ref nq), Some(ref nk)) = (&blk.norm_q, &blk.norm_k) {
                unsafe {
                    ops_ext::rad_flux_qk_norm_rope(
                        s,
                        self.buf_q.ptr as *mut f32,
                        self.buf_k.ptr as *mut f32,
                        nq.ptr as *const f32,
                        nk.ptr as *const f32,
                        d_joint_cos.ptr as *const f32,
                        d_joint_sin.ptr as *const f32,
                        total as i32,
                        n_head as i32,
                        dh as i32,
                        eps,
                    );
                }
            }
            unsafe {
                ops_ext::rad_flux_bidir_attn(
                    s,
                    self.buf_q.ptr as *const f32,
                    self.buf_k.ptr as *const f32,
                    self.buf_v.ptr as *const f32,
                    self.buf_attn.ptr as *mut f32,
                    total as i32,
                    n_head as i32,
                    dh as i32,
                );
            }
            blk.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, total)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, states_ptr, self.buf_q.ptr as *const f32, std::ptr::null(), gate_msa, dim as i32, total as i32);
                ops_ext::rad_flux_adaln_mod(s, states_ptr, mod_mlp, self.buf_norm.ptr as *mut f32, dim as i32, total as i32, eps, 0);
            }
            if let Some(ref fu) = blk.ff_up {
                blk.ff_gate.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_g.ptr as *mut f32, total)?;
                fu.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_u.ptr as *mut f32, total)?;
                unsafe {
                    ops_ext::rad_flux_silu(s, self.buf_ff_g.ptr as *const f32, self.buf_ff_g.ptr as *mut f32, (total * mlp_dim) as i32);
                    ops_ext::rad_flux_vec_op(s, self.buf_ff_g.ptr as *const f32, self.buf_ff_u.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, (total * mlp_dim) as i32, 0);
                }
            } else {
                blk.ff_gate.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_g.ptr as *mut f32, total)?;
                unsafe {
                    ops_ext::rad_flux_swiglu_split(s, self.buf_ff_g.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, std::ptr::null_mut(), mlp_dim as i32, total as i32, 0);
                }
            }
            blk.ff_down.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_k.ptr as *mut f32, total)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, states_ptr, self.buf_k.ptr as *const f32, std::ptr::null(), gate_mlp, dim as i32, total as i32);
            }
        }

        self.norm_out_lin.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_norm_out.ptr as *mut f32, 1)?;
        let img_final = unsafe { states_ptr.add((txt_len + ref_len) * dim) };
        unsafe {
            ops_ext::rad_flux_adaln_mod(s, img_final, self.buf_norm_out.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 1);
        }
        self.proj_out.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out.ptr as *mut f32, img_len)?;
        Ok(())
    }
}

impl Drop for Ideogram46DiT {
    fn drop(&mut self) {}
}
