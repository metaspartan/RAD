use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::arch::config::LlmConfig;
use crate::arch::mla::{self, MlaAttn};
use crate::arch::ops_ext;
use crate::ops;
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};

struct DenseMlp {
    w_gate: GpuLinear,
    w_up: GpuLinear,
    w_down: GpuLinear,
}

struct MoeFfn {
    router: GpuLinear,
    router_bias: Option<Vec<f32>>,
    experts: Vec<DenseMlp>,
    shared: Option<DenseMlp>,
}

enum StdFfn {
    Dense(DenseMlp),
    Moe(MoeFfn),
}

struct GqaAttn {
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    attn_gate: Option<GpuLinear>,
}

struct ShortConvBlock {
    in_proj: GpuLinear,
    conv_w: DevBuf,
    out_proj: GpuLinear,
    l_cache: usize,
}

enum StdAttn {
    Gqa(GqaAttn),
    Mla(MlaAttn),
    ShortConv(ShortConvBlock),
}

struct StdLayer {
    attn_norm: DevBuf,
    attn: StdAttn,
    q_norm: Option<DevBuf>,
    k_norm: Option<DevBuf>,
    post_attn_norm: Option<DevBuf>,
    ffn_norm: DevBuf,
    post_ffn_norm: Option<DevBuf>,
    ffn: StdFfn,
}

struct StdKvLayer {
    k: DevBuf,
    v: DevBuf,
}

pub struct StandardLlm {
    pub cfg: LlmConfig,
    pub max_ctx: usize,
    pub pos: usize,
    tok_embd: DevBuf,
    tok_embd_fmt: i32,
    out_norm: DevBuf,
    lm_head: Option<GpuLinear>,
    layers: Vec<StdLayer>,
    kv: Vec<StdKvLayer>,
    conv_states: Vec<Option<DevBuf>>,
    cur: DevBuf,
    norm_buf: DevBuf,
    q_buf: DevBuf,
    k_buf: DevBuf,
    v_buf: DevBuf,
    bcx_buf: DevBuf,
    head_gate_buf: DevBuf,
    attn_out: DevBuf,
    proj_out: DevBuf,
    moe_accum: DevBuf,
    router_logits: DevBuf,
    gate_buf: DevBuf,
    up_buf: DevBuf,
    act_buf: DevBuf,
    xq_buf: DevBuf,
    logits_buf: DevBuf,
    d_toks: DevBuf,
    d_pos: DevBuf,
    d_kv_pos: DevBuf,
    d_mask: DevBuf,
    d_arg: DevBuf,
    max_batch: usize,
    stream: HipStream,
    #[cfg(target_os = "macos")]
    ane_prewarmed: bool,
}

unsafe impl Send for StandardLlm {}

fn load_moe_ffn(
    src: &WeightSource,
    cfg: &LlmConfig,
    li: usize,
    is_gguf: bool,
    lin_fmt: LinearFormat,
) -> Result<MoeFfn> {
    let lp = &cfg.layer_prefix;
    if is_gguf {
        let p = format!("blk.{li}");
        let router = src.load_linear_gpu(&format!("{p}.ffn_gate_inp.weight"), None, LinearFormat::F32)?;
        let router_bias = if src.has_tensor(&format!("{p}.exp_probs_b.bias")) {
            Some(src.load_f32(&format!("{p}.exp_probs_b.bias"))?)
        } else {
            None
        };
        let gates = src.load_gguf_experts_3d(&format!("{p}.ffn_gate_exps.weight"), lin_fmt)?;
        let ups = src.load_gguf_experts_3d(&format!("{p}.ffn_up_exps.weight"), lin_fmt)?;
        let downs = src.load_gguf_experts_3d(&format!("{p}.ffn_down_exps.weight"), lin_fmt)?;
        let experts = gates
            .into_iter()
            .zip(ups)
            .zip(downs)
            .map(|((w_gate, w_up), w_down)| DenseMlp { w_gate, w_up, w_down })
            .collect();
        let shared = if src.has_tensor(&format!("{p}.ffn_gate_shexp.weight")) {
            Some(DenseMlp {
                w_gate: src.load_linear_gpu(&format!("{p}.ffn_gate_shexp.weight"), None, lin_fmt)?,
                w_up: src.load_linear_gpu(&format!("{p}.ffn_up_shexp.weight"), None, lin_fmt)?,
                w_down: src.load_linear_gpu(&format!("{p}.ffn_down_shexp.weight"), None, lin_fmt)?,
            })
        } else {
            None
        };
        Ok(MoeFfn { router, router_bias, experts, shared })
    } else {
        let p = format!("{lp}{li}");
        let moe_p = if src.has_tensor(&format!("{p}.block_sparse_moe.gate.weight")) {
            format!("{p}.block_sparse_moe")
        } else if src.has_tensor(&format!("{p}.feed_forward.router.weight")) {
            format!("{p}.feed_forward")
        } else {
            format!("{p}.mlp")
        };
        let router = src.load_linear_first_of(
            &[
                &format!("{moe_p}.gate.weight"),
                &format!("{moe_p}.router.weight"),
            ],
            &[&format!("{moe_p}.gate.bias")],
            LinearFormat::F32,
        )?;
        let router_bias = src
            .first_existing(&[
                &format!("{moe_p}.gate.e_score_correction_bias"),
                &format!("{moe_p}.router.e_score_correction_bias"),
            ])
            .and_then(|n| src.load_f32(n).ok());
        let mut experts = Vec::with_capacity(cfg.n_expert);
        for e in 0..cfg.n_expert {
            let ep = format!("{moe_p}.experts.{e}");
            let w_gate = src.load_linear_first_of(
                &[&format!("{ep}.gate_proj.weight"), &format!("{ep}.w1.weight")],
                &[],
                lin_fmt,
            )?;
            let w_up = src.load_linear_first_of(
                &[&format!("{ep}.up_proj.weight"), &format!("{ep}.w3.weight")],
                &[],
                lin_fmt,
            )?;
            let w_down = src.load_linear_first_of(
                &[&format!("{ep}.down_proj.weight"), &format!("{ep}.w2.weight")],
                &[],
                lin_fmt,
            )?;
            experts.push(DenseMlp { w_gate, w_up, w_down });
        }
        let sh_p = if src.has_tensor(&format!("{moe_p}.shared_expert.gate_proj.weight")) {
            Some(format!("{moe_p}.shared_expert"))
        } else if src.has_tensor(&format!("{moe_p}.shared_experts.gate_proj.weight")) {
            Some(format!("{moe_p}.shared_experts"))
        } else {
            None
        };
        let shared = if let Some(sp) = sh_p {
            Some(DenseMlp {
                w_gate: src.load_linear_gpu(&format!("{sp}.gate_proj.weight"), None, lin_fmt)?,
                w_up: src.load_linear_gpu(&format!("{sp}.up_proj.weight"), None, lin_fmt)?,
                w_down: src.load_linear_gpu(&format!("{sp}.down_proj.weight"), None, lin_fmt)?,
            })
        } else {
            None
        };
        Ok(MoeFfn { router, router_bias, experts, shared })
    }
}

impl StandardLlm {
    pub fn load(path: &Path, max_ctx: usize, prefer_q4: bool) -> Result<Self> {
        Self::load_with_layers(path, max_ctx, prefer_q4, None, true)
    }

    pub fn load_encoder(path: &Path, max_ctx: usize, max_layers: usize, prefer_q4: bool) -> Result<Self> {
        Self::load_with_layers(path, max_ctx, prefer_q4, Some(max_layers), false)
    }

    fn load_with_layers(
        path: &Path,
        max_ctx: usize,
        prefer_q4: bool,
        layer_limit: Option<usize>,
        load_lm_head: bool,
    ) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let mut cfg = LlmConfig::detect(&src)?;
        if let Some(lim) = layer_limit {
            cfg.n_layer = cfg.n_layer.min(lim);
        }
        let lin_fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let wp = &cfg.weight_prefix;
        let emb_pref = format!("{wp}embed_tokens.weight");
        let emb_name = src
            .first_existing(&[
                "token_embd.weight",
                &emb_pref,
                "model.embed_tokens.weight",
                "embed_tokens.weight",
            ])
            .ok_or_else(|| anyhow::anyhow!("missing token embedding weight"))?;
        let emb_lin = src.load_linear_gpu(emb_name, None, LinearFormat::Q8_0)?;
        let tok_embd_fmt = match emb_lin.fmt {
            LinearFormat::Q1_0 => 41,
            LinearFormat::Q2_0 => 42,
            LinearFormat::Q4_0 => 2,
            LinearFormat::Q8_0 => 8,
            LinearFormat::Bf16 => 30,
            LinearFormat::F32 => 0,
        };
        let tok_embd = emb_lin.w;
        let out_norm = if load_lm_head {
            src.load_f32_dev_first(&[
                "output_norm.weight",
                &format!("{wp}norm.weight"),
                "model.norm.weight",
                "norm.weight",
            ])?
        } else {
            crate::weights::upload_f32(&vec![1.0f32; cfg.n_embd])?
        };
        let lm_head = if load_lm_head {
            if let Some(hn) = src.first_existing(&[
                "output.weight",
                "lm_head.weight",
                "language_model.lm_head.weight",
            ]) {
                Some(src.load_linear_gpu(hn, None, LinearFormat::Q8_0)?)
            } else {
                None
            }
        } else {
            None
        };

        let is_gguf = src.is_gguf();
        let lp = &cfg.layer_prefix;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let is_moe = cfg.is_moe_layer(i);
            let layer = if is_gguf {
                let p = format!("blk.{i}");
                let ffn = if is_moe && src.has_tensor(&format!("{p}.ffn_gate_exps.weight")) {
                    StdFfn::Moe(load_moe_ffn(&src, &cfg, i, true, lin_fmt)?)
                } else {
                    StdFfn::Dense(DenseMlp {
                        w_gate: src.load_linear_gpu(&format!("{p}.ffn_gate.weight"), None, lin_fmt)?,
                        w_up: src.load_linear_gpu(&format!("{p}.ffn_up.weight"), None, lin_fmt)?,
                        w_down: src.load_linear_gpu(&format!("{p}.ffn_down.weight"), None, lin_fmt)?,
                    })
                };
                let attn = if src.has_tensor(&format!("{p}.shortconv.in_proj.weight")) {
                    let l_cache = cfg.conv_l_cache.max(3);
                    StdAttn::ShortConv(ShortConvBlock {
                        in_proj: src.load_linear_gpu(&format!("{p}.shortconv.in_proj.weight"), None, lin_fmt)?,
                        conv_w: src.load_f32_dev(&format!("{p}.shortconv.conv.weight"))?,
                        out_proj: src.load_linear_gpu(&format!("{p}.shortconv.out_proj.weight"), None, lin_fmt)?,
                        l_cache,
                    })
                } else if mla::has_mla_tensors(&src, &cfg, i, true) {
                    StdAttn::Mla(mla::load_mla_attn(&src, &cfg, i, true, lin_fmt)?)
                } else {
                    let attn_gate = if src.has_tensor(&format!("{p}.attn_gate.weight")) {
                        Some(src.load_linear_gpu(&format!("{p}.attn_gate.weight"), None, LinearFormat::F32)?)
                    } else {
                        None
                    };
                    StdAttn::Gqa(GqaAttn {
                        wq: src.load_linear_gpu(&format!("{p}.attn_q.weight"), Some(&format!("{p}.attn_q.bias")), lin_fmt)?,
                        wk: src.load_linear_gpu(&format!("{p}.attn_k.weight"), Some(&format!("{p}.attn_k.bias")), lin_fmt)?,
                        wv: src.load_linear_gpu(&format!("{p}.attn_v.weight"), Some(&format!("{p}.attn_v.bias")), lin_fmt)?,
                        wo: src.load_linear_gpu(&format!("{p}.attn_output.weight"), Some(&format!("{p}.attn_output.bias")), lin_fmt)?,
                        attn_gate,
                    })
                };
                StdLayer {
                    attn_norm: src.load_f32_dev(&format!("{p}.attn_norm.weight"))?,
                    attn,
                    q_norm: if src.has_tensor(&format!("{p}.attn_q_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.attn_q_norm.weight"))?)
                    } else {
                        None
                    },
                    k_norm: if src.has_tensor(&format!("{p}.attn_k_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.attn_k_norm.weight"))?)
                    } else {
                        None
                    },
                    post_attn_norm: if src.has_tensor(&format!("{p}.post_attention_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.post_attention_norm.weight"))?)
                    } else {
                        None
                    },
                    ffn_norm: src.load_f32_dev(&format!("{p}.ffn_norm.weight"))?,
                    post_ffn_norm: if src.has_tensor(&format!("{p}.post_ffw_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.post_ffw_norm.weight"))?)
                    } else {
                        None
                    },
                    ffn,
                }
            } else {
                let p = format!("{lp}{i}");
                let has_pre_ff = src.has_tensor(&format!("{p}.pre_feedforward_layernorm.weight"));
                let has_op_norm = src.has_tensor(&format!("{p}.operator_norm.weight"));
                let (post_attn_norm, ffn_norm) = if has_op_norm {
                    (
                        if src.has_tensor(&format!("{p}.post_operator_norm.weight")) {
                            Some(src.load_f32_dev(&format!("{p}.post_operator_norm.weight"))?)
                        } else {
                            None
                        },
                        src.load_f32_dev(&format!("{p}.ffn_norm.weight"))?,
                    )
                } else if has_pre_ff {
                    (
                        Some(src.load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))?),
                        src.load_f32_dev(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                    )
                } else {
                    (None, src.load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))?)
                };
                let post_ffn_norm = if src.has_tensor(&format!("{p}.post_feedforward_layernorm.weight")) {
                    Some(src.load_f32_dev(&format!("{p}.post_feedforward_layernorm.weight"))?)
                } else if src.has_tensor(&format!("{p}.post_ffn_norm.weight")) {
                    Some(src.load_f32_dev(&format!("{p}.post_ffn_norm.weight"))?)
                } else {
                    None
                };
                let ffn = if is_moe
                    && (src.has_tensor(&format!("{p}.mlp.gate.weight"))
                        || src.has_tensor(&format!("{p}.block_sparse_moe.gate.weight"))
                        || src.has_tensor(&format!("{p}.feed_forward.router.weight")))
                {
                    StdFfn::Moe(load_moe_ffn(&src, &cfg, i, false, lin_fmt)?)
                } else {
                    StdFfn::Dense(DenseMlp {
                        w_gate: src.load_linear_first_of(
                            &[&format!("{p}.mlp.gate_proj.weight"), &format!("{p}.feed_forward.w1.weight")],
                            &[],
                            lin_fmt,
                        )?,
                        w_up: src.load_linear_first_of(
                            &[&format!("{p}.mlp.up_proj.weight"), &format!("{p}.feed_forward.w3.weight")],
                            &[],
                            lin_fmt,
                        )?,
                        w_down: src.load_linear_first_of(
                            &[&format!("{p}.mlp.down_proj.weight"), &format!("{p}.feed_forward.w2.weight")],
                            &[],
                            lin_fmt,
                        )?,
                    })
                };
                let attn = if src.has_tensor(&format!("{p}.conv.in_proj.weight")) {
                    let l_cache = cfg.conv_l_cache.max(3);
                    StdAttn::ShortConv(ShortConvBlock {
                        in_proj: src.load_linear_gpu(&format!("{p}.conv.in_proj.weight"), None, lin_fmt)?,
                        conv_w: src.load_f32_dev(&format!("{p}.conv.conv.weight"))?,
                        out_proj: src.load_linear_gpu(&format!("{p}.conv.out_proj.weight"), None, lin_fmt)?,
                        l_cache,
                    })
                } else if mla::has_mla_tensors(&src, &cfg, i, false) {
                    StdAttn::Mla(mla::load_mla_attn(&src, &cfg, i, false, lin_fmt)?)
                } else {
                    let attn_gate = if src.has_tensor(&format!("{p}.self_attn.gate_proj.weight")) {
                        Some(src.load_linear_gpu(&format!("{p}.self_attn.gate_proj.weight"), None, LinearFormat::F32)?)
                    } else {
                        None
                    };
                    StdAttn::Gqa(GqaAttn {
                        wq: src.load_linear_gpu(&format!("{p}.self_attn.q_proj.weight"), Some(&format!("{p}.self_attn.q_proj.bias")), lin_fmt)?,
                        wk: src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), Some(&format!("{p}.self_attn.k_proj.bias")), lin_fmt)?,
                        wv: src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), Some(&format!("{p}.self_attn.v_proj.bias")), lin_fmt)?,
                        wo: src.load_linear_gpu(&format!("{p}.self_attn.o_proj.weight"), Some(&format!("{p}.self_attn.o_proj.bias")), lin_fmt)?,
                        attn_gate,
                    })
                };
                StdLayer {
                    attn_norm: src.load_f32_dev_first(&[
                        &format!("{p}.input_layernorm.weight"),
                        &format!("{p}.operator_norm.weight"),
                    ])?,
                    attn,
                    q_norm: if src.has_tensor(&format!("{p}.self_attn.q_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.self_attn.q_norm.weight"))?)
                    } else {
                        None
                    },
                    k_norm: if src.has_tensor(&format!("{p}.self_attn.k_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.self_attn.k_norm.weight"))?)
                    } else {
                        None
                    },
                    post_attn_norm,
                    ffn_norm,
                    post_ffn_norm,
                    ffn,
                }
            };
            layers.push(layer);
        }

        let kv_bytes = max_ctx * cfg.n_head_kv * cfg.head_dim * 2;
        let mut kv = Vec::with_capacity(cfg.n_layer);
        let mut conv_states: Vec<Option<DevBuf>> = Vec::with_capacity(cfg.n_layer);
        let mut has_shortconv = false;
        let mut has_attn_gate = false;
        for layer in &layers {
            match &layer.attn {
                StdAttn::ShortConv(sc) => {
                    has_shortconv = true;
                    let slen = sc.l_cache.saturating_sub(1).max(1);
                    let st_bytes = cfg.n_embd * slen * 4;
                    let mut st_buf = dev_alloc(st_bytes)?;
                    let zeros = vec![0u8; st_bytes];
                    dev_copy_from(&mut st_buf, &zeros, None)?;
                    conv_states.push(Some(st_buf));
                }
                StdAttn::Gqa(g) => {
                    if g.attn_gate.is_some() {
                        has_attn_gate = true;
                    }
                    conv_states.push(None);
                }
                StdAttn::Mla(_) => {
                    conv_states.push(None);
                }
            }
        }
        if load_lm_head {
            for layer in &layers {
                if matches!(layer.attn, StdAttn::ShortConv(_)) {
                    kv.push(StdKvLayer {
                        k: dev_alloc(16)?,
                        v: dev_alloc(16)?,
                    });
                } else {
                    kv.push(StdKvLayer {
                        k: dev_alloc(kv_bytes)?,
                        v: dev_alloc(kv_bytes)?,
                    });
                }
            }
        } else {
            kv.push(StdKvLayer {
                k: dev_alloc(kv_bytes)?,
                v: dev_alloc(kv_bytes)?,
            });
        }

        let max_batch = 512usize.min(max_ctx.max(64));
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let max_ff = cfg.n_ff.max(cfg.n_ff_exp).max(cfg.n_ff_shared);
        let max_q8_dim = cfg.n_embd.max(q_dim).max(max_ff);
        let xq_bytes = max_batch * (max_q8_dim / 32) * 36;
        let moe_n = cfg.n_expert.max(1);

        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }

        Ok(Self {
            cur: dev_alloc(max_batch * cfg.n_embd * 4)?,
            norm_buf: dev_alloc(max_batch * cfg.n_embd * 4)?,
            q_buf: dev_alloc(max_batch * q_dim * 4)?,
            k_buf: dev_alloc(max_batch * kv_dim * 4)?,
            v_buf: dev_alloc(max_batch * kv_dim * 4)?,
            bcx_buf: dev_alloc(if has_shortconv { max_batch * cfg.n_embd * 3 * 4 } else { 16 })?,
            head_gate_buf: dev_alloc(if has_attn_gate { max_batch * cfg.n_head * 4 } else { 16 })?,
            attn_out: dev_alloc(max_batch * q_dim * 4)?,
            proj_out: dev_alloc(max_batch * cfg.n_embd * 4)?,
            moe_accum: dev_alloc(if cfg.n_expert > 0 { max_batch * cfg.n_embd * 4 } else { 16 })?,
            router_logits: dev_alloc(if cfg.n_expert > 0 { max_batch * moe_n * 4 } else { 16 })?,
            gate_buf: dev_alloc(max_batch * max_ff * 4)?,
            up_buf: dev_alloc(max_batch * max_ff * 4)?,
            act_buf: dev_alloc(max_batch * max_ff * 4)?,
            xq_buf: dev_alloc(xq_bytes.max(64))?,
            logits_buf: dev_alloc(if load_lm_head { cfg.vocab_size * 4 } else { 16 })?,
            d_toks: dev_alloc(max_batch * 4)?,
            d_pos: dev_alloc(max_batch * 4)?,
            d_kv_pos: dev_alloc(max_batch * 4)?,
            d_mask: dev_alloc(max_batch * 4)?,
            d_arg: dev_alloc(4)?,
            cfg,
            max_ctx,
            pos: 0,
            tok_embd,
            tok_embd_fmt,
            out_norm,
            lm_head,
            layers,
            kv,
            conv_states,
            max_batch,
            stream,
            #[cfg(target_os = "macos")]
            ane_prewarmed: false,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        let s = self.stream;
        for (li, st) in self.conv_states.iter_mut().enumerate() {
            if let (Some(buf), StdAttn::ShortConv(sc)) = (st.as_mut(), &self.layers[li].attn) {
                let n = (self.cfg.n_embd * sc.l_cache.saturating_sub(1).max(1)) as i32;
                unsafe { ops::rad_zero_f32(s, buf.ptr as *mut f32, n) };
            }
        }
    }

    pub fn is_eos(&self, tok: i32) -> bool {
        self.cfg.eos_token_ids.contains(&tok)
    }

    fn run_dense_mlp_on(
        s: HipStream,
        mlp: &DenseMlp,
        x_q8: *const core::ffi::c_void,
        x_f32: *const f32,
        gate_buf: *mut f32,
        up_buf: *mut f32,
        act_buf: *mut f32,
        xq_scratch: *mut core::ffi::c_void,
        out_f32: *mut f32,
        b: usize,
        act_i: i32,
    ) -> Result<()> {
        let n_ff = mlp.w_gate.n_out as i32;
        if b == 1
            && mlp.w_gate.fmt == LinearFormat::Q4_0
            && mlp.w_up.fmt == LinearFormat::Q4_0
            && mlp.w_gate.bias.is_none()
            && mlp.w_up.bias.is_none()
            && matches!(mlp.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && (mlp.w_gate.n_out & 31) == 0
            && (mlp.w_gate.n_in & 31) == 0
        {
            let act_q8 = act_buf as *mut core::ffi::c_void;
            unsafe {
                ops_ext::rad_llm_gu_act_q8_b1(
                    s,
                    mlp.w_gate.w.ptr as *const u8,
                    mlp.w_up.w.ptr as *const u8,
                    x_q8,
                    act_q8,
                    n_ff,
                    mlp.w_gate.n_in as i32,
                    act_i,
                );
            }
            mlp.w_down.matmul_prequant(s, act_q8, act_buf, out_f32, 1)?;
            return Ok(());
        }
        if b == 1
            && mlp.w_gate.fmt == LinearFormat::Q2_0
            && mlp.w_up.fmt == LinearFormat::Q2_0
            && mlp.w_gate.bias.is_none()
            && mlp.w_up.bias.is_none()
            && mlp.w_down.fmt == LinearFormat::Q2_0
            && (mlp.w_gate.n_in & 63) == 0
        {
            unsafe {
                ops_ext::rad_llm_gu_act_q2_0_b1(
                    s,
                    mlp.w_gate.w.ptr as *const u8,
                    mlp.w_up.w.ptr as *const u8,
                    x_f32,
                    act_buf,
                    n_ff,
                    mlp.w_gate.n_in as i32,
                    act_i,
                );
            }
            mlp.w_down.matmul_prequant(s, xq_scratch, act_buf, out_f32, 1)?;
            return Ok(());
        }
        mlp.w_gate.matmul_prequant(s, x_q8, x_f32, gate_buf, b)?;
        mlp.w_up.matmul_prequant(s, x_q8, x_f32, up_buf, b)?;
        let need_q8 = match mlp.w_down.fmt {
            LinearFormat::Q4_0 => 2,
            LinearFormat::Q8_0 => 1,
            _ => 0,
        };
        unsafe {
            ops_ext::rad_llm_act_mul_q8(s, gate_buf, up_buf, act_buf, xq_scratch, n_ff, b as i32, act_i, need_q8);
        }
        if need_q8 != 0 {
            mlp.w_down.matmul_prequant(s, xq_scratch, act_buf, out_f32, b)?;
        } else {
            mlp.w_down.matmul(s, act_buf, xq_scratch, out_f32, b)?;
        }
        Ok(())
    }

    fn route_topk(&self, logits: &[f32], bias: Option<&[f32]>) -> Vec<(usize, f32)> {
        let n_exp = logits.len();
        let topk = self.cfg.n_expert_used.min(n_exp).max(1);
        let mut probs = vec![0.0f32; n_exp];
        if self.cfg.moe_sigmoid_router {
            for i in 0..n_exp {
                probs[i] = 1.0f32 / (1.0f32 + (-logits[i]).exp());
            }
        } else {
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for i in 0..n_exp {
                let v = (logits[i] - max_v).exp();
                probs[i] = v;
                sum += v;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for p in &mut probs {
                *p *= inv;
            }
        }
        let mut order: Vec<(usize, f32)> = (0..n_exp)
            .map(|i| {
                let s = probs[i] + bias.map(|b| b[i]).unwrap_or(0.0);
                (i, s)
            })
            .collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut sel: Vec<(usize, f32)> = order.into_iter().take(topk).map(|(i, _)| (i, probs[i])).collect();
        if self.cfg.moe_norm_topk {
            let sum: f32 = sel.iter().map(|(_, w)| *w).sum();
            if sum > 0.0 {
                for (_, w) in &mut sel {
                    *w /= sum;
                }
            }
        }
        let sc = self.cfg.moe_router_scale;
        if sc != 1.0 {
            for (_, w) in &mut sel {
                *w *= sc;
            }
        }
        sel
    }

    fn forward_chunk(
        &mut self,
        tokens: &[i32],
        pos_ids: &[i32],
        kv_pos0: usize,
        attn_mask: Option<&[i32]>,
        mut capture_layers: Option<&mut Vec<(usize, Vec<f32>)>>,
    ) -> Result<()> {
        let b = tokens.len();
        if b == 0 || b > self.max_batch {
            anyhow::bail!("invalid chunk size {b} (max {})", self.max_batch);
        }
        let s = self.stream;
        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_toks, tok_bytes, Some(s))?;
        let pos_bytes = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_pos, pos_bytes, Some(s))?;
        let kv_pos: Vec<i32> = (0..b).map(|i| (kv_pos0 + i) as i32).collect();
        let kv_pos_bytes = unsafe { std::slice::from_raw_parts(kv_pos.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_kv_pos, kv_pos_bytes, Some(s))?;
        let use_mask = if let Some(m) = attn_mask {
            let mb = unsafe { std::slice::from_raw_parts(m.as_ptr() as *const u8, b * 4) };
            dev_copy_from(&mut self.d_mask, mb, Some(s))?;
            1
        } else {
            0
        };

        let n_embd = self.cfg.n_embd as i32;
        unsafe {
            let rc = ops_ext::rad_llm_embed_lookup(
                s,
                self.tok_embd.ptr as *const u8,
                self.d_toks.ptr as *const i32,
                self.cur.ptr as *mut f32,
                n_embd,
                b as i32,
                self.tok_embd_fmt,
                self.cfg.embd_scale,
            );
            if rc != 0 {
                anyhow::bail!("rad_llm_embed_lookup failed rc={rc}");
            }
        }

        if let Some(ref mut cap) = capture_layers {
            if let Some((_, dst)) = cap.iter_mut().find(|(li, _)| *li == 0) {
                unsafe { rad_hip::hipStreamSynchronize(s) };
                dst.resize(b * self.cfg.n_embd, 0.0);
                let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4) };
                dev_copy_to_host(&self.cur, raw)?;
            }
        }

        let neox = if self.cfg.rope_neox { 1 } else { 0 };
        let act_i = self.cfg.act_kind as i32;
        #[cfg(target_os = "macos")]
        if (b >= 256 || (b >= 64 && self.cfg.n_embd >= 2560)) && !self.ane_prewarmed {
            self.ane_prewarmed = true;
            let mut wgs: Vec<*const u8> = Vec::new();
            let mut wus: Vec<*const u8> = Vec::new();
            let mut wds: Vec<*const u8> = Vec::new();
            let mut fmts: Vec<i32> = Vec::new();
            let mut nffs: Vec<i32> = Vec::new();
            for l in &self.layers {
                if let StdFfn::Dense(mlp) = &l.ffn {
                    if mlp.w_gate.bias.is_none()
                        && mlp.w_up.bias.is_none()
                        && mlp.w_down.bias.is_none()
                        && mlp.w_gate.fmt == mlp.w_up.fmt
                        && mlp.w_gate.fmt == mlp.w_down.fmt
                    {
                        let fc = match mlp.w_gate.fmt {
                            LinearFormat::Q4_0 => 0,
                            LinearFormat::Q8_0 => 1,
                            LinearFormat::Q2_0 => 2,
                            LinearFormat::Bf16 => 3,
                            LinearFormat::F32 => 4,
                            _ => -1,
                        };
                        if fc >= 0 {
                            wgs.push(mlp.w_gate.w.ptr as *const u8);
                            wus.push(mlp.w_up.w.ptr as *const u8);
                            wds.push(mlp.w_down.w.ptr as *const u8);
                            fmts.push(fc);
                            nffs.push(mlp.w_gate.n_out as i32);
                        }
                    }
                }
            }
            if !wgs.is_empty() {
                unsafe {
                    ops_ext::rad_ane_llm_swiglu_prewarm(
                        wgs.as_ptr(),
                        wus.as_ptr(),
                        wds.as_ptr(),
                        fmts.as_ptr(),
                        nffs.as_ptr(),
                        wgs.len() as i32,
                        n_embd,
                        act_i,
                    );
                }
            }
        }
        let is_decode = b == 1 && use_mask == 0;
        let allow_defer = capture_layers.is_none();
        let mut has_pending_res = false;
        let mut pending_post_ffn: *const f32 = std::ptr::null();

        for li in 0..self.layers.len() {
            let kv_idx = if self.kv.len() == 1 { 0 } else { li };
            let is_swa = self.cfg.layer_is_swa.get(li).copied().unwrap_or(false);
            let layer_swa = if is_swa { self.cfg.swa_window as i32 } else { 0 };
            let no_rope = self.cfg.layer_no_rope.get(li).copied().unwrap_or(false);
            let layer_rope_dim = if no_rope {
                0
            } else if !is_swa && self.cfg.rope_full_head_split {
                self.cfg.rope_dim_full as i32
            } else {
                self.cfg.rope_dim as i32
            };
            let layer_neox = if !is_swa && self.cfg.rope_full_head_split { 2 } else { neox };
            let layer_theta = if is_swa { self.cfg.rope_theta_local } else { self.cfg.rope_theta };

            let ffn_q8_ready;
            {
                let layer = &self.layers[li];
                let attn_needs_q8 = match &layer.attn {
                    StdAttn::ShortConv(sc) => matches!(sc.in_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                    StdAttn::Gqa(gqa) => matches!(gqa.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                    StdAttn::Mla(_) => true,
                };
                let attn_fuse_q8 = if b == 1 && attn_needs_q8 && (n_embd & 31) == 0 { 1 } else { 0 };
                let delta_ptr = if has_pending_res { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
                let post_ptr = if has_pending_res { pending_post_ffn } else { std::ptr::null() };
                unsafe {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(
                        s,
                        self.cur.ptr as *mut f32,
                        delta_ptr,
                        post_ptr,
                        layer.attn_norm.ptr as *const f32,
                        self.norm_buf.ptr as *mut f32,
                        self.xq_buf.ptr,
                        n_embd,
                        b as i32,
                        self.cfg.rms_eps,
                        self.cfg.norm_weight_offset,
                        attn_fuse_q8,
                    );
                    if attn_needs_q8 && attn_fuse_q8 == 0 {
                        ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, b as i32);
                    }
                }
                has_pending_res = false;
                pending_post_ffn = std::ptr::null();

                match &layer.attn {
                    StdAttn::ShortConv(sc) => {
                        sc.in_proj.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.bcx_buf.ptr as *mut f32, b)?;
                        let st_ptr = self.conv_states[li]
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("missing conv state for layer {li}"))?
                            .ptr as *mut f32;
                        let sc_q8 = if b == 1
                            && matches!(sc.out_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                            && (n_embd & 31) == 0
                        {
                            1
                        } else {
                            0
                        };
                        unsafe {
                            ops_ext::rad_llm_lfm_shortconv(
                                s,
                                self.bcx_buf.ptr as *const f32,
                                sc.conv_w.ptr as *const f32,
                                st_ptr,
                                self.attn_out.ptr as *mut f32,
                                self.xq_buf.ptr,
                                n_embd,
                                sc.l_cache as i32,
                                b as i32,
                                sc_q8,
                            );
                        }
                        if sc_q8 != 0 {
                            sc.out_proj.matmul_prequant(s, self.xq_buf.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                        } else {
                            sc.out_proj.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        }
                    }
                    StdAttn::Gqa(gqa) => {
                        if b == 1
                            && gqa.wq.fmt == LinearFormat::Q4_0
                            && gqa.wk.fmt == LinearFormat::Q4_0
                            && gqa.wv.fmt == LinearFormat::Q4_0
                            && gqa.wq.bias.is_none()
                            && gqa.wk.bias.is_none()
                            && gqa.wv.bias.is_none()
                        {
                            unsafe {
                                ops_ext::rad_llm_qkv_b1(
                                    s,
                                    gqa.wq.w.ptr as *const u8,
                                    gqa.wk.w.ptr as *const u8,
                                    gqa.wv.w.ptr as *const u8,
                                    self.xq_buf.ptr,
                                    self.q_buf.ptr as *mut f32,
                                    self.k_buf.ptr as *mut f32,
                                    self.v_buf.ptr as *mut f32,
                                    gqa.wq.n_out as i32,
                                    gqa.wk.n_out as i32,
                                    gqa.wq.n_in as i32,
                                );
                            }
                        } else if b == 1
                            && gqa.wq.fmt == LinearFormat::Q2_0
                            && gqa.wk.fmt == LinearFormat::Q2_0
                            && gqa.wv.fmt == LinearFormat::Q2_0
                            && gqa.wq.bias.is_none()
                            && gqa.wk.bias.is_none()
                            && gqa.wv.bias.is_none()
                            && (gqa.wq.n_in & 63) == 0
                        {
                            unsafe {
                                ops_ext::rad_llm_qkv_q2_0_b1(
                                    s,
                                    gqa.wq.w.ptr as *const u8,
                                    gqa.wk.w.ptr as *const u8,
                                    gqa.wv.w.ptr as *const u8,
                                    self.norm_buf.ptr as *const f32,
                                    self.q_buf.ptr as *mut f32,
                                    self.k_buf.ptr as *mut f32,
                                    self.v_buf.ptr as *mut f32,
                                    gqa.wq.n_out as i32,
                                    gqa.wk.n_out as i32,
                                    gqa.wq.n_in as i32,
                                );
                            }
                        } else {
                            gqa.wq.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.q_buf.ptr as *mut f32, b)?;
                            gqa.wk.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.k_buf.ptr as *mut f32, b)?;
                            gqa.wv.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.v_buf.ptr as *mut f32, b)?;
                        }
                        if let Some(ref ag) = gqa.attn_gate {
                            ag.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.head_gate_buf.ptr as *mut f32, b)?;
                        }
                        let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let mut wo_q8_ready = false;
                        unsafe {
                            ops_ext::rad_llm_qk_norm_rope_kv(
                                s,
                                self.q_buf.ptr as *mut f32,
                                self.k_buf.ptr as *mut f32,
                                self.v_buf.ptr as *const f32,
                                qn_ptr,
                                kn_ptr,
                                self.kv[kv_idx].k.ptr as *mut u16,
                                self.kv[kv_idx].v.ptr as *mut u16,
                                self.d_pos.ptr as *const i32,
                                self.d_kv_pos.ptr as *const i32,
                                b as i32,
                                self.cfg.n_head as i32,
                                self.cfg.n_head_kv as i32,
                                self.cfg.head_dim as i32,
                                layer_rope_dim,
                                self.max_ctx as i32,
                                layer_theta,
                                self.cfg.rms_eps,
                                layer_neox,
                                self.cfg.norm_weight_offset,
                                1,
                            );
                            if is_decode {
                                ops_ext::rad_llm_gqa_decode(
                                    s,
                                    self.q_buf.ptr as *const f32,
                                    self.kv[kv_idx].k.ptr as *const u16,
                                    self.kv[kv_idx].v.ptr as *const u16,
                                    self.attn_out.ptr as *mut f32,
                                    (kv_pos0 + 1) as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    self.max_ctx as i32,
                                    layer_swa,
                                    self.cfg.attn_logit_softcap,
                                );
                            } else {
                                ops_ext::rad_llm_gqa_prefill(
                                    s,
                                    self.q_buf.ptr as *const f32,
                                    self.kv[kv_idx].k.ptr as *const u16,
                                    self.kv[kv_idx].v.ptr as *const u16,
                                    self.d_mask.ptr as *const i32,
                                    self.attn_out.ptr as *mut f32,
                                    kv_pos0 as i32,
                                    b as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    self.max_ctx as i32,
                                    layer_swa,
                                    self.cfg.attn_logit_softcap,
                                    use_mask,
                                );
                            }
                            if gqa.attn_gate.is_some() {
                                let hg_q8 = if b == 1
                                    && matches!(gqa.wo.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                                    && ((self.cfg.n_head * self.cfg.head_dim) & 31) == 0
                                {
                                    1
                                } else {
                                    0
                                };
                                ops_ext::rad_llm_head_gate_mul(
                                    s,
                                    self.attn_out.ptr as *mut f32,
                                    self.head_gate_buf.ptr as *const f32,
                                    self.xq_buf.ptr,
                                    self.cfg.n_head as i32,
                                    self.cfg.head_dim as i32,
                                    b as i32,
                                    hg_q8,
                                );
                                wo_q8_ready = hg_q8 != 0;
                            }
                        }
                        if wo_q8_ready {
                            gqa.wo.matmul_prequant(s, self.xq_buf.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                        } else {
                            gqa.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        }
                    }
                    StdAttn::Mla(mla_a) => {
                        mla::mla_project_qkv(
                            s,
                            mla_a,
                            self.norm_buf.ptr as *const f32,
                            self.xq_buf.ptr,
                            self.q_buf.ptr as *mut f32,
                            self.k_buf.ptr as *mut f32,
                            self.v_buf.ptr as *mut f32,
                            b,
                            self.cfg.n_head,
                            self.cfg.rms_eps,
                        )?;
                        let qn_ptr = layer.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        let kn_ptr = layer.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                        unsafe {
                            ops_ext::rad_llm_qk_norm_rope_kv(
                                s,
                                self.q_buf.ptr as *mut f32,
                                self.k_buf.ptr as *mut f32,
                                self.v_buf.ptr as *const f32,
                                qn_ptr,
                                kn_ptr,
                                self.kv[kv_idx].k.ptr as *mut u16,
                                self.kv[kv_idx].v.ptr as *mut u16,
                                self.d_pos.ptr as *const i32,
                                self.d_kv_pos.ptr as *const i32,
                                b as i32,
                                self.cfg.n_head as i32,
                                self.cfg.n_head_kv as i32,
                                self.cfg.head_dim as i32,
                                layer_rope_dim,
                                self.max_ctx as i32,
                                layer_theta,
                                self.cfg.rms_eps,
                                layer_neox,
                                self.cfg.norm_weight_offset,
                                1,
                            );
                            if is_decode {
                                ops_ext::rad_llm_gqa_decode(
                                    s,
                                    self.q_buf.ptr as *const f32,
                                    self.kv[kv_idx].k.ptr as *const u16,
                                    self.kv[kv_idx].v.ptr as *const u16,
                                    self.attn_out.ptr as *mut f32,
                                    (kv_pos0 + 1) as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    self.max_ctx as i32,
                                    layer_swa,
                                    self.cfg.attn_logit_softcap,
                                );
                            } else {
                                ops_ext::rad_llm_gqa_prefill(
                                    s,
                                    self.q_buf.ptr as *const f32,
                                    self.kv[kv_idx].k.ptr as *const u16,
                                    self.kv[kv_idx].v.ptr as *const u16,
                                    self.d_mask.ptr as *const i32,
                                    self.attn_out.ptr as *mut f32,
                                    kv_pos0 as i32,
                                    b as i32,
                                    self.cfg.n_head as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    self.max_ctx as i32,
                                    layer_swa,
                                    self.cfg.attn_logit_softcap,
                                    use_mask,
                                );
                            }
                        }
                        mla_a.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                    }
                }
                let pan_ptr = layer.post_attn_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                let ffn_needs_q8 = match &layer.ffn {
                    StdFfn::Dense(mlp) => matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0),
                    StdFfn::Moe(_) => false,
                };
                let ffn_fuse_q8 = if b == 1 && ffn_needs_q8 && (n_embd & 31) == 0 {
                    1
                } else {
                    0
                };
                unsafe {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(
                        s,
                        self.cur.ptr as *mut f32,
                        self.proj_out.ptr as *const f32,
                        pan_ptr,
                        layer.ffn_norm.ptr as *const f32,
                        self.norm_buf.ptr as *mut f32,
                        self.xq_buf.ptr,
                        n_embd,
                        b as i32,
                        self.cfg.rms_eps,
                        self.cfg.norm_weight_offset,
                        ffn_fuse_q8,
                    );
                }
                ffn_q8_ready = !ffn_needs_q8 || ffn_fuse_q8 != 0;
            }

            match &self.layers[li].ffn {
                StdFfn::Dense(mlp) => {
                    #[cfg(target_os = "macos")]
                    let mut ane_handled = false;
                    #[cfg(target_os = "macos")]
                    if b >= 64
                        && mlp.w_gate.bias.is_none()
                        && mlp.w_up.bias.is_none()
                        && mlp.w_down.bias.is_none()
                        && mlp.w_gate.fmt == mlp.w_up.fmt
                        && mlp.w_gate.fmt == mlp.w_down.fmt
                    {
                        let fc = match mlp.w_gate.fmt {
                            LinearFormat::Q4_0 => 0,
                            LinearFormat::Q8_0 => 1,
                            LinearFormat::Q2_0 => 2,
                            LinearFormat::Bf16 => 3,
                            LinearFormat::F32 => 4,
                            _ => -1,
                        };
                        let n_ff_i = mlp.w_gate.n_out as i32;
                        let b_ane = if fc >= 0 {
                            unsafe { ops_ext::rad_ane_llm_ffn_split(n_embd, n_ff_i, b as i32, fc, act_i) as usize }
                        } else {
                            0
                        };
                        if b_ane > 0 && b_ane <= b {
                            unsafe { rad_hip::hipStreamSynchronize(s) };
                            let b_gpu = b - b_ane;
                            if b_gpu > 0 {
                                let x_gpu = unsafe { (self.norm_buf.ptr as *const f32).add(b_ane * self.cfg.n_embd) };
                                let y_gpu = unsafe { (self.proj_out.ptr as *mut f32).add(b_ane * self.cfg.n_embd) };
                                if matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                                    unsafe {
                                        ops::rad_quantize_q8_1(s, x_gpu, self.xq_buf.ptr, n_embd, b_gpu as i32);
                                    }
                                }
                                Self::run_dense_mlp_on(
                                    s,
                                    mlp,
                                    self.xq_buf.ptr,
                                    x_gpu,
                                    self.gate_buf.ptr as *mut f32,
                                    self.up_buf.ptr as *mut f32,
                                    self.act_buf.ptr as *mut f32,
                                    self.xq_buf.ptr,
                                    y_gpu,
                                    b_gpu,
                                    act_i,
                                )?;
                                unsafe { ops_ext::rad_mtl_flush_async(s) };
                            }
                            let ok = unsafe {
                                ops_ext::rad_ane_llm_swiglu_ffn(
                                    s,
                                    mlp.w_gate.w.ptr as *const u8,
                                    mlp.w_up.w.ptr as *const u8,
                                    mlp.w_down.w.ptr as *const u8,
                                    fc,
                                    self.norm_buf.ptr as *const f32,
                                    self.proj_out.ptr as *mut f32,
                                    n_embd,
                                    n_ff_i,
                                    b_ane as i32,
                                    act_i,
                                    0,
                                )
                            };
                            if ok != 0 {
                                ane_handled = true;
                            } else if b_gpu > 0 {
                                if matches!(mlp.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                                    unsafe {
                                        ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, b_ane as i32);
                                    }
                                }
                                Self::run_dense_mlp_on(
                                    s,
                                    mlp,
                                    self.xq_buf.ptr,
                                    self.norm_buf.ptr as *const f32,
                                    self.gate_buf.ptr as *mut f32,
                                    self.up_buf.ptr as *mut f32,
                                    self.act_buf.ptr as *mut f32,
                                    self.xq_buf.ptr,
                                    self.proj_out.ptr as *mut f32,
                                    b_ane,
                                    act_i,
                                )?;
                                ane_handled = true;
                            }
                        }
                    }
                    #[cfg(not(target_os = "macos"))]
                    let ane_handled = false;
                    if !ane_handled {
                        if !ffn_q8_ready {
                            unsafe {
                                ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, b as i32);
                            }
                        }
                        Self::run_dense_mlp_on(
                            s,
                            mlp,
                            self.xq_buf.ptr,
                            self.norm_buf.ptr as *const f32,
                            self.gate_buf.ptr as *mut f32,
                            self.up_buf.ptr as *mut f32,
                            self.act_buf.ptr as *mut f32,
                            self.xq_buf.ptr,
                            self.proj_out.ptr as *mut f32,
                            b,
                            act_i,
                        )?;
                    }
                }
                StdFfn::Moe(moe) => {
                    let n_exp = moe.experts.len();
                    moe.router.matmul(
                        s,
                        self.norm_buf.ptr as *const f32,
                        self.xq_buf.ptr,
                        self.router_logits.ptr as *mut f32,
                        b,
                    )?;
                    unsafe {
                        ops::rad_zero_f32(s, self.moe_accum.ptr as *mut f32, (b * self.cfg.n_embd) as i32);
                        rad_hip::hipStreamSynchronize(s);
                    }
                    let mut h_logits = vec![0.0f32; b * n_exp];
                    let raw = unsafe { std::slice::from_raw_parts_mut(h_logits.as_mut_ptr() as *mut u8, h_logits.len() * 4) };
                    dev_copy_to_host(&self.router_logits, raw)?;
                    for t in 0..b {
                        let sel = self.route_topk(&h_logits[t * n_exp..(t + 1) * n_exp], moe.router_bias.as_deref());
                        let x_tok = unsafe { (self.norm_buf.ptr as *const f32).add(t * self.cfg.n_embd) };
                        let dst_tok = unsafe { (self.moe_accum.ptr as *mut f32).add(t * self.cfg.n_embd) };
                        for (ei, wt) in sel {
                            let exp = &moe.experts[ei];
                            unsafe {
                                ops::rad_quantize_q8_1(s, x_tok, self.xq_buf.ptr, n_embd, 1);
                            }
                            Self::run_dense_mlp_on(
                                s,
                                exp,
                                self.xq_buf.ptr,
                                x_tok,
                                self.gate_buf.ptr as *mut f32,
                                self.up_buf.ptr as *mut f32,
                                self.act_buf.ptr as *mut f32,
                                self.xq_buf.ptr,
                                self.proj_out.ptr as *mut f32,
                                1,
                                act_i,
                            )?;
                            unsafe {
                                ops_ext::rad_llm_scale_add(s, dst_tok, self.proj_out.ptr as *const f32, wt, n_embd, 1);
                            }
                        }
                    }
                    if let Some(ref sh) = moe.shared {
                        unsafe {
                            ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, b as i32);
                        }
                        Self::run_dense_mlp_on(
                            s,
                            sh,
                            self.xq_buf.ptr,
                            self.norm_buf.ptr as *const f32,
                            self.gate_buf.ptr as *mut f32,
                            self.up_buf.ptr as *mut f32,
                            self.act_buf.ptr as *mut f32,
                            self.xq_buf.ptr,
                            self.proj_out.ptr as *mut f32,
                            b,
                            act_i,
                        )?;
                        unsafe {
                            ops_ext::rad_llm_res_add_batch(s, self.moe_accum.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd, b as i32);
                        }
                    }
                    unsafe {
                        rad_hip::hipMemcpyAsync(
                            self.proj_out.ptr,
                            self.moe_accum.ptr,
                            b * self.cfg.n_embd * 4,
                            rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                            s,
                        );
                    }
                }
            }

            if allow_defer && li + 1 < self.layers.len() {
                has_pending_res = true;
                pending_post_ffn = self.layers[li]
                    .post_ffn_norm
                    .as_ref()
                    .map(|d| d.ptr as *const f32)
                    .unwrap_or(std::ptr::null());
            } else {
                if let Some(ref pfn) = self.layers[li].post_ffn_norm {
                    unsafe {
                        ops_ext::rad_llm_rmsnorm(
                            s,
                            self.proj_out.ptr as *const f32,
                            pfn.ptr as *const f32,
                            self.proj_out.ptr as *mut f32,
                            n_embd,
                            b as i32,
                            self.cfg.rms_eps,
                            self.cfg.norm_weight_offset,
                        );
                    }
                }
                unsafe {
                    ops_ext::rad_llm_res_add_batch(s, self.cur.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd, b as i32);
                }
            }

            if let Some(ref mut cap) = capture_layers {
                let state_idx = li + 1;
                if let Some((_, dst)) = cap.iter_mut().find(|(idx, _)| *idx == state_idx) {
                    unsafe { rad_hip::hipStreamSynchronize(s) };
                    dst.resize(b * self.cfg.n_embd, 0.0);
                    let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4) };
                    dev_copy_to_host(&self.cur, raw)?;
                }
            }
        }
        Ok(())
    }

    fn compute_last_logits_and_argmax(&mut self, last_idx: usize) -> Result<i32> {
        let s = self.stream;
        let n_embd = self.cfg.n_embd as i32;
        let last_ptr = unsafe { (self.cur.ptr as *const f32).add(last_idx * self.cfg.n_embd) };
        unsafe {
            ops_ext::rad_llm_rmsnorm(
                s,
                last_ptr,
                self.out_norm.ptr as *const f32,
                self.norm_buf.ptr as *mut f32,
                n_embd,
                1,
                self.cfg.rms_eps,
                self.cfg.norm_weight_offset,
            );
        }
        if let Some(ref head) = self.lm_head {
            head.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.logits_buf.ptr as *mut f32, 1)?;
        } else {
            unsafe {
                if self.tok_embd_fmt == 41 {
                    ops_ext::rad_llm_gemm_q1_0(
                        s,
                        self.tok_embd.ptr as *const u8,
                        self.norm_buf.ptr as *const f32,
                        self.logits_buf.ptr as *mut f32,
                        self.cfg.vocab_size as i32,
                        n_embd,
                        1,
                    );
                } else if self.tok_embd_fmt == 42 {
                    ops_ext::rad_llm_gemm_q2_0(
                        s,
                        self.tok_embd.ptr as *const u8,
                        self.norm_buf.ptr as *const f32,
                        self.logits_buf.ptr as *mut f32,
                        self.cfg.vocab_size as i32,
                        n_embd,
                        1,
                    );
                } else if self.tok_embd_fmt == 2 {
                    ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, 1);
                    ops::rad_gemm_q4_0_sudot4(
                        s,
                        self.tok_embd.ptr as *const u8,
                        self.xq_buf.ptr,
                        self.logits_buf.ptr as *mut f32,
                        self.cfg.vocab_size as i32,
                        n_embd,
                        1,
                    );
                } else {
                    ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd, 1);
                    ops::rad_gemm_q8_0_sudot4(
                        s,
                        self.tok_embd.ptr as *const u8,
                        self.xq_buf.ptr,
                        self.logits_buf.ptr as *mut f32,
                        self.cfg.vocab_size as i32,
                        n_embd,
                        1,
                    );
                }
            }
        }
        unsafe {
            ops::rad_softcap_argmax(
                s,
                self.logits_buf.ptr as *mut f32,
                self.cfg.final_logit_softcap,
                self.cfg.vocab_size as i32,
                self.d_arg.ptr as *mut i32,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        let mut tok = 0i32;
        let raw = unsafe { std::slice::from_raw_parts_mut(&mut tok as *mut i32 as *mut u8, 4) };
        dev_copy_to_host(&self.d_arg, raw)?;
        Ok(tok)
    }

    pub fn prefill(&mut self, tokens: &[i32]) -> Result<i32> {
        if tokens.is_empty() {
            anyhow::bail!("empty prompt");
        }
        self.reset();
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.max_batch);
            let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
            self.forward_chunk(&tokens[off..off + chunk], &pos_ids, off, None, None)?;
            off += chunk;
            self.pos = off;
        }
        let last_chunk_len = ((tokens.len() - 1) % self.max_batch) + 1;
        self.compute_last_logits_and_argmax(last_chunk_len - 1)
    }

    pub fn step(&mut self, tok: i32) -> Result<i32> {
        if self.pos >= self.max_ctx {
            anyhow::bail!("context limit reached ({})", self.max_ctx);
        }
        let p = self.pos;
        self.forward_chunk(&[tok], &[p as i32], p, None, None)?;
        self.pos += 1;
        self.compute_last_logits_and_argmax(0)
    }

    pub fn copy_logits(&mut self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.cfg.vocab_size];
        let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        dev_copy_to_host(&self.logits_buf, raw)?;
        Ok(out)
    }

    pub fn encode_hidden_layers(
        &mut self,
        tokens: &[i32],
        pos_ids: &[i32],
        attn_mask: &[i32],
        out_layers: &[usize],
    ) -> Result<Vec<f32>> {
        let seq_len = tokens.len();
        if seq_len > self.max_batch {
            anyhow::bail!("encode_hidden_layers seq_len={seq_len} exceeds max_batch={}", self.max_batch);
        }
        let mut cap: Vec<(usize, Vec<f32>)> = out_layers.iter().map(|&l| (l, Vec::new())).collect();
        self.forward_chunk(tokens, pos_ids, 0, Some(attn_mask), Some(&mut cap))?;
        let n_embd = self.cfg.n_embd;
        let n_sel = out_layers.len();
        let mut stacked = vec![0.0f32; seq_len * n_sel * n_embd];
        for (ci, (_, buf)) in cap.iter().enumerate() {
            if buf.len() != seq_len * n_embd {
                anyhow::bail!("layer capture {} had len {} expected {}", ci, buf.len(), seq_len * n_embd);
            }
            for t in 0..seq_len {
                let src_off = t * n_embd;
                let dst_off = t * n_sel * n_embd + ci * n_embd;
                stacked[dst_off..dst_off + n_embd].copy_from_slice(&buf[src_off..src_off + n_embd]);
            }
        }
        Ok(stacked)
    }
}