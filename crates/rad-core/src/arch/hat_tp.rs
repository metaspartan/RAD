use anyhow::Result;
use rad_hip::DevBuf;
use std::path::Path;
use crate::arch::config::LlmConfig;
use crate::arch::gdn;
use crate::arch::mla;
use crate::arch::ops_ext;
use crate::arch::q4hc::{self, HcState};
use crate::arch::standard::{DenseMlp, GqaAttn, ShortConvBlock, StandardLlm, StdAttn, StdFfn, StdKvLayer, StdLayer};
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, LinearFormat, WeightSource};

#[derive(Debug, Clone)]
pub struct StandardShardSpec {
    pub rank: usize,
    pub world_size: usize,
    pub is_tp: bool,
    pub layer_start: usize,
    pub layer_end: usize,
    pub q_head_start: usize,
    pub q_head_count: usize,
    pub kv_head_start: usize,
    pub kv_head_count: usize,
    pub ff_col_start: usize,
    pub ff_col_count: usize,
    pub conv_start: usize,
    pub conv_count: usize,
}

static TP_AR_PINNED: std::sync::Mutex<Option<rad_hip::PinnedBuf>> = std::sync::Mutex::new(None);

impl StandardLlm {
    pub fn set_tp_allreduce(&mut self, hook: Option<Box<dyn FnMut(&mut [f32], u32) -> Result<()> + Send>>) {
        *self.tp_ar.lock().unwrap() = hook;
    }

    pub(crate) fn maybe_tp_allreduce(&self, s: rad_hip::HipStream, dev_ptr: *mut f32, n: usize, tag: u32) -> Result<()> {
        if self.tp_world <= 1 || n == 0 {
            return Ok(());
        }
        let mut guard = self.tp_ar.lock().unwrap();
        let Some(ref mut f) = *guard else {
            return Ok(());
        };
        let need_bytes = n * 4;
        let mut slot = TP_AR_PINNED.lock().unwrap();
        if slot.as_ref().map(|b| b.len < need_bytes).unwrap_or(true) {
            let alloc_bytes = need_bytes.max(64 * 1024);
            *slot = Some(rad_hip::PinnedBuf::new(alloc_bytes).map_err(|rc| anyhow::anyhow!("tp_ar pinned alloc failed rc={rc}"))?);
        }
        let pb = slot.as_mut().unwrap();
        let hptr = pb.ptr;
        unsafe {
            let rc1 = rad_hip::hipMemcpyAsync(
                hptr,
                dev_ptr as *const core::ffi::c_void,
                need_bytes,
                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                s,
            );
            if rc1 != rad_hip::HIP_SUCCESS {
                anyhow::bail!("tp_ar d2h failed rc={rc1}");
            }
            rad_hip::hipStreamSynchronize(s);
        }
        f(&mut pb.as_f32_slice_mut()[..n], tag)?;
        unsafe {
            let rc2 = rad_hip::hipMemcpyAsync(
                dev_ptr as *mut core::ffi::c_void,
                hptr as *const core::ffi::c_void,
                need_bytes,
                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                s,
            );
            if rc2 != rad_hip::HIP_SUCCESS {
                anyhow::bail!("tp_ar h2d failed rc={rc2}");
            }
        }
        Ok(())
    }

    pub(super) fn allreduce_proj_out(
        s: rad_hip::HipStream,
        proj_out: &mut DevBuf,
        host_buf: &mut Vec<f32>,
        n: usize,
        tag: u32,
        ar: &mut dyn FnMut(&mut [f32], u32) -> Result<()>,
    ) -> Result<()> {
        if host_buf.len() < n {
            host_buf.resize(n, 0.0);
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let raw_out = unsafe { std::slice::from_raw_parts_mut(host_buf.as_mut_ptr() as *mut u8, n * 4) };
        dev_copy_to_host(proj_out, raw_out)?;
        ar(&mut host_buf[..n], tag)?;
        let raw_in = unsafe { std::slice::from_raw_parts(host_buf.as_ptr() as *const u8, n * 4) };
        dev_copy_from(proj_out, raw_in, None)?;
        Ok(())
    }

    pub fn load_sharded(
        path: &Path,
        max_ctx: usize,
        prefer_q4: bool,
        spec: &StandardShardSpec,
    ) -> Result<Self> {
        if spec.world_size <= 1 {
            return Self::load(path, max_ctx, prefer_q4);
        }
        let src = WeightSource::open(path)?;
        let mut cfg = LlmConfig::detect(&src)?;
        let full_n_layer = cfg.n_layer;
        let full_n_embd = cfg.n_embd;
        let full_n_head = cfg.n_head;
        let l_start = if spec.is_tp { 0 } else { spec.layer_start.min(full_n_layer) };
        let l_end = if spec.is_tp { full_n_layer } else { spec.layer_end.min(full_n_layer) };
        let load_embd = spec.is_tp || spec.rank == 0;
        let load_lm_head = if spec.is_tp { spec.rank == 0 } else { spec.rank + 1 == spec.world_size };

        if spec.is_tp {
            if spec.q_head_count == 0 || spec.kv_head_count == 0 || (cfg.n_expert == 0 && spec.ff_col_count == 0) {
                anyhow::bail!("empty HAT-TP shard for rank {}", spec.rank);
            }
            cfg.n_head = spec.q_head_count;
            cfg.n_head_kv = spec.kv_head_count;
            if spec.ff_col_count > 0 {
                cfg.n_ff = spec.ff_col_count;
            }
        }
        let is_nvfp4_hf = !src.is_gguf()
            && src.has_tensor(&format!("{}0.mlp.experts.0.gate_proj.weight_scale_2", cfg.layer_prefix))
            && unsafe { ops_ext::rad_llm_moe_nvfp4_supported() != 0 };
        let lin_fmt = if prefer_q4 && !is_nvfp4_hf { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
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
        let (tok_embd, tok_embd_fmt) = if load_embd || (load_lm_head && src.first_existing(&["output.weight", "lm_head.weight", "language_model.lm_head.weight"]).is_none()) {
            let emb_lin = src.load_linear_gpu(emb_name, None, LinearFormat::Q8_0)?;
            let f = match emb_lin.fmt {
                LinearFormat::Q1_0 => 41,
                LinearFormat::Q2_0 => 42,
                LinearFormat::Q4_0 => 2,
                LinearFormat::Q8_0 => 8,
                LinearFormat::Exl3I8(_) => 43,
                LinearFormat::Bf16 => 30,
                LinearFormat::F32 => 0,
                LinearFormat::TtResident(_) => 0,
            };
            (emb_lin.into_weights(), f)
        } else {
            (dev_alloc(16)?, 8)
        };
        let embed_norm_ones = if cfg.embed_rms_norm {
            Some(crate::weights::upload_f32(&vec![1.0f32; full_n_embd])?)
        } else {
            None
        };
        let out_norm = if load_lm_head {
            src.load_f32_dev_first(&[
                "output_norm.weight",
                &format!("{wp}norm.weight"),
                "model.norm.weight",
                "norm.weight",
            ])
            .or_else(|_| crate::weights::upload_f32(&vec![1.0f32; full_n_embd]))?
        } else {
            crate::weights::upload_f32(&vec![1.0f32; full_n_embd])?
        };
        let lm_head = if load_lm_head {
            if let Some(hn) = src.first_existing(&[
                "output.weight",
                "lm_head.weight",
                "language_model.lm_head.weight",
            ]) {
                Some(src.load_linear_gpu_scaled(hn, None, LinearFormat::Q8_0, cfg.logit_scale)?)
            } else {
                None
            }
        } else {
            None
        };

        let is_gguf = src.is_gguf();
        let (hadamard, hdmd_weights, hdmd_inv_weights) = gdn::load_hadamard(&src, &cfg)?;
        let inv_embd = hadamard.is_some() && hdmd_inv_weights.contains(emb_name);
        let rot_lm_head = hadamard.is_some()
            && (hdmd_weights.contains("output.weight")
                || (lm_head.is_none() && hdmd_weights.contains("token_embd.weight")));
        if spec.is_tp && hadamard.is_some() {
            anyhow::bail!("Hadamard-rotated model requires HAT-PP (pipeline) mode; pass --cluster-mode pp");
        }

        let lp = &cfg.layer_prefix;
        let dh = cfg.head_dim;
        let keep_row_bias = !spec.is_tp || spec.rank == 0;
        let ff_r = spec.ff_col_start..(spec.ff_col_start + spec.ff_col_count);
        let q_r = (spec.q_head_start * dh)..((spec.q_head_start + spec.q_head_count) * dh);
        let qg_r = (spec.q_head_start * dh * 2)..((spec.q_head_start + spec.q_head_count) * dh * 2);
        let kv_r = (spec.kv_head_start * dh)..((spec.kv_head_start + spec.kv_head_count) * dh);
        let ag_r = spec.q_head_start..(spec.q_head_start + spec.q_head_count);
        let c0 = spec.conv_start;
        let c1 = spec.conv_start + spec.conv_count;

        let mut layers = Vec::with_capacity(l_end.saturating_sub(l_start));
        for i in l_start..l_end {
            let is_moe = cfg.is_moe_layer(i);
            if is_gguf {
                let p = format!("blk.{i}");
                let ffn = if is_moe && src.has_tensor(&format!("{p}.ffn_gate_exps.weight")) {
                    if spec.is_tp {
                        anyhow::bail!("MoE layer requires HAT-PP (pipeline) mode; pass --cluster-mode pp");
                    }
                    if q4hc::can_use_stacked_moe(&cfg, true, lin_fmt) {
                        StdFfn::MoeStacked(q4hc::load_stacked_moe_gguf(&src, i, lin_fmt)?)
                    } else {
                        StdFfn::Moe(crate::arch::standard::load_moe_ffn(&src, &cfg, i, true, lin_fmt)?)
                    }
                } else {
                    let gn = format!("{p}.ffn_gate.weight");
                    let un = format!("{p}.ffn_up.weight");
                    let dn = format!("{p}.ffn_down.weight");
                    let rot_in = hadamard.is_some() && hdmd_weights.contains(&gn);
                    let rot_down = hadamard.is_some() && hdmd_weights.contains(&dn);
                    if spec.is_tp {
                        StdFfn::Dense(DenseMlp {
                            w_gate: src.load_linear_gpu_sliced(&gn, None, lin_fmt, Some(&[ff_r.clone()]), None, true)?,
                            w_up: src.load_linear_gpu_sliced(&un, None, lin_fmt, Some(&[ff_r.clone()]), None, true)?,
                            w_down: src.load_linear_gpu_sliced(&dn, None, lin_fmt, None, Some(ff_r.clone()), keep_row_bias)?,
                            rot_in,
                            rot_down,
                        })
                    } else {
                        StdFfn::Dense(DenseMlp {
                            w_gate: src.load_linear_gpu(&gn, None, lin_fmt)?,
                            w_up: src.load_linear_gpu(&un, None, lin_fmt)?,
                            w_down: src.load_linear_gpu(&dn, None, lin_fmt)?,
                            rot_in,
                            rot_down,
                        })
                    }
                };
                let attn = if src.has_tensor(&format!("{p}.shortconv.in_proj.weight")) {
                    let l_cache = cfg.conv_l_cache.max(3);
                    let in_n = format!("{p}.shortconv.in_proj.weight");
                    let out_n = format!("{p}.shortconv.out_proj.weight");
                    let cw_n = format!("{p}.shortconv.conv.weight");
                    if spec.is_tp {
                        let sc_rows = [
                            c0..c1,
                            (full_n_embd + c0)..(full_n_embd + c1),
                            (2 * full_n_embd + c0)..(2 * full_n_embd + c1),
                        ];
                        StdAttn::ShortConv(ShortConvBlock {
                            in_proj: src.load_linear_gpu_sliced(&in_n, None, lin_fmt, Some(&sc_rows), None, true)?,
                            conv_w: src.load_f32_dev_slice(&cw_n, (c0 * l_cache)..(c1 * l_cache))?,
                            out_proj: src.load_linear_gpu_sliced(&out_n, None, lin_fmt, None, Some(c0..c1), keep_row_bias)?,
                            l_cache,
                            rot_in: false,
                            rot_o: false,
                        })
                    } else {
                        StdAttn::ShortConv(ShortConvBlock {
                            in_proj: src.load_linear_gpu(&in_n, None, lin_fmt)?,
                            conv_w: src.load_f32_dev(&cw_n)?,
                            out_proj: src.load_linear_gpu(&out_n, None, lin_fmt)?,
                            l_cache,
                            rot_in: hadamard.is_some() && hdmd_weights.contains(&in_n),
                            rot_o: hadamard.is_some() && hdmd_weights.contains(&out_n),
                        })
                    }
                } else if src.has_tensor(&format!("{p}.ssm_conv1d.weight")) {
                    if spec.is_tp {
                        anyhow::bail!("GDN layer requires HAT-PP (pipeline) mode; pass --cluster-mode pp");
                    }
                    StdAttn::Gdn(gdn::load_gdn_gguf(&src, &cfg, &p, lin_fmt, hadamard.is_some(), &hdmd_weights)?)
                } else if mla::has_mla_tensors(&src, &cfg, i, true) {
                    if spec.is_tp {
                        anyhow::bail!("MLA layer requires HAT-PP (pipeline) mode; pass --cluster-mode pp");
                    }
                    StdAttn::Mla(mla::load_mla_attn(&src, &cfg, i, true, lin_fmt)?)
                } else {
                    let qn = format!("{p}.attn_q.weight");
                    let kn = format!("{p}.attn_k.weight");
                    let vn = format!("{p}.attn_v.weight");
                    let on = format!("{p}.attn_output.weight");
                    let q_shape = src.tensor_shape(&qn)?;
                    let full_q_out = q_shape[0];
                    let q_has_gate = full_q_out == full_n_head * dh * 2;
                    if spec.is_tp {
                        let wq_slice = if q_has_gate { qg_r.clone() } else { q_r.clone() };
                        let attn_gate = if src.has_tensor(&format!("{p}.attn_gate.weight")) {
                            let ag_n = format!("{p}.attn_gate.weight");
                            let ag_out = src.tensor_shape(&ag_n).ok().and_then(|s| s.first().copied()).unwrap_or(0);
                            let (ag_slice, ag_fmt) = if ag_out > full_n_head { (q_r.clone(), lin_fmt) } else { (ag_r.clone(), LinearFormat::F32) };
                            Some(src.load_linear_gpu_sliced(&ag_n, None, ag_fmt, Some(&[ag_slice]), None, true)?)
                        } else {
                            None
                        };
                        StdAttn::Gqa(GqaAttn {
                            wq: src.load_linear_gpu_sliced(&qn, Some(&format!("{p}.attn_q.bias")), lin_fmt, Some(&[wq_slice]), None, true)?,
                            wk: src.load_linear_gpu_sliced(&kn, Some(&format!("{p}.attn_k.bias")), lin_fmt, Some(&[kv_r.clone()]), None, true)?,
                            wv: src.load_linear_gpu_sliced(&vn, Some(&format!("{p}.attn_v.bias")), lin_fmt, Some(&[kv_r.clone()]), None, true)?,
                            wo: src.load_linear_gpu_sliced(&on, Some(&format!("{p}.attn_output.bias")), lin_fmt, None, Some(q_r.clone()), keep_row_bias)?,
                            attn_gate,
                            q_has_gate,
                            rot_in: false,
                            rot_o: false,
                        })
                    } else {
                        let attn_gate = if src.has_tensor(&format!("{p}.attn_gate.weight")) {
                            let ag_n = format!("{p}.attn_gate.weight");
                            let ag_out = src.tensor_shape(&ag_n).ok().and_then(|s| s.first().copied()).unwrap_or(0);
                            let ag_fmt = if ag_out > full_n_head { lin_fmt } else { LinearFormat::F32 };
                            Some(src.load_linear_gpu(&ag_n, None, ag_fmt)?)
                        } else {
                            None
                        };
                        let wq = src.load_linear_gpu(&qn, Some(&format!("{p}.attn_q.bias")), lin_fmt)?;
                        let qhg = wq.n_out == cfg.n_head * dh * 2;
                        StdAttn::Gqa(GqaAttn {
                            wq,
                            wk: src.load_linear_gpu(&kn, Some(&format!("{p}.attn_k.bias")), lin_fmt)?,
                            wv: src.load_linear_gpu(&vn, Some(&format!("{p}.attn_v.bias")), lin_fmt)?,
                            wo: src.load_linear_gpu(&on, Some(&format!("{p}.attn_output.bias")), lin_fmt)?,
                            attn_gate,
                            q_has_gate: qhg,
                            rot_in: hadamard.is_some() && hdmd_weights.contains(&qn),
                            rot_o: hadamard.is_some() && hdmd_weights.contains(&on),
                        })
                    }
                };
                let (post_attn_norm, ffn_norm) = if src.has_tensor(&format!("{p}.ffn_norm.weight")) {
                    (
                        if src.has_tensor(&format!("{p}.post_attention_norm.weight")) {
                            Some(src.load_f32_dev(&format!("{p}.post_attention_norm.weight"))?)
                        } else {
                            None
                        },
                        src.load_f32_dev(&format!("{p}.ffn_norm.weight"))?,
                    )
                } else if src.has_tensor(&format!("{p}.post_attention_norm.weight")) {
                    (None, src.load_f32_dev(&format!("{p}.post_attention_norm.weight"))?)
                } else {
                    (None, crate::weights::upload_f32(&vec![1.0f32; full_n_embd])?)
                };
                let attn_norm = if src.has_tensor(&format!("{p}.attn_norm.weight")) {
                    src.load_f32_dev(&format!("{p}.attn_norm.weight"))?
                } else {
                    crate::weights::upload_f32(&vec![1.0f32; full_n_embd])?
                };
                layers.push(StdLayer {
                    attn_norm,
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
                    post_attn_norm,
                    ffn_norm,
                    post_ffn_norm: if src.has_tensor(&format!("{p}.post_ffw_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.post_ffw_norm.weight"))?)
                    } else {
                        None
                    },
                    ffn,
                });
            } else {
                let p = format!("{lp}{i}");
                let is_hc_layer = src.has_tensor(&format!("{p}.attn_hyper_connection.hc_norm.weight"));
                let ffn = if is_moe && q4hc::has_stacked_moe_hf(&src, &cfg, &p, i) {
                    if spec.is_tp {
                        StdFfn::MoeStacked(q4hc::load_stacked_moe_hf_sharded(&src, &cfg, &p, i, lin_fmt, spec.rank, spec.world_size)?)
                    } else {
                        StdFfn::MoeStacked(q4hc::load_stacked_moe_hf(&src, &cfg, &p, i, lin_fmt)?)
                    }
                } else {
                    let gn = if src.has_tensor(&format!("{p}.mlp.gate_proj.weight")) {
                        format!("{p}.mlp.gate_proj.weight")
                    } else {
                        format!("{p}.feed_forward.w1.weight")
                    };
                    let un = if src.has_tensor(&format!("{p}.mlp.up_proj.weight")) {
                        format!("{p}.mlp.up_proj.weight")
                    } else {
                        format!("{p}.feed_forward.w3.weight")
                    };
                    let dn = if src.has_tensor(&format!("{p}.mlp.down_proj.weight")) {
                        format!("{p}.mlp.down_proj.weight")
                    } else {
                        format!("{p}.feed_forward.w2.weight")
                    };
                    if spec.is_tp {
                        StdFfn::Dense(DenseMlp {
                            w_gate: src.load_linear_gpu_sliced(&gn, None, lin_fmt, Some(&[ff_r.clone()]), None, true)?,
                            w_up: src.load_linear_gpu_sliced(&un, None, lin_fmt, Some(&[ff_r.clone()]), None, true)?,
                            w_down: src.load_linear_gpu_sliced(&dn, None, lin_fmt, None, Some(ff_r.clone()), keep_row_bias)?,
                            rot_in: false,
                            rot_down: false,
                        })
                    } else {
                        StdFfn::Dense(DenseMlp {
                            w_gate: src.load_linear_gpu(&gn, None, lin_fmt)?,
                            w_up: src.load_linear_gpu(&un, None, lin_fmt)?,
                            w_down: src.load_linear_gpu(&dn, None, lin_fmt)?,
                            rot_in: false,
                            rot_down: false,
                        })
                    }
                };
                let attn = if src.has_tensor(&format!("{p}.conv.in_proj.weight")) {
                    let l_cache = cfg.conv_l_cache.max(3);
                    let in_n = format!("{p}.conv.in_proj.weight");
                    let out_n = format!("{p}.conv.out_proj.weight");
                    let cw_n = format!("{p}.conv.conv.weight");
                    if spec.is_tp {
                        let sc_rows = [
                            c0..c1,
                            (full_n_embd + c0)..(full_n_embd + c1),
                            (2 * full_n_embd + c0)..(2 * full_n_embd + c1),
                        ];
                        StdAttn::ShortConv(ShortConvBlock {
                            in_proj: src.load_linear_gpu_sliced(&in_n, None, lin_fmt, Some(&sc_rows), None, true)?,
                            conv_w: src.load_f32_dev_slice(&cw_n, (c0 * l_cache)..(c1 * l_cache))?,
                            out_proj: src.load_linear_gpu_sliced(&out_n, None, lin_fmt, None, Some(c0..c1), keep_row_bias)?,
                            l_cache,
                            rot_in: false,
                            rot_o: false,
                        })
                    } else {
                        StdAttn::ShortConv(ShortConvBlock {
                            in_proj: src.load_linear_gpu(&in_n, None, lin_fmt)?,
                            conv_w: src.load_f32_dev(&cw_n)?,
                            out_proj: src.load_linear_gpu(&out_n, None, lin_fmt)?,
                            l_cache,
                            rot_in: false,
                            rot_o: false,
                        })
                    }
                } else if src.has_tensor(&format!("{p}.linear_attn.in_proj_qkv.weight")) {
                    if spec.is_tp {
                        StdAttn::Gdn(gdn::load_gdn_hf_sharded(&src, &cfg, &p, lin_fmt, lin_fmt, spec.rank, spec.world_size)?)
                    } else {
                        StdAttn::Gdn(gdn::load_gdn_hf(&src, &cfg, &p, lin_fmt, lin_fmt)?)
                    }
                } else {
                    let qn = format!("{p}.self_attn.q_proj.weight");
                    let kn = format!("{p}.self_attn.k_proj.weight");
                    let vn = format!("{p}.self_attn.v_proj.weight");
                    let on = format!("{p}.self_attn.o_proj.weight");
                    let q_shape = src.tensor_shape(&qn)?;
                    let q_has_gate = q_shape[0] == full_n_head * dh * 2;
                    if spec.is_tp {
                        let wq_slice = if q_has_gate { qg_r.clone() } else { q_r.clone() };
                        let attn_gate = if src.has_tensor(&format!("{p}.self_attn.gate_proj.weight")) {
                            let ag_n = format!("{p}.self_attn.gate_proj.weight");
                            let ag_out = src.tensor_shape(&ag_n).ok().and_then(|s| s.first().copied()).unwrap_or(0);
                            let (ag_slice, ag_fmt) = if ag_out > full_n_head { (q_r.clone(), lin_fmt) } else { (ag_r.clone(), LinearFormat::F32) };
                            Some(src.load_linear_gpu_sliced(&ag_n, None, ag_fmt, Some(&[ag_slice]), None, true)?)
                        } else {
                            None
                        };
                        StdAttn::Gqa(GqaAttn {
                            wq: src.load_linear_gpu_sliced(&qn, Some(&format!("{p}.self_attn.q_proj.bias")), lin_fmt, Some(&[wq_slice]), None, true)?,
                            wk: src.load_linear_gpu_sliced(&kn, Some(&format!("{p}.self_attn.k_proj.bias")), lin_fmt, Some(&[kv_r.clone()]), None, true)?,
                            wv: src.load_linear_gpu_sliced(&vn, Some(&format!("{p}.self_attn.v_proj.bias")), lin_fmt, Some(&[kv_r.clone()]), None, true)?,
                            wo: src.load_linear_gpu_sliced(&on, Some(&format!("{p}.self_attn.o_proj.bias")), lin_fmt, None, Some(q_r.clone()), keep_row_bias)?,
                            attn_gate,
                            q_has_gate,
                            rot_in: false,
                            rot_o: false,
                        })
                    } else {
                        let attn_gate = if src.has_tensor(&format!("{p}.self_attn.gate_proj.weight")) {
                            let ag_n = format!("{p}.self_attn.gate_proj.weight");
                            let ag_out = src.tensor_shape(&ag_n).ok().and_then(|s| s.first().copied()).unwrap_or(0);
                            let ag_fmt = if ag_out > full_n_head { lin_fmt } else { LinearFormat::F32 };
                            Some(src.load_linear_gpu(&ag_n, None, ag_fmt)?)
                        } else {
                            None
                        };
                        let wq = src.load_linear_gpu(&qn, Some(&format!("{p}.self_attn.q_proj.bias")), lin_fmt)?;
                        let qhg = wq.n_out == cfg.n_head * dh * 2;
                        StdAttn::Gqa(GqaAttn {
                            wq,
                            wk: src.load_linear_gpu(&kn, Some(&format!("{p}.self_attn.k_proj.bias")), lin_fmt)?,
                            wv: src.load_linear_gpu(&vn, Some(&format!("{p}.self_attn.v_proj.bias")), lin_fmt)?,
                            wo: src.load_linear_gpu(&on, Some(&format!("{p}.self_attn.o_proj.bias")), lin_fmt)?,
                            attn_gate,
                            q_has_gate: qhg,
                            rot_in: false,
                            rot_o: false,
                        })
                    }
                };
                let load_hf_norm = |name: &str| -> Result<DevBuf> {
                    if cfg.arch == crate::arch::config::ArchKind::MuseGlimmer {
                        let mut v = src.load_f32(name)?;
                        for x in &mut v {
                            *x += 1.0;
                        }
                        crate::weights::upload_f32(&v)
                    } else {
                        src.load_f32_dev(name)
                    }
                };
                let has_op_norm = src.has_tensor(&format!("{p}.operator_norm.weight"));
                let has_pre_ff = src.has_tensor(&format!("{p}.pre_feedforward_layernorm.weight"));
                let (post_attn_norm, ffn_norm) = if is_hc_layer {
                    (None, crate::weights::upload_f32(&vec![1.0f32; full_n_embd])?)
                } else if has_op_norm {
                    (
                        if src.has_tensor(&format!("{p}.post_operator_norm.weight")) {
                            Some(load_hf_norm(&format!("{p}.post_operator_norm.weight"))?)
                        } else {
                            None
                        },
                        load_hf_norm(&format!("{p}.ffn_norm.weight"))?,
                    )
                } else if has_pre_ff {
                    (
                        Some(load_hf_norm(&format!("{p}.post_attention_layernorm.weight"))?),
                        load_hf_norm(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                    )
                } else {
                    (None, load_hf_norm(&format!("{p}.post_attention_layernorm.weight"))?)
                };
                let post_ffn_norm = if src.has_tensor(&format!("{p}.post_feedforward_layernorm.weight")) {
                    Some(load_hf_norm(&format!("{p}.post_feedforward_layernorm.weight"))?)
                } else if src.has_tensor(&format!("{p}.post_ffn_norm.weight")) {
                    Some(load_hf_norm(&format!("{p}.post_ffn_norm.weight"))?)
                } else {
                    None
                };
                layers.push(StdLayer {
                    attn_norm: if is_hc_layer {
                        crate::weights::upload_f32(&vec![1.0f32; full_n_embd])?
                    } else if cfg.arch == crate::arch::config::ArchKind::MuseGlimmer {
                        load_hf_norm(&format!("{p}.input_layernorm.weight"))?
                    } else {
                        src.load_f32_dev_first(&[
                            &format!("{p}.input_layernorm.weight"),
                            &format!("{p}.operator_norm.weight"),
                        ])?
                    },
                    attn,
                    q_norm: if src.has_tensor(&format!("{p}.self_attn.q_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.self_attn.q_norm.weight"))?)
                    } else if cfg.arch == crate::arch::config::ArchKind::MuseGlimmer {
                        Some(crate::weights::upload_f32(&vec![cfg.qk_scale_factor; dh])?)
                    } else {
                        None
                    },
                    k_norm: if src.has_tensor(&format!("{p}.self_attn.k_norm.weight")) {
                        Some(src.load_f32_dev(&format!("{p}.self_attn.k_norm.weight"))?)
                    } else if cfg.arch == crate::arch::config::ArchKind::MuseGlimmer {
                        Some(crate::weights::upload_f32(&vec![1.0f32; dh])?)
                    } else {
                        None
                    },
                    post_attn_norm,
                    ffn_norm,
                    post_ffn_norm,
                    ffn,
                });
            }
        }

        let kv_tq_bits = Self::detect_kv_tq_bits(dh, load_lm_head);
        let (k_bytes, v_bytes) = Self::kv_layer_bytes(max_ctx, cfg.n_head_kv, dh, kv_tq_bits);
        let mut kv = Vec::with_capacity(layers.len());
        let mut conv_states: Vec<Option<DevBuf>> = Vec::with_capacity(layers.len());
        let mut gdn_ssm_states: Vec<Option<DevBuf>> = Vec::with_capacity(layers.len());
        let mut has_shortconv = false;
        let mut max_sc_dim = 0usize;
        let mut has_gdn = false;
        let mut gdn_conv_dim = 0usize;
        let mut gdn_v_dim = 0usize;
        let mut gdn_v_heads = 0usize;
        let mut max_attn_gate_out = 0usize;
        let mut has_q_gate = false;
        for layer in &layers {
            match &layer.attn {
                StdAttn::ShortConv(sc) => {
                    has_shortconv = true;
                    let sc_d = sc.out_proj.n_in;
                    max_sc_dim = max_sc_dim.max(sc_d);
                    let slen = sc.l_cache.saturating_sub(1).max(1);
                    let st_bytes = sc_d * slen * 4;
                    let mut st_buf = dev_alloc(st_bytes)?;
                    dev_copy_from(&mut st_buf, &vec![0u8; st_bytes], None)?;
                    conv_states.push(Some(st_buf));
                    gdn_ssm_states.push(None);
                    kv.push(StdKvLayer { k: dev_alloc(16)?, v: dev_alloc(16)? });
                }
                StdAttn::Gdn(gdn) => {
                    has_gdn = true;
                    let cdim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                    gdn_conv_dim = gdn_conv_dim.max(cdim);
                    gdn_v_dim = gdn_v_dim.max(gdn.n_v_heads * gdn.head_dim);
                    gdn_v_heads = gdn_v_heads.max(gdn.n_v_heads);
                    let c_bytes = cdim * gdn.d_conv.saturating_sub(1).max(1) * 4;
                    let mut c_buf = dev_alloc(c_bytes)?;
                    dev_copy_from(&mut c_buf, &vec![0u8; c_bytes], None)?;
                    conv_states.push(Some(c_buf));
                    let s_bytes = gdn.n_v_heads * gdn.head_dim * gdn.head_dim * 4;
                    let mut s_buf = dev_alloc(s_bytes)?;
                    dev_copy_from(&mut s_buf, &vec![0u8; s_bytes], None)?;
                    gdn_ssm_states.push(Some(s_buf));
                    kv.push(StdKvLayer { k: dev_alloc(16)?, v: dev_alloc(16)? });
                }
                StdAttn::Gqa(g) => {
                    if let Some(ref ag) = g.attn_gate {
                        max_attn_gate_out = max_attn_gate_out.max(ag.n_out);
                    }
                    if g.q_has_gate {
                        has_q_gate = true;
                    }
                    conv_states.push(None);
                    gdn_ssm_states.push(None);
                    kv.push(StdKvLayer { k: dev_alloc(k_bytes)?, v: dev_alloc(v_bytes)? });
                }
                StdAttn::Mla(_) => {
                    conv_states.push(None);
                    gdn_ssm_states.push(None);
                    kv.push(StdKvLayer { k: dev_alloc(k_bytes)?, v: dev_alloc(v_bytes)? });
                }
                StdAttn::Dsv41(_) => {
                    conv_states.push(None);
                    gdn_ssm_states.push(None);
                    kv.push(StdKvLayer { k: dev_alloc(16)?, v: dev_alloc(16)? });
                }
            }
        }

        let max_batch = 4096usize.min(max_ctx.max(64));
        let q_dim = cfg.n_head * dh;
        let kv_dim = cfg.n_head_kv * dh;
        let max_ff = cfg.n_ff.max(cfg.n_ff_exp).max(cfg.n_ff_shared).max(cfg.n_ff_dense);
        let max_attn_out = q_dim.max(gdn_v_dim).max(max_sc_dim);
        let max_q8_dim = (full_n_embd * cfg.hc_mult.max(1)).max(max_attn_out).max(max_ff);
        let xq_bytes = max_batch * (max_q8_dim / 32) * 40;
        let hc = HcState::try_load_range(&src, &cfg, lin_fmt, max_batch, l_start, l_end, load_lm_head)?;
        let ple = crate::arch::ple::PleState::try_load(&src, &cfg, lin_fmt, max_batch)?;
        let kv_map: Vec<usize> = (0..layers.len()).collect();
        let qsa = crate::arch::qsa::QsaState::try_new(&src, &cfg, is_gguf, lp, l_start, layers.len(), &kv_map, kv.len(), max_ctx, max_batch)?;
        let has_stacked_moe = layers.iter().any(|l| matches!(l.ffn, StdFfn::MoeStacked(_)));
        let stacked_moe_scratch = if has_stacked_moe {
            Some(q4hc::StackedMoeScratch::new(max_batch, cfg.n_expert_used.max(1), cfg.n_ff_exp.max(32))?)
        } else {
            None
        };
        let moe_n = cfg.n_expert.max(1);
        let gate_elems = if has_q_gate { q_dim } else { max_attn_gate_out };
        let mut stream: rad_hip::HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }

        let model = Self {
            cur: dev_alloc(max_batch * full_n_embd * 4)?,
            norm_buf: dev_alloc(max_batch * full_n_embd * 4)?,
            rot_buf: dev_alloc(if hadamard.is_some() { max_batch * max_q8_dim * 4 } else { 16 })?,
            q_buf: dev_alloc(max_batch * q_dim * 4)?,
            q_full_buf: dev_alloc(if has_q_gate { max_batch * q_dim * 2 * 4 } else { 16 })?,
            k_buf: dev_alloc(max_batch * kv_dim * 4)?,
            v_buf: dev_alloc(max_batch * kv_dim * 4)?,
            bcx_buf: dev_alloc(if has_shortconv {
                max_batch * max_sc_dim * 3 * 4
            } else if has_gdn {
                max_batch * gdn_conv_dim * 4
            } else {
                16
            })?,
            gdn_qkv_conv_buf: dev_alloc(if has_gdn { max_batch * gdn_conv_dim * 4 } else { 16 })?,
            gdn_z_buf: dev_alloc(if has_gdn { max_batch * gdn_v_dim * 4 } else { 16 })?,
            gdn_alpha_buf: dev_alloc(if has_gdn { max_batch * gdn_v_heads * 4 } else { 16 })?,
            gdn_beta_buf: dev_alloc(if has_gdn { max_batch * gdn_v_heads * 4 } else { 16 })?,
            head_gate_buf: dev_alloc(if gate_elems > 0 { max_batch * gate_elems * 4 } else { 16 })?,
            attn_out: dev_alloc(max_batch * max_attn_out * 4)?,
            proj_out: dev_alloc(max_batch * full_n_embd * 4)?,
            moe_accum: dev_alloc(if cfg.n_expert > 0 { max_batch * full_n_embd * 4 } else { 16 })?,
            router_logits: dev_alloc(if cfg.n_expert > 0 { max_batch * moe_n * 4 } else { 16 })?,
            gate_buf: dev_alloc(max_batch * max_ff * 4)?,
            up_buf: dev_alloc(max_batch * max_ff * 4)?,
            act_buf: dev_alloc(max_batch * max_ff * 4)?,
            xq_buf: dev_alloc(xq_bytes.max(64))?,
            logits_buf: dev_alloc(if load_lm_head { cfg.vocab_size * 4 } else { 16 })?,
            logits_screened: false,
            decode_graph_screened: false,
            last_head_idx: 0,
            d_anchor_h: dev_alloc(full_n_embd * 4)?,
            anchor_tap_layers: Vec::new(),
            d_anchor_taps: None,
            d_toks: dev_alloc(max_batch * 4)?,
            d_pos: dev_alloc(max_batch * 4)?,
            d_kv_pos: dev_alloc(max_batch * 4)?,
            d_mask: dev_alloc(max_batch * 4)?,
            d_arg: dev_alloc(4)?,
            cfg,
            max_ctx,
            pos: 0,
            kv_tq_bits,
            layer_offset: l_start,
            has_lm_head: load_lm_head,
            ar_host_buf: vec![0.0f32; max_batch * full_n_embd],
            tok_embd,
            tok_embd_fmt,
            embed_norm_ones,
            out_norm,
            lm_head,
            hadamard,
            hc,
            ple,
            qsa,
            dsv41_mhc: None,
            dsv41_engram: None,
            host_embd: None,
            inv_embd,
            rot_lm_head,
            layers,
            kv,
            conv_states,
            gdn_ssm_states,
            max_batch,
            stream,
            decode_graph: None,
            graph_state: if spec.is_tp { 3 } else { 0 },
            graph_capturing: false,
            #[cfg(target_os = "macos")]
            ane_prewarmed: false,
            multi: None,
            tree_state: None,
            stacked_moe_scratch,
            looped: None,
            prefill_cap: None,
            tp_world: if spec.is_tp { spec.world_size } else { 1 },
            tp_ar: std::sync::Mutex::new(None),
            pending_embed_patches: Vec::new(),
            skip_last_layer_tail: 0,
            seq0_clean: true,
            tt_qwen4: None,
            ple_prev_toks: Vec::new(),
            tt_last_tree_tokens: Vec::new(),
            tt_last_pos0: 0,
        };
        if spec.is_tp {
            unsafe { ops_ext::rad_llm_bf16_suppress(2); }
        }
        if load_lm_head {
            model.prewarm_q2u_lm_head();
        }
        Ok(model)
    }

    pub fn forward_tp_tokens(
        &mut self,
        tokens: &[i32],
        pos0: usize,
        allreduce: &mut dyn FnMut(&mut [f32], u32) -> Result<()>,
    ) -> Result<Option<i32>> {
        let mut off = 0usize;
        let mut last_chunk_len = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.max_batch);
            let pos_ids: Vec<i32> = ((pos0 + off)..(pos0 + off + chunk)).map(|i| i as i32).collect();
            self.forward_chunk_ext(
                Some(&tokens[off..off + chunk]),
                None,
                &pos_ids,
                pos0 + off,
                None,
                None,
                Some(allreduce),
            )?;
            off += chunk;
            last_chunk_len = chunk;
            self.pos = pos0 + off;
        }
        if self.has_lm_head {
            Ok(Some(self.compute_last_logits_and_argmax(last_chunk_len - 1)?))
        } else {
            unsafe { rad_hip::hipStreamSynchronize(self.stream) };
            Ok(None)
        }
    }

    pub fn forward_pp_entry(
        &mut self,
        tokens: &[i32],
        pos0: usize,
        out_hidden: &mut Vec<f32>,
    ) -> Result<()> {
        let b = tokens.len();
        let pos_ids: Vec<i32> = (pos0..pos0 + b).map(|i| i as i32).collect();
        self.forward_chunk_ext(Some(tokens), None, &pos_ids, pos0, None, None, None)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
        if let Some(ref hc) = self.hc {
            let n = b * hc.hc_dim;
            out_hidden.resize(n, 0.0);
            let raw = unsafe { std::slice::from_raw_parts_mut(out_hidden.as_mut_ptr() as *mut u8, n * 4) };
            dev_copy_to_host(&hc.streams, raw)?;
        } else {
            let n = b * self.cfg.n_embd;
            out_hidden.resize(n, 0.0);
            let raw = unsafe { std::slice::from_raw_parts_mut(out_hidden.as_mut_ptr() as *mut u8, n * 4) };
            dev_copy_to_host(&self.cur, raw)?;
        }
        self.pos = pos0 + b;
        Ok(())
    }

    pub fn forward_pp_stage(
        &mut self,
        hidden_in: &[f32],
        pos0: usize,
        n_tok: usize,
        out_hidden: &mut Vec<f32>,
    ) -> Result<Option<i32>> {
        let pos_ids: Vec<i32> = (pos0..pos0 + n_tok).map(|i| i as i32).collect();
        self.forward_chunk_ext(None, Some(hidden_in), &pos_ids, pos0, None, None, None)?;
        self.pos = pos0 + n_tok;
        if self.has_lm_head {
            Ok(Some(self.compute_last_logits_and_argmax(n_tok - 1)?))
        } else {
            unsafe { rad_hip::hipStreamSynchronize(self.stream) };
            if let Some(ref hc) = self.hc {
                let n = n_tok * hc.hc_dim;
                out_hidden.resize(n, 0.0);
                let raw = unsafe { std::slice::from_raw_parts_mut(out_hidden.as_mut_ptr() as *mut u8, n * 4) };
                dev_copy_to_host(&hc.streams, raw)?;
            } else {
                let n = n_tok * self.cfg.n_embd;
                out_hidden.resize(n, 0.0);
                let raw = unsafe { std::slice::from_raw_parts_mut(out_hidden.as_mut_ptr() as *mut u8, n * 4) };
                dev_copy_to_host(&self.cur, raw)?;
            }
            Ok(None)
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn prepack_q2_weights(&mut self) {
        let s = self.stream;
        let pack = |l: &crate::weights::GpuLinear| {
            if l.fmt == LinearFormat::Q2_0 && (l.n_in & 63) == 0 {
                unsafe {
                    crate::arch::ops_ext::rad_llm_prepack_q2_0(s, l.w.ptr as *const u8, l.n_out as i32, l.n_in as i32);
                }
            }
        };
        let mut any = false;
        for layer in &self.layers {
            match &layer.attn {
                StdAttn::Gqa(g) => {
                    if g.wq.fmt == LinearFormat::Q2_0 { any = true; }
                    pack(&g.wq); pack(&g.wk); pack(&g.wv); pack(&g.wo);
                    if let Some(ref ag) = g.attn_gate { pack(ag); }
                }
                StdAttn::Gdn(g) => {
                    if g.wqkv.fmt == LinearFormat::Q2_0 { any = true; }
                    pack(&g.wqkv); pack(&g.wgate); pack(&g.wo);
                }
                StdAttn::ShortConv(sc) => {
                    if sc.in_proj.fmt == LinearFormat::Q2_0 { any = true; }
                    pack(&sc.in_proj); pack(&sc.out_proj);
                }
                StdAttn::Mla(_) | StdAttn::Dsv41(_) => {}
            }
            match &layer.ffn {
                StdFfn::Dense(m) => {
                    if m.w_gate.fmt == LinearFormat::Q2_0 { any = true; }
                    pack(&m.w_gate); pack(&m.w_up); pack(&m.w_down);
                }
                StdFfn::Moe(_) | StdFfn::MoeStacked(_) => {}
            }
        }
        if let Some(ref h) = self.lm_head {
            if h.fmt == LinearFormat::Q2_0 {
                any = true;
                pack(h);
            } else if h.fmt == LinearFormat::Q8_0 {
                unsafe {
                    crate::arch::ops_ext::rad_llm_prepack_q2_0(s, h.w.ptr as *const u8, -(h.n_out as i32), h.n_in as i32);
                }
            }
        } else if self.tok_embd_fmt == 42 && (self.cfg.n_embd & 63) == 0 {
            any = true;
            unsafe {
                crate::arch::ops_ext::rad_llm_prepack_q2_0(s, self.tok_embd.ptr as *const u8, self.cfg.vocab_size as i32, self.cfg.n_embd as i32);
            }
        } else if self.tok_embd_fmt == 8 && (self.cfg.n_embd & 31) == 0 {
            unsafe {
                crate::arch::ops_ext::rad_llm_prepack_q2_0(s, self.tok_embd.ptr as *const u8, -(self.cfg.vocab_size as i32), self.cfg.n_embd as i32);
            }
        }
        if any {
            unsafe { rad_hip::hipStreamSynchronize(s) };
        }
    }

    pub(super) fn enqueue_last_logits_and_argmax(&mut self, last_idx: usize) -> Result<()> {
        let s = self.stream;
        let n_embd = self.cfg.n_embd as i32;
        let last_ptr = unsafe { (self.cur.ptr as *const f32).add(last_idx * self.cfg.n_embd) };
        let base_norm_ptr = if self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false) {
            last_ptr
        } else {
            unsafe {
                crate::arch::ops_ext::rad_llm_rmsnorm(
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
            self.norm_buf.ptr as *const f32
        };
        let head_x_ptr = if self.rot_lm_head {
            if let Some(ref h) = self.hadamard {
                unsafe {
                    crate::arch::ops_ext::rad_llm_fwht(
                        s,
                        base_norm_ptr,
                        h.signs_ptr(self.cfg.n_embd),
                        self.rot_buf.ptr as *mut f32,
                        n_embd,
                        1,
                        h.block_size as i32,
                        h.fwd_mode(),
                        0,
                        0,
                        0,
                    );
                }
                self.rot_buf.ptr as *const f32
            } else {
                base_norm_ptr
            }
        } else {
            base_norm_ptr
        };
        self.last_head_idx = last_idx;
        unsafe {
            rad_hip::hipMemcpyAsync(
                self.d_anchor_h.ptr,
                head_x_ptr as *const core::ffi::c_void,
                self.cfg.n_embd * 4,
                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                s,
            );
        }
        if self.can_screen_lm_head(1) {
            if let Some(ref head) = self.lm_head {
                let rc = unsafe {
                    crate::ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd, 1);
                    crate::arch::ops_ext::rad_llm_lm_head_screen_sample(
                        s,
                        head.w.ptr as *const u8,
                        8,
                        self.xq_buf.ptr,
                        head_x_ptr,
                        self.cfg.vocab_size as i32,
                        n_embd,
                        1,
                        0,
                        0,
                        self.cfg.final_logit_softcap,
                        0.0,
                        0,
                        1.0,
                        0.0,
                        0,
                        self.d_arg.ptr as *mut i32,
                        std::ptr::null_mut(),
                    )
                };
                if rc == 0 {
                    self.logits_screened = true;
                    return Ok(());
                }
            }
        }
        self.logits_screened = false;
        if let Some(ref head) = self.lm_head {
            head.matmul(s, head_x_ptr, self.xq_buf.ptr, self.logits_buf.ptr as *mut f32, 1)?;
        } else {
            unsafe {
                if self.tok_embd_fmt == 41 {
                    crate::arch::ops_ext::rad_llm_gemm_q1_0(
                        s,
                        self.tok_embd.ptr as *const u8,
                        head_x_ptr,
                        self.logits_buf.ptr as *mut f32,
                        self.cfg.vocab_size as i32,
                        n_embd,
                        1,
                    );
                } else if self.tok_embd_fmt == 42 {
                    crate::arch::ops_ext::rad_llm_gemm_q2_0(
                        s,
                        self.tok_embd.ptr as *const u8,
                        head_x_ptr,
                        self.logits_buf.ptr as *mut f32,
                        self.cfg.vocab_size as i32,
                        n_embd,
                        1,
                    );
                } else if self.tok_embd_fmt == 2 {
                    crate::ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd, 1);
                    crate::ops::rad_gemm_q4_0_sudot4(
                        s,
                        self.tok_embd.ptr as *const u8,
                        self.xq_buf.ptr,
                        self.logits_buf.ptr as *mut f32,
                        self.cfg.vocab_size as i32,
                        n_embd,
                        1,
                    );
                } else {
                    crate::ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd, 1);
                    crate::ops::rad_gemm_q8_0_sudot4(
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
            crate::ops::rad_softcap_argmax(
                s,
                self.logits_buf.ptr as *mut f32,
                self.cfg.final_logit_softcap,
                self.cfg.vocab_size as i32,
                self.d_arg.ptr as *mut i32,
            );
        }
        Ok(())
    }

    pub(super) fn compute_last_logits_and_argmax(&mut self, last_idx: usize) -> Result<i32> {
        if !self.has_lm_head {
            unsafe { rad_hip::hipStreamSynchronize(self.stream) };
            return Ok(0);
        }
        self.enqueue_last_logits_and_argmax(last_idx)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
        let mut tok = 0i32;
        let raw = unsafe { std::slice::from_raw_parts_mut(&mut tok as *mut i32 as *mut u8, 4) };
        dev_copy_to_host(&self.d_arg, raw)?;
        Ok(tok)
    }

    pub fn eval_prompt_logprobs(&mut self, tokens: &[i32]) -> Result<(Vec<f32>, i32)> {
        if tokens.is_empty() {
            anyhow::bail!("empty prompt");
        }
        self.reset();
        let n_tok = tokens.len();
        if !self.has_lm_head {
            let mut off = 0usize;
            while off < n_tok {
                let chunk = (n_tok - off).min(self.max_batch);
                let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
                self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None)?;
                self.pos = off + chunk;
                off += chunk;
            }
            unsafe { rad_hip::hipStreamSynchronize(self.stream) };
            return Ok((Vec::new(), 0));
        }
        let vocab = self.cfg.vocab_size;
        let n_embd = self.cfg.n_embd;
        let n_embd_i = n_embd as i32;
        let sc = self.cfg.final_logit_softcap;
        let sub_b = 32usize.min(self.max_batch).max(1);
        let tmp_logits = crate::weights::dev_alloc(sub_b * vocab * 4)?;
        let mut host_logits = vec![0.0f32; sub_b * vocab];
        let mut out_lps = Vec::with_capacity(n_tok.saturating_sub(1));
        let mut last_arg = 0i32;
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(self.max_batch);
            let pos_ids: Vec<i32> = (off..off + chunk).map(|i| i as i32).collect();
            self.forward_chunk_ext(Some(&tokens[off..off + chunk]), None, &pos_ids, off, None, None, None)?;
            self.pos = off + chunk;
            let s = self.stream;
            let hc_normed = self.hc.as_ref().map(|h| h.out_norm.is_some()).unwrap_or(false);
            let mut r0 = 0usize;
            while r0 < chunk {
                let cnt = (chunk - r0).min(sub_b);
                let src_ptr = unsafe { (self.cur.ptr as *const f32).add(r0 * n_embd) };
                let base_norm_ptr = if hc_normed {
                    src_ptr
                } else {
                    unsafe {
                        crate::arch::ops_ext::rad_llm_rmsnorm(
                            s,
                            src_ptr,
                            self.out_norm.ptr as *const f32,
                            self.norm_buf.ptr as *mut f32,
                            n_embd_i,
                            cnt as i32,
                            self.cfg.rms_eps,
                            self.cfg.norm_weight_offset,
                        );
                    }
                    self.norm_buf.ptr as *const f32
                };
                let head_x_ptr = if self.rot_lm_head {
                    if let Some(ref h) = self.hadamard {
                        unsafe {
                            crate::arch::ops_ext::rad_llm_fwht(
                                s,
                                base_norm_ptr,
                                h.signs_ptr(n_embd),
                                self.rot_buf.ptr as *mut f32,
                                n_embd_i,
                                cnt as i32,
                                h.block_size as i32,
                                h.fwd_mode(),
                                0,
                                0,
                                0,
                            );
                        }
                        self.rot_buf.ptr as *const f32
                    } else {
                        base_norm_ptr
                    }
                } else {
                    base_norm_ptr
                };
                if let Some(ref head) = self.lm_head {
                    head.matmul(s, head_x_ptr, self.xq_buf.ptr, tmp_logits.ptr as *mut f32, cnt)?;
                } else {
                    unsafe {
                        if self.tok_embd_fmt == 41 {
                            crate::arch::ops_ext::rad_llm_gemm_q1_0(s, self.tok_embd.ptr as *const u8, head_x_ptr, tmp_logits.ptr as *mut f32, vocab as i32, n_embd_i, cnt as i32);
                        } else if self.tok_embd_fmt == 42 {
                            crate::arch::ops_ext::rad_llm_gemm_q2_0(s, self.tok_embd.ptr as *const u8, head_x_ptr, tmp_logits.ptr as *mut f32, vocab as i32, n_embd_i, cnt as i32);
                        } else if self.tok_embd_fmt == 2 {
                            crate::ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, cnt as i32);
                            crate::ops::rad_gemm_q4_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, tmp_logits.ptr as *mut f32, vocab as i32, n_embd_i, cnt as i32);
                        } else {
                            crate::ops::rad_quantize_q8_1(s, head_x_ptr, self.xq_buf.ptr, n_embd_i, cnt as i32);
                            crate::ops::rad_gemm_q8_0_sudot4(s, self.tok_embd.ptr as *const u8, self.xq_buf.ptr, tmp_logits.ptr as *mut f32, vocab as i32, n_embd_i, cnt as i32);
                        }
                    }
                }
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let bytes = cnt * vocab * 4;
                let raw = unsafe { std::slice::from_raw_parts_mut(host_logits.as_mut_ptr() as *mut u8, bytes) };
                unsafe {
                    rad_hip::hipMemcpy(raw.as_mut_ptr() as *mut core::ffi::c_void, tmp_logits.ptr, bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                }
                for i in 0..cnt {
                    let gpos = off + r0 + i;
                    let row = &host_logits[i * vocab..(i + 1) * vocab];
                    let mut mx = f32::NEG_INFINITY;
                    let mut best_id = 0usize;
                    if sc > 0.0 {
                        for (vid, &raw_v) in row.iter().enumerate() {
                            let v = sc * (raw_v / sc).tanh();
                            if v > mx {
                                mx = v;
                                best_id = vid;
                            }
                        }
                        if gpos + 1 < n_tok {
                            let tgt = tokens[gpos + 1] as usize;
                            let mut se = 0.0f64;
                            for &raw_v in row {
                                let v = sc * (raw_v / sc).tanh();
                                se += ((v - mx) as f64).exp();
                            }
                            let tv = if tgt < vocab { sc * (row[tgt] / sc).tanh() } else { mx - 50.0 };
                            out_lps.push((tv as f64 - mx as f64 - se.ln()) as f32);
                        } else {
                            last_arg = best_id as i32;
                        }
                    } else {
                        for (vid, &v) in row.iter().enumerate() {
                            if v > mx {
                                mx = v;
                                best_id = vid;
                            }
                        }
                        if gpos + 1 < n_tok {
                            let tgt = tokens[gpos + 1] as usize;
                            let mut se = 0.0f64;
                            for &v in row {
                                se += ((v - mx) as f64).exp();
                            }
                            let tv = if tgt < vocab { row[tgt] } else { mx - 50.0 };
                            out_lps.push((tv as f64 - mx as f64 - se.ln()) as f32);
                        } else {
                            last_arg = best_id as i32;
                        }
                    }
                }
                r0 += cnt;
            }
            off += chunk;
        }
        Ok((out_lps, last_arg))
    }

    pub(super) fn step_fast(&mut self, tok: i32) -> Result<i32> {
        if self.pos >= self.max_ctx {
            anyhow::bail!("context limit reached ({})", self.max_ctx);
        }
        let p = self.pos;
        if self.graph_state == 0 {
            let all_moe_gpu = self.layers.iter().all(|l| !matches!(l.ffn, StdFfn::Moe(_)));
            let can_graph = !cfg!(target_os = "macos")
                && all_moe_gpu
                && self.has_lm_head
                && self.dsv41_mhc.is_none()
                && self.host_embd.is_none()
                && self.cfg.head_dim <= 256
                && std::env::var("RAD_STD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
            self.forward_chunk_ext(Some(&[tok]), None, &[p as i32], p, None, None, None)?;
            self.pos += 1;
            let out = self.compute_last_logits_and_argmax(0)?;
            self.graph_state = if can_graph { 1 } else { 3 };
            return Ok(out);
        }
        if self.graph_state == 1 {
            let pi = p as i32;
            let tb = unsafe { std::slice::from_raw_parts(&tok as *const i32 as *const u8, 4) };
            let pb = unsafe { std::slice::from_raw_parts(&pi as *const i32 as *const u8, 4) };
            dev_copy_from(&mut self.d_toks, tb, Some(self.stream))?;
            dev_copy_from(&mut self.d_pos, pb, Some(self.stream))?;
            dev_copy_from(&mut self.d_kv_pos, pb, Some(self.stream))?;
            if let Some(ref mut ple) = self.ple {
                ple.prepare_seq(self.stream, &[tok], false)?;
            }
            if self.kv_tq_bits > 0 {
                if let Some(kv0) = self.kv.iter().max_by_key(|kv| kv.k.len) {
                    unsafe {
                        ops_ext::rad_llm_gqa_batch_tq_dpos(
                            self.stream,
                            self.q_buf.ptr as *const f32,
                            kv0.k.ptr as *const u32,
                            kv0.v.ptr as *const u32,
                            std::ptr::null(),
                            self.attn_out.ptr as *mut f32,
                            self.d_kv_pos.ptr as *const i32,
                            1,
                            self.cfg.n_head as i32,
                            self.cfg.n_head_kv as i32,
                            self.cfg.head_dim as i32,
                            0,
                            self.cfg.attn_logit_softcap,
                            self.kv_tq_bits,
                            0,
                        );
                    }
                }
            }
            unsafe { rad_hip::hipStreamSynchronize(self.stream) };
            let orig_s = self.stream;
            let mut cap_ok = false;
            let cap = unsafe {
                rad_hip::CapturedGraph::capture(|gs| {
                    self.stream = gs;
                    self.graph_capturing = true;
                    let r1 = self.forward_chunk_ext(Some(&[tok]), None, &[pi], p, None, None, None);
                    let r2 = if r1.is_ok() { self.enqueue_last_logits_and_argmax(0) } else { Ok(()) };
                    self.graph_capturing = false;
                    self.stream = orig_s;
                    cap_ok = r1.is_ok() && r2.is_ok();
                })
            };
            if cap_ok {
                if let Ok(g) = cap {
                    self.decode_graph_screened = self.logits_screened;
                    self.decode_graph = Some(g);
                    self.graph_state = 2;
                } else {
                    self.graph_state = 3;
                }
            } else {
                self.graph_state = 3;
            }
        }
        if self.graph_state == 2 {
            let pi = p as i32;
            let tb = unsafe { std::slice::from_raw_parts(&tok as *const i32 as *const u8, 4) };
            let pb = unsafe { std::slice::from_raw_parts(&pi as *const i32 as *const u8, 4) };
            dev_copy_from(&mut self.d_toks, tb, Some(self.stream))?;
            dev_copy_from(&mut self.d_pos, pb, Some(self.stream))?;
            dev_copy_from(&mut self.d_kv_pos, pb, Some(self.stream))?;
            if let Some(ref mut ple) = self.ple {
                ple.prepare_seq(self.stream, &[tok], true)?;
            }
            if let Some(ref g) = self.decode_graph {
                g.launch_on(self.stream).map_err(rad_hip::HipFail)?;
            }
            self.logits_screened = self.decode_graph_screened;
            self.last_head_idx = 0;
            unsafe { rad_hip::hipStreamSynchronize(self.stream) };
            let mut out = 0i32;
            let raw = unsafe { std::slice::from_raw_parts_mut(&mut out as *mut i32 as *mut u8, 4) };
            dev_copy_to_host(&self.d_arg, raw)?;
            self.pos += 1;
            return Ok(out);
        }
        self.forward_chunk_ext(Some(&[tok]), None, &[p as i32], p, None, None, None)?;
        self.pos += 1;
        self.compute_last_logits_and_argmax(0)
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
        self.forward_chunk_ext(Some(tokens), None, pos_ids, 0, Some(attn_mask), Some(&mut cap), None)?;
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

    fn enqueue_commit_linear(&self, s: rad_hip::HipStream, d_path_ptr: *const i32, n_acc: usize) {
        let st = self.tree_state.as_ref().unwrap();
        let gdn_eps = if self.cfg.arch_name.contains("qwen4") { -self.cfg.rms_eps } else { self.cfg.rms_eps };
        for (li, l) in self.layers.iter().enumerate() {
            if let StdAttn::Gdn(gdn) = &l.attn {
                if let Some(gs) = st.gdn_saved.iter().find(|x| x.layer_idx == li) {
                    let conv_dim = (gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim) as i32;
                    let c_st = self.conv_states[li].as_ref().unwrap().ptr as *mut f32;
                    let s_st = self.gdn_ssm_states[li].as_ref().unwrap().ptr as *mut f32;
                    unsafe {
                        ops_ext::rad_llm_gdn_commit_path(
                            s,
                            gs.qkv_raw.ptr as *const f32,
                            gs.qkv_conv.ptr as *const f32,
                            gs.alpha.ptr as *const f32,
                            gs.beta.ptr as *const f32,
                            gdn.ssm_a.ptr as *const f32,
                            gdn.ssm_dt.ptr as *const f32,
                            d_path_ptr,
                            c_st,
                            s_st,
                            conv_dim,
                            gdn.d_conv as i32,
                            if gdn.v_grouped { -(gdn.n_k_heads as i32) } else { gdn.n_k_heads as i32 },
                            gdn.n_v_heads as i32,
                            gdn.head_dim as i32,
                            n_acc as i32,
                            gdn_eps,
                        );
                    }
                }
            }
        }
        if let Some(ref ple) = self.ple {
            ple.commit_tree_gpu(s, d_path_ptr, n_acc);
        }
    }

    pub fn commit_ubtree(&mut self, path: &[i32]) -> Result<()> {
        self.commit_ubtree_async(path)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
        Ok(())
    }

    pub(super) fn ensure_gdn_saved_alt(&mut self) -> Result<()> {
        let need_alt = self.tree_state.as_ref().map(|st| !st.gdn_saved.is_empty() && st.gdn_saved_alt.is_empty()).unwrap_or(false);
        if !need_alt {
            return Ok(());
        }
        let cap = self.tree_state.as_ref().unwrap().max_nodes;
        let mut alt = Vec::new();
        for (li, l) in self.layers.iter().enumerate() {
            if let StdAttn::Gdn(ref gdn) = l.attn {
                let conv_dim = gdn.n_k_heads * gdn.head_dim * 2 + gdn.n_v_heads * gdn.head_dim;
                alt.push(crate::arch::standard_tree::GdnTreeLayerSaved {
                    layer_idx: li,
                    qkv_raw: dev_alloc(cap * conv_dim * 4)?,
                    qkv_conv: dev_alloc(cap * conv_dim * 4)?,
                    alpha: dev_alloc(cap * gdn.n_v_heads * 4)?,
                    beta: dev_alloc(cap * gdn.n_v_heads * 4)?,
                });
            }
        }
        self.tree_state.as_mut().unwrap().gdn_saved_alt = alt;
        Ok(())
    }

    pub fn commit_ubtree_async(&mut self, path: &[i32]) -> Result<()> {
        let n_acc = path.len();
        if n_acc == 0 {
            return Ok(());
        }
        if let Some(tt) = self.tt_muse() {
            let pos0 = self.tt_last_pos0;
            tt.commit_tree(0, path, pos0).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.pos = pos0 + n_acc;
            return Ok(());
        }
        if let Some(tt) = self.tt_qwen4.clone() {
            let pos0 = self.tt_last_pos0;
            tt.commit_tree(0, path, pos0).map_err(|e| anyhow::anyhow!("{e}"))?;
            let acc_toks: Vec<i32> = path
                .iter()
                .filter_map(|&n| self.tt_last_tree_tokens.get(n as usize).copied())
                .collect();
            self.tt_advance_ple_prev(0, &acc_toks);
            self.pos = pos0 + n_acc;
            return Ok(());
        }
        let s = self.stream;
        let last_nid = path[n_acc - 1] as usize;
        let n_embd = self.cfg.n_embd;
        unsafe {
            let src = self.verify_head_x_ptr().add(last_nid * n_embd) as *const core::ffi::c_void;
            rad_hip::hipMemcpyAsync(
                self.d_anchor_h.ptr,
                src,
                n_embd * 4,
                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                s,
            );
            if !self.anchor_tap_layers.is_empty() {
                if let (Some(ref dst_taps), Some(ref st)) = (&self.d_anchor_taps, &self.tree_state) {
                    if let Some(ref cap_buf) = st.d_cap_feats {
                        let n_taps = self.anchor_tap_layers.len();
                        let cap_b = st.cap_b;
                        if st.cap_n_layers >= n_taps && last_nid < cap_b {
                            let base_src = cap_buf.ptr as *const f32;
                            let base_dst = dst_taps.ptr as *mut f32;
                            for ci in 0..n_taps {
                                rad_hip::hipMemcpyAsync(
                                    base_dst.add(ci * n_embd) as *mut core::ffi::c_void,
                                    base_src.add((ci * cap_b + last_nid) * n_embd) as *const core::ffi::c_void,
                                    n_embd * 4,
                                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                                    s,
                                );
                            }
                        }
                    }
                }
            }
        }
        let needs_compact = path.iter().enumerate().any(|(d, &n)| n as usize != d);
        let has_shortconv = self.layers.iter().any(|l| matches!(l.attn, StdAttn::ShortConv(_)));
        let lazy_gdn = !has_shortconv
            && self.tree_state.as_ref().map(|st| st.last_b1_roll && !st.gdn_saved_alt.is_empty()).unwrap_or(false);
        if lazy_gdn {
            let pos0 = self.tree_state.as_ref().ok_or_else(|| anyhow::anyhow!("missing tree state"))?.last_pos0;
            let d_path_ptr = if needs_compact || self.ple.is_some() {
                let st = self.tree_state.as_mut().unwrap();
                let pb = unsafe { std::slice::from_raw_parts(path.as_ptr() as *const u8, n_acc * 4) };
                let used_pin = if !cfg!(target_os = "macos") {
                    if let Some(ref pin) = st.h_pin_multi {
                        if pin.len >= 4096 + n_acc * 4 {
                            unsafe {
                                let dst_h = (pin.ptr as *mut u8).add(4096);
                                std::ptr::copy_nonoverlapping(pb.as_ptr(), dst_h, n_acc * 4);
                                rad_hip::hipMemcpyAsync(st.d_path.ptr, dst_h as *const core::ffi::c_void, n_acc * 4, rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s) == rad_hip::HIP_SUCCESS
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !used_pin {
                    dev_copy_from(&mut st.d_path, pb, Some(s))?;
                }
                st.d_path.ptr as *const i32
            } else {
                std::ptr::null()
            };
            if needs_compact {
                for (li, l) in self.layers.iter().enumerate() {
                    if matches!(l.attn, StdAttn::Gqa(_)) {
                        let kv_idx = if self.kv.len() == 1 { 0 } else { li };
                        unsafe {
                            if self.kv_tq_bits > 0 {
                                ops_ext::rad_llm_tq_compact_tree(
                                    s,
                                    self.kv[kv_idx].k.ptr as *mut u32,
                                    self.kv[kv_idx].v.ptr as *mut u32,
                                    d_path_ptr,
                                    pos0 as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    self.kv_tq_bits,
                                    n_acc as i32,
                                );
                            } else {
                                ops_ext::rad_llm_kv_compact_tree(
                                    s,
                                    self.kv[kv_idx].k.ptr as *mut u16,
                                    self.kv[kv_idx].v.ptr as *mut u16,
                                    d_path_ptr,
                                    pos0 as i32,
                                    self.max_ctx as i32,
                                    self.cfg.n_head_kv as i32,
                                    self.cfg.head_dim as i32,
                                    n_acc as i32,
                                );
                            }
                        }
                    }
                }
            }
            if let Some(ref mut ple) = self.ple {
                ple.commit_tree_gpu(s, d_path_ptr, n_acc);
                let acc_toks: Vec<i32> = {
                    let st = self.tree_state.as_ref().unwrap();
                    path.iter().map(|&nid| st.last_tree_tokens.get(nid as usize).copied().unwrap_or(ple.eos_token_id)).collect()
                };
                ple.commit_tree_cpu(&acc_toks);
            }
            if let Some(st) = self.tree_state.as_mut() {
                st.gdn_pending = Some(crate::arch::standard_tree::PendingMultiGdn {
                    bank: st.gdn_cur_bank,
                    seqs: vec![0],
                    offsets: vec![0],
                    acc_lens: vec![n_acc],
                    path: if needs_compact { Some(path.to_vec()) } else { None },
                });
                st.gdn_cur_bank ^= 1;
            }
            self.pos = pos0 + n_acc;
            return Ok(());
        }
        let (pos0, d_path_ptr) = {
            let st = self.tree_state.as_mut().ok_or_else(|| anyhow::anyhow!("missing tree state"))?;
            let pb = unsafe { std::slice::from_raw_parts(path.as_ptr() as *const u8, n_acc * 4) };
            dev_copy_from(&mut st.d_path, pb, Some(s))?;
            (st.last_pos0, st.d_path.ptr as *const i32)
        };
        let has_linear_work = self.layers.iter().any(|l| matches!(l.attn, StdAttn::Gdn(_))) || self.ple.is_some();
        let can_graph = !cfg!(target_os = "macos")
            && !needs_compact
            && !has_shortconv
            && has_linear_work
            && n_acc <= 16
            && std::env::var("RAD_STD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
        let mut ran_graph = false;
        if can_graph {
            let bit = 1u64 << (n_acc as u32);
            let have = self.tree_state.as_ref().map(|st| st.commit_graphs.iter().any(|(k, _)| *k == n_acc)).unwrap_or(false);
            let failed = self.tree_state.as_ref().map(|st| (st.commit_graph_failed_mask & bit) != 0).unwrap_or(false);
            if !have && !failed {
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let cap = unsafe {
                    rad_hip::CapturedGraph::capture(|gs| {
                        self.enqueue_commit_linear(gs, d_path_ptr, n_acc);
                    })
                };
                let st = self.tree_state.as_mut().unwrap();
                if let Ok(g) = cap {
                    if st.commit_graphs.len() >= 12 {
                        st.commit_graphs.remove(0);
                    }
                    st.commit_graphs.push((n_acc, g));
                } else {
                    st.commit_graph_failed_mask |= bit;
                }
            }
            if let Some((_, ref g)) = self.tree_state.as_ref().unwrap().commit_graphs.iter().find(|(k, _)| *k == n_acc) {
                g.launch_on(s).map_err(rad_hip::HipFail)?;
                ran_graph = true;
            }
        }
        if !ran_graph {
            for (li, l) in self.layers.iter().enumerate() {
                match &l.attn {
                    StdAttn::Gqa(_) => {
                        if needs_compact {
                            let kv_idx = if self.kv.len() == 1 { 0 } else { li };
                            unsafe {
                                if self.kv_tq_bits > 0 {
                                    ops_ext::rad_llm_tq_compact_tree(
                                        s,
                                        self.kv[kv_idx].k.ptr as *mut u32,
                                        self.kv[kv_idx].v.ptr as *mut u32,
                                        d_path_ptr,
                                        pos0 as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        self.kv_tq_bits,
                                        n_acc as i32,
                                    );
                                } else {
                                    ops_ext::rad_llm_kv_compact_tree(
                                        s,
                                        self.kv[kv_idx].k.ptr as *mut u16,
                                        self.kv[kv_idx].v.ptr as *mut u16,
                                        d_path_ptr,
                                        pos0 as i32,
                                        self.max_ctx as i32,
                                        self.cfg.n_head_kv as i32,
                                        self.cfg.head_dim as i32,
                                        n_acc as i32,
                                    );
                                }
                            }
                        }
                    }
                    StdAttn::ShortConv(sc) => {
                        let st = self.tree_state.as_ref().unwrap();
                        if n_acc < st.cap_b {
                            if let Some(scs) = st.sc_saved.iter().find(|x| x.layer_idx == li) {
                                let st_ptr = self.conv_states[li].as_ref().unwrap().ptr as *mut f32;
                                let st_bytes = (scs.l_cache.saturating_sub(1)).max(1) * scs.sc_dim * 4;
                                unsafe {
                                    rad_hip::hipMemcpyAsync(
                                        st_ptr as *mut core::ffi::c_void,
                                        scs.saved_state.ptr,
                                        st_bytes,
                                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                                        s,
                                    );
                                    ops_ext::rad_llm_lfm_shortconv(
                                        s,
                                        scs.bcx_saved.ptr as *const f32,
                                        sc.conv_w.ptr as *const f32,
                                        st_ptr,
                                        self.attn_out.ptr as *mut f32,
                                        self.xq_buf.ptr,
                                        scs.sc_dim as i32,
                                        scs.l_cache as i32,
                                        n_acc as i32,
                                        0,
                                    );
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            self.enqueue_commit_linear(s, d_path_ptr, n_acc);
        }
        if let Some(ref mut ple) = self.ple {
            let acc_toks: Vec<i32> = {
                let st = self.tree_state.as_ref().unwrap();
                path.iter().map(|&nid| st.last_tree_tokens.get(nid as usize).copied().unwrap_or(ple.eos_token_id)).collect()
            };
            ple.commit_tree_cpu(&acc_toks);
        }
        self.pos = pos0 + n_acc;
        Ok(())
    }
}

impl Drop for StandardLlm {
    fn drop(&mut self) {
        self.decode_graph = None;
        self.tree_state = None;
        unsafe {
            if !self.stream.is_null() {
                let _ = rad_hip::hipStreamSynchronize(self.stream);
                self.stream = std::ptr::null_mut();
            }
            let _ = crate::arch::ops_ext::rad_cache_clear();
        }
    }
}
