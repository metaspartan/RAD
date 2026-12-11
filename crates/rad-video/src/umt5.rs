use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;

struct Umt5Block {
    ln1: DevBuf,
    q: GpuLinear,
    k: GpuLinear,
    v: GpuLinear,
    o: GpuLinear,
    rel_bias: Option<Vec<f32>>,
    ln2: DevBuf,
    wi_0: GpuLinear,
    wi_1: GpuLinear,
    wo: GpuLinear,
}

pub struct Umt5Encoder {
    pub d_model: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub num_buckets: usize,
    pub max_dist: usize,
    pub eps: f32,
    shared_emb: Vec<f32>,
    vocab_size: usize,
    blocks: Vec<Umt5Block>,
    final_ln: DevBuf,
    stream: HipStream,
}

fn t5_rel_bucket(rel_pos: i32, num_buckets: usize, max_dist: usize) -> usize {
    let half = num_buckets / 2;
    let mut bucket = if rel_pos > 0 { half } else { 0 };
    let n = rel_pos.unsigned_abs() as usize;
    let max_exact = half / 2;
    if n < max_exact {
        bucket += n;
    } else {
        let ratio = (n as f64 / max_exact as f64).ln() / (max_dist as f64 / max_exact as f64).ln();
        let val = max_exact + (ratio * (half - max_exact) as f64) as usize;
        bucket += val.min(half - 1);
    }
    bucket.min(num_buckets - 1)
}

impl Umt5Encoder {
    pub fn load(path: &Path, prefer_q4: bool) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let emb_name = if src.has_tensor("shared.weight") {
            "shared.weight"
        } else if src.has_tensor("token_embd.weight") {
            "token_embd.weight"
        } else {
            "encoder.embed_tokens.weight"
        };
        let emb_sh = src.tensor_shape(emb_name)?;
        let vocab_size = emb_sh[0];
        let d_model = emb_sh[1];
        let shared_emb = src.load_f32(emb_name)?;
        let pfx = if src.has_tensor("encoder.block.0.layer.0.SelfAttention.q.weight") {
            "encoder.block."
        } else if src.has_tensor("block.0.layer.0.SelfAttention.q.weight") {
            "block."
        } else {
            "enc.blk."
        };
        let is_gguf = pfx == "enc.blk.";
        let mut nl = 0usize;
        while src.has_tensor(&if is_gguf {
            format!("{pfx}{nl}.attn_q.weight")
        } else {
            format!("{pfx}{nl}.layer.0.SelfAttention.q.weight")
        }) {
            nl += 1;
        }
        let num_layers = nl.max(1);
        let q_sh = src.tensor_shape(&if is_gguf {
            format!("{pfx}0.attn_q.weight")
        } else {
            format!("{pfx}0.layer.0.SelfAttention.q.weight")
        })?;
        let inner_dim = q_sh[0];
        let head_dim = 64usize;
        let num_heads = (inner_dim / head_dim).max(1);
        let wi_sh = src.tensor_shape(&if is_gguf {
            format!("{pfx}0.ffn_gate.weight")
        } else {
            format!("{pfx}0.layer.1.DenseReluDense.wi_0.weight")
        })?;
        let d_ff = wi_sh[0];
        let mut blocks = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            if is_gguf {
                let bp = format!("{pfx}{i}");
                let rb_name = format!("{bp}.attn_rel_b.weight");
                let rel_bias = if src.has_tensor(&rb_name) {
                    let sh = src.tensor_shape(&rb_name)?;
                    let raw = src.load_f32(&rb_name)?;
                    if sh.len() == 2 && sh[0] == num_heads && sh[1] == 32 && num_heads != 32 {
                        let nb = sh[1];
                        let mut tr = vec![0.0f32; raw.len()];
                        for h in 0..num_heads {
                            for b in 0..nb {
                                tr[b * num_heads + h] = raw[h * nb + b];
                            }
                        }
                        Some(tr)
                    } else {
                        Some(raw)
                    }
                } else {
                    None
                };
                let o_name = if src.has_tensor(&format!("{bp}.attn_o.weight")) {
                    format!("{bp}.attn_o.weight")
                } else {
                    format!("{bp}.attn_output.weight")
                };
                blocks.push(Umt5Block {
                    ln1: src.load_f32_dev(&format!("{bp}.attn_norm.weight"))?,
                    q: src.load_linear_gpu(&format!("{bp}.attn_q.weight"), None, fmt)?,
                    k: src.load_linear_gpu(&format!("{bp}.attn_k.weight"), None, fmt)?,
                    v: src.load_linear_gpu(&format!("{bp}.attn_v.weight"), None, fmt)?,
                    o: src.load_linear_gpu(&o_name, None, fmt)?,
                    rel_bias,
                    ln2: src.load_f32_dev(&format!("{bp}.ffn_norm.weight"))?,
                    wi_0: src.load_linear_gpu(&format!("{bp}.ffn_gate.weight"), None, fmt)?,
                    wi_1: src.load_linear_gpu(&format!("{bp}.ffn_up.weight"), None, fmt)?,
                    wo: src.load_linear_gpu(&format!("{bp}.ffn_down.weight"), None, fmt)?,
                });
            } else {
                let bp = format!("{pfx}{i}");
                let rb_name = format!("{bp}.layer.0.SelfAttention.relative_attention_bias.weight");
                let rel_bias = if src.has_tensor(&rb_name) { Some(src.load_f32(&rb_name)?) } else { None };
                blocks.push(Umt5Block {
                    ln1: src.load_f32_dev(&format!("{bp}.layer.0.layer_norm.weight"))?,
                    q: src.load_linear_gpu(&format!("{bp}.layer.0.SelfAttention.q.weight"), None, fmt)?,
                    k: src.load_linear_gpu(&format!("{bp}.layer.0.SelfAttention.k.weight"), None, fmt)?,
                    v: src.load_linear_gpu(&format!("{bp}.layer.0.SelfAttention.v.weight"), None, fmt)?,
                    o: src.load_linear_gpu(&format!("{bp}.layer.0.SelfAttention.o.weight"), None, fmt)?,
                    rel_bias,
                    ln2: src.load_f32_dev(&format!("{bp}.layer.1.layer_norm.weight"))?,
                    wi_0: src.load_linear_gpu(&format!("{bp}.layer.1.DenseReluDense.wi_0.weight"), None, fmt)?,
                    wi_1: src.load_linear_gpu(&format!("{bp}.layer.1.DenseReluDense.wi_1.weight"), None, fmt)?,
                    wo: src.load_linear_gpu(&format!("{bp}.layer.1.DenseReluDense.wo.weight"), None, fmt)?,
                });
            }
        }
        let final_ln_name = if src.has_tensor("encoder.final_layer_norm.weight") {
            "encoder.final_layer_norm.weight"
        } else if src.has_tensor("final_layer_norm.weight") {
            "final_layer_norm.weight"
        } else {
            "enc.output_norm.weight"
        };
        let final_ln = src.load_f32_dev(final_ln_name)?;
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        Ok(Self {
            d_model,
            num_heads,
            head_dim,
            d_ff,
            num_buckets: 32,
            max_dist: 128,
            eps: 1e-6,
            shared_emb,
            vocab_size,
            blocks,
            final_ln,
            stream,
        })
    }

    pub fn encode_ids(&self, ids: &[i32]) -> Result<Vec<f32>> {
        let seq = ids.len().max(1);
        let d = self.d_model;
        let nh = self.num_heads;
        let dh = self.head_dim;
        let inner = nh * dh;
        let s = self.stream;
        let mut x_host = vec![0.0f32; seq * d];
        for (ti, &id) in ids.iter().enumerate() {
            let uid = (id.max(0) as usize).min(self.vocab_size.saturating_sub(1));
            x_host[ti * d..(ti + 1) * d].copy_from_slice(&self.shared_emb[uid * d..(uid + 1) * d]);
        }
        let mut d_x = dev_alloc(seq * d * 4)?;
        let d_norm = dev_alloc(seq * d * 4)?;
        let d_q = dev_alloc(seq * inner * 4)?;
        let d_k = dev_alloc(seq * inner * 4)?;
        let d_v = dev_alloc(seq * inner * 4)?;
        let mut d_attn = dev_alloc(seq * inner * 4)?;
        let d_proj = dev_alloc(seq * d * 4)?;
        let mut d_g = dev_alloc(seq * self.d_ff * 4)?;
        let d_u = dev_alloc(seq * self.d_ff * 4)?;
        let d_xq = dev_alloc(seq * (d.max(self.d_ff) / 32) * 40 + 64)?;
        dev_copy_from(&mut d_x, unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, x_host.len() * 4) }, Some(s))?;

        let mut buckets = vec![0usize; seq * seq];
        for i in 0..seq {
            for j in 0..seq {
                buckets[i * seq + j] = t5_rel_bucket(j as i32 - i as i32, self.num_buckets, self.max_dist);
            }
        }
        let mut q_h = vec![0.0f32; seq * inner];
        let mut k_h = vec![0.0f32; seq * inner];
        let mut v_h = vec![0.0f32; seq * inner];
        let mut a_h = vec![0.0f32; seq * inner];
        let mut cached_rb: Option<&[f32]> = None;

        for blk in &self.blocks {
            if let Some(ref rb) = blk.rel_bias {
                cached_rb = Some(rb.as_slice());
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_x.ptr as *const f32, blk.ln1.ptr as *const f32, d_norm.ptr as *mut f32, d as i32, seq as i32, self.eps, 0.0);
            }
            blk.q.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_q.ptr as *mut f32, seq)?;
            blk.k.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_k.ptr as *mut f32, seq)?;
            blk.v.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_v.ptr as *mut f32, seq)?;
            if let Some(rb) = cached_rb {
                unsafe { rad_hip::hipStreamSynchronize(s) };
                dev_copy_to_host(&d_q, unsafe { std::slice::from_raw_parts_mut(q_h.as_mut_ptr() as *mut u8, q_h.len() * 4) })?;
                dev_copy_to_host(&d_k, unsafe { std::slice::from_raw_parts_mut(k_h.as_mut_ptr() as *mut u8, k_h.len() * 4) })?;
                dev_copy_to_host(&d_v, unsafe { std::slice::from_raw_parts_mut(v_h.as_mut_ptr() as *mut u8, v_h.len() * 4) })?;
                let mut scores = vec![0.0f32; seq];
                for h in 0..nh {
                    for i in 0..seq {
                        let qi = &q_h[i * inner + h * dh..i * inner + (h + 1) * dh];
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..seq {
                            let kj = &k_h[j * inner + h * dh..j * inner + (h + 1) * dh];
                            let mut dot = 0.0f32;
                            for m in 0..dh {
                                dot += qi[m] * kj[m];
                            }
                            let bkt = buckets[i * seq + j];
                            let bias = rb.get(bkt * nh + h).copied().unwrap_or(0.0);
                            let sc = dot + bias;
                            scores[j] = sc;
                            if sc > mx { mx = sc; }
                        }
                        let mut sum = 0.0f32;
                        for j in 0..seq {
                            let e = (scores[j] - mx).exp();
                            scores[j] = e;
                            sum += e;
                        }
                        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                        let out_i = &mut a_h[i * inner + h * dh..i * inner + (h + 1) * dh];
                        out_i.fill(0.0);
                        for j in 0..seq {
                            let w = scores[j] * inv;
                            let vj = &v_h[j * inner + h * dh..j * inner + (h + 1) * dh];
                            for m in 0..dh {
                                out_i[m] += w * vj[m];
                            }
                        }
                    }
                }
                dev_copy_from(&mut d_attn, unsafe { std::slice::from_raw_parts(a_h.as_ptr() as *const u8, a_h.len() * 4) }, Some(s))?;
            } else {
                unsafe {
                    ops_ext::rad_flux_bidir_attn(s, d_q.ptr as *const f32, d_k.ptr as *const f32, d_v.ptr as *const f32, d_attn.ptr as *mut f32, seq as i32, nh as i32, dh as i32);
                }
            }
            blk.o.matmul(s, d_attn.ptr as *const f32, d_xq.ptr, d_proj.ptr as *mut f32, seq)?;
            unsafe {
                ops::rad_vec_add(s, d_x.ptr as *const f32, d_proj.ptr as *const f32, d_x.ptr as *mut f32, (seq * d) as i32);
                ops_ext::rad_llm_rmsnorm(s, d_x.ptr as *const f32, blk.ln2.ptr as *const f32, d_norm.ptr as *mut f32, d as i32, seq as i32, self.eps, 0.0);
            }
            blk.wi_0.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_g.ptr as *mut f32, seq)?;
            blk.wi_1.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_u.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, d_g.ptr as *const f32, d_u.ptr as *const f32, d_g.ptr as *mut f32, std::ptr::null_mut(), self.d_ff as i32, seq as i32, 1, 0);
                rad_hip::hipStreamSynchronize(s);
            }
            let mut g_h = vec![0.0f32; seq * self.d_ff];
            dev_copy_to_host(&d_g, unsafe { std::slice::from_raw_parts_mut(g_h.as_mut_ptr() as *mut u8, g_h.len() * 4) })?;
            let g_amax = g_h.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let wo_scale = if g_amax > 8192.0 { g_amax / 4096.0 } else { 1.0 };
            if wo_scale > 1.0 {
                let inv_s = 1.0 / wo_scale;
                for v in &mut g_h {
                    *v *= inv_s;
                }
                dev_copy_from(&mut d_g, unsafe { std::slice::from_raw_parts(g_h.as_ptr() as *const u8, g_h.len() * 4) }, Some(s))?;
            }
            blk.wo.matmul(s, d_g.ptr as *const f32, d_xq.ptr, d_proj.ptr as *mut f32, seq)?;
            if wo_scale > 1.0 {
                unsafe {
                    ops_ext::rad_flux_euler_step(s, d_proj.ptr as *mut f32, d_proj.ptr as *const f32, wo_scale - 1.0, (seq * d) as i32);
                }
            }
            unsafe {
                ops::rad_vec_add(s, d_x.ptr as *const f32, d_proj.ptr as *const f32, d_x.ptr as *mut f32, (seq * d) as i32);
            }
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, d_x.ptr as *const f32, self.final_ln.ptr as *const f32, d_norm.ptr as *mut f32, d as i32, seq as i32, self.eps, 0.0);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut out = vec![0.0f32; seq * d];
        dev_copy_to_host(&d_norm, unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) })?;
        Ok(out)
    }
}
