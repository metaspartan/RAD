use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

struct Gemma4Layer {
    is_full: bool,
    n_head: usize,
    n_kv: usize,
    dh: usize,
    in_ln: DevBuf,
    post_attn_ln: DevBuf,
    pre_ff_ln: DevBuf,
    post_ff_ln: DevBuf,
    layer_scalar: f32,
    q: GpuLinear,
    k: GpuLinear,
    v: Option<GpuLinear>,
    o: GpuLinear,
    qn: Vec<f32>,
    kn: Vec<f32>,
    gate: GpuLinear,
    up: GpuLinear,
    down: GpuLinear,
}

pub struct Gemma4TextEncoder {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub eps: f32,
    st_path: PathBuf,
    embed_offset: u64,
    embed_dtype_bytes: usize,
    embed_is_bf16: bool,
    vocab_size: usize,
    layers: Vec<Gemma4Layer>,
    final_norm: DevBuf,
    video_proj: GpuLinear,
    audio_proj: Option<GpuLinear>,
    pub embedded_tokenizer_json: Option<Vec<u8>>,
    stream: HipStream,
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            f32::from_bits(sign | (e << 23) | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f800000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

fn parse_st_meta(path: &Path) -> Result<(u64, serde_json::Value)> {
    let mut f = File::open(path)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let hlen = u64::from_le_bytes(len_buf);
    let mut hbuf = vec![0u8; hlen as usize];
    f.read_exact(&mut hbuf)?;
    let val: serde_json::Value = serde_json::from_slice(&hbuf)?;
    Ok((8 + hlen, val))
}

fn rmsnorm_head_inplace(buf: &mut [f32], weight: Option<&[f32]>, n_tok: usize, n_head: usize, dh: usize, eps: f32) {
    for t in 0..n_tok {
        for h in 0..n_head {
            let off = (t * n_head + h) * dh;
            let row = &mut buf[off..off + dh];
            let mut ss = 0.0f64;
            for &v in row.iter() {
                ss += (v as f64) * (v as f64);
            }
            let inv = (ss / (dh as f64) + eps as f64).powf(-0.5) as f32;
            if let Some(w) = weight {
                for i in 0..dh {
                    row[i] = row[i] * inv * w[i];
                }
            } else {
                for i in 0..dh {
                    row[i] *= inv;
                }
            }
        }
    }
}

fn apply_gemma4_rope(buf: &mut [f32], n_tok: usize, n_head: usize, dh: usize, theta: f64, partial: f64) {
    let half = dh / 2;
    let rot_pairs = ((partial * (dh as f64)) / 2.0).round() as usize;
    let mut inv_freq = vec![0.0f64; half];
    for i in 0..rot_pairs.min(half) {
        inv_freq[i] = 1.0 / theta.powf((2 * i) as f64 / (dh as f64));
    }
    for t in 0..n_tok {
        let pos = t as f64;
        for h in 0..n_head {
            let off = (t * n_head + h) * dh;
            for i in 0..rot_pairs.min(half) {
                let ang = pos * inv_freq[i];
                let c = ang.cos() as f32;
                let s = ang.sin() as f32;
                let x0 = buf[off + i];
                let x1 = buf[off + half + i];
                buf[off + i] = x0 * c - x1 * s;
                buf[off + half + i] = x1 * c + x0 * s;
            }
        }
    }
}

fn causal_gqa_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    seq: usize,
    n_head: usize,
    n_kv: usize,
    dh: usize,
    swa_window: Option<usize>,
) {
    let groups = (n_head / n_kv).max(1);
    let mut scores = vec![0.0f32; seq];
    for h in 0..n_head {
        let kvh = h / groups;
        for i in 0..seq {
            let q_off = (i * n_head + h) * dh;
            let j_start = match swa_window {
                Some(w) if i >= w => i + 1 - w,
                _ => 0,
            };
            let mut mx = f32::NEG_INFINITY;
            for j in j_start..=i {
                let k_off = (j * n_kv + kvh) * dh;
                let mut dot = 0.0f32;
                for m in 0..dh {
                    dot += q[q_off + m] * k[k_off + m];
                }
                scores[j] = dot;
                if dot > mx {
                    mx = dot;
                }
            }
            let mut sum = 0.0f32;
            for j in j_start..=i {
                let e = (scores[j] - mx).exp();
                scores[j] = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let o_off = (i * n_head + h) * dh;
            for m in 0..dh {
                out[o_off + m] = 0.0;
            }
            for j in j_start..=i {
                let w = scores[j] * inv;
                let v_off = (j * n_kv + kvh) * dh;
                for m in 0..dh {
                    out[o_off + m] += w * v[v_off + m];
                }
            }
        }
    }
}

impl Gemma4TextEncoder {
    pub fn load(path: &Path, prefer_q4: bool) -> Result<Self> {
        let (data_base, header) = parse_st_meta(path)?;
        let emb_info = header
            .get("model.embed_tokens.weight")
            .ok_or_else(|| anyhow::anyhow!("missing model.embed_tokens.weight"))?;
        let emb_shape = emb_info["shape"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("bad embed shape"))?;
        let vocab_size = emb_shape[0].as_u64().unwrap_or(262144) as usize;
        let hidden_size = emb_shape[1].as_u64().unwrap_or(3840) as usize;
        let emb_dtype = emb_info["dtype"].as_str().unwrap_or("BF16");
        let embed_offset = data_base + emb_info["data_offsets"][0].as_u64().unwrap_or(0);
        let (embed_dtype_bytes, embed_is_bf16) = match emb_dtype {
            "BF16" => (2usize, true),
            "F16" => (2usize, false),
            _ => (4usize, false),
        };
        let embedded_tokenizer_json = if let Some(ti) = header.get("tokenizer_json") {
            let s0 = ti["data_offsets"][0].as_u64().unwrap_or(0);
            let s1 = ti["data_offsets"][1].as_u64().unwrap_or(0);
            if s1 > s0 {
                let mut f = File::open(path)?;
                f.seek(SeekFrom::Start(data_base + s0))?;
                let mut buf = vec![0u8; (s1 - s0) as usize];
                f.read_exact(&mut buf)?;
                Some(buf)
            } else {
                None
            }
        } else {
            None
        };

        let src = WeightSource::open(path)?;
        let fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let mut nl = 0usize;
        while src.has_tensor(&format!("model.layers.{nl}.self_attn.q_proj.weight")) {
            nl += 1;
        }
        let num_layers = nl.max(1);
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let lp = format!("model.layers.{i}");
            let v_name = format!("{lp}.self_attn.v_proj.weight");
            let has_v = src.has_tensor(&v_name);
            let qn = src.load_f32(&format!("{lp}.self_attn.q_norm.weight"))?;
            let kn = src.load_f32(&format!("{lp}.self_attn.k_norm.weight"))?;
            let dh = qn.len();
            let q_sh = src.tensor_shape(&format!("{lp}.self_attn.q_proj.weight"))?;
            let k_sh = src.tensor_shape(&format!("{lp}.self_attn.k_proj.weight"))?;
            let n_head = (q_sh[0] / dh.max(1)).max(1);
            let n_kv = (k_sh[0] / dh.max(1)).max(1);
            let is_full = !has_v || dh >= 512;
            let ls_name = format!("{lp}.layer_scalar");
            let layer_scalar = if src.has_tensor(&ls_name) {
                src.load_f32(&ls_name)?.first().copied().unwrap_or(1.0)
            } else {
                1.0
            };
            layers.push(Gemma4Layer {
                is_full,
                n_head,
                n_kv,
                dh,
                in_ln: src.load_f32_dev(&format!("{lp}.input_layernorm.weight"))?,
                post_attn_ln: src.load_f32_dev(&format!("{lp}.post_attention_layernorm.weight"))?,
                pre_ff_ln: src.load_f32_dev(&format!("{lp}.pre_feedforward_layernorm.weight"))?,
                post_ff_ln: src.load_f32_dev(&format!("{lp}.post_feedforward_layernorm.weight"))?,
                layer_scalar,
                q: src.load_linear_gpu(&format!("{lp}.self_attn.q_proj.weight"), None, fmt)?,
                k: src.load_linear_gpu(&format!("{lp}.self_attn.k_proj.weight"), None, fmt)?,
                v: if has_v {
                    Some(src.load_linear_gpu(&v_name, None, fmt)?)
                } else {
                    None
                },
                o: src.load_linear_gpu(&format!("{lp}.self_attn.o_proj.weight"), None, fmt)?,
                qn,
                kn,
                gate: src.load_linear_gpu(&format!("{lp}.mlp.gate_proj.weight"), None, fmt)?,
                up: src.load_linear_gpu(&format!("{lp}.mlp.up_proj.weight"), None, fmt)?,
                down: src.load_linear_gpu(&format!("{lp}.mlp.down_proj.weight"), None, fmt)?,
            });
        }
        let final_norm = src.load_f32_dev("model.norm.weight")?;
        let vb = "text_embedding_projection.video_aggregate_embed.bias";
        let video_proj = src.load_linear_gpu(
            "text_embedding_projection.video_aggregate_embed.weight",
            if src.has_tensor(vb) { Some(vb) } else { None },
            LinearFormat::Q8_0,
        )?;
        let aw = "text_embedding_projection.audio_aggregate_embed.weight";
        let ab = "text_embedding_projection.audio_aggregate_embed.bias";
        let audio_proj = if src.has_tensor(aw) {
            Some(src.load_linear_gpu(aw, if src.has_tensor(ab) { Some(ab) } else { None }, LinearFormat::Q8_0)?)
        } else {
            None
        };
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        Ok(Self {
            hidden_size,
            num_layers,
            eps: 1e-6,
            st_path: path.to_path_buf(),
            embed_offset,
            embed_dtype_bytes,
            embed_is_bf16,
            vocab_size,
            layers,
            final_norm,
            video_proj,
            audio_proj,
            embedded_tokenizer_json,
            stream,
        })
    }

    fn lookup_embeddings(&self, ids: &[i32]) -> Result<Vec<f32>> {
        let d = self.hidden_size;
        let scale = (d as f32).sqrt();
        let row_bytes = d * self.embed_dtype_bytes;
        let mut f = File::open(&self.st_path)?;
        let mut raw = vec![0u8; row_bytes];
        let mut out = vec![0.0f32; ids.len() * d];
        for (ti, &id) in ids.iter().enumerate() {
            let uid = (id.max(0) as usize).min(self.vocab_size.saturating_sub(1));
            f.seek(SeekFrom::Start(self.embed_offset + (uid * row_bytes) as u64))?;
            f.read_exact(&mut raw)?;
            let dst = &mut out[ti * d..(ti + 1) * d];
            if self.embed_dtype_bytes == 2 {
                for j in 0..d {
                    let bits = u16::from_le_bytes([raw[2 * j], raw[2 * j + 1]]);
                    let val = if self.embed_is_bf16 { bf16_to_f32(bits) } else { f16_to_f32(bits) };
                    dst[j] = val * scale;
                }
            } else {
                for j in 0..d {
                    dst[j] = f32::from_le_bytes([raw[4 * j], raw[4 * j + 1], raw[4 * j + 2], raw[4 * j + 3]]) * scale;
                }
            }
        }
        Ok(out)
    }

    pub fn encode_video_audio_projections(&self, ids: &[i32]) -> Result<(Vec<f32>, Option<Vec<f32>>, usize)> {
        let seq = ids.len().max(1);
        let d = self.hidden_size;
        let s = self.stream;
        let n_states = self.num_layers + 1;
        let emb_host = self.lookup_embeddings(ids)?;
        let mut all_states: Vec<Vec<f32>> = Vec::with_capacity(n_states);
        all_states.push(emb_host.clone());

        let max_q = self.layers.iter().map(|l| l.n_head * l.dh).max().unwrap_or(8192);
        let max_kv = self.layers.iter().map(|l| l.n_kv * l.dh).max().unwrap_or(2048);
        let max_ff = self.layers.iter().map(|l| l.gate.n_out).max().unwrap_or(15360);
        let max_k = d.max(max_q).max(max_ff).max(d * n_states);

        let mut d_h = dev_alloc(seq * d * 4)?;
        let d_norm = dev_alloc(seq * d * 4)?;
        let d_q = dev_alloc(seq * max_q * 4)?;
        let d_k = dev_alloc(seq * max_kv * 4)?;
        let d_v = dev_alloc(seq * max_kv * 4)?;
        let mut d_a = dev_alloc(seq * max_q * 4)?;
        let d_proj = dev_alloc(seq * d * 4)?;
        let d_g = dev_alloc(seq * max_ff * 4)?;
        let d_u = dev_alloc(seq * max_ff * 4)?;
        let d_xq = dev_alloc(seq * (max_k / 32) * 40 + 64)?;

        dev_copy_from(&mut d_h, unsafe { std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, emb_host.len() * 4) }, Some(s))?;

        let mut q_h = vec![0.0f32; seq * max_q];
        let mut k_h = vec![0.0f32; seq * max_kv];
        let mut v_h = vec![0.0f32; seq * max_kv];
        let mut a_h = vec![0.0f32; seq * max_q];
        let mut h_host = vec![0.0f32; seq * d];

        for (li, l) in self.layers.iter().enumerate() {
            let q_dim = l.n_head * l.dh;
            let kv_dim = l.n_kv * l.dh;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_h.ptr as *const f32, l.in_ln.ptr as *const f32, d_norm.ptr as *mut f32, d as i32, seq as i32, self.eps, 0.0);
            }
            l.q.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_q.ptr as *mut f32, seq)?;
            l.k.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_k.ptr as *mut f32, seq)?;
            if let Some(ref vp) = l.v {
                vp.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_v.ptr as *mut f32, seq)?;
            }
            unsafe { rad_hip::hipStreamSynchronize(s) };
            dev_copy_to_host(&d_q, unsafe { std::slice::from_raw_parts_mut(q_h.as_mut_ptr() as *mut u8, seq * q_dim * 4) })?;
            dev_copy_to_host(&d_k, unsafe { std::slice::from_raw_parts_mut(k_h.as_mut_ptr() as *mut u8, seq * kv_dim * 4) })?;
            if l.v.is_some() {
                dev_copy_to_host(&d_v, unsafe { std::slice::from_raw_parts_mut(v_h.as_mut_ptr() as *mut u8, seq * kv_dim * 4) })?;
            } else {
                v_h[..seq * kv_dim].copy_from_slice(&k_h[..seq * kv_dim]);
            }
            rmsnorm_head_inplace(&mut q_h[..seq * q_dim], Some(&l.qn), seq, l.n_head, l.dh, self.eps);
            rmsnorm_head_inplace(&mut k_h[..seq * kv_dim], Some(&l.kn), seq, l.n_kv, l.dh, self.eps);
            rmsnorm_head_inplace(&mut v_h[..seq * kv_dim], None, seq, l.n_kv, l.dh, self.eps);
            let (theta, partial, swa) = if l.is_full {
                (1_000_000.0, 0.25, None)
            } else {
                (10_000.0, 1.0, Some(1024usize))
            };
            apply_gemma4_rope(&mut q_h[..seq * q_dim], seq, l.n_head, l.dh, theta, partial);
            apply_gemma4_rope(&mut k_h[..seq * kv_dim], seq, l.n_kv, l.dh, theta, partial);
            causal_gqa_f32(&q_h[..seq * q_dim], &k_h[..seq * kv_dim], &v_h[..seq * kv_dim], &mut a_h[..seq * q_dim], seq, l.n_head, l.n_kv, l.dh, swa);
            dev_copy_from(&mut d_a, unsafe { std::slice::from_raw_parts(a_h.as_ptr() as *const u8, seq * q_dim * 4) }, Some(s))?;

            l.o.matmul(s, d_a.ptr as *const f32, d_xq.ptr, d_proj.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_proj.ptr as *const f32, l.post_attn_ln.ptr as *const f32, d_proj.ptr as *mut f32, d as i32, seq as i32, self.eps, 0.0);
                ops::rad_vec_add(s, d_h.ptr as *const f32, d_proj.ptr as *const f32, d_h.ptr as *mut f32, (seq * d) as i32);
                ops_ext::rad_llm_rmsnorm(s, d_h.ptr as *const f32, l.pre_ff_ln.ptr as *const f32, d_norm.ptr as *mut f32, d as i32, seq as i32, self.eps, 0.0);
            }
            let ff = l.gate.n_out;
            l.gate.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_g.ptr as *mut f32, seq)?;
            l.up.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_u.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, d_g.ptr as *const f32, d_u.ptr as *const f32, d_g.ptr as *mut f32, std::ptr::null_mut(), ff as i32, seq as i32, 1, 0);
            }
            l.down.matmul(s, d_g.ptr as *const f32, d_xq.ptr, d_proj.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_proj.ptr as *const f32, l.post_ff_ln.ptr as *const f32, d_proj.ptr as *mut f32, d as i32, seq as i32, self.eps, 0.0);
                ops::rad_vec_add(s, d_h.ptr as *const f32, d_proj.ptr as *const f32, d_h.ptr as *mut f32, (seq * d) as i32);
                rad_hip::hipStreamSynchronize(s);
            }
            dev_copy_to_host(&d_h, unsafe { std::slice::from_raw_parts_mut(h_host.as_mut_ptr() as *mut u8, seq * d * 4) })?;
            if (l.layer_scalar - 1.0).abs() > 1e-7 {
                for x in &mut h_host {
                    *x *= l.layer_scalar;
                }
                dev_copy_from(&mut d_h, unsafe { std::slice::from_raw_parts(h_host.as_ptr() as *const u8, seq * d * 4) }, Some(s))?;
            }
            if li + 1 == self.num_layers {
                unsafe {
                    ops_ext::rad_llm_rmsnorm(s, d_h.ptr as *const f32, self.final_norm.ptr as *const f32, d_norm.ptr as *mut f32, d as i32, seq as i32, self.eps, 0.0);
                    rad_hip::hipStreamSynchronize(s);
                }
                let mut normed_last = vec![0.0f32; seq * d];
                dev_copy_to_host(&d_norm, unsafe { std::slice::from_raw_parts_mut(normed_last.as_mut_ptr() as *mut u8, seq * d * 4) })?;
                all_states.push(normed_last);
            } else {
                all_states.push(h_host.clone());
            }
        }

        let flat_dim = d * n_states;
        let mut flat = vec![0.0f32; seq * flat_dim];
        for li in 0..n_states {
            let st = &all_states[li];
            for t in 0..seq {
                let row = &st[t * d..(t + 1) * d];
                let mut ss = 0.0f64;
                for &v in row {
                    ss += (v as f64) * (v as f64);
                }
                let inv = (ss / (d as f64) + 1e-6).powf(-0.5) as f32;
                let dst_t = t * flat_dim;
                for c in 0..d {
                    flat[dst_t + c * n_states + li] = row[c] * inv;
                }
            }
        }

        let v_dim = self.video_proj.n_out;
        let v_scale = ((v_dim as f32) / (d as f32)).sqrt();
        let v_in: Vec<f32> = flat.iter().map(|&x| x * v_scale).collect();
        let mut d_flat = dev_alloc(seq * flat_dim * 4)?;
        let d_vout = dev_alloc(seq * v_dim * 4)?;
        dev_copy_from(&mut d_flat, unsafe { std::slice::from_raw_parts(v_in.as_ptr() as *const u8, v_in.len() * 4) }, Some(s))?;
        self.video_proj.matmul(s, d_flat.ptr as *const f32, d_xq.ptr, d_vout.ptr as *mut f32, seq)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut v_out = vec![0.0f32; seq * v_dim];
        dev_copy_to_host(&d_vout, unsafe { std::slice::from_raw_parts_mut(v_out.as_mut_ptr() as *mut u8, v_out.len() * 4) })?;

        let a_out = if let Some(ref ap) = self.audio_proj {
            let a_dim = ap.n_out;
            let a_scale = ((a_dim as f32) / (d as f32)).sqrt();
            let a_in: Vec<f32> = flat.iter().map(|&x| x * a_scale).collect();
            let d_aout = dev_alloc(seq * a_dim * 4)?;
            dev_copy_from(&mut d_flat, unsafe { std::slice::from_raw_parts(a_in.as_ptr() as *const u8, a_in.len() * 4) }, Some(s))?;
            ap.matmul(s, d_flat.ptr as *const f32, d_xq.ptr, d_aout.ptr as *mut f32, seq)?;
            unsafe { rad_hip::hipStreamSynchronize(s) };
            let mut ao = vec![0.0f32; seq * a_dim];
            dev_copy_to_host(&d_aout, unsafe { std::slice::from_raw_parts_mut(ao.as_mut_ptr() as *mut u8, ao.len() * 4) })?;
            Some(ao)
        } else {
            None
        };

        Ok((v_out, a_out, seq))
    }
}
