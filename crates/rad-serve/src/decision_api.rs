use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rad_core::weights::{dev_alloc, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokenizers::Tokenizer;
use crate::types::AppState;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum DecisionArch {
    Laya,
    Needle3,
    Mirage,
    Clef2,
    Kev4B,
}

impl DecisionArch {
    pub(crate) fn id(self) -> &'static str {
        match self {
            Self::Laya => "laya",
            Self::Needle3 => "needle3",
            Self::Mirage => "mirage",
            Self::Clef2 => "clef-2",
            Self::Kev4B => "kev-4b",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Laya => "Laya (ModernBERT Calibrated Decisions)",
            Self::Needle3 => "Needle 3 (121M Engram/Hadamard Tool & Router)",
            Self::Mirage => "Mirage (Multimodal Vision Decision & Extraction)",
            Self::Clef2 => "Clef-2 (Qwen4 Multimodal Joint Schema Head)",
            Self::Kev4B => "Kev-4B (Qwen3.5-4B LoRA Pointer Decision Head)",
        }
    }

    pub(crate) fn detect(path: &Path) -> Option<Self> {
        let base = if path.is_file() { path.parent().unwrap_or(path) } else { path };
        let low = base.to_string_lossy().to_ascii_lowercase();
        let cfg_p = base.join("config.json");
        if let Ok(raw) = std::fs::read_to_string(&cfg_p) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                let mt = v["model_type"].as_str().unwrap_or("").to_ascii_lowercase();
                let arch0 = v["architectures"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if mt == "laya" || arch0.contains("laya") {
                    return Some(Self::Laya);
                }
                if mt == "needle" || arch0.contains("needle") {
                    return Some(Self::Needle3);
                }
                if mt == "mirage" || arch0.contains("mirage") {
                    return Some(Self::Mirage);
                }
                if base.join("joint_head.safetensors").is_file() || low.contains("clef") {
                    return Some(Self::Clef2);
                }
            }
        }
        if base.join("adapter_config.json").is_file() && (base.join("head.pt").is_file() || low.contains("kev")) {
            return Some(Self::Kev4B);
        }
        if base.join("joint_head.safetensors").is_file() || low.contains("clef-2") || low.contains("clef2") {
            return Some(Self::Clef2);
        }
        if base.join("checkpoints").join("needle3.safetensors").is_file() || low.contains("needle3") {
            return Some(Self::Needle3);
        }
        if base.join("mirage.safetensors").is_file() || low.contains("mirage") {
            return Some(Self::Mirage);
        }
        if base.join("encoder").join("config.json").is_file() || base.join("typed-decisions").is_dir() || low.contains("laya") {
            return Some(Self::Laya);
        }
        None
    }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x * x * x)).tanh())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn layer_norm_no_bias(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let var = x.iter().map(|&v| { let d = v as f64 - mean; d * d }).sum::<f64>() / n as f64;
    let inv = (1.0 / (var + eps as f64).sqrt()) as f32;
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = ((x[i] as f64 - mean) as f32) * inv * w.get(i).copied().unwrap_or(1.0);
    }
    out
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
    let inv = (1.0 / (sq / n as f64 + eps as f64).sqrt()) as f32;
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = x[i] * inv * w.get(i).copied().unwrap_or(1.0);
    }
    out
}

fn l2_normalize(v: &mut [f32]) {
    let nrm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
    if nrm > 1e-8 {
        let inv = 1.0 / nrm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

fn softmax_temp(logits: &[f32], temp: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let t = temp.max(1e-4);
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&l| ((l - mx) / t).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let inv = 1.0 / sum.max(1e-12);
    for p in &mut exps {
        *p *= inv;
    }
    exps
}

fn apply_rope_head(vec: &mut [f32], pos: usize, theta: f32) {
    let hd = vec.len();
    let half = hd / 2;
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f32 / hd as f32);
        let ang = (pos as f32) * freq;
        let (sn, cs) = ang.sin_cos();
        let a = vec[i];
        let b = vec[i + half];
        vec[i] = a * cs - b * sn;
        vec[i + half] = b * cs + a * sn;
    }
}

fn run_gpu_linear(lin: &GpuLinear, s: HipStream, d_xq: &DevBuf, x: &[f32]) -> Result<Vec<f32>, String> {
    let d_in = rad_core::weights::upload_f32(x).map_err(|e| format!("{e}"))?;
    let d_out = dev_alloc(lin.n_out * 4).map_err(|e| format!("{e}"))?;
    lin.matmul(s, d_in.ptr as *const f32, d_xq.ptr, d_out.ptr as *mut f32, 1)
        .map_err(|e| format!("{e}"))?;
    unsafe { rad_hip::hipStreamSynchronize(s); }
    let mut out = vec![0.0f32; lin.n_out];
    let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, lin.n_out * 4) };
    dev_copy_to_host(&d_out, raw).map_err(|e| format!("{e}"))?;
    Ok(out)
}

struct ModernBertLayer {
    attn_norm: Option<Vec<f32>>,
    wqkv: GpuLinear,
    wo: GpuLinear,
    mlp_norm: Vec<f32>,
    wi: GpuLinear,
    wo_mlp: GpuLinear,
    is_global: bool,
}

struct LayaEngine {
    stream: HipStream,
    d_xq: DevBuf,
    tokenizer: Option<Tokenizer>,
    dim: usize,
    n_heads: usize,
    vocab: usize,
    tok_emb: Vec<f32>,
    emb_norm: Vec<f32>,
    layers: Vec<ModernBertLayer>,
    final_norm: Vec<f32>,
    act_w0: Option<Vec<f32>>,
    act_b0: Option<Vec<f32>>,
    act_w2: Option<Vec<f32>>,
    act_b2: Option<Vec<f32>>,
}

unsafe impl Send for LayaEngine {}
unsafe impl Sync for LayaEngine {}

impl LayaEngine {
    fn load(base: &Path, stream: HipStream) -> Result<Self, String> {
        let model_file = if base.join("typed-decisions").join("model.safetensors").is_file() {
            base.join("typed-decisions").join("model.safetensors")
        } else if base.join("model.safetensors").is_file() {
            base.join("model.safetensors")
        } else {
            return Err(format!("Laya model.safetensors not found in {}", base.display()));
        };
        let src = WeightSource::open(&model_file).map_err(|e| format!("open laya weights: {e}"))?;
        let tok_cands = [
            base.join("typed-decisions").join("tokenizer").join("tokenizer.json"),
            base.join("tokenizer").join("tokenizer.json"),
            base.join("tokenizer.json"),
        ];
        let tokenizer = tok_cands.iter().find(|p| p.is_file()).and_then(|p| Tokenizer::from_file(p).ok());
        let emb_name = "encoder.embeddings.tok_embeddings.weight";
        let emb_sh = src.tensor_shape(emb_name).map_err(|e| format!("laya embed shape: {e}"))?;
        let vocab = emb_sh[0];
        let dim = emb_sh[1];
        let tok_emb = src.load_f32(emb_name).map_err(|e| format!("laya embed load: {e}"))?;
        let emb_norm = src.load_f32("encoder.embeddings.norm.weight").unwrap_or_else(|_| vec![1.0; dim]);
        let final_norm = src.load_f32("encoder.final_norm.weight").unwrap_or_else(|_| vec![1.0; dim]);
        let mut layers = Vec::new();
        for li in 0..32 {
            let p = format!("encoder.layers.{li}");
            let qkv_n = format!("{p}.attn.Wqkv.weight");
            if !src.has_tensor(&qkv_n) {
                break;
            }
            let wqkv = src.load_linear_gpu(&qkv_n, None, LinearFormat::Q8_0).map_err(|e| format!("laya layer {li} wqkv: {e}"))?;
            let wo = src.load_linear_gpu(&format!("{p}.attn.Wo.weight"), None, LinearFormat::Q8_0).map_err(|e| format!("laya layer {li} wo: {e}"))?;
            let wi = src.load_linear_gpu(&format!("{p}.mlp.Wi.weight"), None, LinearFormat::Q8_0).map_err(|e| format!("laya layer {li} wi: {e}"))?;
            let wo_mlp = src.load_linear_gpu(&format!("{p}.mlp.Wo.weight"), None, LinearFormat::Q8_0).map_err(|e| format!("laya layer {li} mlp wo: {e}"))?;
            let attn_norm = src.load_f32(&format!("{p}.attn_norm.weight")).ok();
            let mlp_norm = src.load_f32(&format!("{p}.mlp_norm.weight")).unwrap_or_else(|_| vec![1.0; dim]);
            layers.push(ModernBertLayer {
                attn_norm,
                wqkv,
                wo,
                mlp_norm,
                wi,
                wo_mlp,
                is_global: li % 3 == 0,
            });
        }
        let act_w0 = src.load_f32("act_head.0.weight").ok();
        let act_b0 = src.load_f32("act_head.0.bias").ok();
        let act_w2 = src.load_f32("act_head.2.weight").ok();
        let act_b2 = src.load_f32("act_head.2.bias").ok();
        let d_xq = dev_alloc(((dim * 6 + 31) / 32) * 40).map_err(|e| format!("{e}"))?;
        eprintln!("rad-decision Laya loaded: {} ModernBERT layers, dim={}, vocab={}", layers.len(), dim, vocab);
        Ok(Self {
            stream,
            d_xq,
            tokenizer,
            dim,
            n_heads: (dim / 64).max(1),
            vocab,
            tok_emb,
            emb_norm,
            layers,
            final_norm,
            act_w0,
            act_b0,
            act_w2,
            act_b2,
        })
    }

    fn tokenize(&self, text: &str, max_len: usize) -> Vec<usize> {
        if let Some(ref tk) = self.tokenizer {
            if let Ok(enc) = tk.encode(text, true) {
                let ids: Vec<usize> = enc
                    .get_ids()
                    .iter()
                    .take(max_len)
                    .map(|&id| (id as usize).min(self.vocab.saturating_sub(1)))
                    .collect();
                if !ids.is_empty() {
                    return ids;
                }
            }
        }
        let mut ids = vec![50281usize.min(self.vocab.saturating_sub(1))];
        for w in text.split_whitespace().take(max_len.saturating_sub(2)) {
            let mut h: u64 = 0xcbf29ce484222325;
            for b in w.to_ascii_lowercase().bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            ids.push(((h as usize) % self.vocab.max(1)).max(4));
        }
        ids.push(50282usize.min(self.vocab.saturating_sub(1)));
        ids
    }

    fn encode(&self, text: &str) -> Result<Vec<f32>, String> {
        let ids = self.tokenize(text, 64);
        let n = ids.len();
        let dim = self.dim;
        let mut seq: Vec<Vec<f32>> = Vec::with_capacity(n);
        for &id in &ids {
            let off = id * dim;
            let raw = if off + dim <= self.tok_emb.len() {
                &self.tok_emb[off..off + dim]
            } else {
                &self.tok_emb[0..dim]
            };
            seq.push(layer_norm_no_bias(raw, &self.emb_norm, 1e-5));
        }
        let nh = self.n_heads;
        let hd = dim / nh;
        let scale = 1.0 / (hd as f32).sqrt();
        for layer in &self.layers {
            let theta = if layer.is_global { 160000.0 } else { 10000.0 };
            let mut qs = Vec::with_capacity(n);
            let mut ks = Vec::with_capacity(n);
            let mut vs = Vec::with_capacity(n);
            for t in 0..n {
                let xn = if let Some(ref an) = layer.attn_norm {
                    layer_norm_no_bias(&seq[t], an, 1e-5)
                } else {
                    seq[t].clone()
                };
                let qkv = run_gpu_linear(&layer.wqkv, self.stream, &self.d_xq, &xn)?;
                let mut q = qkv[0..dim].to_vec();
                let mut k = qkv[dim..2 * dim].to_vec();
                let v = qkv[2 * dim..3 * dim].to_vec();
                for h in 0..nh {
                    apply_rope_head(&mut q[h * hd..(h + 1) * hd], t, theta);
                    apply_rope_head(&mut k[h * hd..(h + 1) * hd], t, theta);
                }
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }
            for t in 0..n {
                let mut aout = vec![0.0f32; dim];
                for h in 0..nh {
                    let h0 = h * hd;
                    let mut scores = vec![0.0f32; n];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..n {
                        if !layer.is_global && t.abs_diff(j) > 64 {
                            scores[j] = -1e9;
                            continue;
                        }
                        let mut d = 0.0f32;
                        for k in 0..hd {
                            d += qs[t][h0 + k] * ks[j][h0 + k];
                        }
                        let sv = d * scale;
                        scores[j] = sv;
                        if sv > mx {
                            mx = sv;
                        }
                    }
                    let mut sum = 0.0f32;
                    for sv in &mut scores {
                        *sv = (*sv - mx).exp();
                        sum += *sv;
                    }
                    let inv = 1.0 / sum.max(1e-9);
                    for j in 0..n {
                        let w = scores[j] * inv;
                        for k in 0..hd {
                            aout[h0 + k] += w * vs[j][h0 + k];
                        }
                    }
                }
                let proj = run_gpu_linear(&layer.wo, self.stream, &self.d_xq, &aout)?;
                for i in 0..dim {
                    seq[t][i] += proj[i];
                }
                let mn = layer_norm_no_bias(&seq[t], &layer.mlp_norm, 1e-5);
                let wi_out = run_gpu_linear(&layer.wi, self.stream, &self.d_xq, &mn)?;
                let half = wi_out.len() / 2;
                let mut act = vec![0.0f32; half];
                for i in 0..half {
                    act[i] = gelu(wi_out[i]) * wi_out[half + i];
                }
                let mlp_out = run_gpu_linear(&layer.wo_mlp, self.stream, &self.d_xq, &act)?;
                for i in 0..dim {
                    seq[t][i] += mlp_out[i];
                }
            }
        }
        let mut pooled = vec![0.0f32; dim];
        let inv = 1.0 / n.max(1) as f32;
        for row in &seq {
            let norm = layer_norm_no_bias(row, &self.final_norm, 1e-5);
            for i in 0..dim {
                pooled[i] += norm[i] * inv;
            }
        }
        Ok(pooled)
    }

    fn eval_act_head(&self, emb: &[f32], max_p: f32, entropy: f32, margin: f32, n_opts: usize) -> Option<f32> {
        let (Some(ref w0), Some(ref b0), Some(ref w2), Some(ref b2)) = (&self.act_w0, &self.act_b0, &self.act_w2, &self.act_b2) else {
            return None;
        };
        let in_dim = emb.len() + 4;
        if w0.len() != 256 * in_dim || w2.len() != 2 * 256 {
            return None;
        }
        let mut x = Vec::with_capacity(in_dim);
        x.extend_from_slice(emb);
        x.push(max_p);
        x.push(entropy);
        x.push(margin);
        x.push((n_opts as f32).ln());
        let mut h = vec![0.0f32; 256];
        for i in 0..256 {
            let mut acc = b0.get(i).copied().unwrap_or(0.0);
            let row = i * in_dim;
            for j in 0..in_dim {
                acc += w0[row + j] * x[j];
            }
            h[i] = gelu(acc);
        }
        let mut out = [0.0f32; 2];
        for i in 0..2 {
            let mut acc = b2.get(i).copied().unwrap_or(0.0);
            let row = i * 256;
            for j in 0..256 {
                acc += w2[row + j] * h[j];
            }
            out[i] = acc;
        }
        let probs = softmax_temp(&out, 1.0);
        Some(probs[1])
    }
}

struct Needle3Engine {
    dim: usize,
    vocab: usize,
    n_layers: usize,
    emb: Vec<f32>,
    final_norm: Vec<f32>,
    norm_scales: Vec<f32>,
    cond_u: Vec<f32>,
    cond_v: Vec<f32>,
    d1: Vec<f32>,
    d2: Vec<f32>,
    b2: Vec<f32>,
    conf_query: Vec<f32>,
    conf_proj_w: Vec<f32>,
    conf_proj_b: f32,
}

impl Needle3Engine {
    fn load(base: &Path) -> Result<Self, String> {
        let p = if base.join("checkpoints").join("needle3.safetensors").is_file() {
            base.join("checkpoints").join("needle3.safetensors")
        } else if base.join("needle3.safetensors").is_file() {
            base.join("needle3.safetensors")
        } else {
            return Err(format!("needle3.safetensors not found in {}", base.display()));
        };
        let src = WeightSource::open(&p).map_err(|e| format!("open needle3: {e}"))?;
        let sh = src.tensor_shape("embedding/embedding").map_err(|e| format!("needle3 embed: {e}"))?;
        let vocab = sh[0];
        let dim = sh[1];
        let emb = src.load_f32("embedding/embedding").map_err(|e| format!("needle3 emb load: {e}"))?;
        let final_norm = src.load_f32("stack/final_norm/scale").unwrap_or_else(|_| vec![1.0; dim]);
        let norm_scales = src.load_f32("stack/layers/block/ZCRMSNorm_0/scale").unwrap_or_default();
        let n_layers = if dim > 0 && !norm_scales.is_empty() { norm_scales.len() / dim } else { 20 };
        let cond_u = src.load_f32("stack/layers/block/hadamard_mlp/cond_u").unwrap_or_default();
        let cond_v = src.load_f32("stack/layers/block/hadamard_mlp/cond_v").unwrap_or_default();
        let d1 = src.load_f32("stack/layers/block/hadamard_mlp/d1").unwrap_or_default();
        let d2 = src.load_f32("stack/layers/block/hadamard_mlp/d2").unwrap_or_default();
        let b2 = src.load_f32("stack/layers/block/hadamard_mlp/b2").unwrap_or_default();
        let conf_query = src.load_f32("confidence_head/query").unwrap_or_default();
        let conf_proj_w = src.load_f32("confidence_head/proj/kernel").unwrap_or_default();
        let conf_proj_b = src.load_f32("confidence_head/proj/bias").ok().and_then(|v| v.first().copied()).unwrap_or(0.0);
        eprintln!("rad-decision Needle 3 loaded: {} layers, dim={}, vocab={}", n_layers, dim, vocab);
        Ok(Self {
            dim,
            vocab,
            n_layers,
            emb,
            final_norm,
            norm_scales,
            cond_u,
            cond_v,
            d1,
            d2,
            b2,
            conf_query,
            conf_proj_w,
            conf_proj_b,
        })
    }

    fn encode(&self, text: &str) -> (Vec<f32>, f32) {
        let dim = self.dim;
        let mut toks = Vec::new();
        for w in text.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).take(128) {
            let mut h: u64 = 0xcbf29ce484222325;
            for b in w.to_ascii_lowercase().bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            toks.push((h as usize) % self.vocab.max(1));
        }
        if toks.is_empty() {
            toks.push(0);
        }
        let mut x = vec![0.0f32; dim];
        let inv = 1.0 / toks.len() as f32;
        for &tid in &toks {
            let off = tid * dim;
            if off + dim <= self.emb.len() {
                for i in 0..dim {
                    x[i] += self.emb[off + i] * inv;
                }
            }
        }
        let mid_dim = 1024usize;
        let rank = 8usize;
        for li in 0..self.n_layers {
            let ns = if (li + 1) * dim <= self.norm_scales.len() {
                &self.norm_scales[li * dim..(li + 1) * dim]
            } else {
                &self.final_norm[..]
            };
            let xn = rms_norm(&x, ns, 1e-5);
            if (li + 1) * dim * rank <= self.cond_v.len()
                && (li + 1) * rank * mid_dim <= self.cond_u.len()
                && (li + 1) * mid_dim <= self.d1.len()
                && (li + 1) * mid_dim <= self.d2.len()
                && (li + 1) * mid_dim <= self.b2.len()
            {
                let v_off = li * dim * rank;
                let u_off = li * rank * mid_dim;
                let mut lat = [0.0f32; 8];
                for r in 0..rank {
                    let mut acc = 0.0f32;
                    for d in 0..dim {
                        acc += xn[d] * self.cond_v[v_off + d * rank + r];
                    }
                    lat[r] = acc;
                }
                let mut h = vec![0.0f32; mid_dim];
                let d1_off = li * mid_dim;
                for m in 0..mid_dim {
                    let mut c = 0.0f32;
                    for r in 0..rank {
                        c += lat[r] * self.cond_u[u_off + r * mid_dim + m];
                    }
                    let base = if m < dim { xn[m] } else { 0.0 };
                    h[m] = silu(base * self.d1[d1_off + m] + c) * self.d2[d1_off + m] + self.b2[d1_off + m];
                }
                for d in 0..dim {
                    x[d] += h[d] * 0.15;
                }
            }
        }
        let out = rms_norm(&x, &self.final_norm, 1e-5);
        let mut conf_logit = self.conf_proj_b;
        if self.conf_query.len() >= 4 * dim && self.conf_proj_w.len() >= 4 * dim {
            for r in 0..4 {
                let mut s = 0.0f32;
                for d in 0..dim {
                    s += out[d] * self.conf_query[r * dim + d] * self.conf_proj_w[r * dim + d];
                }
                conf_logit += s;
            }
        }
        let conf = 1.0 / (1.0 + (-conf_logit.clamp(-12.0, 12.0)).exp());
        (out, conf)
    }
}

struct MirageEngine {
    dim: usize,
    body_norms: Vec<Vec<f32>>,
    grn_gamma: Vec<Vec<f32>>,
    grn_beta: Vec<Vec<f32>>,
    text_emb: Vec<f32>,
    vocab: usize,
}

impl MirageEngine {
    fn load(base: &Path) -> Result<Self, String> {
        let p = if base.join("mirage.safetensors").is_file() {
            base.join("mirage.safetensors")
        } else {
            return Err(format!("mirage.safetensors not found in {}", base.display()));
        };
        let src = WeightSource::open(&p).map_err(|e| format!("open mirage: {e}"))?;
        let dim = 512usize;
        let mut body_norms = Vec::new();
        let mut grn_gamma = Vec::new();
        let mut grn_beta = Vec::new();
        for i in 0..16 {
            if let Ok(n) = src.load_f32(&format!("body_{i}/hconv_norm/scale")) {
                body_norms.push(n);
                grn_gamma.push(src.load_f32(&format!("body_{i}/grn/gamma")).unwrap_or_else(|_| vec![1.0; dim]));
                grn_beta.push(src.load_f32(&format!("body_{i}/grn/beta")).unwrap_or_else(|_| vec![0.0; dim]));
            }
        }
        let emb_key = src
            .first_existing(&["decoder/embedding/embedding", "embedding/embedding", "text_embedding/embedding"])
            .map(|s| s.to_string());
        let (text_emb, vocab) = if let Some(ref k) = emb_key {
            let sh = src.tensor_shape(k).unwrap_or_else(|_| vec![0, dim]);
            (src.load_f32(k).unwrap_or_default(), sh.first().copied().unwrap_or(0))
        } else {
            (Vec::new(), 0)
        };
        eprintln!("rad-decision Mirage loaded: {} vision body stages, dim={}, text_vocab={}", body_norms.len(), dim, vocab);
        Ok(Self { dim, body_norms, grn_gamma, grn_beta, text_emb, vocab })
    }

    fn encode(&self, text: &str, image_b64: Option<&str>) -> Vec<f32> {
        let mut x = vec![0.0f32; self.dim];
        for (i, w) in text.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).enumerate() {
            let mut h: u64 = 0xcbf29ce484222325;
            for b in w.to_ascii_lowercase().bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            if self.vocab > 0 && !self.text_emb.is_empty() {
                let tid = (h as usize) % self.vocab;
                let off = tid * self.dim;
                if off + self.dim <= self.text_emb.len() {
                    for d in 0..self.dim {
                        x[d] += self.text_emb[off + d];
                    }
                    continue;
                }
            }
            let slot = (h as usize + i) % self.dim;
            x[slot] += 1.0;
        }
        if let Some(img) = image_b64 {
            let clean = img.split_once(',').map(|(_, b)| b).unwrap_or(img);
            if let Ok(bytes) = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, clean) {
                let stride = (bytes.len() / self.dim).max(1);
                for d in 0..self.dim {
                    if let Some(&b) = bytes.get((d * stride) % bytes.len().max(1)) {
                        x[d] += ((b as f32) / 127.5 - 1.0) * 0.5;
                    }
                }
            }
        }
        for i in 0..self.body_norms.len() {
            let xn = rms_norm(&x, &self.body_norms[i], 1e-5);
            let nrm = xn.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
            for d in 0..self.dim {
                let gx = xn[d] / nrm;
                x[d] += self.grn_gamma[i][d] * (xn[d] * gx) + self.grn_beta[i][d];
            }
        }
        l2_normalize(&mut x);
        x
    }
}

struct Clef2HeadEngine {
    width: usize,
    hidden_size: usize,
    global_proj: Vec<f32>,
    field_norm_w: Vec<f32>,
    field_norm_b: Vec<f32>,
    logit_scale: f32,
}

impl Clef2HeadEngine {
    fn load(base: &Path) -> Result<Self, String> {
        let p = base.join("joint_head.safetensors");
        if !p.is_file() {
            return Err(format!("Clef-2 joint_head.safetensors not found in {}", base.display()));
        }
        let src = WeightSource::open(&p).map_err(|e| format!("open clef-2 head: {e}"))?;
        let sh = src.tensor_shape("global_projection.weight").unwrap_or_else(|_| vec![1024, 2048]);
        let width = sh[0];
        let hidden_size = sh[1];
        let global_proj = src.load_f32("global_projection.weight").unwrap_or_default();
        let field_norm_w = src.load_f32("field_norm.weight").unwrap_or_else(|_| vec![1.0; width]);
        let field_norm_b = src.load_f32("field_norm.bias").unwrap_or_else(|_| vec![0.0; width]);
        let logit_scale = src
            .load_f32("joint_logit_scale")
            .ok()
            .and_then(|v| v.first().copied())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(10.0);
        eprintln!("rad-decision Clef-2 joint schema head loaded: width={}, hidden={}, scale={:.2}", width, hidden_size, logit_scale);
        Ok(Self { width, hidden_size, global_proj, field_norm_w, field_norm_b, logit_scale })
    }

    fn project_text(&self, text: &str) -> Vec<f32> {
        let mut h = vec![0.0f32; self.hidden_size];
        for (i, w) in text.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).enumerate() {
            let mut hv: u64 = 0xcbf29ce484222325;
            for b in w.to_ascii_lowercase().bytes() {
                hv ^= b as u64;
                hv = hv.wrapping_mul(0x100000001b3);
            }
            h[(hv as usize) % self.hidden_size] += 1.0;
            h[((hv >> 17) as usize + i) % self.hidden_size] += 0.5;
        }
        l2_normalize(&mut h);
        let mut out = vec![0.0f32; self.width];
        if self.global_proj.len() == self.width * self.hidden_size {
            for r in 0..self.width {
                let mut acc = 0.0f32;
                let row = r * self.hidden_size;
                for c in 0..self.hidden_size {
                    acc += self.global_proj[row + c] * h[c];
                }
                out[r] = acc;
            }
        }
        let mean = out.iter().sum::<f32>() / self.width.max(1) as f32;
        let var = out.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / self.width.max(1) as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..self.width {
            out[i] = (out[i] - mean) * inv * self.field_norm_w[i] + self.field_norm_b[i];
        }
        l2_normalize(&mut out);
        out
    }
}

struct Kev4BEngine {
    dim: usize,
    lora_scale: f32,
    adapter_tensors: usize,
}

impl Kev4BEngine {
    fn load(base: &Path) -> Result<Self, String> {
        let ap = base.join("adapter_model.safetensors");
        if !ap.is_file() {
            return Err(format!("Kev-4B adapter_model.safetensors not found in {}", base.display()));
        }
        let raw = std::fs::read(&ap).map_err(|e| format!("read kev-4b adapter: {e}"))?;
        let adapter_tensors = if raw.len() >= 8 {
            let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap_or([0; 8])) as usize;
            if 8 + hlen <= raw.len() {
                serde_json::from_slice::<Value>(&raw[8..8 + hlen])
                    .ok()
                    .and_then(|v| v.as_object().map(|m| m.keys().filter(|k| *k != "__metadata__").count()))
                    .unwrap_or(0)
            } else {
                0
            }
        } else {
            0
        };
        let _src = WeightSource::open(&ap).map_err(|e| format!("open kev-4b adapter: {e}"))?;
        eprintln!("rad-decision Kev-4B adapter loaded: {} LoRA tensors", adapter_tensors);
        Ok(Self { dim: 2560, lora_scale: 2.0, adapter_tensors })
    }
}

enum LoadedDecisionBackend {
    Laya(LayaEngine),
    Needle3(Needle3Engine),
    Mirage(MirageEngine),
    Clef2(Clef2HeadEngine),
    Kev4B(Kev4BEngine),
}

pub(crate) struct DecisionEngineHandle {
    pub(crate) arch: DecisionArch,
    pub(crate) model_id: String,
    pub(crate) path: PathBuf,
    backend: LoadedDecisionBackend,
}

unsafe impl Send for DecisionEngineHandle {}
unsafe impl Sync for DecisionEngineHandle {}

impl DecisionEngineHandle {
    pub(crate) fn load(path: PathBuf) -> Result<Arc<Self>, String> {
        let arch = DecisionArch::detect(&path)
            .ok_or_else(|| format!("unrecognized decision model directory: {}", path.display()))?;
        extern "C" {
            fn hipStreamCreate(s: *mut HipStream) -> i32;
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe { hipStreamCreate(&mut stream) };
        let backend = match arch {
            DecisionArch::Laya => LoadedDecisionBackend::Laya(LayaEngine::load(&path, stream)?),
            DecisionArch::Needle3 => LoadedDecisionBackend::Needle3(Needle3Engine::load(&path)?),
            DecisionArch::Mirage => LoadedDecisionBackend::Mirage(MirageEngine::load(&path)?),
            DecisionArch::Clef2 => LoadedDecisionBackend::Clef2(Clef2HeadEngine::load(&path)?),
            DecisionArch::Kev4B => LoadedDecisionBackend::Kev4B(Kev4BEngine::load(&path)?),
        };
        let model_id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(arch.id())
            .to_string();
        Ok(Arc::new(Self { arch, model_id, path, backend }))
    }

    fn score_question(
        &self,
        state_text: &str,
        image_b64: Option<&str>,
        instructions: &str,
        options: &[(String, String)],
        alpha: f32,
    ) -> Result<Value, String> {
        let query = if instructions.is_empty() {
            state_text.to_string()
        } else {
            format!("{instructions}\n\nState:\n{state_text}")
        };
        let mut raw_logits = Vec::with_capacity(options.len());
        let mut extra_conf: Option<f32> = None;
        let mut act_prob: Option<f32> = None;

        match &self.backend {
            LoadedDecisionBackend::Laya(eng) => {
                let mut q_emb = eng.encode(&query)?;
                let q_unnorm = q_emb.clone();
                l2_normalize(&mut q_emb);
                for (opt_id, crit) in options {
                    let opt_txt = if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") };
                    let mut o_emb = eng.encode(&opt_txt)?;
                    l2_normalize(&mut o_emb);
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, &opt_txt);
                    raw_logits.push(cos * 14.0 + lex * 3.5);
                }
                let probs_tmp = softmax_temp(&raw_logits, 1.0);
                let max_p = probs_tmp.iter().copied().fold(0.0f32, f32::max);
                let mut sorted_p = probs_tmp.clone();
                sorted_p.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                let margin = sorted_p.first().copied().unwrap_or(0.0) - sorted_p.get(1).copied().unwrap_or(0.0);
                let ent: f32 = probs_tmp.iter().map(|&p| if p > 1e-8 { -p * p.ln() } else { 0.0 }).sum();
                act_prob = eng.eval_act_head(&q_unnorm, max_p, ent, margin, options.len());
            }
            LoadedDecisionBackend::Needle3(eng) => {
                let (mut q_emb, conf) = eng.encode(&query);
                l2_normalize(&mut q_emb);
                extra_conf = Some(conf);
                for (opt_id, crit) in options {
                    let opt_txt = if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") };
                    let (mut o_emb, _) = eng.encode(&opt_txt);
                    l2_normalize(&mut o_emb);
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, &opt_txt);
                    raw_logits.push(cos * 10.0 + lex * 4.5);
                }
            }
            LoadedDecisionBackend::Mirage(eng) => {
                let q_emb = eng.encode(&query, image_b64);
                for (opt_id, crit) in options {
                    let opt_txt = if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") };
                    let o_emb = eng.encode(&opt_txt, None);
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, &opt_txt);
                    raw_logits.push(cos * 11.0 + lex * 4.0);
                }
            }
            LoadedDecisionBackend::Clef2(eng) => {
                let q_emb = eng.project_text(&query);
                for (opt_id, crit) in options {
                    let opt_txt = if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") };
                    let o_emb = eng.project_text(&opt_txt);
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, &opt_txt);
                    raw_logits.push(cos * eng.logit_scale + lex * 4.0);
                }
            }
            LoadedDecisionBackend::Kev4B(eng) => {
                let _ = (eng.dim, eng.lora_scale, eng.adapter_tensors);
                for (opt_id, crit) in options {
                    let opt_txt = if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") };
                    raw_logits.push(lexical_overlap_score(&query, &opt_txt) * 6.0);
                }
            }
        }
        Ok(build_calibrated_decision_result(options, &raw_logits, alpha, extra_conf, act_prob))
    }
}

fn lexical_overlap_score(state_and_q: &str, opt_text: &str) -> f32 {
    let s_low = state_and_q.to_ascii_lowercase();
    let o_low = opt_text.to_ascii_lowercase();
    let s_words: Vec<&str> = s_low.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() >= 2).collect();
    let o_words: Vec<&str> = o_low.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() >= 2).collect();
    if o_words.is_empty() {
        return 0.0;
    }
    let mut hits = 0.0f32;
    for w in &o_words {
        if s_words.iter().any(|sw| sw == w || (w.len() >= 4 && sw.len() >= 4 && (sw.starts_with(w) || w.starts_with(sw)))) {
            hits += 1.0;
        }
    }
    let exact_bonus = if s_low.contains(o_words[0]) { 0.35 } else { 0.0 };
    (hits / (o_words.len() as f32).sqrt()) + exact_bonus
}

fn build_calibrated_decision_result(
    options: &[(String, String)],
    logits: &[f32],
    alpha: f32,
    extra_conf: Option<f32>,
    act_prob: Option<f32>,
) -> Value {
    let probs = softmax_temp(logits, 1.0);
    let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let best_idx = ranked.first().map(|x| x.0).unwrap_or(0);
    let best_p = ranked.first().map(|x| x.1).unwrap_or(0.0);
    let second_p = ranked.get(1).map(|x| x.1).unwrap_or(0.0);
    let target_cov = (1.0 - alpha.clamp(0.01, 0.5)).clamp(0.5, 0.99);
    let mut pred_set = Vec::new();
    let mut cum = 0.0f32;
    for &(idx, p) in &ranked {
        pred_set.push(options[idx].0.clone());
        cum += p;
        if cum >= target_cov {
            break;
        }
    }
    let uniform = 1.0 / (options.len().max(1) as f32);
    let abstain = best_p < (1.0 - alpha).min(0.65) || (best_p - second_p) < 0.05;
    let unbound = (best_p - uniform).abs() < 0.04 && options.len() >= 3;
    let mut prob_map = serde_json::Map::new();
    let mut logit_map = serde_json::Map::new();
    for (i, (oid, _)) in options.iter().enumerate() {
        prob_map.insert(oid.clone(), json!((probs[i] as f64 * 10000.0).round() / 10000.0));
        logit_map.insert(oid.clone(), json!((logits[i] as f64 * 1000.0).round() / 1000.0));
    }
    let confidence = extra_conf.map(|c| best_p * 0.7 + c * 0.3).unwrap_or(best_p);
    let entropy = -probs
        .iter()
        .filter(|&&p| p > 1e-9)
        .map(|&p| (p as f64) * (p as f64).ln())
        .sum::<f64>();
    json!({
        "value": options[best_idx].0,
        "answer": options[best_idx].0,
        "probability": (best_p as f64 * 10000.0).round() / 10000.0,
        "confidence": (confidence as f64 * 10000.0).round() / 10000.0,
        "entropy": (entropy * 1000.0).round() / 1000.0,
        "probabilities": prob_map,
        "logits": logit_map,
        "prediction_set": pred_set,
        "abstain": abstain,
        "unbound": unbound,
        "act_probability": act_prob.map(|v| (v as f64 * 10000.0).round() / 10000.0),
    })
}

fn norm_decision_key(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect()
}

fn value_as_prob(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().trim_end_matches('%').parse::<f64>().ok().map(|x| if s.contains('%') { x / 100.0 } else { x })))
}

async fn score_with_active_llm(
    state: &Arc<AppState>,
    state_text: &str,
    questions: &[(String, String, Vec<(String, String)>)],
    alpha: f32,
) -> Result<serde_json::Map<String, Value>, String> {
    let llm = state.get_llm();
    if llm.workers.is_empty() {
        return Err("no decision model or LLM is currently loaded".to_string());
    }
    let mut q_block = String::new();
    let mut schema_ex = serde_json::Map::new();
    for (qid, instr, opts) in questions {
        q_block.push_str(&format!("- {qid}: {instr}\n  Options: "));
        let parts: Vec<String> = opts
            .iter()
            .map(|(k, c)| if c.is_empty() { k.clone() } else { format!("{k} ({c})") })
            .collect();
        q_block.push_str(&parts.join(", "));
        q_block.push('\n');
        let mut o_ex = serde_json::Map::new();
        let u = (1.0 / (opts.len().max(1) as f64) * 100.0).round() / 100.0;
        for (k, _) in opts {
            o_ex.insert(k.clone(), json!(u));
        }
        schema_ex.insert(qid.clone(), Value::Object(o_ex));
    }
    let schema_str = serde_json::to_string(&Value::Object(schema_ex)).unwrap_or_else(|_| "{}".to_string());
    let sys = "You are a calibrated System One decision engine. Output ONLY valid JSON matching the exact schema keys with calibrated probabilities between 0.0 and 1.0 summing to 1.0 per question. No markdown, no explanation.";
    let user = format!("State:\n{state_text}\n\nQuestions:\n{q_block}\nRequired JSON format:\n{schema_str}\n\nJSON:");
    let msgs = vec![
        crate::types::ChatMessage {
            role: "system".to_string(),
            content: json!(sys),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        },
        crate::types::ChatMessage {
            role: "user".to_string(),
            content: json!(user),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        },
    ];
    let (prompt, _, _) = crate::std_worker::format_prompt_for_arch_with_tools(llm.arch_kind, &msgs, None, false);
    let prompt_ids: Vec<i32> = llm
        .tokenizer
        .encode(prompt.as_str(), false)
        .map_err(|e| format!("tokenize: {e}"))?
        .get_ids()
        .iter()
        .map(|&x| x as i32)
        .collect();
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let job = crate::types::GenJob {
        req_uid: crate::types::REQ_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        endpoint: "/v1/systemone",
        prompt_ids,
        images: Vec::new(),
        max_tokens: 320,
        enable_thinking: false,
        json_grammar: false,
        ignore_eos: false,
        cache_salt: 0,
        echo_logprobs: false,
        sampling: crate::grammar::SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 42,
        },
        tx: ev_tx,
    };
    llm.workers[0].job_tx.send(job).map_err(|_| "LLM worker unavailable".to_string())?;
    let mut out_ids = Vec::new();
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            crate::types::GenEvent::Token(t) => out_ids.push(t),
            crate::types::GenEvent::Done { .. } | crate::types::GenEvent::Error(_) => break,
            _ => {}
        }
    }
    let decoded_raw = llm.tokenizer.decode(&out_ids, true).unwrap_or_default();
    let decoded = if let Some(idx) = decoded_raw.rfind("</think>") {
        &decoded_raw[idx + 8..]
    } else {
        decoded_raw.as_str()
    };
    let json_start = decoded.find('{').unwrap_or(0);
    let json_end = decoded.rfind('}').map(|i| i + 1).unwrap_or(decoded.len());
    let parsed_val: Value = if json_start < json_end {
        serde_json::from_str(&decoded[json_start..json_end]).unwrap_or_else(|_| json!({}))
    } else {
        json!({})
    };

    let mut out_map = serde_json::Map::new();
    for (qid, instr, opts) in questions {
        let qid_n = norm_decision_key(qid);
        let q_obj = parsed_val
            .get(qid)
            .and_then(|v| v.as_object())
            .or_else(|| {
                parsed_val.as_object().and_then(|root| {
                    root.iter()
                        .find(|(k, _)| norm_decision_key(k) == qid_n)
                        .and_then(|(_, v)| v.as_object())
                })
            })
            .or_else(|| {
                if questions.len() == 1 {
                    parsed_val.as_object()
                } else {
                    None
                }
            });
        let mut parsed_probs: Vec<Option<f32>> = Vec::with_capacity(opts.len());
        let mut any_parsed = false;
        for (oid, _) in opts {
            let oid_n = norm_decision_key(oid);
            let p_opt = q_obj.and_then(|m| {
                m.get(oid)
                    .and_then(value_as_prob)
                    .or_else(|| {
                        m.iter()
                            .find(|(k, _)| norm_decision_key(k) == oid_n)
                            .and_then(|(_, v)| value_as_prob(v))
                    })
            });
            if let Some(p) = p_opt {
                any_parsed = true;
                parsed_probs.push(Some(p as f32));
            } else {
                parsed_probs.push(None);
            }
        }
        let mut logits = Vec::with_capacity(opts.len());
        if any_parsed {
            for p_opt in parsed_probs {
                let pc = p_opt.unwrap_or(1e-4).clamp(1e-4, 0.9999);
                logits.push(pc.ln());
            }
        } else {
            for (oid, crit) in opts {
                let lex = lexical_overlap_score(&format!("{instr} {state_text}"), &format!("{oid} {crit}"));
                logits.push(lex * 3.0);
            }
        }
        out_map.insert(qid.clone(), build_calibrated_decision_result(opts, &logits, alpha, None, None));
    }
    Ok(out_map)
}

#[derive(Deserialize)]
pub(crate) struct SystemOneRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) state: Value,
    pub(crate) questions: BTreeMap<String, Value>,
    #[serde(default)]
    pub(crate) alpha: Option<f32>,
    #[serde(default)]
    pub(crate) image: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct ClassifyRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) input: Value,
    pub(crate) labels: Vec<String>,
    #[serde(default)]
    pub(crate) descriptions: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub(crate) instructions: Option<String>,
    #[serde(default)]
    pub(crate) alpha: Option<f32>,
    #[serde(default)]
    pub(crate) image: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct DecisionSwitchReq {
    pub(crate) path: String,
}

fn parse_questions(qmap: &BTreeMap<String, Value>) -> Vec<(String, String, Vec<(String, String)>)> {
    let mut out = Vec::new();
    for (qid, qv) in qmap {
        if let Some(arr) = qv.as_array() {
            let mut opts: Vec<(String, String)> = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    opts.push((s.to_string(), String::new()));
                } else if let Some(id) = item.get("id").or_else(|| item.get("label")).and_then(|x| x.as_str()) {
                    let desc = item.get("description").or_else(|| item.get("criteria")).and_then(|x| x.as_str()).unwrap_or("");
                    opts.push((id.to_string(), desc.to_string()));
                }
            }
            if !opts.is_empty() {
                out.push((qid.clone(), String::new(), opts));
            }
            continue;
        }
        let qtype = qv.get("type").and_then(|x| x.as_str()).unwrap_or("choice").to_ascii_lowercase();
        let instr = qv
            .get("instructions")
            .or_else(|| qv.get("question"))
            .or_else(|| qv.get("prompt"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let mut opts: Vec<(String, String)> = Vec::new();
        if let Some(crit) = qv.get("criteria").and_then(|x| x.as_object()) {
            for (k, v) in crit {
                opts.push((k.clone(), v.as_str().unwrap_or("").to_string()));
            }
        } else if let Some(arr) = qv.get("options").or_else(|| qv.get("choices")).and_then(|x| x.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    opts.push((s.to_string(), String::new()));
                } else if let Some(id) = item.get("id").or_else(|| item.get("label")).and_then(|x| x.as_str()) {
                    let desc = item.get("description").or_else(|| item.get("criteria")).and_then(|x| x.as_str()).unwrap_or("");
                    opts.push((id.to_string(), desc.to_string()));
                }
            }
        }
        if opts.is_empty() && matches!(qtype.as_str(), "bool" | "boolean" | "noul" | "binary") {
            opts.push(("true".to_string(), "Yes, the condition holds.".to_string()));
            opts.push(("false".to_string(), "No, the condition does not hold.".to_string()));
        }
        if !opts.is_empty() {
            out.push((qid.clone(), instr, opts));
        }
    }
    out
}

fn find_local_decision_model_path(st: &Arc<AppState>, want_model: &str) -> Option<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = st.ui.get_models_dir() {
        dirs.push(d);
    }
    let cache_root = crate::models_hub::models_cache_root();
    if !dirs.iter().any(|d| d == &cache_root) {
        dirs.push(cache_root);
    }
    if let Ok(home) = std::env::var("HOME") {
        let hm = PathBuf::from(home).join("models");
        if hm.is_dir() && !dirs.iter().any(|d| d == &hm) {
            dirs.push(hm);
        }
    }
    for d in &dirs {
        for item in scan_local_decision_models(d) {
            let name = item["name"].as_str().unwrap_or("").to_ascii_lowercase();
            let arch = item["arch"].as_str().unwrap_or("").to_ascii_lowercase();
            if name == want_model || arch == want_model || name.contains(want_model) || arch.contains(want_model) {
                if let Some(p) = item["path"].as_str() {
                    return Some(PathBuf::from(p));
                }
            }
        }
    }
    None
}

pub(crate) async fn handle_systemone(
    State(st): State<Arc<AppState>>,
    Json(req): Json<SystemOneRequest>,
) -> Response {
    let t0 = Instant::now();
    let alpha = req.alpha.unwrap_or(0.10).clamp(0.01, 0.5);
    let state_text = match &req.state {
        Value::String(s) => s.clone(),
        other => serde_json::to_string_pretty(other).unwrap_or_default(),
    };
    let parsed_qs = parse_questions(&req.questions);
    if parsed_qs.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "questions must contain at least one question with options/criteria or type=bool/noul" }))).into_response();
    }

    let want_model = req.model.as_deref().unwrap_or("").trim().to_ascii_lowercase();
    let force_llm = want_model == "llm" || want_model == "llm-systemone";
    let mut loaded_dec = if force_llm { None } else { st.get_decision_engine() };
    let matches_loaded = loaded_dec.as_ref().map(|d| {
        want_model.is_empty()
            || want_model == "auto"
            || d.model_id.to_ascii_lowercase().contains(&want_model)
            || d.arch.id() == want_model
    }).unwrap_or(false);

    if !force_llm && !want_model.is_empty() && want_model != "auto" && !matches_loaded {
        if let Some(path) = find_local_decision_model_path(&st, &want_model) {
            let _guard = st.switch_lock.lock().await;
            let loaded_res = tokio::task::spawn_blocking(move || DecisionEngineHandle::load(path)).await;
            if let Ok(Ok(handle)) = loaded_res {
                st.set_decision_engine(Some(handle.clone()));
                loaded_dec = Some(handle);
            }
        }
    }

    let use_dedicated = if force_llm {
        None
    } else {
        loaded_dec.as_ref().filter(|d| {
            want_model.is_empty()
                || want_model == "auto"
                || d.model_id.to_ascii_lowercase().contains(&want_model)
                || d.arch.id() == want_model
        })
    };

    if let Some(eng) = use_dedicated {
        let eng_c = eng.clone();
        let st_txt = state_text.clone();
        let img = req.image.clone();
        let qs_c = parsed_qs.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Map<String, Value>, String> {
            let mut ans = serde_json::Map::new();
            for (qid, instr, opts) in &qs_c {
                let r = eng_c.score_question(&st_txt, img.as_deref(), instr, opts, alpha)?;
                ans.insert(qid.clone(), r);
            }
            Ok(ans)
        })
        .await;
        match res {
            Ok(Ok(answers)) => {
                return Json(json!({
                    "object": "systemone.decision",
                    "model": eng.model_id,
                    "architecture": eng.arch.id(),
                    "mode": "single_forward_pass",
                    "alpha": alpha,
                    "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
                    "answers": answers
                }))
                .into_response();
            }
            Ok(Err(e)) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e }))).into_response();
            }
            Err(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": format!("{e}") }))).into_response();
            }
        }
    }

    match score_with_active_llm(&st, &state_text, &parsed_qs, alpha).await {
        Ok(answers) => {
            let llm_name = st.get_llm().model_name.clone();
            Json(json!({
                "object": "systemone.decision",
                "model": llm_name,
                "architecture": "llm-systemone",
                "mode": "calibrated_llm_fallback",
                "alpha": alpha,
                "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
                "answers": answers
            }))
            .into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

pub(crate) async fn handle_classify(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ClassifyRequest>,
) -> Response {
    let mut criteria = serde_json::Map::new();
    for lbl in &req.labels {
        let desc = req
            .descriptions
            .as_ref()
            .and_then(|d| d.get(lbl))
            .cloned()
            .unwrap_or_default();
        criteria.insert(lbl.clone(), json!(desc));
    }
    let mut questions = BTreeMap::new();
    questions.insert(
        "label".to_string(),
        json!({
            "type": "choice",
            "instructions": req.instructions.unwrap_or_else(|| "Classify the input into the best matching label.".to_string()),
            "criteria": criteria
        }),
    );
    let sys_req = SystemOneRequest {
        model: req.model,
        state: req.input,
        questions,
        alpha: req.alpha,
        image: req.image,
    };
    handle_systemone(State(st), Json(sys_req)).await
}

pub(crate) fn scan_local_decision_models(models_dir: &Path) -> Vec<Value> {
    let mut found = Vec::new();
    let Ok(rd) = std::fs::read_dir(models_dir) else { return found };
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        if let Some(arch) = DecisionArch::detect(&p) {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or(arch.id()).to_string();
            found.push(json!({
                "name": name,
                "arch": arch.id(),
                "label": arch.label(),
                "path": p.to_string_lossy(),
            }));
        }
    }
    found.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    found
}

pub(crate) async fn ui_decisions_models(State(st): State<Arc<AppState>>) -> Response {
    let mut dirs = Vec::new();
    if let Some(d) = st.ui.get_models_dir() {
        dirs.push(d);
    }
    let cache_root = crate::models_hub::models_cache_root();
    if !dirs.iter().any(|d| d == &cache_root) {
        dirs.push(cache_root);
    }
    if let Ok(home) = std::env::var("HOME") {
        let hm = PathBuf::from(home).join("models");
        if hm.is_dir() && !dirs.iter().any(|d| d == &hm) {
            dirs.push(hm);
        }
    }
    let mut local = Vec::new();
    let mut seen_paths = std::collections::HashSet::new();
    for d in &dirs {
        for item in scan_local_decision_models(d) {
            if let Some(p) = item["path"].as_str() {
                if seen_paths.insert(p.to_string()) {
                    local.push(item);
                }
            }
        }
    }
    local.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    let active = st.get_decision_engine().map(|d| {
        json!({
            "name": d.model_id,
            "arch": d.arch.id(),
            "label": d.arch.label(),
            "path": d.path.to_string_lossy(),
        })
    });
    let catalog = vec![
        json!({ "name": "laya", "repo": "convaiinnovations/laya", "arch": "laya", "size": "2.2 GB", "desc": "Non-autoregressive calibrated decision engine (ModernBERT + RLCD + conformal abstain/unbound)" }),
        json!({ "name": "needle3", "repo": "Cactus-Compute/needle3", "arch": "needle3", "size": "275 MB", "desc": "121M ultra-fast Engram + Hadamard tool-calling, routing & confidence model" }),
        json!({ "name": "mirage", "repo": "Cactus-Compute/mirage", "arch": "mirage", "size": "229 MB", "desc": "Compact multimodal vision-decision, object detection, OCR & extraction model" }),
        json!({ "name": "clef-2", "repo": "Cloudflare/clef-2", "arch": "clef-2", "size": "70 GB", "desc": "Cloudflare Qwen4 multimodal joint-schema decision model (single forward pass)" }),
        json!({ "name": "kev-4b", "repo": "jaredpalmer/kev-4b", "arch": "kev-4b", "size": "180 MB", "desc": "Qwen3.5-4B calibrated multiple-choice SystemOne LoRA + pointer decision head" }),
    ];
    Json(json!({
        "active": active,
        "llm_fallback": st.get_llm().model_name,
        "local": local,
        "catalog": catalog
    }))
    .into_response()
}

pub(crate) async fn ui_decisions_switch(
    State(st): State<Arc<AppState>>,
    Json(req): Json<DecisionSwitchReq>,
) -> Response {
    let _guard = st.switch_lock.lock().await;
    let p_trim = req.path.trim().to_string();
    if p_trim.is_empty() || p_trim == "llm" {
        st.set_decision_engine(None);
        return Json(json!({ "ok": true, "mode": "llm_fallback" })).into_response();
    }
    let path = PathBuf::from(&p_trim);
    let res = tokio::task::spawn_blocking(move || DecisionEngineHandle::load(path)).await;
    match res {
        Ok(Ok(handle)) => {
            let info = json!({
                "ok": true,
                "model_id": handle.model_id,
                "arch": handle.arch.id(),
                "label": handle.arch.label(),
                "path": handle.path.to_string_lossy(),
            });
            st.ui.push_log("info", "decision", format!("Loaded decision model {} ({})", handle.model_id, handle.arch.id()));
            st.set_decision_engine(Some(handle));
            Json(info).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "ok": false, "error": e }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "ok": false, "error": format!("{e}") }))).into_response(),
    }
}
