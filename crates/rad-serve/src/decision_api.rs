use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rad_core::arch::ops_ext;
use rad_core::arch::standard::StandardLlm;
use rad_core::ops;
use rad_core::pt_loader::PtArchive;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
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
            Self::Laya => "Laya (ModernBERT-Large Jev/SystemOne Calibrated Decisions)",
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
        if base.join("typed-decisions").join("model.safetensors").is_file()
            || base.join("encoder").join("config.json").is_file()
            || low.contains("laya")
        {
            return Some(Self::Laya);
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
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuestionKind {
    Choice,
    Score,
    Noul,
}

impl QuestionKind {
    fn type_id(self) -> usize {
        match self {
            Self::Choice => 0,
            Self::Score => 1,
            Self::Noul => 2,
        }
    }

    fn systemone_name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }

    fn openai_name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "predicate",
        }
    }
}

#[derive(Debug, Clone)]
struct ParsedQuestion {
    id: String,
    kind: QuestionKind,
    instructions: String,
    options: Vec<(String, String)>,
    score_values: Vec<f32>,
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x * x * x)).tanh())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn layer_norm_bias_into(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut sum = 0.0f64;
    for &v in x {
        sum += v as f64;
    }
    let mean = sum / n as f64;
    let mut var = 0.0f64;
    for &v in x {
        let d = v as f64 - mean;
        var += d * d;
    }
    let inv = (1.0 / (var / n as f64 + eps as f64).sqrt()) as f32;
    for i in 0..n {
        out[i] = ((x[i] as f64 - mean) as f32) * inv * w.get(i).copied().unwrap_or(1.0) + b.get(i).copied().unwrap_or(0.0);
    }
}

fn layer_norm_bias(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    layer_norm_bias_into(x, w, b, eps, &mut out);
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

struct LayaScratch {
    d_xq: DevBuf,
    d_h: DevBuf,
    d_x_in: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_aout: DevBuf,
    d_proj: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_act: DevBuf,
    d_wi: DevBuf,
}

fn gpu_linear_from_slice_bias(w: &[f32], bias: Option<&[f32]>, n_out: usize, n_in: usize) -> Result<GpuLinear, String> {
    let mut lin = GpuLinear::from_f32_rows(w, n_out, n_in).map_err(|e| format!("{e}"))?;
    if let Some(b) = bias {
        lin.bias = Some(upload_f32(b).map_err(|e| format!("{e}"))?);
    }
    Ok(lin)
}

fn build_rope_neox_dev(max_len: usize, n_heads: usize, hd: usize, theta: f32) -> Result<(DevBuf, DevBuf), String> {
    let half = hd / 2;
    let mut freqs = vec![0.0f32; half];
    for i in 0..half {
        freqs[i] = 1.0 / theta.powf((2 * i) as f32 / hd as f32);
    }
    let mut cos_tbl = vec![0.0f32; max_len * n_heads * half];
    let mut sin_tbl = vec![0.0f32; max_len * n_heads * half];
    for pos in 0..max_len {
        let pf = pos as f32;
        for h in 0..n_heads {
            let base = (pos * n_heads + h) * half;
            for i in 0..half {
                let (sn, cs) = (pf * freqs[i]).sin_cos();
                cos_tbl[base + i] = cs;
                sin_tbl[base + i] = sn;
            }
        }
    }
    let d_cos = upload_f32(&cos_tbl).map_err(|e| format!("{e}"))?;
    let d_sin = upload_f32(&sin_tbl).map_err(|e| format!("{e}"))?;
    Ok((d_cos, d_sin))
}

struct ModernBertLayer {
    attn_norm: Option<DevBuf>,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    mlp_norm: DevBuf,
    wi_gate: GpuLinear,
    wi_up: GpuLinear,
    wo_mlp: GpuLinear,
    is_global: bool,
}

struct LayaHeadLayer {
    norm1_w: DevBuf,
    norm1_b: DevBuf,
    hq: GpuLinear,
    hk: GpuLinear,
    hv: GpuLinear,
    out_proj: GpuLinear,
    norm2_w: DevBuf,
    norm2_b: DevBuf,
    linear1: GpuLinear,
    linear2: GpuLinear,
}

struct LayaEngine {
    stream: HipStream,
    scratch: std::sync::Mutex<LayaScratch>,
    d_zeros: DevBuf,
    d_rope_local_cos: DevBuf,
    d_rope_local_sin: DevBuf,
    d_rope_global_cos: DevBuf,
    d_rope_global_sin: DevBuf,
    tokenizer: Option<Tokenizer>,
    cls_id: usize,
    sep_id: usize,
    mask_id: usize,
    max_len: usize,
    head_max_len: usize,
    dim: usize,
    n_heads: usize,
    vocab: usize,
    tok_emb: Vec<f32>,
    d_emb_norm: DevBuf,
    layers: Vec<ModernBertLayer>,
    d_final_norm: DevBuf,
    d_type_emb: [DevBuf; 3],
    head_layers: Vec<LayaHeadLayer>,
    d_scorer_ln_w: DevBuf,
    d_scorer_ln_b: DevBuf,
    scorer_fc1_gpu: Option<GpuLinear>,
    scorer_ln_w: Vec<f32>,
    scorer_ln_b: Vec<f32>,
    scorer_fc1_w: Vec<f32>,
    scorer_fc1_b: Vec<f32>,
    scorer_fc2_w: Vec<f32>,
    scorer_fc2_b: f32,
    temperature: [f32; 3],
    temperature_by_options: HashMap<String, f32>,
    act_w0: Option<Vec<f32>>,
    act_b0: Option<Vec<f32>>,
    act_w2: Option<Vec<f32>>,
    act_b2: Option<Vec<f32>>,
}

unsafe impl Send for LayaEngine {}
unsafe impl Sync for LayaEngine {}

fn shared_decision_stream() -> HipStream {
    static STREAM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let ptr = *STREAM.get_or_init(|| {
        let mut s: HipStream = std::ptr::null_mut();
        unsafe {
            let _ = rad_hip::hipStreamCreate(&mut s);
        }
        s as usize
    });
    ptr as HipStream
}

impl Drop for LayaEngine {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                let _ = rad_hip::hipStreamSynchronize(self.stream);
            }
        }
    }
}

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
        let cls_id = tokenizer.as_ref().and_then(|t| t.token_to_id("[CLS]")).map(|x| x as usize).unwrap_or(50281);
        let sep_id = tokenizer.as_ref().and_then(|t| t.token_to_id("[SEP]")).map(|x| x as usize).unwrap_or(50282);
        let mask_id = tokenizer.as_ref().and_then(|t| t.token_to_id("[MASK]")).map(|x| x as usize).unwrap_or(50284);

        let mut max_len = 1024usize;
        let mut head_max_len = 256usize;
        let mut temperature = [1.0f32, 1.0f32, 1.0f32];
        let mut temperature_by_options: HashMap<String, f32> = HashMap::new();
        for cfg_cand in [
            base.join("typed-decisions").join("rl_agent_config.json"),
            base.join("rl_agent_config.json"),
        ] {
            if let Ok(raw) = std::fs::read_to_string(&cfg_cand) {
                if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                    if let Some(ml) = v["max_len"].as_u64() {
                        max_len = (ml as usize).clamp(128, 2048);
                    }
                    if let Some(hml) = v["head_max_len"].as_u64() {
                        head_max_len = (hml as usize).clamp(64, max_len / 2);
                    }
                    if let Some(arr) = v["temperature"].as_array() {
                        for (i, item) in arr.iter().take(3).enumerate() {
                            if let Some(f) = item.as_f64() {
                                if f.is_finite() && f > 0.01 {
                                    temperature[i] = f as f32;
                                }
                            }
                        }
                    }
                    if let Some(obj) = v["temperature_by_options"].as_object() {
                        for (k, val) in obj {
                            if let Some(f) = val.as_f64() {
                                if f.is_finite() && f > 0.01 {
                                    temperature_by_options.insert(k.clone(), f as f32);
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }
        if let Ok(tb) = src.load_f32("temperature") {
            for i in 0..3.min(tb.len()) {
                if tb[i].is_finite() && tb[i] > 0.01 && (temperature[i] - 1.0).abs() < 1e-6 {
                    temperature[i] = tb[i];
                }
            }
        }

        let emb_name = "encoder.embeddings.tok_embeddings.weight";
        let emb_sh = src.tensor_shape(emb_name).map_err(|e| format!("laya embed shape: {e}"))?;
        let vocab = emb_sh[0];
        let dim = emb_sh[1];
        let tok_emb = src.load_f32(emb_name).map_err(|e| format!("laya embed load: {e}"))?;
        let emb_norm_v = src.load_f32("encoder.embeddings.norm.weight").unwrap_or_else(|_| vec![1.0; dim]);
        let final_norm_v = src.load_f32("encoder.final_norm.weight").unwrap_or_else(|_| vec![1.0; dim]);
        let d_emb_norm = upload_f32(&emb_norm_v).map_err(|e| format!("{e}"))?;
        let d_final_norm = upload_f32(&final_norm_v).map_err(|e| format!("{e}"))?;
        let d_zeros = upload_f32(&vec![0.0f32; dim]).map_err(|e| format!("{e}"))?;
        let mut layers = Vec::new();
        let mut max_mlp_half = dim * 3;
        for li in 0..48 {
            let p = format!("encoder.layers.{li}");
            let qkv_n = format!("{p}.attn.Wqkv.weight");
            if !src.has_tensor(&qkv_n) {
                break;
            }
            let qkv_w = src.load_f32(&qkv_n).map_err(|e| format!("laya layer {li} wqkv: {e}"))?;
            let wq = gpu_linear_from_slice_bias(&qkv_w[0..dim * dim], None, dim, dim)?;
            let wk = gpu_linear_from_slice_bias(&qkv_w[dim * dim..2 * dim * dim], None, dim, dim)?;
            let wv = gpu_linear_from_slice_bias(&qkv_w[2 * dim * dim..3 * dim * dim], None, dim, dim)?;
            let wo = src.load_linear_gpu(&format!("{p}.attn.Wo.weight"), None, LinearFormat::Bf16).map_err(|e| format!("laya layer {li} wo: {e}"))?;
            let wi_n = format!("{p}.mlp.Wi.weight");
            let wi_sh = src.tensor_shape(&wi_n).map_err(|e| format!("laya layer {li} wi shape: {e}"))?;
            let wi_half = wi_sh[0] / 2;
            max_mlp_half = max_mlp_half.max(wi_half);
            let wi_w = src.load_f32(&wi_n).map_err(|e| format!("laya layer {li} wi: {e}"))?;
            let wi_gate = gpu_linear_from_slice_bias(&wi_w[0..wi_half * dim], None, wi_half, dim)?;
            let wi_up = gpu_linear_from_slice_bias(&wi_w[wi_half * dim..2 * wi_half * dim], None, wi_half, dim)?;
            let wo_mlp = src.load_linear_gpu(&format!("{p}.mlp.Wo.weight"), None, LinearFormat::Bf16).map_err(|e| format!("laya layer {li} mlp wo: {e}"))?;
            let attn_norm = match src.load_f32(&format!("{p}.attn_norm.weight")) {
                Ok(v) => Some(upload_f32(&v).map_err(|e| format!("{e}"))?),
                Err(_) => None,
            };
            let mlp_norm_v = src.load_f32(&format!("{p}.mlp_norm.weight")).unwrap_or_else(|_| vec![1.0; dim]);
            let mlp_norm = upload_f32(&mlp_norm_v).map_err(|e| format!("{e}"))?;
            layers.push(ModernBertLayer {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                mlp_norm,
                wi_gate,
                wi_up,
                wo_mlp,
                is_global: li % 3 == 0,
            });
        }
        let type_emb_v = src.load_f32("type_emb.weight").unwrap_or_else(|_| vec![0.0; 3 * dim]);
        let zeros_te = vec![0.0f32; dim];
        let d_type_emb = [
            upload_f32(if type_emb_v.len() >= dim { &type_emb_v[0..dim] } else { &zeros_te }).map_err(|e| format!("{e}"))?,
            upload_f32(if type_emb_v.len() >= 2 * dim { &type_emb_v[dim..2 * dim] } else { &zeros_te }).map_err(|e| format!("{e}"))?,
            upload_f32(if type_emb_v.len() >= 3 * dim { &type_emb_v[2 * dim..3 * dim] } else { &zeros_te }).map_err(|e| format!("{e}"))?,
        ];
        let mut head_layers = Vec::new();
        let mut max_head_ff = dim * 4;
        for hi in 0..8 {
            let p = format!("head.layers.{hi}");
            let ip_n = format!("{p}.self_attn.in_proj_weight");
            if !src.has_tensor(&ip_n) {
                break;
            }
            let ip_w = src.load_f32(&ip_n).map_err(|e| format!("laya head {hi} in_proj: {e}"))?;
            let ip_b = src.load_f32(&format!("{p}.self_attn.in_proj_bias")).unwrap_or_else(|_| vec![0.0; 3 * dim]);
            let hq = gpu_linear_from_slice_bias(&ip_w[0..dim * dim], Some(&ip_b[0..dim]), dim, dim)?;
            let hk = gpu_linear_from_slice_bias(&ip_w[dim * dim..2 * dim * dim], Some(&ip_b[dim..2 * dim]), dim, dim)?;
            let hv = gpu_linear_from_slice_bias(&ip_w[2 * dim * dim..3 * dim * dim], Some(&ip_b[2 * dim..3 * dim]), dim, dim)?;
            let out_proj = src.load_linear_gpu(&format!("{p}.self_attn.out_proj.weight"), Some(&format!("{p}.self_attn.out_proj.bias")), LinearFormat::Bf16)
                .map_err(|e| format!("laya head {hi} out_proj: {e}"))?;
            let linear1 = src.load_linear_gpu(&format!("{p}.linear1.weight"), Some(&format!("{p}.linear1.bias")), LinearFormat::Bf16)
                .map_err(|e| format!("laya head {hi} linear1: {e}"))?;
            let linear2 = src.load_linear_gpu(&format!("{p}.linear2.weight"), Some(&format!("{p}.linear2.bias")), LinearFormat::Bf16)
                .map_err(|e| format!("laya head {hi} linear2: {e}"))?;
            max_head_ff = max_head_ff.max(linear1.n_out);
            let norm1_w = upload_f32(&src.load_f32(&format!("{p}.norm1.weight")).unwrap_or_else(|_| vec![1.0; dim])).map_err(|e| format!("{e}"))?;
            let norm1_b = upload_f32(&src.load_f32(&format!("{p}.norm1.bias")).unwrap_or_else(|_| vec![0.0; dim])).map_err(|e| format!("{e}"))?;
            let norm2_w = upload_f32(&src.load_f32(&format!("{p}.norm2.weight")).unwrap_or_else(|_| vec![1.0; dim])).map_err(|e| format!("{e}"))?;
            let norm2_b = upload_f32(&src.load_f32(&format!("{p}.norm2.bias")).unwrap_or_else(|_| vec![0.0; dim])).map_err(|e| format!("{e}"))?;
            head_layers.push(LayaHeadLayer { norm1_w, norm1_b, hq, hk, hv, out_proj, norm2_w, norm2_b, linear1, linear2 });
        }
        let scorer_ln_w = src.load_f32("scorer.0.weight").unwrap_or_else(|_| vec![1.0; dim]);
        let scorer_ln_b = src.load_f32("scorer.0.bias").unwrap_or_else(|_| vec![0.0; dim]);
        let d_scorer_ln_w = upload_f32(&scorer_ln_w).map_err(|e| format!("{e}"))?;
        let d_scorer_ln_b = upload_f32(&scorer_ln_b).map_err(|e| format!("{e}"))?;
        let scorer_fc1_w = src.load_f32("scorer.1.weight").unwrap_or_default();
        let scorer_fc1_b = src.load_f32("scorer.1.bias").unwrap_or_else(|_| vec![0.0; dim]);
        let scorer_fc1_gpu = if scorer_fc1_w.len() == dim * dim {
            gpu_linear_from_slice_bias(&scorer_fc1_w, Some(&scorer_fc1_b), dim, dim).ok()
        } else {
            None
        };
        let scorer_fc2_w = src.load_f32("scorer.3.weight").unwrap_or_default();
        let scorer_fc2_b = src.load_f32("scorer.3.bias").ok().and_then(|v| v.first().copied()).unwrap_or(0.0);
        let act_w0 = src.load_f32("act_head.0.weight").ok();
        let act_b0 = src.load_f32("act_head.0.bias").ok();
        let act_w2 = src.load_f32("act_head.2.weight").ok();
        let act_b2 = src.load_f32("act_head.2.bias").ok();
        let n_heads = (dim / 64).max(1);
        let hd = dim / n_heads;
        let (d_rope_local_cos, d_rope_local_sin) = build_rope_neox_dev(max_len, n_heads, hd, 10000.0)?;
        let (d_rope_global_cos, d_rope_global_sin) = build_rope_neox_dev(max_len, n_heads, hd, 160000.0)?;
        let max_k = dim.max(max_mlp_half).max(max_head_ff);
        let d_xq = dev_alloc(max_len * ((max_k + 31) / 32).max(1) * 40).map_err(|e| format!("{e}"))?;
        let d_h = dev_alloc((max_len * dim * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_x_in = dev_alloc((max_len * dim * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_q = dev_alloc((max_len * dim * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_k = dev_alloc((max_len * dim * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_v = dev_alloc((max_len * dim * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_aout = dev_alloc((max_len * dim * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_proj = dev_alloc((max_len * dim * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_gate = dev_alloc((max_len * max_mlp_half * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_up = dev_alloc((max_len * max_mlp_half * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_act = dev_alloc((max_len * max_mlp_half * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let d_wi = dev_alloc((max_len * max_head_ff * 4).max(4096)).map_err(|e| format!("{e}"))?;
        let scratch = std::sync::Mutex::new(LayaScratch {
            d_xq,
            d_h,
            d_x_in,
            d_q,
            d_k,
            d_v,
            d_aout,
            d_proj,
            d_gate,
            d_up,
            d_act,
            d_wi,
        });
        eprintln!(
            "rad-decision Laya loaded: {} ModernBERT layers, {} head layers, dim={}, vocab={}, max_len={}, scorer={}",
            layers.len(),
            head_layers.len(),
            dim,
            vocab,
            max_len,
            !scorer_fc2_w.is_empty()
        );
        Ok(Self {
            stream,
            scratch,
            d_zeros,
            d_rope_local_cos,
            d_rope_local_sin,
            d_rope_global_cos,
            d_rope_global_sin,
            tokenizer,
            cls_id,
            sep_id,
            mask_id,
            max_len,
            head_max_len,
            dim,
            n_heads,
            vocab,
            tok_emb,
            d_emb_norm,
            layers,
            d_final_norm,
            d_type_emb,
            head_layers,
            d_scorer_ln_w,
            d_scorer_ln_b,
            scorer_fc1_gpu,
            scorer_ln_w,
            scorer_ln_b,
            scorer_fc1_w,
            scorer_fc1_b,
            scorer_fc2_w,
            scorer_fc2_b,
            temperature,
            temperature_by_options,
            act_w0,
            act_b0,
            act_w2,
            act_b2,
        })
    }

    fn encode_raw_ids(&self, text: &str) -> Vec<usize> {
        let clean = text.replace("[MASK]", " ");
        if let Some(ref tk) = self.tokenizer {
            if let Ok(enc) = tk.encode(clean.as_str(), false) {
                return enc
                    .get_ids()
                    .iter()
                    .map(|&id| (id as usize).min(self.vocab.saturating_sub(1)))
                    .collect();
            }
        }
        clean
            .split_whitespace()
            .map(|w| {
                let mut h: u64 = 0xcbf29ce484222325;
                for b in w.to_ascii_lowercase().bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                ((h as usize) % self.vocab.max(1)).max(4)
            })
            .collect()
    }

    fn build_sequence(&self, state: &str, q: &ParsedQuestion) -> (Vec<usize>, Vec<usize>) {
        let ins_str = format!("{} question: {}", q.kind.systemone_name(), q.instructions);
        let mut head_ids = self.encode_raw_ids(&ins_str);
        let mut opt_ids: Vec<Vec<usize>> = Vec::with_capacity(q.options.len());
        for (idx, (oid, crit)) in q.options.iter().enumerate() {
            let rendered = match q.kind {
                QuestionKind::Choice => {
                    if crit.is_empty() { oid.clone() } else { format!("{oid}: {crit}") }
                }
                QuestionKind::Score => {
                    if crit.is_empty() { format!("level {idx}: {oid}") } else { format!("level {idx}: {crit}") }
                }
                QuestionKind::Noul => {
                    if oid == "false" {
                        let d = if crit.is_empty() { "no, the statement does not hold" } else { crit.as_str() };
                        format!("false: {d}")
                    } else {
                        let d = if crit.is_empty() { "yes, the statement holds" } else { crit.as_str() };
                        format!("true: {d}")
                    }
                }
            };
            let mut toks = Vec::with_capacity(49);
            toks.push(self.mask_id);
            for t in self.encode_raw_ids(&format!(" {rendered}")).into_iter().take(48) {
                toks.push(t);
            }
            opt_ids.push(toks);
        }
        let sum_opt: usize = opt_ids.iter().map(|v| v.len()).sum();
        let mut opt_budget = self.head_max_len as isize - sum_opt as isize;
        if opt_budget < 16 {
            let per = ((self.head_max_len.saturating_sub(16)) / opt_ids.len().max(1)).max(4);
            for o in &mut opt_ids {
                o.truncate(per);
            }
            let sum_opt2: usize = opt_ids.iter().map(|v| v.len()).sum();
            opt_budget = self.head_max_len as isize - sum_opt2 as isize;
        }
        head_ids.truncate(opt_budget.max(8) as usize);
        let mut ids = Vec::with_capacity(self.max_len);
        ids.push(self.cls_id);
        ids.extend_from_slice(&head_ids);
        ids.push(self.sep_id);
        let mut markers = Vec::with_capacity(opt_ids.len());
        for o in &opt_ids {
            markers.push(ids.len());
            ids.extend_from_slice(o);
        }
        ids.push(self.sep_id);
        let room = self.max_len.saturating_sub(ids.len() + 1);
        let st_ids = self.encode_raw_ids(state);
        ids.extend(st_ids.into_iter().take(room));
        ids.push(self.sep_id);
        ids.truncate(self.max_len);
        markers.retain(|&m| m < ids.len());
        (ids, markers)
    }

    fn temp_for(&self, kind: QuestionKind, k: usize) -> f32 {
        let bucket = match kind {
            QuestionKind::Noul => "noul:2",
            QuestionKind::Score => if k <= 5 { "score:3-5" } else { "score:6+" },
            QuestionKind::Choice => {
                if k <= 2 { "choice:2" }
                else if k <= 5 { "choice:3-5" }
                else if k <= 10 { "choice:6-10" }
                else { "choice:11+" }
            }
        };
        if let Some(&t) = self.temperature_by_options.get(bucket) {
            return t.max(0.05);
        }
        self.temperature[kind.type_id()].max(0.05)
    }

    fn score_question(&self, state: &str, q: &ParsedQuestion) -> Result<(Vec<f32>, Option<f32>, usize), String> {
        let (ids, markers) = self.build_sequence(state, q);
        let n = ids.len();
        let dim = self.dim;
        if n == 0 || markers.len() != q.options.len() {
            return Err("question options did not fit in Laya context".to_string());
        }
        let s = self.stream;
        let nh = self.n_heads;
        let hd = dim / nh;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut h_init = vec![0.0f32; n * dim];
        for (t, &id) in ids.iter().enumerate() {
            let off = id * dim;
            let raw = if off + dim <= self.tok_emb.len() {
                &self.tok_emb[off..off + dim]
            } else {
                &self.tok_emb[0..dim]
            };
            h_init[t * dim..(t + 1) * dim].copy_from_slice(raw);
        }
        let mut scratch = self.scratch.lock().map_err(|_| "laya scratch poisoned".to_string())?;
        let raw_init = unsafe { std::slice::from_raw_parts(h_init.as_ptr() as *const u8, n * dim * 4) };
        dev_copy_from(&mut scratch.d_x_in, raw_init, Some(s)).map_err(|e| format!("{e}"))?;
        unsafe {
            ops::rad_layernorm_f32(
                s,
                scratch.d_x_in.ptr as *const f32,
                self.d_emb_norm.ptr as *const f32,
                self.d_zeros.ptr as *const f32,
                scratch.d_h.ptr as *mut f32,
                dim as i32,
                n as i32,
                1e-5,
            );
        }
        let mut q_h = Vec::new();
        let mut k_h = Vec::new();
        let mut v_h = Vec::new();
        let mut aout_h = Vec::new();
        let mut wi_h = Vec::new();

        for layer in &self.layers {
            let x_in_ptr = if let Some(ref an) = layer.attn_norm {
                unsafe {
                    ops::rad_layernorm_f32(
                        s,
                        scratch.d_h.ptr as *const f32,
                        an.ptr as *const f32,
                        self.d_zeros.ptr as *const f32,
                        scratch.d_x_in.ptr as *mut f32,
                        dim as i32,
                        n as i32,
                        1e-5,
                    );
                }
                scratch.d_x_in.ptr as *const f32
            } else {
                scratch.d_h.ptr as *const f32
            };
            layer.wq.matmul(s, x_in_ptr, scratch.d_xq.ptr, scratch.d_q.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            layer.wk.matmul(s, x_in_ptr, scratch.d_xq.ptr, scratch.d_k.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            layer.wv.matmul(s, x_in_ptr, scratch.d_xq.ptr, scratch.d_v.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            let (d_cos, d_sin) = if layer.is_global {
                (&self.d_rope_global_cos, &self.d_rope_global_sin)
            } else {
                (&self.d_rope_local_cos, &self.d_rope_local_sin)
            };
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(
                    s,
                    scratch.d_q.ptr as *mut f32,
                    scratch.d_k.ptr as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_cos.ptr as *const f32,
                    d_sin.ptr as *const f32,
                    n as i32,
                    nh as i32,
                    hd as i32,
                    -2.0,
                );
            }
            if layer.is_global || n <= 65 {
                unsafe {
                    ops_ext::rad_flux_bidir_attn(
                        s,
                        scratch.d_q.ptr as *const f32,
                        scratch.d_k.ptr as *const f32,
                        scratch.d_v.ptr as *const f32,
                        scratch.d_aout.ptr as *mut f32,
                        n as i32,
                        nh as i32,
                        hd as i32,
                    );
                }
            } else {
                q_h.resize(n * dim, 0.0);
                k_h.resize(n * dim, 0.0);
                v_h.resize(n * dim, 0.0);
                aout_h.resize(n * dim, 0.0);
                aout_h.fill(0.0);
                unsafe {
                    rad_hip::hipStreamSynchronize(s);
                    dev_copy_to_host(&scratch.d_q, std::slice::from_raw_parts_mut(q_h.as_mut_ptr() as *mut u8, n * dim * 4)).map_err(|e| format!("{e}"))?;
                    dev_copy_to_host(&scratch.d_k, std::slice::from_raw_parts_mut(k_h.as_mut_ptr() as *mut u8, n * dim * 4)).map_err(|e| format!("{e}"))?;
                    dev_copy_to_host(&scratch.d_v, std::slice::from_raw_parts_mut(v_h.as_mut_ptr() as *mut u8, n * dim * 4)).map_err(|e| format!("{e}"))?;
                }
                let q_ref = &q_h[..];
                let k_ref = &k_h[..];
                let v_ref = &v_h[..];
                let n_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8).max(1);
                let chunk_t = (n + n_threads - 1) / n_threads;
                std::thread::scope(|sc| {
                    for (ci, out_chunk) in aout_h.chunks_mut(chunk_t * dim).enumerate() {
                        let t_start = ci * chunk_t;
                        let t_cnt = out_chunk.len() / dim;
                        sc.spawn(move || {
                            let mut scores = vec![0.0f32; 130];
                            for lt in 0..t_cnt {
                                let t = t_start + lt;
                                let q_row = &q_ref[t * dim..(t + 1) * dim];
                                let o_row = &mut out_chunk[lt * dim..(lt + 1) * dim];
                                let j0 = t.saturating_sub(64);
                                let j1 = (t + 65).min(n);
                                let win = j1 - j0;
                                for head in 0..nh {
                                    let h0 = head * hd;
                                    let mut mx = f32::NEG_INFINITY;
                                    for j in j0..j1 {
                                        let k_row = &k_ref[j * dim + h0..j * dim + h0 + hd];
                                        let mut d = 0.0f32;
                                        for kk in 0..hd {
                                            d += q_row[h0 + kk] * k_row[kk];
                                        }
                                        let sv = d * scale;
                                        scores[j - j0] = sv;
                                        if sv > mx {
                                            mx = sv;
                                        }
                                    }
                                    let mut sum = 0.0f32;
                                    for sv in &mut scores[..win] {
                                        *sv = (*sv - mx).exp();
                                        sum += *sv;
                                    }
                                    let inv = 1.0 / sum.max(1e-9);
                                    for j in j0..j1 {
                                        let w = scores[j - j0] * inv;
                                        let v_row = &v_ref[j * dim + h0..j * dim + h0 + hd];
                                        for kk in 0..hd {
                                            o_row[h0 + kk] += w * v_row[kk];
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
                let raw_ao = unsafe { std::slice::from_raw_parts(aout_h.as_ptr() as *const u8, n * dim * 4) };
                dev_copy_from(&mut scratch.d_aout, raw_ao, Some(s)).map_err(|e| format!("{e}"))?;
            }
            layer.wo.matmul(s, scratch.d_aout.ptr as *const f32, scratch.d_xq.ptr, scratch.d_proj.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, scratch.d_h.ptr as *mut f32, scratch.d_proj.ptr as *const f32, dim as i32, n as i32);
                ops::rad_layernorm_f32(
                    s,
                    scratch.d_h.ptr as *const f32,
                    layer.mlp_norm.ptr as *const f32,
                    self.d_zeros.ptr as *const f32,
                    scratch.d_x_in.ptr as *mut f32,
                    dim as i32,
                    n as i32,
                    1e-5,
                );
            }
            layer.wi_gate.matmul(s, scratch.d_x_in.ptr as *const f32, scratch.d_xq.ptr, scratch.d_gate.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            layer.wi_up.matmul(s, scratch.d_x_in.ptr as *const f32, scratch.d_xq.ptr, scratch.d_up.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            let half = layer.wi_gate.n_out;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(
                    s,
                    scratch.d_gate.ptr as *const f32,
                    scratch.d_up.ptr as *const f32,
                    scratch.d_act.ptr as *mut f32,
                    scratch.d_xq.ptr,
                    half as i32,
                    n as i32,
                    1,
                    0,
                );
            }
            layer.wo_mlp.matmul(s, scratch.d_act.ptr as *const f32, scratch.d_xq.ptr, scratch.d_proj.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, scratch.d_h.ptr as *mut f32, scratch.d_proj.ptr as *const f32, dim as i32, n as i32);
            }
        }

        let qt_id = q.kind.type_id().min(2);
        unsafe {
            ops::rad_layernorm_f32(
                s,
                scratch.d_h.ptr as *const f32,
                self.d_final_norm.ptr as *const f32,
                self.d_zeros.ptr as *const f32,
                scratch.d_h.ptr as *mut f32,
                dim as i32,
                n as i32,
                1e-5,
            );
            ops_ext::rad_llm_add_bias(s, scratch.d_h.ptr as *mut f32, self.d_type_emb[qt_id].ptr as *const f32, dim as i32, n as i32);
        }

        for hl in &self.head_layers {
            unsafe {
                ops::rad_layernorm_f32(
                    s,
                    scratch.d_h.ptr as *const f32,
                    hl.norm1_w.ptr as *const f32,
                    hl.norm1_b.ptr as *const f32,
                    scratch.d_x_in.ptr as *mut f32,
                    dim as i32,
                    n as i32,
                    1e-5,
                );
            }
            hl.hq.matmul(s, scratch.d_x_in.ptr as *const f32, scratch.d_xq.ptr, scratch.d_q.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            hl.hk.matmul(s, scratch.d_x_in.ptr as *const f32, scratch.d_xq.ptr, scratch.d_k.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            hl.hv.matmul(s, scratch.d_x_in.ptr as *const f32, scratch.d_xq.ptr, scratch.d_v.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            unsafe {
                ops_ext::rad_flux_bidir_attn(
                    s,
                    scratch.d_q.ptr as *const f32,
                    scratch.d_k.ptr as *const f32,
                    scratch.d_v.ptr as *const f32,
                    scratch.d_aout.ptr as *mut f32,
                    n as i32,
                    nh as i32,
                    hd as i32,
                );
            }
            hl.out_proj.matmul(s, scratch.d_aout.ptr as *const f32, scratch.d_xq.ptr, scratch.d_proj.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, scratch.d_h.ptr as *mut f32, scratch.d_proj.ptr as *const f32, dim as i32, n as i32);
                ops::rad_layernorm_f32(
                    s,
                    scratch.d_h.ptr as *const f32,
                    hl.norm2_w.ptr as *const f32,
                    hl.norm2_b.ptr as *const f32,
                    scratch.d_x_in.ptr as *mut f32,
                    dim as i32,
                    n as i32,
                    1e-5,
                );
            }
            hl.linear1.matmul(s, scratch.d_x_in.ptr as *const f32, scratch.d_xq.ptr, scratch.d_wi.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            let f1_n = n * hl.linear1.n_out;
            wi_h.resize(f1_n, 0.0);
            unsafe {
                rad_hip::hipStreamSynchronize(s);
                dev_copy_to_host(&scratch.d_wi, std::slice::from_raw_parts_mut(wi_h.as_mut_ptr() as *mut u8, f1_n * 4)).map_err(|e| format!("{e}"))?;
            }
            for v in &mut wi_h[..f1_n] {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            let raw_wi = unsafe { std::slice::from_raw_parts(wi_h.as_ptr() as *const u8, f1_n * 4) };
            dev_copy_from(&mut scratch.d_wi, raw_wi, Some(s)).map_err(|e| format!("{e}"))?;
            hl.linear2.matmul(s, scratch.d_wi.ptr as *const f32, scratch.d_xq.ptr, scratch.d_proj.ptr as *mut f32, n).map_err(|e| format!("{e}"))?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, scratch.d_h.ptr as *mut f32, scratch.d_proj.ptr as *const f32, dim as i32, n as i32);
            }
        }

        let k_m = markers.len();
        let mut h = vec![0.0f32; n * dim];
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let raw_h = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, n * dim * 4) };
        dev_copy_to_host(&scratch.d_h, raw_h).map_err(|e| format!("{e}"))?;

        let temp = self.temp_for(q.kind, k_m);
        let mut raw_logits = Vec::with_capacity(k_m);
        if let Some(ref fc1_gpu) = self.scorer_fc1_gpu {
            let mut m_flat = vec![0.0f32; k_m * dim];
            for (mi, &mpos) in markers.iter().enumerate() {
                m_flat[mi * dim..(mi + 1) * dim].copy_from_slice(&h[mpos * dim..(mpos + 1) * dim]);
            }
            let raw_m = unsafe { std::slice::from_raw_parts(m_flat.as_ptr() as *const u8, k_m * dim * 4) };
            dev_copy_from(&mut scratch.d_x_in, raw_m, Some(s)).map_err(|e| format!("{e}"))?;
            unsafe {
                ops::rad_layernorm_f32(
                    s,
                    scratch.d_x_in.ptr as *const f32,
                    self.d_scorer_ln_w.ptr as *const f32,
                    self.d_scorer_ln_b.ptr as *const f32,
                    scratch.d_q.ptr as *mut f32,
                    dim as i32,
                    k_m as i32,
                    1e-5,
                );
            }
            fc1_gpu.matmul(s, scratch.d_q.ptr as *const f32, scratch.d_xq.ptr, scratch.d_proj.ptr as *mut f32, k_m).map_err(|e| format!("{e}"))?;
            unsafe {
                ops::rad_gelu_f32(s, scratch.d_proj.ptr as *mut f32, k_m * dim);
                rad_hip::hipStreamSynchronize(s);
            }
            let mut mid_all = vec![0.0f32; k_m * dim];
            let raw_mid = unsafe { std::slice::from_raw_parts_mut(mid_all.as_mut_ptr() as *mut u8, k_m * dim * 4) };
            dev_copy_to_host(&scratch.d_proj, raw_mid).map_err(|e| format!("{e}"))?;
            for mi in 0..k_m {
                let mid = &mid_all[mi * dim..(mi + 1) * dim];
                let mut logit = self.scorer_fc2_b;
                for c in 0..dim.min(self.scorer_fc2_w.len()) {
                    logit += self.scorer_fc2_w[c] * mid[c];
                }
                raw_logits.push(logit);
            }
        } else {
            for &mpos in &markers {
                let mv = &h[mpos * dim..(mpos + 1) * dim];
                let mn = layer_norm_bias(mv, &self.scorer_ln_w, &self.scorer_ln_b, 1e-5);
                let mut mid = vec![0.0f32; dim];
                if self.scorer_fc1_w.len() == dim * dim {
                    for r in 0..dim {
                        let row = &self.scorer_fc1_w[r * dim..(r + 1) * dim];
                        let mut acc = self.scorer_fc1_b.get(r).copied().unwrap_or(0.0);
                        for c in 0..dim {
                            acc += row[c] * mn[c];
                        }
                        mid[r] = gelu(acc);
                    }
                }
                let mut logit = self.scorer_fc2_b;
                for c in 0..dim.min(self.scorer_fc2_w.len()) {
                    logit += self.scorer_fc2_w[c] * mid[c];
                }
                raw_logits.push(logit);
            }
        }
        drop(scratch);

        let p_raw = softmax_temp(&raw_logits, 1.0);
        let k_f = (markers.len().max(2)) as f32;
        let ent = -p_raw.iter().map(|&p| if p > 1e-9 { p * p.ln() } else { 0.0 }).sum::<f32>() / k_f.ln();
        let mut sorted = p_raw.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let top1 = sorted.first().copied().unwrap_or(0.0);
        let top2 = sorted.get(1).copied().unwrap_or(0.0);
        let act_prob = self.eval_act_head(&h[0..dim], top1, top1 - top2, ent, markers.len());

        let cal_logits: Vec<f32> = raw_logits.into_iter().map(|l| l / temp).collect();
        Ok((cal_logits, act_prob, n))
    }

    fn eval_act_head(&self, pooled: &[f32], top1: f32, margin: f32, norm_ent: f32, k: usize) -> Option<f32> {
        let (Some(ref w0), Some(ref b0), Some(ref w2), Some(ref b2)) = (&self.act_w0, &self.act_b0, &self.act_w2, &self.act_b2) else {
            return None;
        };
        let in_dim = pooled.len() + 4;
        if w0.len() != 256 * in_dim || w2.len() != 2 * 256 {
            return None;
        }
        let mut x = Vec::with_capacity(in_dim);
        x.extend_from_slice(pooled);
        x.push(top1);
        x.push(margin);
        x.push(norm_ent);
        x.push((k as f32) / 255.0);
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
        Some(probs[0])
    }
}

struct Needle3GpuScratch {
    cap_b: usize,
    d_x: DevBuf,
    d_xn: DevBuf,
    d_lat: DevBuf,
    d_c: DevBuf,
    d_xq: DevBuf,
}

impl Needle3GpuScratch {
    fn ensure(slot: &mut Option<Self>, b: usize, dim: usize, rank: usize) -> Result<&mut Self, String> {
        let need = b.max(1);
        let realloc = match slot {
            Some(sc) => sc.cap_b < need,
            None => true,
        };
        if realloc {
            let cap_b = need.max(16);
            let q8_bytes = cap_b * ((dim.max(rank).div_ceil(32)) * 34).max(64);
            *slot = Some(Self {
                cap_b,
                d_x: dev_alloc(cap_b * dim * 4).map_err(|e| format!("{e}"))?,
                d_xn: dev_alloc(cap_b * dim * 4).map_err(|e| format!("{e}"))?,
                d_lat: dev_alloc(cap_b * rank * 4).map_err(|e| format!("{e}"))?,
                d_c: dev_alloc(cap_b * dim * 4).map_err(|e| format!("{e}"))?,
                d_xq: dev_alloc(q8_bytes).map_err(|e| format!("{e}"))?,
            });
        }
        Ok(slot.as_mut().unwrap())
    }
}

struct Needle3GpuState {
    stream: HipStream,
    norm_scales: Vec<DevBuf>,
    final_norm: DevBuf,
    cond_v: Vec<GpuLinear>,
    cond_u: Vec<GpuLinear>,
    scratch: std::sync::Mutex<Option<Needle3GpuScratch>>,
}

struct LruEmbInner {
    entries: HashMap<String, (Vec<f32>, u64)>,
    clock: u64,
    cap: usize,
    hits: u64,
    misses: u64,
}

pub(crate) struct LruEmbCache {
    inner: std::sync::Mutex<LruEmbInner>,
}

impl LruEmbCache {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            inner: std::sync::Mutex::new(LruEmbInner {
                entries: HashMap::with_capacity(cap.min(4096)),
                clock: 0,
                cap,
                hits: 0,
                misses: 0,
            }),
        }
    }

    pub(crate) fn from_env() -> Self {
        let cap = std::env::var("RAD_DECISION_OPT_CACHE_CAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4096);
        Self::new(cap)
    }

    pub(crate) fn get(&self, key: &str) -> Option<Vec<f32>> {
        let mut g = self.inner.lock().ok()?;
        if g.cap == 0 {
            return None;
        }
        g.clock = g.clock.wrapping_add(1);
        let clk = g.clock;
        if let Some((vec_ref, ts)) = g.entries.get_mut(key) {
            *ts = clk;
            let out = vec_ref.clone();
            g.hits = g.hits.saturating_add(1);
            return Some(out);
        }
        g.misses = g.misses.saturating_add(1);
        None
    }

    pub(crate) fn put(&self, key: String, val: Vec<f32>) {
        let Ok(mut g) = self.inner.lock() else {
            return;
        };
        if g.cap == 0 {
            return;
        }
        g.clock = g.clock.wrapping_add(1);
        let clk = g.clock;
        if !g.entries.contains_key(&key) && g.entries.len() >= g.cap {
            if let Some(evict_k) = g
                .entries
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
            {
                g.entries.remove(&evict_k);
            }
        }
        g.entries.insert(key, (val, clk));
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> (u64, u64, usize) {
        let g = self.inner.lock().unwrap();
        (g.hits, g.misses, g.entries.len())
    }
}

struct Needle3Engine {
    tokenizer: Option<Tokenizer>,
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
    gpu: Option<Needle3GpuState>,
    opt_cache: LruEmbCache,
}

fn gpu_linear_f32_exact(w_f32: &[f32], bias: Option<&[f32]>, n_out: usize, n_in: usize) -> Option<GpuLinear> {
    if n_out == 0 || n_in == 0 || w_f32.len() < n_out * n_in {
        return None;
    }
    let w = upload_f32(&w_f32[..n_out * n_in]).ok()?;
    let b = match bias {
        Some(bv) if bv.len() >= n_out => Some(upload_f32(&bv[..n_out]).ok()?),
        _ => None,
    };
    Some(GpuLinear {
        w,
        bias: b,
        fmt: LinearFormat::F32,
        n_out,
        n_in,
        lora: Vec::new(),
    })
}

impl Needle3Engine {
    fn load(base: &Path, stream: HipStream) -> Result<Self, String> {
        let p = if base.join("checkpoints").join("needle3.safetensors").is_file() {
            base.join("checkpoints").join("needle3.safetensors")
        } else if base.join("needle3.safetensors").is_file() {
            base.join("needle3.safetensors")
        } else {
            return Err(format!("needle3.safetensors not found in {}", base.display()));
        };
        let tok_cands = [
            base.join("tokenizer").join("tokenizer.json"),
            base.join("tokenizer.json"),
        ];
        let tokenizer = tok_cands.iter().find(|tp| tp.is_file()).and_then(|tp| Tokenizer::from_file(tp).ok());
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

        let mid_dim = 1024usize;
        let rank = 8usize;
        let gpu = (|| -> Option<Needle3GpuState> {
            let final_norm_gpu = upload_f32(&final_norm).ok()?;
            let mut norm_scales_gpu = Vec::with_capacity(n_layers);
            let mut cond_v_gpu = Vec::with_capacity(n_layers);
            let mut cond_u_gpu = Vec::with_capacity(n_layers);
            let out_m = dim.min(mid_dim);
            for li in 0..n_layers {
                let ns = if (li + 1) * dim <= norm_scales.len() {
                    &norm_scales[li * dim..(li + 1) * dim]
                } else {
                    &final_norm[..]
                };
                norm_scales_gpu.push(upload_f32(ns).ok()?);
                if (li + 1) * dim * rank <= cond_v.len()
                    && (li + 1) * rank * mid_dim <= cond_u.len()
                    && (li + 1) * mid_dim <= d1.len()
                    && (li + 1) * mid_dim <= d2.len()
                    && (li + 1) * mid_dim <= b2.len()
                {
                    let v_off = li * dim * rank;
                    let mut vt = vec![0.0f32; rank * dim];
                    for r in 0..rank {
                        for d in 0..dim {
                            vt[r * dim + d] = cond_v[v_off + d * rank + r];
                        }
                    }
                    let u_off = li * rank * mid_dim;
                    let mut ut = vec![0.0f32; out_m * rank];
                    for m in 0..out_m {
                        for r in 0..rank {
                            ut[m * rank + r] = cond_u[u_off + r * mid_dim + m];
                        }
                    }
                    cond_v_gpu.push(gpu_linear_f32_exact(&vt, None, rank, dim)?);
                    cond_u_gpu.push(gpu_linear_f32_exact(&ut, None, out_m, rank)?);
                } else {
                    return None;
                }
            }
            Some(Needle3GpuState {
                stream,
                norm_scales: norm_scales_gpu,
                final_norm: final_norm_gpu,
                cond_v: cond_v_gpu,
                cond_u: cond_u_gpu,
                scratch: std::sync::Mutex::new(None),
            })
        })();

        eprintln!(
            "rad-decision Needle 3 loaded: {} layers, dim={}, vocab={}, tok={}, gpu={}",
            n_layers,
            dim,
            vocab,
            tokenizer.is_some(),
            gpu.is_some()
        );
        Ok(Self {
            tokenizer,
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
            gpu,
            opt_cache: LruEmbCache::from_env(),
        })
    }

    fn embed_text_mean(&self, text: &str) -> (Vec<f32>, usize) {
        let dim = self.dim;
        let mut toks: Vec<usize> = if let Some(ref tk) = self.tokenizer {
            tk.encode(text, false)
                .map(|e| e.get_ids().iter().take(256).map(|&id| (id as usize) % self.vocab.max(1)).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if toks.is_empty() {
            for w in text.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).take(128) {
                let mut h: u64 = 0xcbf29ce484222325;
                for b in w.to_ascii_lowercase().bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                toks.push((h as usize) % self.vocab.max(1));
            }
        }
        if toks.is_empty() {
            toks.push(0);
        }
        let n_toks = toks.len();
        let mut x = vec![0.0f32; dim];
        let inv = 1.0 / n_toks as f32;
        for &tid in &toks {
            let off = tid * dim;
            if off + dim <= self.emb.len() {
                for i in 0..dim {
                    x[i] += self.emb[off + i] * inv;
                }
            }
        }
        (x, n_toks)
    }

    fn conf_from_out(&self, out: &[f32]) -> f32 {
        let dim = self.dim;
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
        1.0 / (1.0 + (-conf_logit.clamp(-12.0, 12.0)).exp())
    }

    fn encode_batch_gpu(&self, texts: &[&str]) -> Option<Vec<(Vec<f32>, f32, usize)>> {
        let gpu = self.gpu.as_ref()?;
        let b = texts.len();
        if b == 0 {
            return Some(Vec::new());
        }
        let dim = self.dim;
        let mid_dim = 1024usize;
        let rank = 8usize;
        let out_m = dim.min(mid_dim);
        let mut x_flat = vec![0.0f32; b * dim];
        let mut n_toks_vec = Vec::with_capacity(b);
        for (bi, t) in texts.iter().enumerate() {
            let (xv, nt) = self.embed_text_mean(t);
            x_flat[bi * dim..(bi + 1) * dim].copy_from_slice(&xv);
            n_toks_vec.push(nt);
        }

        let mut guard = gpu.scratch.lock().ok()?;
        let sc = Needle3GpuScratch::ensure(&mut *guard, b, dim, rank).ok()?;
        let s = gpu.stream;
        let mut xn_host = vec![0.0f32; b * dim];
        let mut c_host = vec![0.0f32; b * out_m];

        let raw_x0 = unsafe { std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, b * dim * 4) };
        dev_copy_from(&mut sc.d_x, raw_x0, Some(s)).ok()?;

        for li in 0..self.n_layers {
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    s,
                    sc.d_x.ptr as *const f32,
                    gpu.norm_scales[li].ptr as *const f32,
                    sc.d_xn.ptr as *mut f32,
                    dim as i32,
                    b as i32,
                    1e-5,
                    0.0,
                );
            }
            gpu.cond_v[li]
                .matmul(s, sc.d_xn.ptr as *const f32, sc.d_xq.ptr, sc.d_lat.ptr as *mut f32, b)
                .ok()?;
            gpu.cond_u[li]
                .matmul(s, sc.d_lat.ptr as *const f32, sc.d_xq.ptr, sc.d_c.ptr as *mut f32, b)
                .ok()?;
            unsafe {
                rad_hip::hipStreamSynchronize(s);
            }
            let raw_xn = unsafe { std::slice::from_raw_parts_mut(xn_host.as_mut_ptr() as *mut u8, b * dim * 4) };
            dev_copy_to_host(&sc.d_xn, raw_xn).ok()?;
            let raw_c = unsafe { std::slice::from_raw_parts_mut(c_host.as_mut_ptr() as *mut u8, b * out_m * 4) };
            dev_copy_to_host(&sc.d_c, raw_c).ok()?;

            let d1_off = li * mid_dim;
            for bi in 0..b {
                let x_row = &mut x_flat[bi * dim..(bi + 1) * dim];
                let xn_row = &xn_host[bi * dim..(bi + 1) * dim];
                let c_row = &c_host[bi * out_m..(bi + 1) * out_m];
                for d in 0..out_m {
                    let h = silu(xn_row[d] * self.d1[d1_off + d] + c_row[d]) * self.d2[d1_off + d] + self.b2[d1_off + d];
                    x_row[d] += h * 0.15;
                }
            }
            let raw_x = unsafe { std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, b * dim * 4) };
            dev_copy_from(&mut sc.d_x, raw_x, Some(s)).ok()?;
        }

        unsafe {
            ops_ext::rad_llm_rmsnorm(
                s,
                sc.d_x.ptr as *const f32,
                gpu.final_norm.ptr as *const f32,
                sc.d_xn.ptr as *mut f32,
                dim as i32,
                b as i32,
                1e-5,
                0.0,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        let raw_out = unsafe { std::slice::from_raw_parts_mut(xn_host.as_mut_ptr() as *mut u8, b * dim * 4) };
        dev_copy_to_host(&sc.d_xn, raw_out).ok()?;
        drop(guard);

        let mut results = Vec::with_capacity(b);
        for bi in 0..b {
            let out = xn_host[bi * dim..(bi + 1) * dim].to_vec();
            let conf = self.conf_from_out(&out);
            results.push((out, conf, n_toks_vec[bi]));
        }
        Some(results)
    }

    fn encode_batch(&self, texts: &[&str]) -> Vec<(Vec<f32>, f32, usize)> {
        if let Some(res) = self.encode_batch_gpu(texts) {
            return res;
        }
        texts.iter().map(|t| self.encode_cpu(t)).collect()
    }

    fn encode(&self, text: &str) -> (Vec<f32>, f32, usize) {
        if let Some(mut res) = self.encode_batch_gpu(&[text]) {
            if let Some(first) = res.pop() {
                return first;
            }
        }
        self.encode_cpu(text)
    }

    fn encode_cpu(&self, text: &str) -> (Vec<f32>, f32, usize) {
        let dim = self.dim;
        let (mut x, n_toks) = self.embed_text_mean(text);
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
        let conf = self.conf_from_out(&out);
        (out, conf, n_toks)
    }
}

struct MirageGpuScratch {
    cap_b: usize,
    d_x: DevBuf,
    d_xn: DevBuf,
}

impl MirageGpuScratch {
    fn ensure(slot: &mut Option<Self>, b: usize, dim: usize) -> Result<&mut Self, String> {
        let need = b.max(1);
        let realloc = match slot {
            Some(sc) => sc.cap_b < need,
            None => true,
        };
        if realloc {
            let cap_b = need.max(16);
            *slot = Some(Self {
                cap_b,
                d_x: dev_alloc(cap_b * dim * 4).map_err(|e| format!("{e}"))?,
                d_xn: dev_alloc(cap_b * dim * 4).map_err(|e| format!("{e}"))?,
            });
        }
        Ok(slot.as_mut().unwrap())
    }
}

struct MirageGpuState {
    stream: HipStream,
    body_norms: Vec<DevBuf>,
    scratch: std::sync::Mutex<Option<MirageGpuScratch>>,
}

struct MirageEngine {
    dim: usize,
    body_norms: Vec<Vec<f32>>,
    grn_gamma: Vec<Vec<f32>>,
    grn_beta: Vec<Vec<f32>>,
    text_emb: Vec<f32>,
    vocab: usize,
    gpu: Option<MirageGpuState>,
    opt_cache: LruEmbCache,
}

impl MirageEngine {
    fn load(base: &Path, stream: HipStream) -> Result<Self, String> {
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
        let gpu = (|| -> Option<MirageGpuState> {
            let mut d_norms = Vec::with_capacity(body_norms.len());
            for n in &body_norms {
                if n.len() != dim {
                    return None;
                }
                d_norms.push(upload_f32(n).ok()?);
            }
            Some(MirageGpuState {
                stream,
                body_norms: d_norms,
                scratch: std::sync::Mutex::new(None),
            })
        })();
        eprintln!(
            "rad-decision Mirage loaded: {} vision body stages, dim={}, text_vocab={}, gpu={}",
            body_norms.len(),
            dim,
            vocab,
            gpu.is_some()
        );
        Ok(Self { dim, body_norms, grn_gamma, grn_beta, text_emb, vocab, gpu, opt_cache: LruEmbCache::from_env() })
    }

    fn build_input_vec(&self, text: &str, image_b64: Option<&str>) -> (Vec<f32>, usize) {
        let mut x = vec![0.0f32; self.dim];
        let mut n_toks = 0usize;
        for (i, w) in text.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).enumerate() {
            n_toks += 1;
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
        (x, n_toks.max(1))
    }

    fn encode_batch_gpu(&self, items: &[(&str, Option<&str>)]) -> Option<Vec<(Vec<f32>, usize)>> {
        let gpu = self.gpu.as_ref()?;
        let b = items.len();
        if b == 0 {
            return Some(Vec::new());
        }
        let dim = self.dim;
        let mut x_flat = vec![0.0f32; b * dim];
        let mut n_toks = Vec::with_capacity(b);
        for (bi, &(txt, img)) in items.iter().enumerate() {
            let (xv, nt) = self.build_input_vec(txt, img);
            x_flat[bi * dim..(bi + 1) * dim].copy_from_slice(&xv);
            n_toks.push(nt);
        }
        let mut guard = gpu.scratch.lock().ok()?;
        let sc = MirageGpuScratch::ensure(&mut *guard, b, dim).ok()?;
        let s = gpu.stream;
        let mut xn_host = vec![0.0f32; b * dim];
        let raw_x0 = unsafe { std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, b * dim * 4) };
        dev_copy_from(&mut sc.d_x, raw_x0, Some(s)).ok()?;

        for i in 0..self.body_norms.len() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    s,
                    sc.d_x.ptr as *const f32,
                    gpu.body_norms[i].ptr as *const f32,
                    sc.d_xn.ptr as *mut f32,
                    dim as i32,
                    b as i32,
                    1e-5,
                    0.0,
                );
                rad_hip::hipStreamSynchronize(s);
            }
            let raw_xn = unsafe { std::slice::from_raw_parts_mut(xn_host.as_mut_ptr() as *mut u8, b * dim * 4) };
            dev_copy_to_host(&sc.d_xn, raw_xn).ok()?;
            for bi in 0..b {
                let x_row = &mut x_flat[bi * dim..(bi + 1) * dim];
                let xn_row = &xn_host[bi * dim..(bi + 1) * dim];
                let nrm = xn_row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                for d in 0..dim {
                    let gx = xn_row[d] / nrm;
                    x_row[d] += self.grn_gamma[i][d] * (xn_row[d] * gx) + self.grn_beta[i][d];
                }
            }
            if i + 1 < self.body_norms.len() {
                let raw_x = unsafe { std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, b * dim * 4) };
                dev_copy_from(&mut sc.d_x, raw_x, Some(s)).ok()?;
            }
        }
        drop(guard);

        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            let mut v = x_flat[bi * dim..(bi + 1) * dim].to_vec();
            l2_normalize(&mut v);
            out.push((v, n_toks[bi]));
        }
        Some(out)
    }

    fn encode_batch(&self, items: &[(&str, Option<&str>)]) -> Vec<(Vec<f32>, usize)> {
        if let Some(res) = self.encode_batch_gpu(items) {
            return res;
        }
        items.iter().map(|&(t, img)| self.encode_cpu(t, img)).collect()
    }

    fn encode(&self, text: &str, image_b64: Option<&str>) -> (Vec<f32>, usize) {
        if let Some(mut res) = self.encode_batch_gpu(&[(text, image_b64)]) {
            if let Some(first) = res.pop() {
                return first;
            }
        }
        self.encode_cpu(text, image_b64)
    }

    fn encode_cpu(&self, text: &str, image_b64: Option<&str>) -> (Vec<f32>, usize) {
        let (mut x, n_toks) = self.build_input_vec(text, image_b64);
        for i in 0..self.body_norms.len() {
            let xn = rms_norm(&x, &self.body_norms[i], 1e-5);
            let nrm = xn.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
            for d in 0..self.dim {
                let gx = xn[d] / nrm;
                x[d] += self.grn_gamma[i][d] * (xn[d] * gx) + self.grn_beta[i][d];
            }
        }
        l2_normalize(&mut x);
        (x, n_toks)
    }
}

struct Clef2GpuScratch {
    cap_b: usize,
    d_in: DevBuf,
    d_xq: DevBuf,
    d_mid: DevBuf,
    d_out: DevBuf,
}

impl Clef2GpuScratch {
    fn ensure(slot: &mut Option<Self>, b: usize, width: usize, hidden_size: usize) -> Result<&mut Self, String> {
        let need = b.max(1);
        let realloc = match slot {
            Some(sc) => sc.cap_b < need,
            None => true,
        };
        if realloc {
            let cap_b = need.max(16);
            let q8_bytes = cap_b * ((hidden_size.div_ceil(32)) * 34).max(64);
            *slot = Some(Self {
                cap_b,
                d_in: dev_alloc(cap_b * hidden_size * 4).map_err(|e| format!("{e}"))?,
                d_xq: dev_alloc(q8_bytes).map_err(|e| format!("{e}"))?,
                d_mid: dev_alloc(cap_b * width * 4).map_err(|e| format!("{e}"))?,
                d_out: dev_alloc(cap_b * width * 4).map_err(|e| format!("{e}"))?,
            });
        }
        Ok(slot.as_mut().unwrap())
    }
}

struct Clef2GpuState {
    stream: HipStream,
    global_proj: GpuLinear,
    d_field_norm_w: DevBuf,
    d_field_norm_b: DevBuf,
    scratch: std::sync::Mutex<Option<Clef2GpuScratch>>,
}

struct Clef2HeadEngine {
    width: usize,
    hidden_size: usize,
    global_proj: Vec<f32>,
    field_norm_w: Vec<f32>,
    field_norm_b: Vec<f32>,
    logit_scale: f32,
    gpu: Option<Clef2GpuState>,
    opt_cache: LruEmbCache,
}

impl Clef2HeadEngine {
    fn load(base: &Path, stream: HipStream) -> Result<Self, String> {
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
        let gpu = (|| -> Option<Clef2GpuState> {
            if global_proj.len() != width * hidden_size || field_norm_w.len() != width || field_norm_b.len() != width {
                return None;
            }
            let lin = GpuLinear::from_f32_rows(&global_proj, width, hidden_size).ok()?;
            let nw = upload_f32(&field_norm_w).ok()?;
            let nb = upload_f32(&field_norm_b).ok()?;
            Some(Clef2GpuState {
                stream,
                global_proj: lin,
                d_field_norm_w: nw,
                d_field_norm_b: nb,
                scratch: std::sync::Mutex::new(None),
            })
        })();
        eprintln!(
            "rad-decision Clef-2 joint schema head loaded: width={}, hidden={}, scale={:.2}, gpu={}",
            width,
            hidden_size,
            logit_scale,
            gpu.is_some()
        );
        Ok(Self { width, hidden_size, global_proj, field_norm_w, field_norm_b, logit_scale, gpu, opt_cache: LruEmbCache::from_env() })
    }

    fn build_bow(&self, text: &str) -> (Vec<f32>, usize) {
        let mut h = vec![0.0f32; self.hidden_size];
        let mut n_toks = 0usize;
        for (i, w) in text.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).enumerate() {
            n_toks += 1;
            let mut hv: u64 = 0xcbf29ce484222325;
            for b in w.to_ascii_lowercase().bytes() {
                hv ^= b as u64;
                hv = hv.wrapping_mul(0x100000001b3);
            }
            h[(hv as usize) % self.hidden_size] += 1.0;
            h[((hv >> 17) as usize + i) % self.hidden_size] += 0.5;
        }
        l2_normalize(&mut h);
        (h, n_toks.max(1))
    }

    fn project_texts_gpu(&self, texts: &[&str]) -> Option<Vec<(Vec<f32>, usize)>> {
        let gpu = self.gpu.as_ref()?;
        let b = texts.len();
        if b == 0 {
            return Some(Vec::new());
        }
        let mut h_flat = vec![0.0f32; b * self.hidden_size];
        let mut n_toks = Vec::with_capacity(b);
        for (bi, &txt) in texts.iter().enumerate() {
            let (hv, nt) = self.build_bow(txt);
            h_flat[bi * self.hidden_size..(bi + 1) * self.hidden_size].copy_from_slice(&hv);
            n_toks.push(nt);
        }
        let mut guard = gpu.scratch.lock().ok()?;
        let sc = Clef2GpuScratch::ensure(&mut *guard, b, self.width, self.hidden_size).ok()?;
        let s = gpu.stream;
        let raw_in = unsafe { std::slice::from_raw_parts(h_flat.as_ptr() as *const u8, b * self.hidden_size * 4) };
        dev_copy_from(&mut sc.d_in, raw_in, Some(s)).ok()?;
        gpu.global_proj
            .matmul(s, sc.d_in.ptr as *const f32, sc.d_xq.ptr, sc.d_mid.ptr as *mut f32, b)
            .ok()?;
        unsafe {
            ops::rad_layernorm_f32(
                s,
                sc.d_mid.ptr as *const f32,
                gpu.d_field_norm_w.ptr as *const f32,
                gpu.d_field_norm_b.ptr as *const f32,
                sc.d_out.ptr as *mut f32,
                self.width as i32,
                b as i32,
                1e-5,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        let mut out_flat = vec![0.0f32; b * self.width];
        let raw_out = unsafe { std::slice::from_raw_parts_mut(out_flat.as_mut_ptr() as *mut u8, b * self.width * 4) };
        dev_copy_to_host(&sc.d_out, raw_out).ok()?;
        drop(guard);

        let mut results = Vec::with_capacity(b);
        for bi in 0..b {
            let mut v = out_flat[bi * self.width..(bi + 1) * self.width].to_vec();
            l2_normalize(&mut v);
            results.push((v, n_toks[bi]));
        }
        Some(results)
    }

    fn project_texts_batch(&self, texts: &[&str]) -> Vec<(Vec<f32>, usize)> {
        if let Some(res) = self.project_texts_gpu(texts) {
            return res;
        }
        texts.iter().map(|t| self.project_text_cpu(t)).collect()
    }

    fn project_text(&self, text: &str) -> (Vec<f32>, usize) {
        if let Some(mut res) = self.project_texts_gpu(&[text]) {
            if let Some(first) = res.pop() {
                return first;
            }
        }
        self.project_text_cpu(text)
    }

    fn project_text_cpu(&self, text: &str) -> (Vec<f32>, usize) {
        let (h, n_toks) = self.build_bow(text);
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
        (out, n_toks)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmbedShardDtype {
    F32,
    F16,
    Bf16,
}

struct SafetensorsEmbedIndex {
    shard_path: PathBuf,
    data_start: u64,
    dtype: EmbedShardDtype,
    vocab: usize,
    dim: usize,
}

impl SafetensorsEmbedIndex {
    fn open(base_dir: &Path) -> Option<Self> {
        let names = [
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "transformer.wte.weight",
            "embed_tokens.weight",
        ];
        let mut candidates: Vec<PathBuf> = Vec::new();
        let idx_p = base_dir.join("model.safetensors.index.json");
        if idx_p.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&idx_p) {
                if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                    if let Some(wm) = v["weight_map"].as_object() {
                        for k in &names {
                            if let Some(fname) = wm.get(*k).and_then(|x| x.as_str()) {
                                let p = base_dir.join(fname);
                                if p.is_file() {
                                    candidates.push(p);
                                }
                            }
                        }
                    }
                }
            }
        }
        let single = base_dir.join("model.safetensors");
        if single.is_file() && !candidates.contains(&single) {
            candidates.push(single);
        }
        if let Ok(rd) = std::fs::read_dir(base_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("safetensors") && !candidates.contains(&p) {
                    candidates.push(p);
                }
            }
        }
        for shard_path in candidates {
            let Ok(mut f) = std::fs::File::open(&shard_path) else {
                continue;
            };
            use std::io::Read;
            let mut len_buf = [0u8; 8];
            if f.read_exact(&mut len_buf).is_err() {
                continue;
            }
            let hdr_len = u64::from_le_bytes(len_buf);
            if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 {
                continue;
            }
            let mut hdr_bytes = vec![0u8; hdr_len as usize];
            if f.read_exact(&mut hdr_bytes).is_err() {
                continue;
            }
            let Ok(hdr) = serde_json::from_slice::<Value>(&hdr_bytes) else {
                continue;
            };
            for k in &names {
                if let Some(entry) = hdr.get(*k) {
                    let dtype_s = entry["dtype"].as_str().unwrap_or("");
                    let dtype = match dtype_s {
                        "F32" => EmbedShardDtype::F32,
                        "F16" => EmbedShardDtype::F16,
                        "BF16" => EmbedShardDtype::Bf16,
                        _ => continue,
                    };
                    let shape = entry["shape"].as_array()?;
                    if shape.len() != 2 {
                        continue;
                    }
                    let vocab = shape[0].as_u64()? as usize;
                    let dim = shape[1].as_u64()? as usize;
                    let off0 = entry["data_offsets"].as_array()?.first()?.as_u64()?;
                    return Some(Self {
                        shard_path,
                        data_start: 8 + hdr_len + off0,
                        dtype,
                        vocab,
                        dim,
                    });
                }
            }
        }
        None
    }

    fn read_row(&self, tok_id: usize) -> Option<Vec<f32>> {
        if tok_id >= self.vocab || self.dim == 0 {
            return None;
        }
        use std::io::{Read, Seek, SeekFrom};
        let elem_bytes = match self.dtype {
            EmbedShardDtype::F32 => 4usize,
            EmbedShardDtype::F16 | EmbedShardDtype::Bf16 => 2usize,
        };
        let row_bytes = self.dim * elem_bytes;
        let off = self.data_start + (tok_id as u64) * (row_bytes as u64);
        let mut f = std::fs::File::open(&self.shard_path).ok()?;
        f.seek(SeekFrom::Start(off)).ok()?;
        let mut buf = vec![0u8; row_bytes];
        f.read_exact(&mut buf).ok()?;
        let mut out = vec![0.0f32; self.dim];
        match self.dtype {
            EmbedShardDtype::F32 => {
                for i in 0..self.dim {
                    out[i] = f32::from_le_bytes([buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2], buf[i * 4 + 3]]);
                }
            }
            EmbedShardDtype::Bf16 => {
                for i in 0..self.dim {
                    let bits = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]) as u32;
                    out[i] = f32::from_bits(bits << 16);
                }
            }
            EmbedShardDtype::F16 => {
                for i in 0..self.dim {
                    let h = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]);
                    out[i] = f16_bits_to_f32(h);
                }
            }
        }
        Some(out)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let mut mm = m;
        let mut ee = 113u32;
        while (mm & 0x400) == 0 {
            mm <<= 1;
            ee -= 1;
        }
        return f32::from_bits(s | (ee << 23) | ((mm & 0x3ff) << 13));
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

struct Kev4BGpuScratch {
    cap_b: usize,
    d_in: DevBuf,
    d_norm: DevBuf,
    d_xq: DevBuf,
    d_h1: DevBuf,
    d_h2: Option<DevBuf>,
}

impl Kev4BGpuScratch {
    fn ensure(
        slot: &mut Option<Self>,
        b: usize,
        dim: usize,
        fc1_out: usize,
        fc2_out: usize,
    ) -> Result<&mut Self, String> {
        let need = b.max(1);
        let realloc = match slot {
            Some(sc) => sc.cap_b < need || (fc2_out > 0 && sc.d_h2.is_none()),
            None => true,
        };
        if realloc {
            let cap_b = need.max(16);
            let q8_bytes = cap_b * ((dim.max(fc1_out).div_ceil(32)) * 34).max(64);
            let d_h2 = if fc2_out > 0 {
                Some(dev_alloc(cap_b * fc2_out * 4).map_err(|e| format!("{e}"))?)
            } else {
                None
            };
            *slot = Some(Self {
                cap_b,
                d_in: dev_alloc(cap_b * dim * 4).map_err(|e| format!("{e}"))?,
                d_norm: dev_alloc(cap_b * dim * 4).map_err(|e| format!("{e}"))?,
                d_xq: dev_alloc(q8_bytes).map_err(|e| format!("{e}"))?,
                d_h1: dev_alloc(cap_b * fc1_out * 4).map_err(|e| format!("{e}"))?,
                d_h2,
            });
        }
        Ok(slot.as_mut().unwrap())
    }
}

struct Kev4BHead {
    norm_w: Option<Vec<f32>>,
    norm_b: Option<Vec<f32>>,
    d_norm_w: Option<DevBuf>,
    d_norm_b: Option<DevBuf>,
    fc1_w: Vec<f32>,
    fc1_b: Option<Vec<f32>>,
    fc1_out: usize,
    fc1_in: usize,
    fc1_gpu: Option<GpuLinear>,
    fc2_w: Option<Vec<f32>>,
    fc2_b: Option<Vec<f32>>,
    fc2_out: usize,
    fc2_gpu: Option<GpuLinear>,
    scratch: std::sync::Mutex<Option<Kev4BGpuScratch>>,
    temperature: f32,
}

impl Kev4BHead {
    fn out_dim(&self) -> usize {
        if self.fc2_w.is_some() {
            self.fc2_out
        } else {
            self.fc1_out
        }
    }

    fn load(base: &Path, n_embd: usize) -> Result<Option<Self>, String> {
        let pt_path = base.join("head.pt");
        let st_path = base.join("head.safetensors");
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        if pt_path.is_file() {
            let arc = PtArchive::open(&pt_path).map_err(|e| format!("open kev-4b head.pt: {e}"))?;
            let mut names: Vec<String> = arc.tensors.keys().cloned().collect();
            names.sort();
            for name in names {
                if let Ok((sh, data)) = arc.load_f32(&name) {
                    tensors.push((name, sh, data));
                }
            }
        } else if st_path.is_file() {
            let src = WeightSource::open(&st_path).map_err(|e| format!("open kev-4b head.safetensors: {e}"))?;
            let names_cand = [
                "weight",
                "bias",
                "head.weight",
                "head.bias",
                "classifier.weight",
                "classifier.bias",
                "scorer.weight",
                "scorer.bias",
                "ln.weight",
                "ln.bias",
                "norm.weight",
                "norm.bias",
                "fc1.weight",
                "fc1.bias",
                "fc2.weight",
                "fc2.bias",
                "net.0.weight",
                "net.0.bias",
                "net.2.weight",
                "net.2.bias",
                "temperature",
                "log_temp",
            ];
            for k in &names_cand {
                if src.has_tensor(k) {
                    if let (Ok(sh), Ok(data)) = (src.tensor_shape(k), src.load_f32(k)) {
                        tensors.push(((*k).to_string(), sh, data));
                    }
                }
            }
        } else {
            return Ok(None);
        }

        if tensors.is_empty() {
            return Ok(None);
        }

        let mut temperature = 1.0f32;
        let mut norm_w: Option<Vec<f32>> = None;
        let mut norm_b: Option<Vec<f32>> = None;
        let mut mats: Vec<(String, usize, usize, Vec<f32>)> = Vec::new();
        let mut biases: HashMap<String, Vec<f32>> = HashMap::new();
        let mut vec1d_cand: Option<(String, Vec<f32>)> = None;

        for (name, sh, data) in tensors {
            let low = name.to_ascii_lowercase();
            if (low.contains("temp") || low.contains("scale")) && data.len() == 1 {
                let v = data[0];
                if v.is_finite() {
                    temperature = if low.contains("log") { v.exp().clamp(0.05, 100.0) } else { v.clamp(0.05, 100.0) };
                }
                continue;
            }
            if sh.len() == 1 && (low.contains("norm") || low.contains("ln")) && sh[0] == n_embd {
                if low.ends_with("bias") || low.ends_with(".b") {
                    norm_b = Some(data);
                } else {
                    norm_w = Some(data);
                }
                continue;
            }
            if sh.len() == 2 {
                mats.push((name, sh[0], sh[1], data));
            } else if sh.len() == 1 {
                if low.ends_with("bias") || low.ends_with(".b") {
                    let prefix = name.rsplit_once('.').map(|(p, _)| p.to_string()).unwrap_or_default();
                    biases.insert(prefix, data);
                } else if sh[0] == n_embd {
                    vec1d_cand = Some((name, data));
                }
            }
        }

        let lookup_bias = |w_name: &str, out_dim: usize| -> Option<Vec<f32>> {
            let prefix = w_name.rsplit_once('.').map(|(p, _)| p.to_string()).unwrap_or_default();
            biases.get(&prefix).filter(|b| b.len() == out_dim).cloned()
        };

        let (fc1_w, fc1_b, fc1_out, fc1_in, fc2_w, fc2_b, fc2_out) = if let Some(first_idx) = mats.iter().position(|m| m.2 == n_embd) {
            let (ref n1, o1, i1, ref w1) = mats[first_idx];
            let b1 = lookup_bias(n1, o1);
            let second = mats
                .iter()
                .enumerate()
                .find(|(idx, m)| *idx != first_idx && m.2 == o1)
                .map(|(_, m)| m);
            if let Some((n2, o2, _, w2)) = second {
                let b2 = lookup_bias(n2, *o2);
                (w1.clone(), b1, o1, i1, Some(w2.clone()), b2, *o2)
            } else {
                (w1.clone(), b1, o1, i1, None, None, 0)
            }
        } else if let Some(first_idx) = mats.iter().position(|m| m.1 == n_embd) {
            let (ref n1, rows, cols, ref w1) = mats[first_idx];
            let mut wt = vec![0.0f32; cols * rows];
            for r in 0..rows {
                for c in 0..cols {
                    wt[c * rows + r] = w1[r * cols + c];
                }
            }
            let b1 = lookup_bias(n1, cols);
            (wt, b1, cols, rows, None, None, 0)
        } else if let Some((n1, v)) = vec1d_cand {
            let b1 = lookup_bias(&n1, 1);
            (v, b1, 1, n_embd, None, None, 0)
        } else {
            return Ok(None);
        };

        let d_norm_w = norm_w.as_ref().and_then(|v| upload_f32(v).ok());
        let d_norm_b = match (&norm_w, &norm_b) {
            (Some(_), Some(b)) => upload_f32(b).ok(),
            (Some(_), None) => upload_f32(&vec![0.0f32; n_embd]).ok(),
            _ => None,
        };
        let fc1_gpu = gpu_linear_f32_exact(&fc1_w, fc1_b.as_deref(), fc1_out, fc1_in);
        let fc2_gpu = fc2_w
            .as_ref()
            .and_then(|w2| gpu_linear_f32_exact(w2, fc2_b.as_deref(), fc2_out, fc1_out));
        let mut init_scratch: Option<Kev4BGpuScratch> = None;
        if fc1_gpu.is_some() {
            let _ = Kev4BGpuScratch::ensure(&mut init_scratch, 16, fc1_in, fc1_out, if fc2_gpu.is_some() { fc2_out } else { 0 });
        }

        Ok(Some(Self {
            norm_w,
            norm_b,
            d_norm_w,
            d_norm_b,
            fc1_w,
            fc1_b,
            fc1_out,
            fc1_in,
            fc1_gpu,
            fc2_w,
            fc2_b,
            fc2_out,
            fc2_gpu,
            scratch: std::sync::Mutex::new(init_scratch),
            temperature,
        }))
    }

    fn forward_batch(&self, stream: HipStream, hidden_flat: &[f32], b: usize) -> Vec<f32> {
        let dim = self.fc1_in;
        let out_d = self.out_dim();
        if b == 0 || dim == 0 || out_d == 0 {
            return Vec::new();
        }
        if let Some(ref fc1_gpu) = self.fc1_gpu {
            let gpu_res = (|| -> Option<Vec<f32>> {
                let mut guard = self.scratch.lock().ok()?;
                let sc = Kev4BGpuScratch::ensure(
                    &mut *guard,
                    b,
                    dim,
                    self.fc1_out,
                    if self.fc2_gpu.is_some() { self.fc2_out } else { 0 },
                )
                .ok()?;
                let raw_in = unsafe { std::slice::from_raw_parts(hidden_flat.as_ptr() as *const u8, b * dim * 4) };
                dev_copy_from(&mut sc.d_in, raw_in, Some(stream)).ok()?;
                let in_ptr = if let (Some(ref nw), Some(ref nb)) = (&self.d_norm_w, &self.d_norm_b) {
                    unsafe {
                        ops::rad_layernorm_f32(
                            stream,
                            sc.d_in.ptr as *const f32,
                            nw.ptr as *const f32,
                            nb.ptr as *const f32,
                            sc.d_norm.ptr as *mut f32,
                            dim as i32,
                            b as i32,
                            1e-5,
                        );
                    }
                    sc.d_norm.ptr as *const f32
                } else {
                    sc.d_in.ptr as *const f32
                };
                fc1_gpu.matmul(stream, in_ptr, sc.d_xq.ptr, sc.d_h1.ptr as *mut f32, b).ok()?;
                if let Some(ref fc2_gpu) = self.fc2_gpu {
                    unsafe {
                        ops::rad_gelu_f32(stream, sc.d_h1.ptr as *mut f32, b * self.fc1_out);
                    }
                    let d_h2 = sc.d_h2.as_ref()?;
                    fc2_gpu
                        .matmul(stream, sc.d_h1.ptr as *const f32, sc.d_xq.ptr, d_h2.ptr as *mut f32, b)
                        .ok()?;
                    unsafe {
                        rad_hip::hipStreamSynchronize(stream);
                    }
                    let mut out = vec![0.0f32; b * self.fc2_out];
                    let raw_out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
                    dev_copy_to_host(d_h2, raw_out).ok()?;
                    return Some(out);
                }
                unsafe {
                    rad_hip::hipStreamSynchronize(stream);
                }
                let mut out = vec![0.0f32; b * self.fc1_out];
                let raw_out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
                dev_copy_to_host(&sc.d_h1, raw_out).ok()?;
                Some(out)
            })();
            if let Some(v) = gpu_res {
                return v;
            }
        }

        let mut out = vec![0.0f32; b * out_d];
        let zeros = vec![0.0f32; dim];
        for bi in 0..b {
            let x_raw = &hidden_flat[bi * dim..(bi + 1) * dim];
            let x_norm;
            let x: &[f32] = if let Some(ref nw) = self.norm_w {
                let nb = self.norm_b.as_deref().unwrap_or(&zeros);
                x_norm = layer_norm_bias(x_raw, nw, nb, 1e-5);
                &x_norm
            } else {
                x_raw
            };
            let mut h1 = vec![0.0f32; self.fc1_out];
            for r in 0..self.fc1_out {
                let mut acc = self.fc1_b.as_ref().and_then(|v| v.get(r).copied()).unwrap_or(0.0);
                let row = r * dim;
                for c in 0..dim {
                    acc += self.fc1_w[row + c] * x[c];
                }
                h1[r] = acc;
            }
            if let Some(ref w2) = self.fc2_w {
                for v in &mut h1 {
                    *v = gelu(*v);
                }
                for r in 0..self.fc2_out {
                    let mut acc = self.fc2_b.as_ref().and_then(|v| v.get(r).copied()).unwrap_or(0.0);
                    let row = r * self.fc1_out;
                    for c in 0..self.fc1_out {
                        acc += w2[row + c] * h1[c];
                    }
                    out[bi * out_d + r] = acc;
                }
            } else {
                out[bi * out_d..(bi + 1) * out_d].copy_from_slice(&h1);
            }
        }
        out
    }
}

fn is_valid_llm_dir(p: &Path) -> bool {
    if p.is_file() {
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        return ext == "gguf" || ext == "rad";
    }
    if !p.is_dir() {
        return false;
    }
    if !p.join("config.json").is_file() {
        return false;
    }
    if p.join("model.safetensors").is_file() || p.join("model.safetensors.index.json").is_file() {
        return true;
    }
    if let Ok(rd) = std::fs::read_dir(p) {
        for ent in rd.flatten() {
            let ext = ent.path().extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if ext == "safetensors" || ext == "gguf" || ext == "rad" {
                return true;
            }
        }
    }
    false
}

fn resolve_kev4b_base_model(adapter_dir: &Path) -> Result<PathBuf, String> {
    for key in ["RAD_KEV4B_BASE_MODEL", "KEV4B_BASE_MODEL"] {
        if let Ok(v) = std::env::var(key) {
            let p = PathBuf::from(v.trim());
            if is_valid_llm_dir(&p) {
                return Ok(p);
            }
        }
    }
    let mut cfg_base_hint: Option<String> = None;
    let acfg = adapter_dir.join("adapter_config.json");
    if let Ok(raw) = std::fs::read_to_string(&acfg) {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            if let Some(s) = v["base_model_name_or_path"].as_str() {
                let p = PathBuf::from(s);
                if is_valid_llm_dir(&p) {
                    return Ok(p);
                }
                cfg_base_hint = Some(s.to_string());
            }
        }
    }

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(parent) = adapter_dir.parent() {
        roots.push(parent.to_path_buf());
    }
    roots.push(crate::models_hub::models_cache_root());
    if let Ok(d) = std::env::var("RAD_MODELS_DIR") {
        let p = PathBuf::from(d);
        if p.is_dir() {
            roots.push(p);
        }
    }
    if let Ok(h) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        let m = PathBuf::from(h).join("models");
        if m.is_dir() {
            roots.push(m);
        }
    }

    let hint_slug = cfg_base_hint
        .as_deref()
        .and_then(|s| s.rsplit('/').next())
        .unwrap_or("qwen3.5-4b-base")
        .to_ascii_lowercase();

    let mut best: Option<(i32, PathBuf)> = None;
    for root in roots {
        let Ok(rd) = std::fs::read_dir(&root) else {
            continue;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p == adapter_dir || !is_valid_llm_dir(&p) {
                continue;
            }
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            let norm = name.replace('_', "-");
            let score = if norm == hint_slug {
                100
            } else if norm.contains("qwen3.5-4b-base") || norm.contains("qwen35-4b-base") {
                90
            } else if norm.contains("qwen3.5-4b") || norm.contains("qwen35-4b") {
                75
            } else if !hint_slug.is_empty() && norm.contains(&hint_slug) {
                70
            } else {
                0
            };
            if score > 0 {
                if best.as_ref().map(|(bs, _)| score > *bs).unwrap_or(true) {
                    best = Some((score, p));
                }
            }
        }
    }
    if let Some((_, p)) = best {
        return Ok(p);
    }
    Err(format!(
        "Kev-4B base model '{}' not found locally; set RAD_KEV4B_BASE_MODEL or place Qwen3.5-4B-Base next to {}",
        cfg_base_hint.as_deref().unwrap_or("Qwen/Qwen3.5-4B-Base"),
        adapter_dir.display()
    ))
}

struct Kev4BEngine {
    stream: HipStream,
    llm: std::sync::Mutex<StandardLlm>,
    tokenizer: Tokenizer,
    embed_idx: Option<SafetensorsEmbedIndex>,
    head: Option<Kev4BHead>,
    n_embd: usize,
    max_ctx: usize,
}

impl Kev4BEngine {
    fn load(adapter_dir: &Path, stream: HipStream) -> Result<Self, String> {
        let base_dir = resolve_kev4b_base_model(adapter_dir)?;
        let tok_cands = [
            adapter_dir.join("tokenizer.json"),
            base_dir.join("tokenizer.json"),
        ];
        let tok_path = tok_cands
            .iter()
            .find(|p| p.is_file())
            .ok_or_else(|| format!("tokenizer.json not found in {} or {}", adapter_dir.display(), base_dir.display()))?;
        let tokenizer = Tokenizer::from_file(tok_path).map_err(|e| format!("load kev-4b tokenizer: {e}"))?;
        let max_ctx = 4096usize;
        let llm = StandardLlm::load_with_lora(&base_dir, max_ctx, true, Some(adapter_dir))
            .map_err(|e| format!("load kev-4b base+lora ({}): {e}", base_dir.display()))?;
        let n_embd = llm.cfg.n_embd;
        let embed_idx = SafetensorsEmbedIndex::open(&base_dir);
        let head = Kev4BHead::load(adapter_dir, n_embd)?;
        eprintln!(
            "rad-decision Kev-4B loaded: base={}, n_embd={}, head={}, embed_idx={}",
            base_dir.display(),
            n_embd,
            head.as_ref().map(|h| h.out_dim()).unwrap_or(0),
            embed_idx.is_some()
        );
        Ok(Self {
            stream,
            llm: std::sync::Mutex::new(llm),
            tokenizer,
            embed_idx,
            head,
            n_embd,
            max_ctx,
        })
    }

    fn encode_ids(&self, text: &str, max_len: usize) -> Vec<i32> {
        let mut ids: Vec<i32> = self
            .tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().iter().map(|&id| id as i32).collect())
            .unwrap_or_default();
        if ids.len() > max_len {
            ids.truncate(max_len);
        }
        ids
    }

    fn hidden_for_ids(&self, llm: &mut StandardLlm, ids: &[i32]) -> Result<Option<Vec<f32>>, String> {
        let Some(ref eidx) = self.embed_idx else {
            return Ok(None);
        };
        if ids.is_empty() {
            return Ok(None);
        }
        let last_tok = *ids.last().unwrap();
        let Some(emb) = eidx.read_row(last_tok.max(0) as usize) else {
            return Ok(None);
        };
        if ids.len() > 1 {
            llm.prefill(&ids[..ids.len() - 1]).map_err(|e| format!("kev-4b prefill: {e}"))?;
        }
        let h = llm.step_hidden_in(&emb).map_err(|e| format!("kev-4b step_hidden_in: {e}"))?;
        Ok(Some(h))
    }

    fn encode_embedding(&self, text: &str) -> Result<(Vec<f32>, usize), String> {
        let mut ids = self.encode_ids(text, self.max_ctx.saturating_sub(4));
        if ids.is_empty() {
            ids.push(0);
        }
        let n_toks = ids.len();
        let mut llm = self.llm.lock().map_err(|_| "kev-4b llm mutex poisoned".to_string())?;
        llm.reset();
        let Some(mut h) = self.hidden_for_ids(&mut llm, &ids)? else {
            return Err("Kev-4B embedding extraction requires a safetensors base model with embed_tokens".to_string());
        };
        l2_normalize(&mut h);
        Ok((h, n_toks))
    }

    fn score_question(&self, state_text: &str, q: &ParsedQuestion) -> Result<(Vec<f32>, usize), String> {
        let k_m = q.options.len();
        if k_m == 0 {
            return Ok((Vec::new(), 0));
        }
        let mut llm = self.llm.lock().map_err(|_| "kev-4b llm mutex poisoned".to_string())?;
        llm.reset();
        let budget = self.max_ctx.saturating_sub(32);

        if let Some(ref head) = self.head {
            if self.embed_idx.is_some() {
                if head.out_dim() == 1 {
                    let prefix = if q.instructions.is_empty() {
                        format!("State:\n{}\n\nOptions:\n", state_text)
                    } else {
                        format!("Question: {}\n\nState:\n{}\n\nOptions:\n", q.instructions, state_text)
                    };
                    let mut total_toks = 0usize;
                    let prefix_budget = (budget / 2).max(256).min(budget.saturating_sub(k_m * 4));
                    let p_ids = self.encode_ids(&prefix, prefix_budget);
                    if !p_ids.is_empty() {
                        llm.prefill(&p_ids).map_err(|e| format!("kev-4b prefix prefill: {e}"))?;
                        total_toks += p_ids.len();
                    }
                    let mut h_flat = vec![0.0f32; k_m * self.n_embd];
                    let per_opt_budget = ((budget.saturating_sub(total_toks)) / k_m.max(1)).max(4);
                    for (mi, (opt_id, crit)) in q.options.iter().enumerate() {
                        let label = (b'A' + (mi as u8 % 26)) as char;
                        let opt_txt = if crit.is_empty() {
                            format!("{label}. {opt_id}\n")
                        } else {
                            format!("{label}. {opt_id}: {crit}\n")
                        };
                        let mut o_ids = self.encode_ids(&opt_txt, per_opt_budget);
                        if o_ids.is_empty() {
                            o_ids.push(0);
                        }
                        total_toks += o_ids.len();
                        if let Some(h) = self.hidden_for_ids(&mut llm, &o_ids)? {
                            if h.len() == self.n_embd {
                                h_flat[mi * self.n_embd..(mi + 1) * self.n_embd].copy_from_slice(&h);
                            }
                        }
                    }
                    let raw = head.forward_batch(self.stream, &h_flat, k_m);
                    let logits: Vec<f32> = raw.into_iter().map(|v| v / head.temperature).collect();
                    return Ok((logits, total_toks.max(1)));
                } else if head.out_dim() >= k_m {
                    let mut prompt = if q.instructions.is_empty() {
                        format!("State:\n{}\n\nOptions:\n", state_text)
                    } else {
                        format!("Question: {}\n\nState:\n{}\n\nOptions:\n", q.instructions, state_text)
                    };
                    for (mi, (opt_id, crit)) in q.options.iter().enumerate() {
                        let label = (b'A' + (mi as u8 % 26)) as char;
                        if crit.is_empty() {
                            prompt.push_str(&format!("{label}. {opt_id}\n"));
                        } else {
                            prompt.push_str(&format!("{label}. {opt_id}: {crit}\n"));
                        }
                    }
                    prompt.push_str("Answer:");
                    let mut ids = self.encode_ids(&prompt, budget);
                    if ids.is_empty() {
                        ids.push(0);
                    }
                    let n_toks = ids.len();
                    if let Some(h) = self.hidden_for_ids(&mut llm, &ids)? {
                        let raw = head.forward_batch(self.stream, &h, 1);
                        let logits: Vec<f32> = raw.into_iter().take(k_m).map(|v| v / head.temperature).collect();
                        if logits.len() == k_m {
                            return Ok((logits, n_toks));
                        }
                    }
                }
            }
        }

        let mut prompt = if q.instructions.is_empty() {
            format!("State:\n{}\n\nChoose the best option:\n", state_text)
        } else {
            format!("Question: {}\n\nState:\n{}\n\nChoose the best option:\n", q.instructions, state_text)
        };
        let mut labels = Vec::with_capacity(k_m);
        for (mi, (opt_id, crit)) in q.options.iter().enumerate() {
            let label = ((b'A' + (mi as u8 % 26)) as char).to_string();
            if crit.is_empty() {
                prompt.push_str(&format!("{label}. {opt_id}\n"));
            } else {
                prompt.push_str(&format!("{label}. {opt_id}: {crit}\n"));
            }
            labels.push(label);
        }
        prompt.push_str("Answer: ");
        let mut ids = self.encode_ids(&prompt, budget);
        if ids.is_empty() {
            ids.push(0);
        }
        let n_toks = ids.len();
        llm.prefill(&ids).map_err(|e| format!("kev-4b prefill: {e}"))?;
        let vocab_logits = llm.copy_logits().map_err(|e| format!("kev-4b copy_logits: {e}"))?;
        let temp = self.head.as_ref().map(|h| h.temperature).unwrap_or(1.0);
        let mut out_logits = Vec::with_capacity(k_m);
        for (mi, (opt_id, _)) in q.options.iter().enumerate() {
            let mut best = f32::NEG_INFINITY;
            for cand in [
                labels[mi].as_str(),
                &format!(" {}", labels[mi]),
                opt_id.as_str(),
                &format!(" {opt_id}"),
            ] {
                if let Ok(enc) = self.tokenizer.encode(cand, false) {
                    if let Some(&tid) = enc.get_ids().first() {
                        if let Some(&lv) = vocab_logits.get(tid as usize) {
                            if lv > best {
                                best = lv;
                            }
                        }
                    }
                }
            }
            out_logits.push(if best.is_finite() { best / temp } else { 0.0 });
        }
        Ok((out_logits, n_toks))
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
        let stream = shared_decision_stream();
        let backend = match arch {
            DecisionArch::Laya => LoadedDecisionBackend::Laya(LayaEngine::load(&path, stream)?),
            DecisionArch::Needle3 => LoadedDecisionBackend::Needle3(Needle3Engine::load(&path, stream)?),
            DecisionArch::Mirage => LoadedDecisionBackend::Mirage(MirageEngine::load(&path, stream)?),
            DecisionArch::Clef2 => LoadedDecisionBackend::Clef2(Clef2HeadEngine::load(&path, stream)?),
            DecisionArch::Kev4B => LoadedDecisionBackend::Kev4B(Kev4BEngine::load(&path, stream)?),
        };
        let model_id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(arch.id())
            .to_string();
        Ok(Arc::new(Self { arch, model_id, path, backend }))
    }

    pub(crate) fn encode_embedding(&self, text: &str, image_b64: Option<&str>) -> Result<(Vec<f32>, Option<f32>, usize), String> {
        match &self.backend {
            LoadedDecisionBackend::Needle3(eng) => {
                let (mut v, conf, nt) = eng.encode(text);
                l2_normalize(&mut v);
                Ok((v, Some(conf), nt))
            }
            LoadedDecisionBackend::Mirage(eng) => {
                let (v, nt) = eng.encode(text, image_b64);
                Ok((v, None, nt))
            }
            LoadedDecisionBackend::Clef2(eng) => {
                let (mut v, nt) = eng.project_text(text);
                l2_normalize(&mut v);
                Ok((v, None, nt))
            }
            LoadedDecisionBackend::Kev4B(eng) => {
                let (v, nt) = eng.encode_embedding(text)?;
                Ok((v, None, nt))
            }
            LoadedDecisionBackend::Laya(_) => {
                Err("Laya is a typed-decision model; use needle3 or mirage for /v1/embeddings".to_string())
            }
        }
    }

    fn score_question(
        &self,
        state_text: &str,
        image_b64: Option<&str>,
        q: &ParsedQuestion,
        alpha: f32,
    ) -> Result<(Value, Value, usize), String> {
        let query = if q.instructions.is_empty() {
            state_text.to_string()
        } else {
            format!("{}\n\nState:\n{state_text}", q.instructions)
        };
        let mut raw_logits = Vec::with_capacity(q.options.len());
        let mut extra_conf: Option<f32> = None;
        let mut act_prob: Option<f32> = None;
        let n_tokens;

        match &self.backend {
            LoadedDecisionBackend::Laya(eng) => {
                let (logits, ap, nt) = eng.score_question(state_text, q)?;
                raw_logits = logits;
                act_prob = ap;
                n_tokens = nt;
            }
            LoadedDecisionBackend::Kev4B(eng) => {
                let (logits, nt) = eng.score_question(state_text, q)?;
                raw_logits = logits;
                n_tokens = nt;
            }
            LoadedDecisionBackend::Needle3(eng) => {
                let opt_txts: Vec<String> = q
                    .options
                    .iter()
                    .map(|(opt_id, crit)| if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") })
                    .collect();
                let mut cached_embs: Vec<Option<Vec<f32>>> = Vec::with_capacity(opt_txts.len());
                let mut miss_indices: Vec<usize> = Vec::new();
                let mut batch_refs: Vec<&str> = Vec::with_capacity(1 + opt_txts.len());
                batch_refs.push(&query);
                for (oi, ot) in opt_txts.iter().enumerate() {
                    if let Some(v) = eng.opt_cache.get(ot) {
                        cached_embs.push(Some(v));
                    } else {
                        cached_embs.push(None);
                        miss_indices.push(oi);
                        batch_refs.push(ot.as_str());
                    }
                }
                let mut embs = eng.encode_batch(&batch_refs);
                let (mut q_emb, conf, nt) = embs.remove(0);
                n_tokens = nt;
                l2_normalize(&mut q_emb);
                extra_conf = Some(conf);
                for ((mut o_emb, _, _), oi) in embs.into_iter().zip(miss_indices.into_iter()) {
                    l2_normalize(&mut o_emb);
                    eng.opt_cache.put(opt_txts[oi].clone(), o_emb.clone());
                    cached_embs[oi] = Some(o_emb);
                }
                for (o_emb_opt, opt_txt) in cached_embs.into_iter().zip(opt_txts.iter()) {
                    let o_emb = o_emb_opt.unwrap_or_default();
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, opt_txt);
                    raw_logits.push(cos * 10.0 + lex * 4.5);
                }
            }
            LoadedDecisionBackend::Mirage(eng) => {
                let opt_txts: Vec<String> = q
                    .options
                    .iter()
                    .map(|(opt_id, crit)| if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") })
                    .collect();
                let mut cached_embs: Vec<Option<Vec<f32>>> = Vec::with_capacity(opt_txts.len());
                let mut miss_indices: Vec<usize> = Vec::new();
                let mut batch_items: Vec<(&str, Option<&str>)> = Vec::with_capacity(1 + opt_txts.len());
                batch_items.push((&query, image_b64));
                for (oi, ot) in opt_txts.iter().enumerate() {
                    if let Some(v) = eng.opt_cache.get(ot) {
                        cached_embs.push(Some(v));
                    } else {
                        cached_embs.push(None);
                        miss_indices.push(oi);
                        batch_items.push((ot.as_str(), None));
                    }
                }
                let mut embs = eng.encode_batch(&batch_items);
                let (q_emb, nt) = embs.remove(0);
                n_tokens = nt;
                for ((o_emb, _), oi) in embs.into_iter().zip(miss_indices.into_iter()) {
                    eng.opt_cache.put(opt_txts[oi].clone(), o_emb.clone());
                    cached_embs[oi] = Some(o_emb);
                }
                for (o_emb_opt, opt_txt) in cached_embs.into_iter().zip(opt_txts.iter()) {
                    let o_emb = o_emb_opt.unwrap_or_default();
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, opt_txt);
                    raw_logits.push(cos * 11.0 + lex * 4.0);
                }
            }
            LoadedDecisionBackend::Clef2(eng) => {
                let opt_txts: Vec<String> = q
                    .options
                    .iter()
                    .map(|(opt_id, crit)| if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") })
                    .collect();
                let mut cached_embs: Vec<Option<Vec<f32>>> = Vec::with_capacity(opt_txts.len());
                let mut miss_indices: Vec<usize> = Vec::new();
                let mut batch_refs: Vec<&str> = Vec::with_capacity(1 + opt_txts.len());
                batch_refs.push(&query);
                for (oi, ot) in opt_txts.iter().enumerate() {
                    if let Some(v) = eng.opt_cache.get(ot) {
                        cached_embs.push(Some(v));
                    } else {
                        cached_embs.push(None);
                        miss_indices.push(oi);
                        batch_refs.push(ot.as_str());
                    }
                }
                let mut embs = eng.project_texts_batch(&batch_refs);
                let (q_emb, nt) = embs.remove(0);
                n_tokens = nt;
                for ((o_emb, _), oi) in embs.into_iter().zip(miss_indices.into_iter()) {
                    eng.opt_cache.put(opt_txts[oi].clone(), o_emb.clone());
                    cached_embs[oi] = Some(o_emb);
                }
                for (o_emb_opt, opt_txt) in cached_embs.into_iter().zip(opt_txts.iter()) {
                    let o_emb = o_emb_opt.unwrap_or_default();
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, opt_txt);
                    raw_logits.push(cos * eng.logit_scale + lex * 4.0);
                }
            }
        }
        let sys_ans = build_systemone_answer(q, &raw_logits, alpha, extra_conf, act_prob);
        let oai_ans = build_openai_answer(q, &raw_logits, alpha, extra_conf, act_prob);
        Ok((sys_ans, oai_ans, n_tokens))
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

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn jev_confidence(probs: &[f32]) -> f32 {
    let k = probs.len();
    if k < 2 {
        return 1.0;
    }
    let ent: f64 = -probs
        .iter()
        .filter(|&&p| p > 1e-12)
        .map(|&p| (p as f64) * (p as f64).ln())
        .sum::<f64>();
    (1.0 - ent / (k as f64).ln()).clamp(0.0, 1.0) as f32
}

fn build_systemone_answer(
    q: &ParsedQuestion,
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
        pred_set.push(q.options[idx].0.clone());
        cum += p;
        if cum >= target_cov {
            break;
        }
    }
    let uniform = 1.0 / (q.options.len().max(1) as f32);
    let abstain = best_p < (1.0 - alpha).min(0.65) || (best_p - second_p) < 0.05;
    let unbound = (best_p - uniform).abs() < 0.04 && q.options.len() >= 3;
    let mut prob_map = serde_json::Map::new();
    let mut logit_map = serde_json::Map::new();
    for (i, (oid, _)) in q.options.iter().enumerate() {
        prob_map.insert(oid.clone(), json!(round4(probs[i] as f64)));
        logit_map.insert(oid.clone(), json!(round3(logits[i] as f64)));
    }
    let base_conf = jev_confidence(&probs);
    let confidence = extra_conf.map(|c| base_conf * 0.7 + c * 0.3).unwrap_or(base_conf);
    let entropy = -probs
        .iter()
        .filter(|&&p| p > 1e-9)
        .map(|&p| (p as f64) * (p as f64).ln())
        .sum::<f64>();

    match q.kind {
        QuestionKind::Noul => {
            let p_true = q.options.iter().position(|(k, _)| k == "true").map(|i| probs[i]).unwrap_or(best_p);
            json!({
                "type": "noul",
                "probability": round4(p_true as f64),
                "noul": round4(p_true as f64),
                "value": p_true >= 0.5,
                "answer": if p_true >= 0.5 { "true" } else { "false" },
                "confidence": round4(confidence as f64),
                "entropy": round3(entropy),
                "probabilities": prob_map,
                "logits": logit_map,
                "prediction_set": pred_set,
                "abstain": abstain,
                "unbound": unbound,
                "act_probability": act_prob.map(|v| round4(v as f64)),
            })
        }
        QuestionKind::Score => {
            let mut expected = 0.0f64;
            let mut legend = serde_json::Map::new();
            let mut breakdown = serde_json::Map::new();
            for (i, (oid, crit)) in q.options.iter().enumerate() {
                let lv = q.score_values.get(i).copied().unwrap_or(i as f32) as f64;
                expected += lv * (probs[i] as f64);
                legend.insert(oid.clone(), json!(if crit.is_empty() { oid.clone() } else { crit.clone() }));
                breakdown.insert(format!("level_{}", i + 1), json!(round4(probs[i] as f64)));
            }
            let exp_r = round4(expected);
            json!({
                "type": "score",
                "score": exp_r,
                "value": exp_r,
                "answer": format!("{exp_r}"),
                "probability": round4(best_p as f64),
                "confidence": round4(confidence as f64),
                "entropy": round3(entropy),
                "legend": legend,
                "probabilities": prob_map,
                "breakdown": breakdown,
                "logits": logit_map,
                "prediction_set": pred_set,
                "abstain": abstain,
                "unbound": unbound,
                "act_probability": act_prob.map(|v| round4(v as f64)),
            })
        }
        QuestionKind::Choice => {
            json!({
                "type": "choice",
                "choice": q.options[best_idx].0,
                "selected": q.options[best_idx].0,
                "value": q.options[best_idx].0,
                "answer": q.options[best_idx].0,
                "probability": round4(best_p as f64),
                "confidence": round4(confidence as f64),
                "entropy": round3(entropy),
                "probabilities": prob_map,
                "logits": logit_map,
                "prediction_set": pred_set,
                "abstain": abstain,
                "unbound": unbound,
                "act_probability": act_prob.map(|v| round4(v as f64)),
            })
        }
    }
}

fn build_openai_answer(
    q: &ParsedQuestion,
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
    let target_cov = (1.0 - alpha.clamp(0.01, 0.5)).clamp(0.5, 0.99);
    let mut pred_set = Vec::new();
    let mut cum = 0.0f32;
    for &(idx, p) in &ranked {
        pred_set.push(q.options[idx].0.clone());
        cum += p;
        if cum >= target_cov {
            break;
        }
    }
    let mut prob_map = serde_json::Map::new();
    for (i, (oid, _)) in q.options.iter().enumerate() {
        prob_map.insert(oid.clone(), json!(round4(probs[i] as f64)));
    }
    let base_conf = jev_confidence(&probs);
    let confidence = extra_conf.map(|c| base_conf * 0.7 + c * 0.3).unwrap_or(base_conf);

    match q.kind {
        QuestionKind::Noul => {
            let p_true = q.options.iter().position(|(k, _)| k == "true").map(|i| probs[i]).unwrap_or(best_p);
            json!({
                "name": q.id,
                "type": q.kind.openai_name(),
                "value": round4(p_true as f64),
                "confidence": round4(confidence as f64),
                "probabilities": prob_map,
                "prediction_set": pred_set,
                "act_probability": act_prob.map(|v| round4(v as f64)),
            })
        }
        QuestionKind::Choice => {
            json!({
                "name": q.id,
                "type": q.kind.openai_name(),
                "selected": q.options[best_idx].0,
                "value": q.options[best_idx].0,
                "confidence": round4(confidence as f64),
                "probabilities": prob_map,
                "prediction_set": pred_set,
                "act_probability": act_prob.map(|v| round4(v as f64)),
            })
        }
        QuestionKind::Score => {
            let mut expected = 0.0f64;
            let mut breakdown = serde_json::Map::new();
            for (i, (oid, _)) in q.options.iter().enumerate() {
                let lv = q.score_values.get(i).copied().unwrap_or((i + 1) as f32) as f64;
                expected += lv * (probs[i] as f64);
                let bkey = if oid.starts_with("level_") { oid.clone() } else { format!("level_{}", i + 1) };
                breakdown.insert(bkey, json!(round4(probs[i] as f64)));
            }
            json!({
                "name": q.id,
                "type": q.kind.openai_name(),
                "value": round4(expected),
                "confidence": round4(confidence as f64),
                "breakdown": breakdown,
                "probabilities": prob_map,
                "prediction_set": pred_set,
                "act_probability": act_prob.map(|v| round4(v as f64)),
            })
        }
    }
}

fn norm_decision_key(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect()
}

fn value_as_prob(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| {
        v.as_str().and_then(|s| {
            s.trim()
                .trim_end_matches('%')
                .parse::<f64>()
                .ok()
                .map(|x| if s.contains('%') { x / 100.0 } else { x })
        })
    })
}

fn resolve_single_token_choices(
    tok: &Tokenizer,
    options: &[(String, String)],
) -> Option<(Vec<i32>, Vec<String>)> {
    if options.len() < 2 || options.len() > 26 {
        return None;
    }
    let mut direct_ids: Vec<i32> = Vec::with_capacity(options.len());
    let mut direct_labels: Vec<String> = Vec::with_capacity(options.len());
    let mut direct_ok = true;
    for (oid, _) in options {
        if let Ok(enc) = tok.encode(oid.as_str(), false) {
            let ids = enc.get_ids();
            if ids.len() == 1 && !direct_ids.contains(&(ids[0] as i32)) {
                direct_ids.push(ids[0] as i32);
                direct_labels.push(oid.clone());
                continue;
            }
        }
        direct_ok = false;
        break;
    }
    if direct_ok && direct_ids.len() == options.len() {
        return Some((direct_ids, direct_labels));
    }
    let mut letter_ids: Vec<i32> = Vec::with_capacity(options.len());
    let mut letter_labels: Vec<String> = Vec::with_capacity(options.len());
    for i in 0..options.len() {
        let ch = ((b'A' + i as u8) as char).to_string();
        let enc = tok.encode(ch.as_str(), false).ok()?;
        let ids = enc.get_ids();
        if ids.len() != 1 || letter_ids.contains(&(ids[0] as i32)) {
            return None;
        }
        letter_ids.push(ids[0] as i32);
        letter_labels.push(ch);
    }
    Some((letter_ids, letter_labels))
}

async fn score_with_active_llm(
    state: &Arc<AppState>,
    state_text: &str,
    questions: &[ParsedQuestion],
    alpha: f32,
) -> Result<(serde_json::Map<String, Value>, Vec<Value>, usize), String> {
    let llm = state.get_llm();
    if llm.workers.is_empty() {
        return Err("no decision model or LLM is currently loaded".to_string());
    }
    let fast_logits_on = std::env::var("RAD_DECISION_LLM_FAST_LOGITS")
        .map(|v| v != "0")
        .unwrap_or(true);
    if fast_logits_on && !questions.is_empty() {
        let mut fast_map = serde_json::Map::new();
        let mut fast_arr = Vec::with_capacity(questions.len());
        let mut total_prompt_tokens = 0usize;
        let mut all_fast_ok = true;
        let state_salt = crate::types::hash_cache_salt(Some(state_text));
        for q in questions {
            let Some((cand_ids, cand_labels)) = resolve_single_token_choices(&llm.tokenizer, &q.options) else {
                all_fast_ok = false;
                break;
            };
            let mut opts_line = String::new();
            for (idx, ((oid, crit), lbl)) in q.options.iter().zip(cand_labels.iter()).enumerate() {
                if idx > 0 {
                    opts_line.push('\n');
                }
                if crit.is_empty() {
                    if lbl == oid {
                        opts_line.push_str(&format!("- {lbl}"));
                    } else {
                        opts_line.push_str(&format!("- {lbl}: {oid}"));
                    }
                } else if lbl == oid {
                    opts_line.push_str(&format!("- {lbl}: {crit}"));
                } else {
                    opts_line.push_str(&format!("- {lbl} ({oid}): {crit}"));
                }
            }
            let sys = "You are a calibrated decision classifier. Reply with ONLY the single best option token.";
            let user = format!(
                "State:\n{state_text}\n\nQuestion ({}): {}\nOptions:\n{opts_line}\nAnswer with exactly one of [{}]:",
                q.id,
                q.instructions,
                cand_labels.join(", ")
            );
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
            let mut prompt_ids: Vec<i32> = match llm.tokenizer.encode(prompt.as_str(), false) {
                Ok(enc) => enc.get_ids().iter().map(|&x| x as i32).collect(),
                Err(_) => {
                    all_fast_ok = false;
                    break;
                }
            };
            total_prompt_tokens += prompt_ids.len();
            let k_cands = cand_ids.len();
            prompt_ids.extend_from_slice(&cand_ids);
            let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
            let job = crate::types::GenJob {
                req_uid: crate::types::REQ_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                endpoint: "/v1/systemone/choice_logits",
                prompt_ids,
                images: Vec::new(),
                max_tokens: k_cands,
                enable_thinking: false,
                json_grammar: false,
                ignore_eos: false,
                cache_salt: state_salt,
                echo_logprobs: true,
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
            if llm.workers[0].job_tx.send(job).is_err() {
                all_fast_ok = false;
                break;
            }
            let mut got_logits: Option<Vec<f32>> = None;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    crate::types::GenEvent::PromptLogprobs(lps) => {
                        got_logits = Some(lps);
                    }
                    crate::types::GenEvent::Done { .. } => break,
                    crate::types::GenEvent::Error(_) => {
                        got_logits = None;
                        break;
                    }
                    _ => {}
                }
            }
            let Some(logits) = got_logits.filter(|v| v.len() == k_cands && v.iter().all(|x| x.is_finite())) else {
                all_fast_ok = false;
                break;
            };
            fast_map.insert(q.id.clone(), build_systemone_answer(q, &logits, alpha, None, None));
            fast_arr.push(build_openai_answer(q, &logits, alpha, None, None));
        }
        if all_fast_ok && fast_arr.len() == questions.len() {
            return Ok((fast_map, fast_arr, total_prompt_tokens));
        }
    }
    let mut q_block = String::new();
    let mut schema_ex = serde_json::Map::new();
    for q in questions {
        q_block.push_str(&format!("- {} ({}): {}\n  Options: ", q.id, q.kind.systemone_name(), q.instructions));
        let parts: Vec<String> = q
            .options
            .iter()
            .map(|(k, c)| if c.is_empty() { k.clone() } else { format!("{k} ({c})") })
            .collect();
        q_block.push_str(&parts.join(", "));
        q_block.push('\n');
        let mut o_ex = serde_json::Map::new();
        let u = (1.0 / (q.options.len().max(1) as f64) * 100.0).round() / 100.0;
        for (k, _) in &q.options {
            o_ex.insert(k.clone(), json!(u));
        }
        schema_ex.insert(q.id.clone(), Value::Object(o_ex));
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
    let n_prompt_tokens = prompt_ids.len();
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let job = crate::types::GenJob {
        req_uid: crate::types::REQ_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        endpoint: "/v1/systemone",
        prompt_ids,
        images: Vec::new(),
        max_tokens: (questions.len() * 64 + 128).clamp(256, 1024),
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
    let mut out_arr = Vec::with_capacity(questions.len());
    for q in questions {
        let qid_n = norm_decision_key(&q.id);
        let q_obj = parsed_val
            .get(&q.id)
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
        let mut parsed_probs: Vec<Option<f32>> = Vec::with_capacity(q.options.len());
        let mut any_parsed = false;
        for (oid, _) in &q.options {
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
        let mut logits = Vec::with_capacity(q.options.len());
        if any_parsed {
            for p_opt in parsed_probs {
                let pc = p_opt.unwrap_or(1e-4).clamp(1e-4, 0.9999);
                logits.push(pc.ln());
            }
        } else {
            for (oid, crit) in &q.options {
                let lex = lexical_overlap_score(&format!("{} {state_text}", q.instructions), &format!("{oid} {crit}"));
                logits.push(lex * 3.0);
            }
        }
        out_map.insert(q.id.clone(), build_systemone_answer(q, &logits, alpha, None, None));
        out_arr.push(build_openai_answer(q, &logits, alpha, None, None));
    }
    Ok((out_map, out_arr, n_prompt_tokens))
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

fn infer_score_range_from_instructions(instr: &str) -> (i32, i32) {
    let low = instr.to_ascii_lowercase();
    let nums: Vec<i32> = low
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<i32>().ok())
        .filter(|&n| n >= 0 && n <= 10)
        .collect();
    if nums.len() >= 2 && nums[1] > nums[0] && (nums[1] - nums[0]) <= 10 {
        return (nums[0], nums[1]);
    }
    (1, 5)
}

fn parse_single_question(qid: String, qv: &Value, default_score_base: f32) -> Option<ParsedQuestion> {
    if let Some(arr) = qv.as_array() {
        let mut opts: Vec<(String, String)> = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                opts.push((s.to_string(), String::new()));
            } else if let Some(id) = item.get("id").or_else(|| item.get("label")).or_else(|| item.get("name")).and_then(|x| x.as_str()) {
                let desc = item.get("description").or_else(|| item.get("criteria")).and_then(|x| x.as_str()).unwrap_or("");
                opts.push((id.to_string(), desc.to_string()));
            }
        }
        if !opts.is_empty() {
            return Some(ParsedQuestion {
                id: qid,
                kind: QuestionKind::Choice,
                instructions: String::new(),
                options: opts,
                score_values: Vec::new(),
            });
        }
        return None;
    }
    let qtype_raw = qv.get("type").and_then(|x| x.as_str()).unwrap_or("choice").to_ascii_lowercase();
    let kind = match qtype_raw.as_str() {
        "noul" | "predicate" | "bool" | "boolean" | "binary" => QuestionKind::Noul,
        "score" | "rubric" | "rating" | "ordinal" => QuestionKind::Score,
        _ => QuestionKind::Choice,
    };
    let instr = match qv.get("instructions").or_else(|| qv.get("question")).or_else(|| qv.get("prompt")) {
        Some(Value::String(s)) => s.clone(),
        Some(other) if !other.is_null() => serde_json::to_string(other).unwrap_or_default(),
        _ => String::new(),
    };
    let mut opts: Vec<(String, String)> = Vec::new();
    let mut score_values: Vec<f32> = Vec::new();

    match kind {
        QuestionKind::Noul => {
            let crit = qv.get("criteria").and_then(|x| x.as_object());
            let f_desc = crit
                .and_then(|m| m.get("false"))
                .and_then(|x| x.as_str())
                .unwrap_or("No, the statement does not hold.")
                .to_string();
            let t_desc = crit
                .and_then(|m| m.get("true"))
                .and_then(|x| x.as_str())
                .unwrap_or("Yes, the statement holds.")
                .to_string();
            opts.push(("false".to_string(), f_desc));
            opts.push(("true".to_string(), t_desc));
        }
        QuestionKind::Score => {
            if let Some(arr) = qv.get("criteria").or_else(|| qv.get("rubric")).or_else(|| qv.get("levels")).or_else(|| qv.get("options")).and_then(|x| x.as_array()) {
                for (i, item) in arr.iter().enumerate() {
                    let lv = default_score_base + i as f32;
                    let key = if default_score_base == 0.0 { format!("{i}") } else { format!("level_{}", i + 1) };
                    if let Some(s) = item.as_str() {
                        opts.push((key, s.to_string()));
                        score_values.push(lv);
                    } else if let Some(obj) = item.as_object() {
                        let k = obj.get("id").or_else(|| obj.get("label")).or_else(|| obj.get("name")).and_then(|x| x.as_str()).map(|s| s.to_string()).unwrap_or(key);
                        let desc = obj.get("description").or_else(|| obj.get("criteria")).and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let val = obj.get("value").or_else(|| obj.get("score")).and_then(|x| x.as_f64()).map(|f| f as f32).unwrap_or(lv);
                        opts.push((k, desc));
                        score_values.push(val);
                    }
                }
            } else if let Some(obj) = qv.get("criteria").or_else(|| qv.get("rubric")).or_else(|| qv.get("levels")).and_then(|x| x.as_object()) {
                for (i, (k, v)) in obj.iter().enumerate() {
                    let desc = v.as_str().map(|s| s.to_string()).unwrap_or_else(|| serde_json::to_string(v).unwrap_or_default());
                    let lv = k.trim_start_matches("level_").parse::<f32>().unwrap_or(default_score_base + i as f32);
                    opts.push((k.clone(), desc));
                    score_values.push(lv);
                }
            } else {
                let (lo, hi) = if let (Some(a), Some(b)) = (qv.get("min").and_then(|x| x.as_i64()), qv.get("max").and_then(|x| x.as_i64())) {
                    (a as i32, (b as i32).min(a as i32 + 10))
                } else {
                    infer_score_range_from_instructions(&instr)
                };
                for lv in lo..=hi {
                    opts.push((format!("level_{lv}"), format!("Level {lv} of {hi}")));
                    score_values.push(lv as f32);
                }
            }
        }
        QuestionKind::Choice => {
            if let Some(crit) = qv.get("criteria").and_then(|x| x.as_object()) {
                for (k, v) in crit {
                    let desc = match v {
                        Value::String(s) => s.clone(),
                        Value::Null => String::new(),
                        other => serde_json::to_string(other).unwrap_or_default(),
                    };
                    opts.push((k.clone(), desc));
                }
            } else if let Some(arr) = qv.get("options").or_else(|| qv.get("choices")).or_else(|| qv.get("criteria")).and_then(|x| x.as_array()) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        opts.push((s.to_string(), String::new()));
                    } else if let Some(id) = item.get("id").or_else(|| item.get("label")).or_else(|| item.get("name")).or_else(|| item.get("value")).and_then(|x| x.as_str()) {
                        let desc = item.get("description").or_else(|| item.get("criteria")).and_then(|x| x.as_str()).unwrap_or("");
                        opts.push((id.to_string(), desc.to_string()));
                    }
                }
            }
        }
    }

    if opts.is_empty() {
        return None;
    }
    Some(ParsedQuestion {
        id: qid,
        kind,
        instructions: instr,
        options: opts,
        score_values,
    })
}

fn parse_questions_map(qmap: &BTreeMap<String, Value>) -> Vec<ParsedQuestion> {
    let mut out = Vec::new();
    for (qid, qv) in qmap {
        if let Some(pq) = parse_single_question(qid.clone(), qv, 0.0) {
            out.push(pq);
        }
    }
    out
}

fn parse_questions_array(arr: &[Value]) -> Vec<ParsedQuestion> {
    let mut out = Vec::new();
    for (idx, qv) in arr.iter().take(400).enumerate() {
        let qid = qv
            .get("name")
            .or_else(|| qv.get("id"))
            .and_then(|x| x.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("q_{}", idx + 1));
        if let Some(pq) = parse_single_question(qid, qv, 1.0) {
            out.push(pq);
        }
    }
    out
}

fn extract_input_text_and_image(val: &Value) -> (String, Option<String>) {
    match val {
        Value::String(s) => (s.clone(), None),
        Value::Array(items) => {
            let mut texts = Vec::new();
            let mut img: Option<String> = None;
            for item in items {
                if let Some(s) = item.as_str() {
                    texts.push(s.to_string());
                } else if let Some(obj) = item.as_object() {
                    if let Some(t) = obj.get("text").and_then(|x| x.as_str()) {
                        texts.push(t.to_string());
                    } else if let Some(c) = obj.get("content") {
                        let (ct, ci) = extract_input_text_and_image(c);
                        if !ct.is_empty() {
                            if let Some(role) = obj.get("role").and_then(|x| x.as_str()) {
                                texts.push(format!("{role}: {ct}"));
                            } else {
                                texts.push(ct);
                            }
                        }
                        if img.is_none() && ci.is_some() {
                            img = ci;
                        }
                    } else if obj.get("type").and_then(|x| x.as_str()) == Some("image_url") || obj.get("type").and_then(|x| x.as_str()) == Some("input_image") {
                        let u = obj
                            .get("image_url")
                            .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|x| x.as_str())))
                            .or_else(|| obj.get("url").and_then(|x| x.as_str()));
                        if img.is_none() {
                            img = u.map(|s| s.to_string());
                        }
                    } else {
                        texts.push(serde_json::to_string(item).unwrap_or_default());
                    }
                }
            }
            (texts.join("\n"), img)
        }
        other => (serde_json::to_string_pretty(other).unwrap_or_default(), None),
    }
}

fn is_generic_decision_alias(want: &str) -> bool {
    want.is_empty()
        || want == "auto"
        || want == "jev"
        || want.starts_with("jev-")
        || want == "typesafe/jev-latest"
        || want == "typesafe/jev-1.13.0"
        || want == "kev"
        || want == "kev-latest"
        || want == "typesafe/kev-latest"
        || want == "gpt-6-luna"
        || want == "luna"
        || want == "systemone"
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
    let mut all = Vec::new();
    for d in &dirs {
        for item in scan_local_decision_models(d) {
            all.push(item);
        }
    }
    if is_generic_decision_alias(want_model) {
        for pref in ["laya", "clef-2"] {
            if let Some(found) = all.iter().find(|it| it["arch"].as_str() == Some(pref)) {
                if let Some(p) = found["path"].as_str() {
                    return Some(PathBuf::from(p));
                }
            }
        }
        return None;
    }
    for item in &all {
        let name = item["name"].as_str().unwrap_or("").to_ascii_lowercase();
        let arch = item["arch"].as_str().unwrap_or("").to_ascii_lowercase();
        if name == want_model || arch == want_model || name.contains(want_model) || arch.contains(want_model) {
            if let Some(p) = item["path"].as_str() {
                return Some(PathBuf::from(p));
            }
        }
    }
    None
}

async fn resolve_decision_engine(st: &Arc<AppState>, want_model: &str) -> Option<Arc<DecisionEngineHandle>> {
    let force_llm = want_model == "llm" || want_model == "llm-systemone";
    if force_llm {
        return None;
    }
    let generic = is_generic_decision_alias(want_model);
    let loaded = st.get_decision_engine();
    if let Some(ref d) = loaded {
        if !generic
            && (d.model_id.to_ascii_lowercase().contains(want_model)
                || d.arch.id() == want_model)
        {
            return Some(d.clone());
        }
    }
    if let Some(path) = find_local_decision_model_path(st, want_model) {
        if let Some(ref d) = loaded {
            if d.path == path {
                return Some(d.clone());
            }
        }
        let _guard = st.switch_lock.lock().await;
        st.set_decision_engine(None);
        if let Ok(Ok(handle)) = tokio::task::spawn_blocking(move || DecisionEngineHandle::load(path)).await {
            st.set_decision_engine(Some(handle.clone()));
            return Some(handle);
        }
    }
    if generic {
        return loaded;
    }
    None
}

async fn execute_decisions(
    st: &Arc<AppState>,
    want_model_raw: &str,
    state_text: String,
    image: Option<String>,
    parsed_qs: Vec<ParsedQuestion>,
    alpha: f32,
) -> Result<(String, String, String, serde_json::Map<String, Value>, Vec<Value>, usize), String> {
    let want_model = want_model_raw.trim().to_ascii_lowercase();
    if let Some(eng) = resolve_decision_engine(st, &want_model).await {
        let eng_c = eng.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<(serde_json::Map<String, Value>, Vec<Value>, usize), String> {
            let mut ans_map = serde_json::Map::new();
            let mut ans_arr = Vec::with_capacity(parsed_qs.len());
            let mut total_toks = 0usize;
            for q in &parsed_qs {
                let (sys_v, oai_v, nt) = eng_c.score_question(&state_text, image.as_deref(), q, alpha)?;
                ans_map.insert(q.id.clone(), sys_v);
                ans_arr.push(oai_v);
                total_toks += nt;
            }
            Ok((ans_map, ans_arr, total_toks))
        })
        .await
        .map_err(|e| format!("{e}"))??;
        return Ok((
            eng.model_id.clone(),
            eng.arch.id().to_string(),
            "single_forward_pass".to_string(),
            res.0,
            res.1,
            res.2,
        ));
    }
    let (ans_map, ans_arr, n_toks) = score_with_active_llm(st, &state_text, &parsed_qs, alpha).await?;
    let llm_name = st.get_llm().model_name.clone();
    Ok((
        llm_name,
        "llm-systemone".to_string(),
        "calibrated_llm_fallback".to_string(),
        ans_map,
        ans_arr,
        n_toks,
    ))
}

pub(crate) async fn handle_systemone(
    State(st): State<Arc<AppState>>,
    Json(req): Json<SystemOneRequest>,
) -> Response {
    let t0 = Instant::now();
    let alpha = req.alpha.unwrap_or(0.10).clamp(0.01, 0.5);
    let (state_text, inferred_img) = extract_input_text_and_image(&req.state);
    let img = req.image.or(inferred_img);
    let parsed_qs = parse_questions_map(&req.questions);
    if parsed_qs.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "questions must contain at least one question with options/criteria or type=noul/score" })),
        )
            .into_response();
    }
    let want = req.model.as_deref().unwrap_or("");
    match execute_decisions(&st, want, state_text, img, parsed_qs, alpha).await {
        Ok((model_id, arch, mode, answers, _, n_tokens)) => Json(json!({
            "object": "systemone.decision",
            "model": model_id,
            "architecture": arch,
            "mode": mode,
            "alpha": alpha,
            "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
            "answers": answers,
            "usage": {
                "input_tokens": n_tokens,
                "output_tokens": 0
            }
        }))
        .into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

pub(crate) async fn handle_openai_decisions(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let t0 = Instant::now();
    let is_openai_shape = body.get("questions").and_then(|v| v.as_array()).is_some()
        || (body.get("input").is_some() && body.get("state").is_none());
    if !is_openai_shape {
        if let Ok(sys_req) = serde_json::from_value::<SystemOneRequest>(body.clone()) {
            return handle_systemone(State(st), Json(sys_req)).await;
        }
    }
    let alpha = body.get("alpha").and_then(|v| v.as_f64()).map(|f| f as f32).unwrap_or(0.10).clamp(0.01, 0.5);
    let want = body.get("model").and_then(|v| v.as_str()).unwrap_or("gpt-6-luna");
    let input_val = body.get("input").or_else(|| body.get("state")).unwrap_or(&Value::Null);
    let (state_text, inferred_img) = extract_input_text_and_image(input_val);
    let img = body.get("image").and_then(|v| v.as_str()).map(|s| s.to_string()).or(inferred_img);
    let parsed_qs = if let Some(arr) = body.get("questions").and_then(|v| v.as_array()) {
        parse_questions_array(arr)
    } else if let Some(obj) = body.get("questions").and_then(|v| v.as_object()) {
        let mut bm = BTreeMap::new();
        for (k, v) in obj {
            bm.insert(k.clone(), v.clone());
        }
        parse_questions_map(&bm)
    } else {
        Vec::new()
    };
    if parsed_qs.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "questions must contain 1..400 predicate, choice, or score items" })),
        )
            .into_response();
    }
    let req_uid = crate::types::REQ_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    match execute_decisions(&st, want, state_text, img, parsed_qs, alpha).await {
        Ok((model_id, arch, mode, _, answers_arr, n_tokens)) => Json(json!({
            "id": format!("dec_{req_uid:012x}"),
            "object": "decision.response",
            "model": model_id,
            "architecture": arch,
            "mode": mode,
            "alpha": alpha,
            "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
            "answers": answers_arr,
            "usage": {
                "prompt_tokens": n_tokens,
                "completion_tokens": 0,
                "total_tokens": n_tokens
            }
        }))
        .into_response(),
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
            let category = match arch {
                DecisionArch::Needle3 | DecisionArch::Mirage => "embeddings_router",
                DecisionArch::Laya | DecisionArch::Clef2 | DecisionArch::Kev4B => "decision",
            };
            found.push(json!({
                "name": name,
                "arch": arch.id(),
                "category": category,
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
        json!({ "name": "laya", "repo": "convaiinnovations/laya", "arch": "laya", "category": "decision", "endpoints": ["/v1/systemone", "/v1/decisions", "/v1/classify"], "size": "2.2 GB", "desc": "Non-autoregressive calibrated typed-decision engine (ModernBERT-Large + 2-layer head + Jev/SystemOne/OpenAI Decisions)" }),
        json!({ "name": "clef-2", "repo": "Cloudflare/clef-2", "arch": "clef-2", "category": "decision", "endpoints": ["/v1/systemone", "/v1/decisions"], "size": "70 GB", "desc": "Cloudflare Qwen4 multimodal joint-schema decision model (single forward pass)" }),
        json!({ "name": "kev-4b", "repo": "jaredpalmer/kev-4b", "arch": "kev-4b", "category": "decision", "endpoints": ["/v1/systemone", "/v1/decisions"], "size": "180 MB", "desc": "Qwen3.5-4B calibrated multiple-choice SystemOne LoRA + pointer decision head (requires Qwen3.5-4B-Base)" }),
        json!({ "name": "needle3", "repo": "Cactus-Compute/needle3", "arch": "needle3", "category": "embeddings_router", "endpoints": ["/v1/embeddings", "/v1/tools/route", "/v1/extract"], "size": "275 MB", "desc": "121M compact on-device model for tool/function routing, structured extraction, and text embeddings" }),
        json!({ "name": "mirage", "repo": "Cactus-Compute/mirage", "arch": "mirage", "category": "embeddings_router", "endpoints": ["/v1/embeddings", "/v1/extract"], "size": "229 MB", "desc": "Compact multimodal text+image embedding, retrieval, and extraction model" }),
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
    st.set_decision_engine(None);
    let path = PathBuf::from(&p_trim);
    let res = tokio::task::spawn_blocking(move || DecisionEngineHandle::load(path)).await;
    match res {
        Ok(Ok(handle)) => {
            let info = json!({
                "name": handle.model_id,
                "arch": handle.arch.id(),
                "label": handle.arch.label(),
                "path": handle.path.to_string_lossy(),
            });
            st.set_decision_engine(Some(handle));
            Json(json!({ "ok": true, "active": info })).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "ok": false, "error": e }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "ok": false, "error": format!("{e}") }))).into_response(),
    }
}

#[derive(Deserialize)]
pub(crate) struct EmbeddingsRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) input: Value,
    #[serde(default)]
    pub(crate) image: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct ToolRouteRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) input: Option<Value>,
    #[serde(default)]
    pub(crate) messages: Option<Value>,
    pub(crate) tools: Vec<Value>,
    #[serde(default)]
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) threshold: Option<f32>,
    #[serde(default)]
    pub(crate) image: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct ExtractRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) input: Value,
    pub(crate) schema: serde_json::Map<String, Value>,
    #[serde(default)]
    pub(crate) image: Option<String>,
}

fn find_local_embed_model_path(st: &Arc<AppState>, want_model: &str, prefer_multimodal: bool) -> Option<PathBuf> {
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
    let mut all = Vec::new();
    for d in &dirs {
        for item in scan_local_decision_models(d) {
            all.push(item);
        }
    }
    let w = want_model.trim().to_ascii_lowercase();
    let generic = w.is_empty() || w == "auto" || w == "default" || w == "embeddings";
    if generic {
        let prefs: [&str; 2] = if prefer_multimodal { ["mirage", "needle3"] } else { ["needle3", "mirage"] };
        for pref in prefs {
            if let Some(found) = all.iter().find(|it| it["arch"].as_str() == Some(pref)) {
                if let Some(p) = found["path"].as_str() {
                    return Some(PathBuf::from(p));
                }
            }
        }
        return None;
    }
    for item in &all {
        let name = item["name"].as_str().unwrap_or("").to_ascii_lowercase();
        let arch = item["arch"].as_str().unwrap_or("").to_ascii_lowercase();
        if (arch == "needle3" || arch == "mirage" || arch == "clef-2")
            && (name == w || arch == w || name.contains(&w) || arch.contains(&w))
        {
            if let Some(p) = item["path"].as_str() {
                return Some(PathBuf::from(p));
            }
        }
    }
    None
}

async fn resolve_embed_engine(st: &Arc<AppState>, want_model: &str, prefer_multimodal: bool) -> Result<Arc<DecisionEngineHandle>, String> {
    let w = want_model.trim().to_ascii_lowercase();
    let generic = w.is_empty() || w == "auto" || w == "default" || w == "embeddings";
    let loaded = st.get_embed_engine();
    if let Some(ref d) = loaded {
        if !generic && (d.model_id.to_ascii_lowercase().contains(&w) || d.arch.id() == w) {
            return Ok(d.clone());
        }
    }
    let path = find_local_embed_model_path(st, &w, prefer_multimodal)
        .ok_or_else(|| "no local embedding/routing model found (download needle3 or mirage into models dir)".to_string())?;
    if let Some(ref d) = loaded {
        if d.path == path {
            return Ok(d.clone());
        }
    }
    let _guard = st.switch_lock.lock().await;
    let handle = tokio::task::spawn_blocking(move || DecisionEngineHandle::load(path))
        .await
        .map_err(|e| format!("{e}"))??;
    st.set_embed_engine(Some(handle.clone()));
    Ok(handle)
}

pub(crate) async fn handle_embeddings(
    State(st): State<Arc<AppState>>,
    Json(req): Json<EmbeddingsRequest>,
) -> Response {
    let t0 = Instant::now();
    let want = req.model.as_deref().unwrap_or("auto");
    let mut items: Vec<(String, Option<String>)> = Vec::new();
    match &req.input {
        Value::String(s) => items.push((s.clone(), req.image.clone())),
        Value::Array(arr) => {
            for item in arr {
                let (txt, img) = extract_input_text_and_image(item);
                items.push((txt, img.or_else(|| req.image.clone())));
            }
        }
        other => {
            let (txt, img) = extract_input_text_and_image(other);
            items.push((txt, img.or_else(|| req.image.clone())));
        }
    }
    if items.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "input must not be empty" }))).into_response();
    }
    let has_img = items.iter().any(|(_, im)| im.is_some());
    let eng = match resolve_embed_engine(&st, want, has_img).await {
        Ok(e) => e,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    };
    let eng_c = eng.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(Vec<Value>, usize, usize), String> {
        let mut data = Vec::with_capacity(items.len());
        let mut total_toks = 0usize;
        let mut dims = 0usize;
        for (idx, (txt, img)) in items.iter().enumerate() {
            let (vec, conf, nt) = eng_c.encode_embedding(txt, img.as_deref())?;
            dims = vec.len();
            total_toks += nt;
            let mut obj = json!({
                "object": "embedding",
                "index": idx,
                "embedding": vec
            });
            if let Some(c) = conf {
                obj["confidence"] = json!((c * 10000.0).round() / 10000.0);
            }
            data.push(obj);
        }
        Ok((data, total_toks, dims))
    })
    .await;
    match res {
        Ok(Ok((data, total_toks, dims))) => Json(json!({
            "object": "list",
            "model": eng.model_id,
            "architecture": eng.arch.id(),
            "dimensions": dims,
            "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
            "data": data,
            "usage": {
                "prompt_tokens": total_toks,
                "total_tokens": total_toks
            }
        }))
        .into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": format!("{e}") }))).into_response(),
    }
}

pub(crate) async fn handle_tools_route(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ToolRouteRequest>,
) -> Response {
    let t0 = Instant::now();
    if req.tools.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "tools list must not be empty" }))).into_response();
    }
    let (query_text, img_from_in) = if let Some(ref v) = req.input {
        extract_input_text_and_image(v)
    } else if let Some(ref m) = req.messages {
        extract_input_text_and_image(m)
    } else {
        (String::new(), None)
    };
    let img = req.image.clone().or(img_from_in);
    let want = req.model.as_deref().unwrap_or("needle3");
    let eng = match resolve_embed_engine(&st, want, img.is_some()).await {
        Ok(e) => e,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    };
    let top_k = req.top_k.unwrap_or(3).clamp(1, req.tools.len());
    let threshold = req.threshold.unwrap_or(0.25);
    let tools = req.tools;
    let eng_c = eng.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(Vec<Value>, Option<f32>, usize), String> {
        let (q_vec, q_conf, q_toks) = eng_c.encode_embedding(&query_text, img.as_deref())?;
        let mut raw_scores = Vec::with_capacity(tools.len());
        let mut names = Vec::with_capacity(tools.len());
        let mut descs = Vec::with_capacity(tools.len());
        for (idx, t) in tools.iter().enumerate() {
            let fn_obj = t.get("function").unwrap_or(t);
            let name = fn_obj.get("name").and_then(|x| x.as_str()).map(|s| s.to_string()).unwrap_or_else(|| format!("tool_{idx}"));
            let desc = fn_obj.get("description").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let params = fn_obj.get("parameters").map(|p| serde_json::to_string(p).unwrap_or_default()).unwrap_or_default();
            let spec = format!("{name}: {desc} {params}");
            let (t_vec, _, _) = eng_c.encode_embedding(&spec, None)?;
            let cos = dot_f32(&q_vec, &t_vec);
            let lex = lexical_overlap_score(&query_text, &format!("{name} {desc}"));
            raw_scores.push(cos * 10.0 + lex * 4.5);
            names.push(name);
            descs.push(desc);
        }
        let probs = softmax_temp(&raw_scores, 1.0);
        let mut order: Vec<usize> = (0..tools.len()).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
        let mut ranked = Vec::with_capacity(top_k);
        for &i in order.iter().take(top_k) {
            ranked.push(json!({
                "name": names[i],
                "description": descs[i],
                "probability": (probs[i] * 10000.0).round() / 10000.0,
                "score": (raw_scores[i] * 1000.0).round() / 1000.0,
                "should_call": probs[i] >= threshold
            }));
        }
        Ok((ranked, q_conf, q_toks))
    })
    .await;
    match res {
        Ok(Ok((ranked, q_conf, q_toks))) => {
            let best = ranked.first().cloned().unwrap_or(Value::Null);
            Json(json!({
                "object": "tool.route",
                "model": eng.model_id,
                "architecture": eng.arch.id(),
                "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
                "selected_tool": best.get("name").cloned().unwrap_or(Value::Null),
                "should_call": best.get("should_call").and_then(|v| v.as_bool()).unwrap_or(false),
                "confidence": q_conf.map(|c| (c * 10000.0).round() / 10000.0),
                "matches": ranked,
                "usage": {
                    "prompt_tokens": q_toks,
                    "total_tokens": q_toks
                }
            }))
            .into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": format!("{e}") }))).into_response(),
    }
}

pub(crate) async fn handle_extract(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ExtractRequest>,
) -> Response {
    let t0 = Instant::now();
    if req.schema.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "schema must contain at least one field" }))).into_response();
    }
    let (input_text, img_from_in) = extract_input_text_and_image(&req.input);
    let img = req.image.clone().or(img_from_in);
    let want = req.model.as_deref().unwrap_or(if img.is_some() { "mirage" } else { "needle3" });
    let eng = match resolve_embed_engine(&st, want, img.is_some()).await {
        Ok(e) => e,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    };
    let schema = req.schema;
    let eng_c = eng.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(serde_json::Map<String, Value>, serde_json::Map<String, Value>, usize), String> {
        let (doc_vec, doc_conf, doc_toks) = eng_c.encode_embedding(&input_text, img.as_deref())?;
        let mut spans: Vec<String> = Vec::new();
        for line in input_text.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                spans.push(trimmed.to_string());
                for part in trimmed.split(&[',', ';'][..]) {
                    let pt = part.trim();
                    if pt.len() >= 2 && pt != trimmed {
                        spans.push(pt.to_string());
                    }
                }
            }
        }
        let mut fields = serde_json::Map::new();
        let mut confs = serde_json::Map::new();
        for (fname, fspec) in &schema {
            let ftype = fspec.get("type").and_then(|v| v.as_str()).unwrap_or("string").to_ascii_lowercase();
            let fdesc = fspec.get("description").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(enum_arr) = fspec.get("enum").and_then(|v| v.as_array()) {
                let mut scores = Vec::with_capacity(enum_arr.len());
                let mut labels = Vec::with_capacity(enum_arr.len());
                for ev in enum_arr {
                    let es = ev.as_str().map(|s| s.to_string()).unwrap_or_else(|| ev.to_string());
                    let cand_txt = format!("{fname} ({fdesc}): {es}");
                    let (ev_vec, _, _) = eng_c.encode_embedding(&cand_txt, None)?;
                    let sc = dot_f32(&doc_vec, &ev_vec) * 10.0 + lexical_overlap_score(&input_text, &es) * 5.0;
                    scores.push(sc);
                    labels.push(ev.clone());
                }
                let probs = softmax_temp(&scores, 1.0);
                if let Some((bi, &bp)) = probs.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)) {
                    fields.insert(fname.clone(), labels[bi].clone());
                    confs.insert(fname.clone(), json!((bp * 10000.0).round() / 10000.0));
                }
                continue;
            }
            if ftype == "boolean" || ftype == "bool" {
                let mut matched_bool: Option<bool> = None;
                let fk_low = fname.to_ascii_lowercase();
                for sp in &spans {
                    let sp_low = sp.to_ascii_lowercase();
                    if let Some((lhs, rhs)) = sp_low.split_once(':').or_else(|| sp_low.split_once('=')) {
                        if lhs.trim().contains(&fk_low) {
                            let rv = rhs.trim();
                            if matches!(rv, "yes" | "true" | "1" | "approved" | "enabled" | "confirmed") {
                                matched_bool = Some(true);
                                break;
                            }
                            if matches!(rv, "no" | "false" | "0" | "denied" | "disabled" | "rejected") {
                                matched_bool = Some(false);
                                break;
                            }
                        }
                    }
                }
                if let Some(mb) = matched_bool {
                    fields.insert(fname.clone(), json!(mb));
                    confs.insert(fname.clone(), json!(0.99));
                    continue;
                }
                let (vt, _, _) = eng_c.encode_embedding(&format!("{fname} {fdesc}: yes true confirmed"), None)?;
                let (vf, _, _) = eng_c.encode_embedding(&format!("{fname} {fdesc}: no false absent denied"), None)?;
                let st_v = dot_f32(&doc_vec, &vt) * 10.0;
                let sf_v = dot_f32(&doc_vec, &vf) * 10.0;
                let probs = softmax_temp(&[st_v, sf_v], 1.0);
                fields.insert(fname.clone(), json!(probs[0] >= probs[1]));
                confs.insert(fname.clone(), json!((probs[0].max(probs[1]) * 10000.0).round() / 10000.0));
                continue;
            }
            let (q_vec, _, _) = eng_c.encode_embedding(&format!("{fname}: {fdesc}"), None)?;
            let mut best_span = String::new();
            let mut best_sc = f32::NEG_INFINITY;
            for sp in &spans {
                let (sv, _, _) = eng_c.encode_embedding(sp, None)?;
                let sc = dot_f32(&q_vec, &sv) + lexical_overlap_score(&format!("{fname} {fdesc}"), sp) * 0.6;
                if sc > best_sc {
                    best_sc = sc;
                    best_span = sp.clone();
                }
            }
            let extracted_str = if let Some((_, rhs)) = best_span.split_once(':') {
                rhs.trim().to_string()
            } else if let Some((_, rhs)) = best_span.split_once('=') {
                rhs.trim().to_string()
            } else {
                best_span
            };
            let val = if ftype == "number" || ftype == "integer" {
                let cleaned: String = extracted_str.chars().filter(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
                if ftype == "integer" {
                    cleaned.parse::<i64>().map(|n| json!(n)).unwrap_or_else(|_| json!(extracted_str))
                } else {
                    cleaned.parse::<f64>().map(|n| json!(n)).unwrap_or_else(|_| json!(extracted_str))
                }
            } else {
                json!(extracted_str)
            };
            fields.insert(fname.clone(), val);
            let c = doc_conf.unwrap_or(0.5).max(best_sc.clamp(0.0, 1.0));
            confs.insert(fname.clone(), json!((c * 10000.0).round() / 10000.0));
        }
        Ok((fields, confs, doc_toks))
    })
    .await;
    match res {
        Ok(Ok((fields, confs, doc_toks))) => Json(json!({
            "object": "extract.response",
            "model": eng.model_id,
            "architecture": eng.arch.id(),
            "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
            "data": fields,
            "confidence": confs,
            "usage": {
                "prompt_tokens": doc_toks,
                "total_tokens": doc_toks
            }
        }))
        .into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": format!("{e}") }))).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_emb_cache_hit_rate_and_eviction_order() {
        let cache = LruEmbCache::new(3);
        let options = vec!["opt_a", "opt_b", "opt_c"];
        let mut encode_calls = 0usize;
        for round in 0..4usize {
            let mut misses = 0usize;
            for &opt in &options {
                if cache.get(opt).is_none() {
                    misses += 1;
                    cache.put(opt.to_string(), vec![1.0, 2.0, 3.0]);
                }
            }
            encode_calls += 1 + misses;
            if round == 0 {
                assert_eq!(misses, 3);
            } else {
                assert_eq!(misses, 0);
            }
        }
        assert_eq!(encode_calls, 7);
        let (hits, misses, len) = cache.stats();
        assert_eq!(hits, 9);
        assert_eq!(misses, 3);
        assert_eq!(len, 3);

        assert!(cache.get("opt_a").is_some());
        cache.put("opt_d".to_string(), vec![4.0, 5.0, 6.0]);
        assert!(cache.get("opt_b").is_none());
        assert!(cache.get("opt_a").is_some());
        assert!(cache.get("opt_d").is_some());

        let disabled = LruEmbCache::new(0);
        disabled.put("k".to_string(), vec![1.0]);
        assert!(disabled.get("k").is_none());
    }

    #[test]
    fn resolve_single_token_choices_direct_and_letter_fallback() {
        let tok_json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "true": 1,
                    "false": 2,
                    "A": 3,
                    "B": 4,
                    "C": 5,
                    "yes": 6,
                    "no": 7,
                    "[UNK]": 0
                },
                "unk_token": "[UNK]"
            },
            "pre_tokenizer": { "type": "Whitespace" }
        }"#;
        let tok = Tokenizer::from_bytes(tok_json.as_bytes()).expect("build test tokenizer");
        let bool_opts = vec![
            ("false".to_string(), "No".to_string()),
            ("true".to_string(), "Yes".to_string()),
        ];
        let (ids, labels) = resolve_single_token_choices(&tok, &bool_opts).expect("direct single-token ids");
        assert_eq!(ids, vec![2, 1]);
        assert_eq!(labels, vec!["false".to_string(), "true".to_string()]);

        let multi_opts = vec![
            ("long option one".to_string(), "desc 1".to_string()),
            ("long option two".to_string(), "desc 2".to_string()),
            ("long option three".to_string(), "desc 3".to_string()),
        ];
        let (l_ids, l_labels) = resolve_single_token_choices(&tok, &multi_opts).expect("letter fallback ids");
        assert_eq!(l_ids, vec![3, 4, 5]);
        assert_eq!(l_labels, vec!["A".to_string(), "B".to_string(), "C".to_string()]);
    }
}
