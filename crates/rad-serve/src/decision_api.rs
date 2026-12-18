use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};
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

fn layer_norm_no_bias_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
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
        out[i] = ((x[i] as f64 - mean) as f32) * inv * w.get(i).copied().unwrap_or(1.0);
    }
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

fn precompute_rope_tables(max_len: usize, hd: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let mut freqs = vec![0.0f32; half];
    for i in 0..half {
        freqs[i] = 1.0 / theta.powf((2 * i) as f32 / hd as f32);
    }
    let mut cos_tbl = vec![0.0f32; max_len * half];
    let mut sin_tbl = vec![0.0f32; max_len * half];
    for pos in 0..max_len {
        let base = pos * half;
        let pf = pos as f32;
        for i in 0..half {
            let (sn, cs) = (pf * freqs[i]).sin_cos();
            cos_tbl[base + i] = cs;
            sin_tbl[base + i] = sn;
        }
    }
    (cos_tbl, sin_tbl)
}

fn apply_rope_head_tbl(vec: &mut [f32], cos_row: &[f32], sin_row: &[f32]) {
    let half = cos_row.len();
    for i in 0..half {
        let cs = cos_row[i];
        let sn = sin_row[i];
        let a = vec[i];
        let b = vec[i + half];
        vec[i] = a * cs - b * sn;
        vec[i + half] = b * cs + a * sn;
    }
}

struct LayaScratch {
    d_xq: DevBuf,
    d_in: DevBuf,
    d_out: DevBuf,
}

fn run_gpu_linear_batch(lin: &GpuLinear, s: HipStream, scratch: &mut LayaScratch, x_flat: &[f32], batch: usize, out: &mut Vec<f32>) -> Result<(), String> {
    let k = lin.n_in;
    let n = lin.n_out;
    out.resize(batch * n, 0.0);
    if batch == 0 {
        return Ok(());
    }
    let need_xq = batch * ((k + 31) / 32) * 40;
    if scratch.d_xq.len < need_xq {
        scratch.d_xq = dev_alloc(need_xq.max(4096)).map_err(|e| format!("{e}"))?;
    }
    let in_bytes = batch * k * 4;
    if scratch.d_in.len < in_bytes {
        scratch.d_in = dev_alloc(in_bytes.max(4096)).map_err(|e| format!("{e}"))?;
    }
    let out_bytes = batch * n * 4;
    if scratch.d_out.len < out_bytes {
        scratch.d_out = dev_alloc(out_bytes.max(4096)).map_err(|e| format!("{e}"))?;
    }
    let raw_in = unsafe { std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, in_bytes) };
    dev_copy_from(&mut scratch.d_in, raw_in, Some(s)).map_err(|e| format!("{e}"))?;
    lin.matmul(s, scratch.d_in.ptr as *const f32, scratch.d_xq.ptr, scratch.d_out.ptr as *mut f32, batch)
        .map_err(|e| format!("{e}"))?;
    unsafe { rad_hip::hipStreamSynchronize(s); }
    let raw_out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out_bytes) };
    dev_copy_to_host(&scratch.d_out, raw_out).map_err(|e| format!("{e}"))?;
    Ok(())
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

struct LayaHeadLayer {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    in_proj: GpuLinear,
    out_proj: GpuLinear,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    linear1: GpuLinear,
    linear2: GpuLinear,
}

struct LayaEngine {
    stream: HipStream,
    scratch: std::sync::Mutex<LayaScratch>,
    rope_local_cos: Vec<f32>,
    rope_local_sin: Vec<f32>,
    rope_global_cos: Vec<f32>,
    rope_global_sin: Vec<f32>,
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
    emb_norm: Vec<f32>,
    layers: Vec<ModernBertLayer>,
    final_norm: Vec<f32>,
    type_emb: Vec<f32>,
    head_layers: Vec<LayaHeadLayer>,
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
        let emb_norm = src.load_f32("encoder.embeddings.norm.weight").unwrap_or_else(|_| vec![1.0; dim]);
        let final_norm = src.load_f32("encoder.final_norm.weight").unwrap_or_else(|_| vec![1.0; dim]);
        let mut layers = Vec::new();
        for li in 0..48 {
            let p = format!("encoder.layers.{li}");
            let qkv_n = format!("{p}.attn.Wqkv.weight");
            if !src.has_tensor(&qkv_n) {
                break;
            }
            let wqkv = src.load_linear_gpu(&qkv_n, None, LinearFormat::Bf16).map_err(|e| format!("laya layer {li} wqkv: {e}"))?;
            let wo = src.load_linear_gpu(&format!("{p}.attn.Wo.weight"), None, LinearFormat::Bf16).map_err(|e| format!("laya layer {li} wo: {e}"))?;
            let wi = src.load_linear_gpu(&format!("{p}.mlp.Wi.weight"), None, LinearFormat::Bf16).map_err(|e| format!("laya layer {li} wi: {e}"))?;
            let wo_mlp = src.load_linear_gpu(&format!("{p}.mlp.Wo.weight"), None, LinearFormat::Bf16).map_err(|e| format!("laya layer {li} mlp wo: {e}"))?;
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
        let type_emb = src.load_f32("type_emb.weight").unwrap_or_else(|_| vec![0.0; 3 * dim]);
        let mut head_layers = Vec::new();
        for hi in 0..8 {
            let p = format!("head.layers.{hi}");
            let ip_n = format!("{p}.self_attn.in_proj_weight");
            if !src.has_tensor(&ip_n) {
                break;
            }
            let in_proj = src.load_linear_gpu(&ip_n, Some(&format!("{p}.self_attn.in_proj_bias")), LinearFormat::Bf16)
                .map_err(|e| format!("laya head {hi} in_proj: {e}"))?;
            let out_proj = src.load_linear_gpu(&format!("{p}.self_attn.out_proj.weight"), Some(&format!("{p}.self_attn.out_proj.bias")), LinearFormat::Bf16)
                .map_err(|e| format!("laya head {hi} out_proj: {e}"))?;
            let linear1 = src.load_linear_gpu(&format!("{p}.linear1.weight"), Some(&format!("{p}.linear1.bias")), LinearFormat::Bf16)
                .map_err(|e| format!("laya head {hi} linear1: {e}"))?;
            let linear2 = src.load_linear_gpu(&format!("{p}.linear2.weight"), Some(&format!("{p}.linear2.bias")), LinearFormat::Bf16)
                .map_err(|e| format!("laya head {hi} linear2: {e}"))?;
            let norm1_w = src.load_f32(&format!("{p}.norm1.weight")).unwrap_or_else(|_| vec![1.0; dim]);
            let norm1_b = src.load_f32(&format!("{p}.norm1.bias")).unwrap_or_else(|_| vec![0.0; dim]);
            let norm2_w = src.load_f32(&format!("{p}.norm2.weight")).unwrap_or_else(|_| vec![1.0; dim]);
            let norm2_b = src.load_f32(&format!("{p}.norm2.bias")).unwrap_or_else(|_| vec![0.0; dim]);
            head_layers.push(LayaHeadLayer { norm1_w, norm1_b, in_proj, out_proj, norm2_w, norm2_b, linear1, linear2 });
        }
        let scorer_ln_w = src.load_f32("scorer.0.weight").unwrap_or_else(|_| vec![1.0; dim]);
        let scorer_ln_b = src.load_f32("scorer.0.bias").unwrap_or_else(|_| vec![0.0; dim]);
        let scorer_fc1_w = src.load_f32("scorer.1.weight").unwrap_or_default();
        let scorer_fc1_b = src.load_f32("scorer.1.bias").unwrap_or_else(|_| vec![0.0; dim]);
        let scorer_fc2_w = src.load_f32("scorer.3.weight").unwrap_or_default();
        let scorer_fc2_b = src.load_f32("scorer.3.bias").ok().and_then(|v| v.first().copied()).unwrap_or(0.0);
        let act_w0 = src.load_f32("act_head.0.weight").ok();
        let act_b0 = src.load_f32("act_head.0.bias").ok();
        let act_w2 = src.load_f32("act_head.2.weight").ok();
        let act_b2 = src.load_f32("act_head.2.bias").ok();
        let n_heads = (dim / 64).max(1);
        let hd = dim / n_heads;
        let (rope_local_cos, rope_local_sin) = precompute_rope_tables(max_len, hd, 10000.0);
        let (rope_global_cos, rope_global_sin) = precompute_rope_tables(max_len, hd, 160000.0);
        let max_io = max_len * dim * 6 * 4;
        let d_xq = dev_alloc(max_len * ((dim * 4 + 31) / 32) * 40).map_err(|e| format!("{e}"))?;
        let d_in = dev_alloc(max_io.max(4096)).map_err(|e| format!("{e}"))?;
        let d_out = dev_alloc(max_io.max(4096)).map_err(|e| format!("{e}"))?;
        let scratch = std::sync::Mutex::new(LayaScratch { d_xq, d_in, d_out });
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
            rope_local_cos,
            rope_local_sin,
            rope_global_cos,
            rope_global_sin,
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
            emb_norm,
            layers,
            final_norm,
            type_emb,
            head_layers,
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
        let mut h = vec![0.0f32; n * dim];
        for (t, &id) in ids.iter().enumerate() {
            let off = id * dim;
            let raw = if off + dim <= self.tok_emb.len() {
                &self.tok_emb[off..off + dim]
            } else {
                &self.tok_emb[0..dim]
            };
            layer_norm_no_bias_into(raw, &self.emb_norm, 1e-5, &mut h[t * dim..(t + 1) * dim]);
        }

        let nh = self.n_heads;
        let hd = dim / nh;
        let half_hd = hd / 2;
        let scale = 1.0 / (hd as f32).sqrt();
        let n_threads = if n >= 32 {
            std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8)
        } else {
            1
        };
        let mut scratch = self.scratch.lock().map_err(|_| "laya scratch poisoned".to_string())?;
        let mut x_in = vec![0.0f32; n * dim];
        let mut qkv = Vec::with_capacity(n * 3 * dim);
        let mut aout = vec![0.0f32; n * dim];
        let mut proj = Vec::with_capacity(n * dim);
        let mut wi_out = Vec::with_capacity(n * dim * 6);
        let mut act = Vec::with_capacity(n * dim * 3);
        let mut mlp_out = Vec::with_capacity(n * dim);
        let mut scores_buf = vec![0.0f32; n];

        for layer in &self.layers {
            if let Some(ref an) = layer.attn_norm {
                for t in 0..n {
                    layer_norm_no_bias_into(&h[t * dim..(t + 1) * dim], an, 1e-5, &mut x_in[t * dim..(t + 1) * dim]);
                }
            } else {
                x_in.copy_from_slice(&h);
            }
            run_gpu_linear_batch(&layer.wqkv, self.stream, &mut scratch, &x_in, n, &mut qkv)?;
            let stride3 = 3 * dim;
            let (cos_tbl, sin_tbl) = if layer.is_global {
                (&self.rope_global_cos, &self.rope_global_sin)
            } else {
                (&self.rope_local_cos, &self.rope_local_sin)
            };
            for t in 0..n {
                let row = &mut qkv[t * stride3..(t + 1) * stride3];
                let cos_row = &cos_tbl[t * half_hd..(t + 1) * half_hd];
                let sin_row = &sin_tbl[t * half_hd..(t + 1) * half_hd];
                for head in 0..nh {
                    apply_rope_head_tbl(&mut row[head * hd..(head + 1) * hd], cos_row, sin_row);
                    apply_rope_head_tbl(&mut row[dim + head * hd..dim + (head + 1) * hd], cos_row, sin_row);
                }
            }
            aout.fill(0.0);
            let is_global = layer.is_global;
            let qkv_ref = &qkv[..];
            if n_threads <= 1 {
                for t in 0..n {
                    let q_row = &qkv_ref[t * stride3..t * stride3 + dim];
                    let o_row = &mut aout[t * dim..(t + 1) * dim];
                    let j0 = if is_global { 0 } else { t.saturating_sub(64) };
                    let j1 = if is_global { n } else { (t + 65).min(n) };
                    let win = j1 - j0;
                    for head in 0..nh {
                        let h0 = head * hd;
                        let mut mx = f32::NEG_INFINITY;
                        for j in j0..j1 {
                            let k_row = &qkv_ref[j * stride3 + dim + h0..j * stride3 + dim + h0 + hd];
                            let mut d = 0.0f32;
                            for kk in 0..hd {
                                d += q_row[h0 + kk] * k_row[kk];
                            }
                            let sv = d * scale;
                            scores_buf[j - j0] = sv;
                            if sv > mx {
                                mx = sv;
                            }
                        }
                        let mut sum = 0.0f32;
                        for sv in &mut scores_buf[..win] {
                            *sv = (*sv - mx).exp();
                            sum += *sv;
                        }
                        let inv = 1.0 / sum.max(1e-9);
                        for j in j0..j1 {
                            let w = scores_buf[j - j0] * inv;
                            let v_row = &qkv_ref[j * stride3 + 2 * dim + h0..j * stride3 + 2 * dim + h0 + hd];
                            for kk in 0..hd {
                                o_row[h0 + kk] += w * v_row[kk];
                            }
                        }
                    }
                }
            } else {
                let chunk_t = (n + n_threads - 1) / n_threads;
                std::thread::scope(|sc| {
                    for (ci, out_chunk) in aout.chunks_mut(chunk_t * dim).enumerate() {
                        let t_start = ci * chunk_t;
                        let t_cnt = out_chunk.len() / dim;
                        sc.spawn(move || {
                            let mut scores = vec![0.0f32; n];
                            for lt in 0..t_cnt {
                                let t = t_start + lt;
                                let q_row = &qkv_ref[t * stride3..t * stride3 + dim];
                                let o_row = &mut out_chunk[lt * dim..(lt + 1) * dim];
                                let j0 = if is_global { 0 } else { t.saturating_sub(64) };
                                let j1 = if is_global { n } else { (t + 65).min(n) };
                                let win = j1 - j0;
                                for head in 0..nh {
                                    let h0 = head * hd;
                                    let mut mx = f32::NEG_INFINITY;
                                    for j in j0..j1 {
                                        let k_row = &qkv_ref[j * stride3 + dim + h0..j * stride3 + dim + h0 + hd];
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
                                        let v_row = &qkv_ref[j * stride3 + 2 * dim + h0..j * stride3 + 2 * dim + h0 + hd];
                                        for kk in 0..hd {
                                            o_row[h0 + kk] += w * v_row[kk];
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
            }
            run_gpu_linear_batch(&layer.wo, self.stream, &mut scratch, &aout, n, &mut proj)?;
            for i in 0..h.len() {
                h[i] += proj[i];
            }
            for t in 0..n {
                layer_norm_no_bias_into(&h[t * dim..(t + 1) * dim], &layer.mlp_norm, 1e-5, &mut x_in[t * dim..(t + 1) * dim]);
            }
            run_gpu_linear_batch(&layer.wi, self.stream, &mut scratch, &x_in, n, &mut wi_out)?;
            let wi_dim = layer.wi.n_out;
            let half = wi_dim / 2;
            act.resize(n * half, 0.0);
            for t in 0..n {
                let src_row = &wi_out[t * wi_dim..(t + 1) * wi_dim];
                let dst_row = &mut act[t * half..(t + 1) * half];
                for i in 0..half {
                    dst_row[i] = gelu(src_row[i]) * src_row[half + i];
                }
            }
            run_gpu_linear_batch(&layer.wo_mlp, self.stream, &mut scratch, &act, n, &mut mlp_out)?;
            for i in 0..h.len() {
                h[i] += mlp_out[i];
            }
        }

        let qt_id = q.kind.type_id().min(2);
        let te_off = qt_id * dim;
        for t in 0..n {
            layer_norm_no_bias_into(&h[t * dim..(t + 1) * dim], &self.final_norm, 1e-5, &mut x_in[t * dim..(t + 1) * dim]);
            let dst = &mut h[t * dim..(t + 1) * dim];
            let src_n = &x_in[t * dim..(t + 1) * dim];
            for i in 0..dim {
                let tv = self.type_emb.get(te_off + i).copied().unwrap_or(0.0);
                dst[i] = src_n[i] + tv;
            }
        }

        for hl in &self.head_layers {
            for t in 0..n {
                layer_norm_bias_into(&h[t * dim..(t + 1) * dim], &hl.norm1_w, &hl.norm1_b, 1e-5, &mut x_in[t * dim..(t + 1) * dim]);
            }
            run_gpu_linear_batch(&hl.in_proj, self.stream, &mut scratch, &x_in, n, &mut qkv)?;
            let stride3 = 3 * dim;
            aout.fill(0.0);
            let qkv_ref = &qkv[..];
            if n_threads <= 1 {
                for t in 0..n {
                    let q_row = &qkv_ref[t * stride3..t * stride3 + dim];
                    let o_row = &mut aout[t * dim..(t + 1) * dim];
                    for head in 0..nh {
                        let h0 = head * hd;
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..n {
                            let k_row = &qkv_ref[j * stride3 + dim + h0..j * stride3 + dim + h0 + hd];
                            let mut d = 0.0f32;
                            for kk in 0..hd {
                                d += q_row[h0 + kk] * k_row[kk];
                            }
                            let sv = d * scale;
                            scores_buf[j] = sv;
                            if sv > mx {
                                mx = sv;
                            }
                        }
                        let mut sum = 0.0f32;
                        for sv in &mut scores_buf[..n] {
                            *sv = (*sv - mx).exp();
                            sum += *sv;
                        }
                        let inv = 1.0 / sum.max(1e-9);
                        for j in 0..n {
                            let w = scores_buf[j] * inv;
                            let v_row = &qkv_ref[j * stride3 + 2 * dim + h0..j * stride3 + 2 * dim + h0 + hd];
                            for kk in 0..hd {
                                o_row[h0 + kk] += w * v_row[kk];
                            }
                        }
                    }
                }
            } else {
                let chunk_t = (n + n_threads - 1) / n_threads;
                std::thread::scope(|sc| {
                    for (ci, out_chunk) in aout.chunks_mut(chunk_t * dim).enumerate() {
                        let t_start = ci * chunk_t;
                        let t_cnt = out_chunk.len() / dim;
                        sc.spawn(move || {
                            let mut scores = vec![0.0f32; n];
                            for lt in 0..t_cnt {
                                let t = t_start + lt;
                                let q_row = &qkv_ref[t * stride3..t * stride3 + dim];
                                let o_row = &mut out_chunk[lt * dim..(lt + 1) * dim];
                                for head in 0..nh {
                                    let h0 = head * hd;
                                    let mut mx = f32::NEG_INFINITY;
                                    for j in 0..n {
                                        let k_row = &qkv_ref[j * stride3 + dim + h0..j * stride3 + dim + h0 + hd];
                                        let mut d = 0.0f32;
                                        for kk in 0..hd {
                                            d += q_row[h0 + kk] * k_row[kk];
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
                                        let v_row = &qkv_ref[j * stride3 + 2 * dim + h0..j * stride3 + 2 * dim + h0 + hd];
                                        for kk in 0..hd {
                                            o_row[h0 + kk] += w * v_row[kk];
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
            }
            run_gpu_linear_batch(&hl.out_proj, self.stream, &mut scratch, &aout, n, &mut proj)?;
            for i in 0..h.len() {
                h[i] += proj[i];
            }
            for t in 0..n {
                layer_norm_bias_into(&h[t * dim..(t + 1) * dim], &hl.norm2_w, &hl.norm2_b, 1e-5, &mut x_in[t * dim..(t + 1) * dim]);
            }
            run_gpu_linear_batch(&hl.linear1, self.stream, &mut scratch, &x_in, n, &mut wi_out)?;
            for v in &mut wi_out {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            run_gpu_linear_batch(&hl.linear2, self.stream, &mut scratch, &wi_out, n, &mut mlp_out)?;
            for i in 0..h.len() {
                h[i] += mlp_out[i];
            }
        }
        drop(scratch);

        let temp = self.temp_for(q.kind, markers.len());
        let mut raw_logits = Vec::with_capacity(markers.len());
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
        eprintln!("rad-decision Needle 3 loaded: {} layers, dim={}, vocab={}, tok={}", n_layers, dim, vocab, tokenizer.is_some());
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
        })
    }

    fn encode(&self, text: &str) -> (Vec<f32>, f32, usize) {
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
        (out, conf, n_toks)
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

    fn encode(&self, text: &str, image_b64: Option<&str>) -> (Vec<f32>, usize) {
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
        for i in 0..self.body_norms.len() {
            let xn = rms_norm(&x, &self.body_norms[i], 1e-5);
            let nrm = xn.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
            for d in 0..self.dim {
                let gx = xn[d] / nrm;
                x[d] += self.grn_gamma[i][d] * (xn[d] * gx) + self.grn_beta[i][d];
            }
        }
        l2_normalize(&mut x);
        (x, n_toks.max(1))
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

    fn project_text(&self, text: &str) -> (Vec<f32>, usize) {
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
        (out, n_toks.max(1))
    }
}

enum LoadedDecisionBackend {
    Laya(LayaEngine),
    Needle3(Needle3Engine),
    Mirage(MirageEngine),
    Clef2(Clef2HeadEngine),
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
            DecisionArch::Needle3 => LoadedDecisionBackend::Needle3(Needle3Engine::load(&path)?),
            DecisionArch::Mirage => LoadedDecisionBackend::Mirage(MirageEngine::load(&path)?),
            DecisionArch::Clef2 => LoadedDecisionBackend::Clef2(Clef2HeadEngine::load(&path)?),
            DecisionArch::Kev4B => {
                return Err(format!(
                    "Kev-4B at {} is a LoRA adapter requiring Qwen/Qwen3.5-4B-Base + head.pt; use Laya or active Qwen4 LLM for local Jev/SystemOne scoring",
                    path.display()
                ));
            }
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
            LoadedDecisionBackend::Needle3(eng) => {
                let (mut q_emb, conf, nt) = eng.encode(&query);
                n_tokens = nt;
                l2_normalize(&mut q_emb);
                extra_conf = Some(conf);
                for (opt_id, crit) in &q.options {
                    let opt_txt = if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") };
                    let (mut o_emb, _, _) = eng.encode(&opt_txt);
                    l2_normalize(&mut o_emb);
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, &opt_txt);
                    raw_logits.push(cos * 10.0 + lex * 4.5);
                }
            }
            LoadedDecisionBackend::Mirage(eng) => {
                let (q_emb, nt) = eng.encode(&query, image_b64);
                n_tokens = nt;
                for (opt_id, crit) in &q.options {
                    let opt_txt = if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") };
                    let (o_emb, _) = eng.encode(&opt_txt, None);
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, &opt_txt);
                    raw_logits.push(cos * 11.0 + lex * 4.0);
                }
            }
            LoadedDecisionBackend::Clef2(eng) => {
                let (q_emb, nt) = eng.project_text(&query);
                n_tokens = nt;
                for (opt_id, crit) in &q.options {
                    let opt_txt = if crit.is_empty() { opt_id.clone() } else { format!("{opt_id}: {crit}") };
                    let (o_emb, _) = eng.project_text(&opt_txt);
                    let cos = dot_f32(&q_emb, &o_emb);
                    let lex = lexical_overlap_score(&query, &opt_txt);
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
