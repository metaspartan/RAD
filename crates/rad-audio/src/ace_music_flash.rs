use crate::ace_music_decoder::{normalize_and_soft_clip_stereo, AceMusicDecoder};
use crate::ace_music_dit::AceMusicDit;
use crate::config::AudioConfig;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::weights::{
    dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource,
};
use rad_hip::{DevBuf, HipStream};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct AceMusicFlashParams<'a> {
    pub prompt: &'a str,
    pub lyrics: Option<&'a str>,
    pub duration_seconds: Option<f32>,
    pub bpm: Option<f32>,
    pub steps: usize,
    pub seed: u64,
    pub use_abc: bool,
}

#[derive(Debug, Clone)]
pub struct PlanMeta {
    pub bpm: Option<String>,
    pub caption: Option<String>,
    pub duration: Option<f32>,
    pub keyscale: Option<String>,
    pub language: Option<String>,
    pub timesignature: Option<String>,
}

pub fn is_instrumental_lyrics(raw: &str) -> bool {
    let lines: Vec<&str> = raw.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() {
        return true;
    }
    lines.iter().all(|line| {
        let mut s = *line;
        loop {
            s = s.trim();
            if s.is_empty() {
                return true;
            }
            if !s.starts_with('[') {
                return false;
            }
            if let Some(end) = s.find(']') {
                s = &s[end + 1..];
            } else {
                return false;
            }
        }
    })
}

pub fn normalize_lyrics(raw: Option<&str>) -> String {
    let txt = raw.unwrap_or("").replace("\r\n", "\n").replace('\r', "\n");
    let cleaned: String = txt
        .lines()
        .map(|l| l.trim())
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string();
    if is_instrumental_lyrics(&cleaned) {
        "[Instrumental]".to_string()
    } else {
        cleaned
    }
}

pub fn build_lm_chat_prompt(caption: &str, lyrics: Option<&str>, use_abc: bool) -> String {
    let norm_lyr = normalize_lyrics(lyrics);
    let mut user_body = format!("# Caption\n{}\n\n# Lyric\n{}", caption.trim(), norm_lyr);
    if user_body.chars().count() > 4096 {
        user_body = user_body.chars().take(4096).collect();
    }
    let abc_flag = if use_abc { "true" } else { "false" };
    let user_prompt = format!("{user_body}\n\n# Reference\nnone\nuse_abc: {abc_flag}");
    format!(
        "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    )
}

pub fn parse_plan_yaml(plan_text: &str) -> PlanMeta {
    let mut meta = PlanMeta {
        bpm: None,
        caption: None,
        duration: None,
        keyscale: None,
        language: None,
        timesignature: None,
    };
    let inner = plan_text
        .split("<think>")
        .nth(1)
        .unwrap_or(plan_text)
        .split("</think>")
        .next()
        .unwrap_or(plan_text);
    for line in inner.lines() {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
            if val.is_empty() {
                continue;
            }
            match key.as_str() {
                "bpm" => meta.bpm = Some(val),
                "caption" => meta.caption = Some(val),
                "duration" => {
                    let num_s: String = val.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
                    if let Ok(d) = num_s.parse::<f32>() {
                        meta.duration = Some(d);
                    }
                }
                "keyscale" => meta.keyscale = Some(val),
                "language" => meta.language = Some(val),
                "timesignature" => meta.timesignature = Some(val),
                _ => {}
            }
        }
    }
    meta
}

fn guess_lyrics_language(lyrics: &str) -> &'static str {
    let mut cjk = 0usize;
    let mut kana = 0usize;
    let mut hangul = 0usize;
    let mut cyrillic = 0usize;
    let mut arabic = 0usize;
    let mut hebrew = 0usize;
    let mut devanagari = 0usize;
    let mut thai = 0usize;
    for ch in lyrics.chars() {
        let u = ch as u32;
        if (0x3040..=0x30FF).contains(&u) {
            kana += 1;
        } else if (0xAC00..=0xD7AF).contains(&u) || (0x1100..=0x11FF).contains(&u) {
            hangul += 1;
        } else if (0x4E00..=0x9FFF).contains(&u) {
            cjk += 1;
        } else if (0x0400..=0x04FF).contains(&u) {
            cyrillic += 1;
        } else if (0x0600..=0x06FF).contains(&u) {
            arabic += 1;
        } else if (0x0590..=0x05FF).contains(&u) {
            hebrew += 1;
        } else if (0x0900..=0x097F).contains(&u) {
            devanagari += 1;
        } else if (0x0E00..=0x0E7F).contains(&u) {
            thai += 1;
        }
    }
    if kana > 0 {
        "ja"
    } else if hangul > 0 {
        "ko"
    } else if cjk > 0 {
        "zh"
    } else if cyrillic > 0 {
        "ru"
    } else if arabic > 0 {
        "ar"
    } else if hebrew > 0 {
        "he"
    } else if devanagari > 0 {
        "hi"
    } else if thai > 0 {
        "th"
    } else {
        "en"
    }
}

pub fn build_dit_prompt_text(caption: &str, meta: &PlanMeta, duration_secs: f32) -> String {
    let eff_cap = meta
        .caption
        .as_deref()
        .filter(|s| s.len() >= 12)
        .unwrap_or(caption)
        .trim();
    let bpm = meta.bpm.as_deref().unwrap_or("N/A");
    let ts_raw = meta.timesignature.as_deref().unwrap_or("N/A");
    let ts = ts_raw.replace("time signature", "").trim().to_string();
    let ts_eff = if ts.is_empty() { "N/A" } else { ts.as_str() };
    let ks = meta.keyscale.as_deref().unwrap_or("N/A");
    let dur_i = duration_secs.ceil().max(1.0) as u32;
    format!(
        "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{eff_cap}\n\n# Metas\n- bpm: {bpm}\n- timesignature: {ts_eff}\n- keyscale: {ks}\n- duration: {dur_i} seconds\n<|endoftext|>\n"
    )
}

pub fn build_dit_lyrics_text(lyrics: &str, meta: &PlanMeta) -> String {
    let lang = if is_instrumental_lyrics(lyrics) {
        "zxx".to_string()
    } else {
        meta.language
            .as_deref()
            .and_then(|s| s.split([',', ' ', '/']).next())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| {
                !s.is_empty()
                    && !matches!(
                        s.as_str(),
                        "unknown" | "und" | "zxx" | "none" | "null" | "n/a"
                    )
            })
            .unwrap_or_else(|| guess_lyrics_language(lyrics).to_string())
    };
    format!("# Languages\n{lang}\n\n# Lyric\n{lyrics}<|endoftext|>\n")
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16777216.0
    }
}

pub fn apply_window_rep_penalty(logits: &mut [f32], history: &[usize], penalty: f32, window: usize) {
    if window == 0 || (penalty - 1.0).abs() < 1e-6 || history.is_empty() {
        return;
    }
    let start = history.len().saturating_sub(window);
    let mut counts: HashMap<usize, i32> = HashMap::new();
    for &tok in &history[start..] {
        *counts.entry(tok).or_insert(0) += 1;
    }
    for (tok, c) in counts {
        if tok < logits.len() {
            let factor = (penalty as f64).powi(c) as f32;
            let v = logits[tok];
            logits[tok] = if v < 0.0 { v * factor } else { v / factor };
        }
    }
}

pub fn logits_to_filtered_probs(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<(usize, f32)> {
    let temp = temperature.max(1e-5);
    let k = top_k.max(1).min(logits.len());
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    let mut min_val = f32::NEG_INFINITY;
    let mut min_idx = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() || v <= -1e20 {
            continue;
        }
        if top.len() < k {
            top.push((i, v));
            if top.len() == k {
                min_idx = 0;
                min_val = top[0].1;
                for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                    if tv < min_val {
                        min_val = tv;
                        min_idx = j;
                    }
                }
            }
        } else if v > min_val {
            top[min_idx] = (i, v);
            min_idx = 0;
            min_val = top[0].1;
            for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                if tv < min_val {
                    min_val = tv;
                    min_idx = j;
                }
            }
        }
    }
    if top.is_empty() {
        return vec![(0, 1.0)];
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mx = top[0].1;
    let inv_t = 1.0 / temp;
    for (_, v) in &mut top {
        *v = ((*v - mx) * inv_t).exp();
    }
    let sum_k: f32 = top.iter().map(|(_, p)| *p).sum();
    let thresh = top_p * sum_k;
    let mut before = 0.0f32;
    let mut keep = 0usize;
    for (idx, &(_, p)) in top.iter().enumerate() {
        if idx == 0 || before < thresh {
            keep = idx + 1;
        }
        before += p;
    }
    top.truncate(keep);
    let sum_kept: f32 = top.iter().map(|(_, p)| *p).sum();
    let inv = if sum_kept > 1e-12 { 1.0 / sum_kept } else { 1.0 };
    for (_, p) in &mut top {
        *p *= inv;
    }
    top
}

fn sample_from_pairs(pairs: &[(usize, f32)], rng: &mut XorShift64) -> usize {
    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for &(id, p) in pairs {
        acc += p;
        if r <= acc {
            return id;
        }
    }
    pairs.last().map(|&(id, _)| id).unwrap_or(0)
}

pub fn apply_orthoinj_cpu(
    hidden: &[f32],
    write: &[f32],
    state: &[f32],
    decay: &[f32],
    ortho_eps: Option<f32>,
) -> Vec<f32> {
    let n = hidden.len();
    let mut retained = vec![0.0f32; n];
    for i in 0..n {
        retained[i] = state[i] * decay[i];
    }
    if let Some(eps) = ortho_eps {
        let mut dot_va = 0.0f64;
        let mut dot_aa = 0.0f64;
        for i in 0..n {
            let v = retained[i] as f64;
            let a = write[i] as f64;
            dot_va += v * a;
            dot_aa += a * a;
        }
        let coeff = (dot_va / (dot_aa + eps as f64)) as f32;
        for i in 0..n {
            retained[i] -= coeff * write[i];
        }
    }
    for i in 0..n {
        retained[i] += write[i];
    }
    retained
}

struct LmGqa {
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    o_proj: GpuLinear,
    q_norm: DevBuf,
    k_norm: DevBuf,
}

struct LmGdn {
    in_proj_qkv: GpuLinear,
    in_proj_z: GpuLinear,
    in_proj_a: GpuLinear,
    in_proj_b: GpuLinear,
    conv_w: DevBuf,
    ssm_a: DevBuf,
    ssm_dt: DevBuf,
    ssm_norm: DevBuf,
    out_proj: GpuLinear,
}

enum LmMixer {
    Gqa(LmGqa),
    Gdn(LmGdn),
}

struct LmLayer {
    input_norm: DevBuf,
    post_norm: DevBuf,
    mixer: LmMixer,
    gate_proj: GpuLinear,
    up_proj: GpuLinear,
    down_proj: GpuLinear,
}

struct AceLoopParams {
    depth: usize,
    pre_end: usize,
    core_end: usize,
    projection: GpuLinear,
    d_scale: DevBuf,
    d_decay: DevBuf,
    d_initial_state: DevBuf,
    max_init_rows: usize,
    ortho_eps: Option<f32>,
}

struct DsparkLayer {
    input_norm: DevBuf,
    post_norm: DevBuf,
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    o_proj: GpuLinear,
    q_norm: DevBuf,
    k_norm: DevBuf,
    gate_proj: GpuLinear,
    up_proj: GpuLinear,
    down_proj: GpuLinear,
}

struct AceDsparkDrafter {
    block_size: usize,
    mask_token_id: usize,
    target_layer_ids: Vec<usize>,
    fc: GpuLinear,
    hidden_norm: DevBuf,
    norm: DevBuf,
    layers: Vec<DsparkLayer>,
    markov_w1: Vec<f32>,
    markov_w2_music: Vec<f32>,
    markov_rank: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    rms_eps: f32,
}

struct LmVisitCache {
    kc: Option<DevBuf>,
    vc: Option<DevBuf>,
    conv: Option<DevBuf>,
    ssm: Option<DevBuf>,
}

struct DrafterKvCache {
    kc: Vec<DevBuf>,
    vc: Vec<DevBuf>,
    ctx_len: usize,
    max_ctx: usize,
}

pub struct AceLoopedLm {
    tokenizer: Tokenizer,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gdn_k_heads: usize,
    gdn_v_heads: usize,
    gdn_head_dim: usize,
    gdn_conv_k: usize,
    rope_dim: usize,
    rope_theta: f32,
    rms_eps: f32,
    embed_host: Vec<f32>,
    layers: Vec<LmLayer>,
    final_norm: DevBuf,
    full_lm_head: GpuLinear,
    music_lm_head: GpuLinear,
    music_tok_ids: Vec<usize>,
    first_music_id: usize,
    last_music_id: usize,
    eos_id: usize,
    im_end_id: usize,
    text_limit: usize,
    think_end_id: Option<usize>,
    loop_params: AceLoopParams,
    drafter: Option<AceDsparkDrafter>,
    stream: HipStream,
}

unsafe impl Send for AceLoopedLm {}
unsafe impl Sync for AceLoopedLm {}

fn build_seeded_initial_state(rows: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64::new(seed);
    let scale = 1.0f32 / (dim as f32).sqrt();
    let n = rows * dim;
    let mut out = vec![0.0f32; n];
    let mut i = 0usize;
    while i < n {
        let u1 = rng.next_f32().max(1e-7);
        let u2 = rng.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f32::consts::PI * u2;
        out[i] = r * th.cos() * scale;
        if i + 1 < n {
            out[i + 1] = r * th.sin() * scale;
        }
        i += 2;
    }
    out
}

impl AceLoopedLm {
    pub fn load(base_dir: &Path, stream: HipStream) -> Result<Self> {
        let lm_dir = base_dir.join("lm");
        let cfg_txt = std::fs::read_to_string(lm_dir.join("config.json"))?;
        let cfg_j: serde_json::Value = serde_json::from_str(&cfg_txt)?;
        let tc = cfg_j.get("text_config").unwrap_or(&cfg_j);

        let hidden_size = tc.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(2048) as usize;
        let intermediate_size = tc.get("intermediate_size").and_then(|v| v.as_u64()).unwrap_or(6144) as usize;
        let num_layers = tc.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
        let num_heads = tc.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
        let num_kv_heads = tc.get("num_key_value_heads").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
        let head_dim = tc.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
        let gdn_k_heads = tc.get("linear_num_key_heads").and_then(|v| v.as_u64()).unwrap_or(16) as usize;
        let gdn_v_heads = tc.get("linear_num_value_heads").and_then(|v| v.as_u64()).unwrap_or(16) as usize;
        let gdn_head_dim = tc.get("linear_key_head_dim").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let gdn_conv_k = tc.get("linear_conv_kernel_dim").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
        let rope_theta = tc.pointer("/rope_parameters/rope_theta").and_then(|v| v.as_f64()).unwrap_or(10_000_000.0) as f32;
        let rms_eps = tc.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32;
        let eos_id = tc.get("eos_token_id").and_then(|v| v.as_u64()).unwrap_or(248044) as usize;

        let tokenizer = Tokenizer::from_file(lm_dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("load lm tokenizer: {e}"))?;
        let im_end_id = tokenizer.token_to_id("<|im_end|>").map(|x| x as usize).unwrap_or(248046);
        let text_limit = tokenizer.token_to_id("<|endoftext|>").map(|x| x as usize).unwrap_or(248044);
        let think_end_id = tokenizer.token_to_id("</think>").map(|x| x as usize);
        let first_music_id = tokenizer
            .token_to_id("<|00000|>")
            .ok_or_else(|| anyhow!("missing <|00000|> token in lm tokenizer"))? as usize;
        let last_music_id = tokenizer
            .token_to_id("<|32767|>")
            .ok_or_else(|| anyhow!("missing <|32767|> token in lm tokenizer"))? as usize;

        let mut music_tok_ids: Vec<usize> = (first_music_id..=last_music_id).collect();
        if !music_tok_ids.contains(&eos_id) {
            music_tok_ids.push(eos_id);
        }
        if !music_tok_ids.contains(&im_end_id) {
            music_tok_ids.push(im_end_id);
        }

        let force_q4 = std::env::var("RAD_ACE_Q4").map(|v| v == "1").unwrap_or(false)
            || std::env::var("RAD_ACE_Q8").map(|v| v == "0").unwrap_or(false);
        let lin_fmt = if force_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let src = WeightSource::open(&lm_dir.join("model.safetensors"))?;
        let emb_name = if src.has_tensor("model.language_model.embed_tokens.weight") {
            "model.language_model.embed_tokens.weight"
        } else {
            "model.embed_tokens.weight"
        };
        let pfx = if src.has_tensor("model.language_model.layers.0.input_layernorm.weight") {
            "model.language_model"
        } else {
            "model"
        };
        let emb_sh = src.tensor_shape(emb_name)?;
        let vocab_size = emb_sh[0];
        let embed_host = src.load_f32(emb_name)?;
        let full_lm_head = src.load_linear_gpu(emb_name, None, lin_fmt)?;

        let mut music_ranges = vec![first_music_id..(last_music_id + 1)];
        music_ranges.push(eos_id..(eos_id + 1));
        if im_end_id != eos_id {
            music_ranges.push(im_end_id..(im_end_id + 1));
        }
        let music_lm_head = src.load_linear_gpu_sliced(emb_name, None, lin_fmt, Some(&music_ranges), None, true)?;

        let mut layers = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let lp = format!("{pfx}.layers.{li}");
            let input_norm = src.load_f32_dev(&format!("{lp}.input_layernorm.weight"))?;
            let post_norm = src.load_f32_dev(&format!("{lp}.post_attention_layernorm.weight"))?;
            let mixer = if src.has_tensor(&format!("{lp}.linear_attn.in_proj_qkv.weight")) {
                let ap = format!("{lp}.linear_attn");
                let a_log = src.load_f32(&format!("{ap}.A_log"))?;
                let neg_exp_a: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
                LmMixer::Gdn(LmGdn {
                    in_proj_qkv: src.load_linear_gpu(&format!("{ap}.in_proj_qkv.weight"), None, lin_fmt)?,
                    in_proj_z: src.load_linear_gpu(&format!("{ap}.in_proj_z.weight"), None, lin_fmt)?,
                    in_proj_a: src.load_linear_gpu(&format!("{ap}.in_proj_a.weight"), None, LinearFormat::F32)?,
                    in_proj_b: src.load_linear_gpu(&format!("{ap}.in_proj_b.weight"), None, LinearFormat::F32)?,
                    conv_w: src.load_f32_dev(&format!("{ap}.conv1d.weight"))?,
                    ssm_a: upload_f32(&neg_exp_a)?,
                    ssm_dt: src.load_f32_dev(&format!("{ap}.dt_bias"))?,
                    ssm_norm: src.load_f32_dev(&format!("{ap}.norm.weight"))?,
                    out_proj: src.load_linear_gpu(&format!("{ap}.out_proj.weight"), None, lin_fmt)?,
                })
            } else {
                let ap = format!("{lp}.self_attn");
                LmMixer::Gqa(LmGqa {
                    q_proj: src.load_linear_gpu(&format!("{ap}.q_proj.weight"), None, lin_fmt)?,
                    k_proj: src.load_linear_gpu(&format!("{ap}.k_proj.weight"), None, lin_fmt)?,
                    v_proj: src.load_linear_gpu(&format!("{ap}.v_proj.weight"), None, lin_fmt)?,
                    o_proj: src.load_linear_gpu(&format!("{ap}.o_proj.weight"), None, lin_fmt)?,
                    q_norm: src.load_f32_dev(&format!("{ap}.q_norm.weight"))?,
                    k_norm: src.load_f32_dev(&format!("{ap}.k_norm.weight"))?,
                })
            };
            layers.push(LmLayer {
                input_norm,
                post_norm,
                mixer,
                gate_proj: src.load_linear_gpu(&format!("{lp}.mlp.gate_proj.weight"), None, lin_fmt)?,
                up_proj: src.load_linear_gpu(&format!("{lp}.mlp.up_proj.weight"), None, lin_fmt)?,
                down_proj: src.load_linear_gpu(&format!("{lp}.mlp.down_proj.weight"), None, lin_fmt)?,
            });
        }
        let final_norm = src.load_f32_dev(&format!("{pfx}.norm.weight"))?;

        let loop_dir = lm_dir.join("loop");
        let lcfg_txt = std::fs::read_to_string(loop_dir.join("config.json"))?;
        let lcfg_j: serde_json::Value = serde_json::from_str(&lcfg_txt)?;
        let layout_arr: Vec<usize> = lcfg_j
            .get("layout")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_else(|| vec![8, 8, 8]);
        let pre_end = layout_arr.first().copied().unwrap_or(8);
        let core_len = layout_arr.get(1).copied().unwrap_or(8);
        let core_end = pre_end + core_len;
        let depth = std::env::var("RAD_ACE_LOOP_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| lcfg_j.get("depth").and_then(|v| v.as_u64()).unwrap_or(2) as usize)
            .clamp(1, 3);
        let is_ortho = lcfg_j
            .get("injection")
            .and_then(|v| v.as_str())
            .map(|s| s == "orthoinj")
            .unwrap_or(true);
        let ortho_eps = if is_ortho {
            Some(lcfg_j.get("ortho_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32)
        } else {
            None
        };

        let lsrc = WeightSource::open(&loop_dir.join("weights.safetensors"))?;
        let projection = lsrc.load_linear_gpu("projection.weight", None, LinearFormat::F32)?;
        let log_a = lsrc.load_f32("log_a")?;
        let dt_bias = lsrc.load_f32("dt_bias")?;
        let scale: Vec<f32> = dt_bias
            .iter()
            .map(|&v| if v > 20.0 { v } else { (1.0f32 + v.exp()).ln() })
            .collect();
        let decay: Vec<f32> = scale
            .iter()
            .zip(log_a.iter())
            .map(|(&s, &la)| (-s * la.exp()).exp())
            .collect();
        let init_path = loop_dir.join("initial_state.safetensors");
        let initial_state = if init_path.is_file() {
            let isrc = WeightSource::open(&init_path)?;
            isrc.load_f32("initial_state")?
        } else {
            build_seeded_initial_state(24576, hidden_size, 42)
        };

        let max_init_rows = (initial_state.len() / hidden_size).max(1);
        let d_scale = upload_f32(&scale)?;
        let d_decay = upload_f32(&decay)?;
        let d_initial_state = upload_f32(&initial_state)?;

        let loop_params = AceLoopParams {
            depth,
            pre_end,
            core_end,
            projection,
            d_scale,
            d_decay,
            d_initial_state,
            max_init_rows,
            ortho_eps,
        };

        let enable_drafter = std::env::var("RAD_ACE_DRAFTER").map(|v| v == "1").unwrap_or(false);
        let drafter_dir = base_dir.join("drafter");
        let drafter = if enable_drafter && drafter_dir.join("model.safetensors").is_file() {
            match Self::load_drafter(&drafter_dir, depth, &music_tok_ids, lin_fmt) {
                Ok(d) => Some(d),
                Err(e) => {
                    eprintln!("ace-music drafter skipped: {e}");
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            tokenizer,
            hidden_size,
            intermediate_size,
            vocab_size,
            num_heads,
            num_kv_heads,
            head_dim,
            gdn_k_heads,
            gdn_v_heads,
            gdn_head_dim,
            gdn_conv_k,
            rope_dim: 64,
            rope_theta,
            rms_eps,
            embed_host,
            layers,
            final_norm,
            full_lm_head,
            music_lm_head,
            music_tok_ids,
            first_music_id,
            last_music_id,
            eos_id,
            im_end_id,
            text_limit,
            think_end_id,
            loop_params,
            drafter,
            stream,
        })
    }

    fn load_drafter(
        dir: &Path,
        depth: usize,
        music_tok_ids: &[usize],
        lin_fmt: LinearFormat,
    ) -> Result<AceDsparkDrafter> {
        let cfg_txt = std::fs::read_to_string(dir.join("config.json"))?;
        let cj: serde_json::Value = serde_json::from_str(&cfg_txt)?;
        let block_size = cj.get("block_size").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
        let mask_token_id = cj.get("mask_token_id").and_then(|v| v.as_u64()).unwrap_or(248077) as usize;
        let num_layers = cj.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
        let num_heads = cj.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
        let num_kv_heads = cj.get("num_key_value_heads").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
        let head_dim = cj.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
        let markov_rank = cj.get("markov_rank").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
        let rope_theta = cj.pointer("/rope_parameters/rope_theta").and_then(|v| v.as_f64()).unwrap_or(10_000_000.0) as f32;
        let rms_eps = cj.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32;
        let depth_key = depth.to_string();
        let target_layer_ids: Vec<usize> = cj
            .pointer(&format!("/target_layer_ids_by_depth/{depth_key}"))
            .or_else(|| cj.get("target_layer_ids"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_else(|| vec![1, 6, 23, 26, 29]);

        let src = WeightSource::open(&dir.join("model.safetensors"))?;
        let fc = src.load_linear_gpu("fc.weight", None, lin_fmt)?;
        let hidden_norm = src.load_f32_dev("hidden_norm.weight")?;
        let norm = src.load_f32_dev("norm.weight")?;
        let mut layers = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let lp = format!("layers.{li}");
            layers.push(DsparkLayer {
                input_norm: src.load_f32_dev(&format!("{lp}.input_layernorm.weight"))?,
                post_norm: src.load_f32_dev(&format!("{lp}.post_attention_layernorm.weight"))?,
                q_proj: src.load_linear_gpu(&format!("{lp}.self_attn.q_proj.weight"), None, lin_fmt)?,
                k_proj: src.load_linear_gpu(&format!("{lp}.self_attn.k_proj.weight"), None, lin_fmt)?,
                v_proj: src.load_linear_gpu(&format!("{lp}.self_attn.v_proj.weight"), None, lin_fmt)?,
                o_proj: src.load_linear_gpu(&format!("{lp}.self_attn.o_proj.weight"), None, lin_fmt)?,
                q_norm: src.load_f32_dev(&format!("{lp}.self_attn.q_norm.weight"))?,
                k_norm: src.load_f32_dev(&format!("{lp}.self_attn.k_norm.weight"))?,
                gate_proj: src.load_linear_gpu(&format!("{lp}.mlp.gate_proj.weight"), None, lin_fmt)?,
                up_proj: src.load_linear_gpu(&format!("{lp}.mlp.up_proj.weight"), None, lin_fmt)?,
                down_proj: src.load_linear_gpu(&format!("{lp}.mlp.down_proj.weight"), None, lin_fmt)?,
            });
        }
        let markov_w1 = src.load_f32("markov_head.markov_w1.weight")?;
        let markov_w2_full = src.load_f32("markov_head.markov_w2.weight")?;
        let mut markov_w2_music = vec![0.0f32; music_tok_ids.len() * markov_rank];
        for (mi, &tid) in music_tok_ids.iter().enumerate() {
            let src_off = tid * markov_rank;
            if src_off + markov_rank <= markov_w2_full.len() {
                markov_w2_music[mi * markov_rank..(mi + 1) * markov_rank]
                    .copy_from_slice(&markov_w2_full[src_off..src_off + markov_rank]);
            }
        }

        Ok(AceDsparkDrafter {
            block_size,
            mask_token_id,
            target_layer_ids,
            fc,
            hidden_norm,
            norm,
            layers,
            markov_w1,
            markov_w2_music,
            markov_rank,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            rms_eps,
        })
    }

    fn logical_schedule(&self) -> Vec<(usize, Option<usize>)> {
        let mut sched = Vec::new();
        for li in 0..self.loop_params.pre_end {
            sched.push((li, None));
        }
        for v in 0..self.loop_params.depth {
            for li in self.loop_params.pre_end..self.loop_params.core_end {
                sched.push((li, if li == self.loop_params.pre_end { Some(v) } else { None }));
            }
        }
        for li in self.loop_params.core_end..self.layers.len() {
            sched.push((li, None));
        }
        sched
    }
}

struct VisitTreeBufs {
    qkv_raw: DevBuf,
    qkv_conv: DevBuf,
    alpha: DevBuf,
    beta: DevBuf,
}

struct LmStepScratch {
    d_x: DevBuf,
    d_norm: DevBuf,
    d_xq: DevBuf,
    d_q_full: DevBuf,
    d_q: DevBuf,
    d_gate: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_attn_out: DevBuf,
    d_proj: DevBuf,
    d_loop_write: DevBuf,
    d_qkv: DevBuf,
    d_qkv_conv: DevBuf,
    d_z: DevBuf,
    d_alpha: DevBuf,
    d_beta: DevBuf,
    d_ff_gate: DevBuf,
    d_ff_up: DevBuf,
    d_ff_act: DevBuf,
    d_pos: DevBuf,
    d_logits_full: DevBuf,
    d_logits_music: DevBuf,
    d_taps: DevBuf,
    d_tree_ssm: DevBuf,
    d_tree_parent: DevBuf,
    d_commit_path: DevBuf,
    visit_gdn: Vec<Option<VisitTreeBufs>>,
}

struct DrafterStepScratch {
    d_x: DevBuf,
    d_norm: DevBuf,
    d_ln: DevBuf,
    d_xq: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_attn_out: DevBuf,
    d_proj: DevBuf,
    d_ff_gate: DevBuf,
    d_ff_up: DevBuf,
    d_ff_act: DevBuf,
    d_pos: DevBuf,
    d_mask: DevBuf,
    d_logits: DevBuf,
}

impl AceLoopedLm {
    fn alloc_step_scratch(&self, sched: &[(usize, Option<usize>)], max_b: usize, n_taps: usize) -> Result<LmStepScratch> {
        let h = self.hidden_size;
        let ff = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let conv_dim = self.gdn_k_heads * self.gdn_head_dim * 2 + self.gdn_v_heads * self.gdn_head_dim;
        let v_dim = self.gdn_v_heads * self.gdn_head_dim;
        let max_k = h.max(ff).max(q_dim).max(conv_dim).max(v_dim);

        let parents: Vec<i32> = (0..max_b).map(|i| if i == 0 { -1 } else { (i - 1) as i32 }).collect();
        let mut d_tree_parent = dev_alloc(max_b * 4)?;
        let p_raw = unsafe { std::slice::from_raw_parts(parents.as_ptr() as *const u8, max_b * 4) };
        dev_copy_from(&mut d_tree_parent, p_raw, Some(self.stream))?;

        let cpath: Vec<i32> = (0..max_b as i32).collect();
        let mut d_commit_path = dev_alloc(max_b * 4)?;
        let cp_raw = unsafe { std::slice::from_raw_parts(cpath.as_ptr() as *const u8, max_b * 4) };
        dev_copy_from(&mut d_commit_path, cp_raw, Some(self.stream))?;

        let mut visit_gdn = Vec::with_capacity(sched.len());
        for &(phys_li, _) in sched {
            match &self.layers[phys_li].mixer {
                LmMixer::Gdn(_) => {
                    visit_gdn.push(Some(VisitTreeBufs {
                        qkv_raw: dev_alloc(max_b * conv_dim * 4)?,
                        qkv_conv: dev_alloc(max_b * conv_dim * 4)?,
                        alpha: dev_alloc(max_b * self.gdn_v_heads * 4)?,
                        beta: dev_alloc(max_b * self.gdn_v_heads * 4)?,
                    }));
                }
                LmMixer::Gqa(_) => visit_gdn.push(None),
            }
        }

        Ok(LmStepScratch {
            d_x: dev_alloc(max_b * h * 4)?,
            d_norm: dev_alloc(max_b * h * 4)?,
            d_xq: dev_alloc(max_b * (max_k / 32).max(1) * 40)?,
            d_q_full: dev_alloc(max_b * q_dim * 2 * 4)?,
            d_q: dev_alloc(max_b * q_dim * 4)?,
            d_gate: dev_alloc(max_b * q_dim * 4)?,
            d_k: dev_alloc(max_b * kv_dim * 4)?,
            d_v: dev_alloc(max_b * kv_dim * 4)?,
            d_attn_out: dev_alloc(max_b * q_dim.max(v_dim) * 4)?,
            d_proj: dev_alloc(max_b * h * 4)?,
            d_loop_write: dev_alloc(max_b * h * 4)?,
            d_qkv: dev_alloc(max_b * conv_dim * 4)?,
            d_qkv_conv: dev_alloc(max_b * conv_dim * 4)?,
            d_z: dev_alloc(max_b * v_dim * 4)?,
            d_alpha: dev_alloc(max_b * self.gdn_v_heads * 4)?,
            d_beta: dev_alloc(max_b * self.gdn_v_heads * 4)?,
            d_ff_gate: dev_alloc(max_b * ff * 4)?,
            d_ff_up: dev_alloc(max_b * ff * 4)?,
            d_ff_act: dev_alloc(max_b * ff * 4)?,
            d_pos: dev_alloc(max_b * 4)?,
            d_logits_full: dev_alloc(self.full_lm_head.n_out * 4)?,
            d_logits_music: dev_alloc(max_b * self.music_lm_head.n_out * 4)?,
            d_taps: dev_alloc(max_b * n_taps.max(1) * h * 4)?,
            d_tree_ssm: dev_alloc(max_b * self.gdn_v_heads * self.gdn_head_dim * self.gdn_head_dim * 4)?,
            d_tree_parent,
            d_commit_path,
            visit_gdn,
        })
    }

    fn alloc_drafter_scratch(&self, dr: &AceDsparkDrafter, max_k: usize) -> Result<DrafterStepScratch> {
        let h = self.hidden_size;
        let ff = self.intermediate_size;
        let q_dim = dr.num_heads * dr.head_dim;
        let kv_dim = dr.num_kv_heads * dr.head_dim;
        let mk = h.max(ff).max(q_dim).max(dr.fc.n_in);
        let mut mask_v = vec![0i32; max_k];
        mask_v[0] = 1;
        let mut d_mask = dev_alloc(max_k * 4)?;
        let m_raw = unsafe { std::slice::from_raw_parts(mask_v.as_ptr() as *const u8, max_k * 4) };
        dev_copy_from(&mut d_mask, m_raw, Some(self.stream))?;
        Ok(DrafterStepScratch {
            d_x: dev_alloc(max_k * h * 4)?,
            d_norm: dev_alloc(max_k * h * 4)?,
            d_ln: dev_alloc(max_k * h * 4)?,
            d_xq: dev_alloc(max_k * (mk / 32).max(1) * 40)?,
            d_q: dev_alloc(max_k * q_dim * 4)?,
            d_k: dev_alloc(max_k * kv_dim * 4)?,
            d_v: dev_alloc(max_k * kv_dim * 4)?,
            d_attn_out: dev_alloc(max_k * q_dim * 4)?,
            d_proj: dev_alloc(max_k * h * 4)?,
            d_ff_gate: dev_alloc(max_k * ff * 4)?,
            d_ff_up: dev_alloc(max_k * ff * 4)?,
            d_ff_act: dev_alloc(max_k * ff * 4)?,
            d_pos: dev_alloc(max_k * 4)?,
            d_mask,
            d_logits: dev_alloc(max_k * self.music_lm_head.n_out * 4)?,
        })
    }
}

impl AceLoopedLm {
    fn alloc_visit_caches(&self, sched: &[(usize, Option<usize>)], max_ctx: usize) -> Result<Vec<LmVisitCache>> {
        let kv_dim = self.num_kv_heads * self.head_dim;
        let conv_dim = self.gdn_k_heads * self.gdn_head_dim * 2 + self.gdn_v_heads * self.gdn_head_dim;
        let conv_bytes = (self.gdn_conv_k - 1) * conv_dim * 4;
        let ssm_bytes = self.gdn_v_heads * self.gdn_head_dim * self.gdn_head_dim * 4;
        let zero_conv = vec![0u8; conv_bytes];
        let zero_ssm = vec![0u8; ssm_bytes];
        let mut caches = Vec::with_capacity(sched.len());
        for &(phys_li, _) in sched {
            match &self.layers[phys_li].mixer {
                LmMixer::Gqa(_) => {
                    caches.push(LmVisitCache {
                        kc: Some(dev_alloc(max_ctx * kv_dim * 2)?),
                        vc: Some(dev_alloc(max_ctx * kv_dim * 2)?),
                        conv: None,
                        ssm: None,
                    });
                }
                LmMixer::Gdn(_) => {
                    let mut c = dev_alloc(conv_bytes)?;
                    let mut s = dev_alloc(ssm_bytes)?;
                    dev_copy_from(&mut c, &zero_conv, Some(self.stream))?;
                    dev_copy_from(&mut s, &zero_ssm, Some(self.stream))?;
                    caches.push(LmVisitCache { kc: None, vc: None, conv: Some(c), ssm: Some(s) });
                }
            }
        }
        Ok(caches)
    }

    fn forward_tokens(
        &self,
        tokens: &[usize],
        pos0: usize,
        max_ctx: usize,
        sched: &[(usize, Option<usize>)],
        caches: &mut [LmVisitCache],
        tap_indices: &[usize],
        music_only: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let b = tokens.len();
        let h = self.hidden_size;
        let ff = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let conv_dim = self.gdn_k_heads * self.gdn_head_dim * 2 + self.gdn_v_heads * self.gdn_head_dim;
        let v_dim = self.gdn_v_heads * self.gdn_head_dim;
        let max_k = h.max(ff).max(q_dim).max(conv_dim).max(v_dim);

        let mut x_host = vec![0.0f32; b * h];
        for (i, &tid) in tokens.iter().enumerate() {
            let cid = tid.min(self.vocab_size - 1);
            x_host[i * h..(i + 1) * h].copy_from_slice(&self.embed_host[cid * h..(cid + 1) * h]);
        }
        let mut d_x = dev_alloc(b * h * 4)?;
        let x_raw = unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, b * h * 4) };
        dev_copy_from(&mut d_x, x_raw, Some(self.stream))?;

        let d_norm = dev_alloc(b * h * 4)?;
        let d_xq = dev_alloc(b * (max_k / 32).max(1) * 40)?;
        let d_q_full = dev_alloc(b * q_dim * 2 * 4)?;
        let d_q = dev_alloc(b * q_dim * 4)?;
        let d_gate = dev_alloc(b * q_dim * 4)?;
        let d_k = dev_alloc(b * kv_dim * 4)?;
        let d_v = dev_alloc(b * kv_dim * 4)?;
        let d_attn_out = dev_alloc(b * q_dim.max(v_dim) * 4)?;
        let d_proj = dev_alloc(b * h * 4)?;
        let d_qkv = dev_alloc(b * conv_dim * 4)?;
        let d_qkv_conv = dev_alloc(b * conv_dim * 4)?;
        let d_z = dev_alloc(b * v_dim * 4)?;
        let d_alpha = dev_alloc(b * self.gdn_v_heads * 4)?;
        let d_beta = dev_alloc(b * self.gdn_v_heads * 4)?;
        let d_ff_gate = dev_alloc(b * ff * 4)?;
        let d_ff_up = dev_alloc(b * ff * 4)?;
        let d_ff_act = dev_alloc(b * ff * 4)?;

        let pos_vec: Vec<i32> = (pos0..pos0 + b).map(|p| p as i32).collect();
        let mut d_pos = dev_alloc(b * 4)?;
        let pos_raw = unsafe { std::slice::from_raw_parts(pos_vec.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut d_pos, pos_raw, Some(self.stream))?;

        let d_loop_write = dev_alloc(b * h * 4)?;
        let mut collected_taps: Vec<Vec<f32>> = vec![Vec::new(); tap_indices.len()];
        let (ortho_eps_val, use_ortho) = match self.loop_params.ortho_eps {
            Some(e) => (e, 1),
            None => (0.0, 0),
        };

        for (vi, &(phys_li, boundary_visit)) in sched.iter().enumerate() {
            if let Some(visit) = boundary_visit {
                if visit == 0 {
                    self.loop_params.projection.matmul(self.stream, d_x.ptr as *const f32, d_xq.ptr, d_loop_write.ptr as *mut f32, b)?;
                    unsafe {
                        ops_ext::rad_ace_orthoinj(
                            self.stream,
                            d_x.ptr as *mut f32,
                            d_loop_write.ptr as *mut f32,
                            self.loop_params.d_initial_state.ptr as *const f32,
                            self.loop_params.d_scale.ptr as *const f32,
                            self.loop_params.d_decay.ptr as *const f32,
                            d_pos.ptr as *const i32,
                            b as i32,
                            h as i32,
                            self.loop_params.max_init_rows as i32,
                            ortho_eps_val,
                            use_ortho,
                            1,
                        );
                    }
                } else {
                    unsafe {
                        ops_ext::rad_ace_orthoinj(
                            self.stream,
                            d_x.ptr as *mut f32,
                            d_loop_write.ptr as *mut f32,
                            std::ptr::null(),
                            std::ptr::null(),
                            self.loop_params.d_decay.ptr as *const f32,
                            d_pos.ptr as *const i32,
                            b as i32,
                            h as i32,
                            self.loop_params.max_init_rows as i32,
                            ortho_eps_val,
                            use_ortho,
                            0,
                        );
                    }
                }
            }

            let layer = &self.layers[phys_li];
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    self.stream,
                    d_x.ptr as *const f32,
                    layer.input_norm.ptr as *const f32,
                    d_norm.ptr as *mut f32,
                    h as i32,
                    b as i32,
                    self.rms_eps,
                    1.0,
                );
            }
            match &layer.mixer {
                LmMixer::Gqa(gqa) => {
                    gqa.q_proj.matmul(self.stream, d_norm.ptr as *const f32, d_xq.ptr, d_q_full.ptr as *mut f32, b)?;
                    gqa.k_proj.matmul(self.stream, d_norm.ptr as *const f32, d_xq.ptr, d_k.ptr as *mut f32, b)?;
                    gqa.v_proj.matmul(self.stream, d_norm.ptr as *const f32, d_xq.ptr, d_v.ptr as *mut f32, b)?;
                    let kc = caches[vi].kc.as_ref().unwrap();
                    let vc = caches[vi].vc.as_ref().unwrap();
                    unsafe {
                        ops_ext::rad_llm_q_gate_split(
                            self.stream,
                            d_q_full.ptr as *const f32,
                            d_q.ptr as *mut f32,
                            d_gate.ptr as *mut f32,
                            self.num_heads as i32,
                            self.head_dim as i32,
                            b as i32,
                        );
                        ops_ext::rad_llm_qk_norm_rope_kv(
                            self.stream,
                            d_q.ptr as *mut f32,
                            d_k.ptr as *mut f32,
                            d_v.ptr as *const f32,
                            gqa.q_norm.ptr as *const f32,
                            gqa.k_norm.ptr as *const f32,
                            kc.ptr as *mut u16,
                            vc.ptr as *mut u16,
                            d_pos.ptr as *const i32,
                            d_pos.ptr as *const i32,
                            b as i32,
                            self.num_heads as i32,
                            self.num_kv_heads as i32,
                            self.head_dim as i32,
                            self.rope_dim as i32,
                            max_ctx as i32,
                            self.rope_theta,
                            self.rms_eps,
                            1,
                            1.0,
                            1,
                        );
                        if b == 1 {
                            ops_ext::rad_llm_gqa_decode(
                                self.stream,
                                d_q.ptr as *const f32,
                                kc.ptr as *const u16,
                                vc.ptr as *const u16,
                                d_attn_out.ptr as *mut f32,
                                (pos0 + 1) as i32,
                                self.num_heads as i32,
                                self.num_kv_heads as i32,
                                self.head_dim as i32,
                                max_ctx as i32,
                                0,
                                0.0,
                            );
                        } else {
                            ops_ext::rad_llm_gqa_prefill(
                                self.stream,
                                d_q.ptr as *const f32,
                                kc.ptr as *const u16,
                                vc.ptr as *const u16,
                                std::ptr::null(),
                                d_attn_out.ptr as *mut f32,
                                pos0 as i32,
                                b as i32,
                                self.num_heads as i32,
                                self.num_kv_heads as i32,
                                self.head_dim as i32,
                                max_ctx as i32,
                                0,
                                0.0,
                                0,
                            );
                        }
                        ops_ext::rad_llm_elem_gate_mul(
                            self.stream,
                            d_attn_out.ptr as *mut f32,
                            d_gate.ptr as *const f32,
                            q_dim as i32,
                            b as i32,
                        );
                    }
                    gqa.o_proj.matmul(self.stream, d_attn_out.ptr as *const f32, d_xq.ptr, d_proj.ptr as *mut f32, b)?;
                }
                LmMixer::Gdn(gdn) => {
                    gdn.in_proj_qkv.matmul(self.stream, d_norm.ptr as *const f32, d_xq.ptr, d_qkv.ptr as *mut f32, b)?;
                    gdn.in_proj_z.matmul(self.stream, d_norm.ptr as *const f32, d_xq.ptr, d_z.ptr as *mut f32, b)?;
                    gdn.in_proj_a.matmul(self.stream, d_norm.ptr as *const f32, d_xq.ptr, d_alpha.ptr as *mut f32, b)?;
                    gdn.in_proj_b.matmul(self.stream, d_norm.ptr as *const f32, d_xq.ptr, d_beta.ptr as *mut f32, b)?;
                    let cs = caches[vi].conv.as_ref().unwrap();
                    let ss = caches[vi].ssm.as_ref().unwrap();
                    unsafe {
                        ops_ext::rad_llm_gdn_conv_silu(
                            self.stream,
                            d_qkv.ptr as *const f32,
                            gdn.conv_w.ptr as *const f32,
                            cs.ptr as *mut f32,
                            d_qkv_conv.ptr as *mut f32,
                            conv_dim as i32,
                            self.gdn_conv_k as i32,
                            b as i32,
                        );
                        ops_ext::rad_llm_gdn_recur_norm_gate(
                            self.stream,
                            d_qkv_conv.ptr as *const f32,
                            d_z.ptr as *const f32,
                            d_alpha.ptr as *const f32,
                            d_beta.ptr as *const f32,
                            gdn.ssm_a.ptr as *const f32,
                            gdn.ssm_dt.ptr as *const f32,
                            gdn.ssm_norm.ptr as *const f32,
                            ss.ptr as *mut f32,
                            d_attn_out.ptr as *mut f32,
                            -(self.gdn_k_heads as i32),
                            self.gdn_v_heads as i32,
                            self.gdn_head_dim as i32,
                            b as i32,
                            self.rms_eps,
                        );
                    }
                    gdn.out_proj.matmul(self.stream, d_attn_out.ptr as *const f32, d_xq.ptr, d_proj.ptr as *mut f32, b)?;
                }
            }
            unsafe {
                ops_ext::rad_llm_res_add_batch(self.stream, d_x.ptr as *mut f32, d_proj.ptr as *const f32, h as i32, b as i32);
                ops_ext::rad_llm_rmsnorm(
                    self.stream,
                    d_x.ptr as *const f32,
                    layer.post_norm.ptr as *const f32,
                    d_norm.ptr as *mut f32,
                    h as i32,
                    b as i32,
                    self.rms_eps,
                    1.0,
                );
            }
            layer.gate_proj.matmul(self.stream, d_norm.ptr as *const f32, d_xq.ptr, d_ff_gate.ptr as *mut f32, b)?;
            layer.up_proj.matmul(self.stream, d_norm.ptr as *const f32, d_xq.ptr, d_ff_up.ptr as *mut f32, b)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(
                    self.stream,
                    d_ff_gate.ptr as *const f32,
                    d_ff_up.ptr as *const f32,
                    d_ff_act.ptr as *mut f32,
                    d_xq.ptr,
                    ff as i32,
                    b as i32,
                    0,
                    0,
                );
            }
            layer.down_proj.matmul(self.stream, d_ff_act.ptr as *const f32, d_xq.ptr, d_proj.ptr as *mut f32, b)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(self.stream, d_x.ptr as *mut f32, d_proj.ptr as *const f32, h as i32, b as i32);
            }

            if let Some(ti) = tap_indices.iter().position(|&t| t == vi) {
                unsafe { rad_hip::hipStreamSynchronize(self.stream); }
                let mut tap = vec![0.0f32; b * h];
                let tr = unsafe { std::slice::from_raw_parts_mut(tap.as_mut_ptr() as *mut u8, tap.len() * 4) };
                dev_copy_to_host(&d_x, tr)?;
                collected_taps[ti] = tap;
            }
        }

        unsafe {
            ops_ext::rad_llm_rmsnorm(
                self.stream,
                d_x.ptr as *const f32,
                self.final_norm.ptr as *const f32,
                d_norm.ptr as *mut f32,
                h as i32,
                b as i32,
                self.rms_eps,
                1.0,
            );
        }

        let head = if music_only { &self.music_lm_head } else { &self.full_lm_head };
        let v_out = head.n_out;
        let last_ptr = unsafe { (d_norm.ptr as *const f32).add((b - 1) * h) };
        let d_logits = dev_alloc(v_out * 4)?;
        head.matmul(self.stream, last_ptr, d_xq.ptr, d_logits.ptr as *mut f32, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        let mut logits = vec![0.0f32; v_out];
        let l_raw = unsafe { std::slice::from_raw_parts_mut(logits.as_mut_ptr() as *mut u8, v_out * 4) };
        dev_copy_to_host(&d_logits, l_raw)?;

        let mut flat_taps = Vec::new();
        if !tap_indices.is_empty() {
            flat_taps.resize(b * tap_indices.len() * h, 0.0);
            for r in 0..b {
                for (ti, tbuf) in collected_taps.iter().enumerate() {
                    if tbuf.len() >= (r + 1) * h {
                        let dst_off = (r * tap_indices.len() + ti) * h;
                        flat_taps[dst_off..dst_off + h].copy_from_slice(&tbuf[r * h..(r + 1) * h]);
                    }
                }
            }
        }
        Ok((logits, flat_taps))
    }

    fn forward_single_step(
        &self,
        tid: usize,
        pos0: usize,
        max_ctx: usize,
        sched: &[(usize, Option<usize>)],
        caches: &mut [LmVisitCache],
        sc: &mut LmStepScratch,
        music_only: bool,
    ) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let ff = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let conv_dim = self.gdn_k_heads * self.gdn_head_dim * 2 + self.gdn_v_heads * self.gdn_head_dim;
        let cid = tid.min(self.vocab_size - 1);
        let emb_slice = &self.embed_host[cid * h..(cid + 1) * h];
        let x_raw = unsafe { std::slice::from_raw_parts(emb_slice.as_ptr() as *const u8, h * 4) };
        dev_copy_from(&mut sc.d_x, x_raw, Some(self.stream))?;
        let p_i32 = pos0 as i32;
        let pos_raw = unsafe { std::slice::from_raw_parts(&p_i32 as *const i32 as *const u8, 4) };
        dev_copy_from(&mut sc.d_pos, pos_raw, Some(self.stream))?;

        let (ortho_eps_val, use_ortho) = match self.loop_params.ortho_eps {
            Some(e) => (e, 1),
            None => (0.0, 0),
        };
        let mut pending_res = false;
        for (vi, &(phys_li, boundary_visit)) in sched.iter().enumerate() {
            if let Some(visit) = boundary_visit {
                if pending_res {
                    unsafe {
                        ops_ext::rad_llm_res_add_batch(self.stream, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, h as i32, 1);
                    }
                    pending_res = false;
                }
                if visit == 0 {
                    self.loop_params.projection.matmul(self.stream, sc.d_x.ptr as *const f32, sc.d_xq.ptr, sc.d_loop_write.ptr as *mut f32, 1)?;
                    unsafe {
                        ops_ext::rad_ace_orthoinj(
                            self.stream,
                            sc.d_x.ptr as *mut f32,
                            sc.d_loop_write.ptr as *mut f32,
                            self.loop_params.d_initial_state.ptr as *const f32,
                            self.loop_params.d_scale.ptr as *const f32,
                            self.loop_params.d_decay.ptr as *const f32,
                            sc.d_pos.ptr as *const i32,
                            1,
                            h as i32,
                            self.loop_params.max_init_rows as i32,
                            ortho_eps_val,
                            use_ortho,
                            1,
                        );
                    }
                } else {
                    unsafe {
                        ops_ext::rad_ace_orthoinj(
                            self.stream,
                            sc.d_x.ptr as *mut f32,
                            sc.d_loop_write.ptr as *mut f32,
                            std::ptr::null(),
                            std::ptr::null(),
                            self.loop_params.d_decay.ptr as *const f32,
                            sc.d_pos.ptr as *const i32,
                            1,
                            h as i32,
                            self.loop_params.max_init_rows as i32,
                            ortho_eps_val,
                            use_ortho,
                            0,
                        );
                    }
                }
            }

            let layer = &self.layers[phys_li];
            let delta_ptr = if pending_res { sc.d_proj.ptr as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    self.stream,
                    sc.d_x.ptr as *mut f32,
                    delta_ptr,
                    std::ptr::null(),
                    layer.input_norm.ptr as *const f32,
                    sc.d_norm.ptr as *mut f32,
                    sc.d_xq.ptr,
                    h as i32,
                    1,
                    self.rms_eps,
                    1.0,
                    1,
                );
            }
            match &layer.mixer {
                LmMixer::Gqa(gqa) => {
                    gqa.q_proj.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_q_full.ptr as *mut f32, 1)?;
                    let kv_fused = gqa.k_proj.fmt == LinearFormat::Q4_0
                        && gqa.v_proj.fmt == LinearFormat::Q4_0
                        && gqa.k_proj.bias.is_none()
                        && gqa.v_proj.bias.is_none()
                        && unsafe {
                            ops_ext::rad_llm_pair_q4_b14(
                                self.stream,
                                gqa.k_proj.w.ptr as *const u8,
                                gqa.v_proj.w.ptr as *const u8,
                                sc.d_xq.ptr,
                                sc.d_k.ptr as *mut f32,
                                sc.d_v.ptr as *mut f32,
                                gqa.k_proj.n_out as i32,
                                gqa.v_proj.n_out as i32,
                                h as i32,
                                1,
                            ) == 0
                        };
                    if !kv_fused {
                        gqa.k_proj.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_k.ptr as *mut f32, 1)?;
                        gqa.v_proj.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_v.ptr as *mut f32, 1)?;
                    }
                    let kc = caches[vi].kc.as_ref().unwrap();
                    let vc = caches[vi].vc.as_ref().unwrap();
                    unsafe {
                        ops_ext::rad_llm_q_gate_split(self.stream, sc.d_q_full.ptr as *const f32, sc.d_q.ptr as *mut f32, sc.d_gate.ptr as *mut f32, self.num_heads as i32, self.head_dim as i32, 1);
                        ops_ext::rad_llm_qk_norm_rope_kv(
                            self.stream, sc.d_q.ptr as *mut f32, sc.d_k.ptr as *mut f32, sc.d_v.ptr as *const f32,
                            gqa.q_norm.ptr as *const f32, gqa.k_norm.ptr as *const f32,
                            kc.ptr as *mut u16, vc.ptr as *mut u16,
                            sc.d_pos.ptr as *const i32, sc.d_pos.ptr as *const i32,
                            1, self.num_heads as i32, self.num_kv_heads as i32,
                            self.head_dim as i32, self.rope_dim as i32, max_ctx as i32,
                            self.rope_theta, self.rms_eps, 1, 1.0, 1,
                        );
                        ops_ext::rad_llm_gqa_decode(
                            self.stream, sc.d_q.ptr as *const f32, kc.ptr as *const u16, vc.ptr as *const u16,
                            sc.d_attn_out.ptr as *mut f32, (pos0 + 1) as i32,
                            self.num_heads as i32, self.num_kv_heads as i32,
                            self.head_dim as i32, max_ctx as i32, 0, 0.0,
                        );
                        ops_ext::rad_llm_elem_gate_mul(self.stream, sc.d_attn_out.ptr as *mut f32, sc.d_gate.ptr as *const f32, q_dim as i32, 1);
                    }
                    gqa.o_proj.matmul(self.stream, sc.d_attn_out.ptr as *const f32, sc.d_xq.ptr, sc.d_proj.ptr as *mut f32, 1)?;
                }
                LmMixer::Gdn(gdn) => {
                    let qkvz_fused = gdn.in_proj_qkv.fmt == LinearFormat::Q4_0
                        && gdn.in_proj_z.fmt == LinearFormat::Q4_0
                        && gdn.in_proj_qkv.bias.is_none()
                        && gdn.in_proj_z.bias.is_none()
                        && unsafe {
                            ops_ext::rad_llm_pair_q4_b14(
                                self.stream,
                                gdn.in_proj_qkv.w.ptr as *const u8,
                                gdn.in_proj_z.w.ptr as *const u8,
                                sc.d_xq.ptr,
                                sc.d_qkv.ptr as *mut f32,
                                sc.d_z.ptr as *mut f32,
                                gdn.in_proj_qkv.n_out as i32,
                                gdn.in_proj_z.n_out as i32,
                                h as i32,
                                1,
                            ) == 0
                        };
                    if !qkvz_fused {
                        gdn.in_proj_qkv.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_qkv.ptr as *mut f32, 1)?;
                        gdn.in_proj_z.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_z.ptr as *mut f32, 1)?;
                    }
                    let ab_fused = gdn.in_proj_a.fmt == LinearFormat::F32
                        && gdn.in_proj_b.fmt == LinearFormat::F32
                        && gdn.in_proj_a.bias.is_none()
                        && gdn.in_proj_b.bias.is_none()
                        && unsafe {
                            ops_ext::rad_llm_gemv_f16_pair_b1(
                                self.stream,
                                gdn.in_proj_a.w.ptr as *const f32,
                                gdn.in_proj_b.w.ptr as *const f32,
                                sc.d_norm.ptr as *const f32,
                                sc.d_alpha.ptr as *mut f32,
                                sc.d_beta.ptr as *mut f32,
                                gdn.in_proj_a.n_out as i32,
                                gdn.in_proj_b.n_out as i32,
                                h as i32,
                            ) == 0
                        };
                    if !ab_fused {
                        gdn.in_proj_a.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_alpha.ptr as *mut f32, 1)?;
                        gdn.in_proj_b.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_beta.ptr as *mut f32, 1)?;
                    }
                    let cs = caches[vi].conv.as_ref().unwrap();
                    let ss = caches[vi].ssm.as_ref().unwrap();
                    unsafe {
                        ops_ext::rad_llm_gdn_conv_silu(self.stream, sc.d_qkv.ptr as *const f32, gdn.conv_w.ptr as *const f32, cs.ptr as *mut f32, sc.d_qkv_conv.ptr as *mut f32, conv_dim as i32, self.gdn_conv_k as i32, 1);
                        ops_ext::rad_llm_gdn_recur_norm_gate(
                            self.stream, sc.d_qkv_conv.ptr as *const f32, sc.d_z.ptr as *const f32,
                            sc.d_alpha.ptr as *const f32, sc.d_beta.ptr as *const f32,
                            gdn.ssm_a.ptr as *const f32, gdn.ssm_dt.ptr as *const f32, gdn.ssm_norm.ptr as *const f32,
                            ss.ptr as *mut f32, sc.d_attn_out.ptr as *mut f32,
                            -(self.gdn_k_heads as i32), self.gdn_v_heads as i32, self.gdn_head_dim as i32, 1, self.rms_eps,
                        );
                    }
                    gdn.out_proj.matmul(self.stream, sc.d_attn_out.ptr as *const f32, sc.d_xq.ptr, sc.d_proj.ptr as *mut f32, 1)?;
                }
            }
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    self.stream,
                    sc.d_x.ptr as *mut f32,
                    sc.d_proj.ptr as *const f32,
                    std::ptr::null(),
                    layer.post_norm.ptr as *const f32,
                    sc.d_norm.ptr as *mut f32,
                    sc.d_xq.ptr,
                    h as i32,
                    1,
                    self.rms_eps,
                    1.0,
                    1,
                );
            }
            let gu_fused = layer.gate_proj.fmt == LinearFormat::Q4_0
                && layer.up_proj.fmt == LinearFormat::Q4_0
                && layer.gate_proj.bias.is_none()
                && layer.up_proj.bias.is_none()
                && unsafe {
                    ops_ext::rad_llm_pair_q4_b14(
                        self.stream,
                        layer.gate_proj.w.ptr as *const u8,
                        layer.up_proj.w.ptr as *const u8,
                        sc.d_xq.ptr,
                        sc.d_ff_gate.ptr as *mut f32,
                        sc.d_ff_up.ptr as *mut f32,
                        ff as i32,
                        ff as i32,
                        h as i32,
                        1,
                    ) == 0
                };
            if !gu_fused {
                layer.gate_proj.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_ff_gate.ptr as *mut f32, 1)?;
                layer.up_proj.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_ff_up.ptr as *mut f32, 1)?;
            }
            unsafe {
                ops_ext::rad_llm_act_mul_q8(self.stream, sc.d_ff_gate.ptr as *const f32, sc.d_ff_up.ptr as *const f32, sc.d_ff_act.ptr as *mut f32, sc.d_xq.ptr, ff as i32, 1, 0, 1);
            }
            layer.down_proj.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_ff_act.ptr as *const f32, sc.d_proj.ptr as *mut f32, 1)?;
            pending_res = true;
        }

        let final_delta = if pending_res { sc.d_proj.ptr as *const f32 } else { std::ptr::null() };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                self.stream,
                sc.d_x.ptr as *mut f32,
                final_delta,
                std::ptr::null(),
                self.final_norm.ptr as *const f32,
                sc.d_norm.ptr as *mut f32,
                sc.d_xq.ptr,
                h as i32,
                1,
                self.rms_eps,
                1.0,
                1,
            );
        }
        let (head, d_logits) = if music_only {
            (&self.music_lm_head, &sc.d_logits_music)
        } else {
            (&self.full_lm_head, &sc.d_logits_full)
        };
        let v_out = head.n_out;
        head.matmul_prequant(self.stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, d_logits.ptr as *mut f32, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        let mut logits = vec![0.0f32; v_out];
        let l_raw = unsafe { std::slice::from_raw_parts_mut(logits.as_mut_ptr() as *mut u8, v_out * 4) };
        dev_copy_to_host(d_logits, l_raw)?;
        Ok(logits)
    }

    fn forward_verify_music(
        &self,
        tokens: &[usize],
        pos0: usize,
        max_ctx: usize,
        sched: &[(usize, Option<usize>)],
        caches: &mut [LmVisitCache],
        tap_indices: &[usize],
        sc: &mut LmStepScratch,
    ) -> Result<Vec<f32>> {
        let b = tokens.len();
        let h = self.hidden_size;
        let ff = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let conv_dim = self.gdn_k_heads * self.gdn_head_dim * 2 + self.gdn_v_heads * self.gdn_head_dim;
        let n_taps = tap_indices.len();

        let mut x_host = vec![0.0f32; b * h];
        for (i, &tid) in tokens.iter().enumerate() {
            let cid = tid.min(self.vocab_size - 1);
            x_host[i * h..(i + 1) * h].copy_from_slice(&self.embed_host[cid * h..(cid + 1) * h]);
        }
        let x_raw = unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, b * h * 4) };
        dev_copy_from(&mut sc.d_x, x_raw, Some(self.stream))?;

        let pos_vec: Vec<i32> = (pos0..pos0 + b).map(|p| p as i32).collect();
        let pos_raw = unsafe { std::slice::from_raw_parts(pos_vec.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut sc.d_pos, pos_raw, Some(self.stream))?;

        let (ortho_eps_val, use_ortho) = match self.loop_params.ortho_eps {
            Some(e) => (e, 1),
            None => (0.0, 0),
        };
        for (vi, &(phys_li, boundary_visit)) in sched.iter().enumerate() {
            if let Some(visit) = boundary_visit {
                if visit == 0 {
                    self.loop_params.projection.matmul(self.stream, sc.d_x.ptr as *const f32, sc.d_xq.ptr, sc.d_loop_write.ptr as *mut f32, b)?;
                    unsafe {
                        ops_ext::rad_ace_orthoinj(
                            self.stream,
                            sc.d_x.ptr as *mut f32,
                            sc.d_loop_write.ptr as *mut f32,
                            self.loop_params.d_initial_state.ptr as *const f32,
                            self.loop_params.d_scale.ptr as *const f32,
                            self.loop_params.d_decay.ptr as *const f32,
                            sc.d_pos.ptr as *const i32,
                            b as i32,
                            h as i32,
                            self.loop_params.max_init_rows as i32,
                            ortho_eps_val,
                            use_ortho,
                            1,
                        );
                    }
                } else {
                    unsafe {
                        ops_ext::rad_ace_orthoinj(
                            self.stream,
                            sc.d_x.ptr as *mut f32,
                            sc.d_loop_write.ptr as *mut f32,
                            std::ptr::null(),
                            std::ptr::null(),
                            self.loop_params.d_decay.ptr as *const f32,
                            sc.d_pos.ptr as *const i32,
                            b as i32,
                            h as i32,
                            self.loop_params.max_init_rows as i32,
                            ortho_eps_val,
                            use_ortho,
                            0,
                        );
                    }
                }
            }

            let layer = &self.layers[phys_li];
            unsafe {
                ops_ext::rad_llm_rmsnorm(self.stream, sc.d_x.ptr as *const f32, layer.input_norm.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, b as i32, self.rms_eps, 1.0);
            }
            match &layer.mixer {
                LmMixer::Gqa(gqa) => {
                    gqa.q_proj.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, sc.d_q_full.ptr as *mut f32, b)?;
                    gqa.k_proj.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, sc.d_k.ptr as *mut f32, b)?;
                    gqa.v_proj.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, sc.d_v.ptr as *mut f32, b)?;
                    let kc = caches[vi].kc.as_ref().unwrap();
                    let vc = caches[vi].vc.as_ref().unwrap();
                    unsafe {
                        ops_ext::rad_llm_q_gate_split(self.stream, sc.d_q_full.ptr as *const f32, sc.d_q.ptr as *mut f32, sc.d_gate.ptr as *mut f32, self.num_heads as i32, self.head_dim as i32, b as i32);
                        ops_ext::rad_llm_qk_norm_rope_kv(
                            self.stream, sc.d_q.ptr as *mut f32, sc.d_k.ptr as *mut f32, sc.d_v.ptr as *const f32,
                            gqa.q_norm.ptr as *const f32, gqa.k_norm.ptr as *const f32,
                            kc.ptr as *mut u16, vc.ptr as *mut u16,
                            sc.d_pos.ptr as *const i32, sc.d_pos.ptr as *const i32,
                            b as i32, self.num_heads as i32, self.num_kv_heads as i32,
                            self.head_dim as i32, self.rope_dim as i32, max_ctx as i32,
                            self.rope_theta, self.rms_eps, 1, 1.0, 1,
                        );
                        ops_ext::rad_llm_gqa_prefill(
                            self.stream, sc.d_q.ptr as *const f32, kc.ptr as *const u16, vc.ptr as *const u16,
                            std::ptr::null(), sc.d_attn_out.ptr as *mut f32,
                            pos0 as i32, b as i32, self.num_heads as i32, self.num_kv_heads as i32,
                            self.head_dim as i32, max_ctx as i32, 0, 0.0, 0,
                        );
                        ops_ext::rad_llm_elem_gate_mul(self.stream, sc.d_attn_out.ptr as *mut f32, sc.d_gate.ptr as *const f32, q_dim as i32, b as i32);
                    }
                    gqa.o_proj.matmul(self.stream, sc.d_attn_out.ptr as *const f32, sc.d_xq.ptr, sc.d_proj.ptr as *mut f32, b)?;
                }
                LmMixer::Gdn(gdn) => {
                    let vb = sc.visit_gdn[vi].as_ref().unwrap();
                    gdn.in_proj_qkv.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, vb.qkv_raw.ptr as *mut f32, b)?;
                    gdn.in_proj_z.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, sc.d_z.ptr as *mut f32, b)?;
                    gdn.in_proj_a.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, vb.alpha.ptr as *mut f32, b)?;
                    gdn.in_proj_b.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, vb.beta.ptr as *mut f32, b)?;
                    let cs = caches[vi].conv.as_ref().unwrap();
                    let ss = caches[vi].ssm.as_ref().unwrap();
                    unsafe {
                        ops_ext::rad_llm_gdn_conv_silu_tree(
                            self.stream,
                            vb.qkv_raw.ptr as *const f32,
                            gdn.conv_w.ptr as *const f32,
                            cs.ptr as *const f32,
                            sc.d_tree_parent.ptr as *const i32,
                            vb.qkv_conv.ptr as *mut f32,
                            conv_dim as i32,
                            self.gdn_conv_k as i32,
                            b as i32,
                        );
                        ops_ext::rad_llm_gdn_recur_tree(
                            self.stream,
                            vb.qkv_conv.ptr as *const f32,
                            sc.d_z.ptr as *const f32,
                            vb.alpha.ptr as *const f32,
                            vb.beta.ptr as *const f32,
                            gdn.ssm_a.ptr as *const f32,
                            gdn.ssm_dt.ptr as *const f32,
                            gdn.ssm_norm.ptr as *const f32,
                            ss.ptr as *const f32,
                            sc.d_tree_ssm.ptr as *mut f32,
                            sc.d_tree_parent.ptr as *const i32,
                            sc.d_attn_out.ptr as *mut f32,
                            -(self.gdn_k_heads as i32),
                            self.gdn_v_heads as i32,
                            self.gdn_head_dim as i32,
                            b as i32,
                            self.rms_eps,
                        );
                    }
                    gdn.out_proj.matmul(self.stream, sc.d_attn_out.ptr as *const f32, sc.d_xq.ptr, sc.d_proj.ptr as *mut f32, b)?;
                }
            }
            unsafe {
                ops_ext::rad_llm_res_add_batch(self.stream, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, h as i32, b as i32);
                ops_ext::rad_llm_rmsnorm(self.stream, sc.d_x.ptr as *const f32, layer.post_norm.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, b as i32, self.rms_eps, 1.0);
            }
            layer.gate_proj.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, sc.d_ff_gate.ptr as *mut f32, b)?;
            layer.up_proj.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, sc.d_ff_up.ptr as *mut f32, b)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(self.stream, sc.d_ff_gate.ptr as *const f32, sc.d_ff_up.ptr as *const f32, sc.d_ff_act.ptr as *mut f32, sc.d_xq.ptr, ff as i32, b as i32, 0, 0);
            }
            layer.down_proj.matmul(self.stream, sc.d_ff_act.ptr as *const f32, sc.d_xq.ptr, sc.d_proj.ptr as *mut f32, b)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(self.stream, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, h as i32, b as i32);
            }
            if let Some(ti) = tap_indices.iter().position(|&t| t == vi) {
                for r in 0..b {
                    unsafe {
                        let dst = (sc.d_taps.ptr as *mut f32).add((r * n_taps + ti) * h) as *mut std::ffi::c_void;
                        let src = (sc.d_x.ptr as *const f32).add(r * h) as *const std::ffi::c_void;
                        rad_hip::hipMemcpyAsync(dst, src, h * 4, 3, self.stream);
                    }
                }
            }
        }

        unsafe {
            ops_ext::rad_llm_rmsnorm(self.stream, sc.d_x.ptr as *const f32, self.final_norm.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, b as i32, self.rms_eps, 1.0);
        }
        let v_out = self.music_lm_head.n_out;
        self.music_lm_head.matmul(self.stream, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, sc.d_logits_music.ptr as *mut f32, b)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        let mut logits = vec![0.0f32; b * v_out];
        let l_raw = unsafe { std::slice::from_raw_parts_mut(logits.as_mut_ptr() as *mut u8, b * v_out * 4) };
        dev_copy_to_host(&sc.d_logits_music, l_raw)?;
        Ok(logits)
    }

    fn commit_verify_gdn(
        &self,
        sched: &[(usize, Option<usize>)],
        caches: &mut [LmVisitCache],
        sc: &LmStepScratch,
        n_acc: usize,
    ) {
        let conv_dim = self.gdn_k_heads * self.gdn_head_dim * 2 + self.gdn_v_heads * self.gdn_head_dim;
        for (vi, &(phys_li, _)) in sched.iter().enumerate() {
            if let LmMixer::Gdn(ref gdn) = self.layers[phys_li].mixer {
                let vb = sc.visit_gdn[vi].as_ref().unwrap();
                let cs = caches[vi].conv.as_ref().unwrap();
                let ss = caches[vi].ssm.as_ref().unwrap();
                unsafe {
                    ops_ext::rad_llm_gdn_commit_path(
                        self.stream,
                        vb.qkv_raw.ptr as *const f32,
                        vb.qkv_conv.ptr as *const f32,
                        vb.alpha.ptr as *const f32,
                        vb.beta.ptr as *const f32,
                        gdn.ssm_a.ptr as *const f32,
                        gdn.ssm_dt.ptr as *const f32,
                        sc.d_commit_path.ptr as *const i32,
                        cs.ptr as *mut f32,
                        ss.ptr as *mut f32,
                        conv_dim as i32,
                        self.gdn_conv_k as i32,
                        -(self.gdn_k_heads as i32),
                        self.gdn_v_heads as i32,
                        self.gdn_head_dim as i32,
                        n_acc as i32,
                        self.rms_eps,
                    );
                }
            }
        }
    }

    fn drafter_append_taps(
        &self,
        dr: &AceDsparkDrafter,
        dkv: &mut DrafterKvCache,
        taps: &[f32],
        rows: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let h = self.hidden_size;
        let in_dim = dr.fc.n_in;
        let kv_dim = dr.num_kv_heads * dr.head_dim;
        let mut d_taps = dev_alloc(rows * in_dim * 4)?;
        let raw = unsafe { std::slice::from_raw_parts(taps.as_ptr() as *const u8, rows * in_dim * 4) };
        dev_copy_from(&mut d_taps, raw, Some(self.stream))?;
        let d_h = dev_alloc(rows * h * 4)?;
        let d_hn = dev_alloc(rows * h * 4)?;
        let d_ln = dev_alloc(rows * h * 4)?;
        let d_xq = dev_alloc(rows * (in_dim / 32).max(1) * 40)?;
        let d_q = dev_alloc(rows * dr.num_heads * dr.head_dim * 4)?;
        let d_k = dev_alloc(rows * kv_dim * 4)?;
        let d_v = dev_alloc(rows * kv_dim * 4)?;
        let pos0 = dkv.ctx_len;
        let pos_vec: Vec<i32> = (pos0..pos0 + rows).map(|p| p as i32).collect();
        let mut d_pos = dev_alloc(rows * 4)?;
        let pos_raw = unsafe { std::slice::from_raw_parts(pos_vec.as_ptr() as *const u8, rows * 4) };
        dev_copy_from(&mut d_pos, pos_raw, Some(self.stream))?;

        dr.fc.matmul(self.stream, d_taps.ptr as *const f32, d_xq.ptr, d_h.ptr as *mut f32, rows)?;
        unsafe {
            ops_ext::rad_llm_rmsnorm(self.stream, d_h.ptr as *const f32, dr.hidden_norm.ptr as *const f32, d_hn.ptr as *mut f32, h as i32, rows as i32, dr.rms_eps, 0.0);
        }
        for (li, layer) in dr.layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(self.stream, d_hn.ptr as *const f32, layer.input_norm.ptr as *const f32, d_ln.ptr as *mut f32, h as i32, rows as i32, dr.rms_eps, 0.0);
            }
            layer.k_proj.matmul(self.stream, d_ln.ptr as *const f32, d_xq.ptr, d_k.ptr as *mut f32, rows)?;
            layer.v_proj.matmul(self.stream, d_ln.ptr as *const f32, d_xq.ptr, d_v.ptr as *mut f32, rows)?;
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    self.stream,
                    d_q.ptr as *mut f32,
                    d_k.ptr as *mut f32,
                    d_v.ptr as *const f32,
                    layer.q_norm.ptr as *const f32,
                    layer.k_norm.ptr as *const f32,
                    dkv.kc[li].ptr as *mut u16,
                    dkv.vc[li].ptr as *mut u16,
                    d_pos.ptr as *const i32,
                    d_pos.ptr as *const i32,
                    rows as i32,
                    dr.num_heads as i32,
                    dr.num_kv_heads as i32,
                    dr.head_dim as i32,
                    dr.head_dim as i32,
                    dkv.max_ctx as i32,
                    dr.rope_theta,
                    dr.rms_eps,
                    1,
                    0.0,
                    1,
                );
            }
        }
        dkv.ctx_len += rows;
        Ok(())
    }

    fn drafter_append_taps_gpu(
        &self,
        dr: &AceDsparkDrafter,
        dkv: &mut DrafterKvCache,
        d_taps_ptr: *const f32,
        rows: usize,
        dsc: &mut DrafterStepScratch,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let h = self.hidden_size;
        let pos0 = dkv.ctx_len;
        let pos_vec: Vec<i32> = (pos0..pos0 + rows).map(|p| p as i32).collect();
        let pos_raw = unsafe { std::slice::from_raw_parts(pos_vec.as_ptr() as *const u8, rows * 4) };
        dev_copy_from(&mut dsc.d_pos, pos_raw, Some(self.stream))?;

        dr.fc.matmul(self.stream, d_taps_ptr, dsc.d_xq.ptr, dsc.d_x.ptr as *mut f32, rows)?;
        unsafe {
            ops_ext::rad_llm_rmsnorm(self.stream, dsc.d_x.ptr as *const f32, dr.hidden_norm.ptr as *const f32, dsc.d_norm.ptr as *mut f32, h as i32, rows as i32, dr.rms_eps, 0.0);
        }
        for (li, layer) in dr.layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(self.stream, dsc.d_norm.ptr as *const f32, layer.input_norm.ptr as *const f32, dsc.d_ln.ptr as *mut f32, h as i32, rows as i32, dr.rms_eps, 0.0);
            }
            layer.k_proj.matmul(self.stream, dsc.d_ln.ptr as *const f32, dsc.d_xq.ptr, dsc.d_k.ptr as *mut f32, rows)?;
            layer.v_proj.matmul(self.stream, dsc.d_ln.ptr as *const f32, dsc.d_xq.ptr, dsc.d_v.ptr as *mut f32, rows)?;
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    self.stream,
                    dsc.d_q.ptr as *mut f32,
                    dsc.d_k.ptr as *mut f32,
                    dsc.d_v.ptr as *const f32,
                    layer.q_norm.ptr as *const f32,
                    layer.k_norm.ptr as *const f32,
                    dkv.kc[li].ptr as *mut u16,
                    dkv.vc[li].ptr as *mut u16,
                    dsc.d_pos.ptr as *const i32,
                    dsc.d_pos.ptr as *const i32,
                    rows as i32,
                    dr.num_heads as i32,
                    dr.num_kv_heads as i32,
                    dr.head_dim as i32,
                    dr.head_dim as i32,
                    dkv.max_ctx as i32,
                    dr.rope_theta,
                    dr.rms_eps,
                    1,
                    0.0,
                    1,
                );
            }
        }
        dkv.ctx_len += rows;
        Ok(())
    }

    fn drafter_propose_music(
        &self,
        dr: &AceDsparkDrafter,
        dkv: &mut DrafterKvCache,
        anchor: usize,
        count: usize,
        dsc: &mut DrafterStepScratch,
    ) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let ff = self.intermediate_size;

        let mut x_host = vec![0.0f32; count * h];
        for i in 0..count {
            let tid = if i == 0 { anchor } else { dr.mask_token_id }.min(self.vocab_size - 1);
            x_host[i * h..(i + 1) * h].copy_from_slice(&self.embed_host[tid * h..(tid + 1) * h]);
        }
        let x_raw = unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, count * h * 4) };
        dev_copy_from(&mut dsc.d_norm, x_raw, Some(self.stream))?;
        unsafe {
            ops_ext::rad_llm_rmsnorm(self.stream, dsc.d_norm.ptr as *const f32, dr.hidden_norm.ptr as *const f32, dsc.d_x.ptr as *mut f32, h as i32, count as i32, dr.rms_eps, 0.0);
        }

        let ctx = dkv.ctx_len;
        let pos_vec: Vec<i32> = (ctx..ctx + count).map(|p| p as i32).collect();
        let pos_raw = unsafe { std::slice::from_raw_parts(pos_vec.as_ptr() as *const u8, count * 4) };
        dev_copy_from(&mut dsc.d_pos, pos_raw, Some(self.stream))?;

        for (li, layer) in dr.layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(self.stream, dsc.d_x.ptr as *const f32, layer.input_norm.ptr as *const f32, dsc.d_norm.ptr as *mut f32, h as i32, count as i32, dr.rms_eps, 0.0);
            }
            layer.q_proj.matmul(self.stream, dsc.d_norm.ptr as *const f32, dsc.d_xq.ptr, dsc.d_q.ptr as *mut f32, count)?;
            layer.k_proj.matmul(self.stream, dsc.d_norm.ptr as *const f32, dsc.d_xq.ptr, dsc.d_k.ptr as *mut f32, count)?;
            layer.v_proj.matmul(self.stream, dsc.d_norm.ptr as *const f32, dsc.d_xq.ptr, dsc.d_v.ptr as *mut f32, count)?;
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    self.stream,
                    dsc.d_q.ptr as *mut f32,
                    dsc.d_k.ptr as *mut f32,
                    dsc.d_v.ptr as *const f32,
                    layer.q_norm.ptr as *const f32,
                    layer.k_norm.ptr as *const f32,
                    dkv.kc[li].ptr as *mut u16,
                    dkv.vc[li].ptr as *mut u16,
                    dsc.d_pos.ptr as *const i32,
                    dsc.d_pos.ptr as *const i32,
                    count as i32,
                    dr.num_heads as i32,
                    dr.num_kv_heads as i32,
                    dr.head_dim as i32,
                    dr.head_dim as i32,
                    dkv.max_ctx as i32,
                    dr.rope_theta,
                    dr.rms_eps,
                    1,
                    0.0,
                    1,
                );
                ops_ext::rad_llm_gqa_prefill(
                    self.stream,
                    dsc.d_q.ptr as *const f32,
                    dkv.kc[li].ptr as *const u16,
                    dkv.vc[li].ptr as *const u16,
                    dsc.d_mask.ptr as *const i32,
                    dsc.d_attn_out.ptr as *mut f32,
                    ctx as i32,
                    count as i32,
                    dr.num_heads as i32,
                    dr.num_kv_heads as i32,
                    dr.head_dim as i32,
                    dkv.max_ctx as i32,
                    0,
                    0.0,
                    1,
                );
            }
            layer.o_proj.matmul(self.stream, dsc.d_attn_out.ptr as *const f32, dsc.d_xq.ptr, dsc.d_proj.ptr as *mut f32, count)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(self.stream, dsc.d_x.ptr as *mut f32, dsc.d_proj.ptr as *const f32, h as i32, count as i32);
                ops_ext::rad_llm_rmsnorm(self.stream, dsc.d_x.ptr as *const f32, layer.post_norm.ptr as *const f32, dsc.d_norm.ptr as *mut f32, h as i32, count as i32, dr.rms_eps, 0.0);
            }
            layer.gate_proj.matmul(self.stream, dsc.d_norm.ptr as *const f32, dsc.d_xq.ptr, dsc.d_ff_gate.ptr as *mut f32, count)?;
            layer.up_proj.matmul(self.stream, dsc.d_norm.ptr as *const f32, dsc.d_xq.ptr, dsc.d_ff_up.ptr as *mut f32, count)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(self.stream, dsc.d_ff_gate.ptr as *const f32, dsc.d_ff_up.ptr as *const f32, dsc.d_ff_act.ptr as *mut f32, dsc.d_xq.ptr, ff as i32, count as i32, 0, 0);
            }
            layer.down_proj.matmul(self.stream, dsc.d_ff_act.ptr as *const f32, dsc.d_xq.ptr, dsc.d_proj.ptr as *mut f32, count)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(self.stream, dsc.d_x.ptr as *mut f32, dsc.d_proj.ptr as *const f32, h as i32, count as i32);
            }
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(self.stream, dsc.d_x.ptr as *const f32, dr.norm.ptr as *const f32, dsc.d_norm.ptr as *mut f32, h as i32, count as i32, dr.rms_eps, 0.0);
        }
        let v_out = self.music_lm_head.n_out;
        self.music_lm_head.matmul(self.stream, dsc.d_norm.ptr as *const f32, dsc.d_xq.ptr, dsc.d_logits.ptr as *mut f32, count)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        let mut out = vec![0.0f32; count * v_out];
        let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        dev_copy_to_host(&dsc.d_logits, raw)?;
        Ok(out)
    }

    pub fn generate_codes(&self, params: &AceMusicFlashParams<'_>) -> Result<(Vec<usize>, PlanMeta, f32)> {
        let t_lm0 = Instant::now();
        let sched = self.logical_schedule();
        let max_ctx = 16384usize;
        let tap_ids: Vec<usize> = self.drafter.as_ref().map(|d| d.target_layer_ids.clone()).unwrap_or_default();
        let mut step_sc = self.alloc_step_scratch(&sched, 16, tap_ids.len())?;
        let mut caches = self.alloc_visit_caches(&sched, max_ctx)?;

        let chat_prompt = build_lm_chat_prompt(params.prompt, params.lyrics, params.use_abc);
        let mut plan_prefill = String::new();
        if params.bpm.is_some() || params.duration_seconds.is_some() {
            plan_prefill.push_str("<think>\n");
            if let Some(bpm) = params.bpm {
                plan_prefill.push_str(&format!("bpm: {}\n", bpm.round() as i32));
            }
            if let Some(dur) = params.duration_seconds {
                plan_prefill.push_str(&format!("duration: {}\n", dur.round().clamp(10.0, 600.0) as i32));
            }
        }
        let mut pre_str = chat_prompt.clone();
        pre_str.push_str(&plan_prefill);
        let enc = self.tokenizer.encode(pre_str.as_str(), false).map_err(|e| anyhow!("lm encode: {e}"))?;
        let prompt_ids: Vec<usize> = enc.get_ids().iter().map(|&x| x as usize).collect();
        let mut pos = 0usize;

        let (mut logits, _) = self.forward_tokens(&prompt_ids, pos, max_ctx, &sched, &mut caches, &[], false)?;
        pos += prompt_ids.len();

        let mut rng_plan = XorShift64::new(params.seed);
        let mut plan_ids: Vec<usize> = Vec::new();
        for _ in 0..1024 {
            for m in self.first_music_id..=self.last_music_id {
                if m < logits.len() {
                    logits[m] = f32::NEG_INFINITY;
                }
            }
            let probs = logits_to_filtered_probs(&logits, 1.0, 30, 0.9);
            let next = sample_from_pairs(&probs, &mut rng_plan);
            plan_ids.push(next);
            if next == self.eos_id || next == self.im_end_id || Some(next) == self.think_end_id {
                break;
            }
            let decoded_tail = self.tokenizer.decode(&plan_ids.iter().map(|&x| x as u32).collect::<Vec<_>>(), false).unwrap_or_default();
            if decoded_tail.contains("</think>") {
                break;
            }
            logits = self.forward_single_step(next, pos, max_ctx, &sched, &mut caches, &mut step_sc, false)?;
            pos += 1;
        }
        let t_plan = t_lm0.elapsed().as_secs_f64();
        let plan_u32: Vec<u32> = plan_ids.iter().map(|&x| x as u32).collect();
        let mut plan_text = self.tokenizer.decode(&plan_u32, false).unwrap_or_default();
        if !plan_prefill.is_empty() {
            plan_text = format!("{plan_prefill}{plan_text}");
        }
        let mut meta = parse_plan_yaml(&plan_text);
        let target_dur = params
            .duration_seconds
            .or(meta.duration)
            .unwrap_or(60.0)
            .clamp(10.0, 600.0);
        meta.duration = Some(target_dur);

        let t_abc0 = Instant::now();
        let mut abc_tok_count = 0usize;
        let prefix_after_plan = if params.use_abc {
            let abc_open = format!("{chat_prompt}{plan_text}\n<abc>\n");
            let mut caches_abc = self.alloc_visit_caches(&sched, max_ctx)?;
            let enc_abc = self.tokenizer.encode(abc_open.as_str(), false).map_err(|e| anyhow!("abc encode: {e}"))?;
            let ids_abc: Vec<usize> = enc_abc.get_ids().iter().map(|&x| x as usize).collect();
            let mut pos_abc = 0usize;
            let (mut l_abc, _) = self.forward_tokens(&ids_abc, pos_abc, max_ctx, &sched, &mut caches_abc, &[], false)?;
            pos_abc += ids_abc.len();
            let mut rng_abc = XorShift64::new(params.seed);
            let mut abc_gen: Vec<usize> = Vec::new();
            for _ in 0..4096 {
                for m in self.text_limit..l_abc.len() {
                    l_abc[m] = f32::NEG_INFINITY;
                }
                apply_window_rep_penalty(&mut l_abc, &abc_gen, 1.005, 100);
                let probs = logits_to_filtered_probs(&l_abc, 0.7, 30, 0.9);
                let next = sample_from_pairs(&probs, &mut rng_abc);
                abc_gen.push(next);
                if next == self.eos_id || next == self.im_end_id {
                    break;
                }
                if abc_gen.len() % 4 == 0 {
                    let s = self.tokenizer.decode(&abc_gen.iter().map(|&x| x as u32).collect::<Vec<_>>(), false).unwrap_or_default();
                    if s.contains("</abc>") {
                        break;
                    }
                }
                l_abc = self.forward_single_step(next, pos_abc, max_ctx, &sched, &mut caches_abc, &mut step_sc, false)?;
                pos_abc += 1;
            }
            abc_tok_count = abc_gen.len();
            let abc_str = self.tokenizer.decode(&abc_gen.iter().map(|&x| x as u32).collect::<Vec<_>>(), false).unwrap_or_default();
            if let Some(end_idx) = abc_str.find("</abc>") {
                let score = &abc_str[..end_idx + 6];
                format!("{chat_prompt}{plan_text}\n<abc>\n{score}\n\n")
            } else {
                format!("{chat_prompt}{plan_text}\n\n")
            }
        } else {
            format!("{chat_prompt}{plan_text}\n\n")
        };
        let t_abc = t_abc0.elapsed().as_secs_f64();

        let t_mus0 = Instant::now();
        let mut caches_m = self.alloc_visit_caches(&sched, max_ctx)?;
        let enc_m = self.tokenizer.encode(prefix_after_plan.as_str(), false).map_err(|e| anyhow!("music prefix encode: {e}"))?;
        let pre_m_ids: Vec<usize> = enc_m.get_ids().iter().map(|&x| x as usize).collect();

        let (mut m_logits, pre_taps) = self.forward_tokens(&pre_m_ids, 0, max_ctx, &sched, &mut caches_m, &tap_ids, true)?;
        let mut pos_m = pre_m_ids.len();

        let mut dkv_opt = if let Some(ref dr) = self.drafter {
            let kv_dim = dr.num_kv_heads * dr.head_dim;
            let mut kc = Vec::with_capacity(dr.layers.len());
            let mut vc = Vec::with_capacity(dr.layers.len());
            for _ in 0..dr.layers.len() {
                kc.push(dev_alloc(max_ctx * kv_dim * 2)?);
                vc.push(dev_alloc(max_ctx * kv_dim * 2)?);
            }
            let mut dkv = DrafterKvCache { kc, vc, ctx_len: 0, max_ctx };
            self.drafter_append_taps(dr, &mut dkv, &pre_taps, pre_m_ids.len())?;
            let dsc = self.alloc_drafter_scratch(dr, 16)?;
            Some((dkv, dsc))
        } else {
            None
        };

        let max_music_tokens = ((target_dur * 25.0).floor() as usize).clamp(25, 15000);
        let mut rng_m = XorShift64::new(params.seed.wrapping_add(1));
        let mut stage_hist: Vec<usize> = Vec::with_capacity(max_music_tokens);
        let mut codes: Vec<usize> = Vec::with_capacity(max_music_tokens);
        let n_music = self.last_music_id - self.first_music_id + 1;
        let draft_k = std::env::var("RAD_ACE_DRAFT_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 8);

        let mut total_accepted = 0usize;
        let mut total_drafted = 0usize;

        apply_window_rep_penalty(&mut m_logits, &stage_hist, 1.2, 50);
        let p0 = logits_to_filtered_probs(&m_logits, 1.0, 100, 0.95);
        let mut cur_local = sample_from_pairs(&p0, &mut rng_m);
        let mut cur_tid = self.music_tok_ids[cur_local];

        while codes.len() < max_music_tokens {
            if cur_tid == self.eos_id || cur_tid == self.im_end_id || cur_local >= n_music {
                break;
            }
            stage_hist.push(cur_local);
            codes.push(cur_local);
            if codes.len() >= max_music_tokens || pos_m + 10 >= max_ctx {
                break;
            }

            if let (Some(ref dr), Some((ref mut dkv, ref mut dsc))) = (&self.drafter, &mut dkv_opt) {
                let k = draft_k.min(dr.block_size).min(max_music_tokens - codes.len());
                if k >= 2 {
                    let base_logits = self.drafter_propose_music(dr, dkv, cur_tid, k, dsc)?;
                    let v_out = self.music_lm_head.n_out;
                    let r = dr.markov_rank;
                    let mut draft_locals = Vec::with_capacity(k);
                    let mut draft_tids = Vec::with_capacity(k);
                    let mut draft_q: Vec<Vec<(usize, f32)>> = Vec::with_capacity(k);
                    let mut sim_hist = stage_hist.clone();
                    let mut prev_tid = cur_tid;
                    for di in 0..k {
                        let mut dl = base_logits[di * v_out..(di + 1) * v_out].to_vec();
                        let w1_off = prev_tid * r;
                        if w1_off + r <= dr.markov_w1.len() {
                            let w1_row = &dr.markov_w1[w1_off..w1_off + r];
                            let w2 = &dr.markov_w2_music;
                            dl.par_iter_mut().enumerate().for_each(|(mi, dst)| {
                                let w2_row = &w2[mi * r..(mi + 1) * r];
                                let mut dot = 0.0f32;
                                for j in 0..r {
                                    dot += w2_row[j] * w1_row[j];
                                }
                                *dst += dot;
                            });
                        }
                        apply_window_rep_penalty(&mut dl, &sim_hist, 1.2, 50);
                        let q_dist = logits_to_filtered_probs(&dl, 1.0, 100, 0.95);
                        let d_loc = sample_from_pairs(&q_dist, &mut rng_m);
                        let d_tid = self.music_tok_ids[d_loc];
                        draft_locals.push(d_loc);
                        draft_tids.push(d_tid);
                        draft_q.push(q_dist);
                        sim_hist.push(d_loc);
                        prev_tid = d_tid;
                    }

                    let mut verify_tids = Vec::with_capacity(k + 1);
                    verify_tids.push(cur_tid);
                    verify_tids.extend_from_slice(&draft_tids);
                    let v_logits = self.forward_verify_music(&verify_tids, pos_m, max_ctx, &sched, &mut caches_m, &tap_ids, &mut step_sc)?;

                    let mut accepted = 0usize;
                    let mut bonus_local = 0usize;
                    let mut rejected = false;
                    let mut ver_hist = stage_hist.clone();
                    for di in 0..k {
                        let mut pl = v_logits[di * v_out..(di + 1) * v_out].to_vec();
                        apply_window_rep_penalty(&mut pl, &ver_hist, 1.2, 50);
                        let p_dist = logits_to_filtered_probs(&pl, 1.0, 100, 0.95);
                        let d_loc = draft_locals[di];
                        let p_val = p_dist.iter().find(|&&(id, _)| id == d_loc).map(|&(_, p)| p).unwrap_or(0.0);
                        let q_val = draft_q[di].iter().find(|&&(id, _)| id == d_loc).map(|&(_, p)| p).unwrap_or(1e-9);
                        let ratio = (p_val / q_val.max(1e-9)).min(1.0);
                        if rng_m.next_f32() < ratio {
                            accepted += 1;
                            ver_hist.push(d_loc);
                        } else {
                            let mut q_map: HashMap<usize, f32> = HashMap::with_capacity(draft_q[di].len());
                            for &(id, qv) in &draft_q[di] {
                                q_map.insert(id, qv);
                            }
                            let mut diff: Vec<(usize, f32)> = p_dist
                                .iter()
                                .filter_map(|&(id, pv)| {
                                    let r_v = (pv - q_map.get(&id).copied().unwrap_or(0.0)).max(0.0);
                                    if r_v > 0.0 { Some((id, r_v)) } else { None }
                                })
                                .collect();
                            let dsum: f32 = diff.iter().map(|&(_, v)| v).sum();
                            if dsum > 1e-9 {
                                for (_, v) in &mut diff { *v /= dsum; }
                                bonus_local = sample_from_pairs(&diff, &mut rng_m);
                            } else {
                                bonus_local = sample_from_pairs(&p_dist, &mut rng_m);
                            }
                            rejected = true;
                            break;
                        }
                    }
                    total_drafted += k;
                    total_accepted += accepted;

                    if !rejected {
                        let mut pl_last = v_logits[k * v_out..(k + 1) * v_out].to_vec();
                        apply_window_rep_penalty(&mut pl_last, &ver_hist, 1.2, 50);
                        let p_dist = logits_to_filtered_probs(&pl_last, 1.0, 100, 0.95);
                        bonus_local = sample_from_pairs(&p_dist, &mut rng_m);
                    }
                    let commit_n = accepted + 1;
                    self.commit_verify_gdn(&sched, &mut caches_m, &step_sc, commit_n);
                    self.drafter_append_taps_gpu(dr, dkv, step_sc.d_taps.ptr as *const f32, commit_n, dsc)?;
                    pos_m += commit_n;

                    let mut hit_stop = false;
                    for di in 0..accepted {
                        let loc = draft_locals[di];
                        let tid = draft_tids[di];
                        if tid == self.eos_id || tid == self.im_end_id || loc >= n_music {
                            hit_stop = true;
                            break;
                        }
                        stage_hist.push(loc);
                        codes.push(loc);
                        if codes.len() >= max_music_tokens {
                            hit_stop = true;
                            break;
                        }
                    }
                    if hit_stop {
                        break;
                    }
                    cur_local = bonus_local;
                    cur_tid = self.music_tok_ids[cur_local];
                    continue;
                }
            }

            let mut nl = self.forward_single_step(cur_tid, pos_m, max_ctx, &sched, &mut caches_m, &mut step_sc, true)?;
            pos_m += 1;
            apply_window_rep_penalty(&mut nl, &stage_hist, 1.2, 50);
            let probs = logits_to_filtered_probs(&nl, 1.0, 100, 0.95);
            cur_local = sample_from_pairs(&probs, &mut rng_m);
            cur_tid = self.music_tok_ids[cur_local];
        }

        let t_mus = t_mus0.elapsed().as_secs_f64();
        let lm_secs = t_lm0.elapsed().as_secs_f64();
        let accept_rate = if total_drafted > 0 {
            100.0 * (total_accepted as f64) / (total_drafted as f64)
        } else {
            0.0
        };
        eprintln!(
            "ace-music-v1-flash LM: {} codes ({:.2}s audio) in {:.2}s (plan={:.2}s/{}tok, abc={:.2}s/{}tok, music={:.2}s @ {:.1} tok/s, draft_accept={:.1}%)",
            codes.len(),
            (codes.len() as f64) / 25.0,
            lm_secs,
            t_plan,
            plan_ids.len(),
            t_abc,
            abc_tok_count,
            t_mus,
            (codes.len() as f64) / t_mus.max(1e-3),
            accept_rate
        );
        Ok((codes, meta, target_dur))
    }
}

pub struct AceMusicFlashEngine {
    pub cfg: AudioConfig,
    lm: AceLoopedLm,
    dit: AceMusicDit,
    decoder: AceMusicDecoder,
}

impl AceMusicFlashEngine {
    pub fn load(base_dir: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let t0 = Instant::now();
        let lm = AceLoopedLm::load(base_dir, stream)?;
        let t1 = Instant::now();
        let dit = AceMusicDit::load(&base_dir.join("dit"), stream)?;
        let t2 = Instant::now();
        let decoder = AceMusicDecoder::load(&base_dir.join("decoder"), stream)?;
        let t3 = Instant::now();
        cfg.sample_rate = 48000;
        cfg.channels = 2;
        cfg.frame_rate = 25.0;
        eprintln!(
            "ace-music-v1-flash loaded in {:.2}s (lm={:.2}s, dit={:.2}s, decoder={:.2}s, drafter={})",
            t3.duration_since(t0).as_secs_f64(),
            t1.duration_since(t0).as_secs_f64(),
            t2.duration_since(t1).as_secs_f64(),
            t3.duration_since(t2).as_secs_f64(),
            lm.drafter.is_some()
        );
        Ok(Self { cfg, lm, dit, decoder })
    }

    pub fn generate(&self, params: &AceMusicFlashParams<'_>) -> Result<(Vec<f32>, usize)> {
        let t0 = Instant::now();
        let (codes, meta, target_dur) = self.lm.generate_codes(params)?;
        if codes.is_empty() {
            return Err(anyhow!("ace-music-v1-flash LM produced zero audio codes"));
        }
        let norm_lyr = normalize_lyrics(params.lyrics);
        let dit_prompt = build_dit_prompt_text(params.prompt, &meta, target_dur);
        let dit_lyrics = build_dit_lyrics_text(&norm_lyr, &meta);

        let t1 = Instant::now();
        let steps = if params.steps > 0 { params.steps } else { 15 };
        let latents = self.dit.generate_latents(&codes, &dit_prompt, &dit_lyrics, steps, params.seed)?;
        let t2 = Instant::now();
        let mut stereo = self.decoder.decode_latents(&latents, codes.len())?;
        let t3 = Instant::now();
        normalize_and_soft_clip_stereo(&mut stereo, -16.0);
        eprintln!(
            "ace-music-v1-flash total={:.2}s (lm={:.2}s, dit={:.2}s, dec={:.2}s, frames={}, audio={:.2}s)",
            t3.duration_since(t0).as_secs_f64(),
            t1.duration_since(t0).as_secs_f64(),
            t2.duration_since(t1).as_secs_f64(),
            t3.duration_since(t2).as_secs_f64(),
            codes.len(),
            (stereo.len() as f64) / (2.0 * 48000.0)
        );
        Ok((stereo, codes.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_prompt_and_instrumental_detection_match_contract() {
        assert!(is_instrumental_lyrics(""));
        assert!(is_instrumental_lyrics("[Instrumental]\n[Chorus]"));
        assert!(!is_instrumental_lyrics("[Verse 1]\nMidnight rain on the avenue"));

        let p = build_lm_chat_prompt("Dark trap beat", None, true);
        assert!(p.starts_with("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"));
        assert!(p.contains("# Lyric\n[Instrumental]"));
        assert!(p.contains("use_abc: true"));
        assert!(p.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn window_penalty_and_orthoinj_math_exact() {
        let mut logits = vec![2.0f32, -2.0, 1.0];
        apply_window_rep_penalty(&mut logits, &[0, 0, 1], 2.0, 10);
        assert!((logits[0] - 0.5).abs() < 1e-6);
        assert!((logits[1] + 4.0).abs() < 1e-6);
        assert!((logits[2] - 1.0).abs() < 1e-6);

        let h = vec![0.0f32; 2];
        let write = vec![1.0f32, 0.0];
        let state = vec![3.0f32, 4.0];
        let decay = vec![1.0f32, 1.0];
        let out = apply_orthoinj_cpu(&h, &write, &state, &decay, Some(1e-6));
        assert!((out[0] - 1.0).abs() < 1e-4);
        assert!((out[1] - 4.0).abs() < 1e-4);
    }

    #[test]
    fn yaml_plan_and_dit_conditions_format_cleanly() {
        let y = "<think>\nbpm: 146\ncaption: Dark trap anthem with heavy 808s\nduration: 90\nkeyscale: F minor\nlanguage: en\ntimesignature: 4\n</think>";
        let m = parse_plan_yaml(y);
        assert_eq!(m.bpm.as_deref(), Some("146"));
        assert_eq!(m.duration, Some(90.0));
        assert_eq!(m.keyscale.as_deref(), Some("F minor"));
        let dp = build_dit_prompt_text("fallback", &m, 90.0);
        assert!(dp.contains("- bpm: 146"));
        assert!(dp.contains("- duration: 90 seconds"));
        assert!(dp.ends_with("<|endoftext|>\n"));
        let mut m_unk = m.clone();
        m_unk.language = Some("unknown".to_string());
        let dl = build_dit_lyrics_text("[Verse 1]\nNeon skyline burning bright", &m_unk);
        assert!(dl.starts_with("# Languages\nen\n\n# Lyric\n"));
        assert!(dl.ends_with("burning bright<|endoftext|>\n"));
    }
}
