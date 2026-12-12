use crate::codec::fold_weight_norm;
use crate::config::AudioConfig;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{
    dev_alloc, dev_copy_from, dev_copy_to_host, upload_bytes, upload_f32, GpuLinear, LinearFormat,
    WeightSource,
};
use rad_hip::{DevBuf, HipStream};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const YUE2_EOD: usize = 151643;
pub const YUE2_ABC_START: usize = 151847;
pub const YUE2_ABC_END: usize = 151848;
pub const YUE2_MUSIC_START: usize = 151851;
pub const YUE2_MUSIC_END: usize = 151852;
pub const YUE2_CODEC_OFFSET: usize = 151853;
pub const YUE2_CODEC_SIZE: usize = 32768;
pub const YUE2_VOCAB_SIZE: usize = 184704;
pub const YUE2_CONTEXT: usize = 24576;

const INST_OFF: &str = "Generate music with codec tokens from the given conditions.";
const INST_MELODY: &str = "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
const INST_FULL: &str = "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";

pub struct YuE2Params<'a> {
    pub prompt: &'a str,
    pub lyrics: Option<&'a str>,
    pub duration_seconds: Option<f32>,
    pub steps: usize,
    pub seed: u64,
    pub cot: &'a str,
    pub cfg_scale: Option<f32>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn randn(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut buf = [0u8; 4];
    let mut n = 0usize;
    let mut pad = 0usize;
    for &b in bytes {
        if b == b'=' {
            buf[n] = 0;
            n += 1;
            pad += 1;
        } else if let Some(v) = b64_val(b) {
            buf[n] = v;
            n += 1;
        } else if b.is_ascii_whitespace() {
            continue;
        } else {
            return Err(anyhow!("invalid base64 byte {b}"));
        }
        if n == 4 {
            let v0 = (buf[0] << 2) | (buf[1] >> 4);
            let v1 = (buf[1] << 4) | (buf[2] >> 2);
            let v2 = (buf[2] << 6) | buf[3];
            out.push(v0);
            if pad < 2 {
                out.push(v1);
            }
            if pad < 1 {
                out.push(v2);
            }
            n = 0;
            pad = 0;
        }
    }
    Ok(out)
}

fn is_contraction_at(s: &str, idx: usize) -> Option<usize> {
    let rem = &s[idx..];
    if !rem.starts_with('\'') {
        return None;
    }
    let b = rem.as_bytes();
    if b.len() >= 3 {
        let a1 = b[1].to_ascii_lowercase();
        let a2 = b[2].to_ascii_lowercase();
        if (a1 == b'r' && a2 == b'e')
            || (a1 == b'v' && a2 == b'e')
            || (a1 == b'l' && a2 == b'l')
        {
            return Some(3);
        }
    }
    if b.len() >= 2 {
        let a1 = b[1].to_ascii_lowercase();
        if matches!(a1, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
    }
    None
}

fn pretokenize_qwen(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let len = chars.len();
    let mut i = 0usize;
    while i < len {
        let (byte_start, c) = chars[i];
        if let Some(clen) = is_contraction_at(text, byte_start) {
            let end_byte = byte_start + clen;
            chunks.push(&text[byte_start..end_byte]);
            while i < len && chars[i].0 < end_byte {
                i += 1;
            }
            continue;
        }
        if c.is_alphabetic() {
            let mut j = i + 1;
            while j < len && chars[j].1.is_alphabetic() {
                j += 1;
            }
            let end_byte = if j < len { chars[j].0 } else { text.len() };
            chunks.push(&text[byte_start..end_byte]);
            i = j;
            continue;
        }
        if !c.is_numeric() && c != '\r' && c != '\n' && i + 1 < len && chars[i + 1].1.is_alphabetic() {
            let mut j = i + 2;
            while j < len && chars[j].1.is_alphabetic() {
                j += 1;
            }
            let end_byte = if j < len { chars[j].0 } else { text.len() };
            chunks.push(&text[byte_start..end_byte]);
            i = j;
            continue;
        }
        if c.is_numeric() {
            let end_byte = if i + 1 < len { chars[i + 1].0 } else { text.len() };
            chunks.push(&text[byte_start..end_byte]);
            i += 1;
            continue;
        }
        let starts_punct = (!c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric())
            || (c == ' '
                && i + 1 < len
                && !chars[i + 1].1.is_whitespace()
                && !chars[i + 1].1.is_alphabetic()
                && !chars[i + 1].1.is_numeric());
        if starts_punct {
            let mut j = if c == ' ' { i + 1 } else { i };
            while j < len
                && !chars[j].1.is_whitespace()
                && !chars[j].1.is_alphabetic()
                && !chars[j].1.is_numeric()
            {
                j += 1;
            }
            while j < len && (chars[j].1 == '\r' || chars[j].1 == '\n') {
                j += 1;
            }
            let end_byte = if j < len { chars[j].0 } else { text.len() };
            chunks.push(&text[byte_start..end_byte]);
            i = j;
            continue;
        }
        if c.is_whitespace() {
            let mut j = i;
            let mut last_nl = None;
            while j < len && chars[j].1.is_whitespace() {
                if chars[j].1 == '\r' || chars[j].1 == '\n' {
                    last_nl = Some(j);
                }
                j += 1;
            }
            if let Some(nl) = last_nl {
                let end_i = nl + 1;
                let end_byte = if end_i < len { chars[end_i].0 } else { text.len() };
                chunks.push(&text[byte_start..end_byte]);
                i = end_i;
                continue;
            }
            if j > i + 1 && j < len && !chars[j].1.is_whitespace() {
                let end_i = j - 1;
                let end_byte = chars[end_i].0;
                chunks.push(&text[byte_start..end_byte]);
                i = end_i;
                continue;
            }
            let end_byte = if j < len { chars[j].0 } else { text.len() };
            chunks.push(&text[byte_start..end_byte]);
            i = j;
            continue;
        }
        let end_byte = if i + 1 < len { chars[i + 1].0 } else { text.len() };
        chunks.push(&text[byte_start..end_byte]);
        i += 1;
    }
    chunks
}

pub struct YuE2Tokenizer {
    ranks: HashMap<Vec<u8>, u32>,
}

impl YuE2Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| anyhow!("failed reading {}: {e}", path.display()))?;
        Self::from_tiktoken_str(&content)
    }

    pub fn from_tiktoken_str(content: &str) -> Result<Self> {
        let mut ranks = HashMap::with_capacity(160000);
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let b64 = match parts.next() {
                Some(v) => v,
                None => continue,
            };
            let rank_str = match parts.next() {
                Some(v) => v,
                None => continue,
            };
            let rank: u32 = rank_str.parse()?;
            let bytes = decode_base64(b64)?;
            ranks.insert(bytes, rank);
        }
        if ranks.is_empty() {
            return Err(anyhow!("empty qwen.tiktoken vocabulary"));
        }
        Ok(Self { ranks })
    }

    fn bpe_encode_bytes(&self, piece: &[u8], out: &mut Vec<usize>) {
        if let Some(&r) = self.ranks.get(piece) {
            out.push(r as usize);
            return;
        }
        if piece.len() <= 1 {
            if let Some(&r) = self.ranks.get(piece) {
                out.push(r as usize);
            }
            return;
        }
        let mut parts: Vec<Vec<u8>> = piece.iter().map(|&b| vec![b]).collect();
        let mut buf = Vec::with_capacity(32);
        loop {
            if parts.len() < 2 {
                break;
            }
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            for idx in 0..parts.len() - 1 {
                buf.clear();
                buf.extend_from_slice(&parts[idx]);
                buf.extend_from_slice(&parts[idx + 1]);
                if let Some(&r) = self.ranks.get(&buf) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = idx;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let right = parts.remove(best_idx + 1);
            parts[best_idx].extend_from_slice(&right);
        }
        for p in parts {
            if let Some(&r) = self.ranks.get(&p) {
                out.push(r as usize);
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        for chunk in pretokenize_qwen(text) {
            self.bpe_encode_bytes(chunk.as_bytes(), &mut out);
        }
        out
    }
}

pub fn yue2_chunk_ranges(frames: usize, prefix_tokens: usize, context: usize) -> Vec<(usize, usize)> {
    let size = ((context.saturating_sub(prefix_tokens).saturating_sub(3)) / 2).min(context).max(1);
    let mut out = Vec::new();
    let mut a = 0usize;
    while a < frames {
        let b = (a + size).min(frames);
        out.push((a, b));
        a = b;
    }
    out
}

pub fn yue2_shift_t(raw_t: f64, shift: f64) -> f32 {
    let sig = 1.0 / (1.0 + (-raw_t).exp());
    ((shift * sig) / (1.0 + (shift - 1.0) * sig)) as f32
}

fn logit_clamped(t: f64) -> f64 {
    let p = t.clamp(1e-12, 1.0 - 1e-12);
    (p / (1.0 - p)).ln().clamp(-20.0, 20.0)
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut mm = m;
            let mut ee = 127u32 - 14;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            s | (ee << 23) | ((mm & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | (0xff << 23) | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

struct SamplingCfg {
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rep_penalty: f32,
    penalty_window: usize,
    min_tokens: usize,
    max_tokens: usize,
}

fn sample_sliced_logits(
    logits: &mut [f32],
    end_idx: usize,
    history_local: &[usize],
    step: usize,
    cfg: &SamplingCfg,
    rng: &mut SplitMix64,
) -> usize {
    if step < cfg.min_tokens && end_idx < logits.len() {
        logits[end_idx] = f32::NEG_INFINITY;
    }
    if cfg.rep_penalty != 1.0 && !history_local.is_empty() && cfg.penalty_window > 0 {
        let start = history_local.len().saturating_sub(cfg.penalty_window);
        let mut counts: HashMap<usize, u32> = HashMap::new();
        for &tok in &history_local[start..] {
            if tok < logits.len() {
                *counts.entry(tok).or_insert(0) += 1;
            }
        }
        for (tok, cnt) in counts {
            let alpha = cfg.rep_penalty.powi(cnt as i32);
            let v = logits[tok];
            if v.is_finite() {
                logits[tok] = if v < 0.0 { v * alpha } else { v / alpha };
            }
        }
    }
    if cfg.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i;
    }
    let inv_t = 1.0f32 / cfg.temperature;
    let k = cfg.top_k.min(logits.len()).max(1);
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    let mut min_in_top = f32::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        if !raw.is_finite() {
            continue;
        }
        let s = raw * inv_t;
        if top.len() < k {
            top.push((i, s));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                min_in_top = top[k - 1].1;
            }
        } else if s > min_in_top {
            top[k - 1] = (i, s);
            let mut pos = k - 1;
            while pos > 0 && top[pos].1 > top[pos - 1].1 {
                top.swap(pos, pos - 1);
                pos -= 1;
            }
            min_in_top = top[k - 1].1;
        }
    }
    if top.is_empty() {
        return end_idx.min(logits.len().saturating_sub(1));
    }
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max_l = top[0].1;
    let mut probs: Vec<f32> = top.iter().map(|&(_, s)| (s - max_l).exp()).collect();
    let sum_all: f32 = probs.iter().sum();
    if sum_all <= 0.0 || !sum_all.is_finite() {
        return top[0].0;
    }
    for p in &mut probs {
        *p /= sum_all;
    }
    let mut keep = probs.len();
    if cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        for (idx, &p) in probs.iter().enumerate() {
            if idx > 0 && cum > cfg.top_p {
                keep = idx;
                break;
            }
            cum += p;
        }
    }
    let keep_sum: f32 = probs[..keep].iter().sum();
    let u = (rng.next_f64() as f32) * keep_sum;
    let mut acc = 0.0f32;
    for i in 0..keep {
        acc += probs[i];
        if acc >= u {
            return top[i].0;
        }
    }
    top[keep - 1].0
}

struct YuE2ArLayer {
    input_ln: DevBuf,
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    o_proj: GpuLinear,
    q_norm: DevBuf,
    k_norm: DevBuf,
    post_ln: DevBuf,
    gate_proj: GpuLinear,
    up_proj: GpuLinear,
    down_proj: GpuLinear,
}

struct YuE2NarLayer {
    input_ln: DevBuf,
    q_proj: GpuLinear,
    k_proj_dup: GpuLinear,
    v_proj_dup: GpuLinear,
    o_proj: GpuLinear,
    q_norm: DevBuf,
    k_norm: DevBuf,
    pre_mlp_ln: DevBuf,
    gate_proj: GpuLinear,
    up_proj: GpuLinear,
    down_proj: GpuLinear,
}

struct OobleckConv1d {
    taps: Vec<DevBuf>,
    d_bias: Option<DevBuf>,
    c_in: usize,
    c_out: usize,
    k: usize,
    dilation: usize,
    pad: usize,
}

struct OobleckConvT1d {
    d_wa: DevBuf,
    d_wb: DevBuf,
    d_bias: DevBuf,
    c_in: usize,
    c_out: usize,
    stride: usize,
    pad: usize,
}

struct OobleckResUnit {
    s1_a: DevBuf,
    s1_ib: DevBuf,
    c1: OobleckConv1d,
    s2_a: DevBuf,
    s2_ib: DevBuf,
    c2: OobleckConv1d,
}

struct OobleckDecBlock {
    s_a: DevBuf,
    s_ib: DevBuf,
    up: OobleckConvT1d,
    res: Vec<OobleckResUnit>,
}

pub struct YuE2VaeDecoder {
    conv_in: OobleckConv1d,
    blocks: Vec<OobleckDecBlock>,
    out_a: DevBuf,
    out_ib: DevBuf,
    conv_out: OobleckConv1d,
    final_tanh: bool,
    core_frames: usize,
    halo_frames: usize,
    downsampling_ratio: usize,
    stream: HipStream,
}

unsafe impl Send for YuE2VaeDecoder {}
unsafe impl Sync for YuE2VaeDecoder {}

fn load_logscale_snake(src: &WeightSource, prefix: &str) -> Result<(DevBuf, DevBuf)> {
    let a_raw = src.load_f32(&format!("{prefix}.alpha"))?;
    let b_raw = src.load_f32(&format!("{prefix}.beta"))?;
    let a: Vec<f32> = a_raw.iter().map(|&v| v.exp()).collect();
    let ib: Vec<f32> = b_raw.iter().map(|&v| 1.0f32 / (v.exp() + 1e-9)).collect();
    Ok((upload_f32(&a)?, upload_f32(&ib)?))
}

fn load_oobleck_conv1d(
    src: &WeightSource,
    prefix: &str,
    dilation: usize,
    has_bias: bool,
) -> Result<OobleckConv1d> {
    let sh = src.tensor_shape(&format!("{prefix}.weight_v"))?;
    let c_out = sh[0];
    let c_in = sh[1];
    let k = sh[2];
    let g = src.load_f32(&format!("{prefix}.weight_g"))?;
    let v = src.load_f32(&format!("{prefix}.weight_v"))?;
    let w_oik = fold_weight_norm(&g, &v, c_out);
    let mut taps = Vec::with_capacity(k);
    for ki in 0..k {
        let mut wk = vec![0.0f32; c_out * c_in];
        for o in 0..c_out {
            for ci in 0..c_in {
                wk[o * c_in + ci] = w_oik[(o * c_in + ci) * k + ki];
            }
        }
        taps.push(upload_f32(&wk)?);
    }
    let d_bias = if has_bias && src.has_tensor(&format!("{prefix}.bias")) {
        Some(src.load_f32_dev(&format!("{prefix}.bias"))?)
    } else {
        None
    };
    let pad = (dilation * (k - 1)) / 2;
    Ok(OobleckConv1d { taps, d_bias, c_in, c_out, k, dilation, pad })
}

fn load_oobleck_convt1d(src: &WeightSource, prefix: &str, stride: usize) -> Result<OobleckConvT1d> {
    let sh = src.tensor_shape(&format!("{prefix}.weight_v"))?;
    let c_in = sh[0];
    let c_out = sh[1];
    let k = sh[2];
    if k != 2 * stride {
        return Err(anyhow!("unexpected Oobleck ConvTranspose1d k={k} stride={stride}"));
    }
    let g = src.load_f32(&format!("{prefix}.weight_g"))?;
    let v = src.load_f32(&format!("{prefix}.weight_v"))?;
    let w_iok = fold_weight_norm(&g, &v, c_in);
    let mut wa = vec![0.0f32; (stride * c_out) * c_in];
    let mut wb = vec![0.0f32; (stride * c_out) * c_in];
    for ci in 0..c_in {
        for co in 0..c_out {
            for ki in 0..stride {
                wa[(ki * c_out + co) * c_in + ci] = w_iok[(ci * c_out + co) * k + ki];
                wb[(ki * c_out + co) * c_in + ci] = w_iok[(ci * c_out + co) * k + (stride + ki)];
            }
        }
    }
    let d_wa = upload_f32(&wa)?;
    let d_wb = upload_f32(&wb)?;
    let d_bias = src.load_f32_dev(&format!("{prefix}.bias"))?;
    let pad = (stride + 1) / 2;
    Ok(OobleckConvT1d { d_wa, d_wb, d_bias, c_in, c_out, stride, pad })
}

pub fn yue2_vae_natural_output_length(frames: usize, strides: &[usize]) -> usize {
    let mut len = frames;
    for &s in strides.iter().rev() {
        let k = 2 * s;
        let pad = (s + 1) / 2;
        len = (len - 1) * s + k - 2 * pad;
    }
    len
}

impl YuE2VaeDecoder {
    pub fn load(vae_dir: &Path, stream: HipStream) -> Result<Self> {
        let cfg_path = vae_dir.join("config.json");
        let mut strides = vec![2usize, 2, 4, 4, 5, 6];
        let mut final_tanh = false;
        let mut core_frames = 256usize;
        let mut halo_frames = 16usize;
        let mut downsampling_ratio = 1920usize;
        if let Ok(txt) = std::fs::read_to_string(&cfg_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                if let Some(dc) = v.get("decoder_config") {
                    if let Some(arr) = dc.get("strides").and_then(|x| x.as_array()) {
                        let parsed: Vec<usize> =
                            arr.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect();
                        if !parsed.is_empty() {
                            strides = parsed;
                        }
                    }
                    if let Some(ft) = dc.get("final_tanh").and_then(|x| x.as_bool()) {
                        final_tanh = ft;
                    }
                }
                if let Some(h) = v.get("decode_halo_frames").and_then(|x| x.as_u64()) {
                    halo_frames = (h as usize).max(16);
                }
                if let Some(r) = v.get("downsampling_ratio").and_then(|x| x.as_u64()) {
                    downsampling_ratio = r as usize;
                }
            }
        }
        if let Ok(cf) = std::env::var("RAD_YUE2_VAE_CORE").and_then(|s| s.parse::<usize>().map_err(|_| std::env::VarError::NotPresent)) {
            core_frames = cf.clamp(64, 1024);
        }
        let wpath = vae_dir.join("model.safetensors");
        if !wpath.is_file() {
            return Err(anyhow!("missing YuE2 VAE weights at {}", wpath.display()));
        }
        let src = WeightSource::open(&wpath)?;
        let conv_in = load_oobleck_conv1d(&src, "decoder.layers.0", 1, true)?;
        let n_blk = strides.len();
        let mut blocks = Vec::with_capacity(n_blk);
        for bi in 0..n_blk {
            let s = strides[n_blk - 1 - bi];
            let pfx = format!("decoder.layers.{}", bi + 1);
            let (s_a, s_ib) = load_logscale_snake(&src, &format!("{pfx}.layers.0"))?;
            let up = load_oobleck_convt1d(&src, &format!("{pfx}.layers.1"), s)?;
            let mut res = Vec::with_capacity(3);
            for (ri, &dil) in [1usize, 3, 9].iter().enumerate() {
                let rp = format!("{pfx}.layers.{}", ri + 2);
                let (s1_a, s1_ib) = load_logscale_snake(&src, &format!("{rp}.layers.0"))?;
                let c1 = load_oobleck_conv1d(&src, &format!("{rp}.layers.1"), dil, true)?;
                let (s2_a, s2_ib) = load_logscale_snake(&src, &format!("{rp}.layers.2"))?;
                let c2 = load_oobleck_conv1d(&src, &format!("{rp}.layers.3"), 1, true)?;
                res.push(OobleckResUnit { s1_a, s1_ib, c1, s2_a, s2_ib, c2 });
            }
            blocks.push(OobleckDecBlock { s_a, s_ib, up, res });
        }
        let (out_a, out_ib) = load_logscale_snake(&src, &format!("decoder.layers.{}", n_blk + 1))?;
        let conv_out = load_oobleck_conv1d(&src, &format!("decoder.layers.{}", n_blk + 2), 1, false)?;
        Ok(Self {
            conv_in,
            blocks,
            out_a,
            out_ib,
            conv_out,
            final_tanh,
            core_frames,
            halo_frames,
            downsampling_ratio,
            stream,
        })
    }

    fn ensure_buf(slot: &mut Option<DevBuf>, bytes: usize) -> Result<&mut DevBuf> {
        let need = bytes.max(64);
        if slot.as_ref().map(|b| b.len < need).unwrap_or(true) {
            *slot = Some(dev_alloc(need)?);
        }
        Ok(slot.as_mut().unwrap())
    }

    unsafe fn gemm_f32_batched(
        &self,
        w_ptr: *const f32,
        x_ptr: *const f32,
        y_ptr: *mut f32,
        n_out: usize,
        k_in: usize,
        b_tot: usize,
    ) -> Result<()> {
        const MAX_B: usize = 32768;
        let mut b0 = 0usize;
        while b0 < b_tot {
            let bc = (b_tot - b0).min(MAX_B);
            let rc = ops::rad_gemm_f32(
                self.stream,
                w_ptr,
                x_ptr.add(b0 * k_in),
                y_ptr.add(b0 * n_out),
                n_out as i32,
                k_in as i32,
                bc as i32,
            );
            if rc != 0 {
                return Err(anyhow!("rad_gemm_f32 failed rc={rc}"));
            }
            b0 += bc;
        }
        Ok(())
    }

    unsafe fn add_bias_batched(&self, y_ptr: *mut f32, b_ptr: *const f32, n: usize, b_tot: usize) {
        const MAX_B: usize = 32768;
        let mut b0 = 0usize;
        while b0 < b_tot {
            let bc = (b_tot - b0).min(MAX_B);
            ops_ext::rad_llm_add_bias(self.stream, y_ptr.add(b0 * n), b_ptr, n as i32, bc as i32);
            b0 += bc;
        }
    }

    unsafe fn res_add_batched(&self, dst_ptr: *mut f32, src_ptr: *const f32, n: usize, b_tot: usize) {
        const MAX_B: usize = 32768;
        let mut b0 = 0usize;
        while b0 < b_tot {
            let bc = (b_tot - b0).min(MAX_B);
            ops_ext::rad_llm_res_add_batch(
                self.stream,
                dst_ptr.add(b0 * n),
                src_ptr.add(b0 * n),
                n as i32,
                bc as i32,
            );
            b0 += bc;
        }
    }

    fn run_conv1d_gpu(
        &self,
        conv: &OobleckConv1d,
        d_in: &DevBuf,
        d_out: &mut Option<DevBuf>,
        d_tmp: &mut Option<DevBuf>,
        t: usize,
    ) -> Result<()> {
        let out_elems = t * conv.c_out;
        let out_ptr = Self::ensure_buf(d_out, out_elems * 4)?.ptr as *mut f32;
        if conv.k == 1 {
            unsafe {
                self.gemm_f32_batched(
                    conv.taps[0].ptr as *const f32,
                    d_in.ptr as *const f32,
                    out_ptr,
                    conv.c_out,
                    conv.c_in,
                    t,
                )?;
                if let Some(ref b) = conv.d_bias {
                    self.add_bias_batched(out_ptr, b.ptr as *const f32, conv.c_out, t);
                }
            }
            return Ok(());
        }
        let tmp_ptr = Self::ensure_buf(d_tmp, out_elems * 4)?.ptr as *mut f32;
        unsafe {
            rad_hip::hipMemsetD32Async(out_ptr as *mut core::ffi::c_void, 0, out_elems, self.stream);
            if let Some(ref b) = conv.d_bias {
                self.add_bias_batched(out_ptr, b.ptr as *const f32, conv.c_out, t);
            }
            for ki in 0..conv.k {
                let shift = (ki as isize) * (conv.dilation as isize) - (conv.pad as isize);
                let src_start = shift.max(0) as usize;
                let dst_start = (-shift).max(0) as usize;
                let len = t.saturating_sub(src_start.max(dst_start));
                if len == 0 {
                    continue;
                }
                let src_p = (d_in.ptr as *const f32).add(src_start * conv.c_in);
                let dst_p = out_ptr.add(dst_start * conv.c_out);
                self.gemm_f32_batched(
                    conv.taps[ki].ptr as *const f32,
                    src_p,
                    tmp_ptr,
                    conv.c_out,
                    conv.c_in,
                    len,
                )?;
                self.res_add_batched(dst_p, tmp_ptr, conv.c_out, len);
            }
        }
        Ok(())
    }

    fn run_convt1d_gpu(
        &self,
        conv: &OobleckConvT1d,
        d_in: &DevBuf,
        d_out: &mut Option<DevBuf>,
        d_raw: &mut Option<DevBuf>,
        d_tmp: &mut Option<DevBuf>,
        t_in: usize,
    ) -> Result<usize> {
        let s = conv.stride;
        let c_out = conv.c_out;
        let n_s = s * c_out;
        let raw_t = (t_in + 1) * s;
        let t_out = raw_t - 2 * conv.pad;
        let raw_ptr = Self::ensure_buf(d_raw, raw_t * c_out * 4)?.ptr as *mut f32;
        let tmp_ptr = Self::ensure_buf(d_tmp, t_in * n_s * 4)?.ptr as *mut f32;
        let out_ptr = Self::ensure_buf(d_out, t_out * c_out * 4)?.ptr as *mut f32;
        unsafe {
            self.gemm_f32_batched(
                conv.d_wa.ptr as *const f32,
                d_in.ptr as *const f32,
                raw_ptr,
                n_s,
                conv.c_in,
                t_in,
            )?;
            self.gemm_f32_batched(
                conv.d_wb.ptr as *const f32,
                d_in.ptr as *const f32,
                tmp_ptr,
                n_s,
                conv.c_in,
                t_in,
            )?;
            rad_hip::hipMemcpyAsync(
                raw_ptr.add(t_in * n_s) as *mut core::ffi::c_void,
                tmp_ptr.add((t_in - 1) * n_s) as *const core::ffi::c_void,
                n_s * 4,
                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                self.stream,
            );
            if t_in > 1 {
                self.res_add_batched(raw_ptr.add(n_s), tmp_ptr, c_out, (t_in - 1) * s);
            }
            rad_hip::hipMemcpyAsync(
                out_ptr as *mut core::ffi::c_void,
                raw_ptr.add(conv.pad * c_out) as *const core::ffi::c_void,
                t_out * c_out * 4,
                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                self.stream,
            );
            self.add_bias_batched(out_ptr, conv.d_bias.ptr as *const f32, c_out, t_out);
        }
        Ok(t_out)
    }

    fn decode_tile(
        &self,
        lat_tc: &[f32],
        frames: usize,
        d_x: &mut Option<DevBuf>,
        d_y: &mut Option<DevBuf>,
        d_h: &mut Option<DevBuf>,
        d_tmp: &mut Option<DevBuf>,
    ) -> Result<(Vec<f32>, usize)> {
        {
            let b_in = Self::ensure_buf(d_y, lat_tc.len() * 4)?;
            let raw = unsafe {
                std::slice::from_raw_parts(lat_tc.as_ptr() as *const u8, lat_tc.len() * 4)
            };
            dev_copy_from(b_in, raw, Some(self.stream))?;
        }
        self.run_conv1d_gpu(&self.conv_in, d_y.as_ref().unwrap(), d_x, d_tmp, frames)?;
        let mut cur_t = frames;
        let mut cur_c = self.conv_in.c_out;
        for blk in &self.blocks {
            let x_ptr = d_x.as_ref().unwrap().ptr as *mut f32;
            unsafe {
                ops_ext::rad_ace_snake_beta_2d(
                    self.stream,
                    x_ptr,
                    blk.s_a.ptr as *const f32,
                    blk.s_ib.ptr as *const f32,
                    x_ptr,
                    cur_t as i32,
                    cur_c as i32,
                );
            }
            cur_t = self.run_convt1d_gpu(&blk.up, d_x.as_ref().unwrap(), d_y, d_h, d_tmp, cur_t)?;
            std::mem::swap(d_x, d_y);
            cur_c = blk.up.c_out;
            for ru in &blk.res {
                let h_ptr = Self::ensure_buf(d_h, cur_t * cur_c * 4)?.ptr as *mut f32;
                let x_ptr = d_x.as_ref().unwrap().ptr as *mut f32;
                unsafe {
                    ops_ext::rad_ace_snake_beta_2d(
                        self.stream,
                        x_ptr,
                        ru.s1_a.ptr as *const f32,
                        ru.s1_ib.ptr as *const f32,
                        h_ptr,
                        cur_t as i32,
                        cur_c as i32,
                    );
                }
                self.run_conv1d_gpu(&ru.c1, d_h.as_ref().unwrap(), d_y, d_tmp, cur_t)?;
                let y_ptr = d_y.as_ref().unwrap().ptr as *mut f32;
                unsafe {
                    ops_ext::rad_ace_snake_beta_2d(
                        self.stream,
                        y_ptr,
                        ru.s2_a.ptr as *const f32,
                        ru.s2_ib.ptr as *const f32,
                        y_ptr,
                        cur_t as i32,
                        cur_c as i32,
                    );
                }
                self.run_conv1d_gpu(&ru.c2, d_y.as_ref().unwrap(), d_h, d_tmp, cur_t)?;
                unsafe {
                    self.res_add_batched(
                        d_x.as_ref().unwrap().ptr as *mut f32,
                        d_h.as_ref().unwrap().ptr as *const f32,
                        cur_c,
                        cur_t,
                    );
                }
            }
        }
        let x_ptr = d_x.as_ref().unwrap().ptr as *mut f32;
        unsafe {
            ops_ext::rad_ace_snake_beta_2d(
                self.stream,
                x_ptr,
                self.out_a.ptr as *const f32,
                self.out_ib.ptr as *const f32,
                x_ptr,
                cur_t as i32,
                cur_c as i32,
            );
        }
        self.run_conv1d_gpu(&self.conv_out, d_x.as_ref().unwrap(), d_y, d_tmp, cur_t)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        let mut wav = vec![0.0f32; cur_t * 2];
        let raw_w = unsafe {
            std::slice::from_raw_parts_mut(wav.as_mut_ptr() as *mut u8, wav.len() * 4)
        };
        dev_copy_to_host(d_y.as_ref().unwrap(), raw_w)?;
        if self.final_tanh {
            wav.par_iter_mut().for_each(|v| *v = v.tanh());
        }
        Ok((wav, cur_t))
    }

    pub fn decode_tiled(&self, latents_t64: &[f32], frames: usize) -> Result<Vec<f32>> {
        if frames == 0 {
            return Ok(Vec::new());
        }
        let ratio = self.downsampling_ratio;
        let strides: Vec<usize> = self.blocks.iter().rev().map(|b| b.up.stride).collect();
        let total = yue2_vae_natural_output_length(frames, &strides);
        let mut audio = vec![0.0f32; total * 2];
        let mut d_x: Option<DevBuf> = None;
        let mut d_y: Option<DevBuf> = None;
        let mut d_h: Option<DevBuf> = None;
        let mut d_tmp: Option<DevBuf> = None;
        let mut start = 0usize;
        while start < frames {
            let end = (start + self.core_frames).min(frames);
            let left = start.saturating_sub(self.halo_frames);
            let right = (end + self.halo_frames).min(frames);
            let tile_lat = &latents_t64[left * 64..right * 64];
            let (tile_wav, tile_len) =
                self.decode_tile(tile_lat, right - left, &mut d_x, &mut d_y, &mut d_h, &mut d_tmp)?;
            let out_start = start * ratio;
            let out_end = (end * ratio).min(total);
            let crop_start = (start - left) * ratio;
            let n_samp = out_end - out_start;
            if crop_start + n_samp > tile_len {
                return Err(anyhow!(
                    "YuE2 VAE tile too short: need {} from {}",
                    crop_start + n_samp,
                    tile_len
                ));
            }
            audio[out_start * 2..out_end * 2]
                .copy_from_slice(&tile_wav[crop_start * 2..(crop_start + n_samp) * 2]);
            start = end;
        }
        Ok(audio)
    }
}

pub struct YuE2Engine {
    pub cfg: AudioConfig,
    tokenizer: YuE2Tokenizer,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    rms_eps: f32,
    rope_theta: f32,
    timestep_shift: f64,
    d_embed_f16: DevBuf,
    d_final_norm: DevBuf,
    lm_head_abc: GpuLinear,
    lm_head_sem: GpuLinear,
    ar_layers: Vec<YuE2ArLayer>,
    nar_layers: Vec<YuE2NarLayer>,
    vae2llm: GpuLinear,
    llm2vae: GpuLinear,
    te_w0: Vec<f32>,
    te_b0: Vec<f32>,
    te_w2: Vec<f32>,
    te_b2: Vec<f32>,
    d_latent_pe: DevBuf,
    vae: YuE2VaeDecoder,
    stream: HipStream,
}

unsafe impl Send for YuE2Engine {}
unsafe impl Sync for YuE2Engine {}

fn resolve_vae_dir(base: &Path) -> Result<PathBuf> {
    if let Ok(env_p) = std::env::var("RAD_YUE2_VAE") {
        let p = PathBuf::from(env_p.trim());
        if p.join("model.safetensors").is_file() {
            return Ok(p);
        }
    }
    let cands = [
        base.join("vae"),
        base.join("YuE2-Vae"),
        base.parent().map(|p| p.join("YuE2-Vae")).unwrap_or_default(),
        base.parent().map(|p| p.join("yue2-vae")).unwrap_or_default(),
    ];
    for c in cands {
        if c.join("model.safetensors").is_file() {
            return Ok(c);
        }
    }
    Err(anyhow!(
        "could not locate YuE2-Vae (expected {}/vae/model.safetensors or RAD_YUE2_VAE)",
        base.display()
    ))
}

impl YuE2Engine {
    pub fn load(dir: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let t0 = Instant::now();
        let base = if dir.is_file() { dir.parent().unwrap_or(dir) } else { dir };
        let mut hidden_size = 2048usize;
        let mut num_layers = 28usize;
        let mut num_heads = 16usize;
        let mut num_kv_heads = 8usize;
        let mut head_dim = 128usize;
        let mut intermediate_size = 6144usize;
        let mut rms_eps = 1e-6f32;
        let mut rope_theta = 1_000_000.0f32;
        let mut timestep_shift = 1.0f64;
        if let Ok(txt) = std::fs::read_to_string(base.join("config.json")) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                if let Some(x) = v.get("hidden_size").and_then(|x| x.as_u64()) { hidden_size = x as usize; }
                if let Some(x) = v.get("num_hidden_layers").and_then(|x| x.as_u64()) { num_layers = x as usize; }
                if let Some(x) = v.get("num_attention_heads").and_then(|x| x.as_u64()) { num_heads = x as usize; }
                if let Some(x) = v.get("num_key_value_heads").and_then(|x| x.as_u64()) { num_kv_heads = x as usize; }
                if let Some(x) = v.get("head_dim").and_then(|x| x.as_u64()) { head_dim = x as usize; }
                if let Some(x) = v.get("intermediate_size").and_then(|x| x.as_u64()) { intermediate_size = x as usize; }
                if let Some(x) = v.get("rms_norm_eps").and_then(|x| x.as_f64()) { rms_eps = x as f32; }
                if let Some(x) = v.get("rope_theta").and_then(|x| x.as_f64()) { rope_theta = x as f32; }
                if let Some(x) = v.get("timestep_shift").and_then(|x| x.as_f64()) { timestep_shift = x; }
            }
        }
        let tokenizer = YuE2Tokenizer::load(&base.join("qwen.tiktoken"))?;
        let src = WeightSource::open(base)?;

        let emb_f32 = src.load_f32("model.embed_tokens.weight")?;
        let mut emb_u16 = vec![0u16; emb_f32.len()];
        emb_u16
            .par_iter_mut()
            .zip(emb_f32.par_iter())
            .for_each(|(d, &s)| *d = (s.to_bits() >> 16) as u16);
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_u16.as_ptr() as *const u8, emb_u16.len() * 2)
        };
        let d_embed_f16 = upload_bytes(emb_bytes)?;
        drop(emb_u16);
        drop(emb_f32);

        let d_final_norm = src.load_f32_dev("model.norm.weight")?;
        let lm_head_abc = src.load_linear_gpu_sliced(
            "lm_head.weight",
            None,
            LinearFormat::Q4_0,
            Some(&[0..YUE2_EOD, YUE2_ABC_END..YUE2_ABC_END + 1]),
            None,
            false,
        )?;
        let lm_head_sem = src.load_linear_gpu_sliced(
            "lm_head.weight",
            None,
            LinearFormat::Q4_0,
            Some(&[YUE2_MUSIC_END..YUE2_CODEC_OFFSET + YUE2_CODEC_SIZE]),
            None,
            false,
        )?;

        let nar_fmt = match std::env::var("RAD_YUE2_NAR_FMT").as_deref() {
            Ok("q4") | Ok("Q4") => LinearFormat::Q4_0,
            Ok("bf16") | Ok("BF16") => LinearFormat::Bf16,
            _ => LinearFormat::Q8_0,
        };
        let gqa_rep = (num_heads / num_kv_heads).max(1);
        let mut kv_dup_rows = Vec::with_capacity(num_heads * head_dim);
        for kvh in 0..num_kv_heads {
            for _ in 0..gqa_rep {
                for d in 0..head_dim {
                    kv_dup_rows.push(kvh * head_dim + d);
                }
            }
        }

        let mut ar_layers = Vec::with_capacity(num_layers);
        let mut nar_layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("model.layers.{i}");
            ar_layers.push(YuE2ArLayer {
                input_ln: src.load_f32_dev(&format!("{p}.input_layernorm.weight"))?,
                q_proj: src.load_linear_gpu(&format!("{p}.self_attn.q_proj.weight"), None, LinearFormat::Q4_0)?,
                k_proj: src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), None, LinearFormat::Q4_0)?,
                v_proj: src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), None, LinearFormat::Q4_0)?,
                o_proj: src.load_linear_gpu(&format!("{p}.self_attn.o_proj.weight"), None, LinearFormat::Q4_0)?,
                q_norm: src.load_f32_dev(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: src.load_f32_dev(&format!("{p}.self_attn.k_norm.weight"))?,
                post_ln: src.load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))?,
                gate_proj: src.load_linear_gpu(&format!("{p}.mlp.gate_proj.weight"), None, LinearFormat::Q4_0)?,
                up_proj: src.load_linear_gpu(&format!("{p}.mlp.up_proj.weight"), None, LinearFormat::Q4_0)?,
                down_proj: src.load_linear_gpu(&format!("{p}.mlp.down_proj.weight"), None, LinearFormat::Q4_0)?,
            });
            nar_layers.push(YuE2NarLayer {
                input_ln: src.load_f32_dev(&format!("{p}.nar_input_layernorm.weight"))?,
                q_proj: src.load_linear_gpu(&format!("{p}.nar_self_attn.q_proj.weight"), None, nar_fmt)?,
                k_proj_dup: src.load_linear_row_perm(&format!("{p}.nar_self_attn.k_proj.weight"), None, nar_fmt, &kv_dup_rows)?,
                v_proj_dup: src.load_linear_row_perm(&format!("{p}.nar_self_attn.v_proj.weight"), None, nar_fmt, &kv_dup_rows)?,
                o_proj: src.load_linear_gpu(&format!("{p}.nar_self_attn.o_proj.weight"), None, nar_fmt)?,
                q_norm: src.load_f32_dev(&format!("{p}.nar_self_attn.q_norm.weight"))?,
                k_norm: src.load_f32_dev(&format!("{p}.nar_self_attn.k_norm.weight"))?,
                pre_mlp_ln: src.load_f32_dev(&format!("{p}.nar_pre_mlp_layernorm.weight"))?,
                gate_proj: src.load_linear_gpu(&format!("{p}.nar_mlp.gate_proj.weight"), None, nar_fmt)?,
                up_proj: src.load_linear_gpu(&format!("{p}.nar_mlp.up_proj.weight"), None, nar_fmt)?,
                down_proj: src.load_linear_gpu(&format!("{p}.nar_mlp.down_proj.weight"), None, nar_fmt)?,
            });
        }

        let vae2llm = src.load_linear_gpu("vae2llm.weight", Some("vae2llm.bias"), LinearFormat::F32)?;
        let llm2vae = src.load_linear_gpu("llm2vae.weight", Some("llm2vae.bias"), LinearFormat::F32)?;
        let te_w0 = src.load_f32("time_embedder.mlp.0.weight")?;
        let te_b0 = src.load_f32("time_embedder.mlp.0.bias")?;
        let te_w2 = src.load_f32("time_embedder.mlp.2.weight")?;
        let te_b2 = src.load_f32("time_embedder.mlp.2.bias")?;
        let d_latent_pe = src.load_f32_dev("latent_pos_embed.pe")?;
        let t_lm = t0.elapsed().as_secs_f64();

        let t_vae0 = Instant::now();
        let vae_dir = resolve_vae_dir(base)?;
        let vae = YuE2VaeDecoder::load(&vae_dir, stream)?;
        let t_vae = t_vae0.elapsed().as_secs_f64();

        cfg.sample_rate = 48000;
        cfg.channels = 2;
        cfg.frame_rate = 25.0;
        cfg.latent_dim = 64;
        cfg.default_steps = 32;

        eprintln!(
            "yue2-3b loaded in {:.2}s (lm+nar={:.2}s, vae={:.2}s, nar_fmt={:?})",
            t0.elapsed().as_secs_f64(),
            t_lm,
            t_vae,
            nar_fmt
        );
        Ok(Self {
            cfg,
            tokenizer,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            rms_eps,
            rope_theta,
            timestep_shift,
            d_embed_f16,
            d_final_norm,
            lm_head_abc,
            lm_head_sem,
            ar_layers,
            nar_layers,
            vae2llm,
            llm2vae,
            te_w0,
            te_b0,
            te_w2,
            te_b2,
            d_latent_pe,
            vae,
            stream,
        })
    }

    fn compute_time_embed(&self, shifted_t: f32) -> Vec<f32> {
        let freq_dim = 256usize;
        let half = freq_dim / 2;
        let mut emb = vec![0.0f32; freq_dim];
        let log10k = 10000.0f64.ln();
        for i in 0..half {
            let freq = (-log10k * (i as f64) / (half as f64)).exp();
            let ang = (shifted_t as f64) * freq;
            emb[i] = ang.cos() as f32;
            emb[half + i] = ang.sin() as f32;
        }
        let hdim = self.te_b0.len();
        let mut h = vec![0.0f32; hdim];
        for r in 0..hdim {
            let mut acc = self.te_b0[r];
            let row = &self.te_w0[r * freq_dim..(r + 1) * freq_dim];
            for k in 0..freq_dim {
                acc += row[k] * emb[k];
            }
            h[r] = acc / (1.0 + (-acc).exp());
        }
        let odim = self.te_b2.len();
        let mut out = vec![0.0f32; odim];
        for r in 0..odim {
            let mut acc = self.te_b2[r];
            let row = &self.te_w2[r * hdim..(r + 1) * hdim];
            for k in 0..hdim {
                acc += row[k] * h[k];
            }
            out[r] = acc;
        }
        out
    }

    fn ar_prefill_chunk(
        &self,
        toks: &[usize],
        pos0: usize,
        max_ctx: usize,
        kc: &mut [DevBuf],
        vc: &mut [DevBuf],
        d_toks: &mut DevBuf,
        d_pos: &mut DevBuf,
        d_x: &mut DevBuf,
        d_norm: &mut DevBuf,
        d_xq: &mut DevBuf,
        d_q: &mut DevBuf,
        d_k: &mut DevBuf,
        d_v: &mut DevBuf,
        d_attn: &mut DevBuf,
        d_o: &mut DevBuf,
        d_gate: &mut DevBuf,
        d_up: &mut DevBuf,
        d_act: &mut DevBuf,
        d_actq: &mut DevBuf,
        d_mlp: &mut DevBuf,
    ) -> Result<()> {
        let b = toks.len();
        if b == 0 {
            return Ok(());
        }
        let h = self.hidden_size;
        let ff = self.intermediate_size;
        let n_h = self.num_heads;
        let n_kv = self.num_kv_heads;
        let dh = self.head_dim;
        let toks_i32: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        let pos_i32: Vec<i32> = (0..b).map(|i| (pos0 + i) as i32).collect();
        dev_copy_from(
            d_toks,
            unsafe { std::slice::from_raw_parts(toks_i32.as_ptr() as *const u8, b * 4) },
            Some(self.stream),
        )?;
        dev_copy_from(
            d_pos,
            unsafe { std::slice::from_raw_parts(pos_i32.as_ptr() as *const u8, b * 4) },
            Some(self.stream),
        )?;
        unsafe {
            ops_ext::rad_llm_embed_lookup(
                self.stream,
                self.d_embed_f16.ptr as *const u8,
                d_toks.ptr as *const i32,
                d_x.ptr as *mut f32,
                h as i32,
                b as i32,
                30,
                1.0,
            );
        }
        for (li, layer) in self.ar_layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    self.stream,
                    d_x.ptr as *mut f32,
                    if li == 0 { std::ptr::null() } else { d_mlp.ptr as *const f32 },
                    std::ptr::null(),
                    layer.input_ln.ptr as *const f32,
                    d_norm.ptr as *mut f32,
                    d_xq.ptr,
                    h as i32,
                    b as i32,
                    self.rms_eps,
                    0.0,
                    1,
                );
            }
            layer.q_proj.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, d_q.ptr as *mut f32, b)?;
            layer.k_proj.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, d_k.ptr as *mut f32, b)?;
            layer.v_proj.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, d_v.ptr as *mut f32, b)?;
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    self.stream,
                    d_q.ptr as *mut f32,
                    d_k.ptr as *mut f32,
                    d_v.ptr as *const f32,
                    layer.q_norm.ptr as *const f32,
                    layer.k_norm.ptr as *const f32,
                    kc[li].ptr as *mut u16,
                    vc[li].ptr as *mut u16,
                    d_pos.ptr as *const i32,
                    d_pos.ptr as *const i32,
                    b as i32,
                    n_h as i32,
                    n_kv as i32,
                    dh as i32,
                    dh as i32,
                    max_ctx as i32,
                    self.rope_theta,
                    self.rms_eps,
                    1,
                    0.0,
                    1,
                );
                ops_ext::rad_llm_gqa_prefill(
                    self.stream,
                    d_q.ptr as *const f32,
                    kc[li].ptr as *const u16,
                    vc[li].ptr as *const u16,
                    std::ptr::null(),
                    d_attn.ptr as *mut f32,
                    pos0 as i32,
                    b as i32,
                    n_h as i32,
                    n_kv as i32,
                    dh as i32,
                    max_ctx as i32,
                    0,
                    0.0,
                    0,
                );
                ops::rad_quantize_q8_1(self.stream, d_attn.ptr as *const f32, d_xq.ptr, (n_h * dh) as i32, b as i32);
            }
            layer.o_proj.matmul_prequant(self.stream, d_xq.ptr, d_attn.ptr as *const f32, d_o.ptr as *mut f32, b)?;
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    self.stream,
                    d_x.ptr as *mut f32,
                    d_o.ptr as *const f32,
                    std::ptr::null(),
                    layer.post_ln.ptr as *const f32,
                    d_norm.ptr as *mut f32,
                    d_xq.ptr,
                    h as i32,
                    b as i32,
                    self.rms_eps,
                    0.0,
                    1,
                );
            }
            layer.gate_proj.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, d_gate.ptr as *mut f32, b)?;
            layer.up_proj.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, d_up.ptr as *mut f32, b)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(
                    self.stream,
                    d_gate.ptr as *const f32,
                    d_up.ptr as *const f32,
                    d_act.ptr as *mut f32,
                    d_actq.ptr,
                    ff as i32,
                    b as i32,
                    0,
                    1,
                );
            }
            layer.down_proj.matmul_prequant(self.stream, d_actq.ptr, d_act.ptr as *const f32, d_mlp.ptr as *mut f32, b)?;
        }
        unsafe {
            ops_ext::rad_llm_res_add_batch(self.stream, d_x.ptr as *mut f32, d_mlp.ptr as *const f32, h as i32, b as i32);
        }
        Ok(())
    }

    fn ar_step_b1(
        &self,
        tok: usize,
        pos: usize,
        max_ctx: usize,
        kc: &mut [DevBuf],
        vc: &mut [DevBuf],
        d_tok: &mut DevBuf,
        d_pos: &mut DevBuf,
        d_x: &mut DevBuf,
        d_norm: &mut DevBuf,
        d_xq: &mut DevBuf,
        d_q: &mut DevBuf,
        d_k: &mut DevBuf,
        d_v: &mut DevBuf,
        d_attn: &mut DevBuf,
        d_o: &mut DevBuf,
        d_actq: &mut DevBuf,
        d_mlp: &mut DevBuf,
    ) -> Result<()> {
        let h = self.hidden_size;
        let ff = self.intermediate_size;
        let n_h = self.num_heads;
        let n_kv = self.num_kv_heads;
        let dh = self.head_dim;
        let tok_i = tok as i32;
        let pos_i = pos as i32;
        dev_copy_from(d_tok, &tok_i.to_le_bytes(), Some(self.stream))?;
        dev_copy_from(d_pos, &pos_i.to_le_bytes(), Some(self.stream))?;
        unsafe {
            ops_ext::rad_llm_embed_lookup(
                self.stream,
                self.d_embed_f16.ptr as *const u8,
                d_tok.ptr as *const i32,
                d_x.ptr as *mut f32,
                h as i32,
                1,
                30,
                1.0,
            );
        }
        for (li, layer) in self.ar_layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    self.stream,
                    d_x.ptr as *mut f32,
                    if li == 0 { std::ptr::null() } else { d_mlp.ptr as *const f32 },
                    std::ptr::null(),
                    layer.input_ln.ptr as *const f32,
                    d_norm.ptr as *mut f32,
                    d_xq.ptr,
                    h as i32,
                    1,
                    self.rms_eps,
                    0.0,
                    1,
                );
                ops_ext::rad_llm_qkv_b1(
                    self.stream,
                    layer.q_proj.w.ptr as *const u8,
                    layer.k_proj.w.ptr as *const u8,
                    layer.v_proj.w.ptr as *const u8,
                    d_xq.ptr,
                    d_q.ptr as *mut f32,
                    d_k.ptr as *mut f32,
                    d_v.ptr as *mut f32,
                    (n_h * dh) as i32,
                    (n_kv * dh) as i32,
                    h as i32,
                );
                ops_ext::rad_llm_qk_norm_rope_kv(
                    self.stream,
                    d_q.ptr as *mut f32,
                    d_k.ptr as *mut f32,
                    d_v.ptr as *const f32,
                    layer.q_norm.ptr as *const f32,
                    layer.k_norm.ptr as *const f32,
                    kc[li].ptr as *mut u16,
                    vc[li].ptr as *mut u16,
                    d_pos.ptr as *const i32,
                    d_pos.ptr as *const i32,
                    1,
                    n_h as i32,
                    n_kv as i32,
                    dh as i32,
                    dh as i32,
                    max_ctx as i32,
                    self.rope_theta,
                    self.rms_eps,
                    1,
                    0.0,
                    1,
                );
                ops_ext::rad_llm_gqa_decode(
                    self.stream,
                    d_q.ptr as *const f32,
                    kc[li].ptr as *const u16,
                    vc[li].ptr as *const u16,
                    d_attn.ptr as *mut f32,
                    (pos + 1) as i32,
                    n_h as i32,
                    n_kv as i32,
                    dh as i32,
                    max_ctx as i32,
                    0,
                    0.0,
                );
                ops::rad_quantize_q8_1(self.stream, d_attn.ptr as *const f32, d_xq.ptr, (n_h * dh) as i32, 1);
            }
            layer.o_proj.matmul_prequant(self.stream, d_xq.ptr, d_attn.ptr as *const f32, d_o.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    self.stream,
                    d_x.ptr as *mut f32,
                    d_o.ptr as *const f32,
                    std::ptr::null(),
                    layer.post_ln.ptr as *const f32,
                    d_norm.ptr as *mut f32,
                    d_xq.ptr,
                    h as i32,
                    1,
                    self.rms_eps,
                    0.0,
                    1,
                );
                ops_ext::rad_llm_gu_act_q8_b1(
                    self.stream,
                    layer.gate_proj.w.ptr as *const u8,
                    layer.up_proj.w.ptr as *const u8,
                    d_xq.ptr,
                    d_actq.ptr,
                    ff as i32,
                    h as i32,
                    0,
                );
            }
            layer.down_proj.matmul_prequant(self.stream, d_actq.ptr, d_actq.ptr as *const f32, d_mlp.ptr as *mut f32, 1)?;
        }
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                self.stream,
                d_x.ptr as *mut f32,
                d_mlp.ptr as *const f32,
                std::ptr::null(),
                self.d_final_norm.ptr as *const f32,
                d_norm.ptr as *mut f32,
                d_xq.ptr,
                h as i32,
                1,
                self.rms_eps,
                0.0,
                1,
            );
        }
        Ok(())
    }

    fn eval_head_b1(
        &self,
        head: &GpuLinear,
        d_xq: &DevBuf,
        d_norm: &DevBuf,
        d_logits: &mut DevBuf,
        out_host: &mut [f32],
    ) -> Result<()> {
        head.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, d_logits.ptr as *mut f32, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        let raw = unsafe {
            std::slice::from_raw_parts_mut(out_host.as_mut_ptr() as *mut u8, out_host.len() * 4)
        };
        dev_copy_to_host(d_logits, raw)?;
        Ok(())
    }

    fn expand_ar_kv_cache_to_nar(
        &self,
        kc: &[DevBuf],
        vc: &[DevBuf],
        ar_len: usize,
        nar_len: usize,
    ) -> Result<(Vec<DevBuf>, Vec<DevBuf>)> {
        let total_len = ar_len + nar_len;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let rep = (self.num_heads / self.num_kv_heads).max(1);
        let dh = self.head_dim;
        let mut k_full = Vec::with_capacity(self.num_layers);
        let mut v_full = Vec::with_capacity(self.num_layers);
        let mut h_u16 = vec![0u16; ar_len * kv_dim];
        let mut h_f32 = vec![0.0f32; ar_len * q_dim];
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        for li in 0..self.num_layers {
            let mut dk = dev_alloc(total_len * q_dim * 4)?;
            let mut dv = dev_alloc(total_len * q_dim * 4)?;
            for (src_buf, dst_buf) in [(&kc[li], &mut dk), (&vc[li], &mut dv)] {
                let raw_u16 = unsafe {
                    std::slice::from_raw_parts_mut(h_u16.as_mut_ptr() as *mut u8, h_u16.len() * 2)
                };
                dev_copy_to_host(src_buf, raw_u16)?;
                h_f32.par_chunks_mut(q_dim).enumerate().for_each(|(t, row_dst)| {
                    let row_src = &h_u16[t * kv_dim..(t + 1) * kv_dim];
                    for kvh in 0..self.num_kv_heads {
                        let s0 = kvh * dh;
                        for r in 0..rep {
                            let d0 = (kvh * rep + r) * dh;
                            for d in 0..dh {
                                row_dst[d0 + d] = f16_to_f32(row_src[s0 + d]);
                            }
                        }
                    }
                });
                let raw_f32 = unsafe {
                    std::slice::from_raw_parts(h_f32.as_ptr() as *const u8, h_f32.len() * 4)
                };
                dev_copy_from(dst_buf, raw_f32, Some(self.stream))?;
            }
            k_full.push(dk);
            v_full.push(dv);
        }
        Ok((k_full, v_full))
    }

    fn run_nar_chunk(
        &self,
        k_full: &mut [DevBuf],
        v_full: &mut [DevBuf],
        ar_len: usize,
        noise_t64: &[f32],
        steps: usize,
    ) -> Result<Vec<f32>> {
        let t_lat = noise_t64.len() / 64;
        let nar_len = t_lat + 2;
        let total_kv = ar_len + nar_len;
        let h = self.hidden_size;
        let ff = self.intermediate_size;
        let n_h = self.num_heads;
        let dh = self.head_dim;
        let q_dim = n_h * dh;

        let pos_i32: Vec<i32> = (0..nar_len).map(|i| (ar_len + i) as i32).collect();
        let d_nar_pos = upload_bytes(unsafe {
            std::slice::from_raw_parts(pos_i32.as_ptr() as *const u8, nar_len * 4)
        })?;
        let q8_row_bytes = (h / 32) * 40;
        let q8_ff_bytes = (ff / 32) * 40;
        let mut d_lat_pad = dev_alloc(nar_len * 64 * 4)?;
        let d_te = dev_alloc(h * 4)?;
        let d_x = dev_alloc(nar_len * h * 4)?;
        let d_norm = dev_alloc(nar_len * h * 4)?;
        let d_xq = dev_alloc(nar_len * q8_row_bytes)?;
        let d_q = dev_alloc(nar_len * q_dim * 4)?;
        let d_attn = dev_alloc(nar_len * q_dim * 4)?;
        let d_o = dev_alloc(nar_len * h * 4)?;
        let d_gate = dev_alloc(nar_len * ff * 4)?;
        let d_up = dev_alloc(nar_len * ff * 4)?;
        let d_act = dev_alloc(nar_len * ff * 4)?;
        let d_actq = dev_alloc(nar_len * q8_ff_bytes)?;
        let d_mlp = dev_alloc(nar_len * h * 4)?;
        let d_vel_pad = dev_alloc(nar_len * 64 * 4)?;

        let mut d_te_mut = d_te;
        let mut state = noise_t64.to_vec();
        let mut pad_host = vec![0.0f32; nar_len * 64];
        let mut vel_pad_host = vec![0.0f32; nar_len * 64];

        let mut eval_vel = |cur_state: &[f32], raw_t: f64| -> Result<Vec<f32>> {
            pad_host[..64].fill(0.0);
            pad_host[64..(t_lat + 1) * 64].copy_from_slice(cur_state);
            pad_host[(t_lat + 1) * 64..].fill(0.0);
            dev_copy_from(
                &mut d_lat_pad,
                unsafe { std::slice::from_raw_parts(pad_host.as_ptr() as *const u8, pad_host.len() * 4) },
                Some(self.stream),
            )?;
            let shifted = yue2_shift_t(raw_t, self.timestep_shift);
            let te = self.compute_time_embed(shifted);
            dev_copy_from(
                &mut d_te_mut,
                unsafe { std::slice::from_raw_parts(te.as_ptr() as *const u8, te.len() * 4) },
                Some(self.stream),
            )?;
            self.vae2llm.matmul_prequant(
                self.stream,
                std::ptr::null(),
                d_lat_pad.ptr as *const f32,
                d_x.ptr as *mut f32,
                nar_len,
            )?;
            unsafe {
                ops_ext::rad_llm_add_bias(self.stream, d_x.ptr as *mut f32, d_te_mut.ptr as *const f32, h as i32, nar_len as i32);
                ops_ext::rad_llm_res_add_batch(
                    self.stream,
                    d_x.ptr as *mut f32,
                    self.d_latent_pe.ptr as *const f32,
                    h as i32,
                    nar_len as i32,
                );
            }
            for (li, layer) in self.nar_layers.iter().enumerate() {
                let need_q8 = matches!(layer.q_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
                unsafe {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(
                        self.stream,
                        d_x.ptr as *mut f32,
                        if li == 0 { std::ptr::null() } else { d_mlp.ptr as *const f32 },
                        std::ptr::null(),
                        layer.input_ln.ptr as *const f32,
                        d_norm.ptr as *mut f32,
                        d_xq.ptr,
                        h as i32,
                        nar_len as i32,
                        self.rms_eps,
                        0.0,
                        need_q8,
                    );
                }
                let k_nar_ptr = unsafe { (k_full[li].ptr as *mut f32).add(ar_len * q_dim) };
                let v_nar_ptr = unsafe { (v_full[li].ptr as *mut f32).add(ar_len * q_dim) };
                layer.q_proj.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, d_q.ptr as *mut f32, nar_len)?;
                layer.k_proj_dup.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, k_nar_ptr, nar_len)?;
                layer.v_proj_dup.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, v_nar_ptr, nar_len)?;
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        self.stream,
                        d_q.ptr as *mut f32,
                        k_nar_ptr,
                        v_nar_ptr as *const f32,
                        layer.q_norm.ptr as *const f32,
                        layer.k_norm.ptr as *const f32,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        d_nar_pos.ptr as *const i32,
                        d_nar_pos.ptr as *const i32,
                        nar_len as i32,
                        n_h as i32,
                        n_h as i32,
                        dh as i32,
                        dh as i32,
                        (total_kv + 8) as i32,
                        self.rope_theta,
                        self.rms_eps,
                        1,
                        0.0,
                        0,
                    );
                    let arc = ops_ext::rad_flux_cross_attn(
                        self.stream,
                        d_q.ptr as *const f32,
                        k_full[li].ptr as *const f32,
                        v_full[li].ptr as *const f32,
                        d_attn.ptr as *mut f32,
                        nar_len as i32,
                        total_kv as i32,
                        n_h as i32,
                        dh as i32,
                        0,
                    );
                    if arc != 0 {
                        return Err(anyhow!("rad_flux_cross_attn failed rc={arc}"));
                    }
                    if need_q8 != 0 {
                        ops::rad_quantize_q8_1(self.stream, d_attn.ptr as *const f32, d_xq.ptr, q_dim as i32, nar_len as i32);
                    }
                }
                layer.o_proj.matmul_prequant(self.stream, d_xq.ptr, d_attn.ptr as *const f32, d_o.ptr as *mut f32, nar_len)?;
                unsafe {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(
                        self.stream,
                        d_x.ptr as *mut f32,
                        d_o.ptr as *const f32,
                        std::ptr::null(),
                        layer.pre_mlp_ln.ptr as *const f32,
                        d_norm.ptr as *mut f32,
                        d_xq.ptr,
                        h as i32,
                        nar_len as i32,
                        self.rms_eps,
                        0.0,
                        need_q8,
                    );
                }
                layer.gate_proj.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, d_gate.ptr as *mut f32, nar_len)?;
                layer.up_proj.matmul_prequant(self.stream, d_xq.ptr, d_norm.ptr as *const f32, d_up.ptr as *mut f32, nar_len)?;
                unsafe {
                    ops_ext::rad_llm_act_mul_q8(
                        self.stream,
                        d_gate.ptr as *const f32,
                        d_up.ptr as *const f32,
                        d_act.ptr as *mut f32,
                        d_actq.ptr,
                        ff as i32,
                        nar_len as i32,
                        0,
                        need_q8,
                    );
                }
                layer.down_proj.matmul_prequant(self.stream, d_actq.ptr, d_act.ptr as *const f32, d_mlp.ptr as *mut f32, nar_len)?;
            }
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    self.stream,
                    d_x.ptr as *mut f32,
                    d_mlp.ptr as *const f32,
                    std::ptr::null(),
                    self.d_final_norm.ptr as *const f32,
                    d_norm.ptr as *mut f32,
                    std::ptr::null_mut(),
                    h as i32,
                    nar_len as i32,
                    self.rms_eps,
                    0.0,
                    0,
                );
            }
            self.llm2vae.matmul_prequant(
                self.stream,
                std::ptr::null(),
                d_norm.ptr as *const f32,
                d_vel_pad.ptr as *mut f32,
                nar_len,
            )?;
            unsafe { rad_hip::hipStreamSynchronize(self.stream); }
            let raw_v = unsafe {
                std::slice::from_raw_parts_mut(vel_pad_host.as_mut_ptr() as *mut u8, vel_pad_host.len() * 4)
            };
            dev_copy_to_host(&d_vel_pad, raw_v)?;
            Ok(vel_pad_host[64..(t_lat + 1) * 64].to_vec())
        };

        let dt = 1.0f64 / (steps.max(1) as f64);
        let dt_half = (dt * 0.5) as f32;
        let dt_f32 = dt as f32;
        let mut mid = vec![0.0f32; state.len()];
        for step in 0..steps.max(1) {
            let t = 1.0 - (step as f64) * dt;
            let raw = logit_clamped(t);
            let first = eval_vel(&state, raw)?;
            for i in 0..state.len() {
                mid[i] = state[i] - first[i] * dt_half;
            }
            let raw_mid = logit_clamped(t - dt * 0.5);
            let second = eval_vel(&mid, raw_mid)?;
            for i in 0..state.len() {
                state[i] -= second[i] * dt_f32;
            }
        }
        Ok(state)
    }

    pub fn generate(&self, params: &YuE2Params<'_>) -> Result<(Vec<f32>, usize)> {
        let t_all = Instant::now();
        let cot = match params.cot {
            "off" | "melody" | "full" => params.cot,
            _ => "full",
        };
        let inst = match cot {
            "off" => INST_OFF,
            "melody" => INST_MELODY,
            _ => INST_FULL,
        };
        let lyrics = params.lyrics.unwrap_or("[Instrumental]\n");
        let full_text = format!("{inst}\n[Tags]\n{}\n[Lyrics]\n{lyrics}\n", params.prompt);
        let mut base_ids = vec![YUE2_EOD];
        base_ids.extend(self.tokenizer.encode(&full_text));

        let max_sem = params
            .duration_seconds
            .map(|d| ((d * 25.0).round() as usize).clamp(200, 9000))
            .unwrap_or(9000);
        let max_abc = if cot == "off" { 0 } else { 4096 };
        let max_ctx = (base_ids.len() + max_abc + max_sem + 16).min(YUE2_CONTEXT);

        let h = self.hidden_size;
        let ff = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let pf_chunk = 512usize;
        let q8_row_bytes = (h / 32) * 40;
        let q8_ff_bytes = (ff / 32) * 40;

        let mut kc: Vec<DevBuf> = (0..self.num_layers)
            .map(|_| dev_alloc(max_ctx * kv_dim * 2))
            .collect::<Result<Vec<_>>>()?;
        let mut vc: Vec<DevBuf> = (0..self.num_layers)
            .map(|_| dev_alloc(max_ctx * kv_dim * 2))
            .collect::<Result<Vec<_>>>()?;

        let mut d_toks = dev_alloc(pf_chunk * 4)?;
        let mut d_pos = dev_alloc(pf_chunk * 4)?;
        let mut d_x = dev_alloc(pf_chunk * h * 4)?;
        let mut d_norm = dev_alloc(pf_chunk * h * 4)?;
        let mut d_xq = dev_alloc(pf_chunk * q8_row_bytes)?;
        let mut d_q = dev_alloc(pf_chunk * q_dim * 4)?;
        let mut d_k = dev_alloc(pf_chunk * kv_dim * 4)?;
        let mut d_v = dev_alloc(pf_chunk * kv_dim * 4)?;
        let mut d_attn = dev_alloc(pf_chunk * q_dim * 4)?;
        let mut d_o = dev_alloc(pf_chunk * h * 4)?;
        let mut d_gate = dev_alloc(pf_chunk * ff * 4)?;
        let mut d_up = dev_alloc(pf_chunk * ff * 4)?;
        let mut d_act = dev_alloc(pf_chunk * ff * 4)?;
        let mut d_actq = dev_alloc(pf_chunk * q8_ff_bytes)?;
        let mut d_mlp = dev_alloc(pf_chunk * h * 4)?;
        let mut d_logits_abc = dev_alloc(self.lm_head_abc.n_out * 4)?;
        let mut d_logits_sem = dev_alloc(self.lm_head_sem.n_out * 4)?;

        let mut cur_pos = 0usize;
        let prefill_seq = |seq: &[usize],
                           pos_ref: &mut usize,
                           kc_ref: &mut [DevBuf],
                           vc_ref: &mut [DevBuf],
                           d_toks: &mut DevBuf,
                           d_pos: &mut DevBuf,
                           d_x: &mut DevBuf,
                           d_norm: &mut DevBuf,
                           d_xq: &mut DevBuf,
                           d_q: &mut DevBuf,
                           d_k: &mut DevBuf,
                           d_v: &mut DevBuf,
                           d_attn: &mut DevBuf,
                           d_o: &mut DevBuf,
                           d_gate: &mut DevBuf,
                           d_up: &mut DevBuf,
                           d_act: &mut DevBuf,
                           d_actq: &mut DevBuf,
                           d_mlp: &mut DevBuf|
         -> Result<()> {
            let mut off = 0usize;
            while off < seq.len() {
                let end = (off + pf_chunk).min(seq.len());
                self.ar_prefill_chunk(
                    &seq[off..end],
                    *pos_ref,
                    max_ctx,
                    kc_ref,
                    vc_ref,
                    d_toks,
                    d_pos,
                    d_x,
                    d_norm,
                    d_xq,
                    d_q,
                    d_k,
                    d_v,
                    d_attn,
                    d_o,
                    d_gate,
                    d_up,
                    d_act,
                    d_actq,
                    d_mlp,
                )?;
                *pos_ref += end - off;
                off = end;
            }
            Ok(())
        };

        let t_abc0 = Instant::now();
        let mut abc_ids: Vec<usize> = Vec::new();
        let mut prefix_tokens = base_ids.clone();
        if cot == "off" {
            prefix_tokens.extend_from_slice(&[YUE2_ABC_START, YUE2_ABC_END, YUE2_MUSIC_START]);
            let pre_len = prefix_tokens.len();
            if pre_len > 1 {
                prefill_seq(
                    &prefix_tokens[..pre_len - 1],
                    &mut cur_pos,
                    &mut kc,
                    &mut vc,
                    &mut d_toks,
                    &mut d_pos,
                    &mut d_x,
                    &mut d_norm,
                    &mut d_xq,
                    &mut d_q,
                    &mut d_k,
                    &mut d_v,
                    &mut d_attn,
                    &mut d_o,
                    &mut d_gate,
                    &mut d_up,
                    &mut d_act,
                    &mut d_actq,
                    &mut d_mlp,
                )?;
            }
        } else {
            let mut abc_prefix = base_ids.clone();
            abc_prefix.push(YUE2_ABC_START);
            let pre_len = abc_prefix.len();
            if pre_len > 1 {
                prefill_seq(
                    &abc_prefix[..pre_len - 1],
                    &mut cur_pos,
                    &mut kc,
                    &mut vc,
                    &mut d_toks,
                    &mut d_pos,
                    &mut d_x,
                    &mut d_norm,
                    &mut d_xq,
                    &mut d_q,
                    &mut d_k,
                    &mut d_v,
                    &mut d_attn,
                    &mut d_o,
                    &mut d_gate,
                    &mut d_up,
                    &mut d_act,
                    &mut d_actq,
                    &mut d_mlp,
                )?;
            }
            self.ar_step_b1(
                abc_prefix[pre_len - 1],
                cur_pos,
                max_ctx,
                &mut kc,
                &mut vc,
                &mut d_toks,
                &mut d_pos,
                &mut d_x,
                &mut d_norm,
                &mut d_xq,
                &mut d_q,
                &mut d_k,
                &mut d_v,
                &mut d_attn,
                &mut d_o,
                &mut d_actq,
                &mut d_mlp,
            )?;
            cur_pos += 1;

            let abc_cfg = SamplingCfg {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 30,
                rep_penalty: 1.005,
                penalty_window: 100,
                min_tokens: 32,
                max_tokens: max_abc,
            };
            let mut rng_abc = SplitMix64::new(params.seed);
            let mut logits_abc = vec![0.0f32; self.lm_head_abc.n_out];
            let end_local = YUE2_EOD;
            for step in 0..abc_cfg.max_tokens {
                self.eval_head_b1(&self.lm_head_abc, &d_xq, &d_norm, &mut d_logits_abc, &mut logits_abc)?;
                let local_id = sample_sliced_logits(
                    &mut logits_abc,
                    end_local,
                    &abc_ids,
                    step,
                    &abc_cfg,
                    &mut rng_abc,
                );
                if local_id == end_local {
                    break;
                }
                abc_ids.push(local_id);
                if cur_pos + 2 >= max_ctx {
                    break;
                }
                self.ar_step_b1(
                    local_id,
                    cur_pos,
                    max_ctx,
                    &mut kc,
                    &mut vc,
                    &mut d_toks,
                    &mut d_pos,
                    &mut d_x,
                    &mut d_norm,
                    &mut d_xq,
                    &mut d_q,
                    &mut d_k,
                    &mut d_v,
                    &mut d_attn,
                    &mut d_o,
                    &mut d_actq,
                    &mut d_mlp,
                )?;
                cur_pos += 1;
            }
            prefix_tokens.push(YUE2_ABC_START);
            prefix_tokens.extend_from_slice(&abc_ids);
            prefix_tokens.extend_from_slice(&[YUE2_ABC_END, YUE2_MUSIC_START]);
            self.ar_step_b1(
                YUE2_ABC_END,
                cur_pos,
                max_ctx,
                &mut kc,
                &mut vc,
                &mut d_toks,
                &mut d_pos,
                &mut d_x,
                &mut d_norm,
                &mut d_xq,
                &mut d_q,
                &mut d_k,
                &mut d_v,
                &mut d_attn,
                &mut d_o,
                &mut d_actq,
                &mut d_mlp,
            )?;
            cur_pos += 1;
        }
        let t_abc = t_abc0.elapsed().as_secs_f64();

        let t_sem0 = Instant::now();
        let cfg_scale = params
            .cfg_scale
            .unwrap_or_else(|| if cot == "off" { 1.01 } else { 1.0 });
        let use_cfg = (cfg_scale - 1.0).abs() > 1e-4;

        self.ar_step_b1(
            YUE2_MUSIC_START,
            cur_pos,
            max_ctx,
            &mut kc,
            &mut vc,
            &mut d_toks,
            &mut d_pos,
            &mut d_x,
            &mut d_norm,
            &mut d_xq,
            &mut d_q,
            &mut d_k,
            &mut d_v,
            &mut d_attn,
            &mut d_o,
            &mut d_actq,
            &mut d_mlp,
        )?;
        cur_pos += 1;

        let mut neg_kc: Vec<DevBuf> = Vec::new();
        let mut neg_vc: Vec<DevBuf> = Vec::new();
        let mut neg_pos = 0usize;
        let mut neg_logits = vec![0.0f32; self.lm_head_sem.n_out];
        if use_cfg {
            neg_kc = (0..self.num_layers)
                .map(|_| dev_alloc(max_ctx * kv_dim * 2))
                .collect::<Result<Vec<_>>>()?;
            neg_vc = (0..self.num_layers)
                .map(|_| dev_alloc(max_ctx * kv_dim * 2))
                .collect::<Result<Vec<_>>>()?;
            let mut neg_prefix = vec![YUE2_EOD];
            neg_prefix.extend(self.tokenizer.encode(inst));
            if cot == "off" {
                neg_prefix.push(YUE2_MUSIC_START);
            } else {
                neg_prefix.push(YUE2_ABC_START);
                neg_prefix.extend_from_slice(&abc_ids);
                neg_prefix.extend_from_slice(&[YUE2_ABC_END, YUE2_MUSIC_START]);
            }
            if neg_prefix.len() > 1 {
                prefill_seq(
                    &neg_prefix[..neg_prefix.len() - 1],
                    &mut neg_pos,
                    &mut neg_kc,
                    &mut neg_vc,
                    &mut d_toks,
                    &mut d_pos,
                    &mut d_x,
                    &mut d_norm,
                    &mut d_xq,
                    &mut d_q,
                    &mut d_k,
                    &mut d_v,
                    &mut d_attn,
                    &mut d_o,
                    &mut d_gate,
                    &mut d_up,
                    &mut d_act,
                    &mut d_actq,
                    &mut d_mlp,
                )?;
            }
            self.ar_step_b1(
                *neg_prefix.last().unwrap(),
                neg_pos,
                max_ctx,
                &mut neg_kc,
                &mut neg_vc,
                &mut d_toks,
                &mut d_pos,
                &mut d_x,
                &mut d_norm,
                &mut d_xq,
                &mut d_q,
                &mut d_k,
                &mut d_v,
                &mut d_attn,
                &mut d_o,
                &mut d_actq,
                &mut d_mlp,
            )?;
            neg_pos += 1;
            self.eval_head_b1(&self.lm_head_sem, &d_xq, &d_norm, &mut d_logits_sem, &mut neg_logits)?;
        }

        let sem_cfg = SamplingCfg {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 100,
            rep_penalty: 1.2,
            penalty_window: 50,
            min_tokens: 200.min(max_sem),
            max_tokens: max_sem,
        };
        let mut rng_sem = SplitMix64::new(params.seed);
        let mut logits_sem = vec![0.0f32; self.lm_head_sem.n_out];
        let mut sem_local_hist: Vec<usize> = Vec::with_capacity(max_sem);
        let mut codec_ids: Vec<usize> = Vec::with_capacity(max_sem);
        let mut pos_last_tok_evaluated = false;
        if use_cfg {
            self.ar_step_b1(
                YUE2_MUSIC_START,
                cur_pos - 1,
                max_ctx,
                &mut kc,
                &mut vc,
                &mut d_toks,
                &mut d_pos,
                &mut d_x,
                &mut d_norm,
                &mut d_xq,
                &mut d_q,
                &mut d_k,
                &mut d_v,
                &mut d_attn,
                &mut d_o,
                &mut d_actq,
                &mut d_mlp,
            )?;
        }
        for step in 0..sem_cfg.max_tokens {
            if !pos_last_tok_evaluated {
                self.eval_head_b1(&self.lm_head_sem, &d_xq, &d_norm, &mut d_logits_sem, &mut logits_sem)?;
            }
            if use_cfg {
                for i in 0..logits_sem.len() {
                    logits_sem[i] = neg_logits[i] + cfg_scale * (logits_sem[i] - neg_logits[i]);
                }
            }
            let local_id = sample_sliced_logits(
                &mut logits_sem,
                0,
                &sem_local_hist,
                step,
                &sem_cfg,
                &mut rng_sem,
            );
            if local_id == 0 {
                break;
            }
            let codec = local_id - 1;
            let vocab_tok = YUE2_CODEC_OFFSET + codec;
            sem_local_hist.push(local_id);
            codec_ids.push(codec);
            if step + 1 >= sem_cfg.max_tokens || cur_pos + 2 >= max_ctx {
                break;
            }
            if use_cfg {
                self.ar_step_b1(
                    vocab_tok,
                    neg_pos,
                    max_ctx,
                    &mut neg_kc,
                    &mut neg_vc,
                    &mut d_toks,
                    &mut d_pos,
                    &mut d_x,
                    &mut d_norm,
                    &mut d_xq,
                    &mut d_q,
                    &mut d_k,
                    &mut d_v,
                    &mut d_attn,
                    &mut d_o,
                    &mut d_actq,
                    &mut d_mlp,
                )?;
                neg_pos += 1;
                self.eval_head_b1(&self.lm_head_sem, &d_xq, &d_norm, &mut d_logits_sem, &mut neg_logits)?;
            }
            self.ar_step_b1(
                vocab_tok,
                cur_pos,
                max_ctx,
                &mut kc,
                &mut vc,
                &mut d_toks,
                &mut d_pos,
                &mut d_x,
                &mut d_norm,
                &mut d_xq,
                &mut d_q,
                &mut d_k,
                &mut d_v,
                &mut d_attn,
                &mut d_o,
                &mut d_actq,
                &mut d_mlp,
            )?;
            cur_pos += 1;
            pos_last_tok_evaluated = false;
        }
        drop(neg_kc);
        drop(neg_vc);
        let t_sem = t_sem0.elapsed().as_secs_f64();
        let n_frames = codec_ids.len();
        if n_frames == 0 {
            return Err(anyhow!("YuE2 AR produced zero semantic codec tokens"));
        }
        let sem_tps = (n_frames as f64) / t_sem.max(1e-6);
        eprintln!(
            "yue2-3b AR: abc={} tok ({:.2}s), music={} tok ({:.2}s @ {:.1} tok/s, cot={}, cfg={:.2})",
            abc_ids.len(),
            t_abc,
            n_frames,
            t_sem,
            sem_tps,
            cot,
            cfg_scale
        );

        let t_nar0 = Instant::now();
        let chunks = yue2_chunk_ranges(n_frames, prefix_tokens.len(), YUE2_CONTEXT);
        let mut rng_noise = SplitMix64::new(params.seed);
        let full_noise: Vec<f32> = (0..n_frames * 64).map(|_| rng_noise.randn()).collect();
        let mut all_latents = Vec::with_capacity(n_frames * 64);

        if chunks.len() == 1 && cur_pos == prefix_tokens.len() + n_frames && cur_pos < max_ctx {
            self.ar_step_b1(
                YUE2_MUSIC_END,
                cur_pos,
                max_ctx,
                &mut kc,
                &mut vc,
                &mut d_toks,
                &mut d_pos,
                &mut d_x,
                &mut d_norm,
                &mut d_xq,
                &mut d_q,
                &mut d_k,
                &mut d_v,
                &mut d_attn,
                &mut d_o,
                &mut d_actq,
                &mut d_mlp,
            )?;
            cur_pos += 1;
            let (mut k_full, mut v_full) =
                self.expand_ar_kv_cache_to_nar(&kc, &vc, cur_pos, n_frames + 2)?;
            drop(kc);
            drop(vc);
            let chunk_lat =
                self.run_nar_chunk(&mut k_full, &mut v_full, cur_pos, &full_noise, params.steps)?;
            all_latents.extend_from_slice(&chunk_lat);
        } else {
            for (a, b) in chunks {
                let mut ar_seq = Vec::with_capacity(prefix_tokens.len() + (b - a) + 1);
                ar_seq.extend_from_slice(&prefix_tokens);
                for &c in &codec_ids[a..b] {
                    ar_seq.push(YUE2_CODEC_OFFSET + c);
                }
                ar_seq.push(YUE2_MUSIC_END);
                let mut p_pos = 0usize;
                prefill_seq(
                    &ar_seq,
                    &mut p_pos,
                    &mut kc,
                    &mut vc,
                    &mut d_toks,
                    &mut d_pos,
                    &mut d_x,
                    &mut d_norm,
                    &mut d_xq,
                    &mut d_q,
                    &mut d_k,
                    &mut d_v,
                    &mut d_attn,
                    &mut d_o,
                    &mut d_gate,
                    &mut d_up,
                    &mut d_act,
                    &mut d_actq,
                    &mut d_mlp,
                )?;
                let (mut k_full, mut v_full) =
                    self.expand_ar_kv_cache_to_nar(&kc, &vc, ar_seq.len(), (b - a) + 2)?;
                let chunk_lat = self.run_nar_chunk(
                    &mut k_full,
                    &mut v_full,
                    ar_seq.len(),
                    &full_noise[a * 64..b * 64],
                    params.steps,
                )?;
                all_latents.extend_from_slice(&chunk_lat);
            }
        }
        let t_nar = t_nar0.elapsed().as_secs_f64();

        let t_vae0 = Instant::now();
        let wav = self.vae.decode_tiled(&all_latents, n_frames)?;
        let t_vae = t_vae0.elapsed().as_secs_f64();
        let dur_s = (wav.len() / 2) as f64 / 48000.0;
        let tot_s = t_all.elapsed().as_secs_f64();
        eprintln!(
            "yue2-3b total={:.2}s (abc={:.2}s, sem={:.2}s @ {:.1} tok/s, nar={:.2}s/{}steps, vae={:.2}s, audio={:.2}s, RTF={:.3})",
            tot_s,
            t_abc,
            t_sem,
            sem_tps,
            t_nar,
            params.steps,
            t_vae,
            dur_s,
            tot_s / dur_s.max(1e-6)
        );
        Ok((wav, n_frames))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_and_bpe_tokenizer() {
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(decode_base64("d29ybGQ=").unwrap(), b"world");
        let vocab = "SA== 0\nZQ== 1\nbA== 2\nbw== 3\nSGVs 4\nSGVsbG8= 5\nIA== 6\n";
        let tok = YuE2Tokenizer::from_tiktoken_str(vocab).unwrap();
        assert_eq!(tok.encode("Hello"), vec![5]);
        assert_eq!(tok.encode("He"), vec![0, 1]);
    }

    #[test]
    fn test_yue2_chunk_ranges_and_shift() {
        let r = yue2_chunk_ranges(4500, 1500, YUE2_CONTEXT);
        assert_eq!(r, vec![(0, 4500)]);
        let r2 = yue2_chunk_ranges(12000, 4573, YUE2_CONTEXT);
        assert_eq!(r2, vec![(0, 10000), (10000, 12000)]);
        let s = yue2_shift_t(0.0, 1.0);
        assert!((s - 0.5).abs() < 1e-6);
        let s2 = yue2_shift_t(logit_clamped(0.75), 1.0);
        assert!((s2 - 0.75).abs() < 1e-5);
    }

    #[test]
    fn test_yue2_vae_output_length() {
        let strides = [2usize, 2, 4, 4, 5, 6];
        assert_eq!(yue2_vae_natural_output_length(1, &strides), 1920 - 64);
        assert_eq!(yue2_vae_natural_output_length(100, &strides), 1920 * 100 - 64);
        assert_eq!(yue2_vae_natural_output_length(1500, &strides), 1920 * 1500 - 64);
    }

    #[test]
    fn test_yue2_sampling_min_tokens_and_penalty() {
        let mut rng = SplitMix64::new(42);
        let cfg = SamplingCfg {
            temperature: 0.0,
            top_p: 0.95,
            top_k: 10,
            rep_penalty: 2.0,
            penalty_window: 50,
            min_tokens: 5,
            max_tokens: 10,
        };
        let mut logits = vec![10.0f32, 4.0, 3.0, 1.0];
        let tok0 = sample_sliced_logits(&mut logits, 0, &[], 0, &cfg, &mut rng);
        assert_eq!(tok0, 1);
        let mut logits2 = vec![1.0f32, 4.0, 3.0, 1.0];
        let tok1 = sample_sliced_logits(&mut logits2, 0, &[1], 6, &cfg, &mut rng);
        assert_eq!(tok1, 2);
    }
}
