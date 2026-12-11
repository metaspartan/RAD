use crate::config::AudioConfig;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::dequant::{bf16_to_f32, quantize_32_to_q8_0};
use rad_core::weights::{
    dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource,
};
use rad_hip::{DevBuf, HipStream};
use serde::Deserialize;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

const AUDIO_CODE_OFFSET: usize = 151675;
const SEMANTIC_VOCAB_SIZE: usize = 16384;
const AUDIO_END_TOKEN_ID: u32 = 151670;
const AUDIO_CFG_TOKEN_ID: u32 = 151654;
const CHUNK_FRAMES: usize = 200;
const CHUNK_HOP: usize = 100;
const OVERLAP_LATENT_LENGTH: usize = 172;
const CROP_LEFT_LATENT: usize = 86;
const CROP_RIGHT_LATENT: usize = 258;
const MAX_PROMPT_TOKENS: usize = 4096;

pub struct MiniMaxMusic3Params<'a> {
    pub prompt: &'a str,
    pub lyrics: Option<&'a str>,
    pub duration_seconds: f32,
    pub steps: usize,
    pub flow_cfg_scale: f32,
    pub ar_cfg_scale: f32,
    pub top_k: usize,
    pub seed: u64,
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
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

fn h2d_f32(s: HipStream, dst: &mut DevBuf, src: &[f32]) -> Result<()> {
    if !src.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
        dev_copy_from(dst, raw, Some(s))?;
    }
    Ok(())
}

fn h2d_i32(s: HipStream, dst: &mut DevBuf, src: &[i32]) -> Result<()> {
    if !src.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
        dev_copy_from(dst, raw, Some(s))?;
    }
    Ok(())
}

fn d2h_f32(s: HipStream, src: &DevBuf, dst: &mut [f32]) -> Result<()> {
    unsafe {
        rad_hip::hipStreamSynchronize(s);
    }
    if !dst.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4) };
        dev_copy_to_host(src, raw)?;
    }
    Ok(())
}

fn upload_f32_buf(s: HipStream, v: &[f32]) -> Result<DevBuf> {
    let mut b = dev_alloc((v.len() * 4).max(4))?;
    h2d_f32(s, &mut b, v)?;
    Ok(b)
}

fn build_gpu_linear_from_f32(
    s: HipStream,
    w: &[f32],
    bias: Option<&[f32]>,
    n_out: usize,
    n_in: usize,
    fmt: LinearFormat,
) -> Result<GpuLinear> {
    let (dev_w, actual_fmt) = if fmt == LinearFormat::Q8_0 && n_in % 32 == 0 {
        let nblk = n_in / 32;
        let mut q = vec![0u8; n_out * nblk * 34];
        for r in 0..n_out {
            let row = &w[r * n_in..(r + 1) * n_in];
            for b in 0..nblk {
                let mut blk = [0.0f32; 32];
                blk.copy_from_slice(&row[b * 32..(b + 1) * 32]);
                let dst = &mut q[(r * nblk + b) * 34..(r * nblk + b + 1) * 34];
                quantize_32_to_q8_0(&blk, dst);
            }
        }
        let mut buf = dev_alloc(q.len().max(4))?;
        dev_copy_from(&mut buf, &q, Some(s))?;
        (buf, LinearFormat::Q8_0)
    } else {
        (upload_f32_buf(s, w)?, LinearFormat::F32)
    };
    let dev_b = match bias {
        Some(b) => Some(upload_f32_buf(s, b)?),
        None => None,
    };
    Ok(GpuLinear {
        w: dev_w,
        bias: dev_b,
        fmt: actual_fmt,
        n_out,
        n_in,
        lora: Vec::new(),
    })
}

fn load_bf16_table(src: &WeightSource, name: &str) -> Result<Vec<u16>> {
    let f = src.load_f32(name)?;
    let mut out = Vec::with_capacity(f.len());
    for v in f {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        out.push(((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16);
    }
    Ok(out)
}

fn lookup_bf16_row(table: &[u16], row: usize, dim: usize, dst: &mut [f32]) {
    let base = row * dim;
    for i in 0..dim {
        dst[i] = bf16_to_f32(table[base + i]);
    }
}

fn add_bf16_row(table: &[u16], row: usize, dim: usize, dst: &mut [f32]) {
    let base = row * dim;
    for i in 0..dim {
        dst[i] += bf16_to_f32(table[base + i]);
    }
}

pub fn clean_caption(caption: &str) -> String {
    let mut rewritten = String::with_capacity(caption.len());
    let mut rest = caption;
    while let Some(pos) = rest.find("<|") {
        rewritten.push_str(&rest[..pos]);
        let after = &rest[pos + 2..];
        if let Some(end) = after.find("|>") {
            let inner = after[..end].trim();
            if let Some(ws) = inner.find(|c: char| c.is_whitespace()) {
                let first = &inner[..ws];
                let second = inner[ws..].trim_start();
                if !second.is_empty() {
                    rewritten.push_str(first);
                    rewritten.push_str(" is ");
                    rewritten.push_str(second);
                } else {
                    rewritten.push_str(first);
                }
            } else {
                rewritten.push_str(inner);
            }
            rest = &after[end + 2..];
        } else {
            rewritten.push_str("<|");
            rest = after;
        }
    }
    rewritten.push_str(rest);

    let mut lines_out = Vec::new();
    for raw_line in rewritten.lines() {
        let mut s = raw_line.to_string();
        let trimmed_start = s.trim_start();
        let lead_spaces = s.len() - trimmed_start.len();
        if lead_spaces <= 3 {
            let hashes = trimmed_start.bytes().take_while(|&b| b == b'#').count();
            if (1..=6).contains(&hashes) {
                let rem = &trimmed_start[hashes..];
                if rem.starts_with(' ') || rem.starts_with('\t') {
                    s = rem.trim_start().to_string();
                }
            }
        }
        let ts = s.trim_start();
        if (ts.starts_with("* ") || ts.starts_with("+ ") || ts.starts_with("- ")) && ts.len() >= 2 {
            s = ts[2..].trim_start().to_string();
        }
        while let Some(a) = s.find("**") {
            let tail = &s[a + 2..];
            if let Some(b) = tail.find("**") {
                if b > 0 && !tail[..b].contains('*') {
                    let mut next = String::with_capacity(s.len());
                    next.push_str(&s[..a]);
                    next.push_str(&tail[..b]);
                    next.push_str(&tail[b + 2..]);
                    s = next;
                    continue;
                }
            }
            break;
        }
        let mut no_ital = String::with_capacity(s.len());
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'*' && (i == 0 || bytes[i - 1] != b'*') && (i + 1 < bytes.len() && bytes[i + 1] != b'*') {
                if let Some(rel) = s[i + 1..].find('*') {
                    let end = i + 1 + rel;
                    if rel > 0 && (end + 1 >= bytes.len() || bytes[end + 1] != b'*') {
                        no_ital.push_str(&s[i + 1..end]);
                        i = end + 1;
                        continue;
                    }
                }
            }
            let ch = s[i..].chars().next().unwrap();
            no_ital.push(ch);
            i += ch.len_utf8();
        }
        let trimmed_end = no_ital.trim_end().to_string();
        let t = trimmed_end.trim();
        let is_hr = t.len() >= 3 && (t.chars().all(|c| c == '-') || t.chars().all(|c| c == '*') || t.chars().all(|c| c == '_'));
        if is_hr {
            lines_out.push(String::new());
        } else {
            lines_out.push(trimmed_end);
        }
    }
    let joined = lines_out.join("\n").replace("• ", "").replace("    ", "");
    let mut collapsed = String::with_capacity(joined.len());
    let mut prev_nl = false;
    for ch in joined.chars() {
        if ch == '\n' {
            if !prev_nl {
                collapsed.push('\n');
                prev_nl = true;
            }
        } else {
            collapsed.push(ch);
            prev_nl = false;
        }
    }
    collapsed
}

pub fn normalize_lyrics(lyrics: &str) -> String {
    let mut out_lines = Vec::new();
    for line in lyrics.split('\n') {
        let trimmed = line.trim_start_matches(|c| c == ' ' || c == '\t');
        if trimmed.starts_with('[') {
            let mut pos = 0usize;
            let bytes = trimmed.as_bytes();
            let mut found = false;
            while pos < bytes.len() && bytes[pos] == b'[' {
                if let Some(rel_close) = trimmed[pos + 1..].find(']') {
                    if rel_close == 0 {
                        break;
                    }
                    found = true;
                    pos += 1 + rel_close + 1;
                    while pos < bytes.len() && (bytes[pos] == b' ' || bytes[pos] == b'\t') {
                        pos += 1;
                    }
                } else {
                    break;
                }
            }
            if found {
                out_lines.push(trimmed[..pos].trim().to_string());
                continue;
            }
        }
        out_lines.push(line.to_string());
    }
    let text = out_lines
        .join("\n")
        .replace("] ", "]\n")
        .replace(" [", "\n[")
        .replace(" ^ ", "\n");
    let mut lower_tags = String::with_capacity(text.len());
    let mut in_bracket = false;
    for ch in text.chars() {
        if ch == '[' {
            in_bracket = true;
            lower_tags.push(ch);
        } else if ch == ']' {
            in_bracket = false;
            lower_tags.push(ch);
        } else if in_bracket {
            for lc in ch.to_lowercase() {
                lower_tags.push(lc);
            }
        } else {
            lower_tags.push(ch);
        }
    }
    format!("[start]\n{lower_tags}")
}

pub fn build_prompt_text(prompt: &str, lyrics: &str) -> String {
    format!(
        "<|im_start|><|caption_start|>{}<|caption_end|><|lyrics_start|>{}<|lyrics_end|><|im_end|><|audio_start|>",
        clean_caption(prompt),
        normalize_lyrics(lyrics)
    )
}

fn sample_top_k(logits: &[f32], top_k: usize, rng: &mut SplitMix64) -> usize {
    let n = logits.len();
    let k = top_k.clamp(1, n);
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let fv = if v.is_nan() {
                -1e9
            } else if v.is_infinite() {
                if v.is_sign_positive() { 1e9 } else { f32::NEG_INFINITY }
            } else {
                v
            };
            (i, fv)
        })
        .collect();
    if k < n {
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    let max_v = pairs.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return pairs.first().map(|p| p.0).unwrap_or(0);
    }
    let mut sum = 0.0f64;
    let mut probs = Vec::with_capacity(pairs.len());
    for &(idx, v) in &pairs {
        let p = ((v - max_v) as f64).exp();
        sum += p;
        probs.push((idx, p));
    }
    if sum <= 0.0 || !sum.is_finite() {
        return pairs[0].0;
    }
    let target = rng.next_f64() * sum;
    let mut acc = 0.0f64;
    for &(idx, p) in &probs {
        acc += p;
        if acc >= target {
            return idx;
        }
    }
    probs.last().map(|p| p.0).unwrap_or(0)
}

fn sample_semantic_guided(
    cond: &[f32],
    uncond: &[f32],
    cfg_scale: f32,
    top_k: usize,
    rng: &mut SplitMix64,
) -> usize {
    let n = cond.len();
    let k = top_k.clamp(1, n);
    let mut cond_vals: Vec<f32> = cond
        .iter()
        .map(|&v| if v.is_nan() { -1e9 } else if v.is_infinite() { if v > 0.0 { 1e9 } else { -1e9 } } else { v })
        .collect();
    let mut sorted = cond_vals.clone();
    sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let threshold = sorted[k - 1];
    let mut guided = vec![f32::NEG_INFINITY; n];
    for i in 0..n {
        if cond_vals[i] >= threshold {
            let u = uncond[i];
            let uf = if u.is_nan() { -1e9 } else if u.is_infinite() { if u > 0.0 { 1e9 } else { -1e9 } } else { u };
            guided[i] = uf + (cond_vals[i] - uf) * cfg_scale;
        }
    }
    let _ = &mut cond_vals;
    sample_top_k(&guided, top_k, rng)
}

#[derive(Debug, Deserialize)]
struct Qwen3LmCfg {
    #[serde(default = "d_4096")]
    hidden_size: usize,
    #[serde(default = "d_12288")]
    intermediate_size: usize,
    #[serde(default = "d_36")]
    num_hidden_layers: usize,
    #[serde(default = "d_32")]
    num_attention_heads: usize,
    #[serde(default = "d_8")]
    num_key_value_heads: usize,
    #[serde(default = "d_128")]
    head_dim: usize,
    #[serde(default = "d_1e6")]
    rms_norm_eps: f32,
    #[serde(default = "d_200000")]
    vocab_size: usize,
}

fn d_4096() -> usize { 4096 }
fn d_12288() -> usize { 12288 }
fn d_36() -> usize { 36 }
fn d_32() -> usize { 32 }
fn d_8() -> usize { 8 }
fn d_128() -> usize { 128 }
fn d_1e6() -> f32 { 1e-6 }
fn d_200000() -> usize { 200000 }

struct LmLayer {
    ln1: DevBuf,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    q_norm: DevBuf,
    k_norm: DevBuf,
    wo: GpuLinear,
    ln2: DevBuf,
    w_gate: GpuLinear,
    w_up: GpuLinear,
    w_down: GpuLinear,
}

struct Music3Lm {
    hidden_size: usize,
    inter_size: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    vocab_size: usize,
    embed_bf16: Vec<u16>,
    lm_head_active: GpuLinear,
    layers: Vec<LmLayer>,
    norm: DevBuf,
    use_q8: bool,
}

impl Music3Lm {
    fn load(dir: &Path, s: HipStream, fmt: LinearFormat) -> Result<Self> {
        let cfg: Qwen3LmCfg = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let src = WeightSource::open(dir)?;
        let embed_bf16 = load_bf16_table(&src, "model.embed_tokens.weight")?;

        let head_full = src.load_f32("lm_head.weight")?;
        let active_rows = 1 + SEMANTIC_VOCAB_SIZE;
        let active_rows_pad = (active_rows + 31) & !31;
        let h = cfg.hidden_size;
        let mut head_active = vec![0.0f32; active_rows_pad * h];
        let end_off = (AUDIO_END_TOKEN_ID as usize) * h;
        head_active[..h].copy_from_slice(&head_full[end_off..end_off + h]);
        for i in 0..SEMANTIC_VOCAB_SIZE {
            let src_off = (AUDIO_CODE_OFFSET + i) * h;
            let dst_off = (1 + i) * h;
            head_active[dst_off..dst_off + h].copy_from_slice(&head_full[src_off..src_off + h]);
        }
        drop(head_full);
        let lm_head_active = build_gpu_linear_from_f32(s, &head_active, None, active_rows_pad, h, fmt)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(LmLayer {
                ln1: src.load_f32_dev(&format!("{p}.input_layernorm.weight"))?,
                wq: src.load_linear_gpu(&format!("{p}.self_attn.q_proj.weight"), None, fmt)?,
                wk: src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), None, fmt)?,
                wv: src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), None, fmt)?,
                q_norm: src.load_f32_dev(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: src.load_f32_dev(&format!("{p}.self_attn.k_norm.weight"))?,
                wo: src.load_linear_gpu(&format!("{p}.self_attn.o_proj.weight"), None, fmt)?,
                ln2: src.load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))?,
                w_gate: src.load_linear_gpu(&format!("{p}.mlp.gate_proj.weight"), None, fmt)?,
                w_up: src.load_linear_gpu(&format!("{p}.mlp.up_proj.weight"), None, fmt)?,
                w_down: src.load_linear_gpu(&format!("{p}.mlp.down_proj.weight"), None, fmt)?,
            });
        }
        let norm = src.load_f32_dev("model.norm.weight")?;
        Ok(Self {
            hidden_size: cfg.hidden_size,
            inter_size: cfg.intermediate_size,
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rms_eps: cfg.rms_norm_eps,
            rope_theta: 1_000_000.0,
            vocab_size: cfg.vocab_size,
            embed_bf16,
            lm_head_active,
            layers,
            norm,
            use_q8: fmt == LinearFormat::Q8_0 || fmt == LinearFormat::Q4_0,
        })
    }

    fn alloc_kv(&self, max_ctx: usize) -> Result<LmKvPair> {
        let bytes = max_ctx * self.n_kv_heads * self.head_dim * 2;
        let mut kc0 = Vec::with_capacity(self.layers.len());
        let mut vc0 = Vec::with_capacity(self.layers.len());
        let mut kc1 = Vec::with_capacity(self.layers.len());
        let mut vc1 = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            kc0.push(dev_alloc(bytes)?);
            vc0.push(dev_alloc(bytes)?);
            kc1.push(dev_alloc(bytes)?);
            vc1.push(dev_alloc(bytes)?);
        }
        Ok(LmKvPair { kc0, vc0, kc1, vc1, max_ctx, len: 0 })
    }
}

struct LmKvPair {
    kc0: Vec<DevBuf>,
    vc0: Vec<DevBuf>,
    kc1: Vec<DevBuf>,
    vc1: Vec<DevBuf>,
    max_ctx: usize,
    len: usize,
}

struct LmScratch {
    d_x: DevBuf,
    d_norm: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_attn: DevBuf,
    d_proj: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_mid: DevBuf,
    d_xq: DevBuf,
    d_pos: DevBuf,
    d_logits: DevBuf,
    cap_rows: usize,
}

impl LmScratch {
    fn alloc(lm: &Music3Lm, rows: usize) -> Result<Self> {
        let r = rows.max(2);
        let h = lm.hidden_size;
        let qd = lm.n_heads * lm.head_dim;
        let kvd = lm.n_kv_heads * lm.head_dim;
        let inter = lm.inter_size;
        let max_k = h.max(qd).max(inter);
        let q8_bytes = r * ((max_k + 31) / 32) * 48;
        Ok(Self {
            d_x: dev_alloc(r * h * 4)?,
            d_norm: dev_alloc(r * h * 4)?,
            d_q: dev_alloc(r * qd * 4)?,
            d_k: dev_alloc(r * kvd * 4)?,
            d_v: dev_alloc(r * kvd * 4)?,
            d_attn: dev_alloc(r * qd * 4)?,
            d_proj: dev_alloc(r * h * 4)?,
            d_gate: dev_alloc(r * inter * 4)?,
            d_up: dev_alloc(r * inter * 4)?,
            d_mid: dev_alloc(r * inter * 4)?,
            d_xq: dev_alloc(q8_bytes.max(64))?,
            d_pos: dev_alloc(r * 4)?,
            d_logits: dev_alloc(2 * ((1 + SEMANTIC_VOCAB_SIZE + 31) & !31) * 4)?,
            cap_rows: r,
        })
    }

    fn ensure(&mut self, lm: &Music3Lm, rows: usize) -> Result<()> {
        if rows > self.cap_rows {
            *self = Self::alloc(lm, rows)?;
        }
        Ok(())
    }
}

impl Music3Lm {
    fn prefill_slot(
        &self,
        s: HipStream,
        sc: &mut LmScratch,
        kv: &mut LmKvPair,
        slot: usize,
        token_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let seq = token_ids.len();
        sc.ensure(self, seq)?;
        let h = self.hidden_size;
        let qd = self.n_heads * self.head_dim;
        let mut x_host = vec![0.0f32; seq * h];
        for (t, &tid) in token_ids.iter().enumerate() {
            let idx = (tid as usize).min(self.vocab_size - 1);
            lookup_bf16_row(&self.embed_bf16, idx, h, &mut x_host[t * h..(t + 1) * h]);
        }
        let positions: Vec<i32> = (0..seq as i32).collect();
        h2d_f32(s, &mut sc.d_x, &x_host)?;
        h2d_i32(s, &mut sc.d_pos, &positions)?;
        let need_q8 = if self.use_q8 { 1 } else { 0 };
        let (kcs, vcs) = if slot == 0 { (&kv.kc0, &kv.vc0) } else { (&kv.kc1, &kv.vc1) };

        for (li, layer) in self.layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, layer.ln1.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, seq as i32, self.rms_eps, 0.0);
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, h as i32, seq as i32);
                }
            }
            layer.wq.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_q.ptr as *mut f32, seq)?;
            layer.wk.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_k.ptr as *mut f32, seq)?;
            layer.wv.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_v.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    sc.d_q.ptr as *mut f32,
                    sc.d_k.ptr as *mut f32,
                    sc.d_v.ptr as *const f32,
                    layer.q_norm.ptr as *const f32,
                    layer.k_norm.ptr as *const f32,
                    kcs[li].ptr as *mut u16,
                    vcs[li].ptr as *mut u16,
                    sc.d_pos.ptr as *const i32,
                    sc.d_pos.ptr as *const i32,
                    seq as i32,
                    self.n_heads as i32,
                    self.n_kv_heads as i32,
                    self.head_dim as i32,
                    self.head_dim as i32,
                    kv.max_ctx as i32,
                    self.rope_theta,
                    self.rms_eps,
                    1,
                    0.0,
                    1,
                );
                ops_ext::rad_llm_gqa_prefill(
                    s,
                    sc.d_q.ptr as *const f32,
                    kcs[li].ptr as *const u16,
                    vcs[li].ptr as *const u16,
                    std::ptr::null(),
                    sc.d_attn.ptr as *mut f32,
                    0,
                    seq as i32,
                    self.n_heads as i32,
                    self.n_kv_heads as i32,
                    self.head_dim as i32,
                    kv.max_ctx as i32,
                    0,
                    0.0,
                    0,
                );
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_attn.ptr as *const f32, sc.d_xq.ptr, qd as i32, seq as i32);
                }
            }
            layer.wo.matmul_prequant(s, sc.d_xq.ptr, sc.d_attn.ptr as *const f32, sc.d_proj.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, h as i32, seq as i32);
                ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, layer.ln2.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, seq as i32, self.rms_eps, 0.0);
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, h as i32, seq as i32);
                }
            }
            layer.w_gate.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_gate.ptr as *mut f32, seq)?;
            layer.w_up.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_up.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, sc.d_gate.ptr as *const f32, sc.d_up.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_xq.ptr, self.inter_size as i32, seq as i32, 0, need_q8);
            }
            layer.w_down.matmul_prequant(s, sc.d_xq.ptr, sc.d_mid.ptr as *const f32, sc.d_proj.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, h as i32, seq as i32);
            }
        }
        let last_ptr = unsafe { (sc.d_x.ptr as *const f32).add((seq - 1) * h) };
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, last_ptr, self.norm.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, 1, self.rms_eps, 0.0);
        }
        let mut last = vec![0.0f32; h];
        d2h_f32(s, &sc.d_norm, &mut last)?;
        Ok(last)
    }

    fn decode_pair(
        &self,
        s: HipStream,
        sc: &mut LmScratch,
        kv: &mut LmKvPair,
        x_pair: &[f32],
    ) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let qd = self.n_heads * self.head_dim;
        let kvd = self.n_kv_heads * self.head_dim;
        let pos = kv.len as i32;
        let seq_len = (kv.len + 1) as i32;
        let need_q8 = if self.use_q8 { 1 } else { 0 };
        h2d_f32(s, &mut sc.d_x, x_pair)?;
        h2d_i32(s, &mut sc.d_pos, &[pos, pos])?;

        for (li, layer) in self.layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, layer.ln1.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, 2, self.rms_eps, 0.0);
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, h as i32, 2);
                }
            }
            layer.wq.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_q.ptr as *mut f32, 2)?;
            layer.wk.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_k.ptr as *mut f32, 2)?;
            layer.wv.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_v.ptr as *mut f32, 2)?;
            unsafe {
                let q0 = sc.d_q.ptr as *mut f32;
                let k0 = sc.d_k.ptr as *mut f32;
                let v0 = sc.d_v.ptr as *const f32;
                let a0 = sc.d_attn.ptr as *mut f32;
                let q1 = q0.add(qd);
                let k1 = k0.add(kvd);
                let v1 = v0.add(kvd);
                let a1 = a0.add(qd);
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s, q0, k0, v0, layer.q_norm.ptr as *const f32, layer.k_norm.ptr as *const f32,
                    kv.kc0[li].ptr as *mut u16, kv.vc0[li].ptr as *mut u16,
                    sc.d_pos.ptr as *const i32, sc.d_pos.ptr as *const i32,
                    1, self.n_heads as i32, self.n_kv_heads as i32, self.head_dim as i32, self.head_dim as i32,
                    kv.max_ctx as i32, self.rope_theta, self.rms_eps, 1, 0.0, 1,
                );
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s, q1, k1, v1, layer.q_norm.ptr as *const f32, layer.k_norm.ptr as *const f32,
                    kv.kc1[li].ptr as *mut u16, kv.vc1[li].ptr as *mut u16,
                    sc.d_pos.ptr as *const i32, sc.d_pos.ptr as *const i32,
                    1, self.n_heads as i32, self.n_kv_heads as i32, self.head_dim as i32, self.head_dim as i32,
                    kv.max_ctx as i32, self.rope_theta, self.rms_eps, 1, 0.0, 1,
                );
                ops_ext::rad_llm_gqa_decode(s, q0, kv.kc0[li].ptr as *const u16, kv.vc0[li].ptr as *const u16, a0, seq_len, self.n_heads as i32, self.n_kv_heads as i32, self.head_dim as i32, kv.max_ctx as i32, 0, 0.0);
                ops_ext::rad_llm_gqa_decode(s, q1, kv.kc1[li].ptr as *const u16, kv.vc1[li].ptr as *const u16, a1, seq_len, self.n_heads as i32, self.n_kv_heads as i32, self.head_dim as i32, kv.max_ctx as i32, 0, 0.0);
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_attn.ptr as *const f32, sc.d_xq.ptr, qd as i32, 2);
                }
            }
            layer.wo.matmul_prequant(s, sc.d_xq.ptr, sc.d_attn.ptr as *const f32, sc.d_proj.ptr as *mut f32, 2)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, h as i32, 2);
                ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, layer.ln2.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, 2, self.rms_eps, 0.0);
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, h as i32, 2);
                }
            }
            layer.w_gate.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_gate.ptr as *mut f32, 2)?;
            layer.w_up.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_up.ptr as *mut f32, 2)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, sc.d_gate.ptr as *const f32, sc.d_up.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_xq.ptr, self.inter_size as i32, 2, 0, need_q8);
            }
            layer.w_down.matmul_prequant(s, sc.d_xq.ptr, sc.d_mid.ptr as *const f32, sc.d_proj.ptr as *mut f32, 2)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, h as i32, 2);
            }
        }
        kv.len += 1;
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, self.norm.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, 2, self.rms_eps, 0.0);
        }
        let mut out = vec![0.0f32; 2 * h];
        d2h_f32(s, &sc.d_norm, &mut out)?;
        Ok(out)
    }

    fn compute_active_logits(&self, s: HipStream, sc: &mut LmScratch, last_hidden_pair: &[f32]) -> Result<Vec<f32>> {
        h2d_f32(s, &mut sc.d_norm, last_hidden_pair)?;
        self.lm_head_active.matmul(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, sc.d_logits.ptr as *mut f32, 2)?;
        let stride = self.lm_head_active.n_out;
        let active = 1 + SEMANTIC_VOCAB_SIZE;
        let mut raw = vec![0.0f32; 2 * stride];
        d2h_f32(s, &sc.d_logits, &mut raw)?;
        let mut logits = vec![0.0f32; 2 * active];
        logits[..active].copy_from_slice(&raw[..active]);
        logits[active..2 * active].copy_from_slice(&raw[stride..stride + active]);
        Ok(logits)
    }
}

struct RvqLayer {
    ln1: DevBuf,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    ln2: DevBuf,
    w_gate: GpuLinear,
    w_up: GpuLinear,
    w_down: GpuLinear,
}

struct RvqDepthDecoder {
    hidden_size: usize,
    inter_size: usize,
    n_heads: usize,
    head_dim: usize,
    num_codebooks: usize,
    audio_vocab_size: usize,
    rms_eps: f32,
    audio_embed_bf16: Vec<u16>,
    pos_embed: Vec<f32>,
    projection: GpuLinear,
    layers: Vec<RvqLayer>,
    norm: DevBuf,
    audio_heads: Vec<GpuLinear>,
    use_q8: bool,
}

struct RvqScratch {
    d_in: DevBuf,
    d_x: DevBuf,
    d_norm: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_attn: DevBuf,
    d_proj: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_mid: DevBuf,
    d_xq: DevBuf,
    d_logits: DevBuf,
    q_h: Vec<f32>,
    k_h: Vec<f32>,
    v_h: Vec<f32>,
    a_h: Vec<f32>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}

impl RvqScratch {
    fn alloc(dec: &RvqDepthDecoder) -> Result<Self> {
        let max_r = 4usize;
        let h = dec.hidden_size;
        let inter = dec.inter_size;
        let max_k = h.max(inter);
        let q8_bytes = max_r * ((max_k + 31) / 32) * 48;
        let nl = dec.layers.len();
        Ok(Self {
            d_in: dev_alloc(max_r * h * 4)?,
            d_x: dev_alloc(max_r * h * 4)?,
            d_norm: dev_alloc(max_r * h * 4)?,
            d_q: dev_alloc(max_r * h * 4)?,
            d_k: dev_alloc(max_r * h * 4)?,
            d_v: dev_alloc(max_r * h * 4)?,
            d_attn: dev_alloc(max_r * h * 4)?,
            d_proj: dev_alloc(max_r * h * 4)?,
            d_gate: dev_alloc(max_r * inter * 4)?,
            d_up: dev_alloc(max_r * inter * 4)?,
            d_mid: dev_alloc(max_r * inter * 4)?,
            d_xq: dev_alloc(q8_bytes.max(64))?,
            d_logits: dev_alloc(2 * dec.audio_vocab_size * 4)?,
            q_h: vec![0.0f32; max_r * h],
            k_h: vec![0.0f32; max_r * h],
            v_h: vec![0.0f32; max_r * h],
            a_h: vec![0.0f32; max_r * h],
            k_cache: (0..nl).map(|_| vec![0.0f32; 2 * 16 * h]).collect(),
            v_cache: (0..nl).map(|_| vec![0.0f32; 2 * 16 * h]).collect(),
        })
    }
}

impl RvqDepthDecoder {
    fn load(dir: &Path, fmt: LinearFormat) -> Result<Self> {
        let src = WeightSource::open(dir)?;
        let hidden_size = 4096;
        let inter_size = 6144;
        let n_heads = 16;
        let head_dim = 256;
        let num_layers = 4;
        let num_codebooks = 8;
        let audio_vocab_size = 1024;
        let audio_embed_bf16 = load_bf16_table(&src, "audio_embeddings.weight")?;
        let pos_embed = src.load_f32("pos_embedding.weight")?;
        let projection = src.load_linear_gpu("projection.weight", None, fmt)?;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("layers.{i}");
            layers.push(RvqLayer {
                ln1: src.load_f32_dev(&format!("{p}.input_layernorm.weight"))?,
                wq: src.load_linear_gpu(&format!("{p}.attn.to_q.weight"), None, fmt)?,
                wk: src.load_linear_gpu(&format!("{p}.attn.to_k.weight"), None, fmt)?,
                wv: src.load_linear_gpu(&format!("{p}.attn.to_v.weight"), None, fmt)?,
                wo: src.load_linear_gpu(&format!("{p}.attn.to_out.weight"), None, fmt)?,
                ln2: src.load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))?,
                w_gate: src.load_linear_gpu(&format!("{p}.gate_proj.weight"), None, fmt)?,
                w_up: src.load_linear_gpu(&format!("{p}.up_proj.weight"), None, fmt)?,
                w_down: src.load_linear_gpu(&format!("{p}.down_proj.weight"), None, fmt)?,
            });
        }
        let norm = src.load_f32_dev("norm.weight")?;
        let mut audio_heads = Vec::with_capacity(num_codebooks - 1);
        for i in 0..(num_codebooks - 1) {
            audio_heads.push(src.load_linear_gpu(&format!("audio_heads.{i}.weight"), None, fmt)?);
        }
        Ok(Self {
            hidden_size,
            inter_size,
            n_heads,
            head_dim,
            num_codebooks,
            audio_vocab_size,
            rms_eps: 1e-6,
            audio_embed_bf16,
            pos_embed,
            projection,
            layers,
            norm,
            audio_heads,
            use_q8: fmt == LinearFormat::Q8_0 || fmt == LinearFormat::Q4_0,
        })
    }

    fn project_pair(&self, s: HipStream, sc: &mut RvqScratch, x_pair: &[f32]) -> Result<Vec<f32>> {
        h2d_f32(s, &mut sc.d_in, x_pair)?;
        self.projection.matmul(s, sc.d_in.ptr as *const f32, sc.d_xq.ptr, sc.d_proj.ptr as *mut f32, 2)?;
        let mut y = vec![0.0f32; 2 * self.hidden_size];
        d2h_f32(s, &sc.d_proj, &mut y)?;
        Ok(y)
    }

    fn step_layers(
        &self,
        s: HipStream,
        sc: &mut RvqScratch,
        x_in: &[f32],
        seq_new: usize,
        pos_start: usize,
    ) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let rows = 2 * seq_new;
        let mut x_pos = x_in.to_vec();
        for b in 0..2 {
            for t in 0..seq_new {
                let p = pos_start + t;
                let dst = &mut x_pos[(b * seq_new + t) * h..(b * seq_new + t + 1) * h];
                let pe = &self.pos_embed[p * h..(p + 1) * h];
                for i in 0..h {
                    dst[i] += pe[i];
                }
            }
        }
        h2d_f32(s, &mut sc.d_x, &x_pos)?;
        let need_q8 = if self.use_q8 { 1 } else { 0 };
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let nh = self.n_heads;
        let hd = self.head_dim;

        for (li, layer) in self.layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, layer.ln1.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, rows as i32, self.rms_eps, 0.0);
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, h as i32, rows as i32);
                }
            }
            layer.wq.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_q.ptr as *mut f32, rows)?;
            layer.wk.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_k.ptr as *mut f32, rows)?;
            layer.wv.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_v.ptr as *mut f32, rows)?;
            d2h_f32(s, &sc.d_q, &mut sc.q_h[..rows * h])?;
            d2h_f32(s, &sc.d_k, &mut sc.k_h[..rows * h])?;
            d2h_f32(s, &sc.d_v, &mut sc.v_h[..rows * h])?;

            for b in 0..2 {
                for t in 0..seq_new {
                    let r = b * seq_new + t;
                    let p = pos_start + t;
                    let dst_off = (b * 16 + p) * h;
                    sc.k_cache[li][dst_off..dst_off + h].copy_from_slice(&sc.k_h[r * h..(r + 1) * h]);
                    sc.v_cache[li][dst_off..dst_off + h].copy_from_slice(&sc.v_h[r * h..(r + 1) * h]);
                }
                for t in 0..seq_new {
                    let r = b * seq_new + t;
                    let max_k = pos_start + t + 1;
                    let qr = &sc.q_h[r * h..(r + 1) * h];
                    let ar = &mut sc.a_h[r * h..(r + 1) * h];
                    for head in 0..nh {
                        let qv = &qr[head * hd..(head + 1) * hd];
                        let mut scores = [0.0f32; 16];
                        let mut mx = f32::NEG_INFINITY;
                        for tk in 0..max_k {
                            let koff = (b * 16 + tk) * h + head * hd;
                            let kv = &sc.k_cache[li][koff..koff + hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qv[d] * kv[d];
                            }
                            let sv = dot * scale;
                            scores[tk] = sv;
                            if sv > mx {
                                mx = sv;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for tk in 0..max_k {
                            let e = (scores[tk] - mx).exp();
                            scores[tk] = e;
                            sum_e += e;
                        }
                        let inv = 1.0f32 / sum_e.max(1e-12);
                        let out_h = &mut ar[head * hd..(head + 1) * hd];
                        out_h.fill(0.0);
                        for tk in 0..max_k {
                            let w = scores[tk] * inv;
                            let voff = (b * 16 + tk) * h + head * hd;
                            let vv = &sc.v_cache[li][voff..voff + hd];
                            for d in 0..hd {
                                out_h[d] += w * vv[d];
                            }
                        }
                    }
                }
            }

            h2d_f32(s, &mut sc.d_attn, &sc.a_h[..rows * h])?;
            if self.use_q8 {
                unsafe {
                    ops::rad_quantize_q8_1(s, sc.d_attn.ptr as *const f32, sc.d_xq.ptr, h as i32, rows as i32);
                }
            }
            layer.wo.matmul_prequant(s, sc.d_xq.ptr, sc.d_attn.ptr as *const f32, sc.d_proj.ptr as *mut f32, rows)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, h as i32, rows as i32);
                ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, layer.ln2.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, rows as i32, self.rms_eps, 0.0);
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, h as i32, rows as i32);
                }
            }
            layer.w_gate.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_gate.ptr as *mut f32, rows)?;
            layer.w_up.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_up.ptr as *mut f32, rows)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, sc.d_gate.ptr as *const f32, sc.d_up.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_xq.ptr, self.inter_size as i32, rows as i32, 0, need_q8);
            }
            layer.w_down.matmul_prequant(s, sc.d_xq.ptr, sc.d_mid.ptr as *const f32, sc.d_proj.ptr as *mut f32, rows)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, h as i32, rows as i32);
            }
        }

        unsafe {
            ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, self.norm.ptr as *const f32, sc.d_norm.ptr as *mut f32, h as i32, rows as i32, self.rms_eps, 0.0);
        }
        let mut all_out = vec![0.0f32; rows * h];
        d2h_f32(s, &sc.d_norm, &mut all_out)?;
        let mut last_pair = vec![0.0f32; 2 * h];
        last_pair[..h].copy_from_slice(&all_out[(seq_new - 1) * h..seq_new * h]);
        last_pair[h..2 * h].copy_from_slice(&all_out[(2 * seq_new - 1) * h..2 * seq_new * h]);
        Ok(last_pair)
    }

    fn generate_depth_codes(
        &self,
        s: HipStream,
        sc: &mut RvqScratch,
        lm: &Music3Lm,
        last_hidden_pair: &[f32],
        semantic_code: usize,
        cfg_scale: f32,
        top_k: usize,
        rng: &mut SplitMix64,
    ) -> Result<([usize; 8], Vec<f32>)> {
        let h = self.hidden_size;
        let proj0 = self.project_pair(s, sc, last_hidden_pair)?;
        let mut sem_emb = vec![0.0f32; 2 * h];
        let sem_tok = AUDIO_CODE_OFFSET + semantic_code;
        lookup_bf16_row(&lm.embed_bf16, sem_tok, h, &mut sem_emb[..h]);
        let (left, right) = sem_emb.split_at_mut(h);
        right.copy_from_slice(left);
        let proj1 = self.project_pair(s, sc, &sem_emb)?;

        let mut init_seq = vec![0.0f32; 4 * h];
        init_seq[0..h].copy_from_slice(&proj0[0..h]);
        init_seq[h..2 * h].copy_from_slice(&proj1[0..h]);
        init_seq[2 * h..3 * h].copy_from_slice(&proj0[h..2 * h]);
        init_seq[3 * h..4 * h].copy_from_slice(&proj1[h..2 * h]);

        let mut codes = [0usize; 8];
        codes[0] = semantic_code;
        let mut depth_hiddens = Vec::with_capacity(7 * h);
        let mut logits_host = vec![0.0f32; 2 * self.audio_vocab_size];

        let mut hidden_pair = self.step_layers(s, sc, &init_seq, 2, 0)?;
        for index in 1..self.num_codebooks {
            depth_hiddens.extend_from_slice(&hidden_pair[..h]);
            h2d_f32(s, &mut sc.d_in, &hidden_pair)?;
            self.audio_heads[index - 1].matmul(s, sc.d_in.ptr as *const f32, sc.d_xq.ptr, sc.d_logits.ptr as *mut f32, 2)?;
            d2h_f32(s, &sc.d_logits, &mut logits_host)?;
            let v = self.audio_vocab_size;
            let mut guided = vec![0.0f32; v];
            for i in 0..v {
                let c = logits_host[i];
                let u = logits_host[v + i];
                guided[i] = u + (c - u) * cfg_scale;
            }
            let sampled = sample_top_k(&guided, top_k, rng);
            codes[index] = sampled;
            if index < self.num_codebooks - 1 {
                let emb_id = sampled + (index - 1) * self.audio_vocab_size;
                let mut e_pair = vec![0.0f32; 2 * h];
                lookup_bf16_row(&self.audio_embed_bf16, emb_id, h, &mut e_pair[..h]);
                let (l, r) = e_pair.split_at_mut(h);
                r.copy_from_slice(l);
                let proj_next = self.project_pair(s, sc, &e_pair)?;
                hidden_pair = self.step_layers(s, sc, &proj_next, 1, index + 1)?;
            }
        }
        Ok((codes, depth_hiddens))
    }

    fn embed_audio_frame(&self, lm: &Music3Lm, codes: &[usize; 8]) -> Vec<f32> {
        let h = self.hidden_size;
        let mut row = vec![0.0f32; h];
        lookup_bf16_row(&lm.embed_bf16, AUDIO_CODE_OFFSET + codes[0], h, &mut row);
        for j in 1..self.num_codebooks {
            let emb_id = codes[j] + (j - 1) * self.audio_vocab_size;
            add_bf16_row(&self.audio_embed_bf16, emb_id, h, &mut row);
        }
        let scale = (self.num_codebooks as f32).powf(-0.5);
        for v in &mut row {
            *v *= scale;
        }
        let mut pair = vec![0.0f32; 2 * h];
        pair[..h].copy_from_slice(&row);
        pair[h..].copy_from_slice(&row);
        pair
    }
}

struct ConditionEncoder {
    weights: Vec<f32>,
    layer_scale: f32,
    d_proj_w: DevBuf,
    proj_bias: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

impl ConditionEncoder {
    fn load(dir: &Path, s: HipStream) -> Result<Self> {
        let src = WeightSource::open(dir)?;
        let logits = src.load_f32("layer_weight_logits")?;
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
        let sum: f32 = weights.iter().sum();
        for w in &mut weights {
            *w /= sum;
        }
        let layer_scale = src.load_f32("layer_scale")?[0];
        let pw = src.load_f32("proj.weight")?;
        let proj_bias = src.load_f32("proj.bias")?;
        let out_dim = 2048usize;
        let in_dim = 4096usize;
        let k = 3usize;
        let mut w_nk = vec![0.0f32; out_dim * k * in_dim];
        for o in 0..out_dim {
            for ki in 0..k {
                for ci in 0..in_dim {
                    w_nk[o * (k * in_dim) + ki * in_dim + ci] = pw[(o * in_dim + ci) * k + ki];
                }
            }
        }
        let d_proj_w = upload_f32_buf(s, &w_nk)?;
        Ok(Self { weights, layer_scale, d_proj_w, proj_bias, in_dim, out_dim })
    }

    fn forward(&self, s: HipStream, frames_h: &[f32], n_frames: usize) -> Result<(Vec<f32>, usize)> {
        let h = self.in_dim;
        let mut mixed = vec![0.0f32; n_frames * h];
        for f in 0..n_frames {
            let dst = &mut mixed[f * h..(f + 1) * h];
            let src_base = f * 8 * h;
            for l in 0..8 {
                let w = self.weights[l] * self.layer_scale;
                let part = &frames_h[src_base + l * h..src_base + (l + 1) * h];
                for i in 0..h {
                    dst[i] += part[i] * w;
                }
            }
        }
        let k_col = 3 * h;
        let mut col = vec![0.0f32; n_frames * k_col];
        for t in 0..n_frames {
            for ki in 0..3 {
                let tp = t as isize + ki as isize - 1;
                if tp >= 0 && (tp as usize) < n_frames {
                    let ti = tp as usize;
                    col[t * k_col + ki * h..t * k_col + (ki + 1) * h]
                        .copy_from_slice(&mixed[ti * h..(ti + 1) * h]);
                }
            }
        }
        let mut d_col = dev_alloc(col.len() * 4)?;
        let d_y = dev_alloc(n_frames * self.out_dim * 4)?;
        h2d_f32(s, &mut d_col, &col)?;
        unsafe {
            ops::rad_gemm_f32(s, self.d_proj_w.ptr as *const f32, d_col.ptr as *const f32, d_y.ptr as *mut f32, self.out_dim as i32, k_col as i32, n_frames as i32);
        }
        let mut proj = vec![0.0f32; n_frames * self.out_dim];
        d2h_f32(s, &d_y, &mut proj)?;
        for t in 0..n_frames {
            let row = &mut proj[t * self.out_dim..(t + 1) * self.out_dim];
            for o in 0..self.out_dim {
                row[o] += self.proj_bias[o];
            }
        }
        let out_len = (((n_frames as f64) * 44100.0 / 24000.0 * 960.0 / 512.0).floor() as usize).max(1);
        let mut resized = vec![0.0f32; out_len * self.out_dim];
        for i in 0..out_len {
            let src_i = (((i as f64) * (n_frames as f64) / (out_len as f64)).floor() as usize).min(n_frames - 1);
            resized[i * self.out_dim..(i + 1) * self.out_dim]
                .copy_from_slice(&proj[src_i * self.out_dim..(src_i + 1) * self.out_dim]);
        }
        Ok((resized, out_len))
    }
}

struct FlowBlock {
    norm1_w: DevBuf,
    norm1_b: DevBuf,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    norm2_w: DevBuf,
    norm2_b: DevBuf,
    ff_in: GpuLinear,
    ff_out: GpuLinear,
}

struct FlowTransformer {
    in_channels: usize,
    cond_dim: usize,
    concat_dim: usize,
    inner_dim: usize,
    ff_inner_dim: usize,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    fourier_w: Vec<f32>,
    t_lin1_w: Vec<f32>,
    t_lin1_b: Vec<f32>,
    t_lin2_w: Vec<f32>,
    t_lin2_b: Vec<f32>,
    preprocess_conv: GpuLinear,
    proj_in: GpuLinear,
    blocks: Vec<FlowBlock>,
    proj_out: GpuLinear,
    postprocess_conv: GpuLinear,
    use_q8: bool,
}

struct FlowScratch {
    d_concat: DevBuf,
    d_pre: DevBuf,
    d_x: DevBuf,
    d_norm: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_attn: DevBuf,
    d_proj: DevBuf,
    d_ff: DevBuf,
    d_mid: DevBuf,
    d_xq: DevBuf,
    d_out: DevBuf,
    d_post: DevBuf,
    d_pos: DevBuf,
    d_dummy_kv: DevBuf,
    cap_seq: usize,
}

impl FlowScratch {
    fn alloc(ft: &FlowTransformer, max_seq: usize) -> Result<Self> {
        let s = max_seq.max(16);
        let sp1 = s + 1;
        let max_k = ft.concat_dim.max(ft.inner_dim).max(ft.ff_inner_dim);
        let q8_bytes = sp1 * ((max_k + 31) / 32) * 48;
        Ok(Self {
            d_concat: dev_alloc(s * ft.concat_dim * 4)?,
            d_pre: dev_alloc(s * ft.concat_dim * 4)?,
            d_x: dev_alloc(sp1 * ft.inner_dim * 4)?,
            d_norm: dev_alloc(sp1 * ft.inner_dim * 4)?,
            d_q: dev_alloc(sp1 * ft.inner_dim * 4)?,
            d_k: dev_alloc(sp1 * ft.inner_dim * 4)?,
            d_v: dev_alloc(sp1 * ft.inner_dim * 4)?,
            d_attn: dev_alloc(sp1 * ft.inner_dim * 4)?,
            d_proj: dev_alloc(sp1 * ft.inner_dim * 4)?,
            d_ff: dev_alloc(sp1 * ft.ff_inner_dim * 2 * 4)?,
            d_mid: dev_alloc(sp1 * ft.ff_inner_dim * 4)?,
            d_xq: dev_alloc(q8_bytes.max(64))?,
            d_out: dev_alloc(s * ft.in_channels * 4)?,
            d_post: dev_alloc(s * ft.in_channels * 4)?,
            d_pos: dev_alloc(sp1 * 4)?,
            d_dummy_kv: dev_alloc(64)?,
            cap_seq: s,
        })
    }

    fn ensure(&mut self, ft: &FlowTransformer, seq: usize) -> Result<()> {
        if seq > self.cap_seq {
            *self = Self::alloc(ft, seq)?;
        }
        Ok(())
    }
}

impl FlowTransformer {
    fn load(dir: &Path, s: HipStream, fmt: LinearFormat) -> Result<Self> {
        let src = WeightSource::open(dir)?;
        let in_channels = 128usize;
        let cond_dim = 2048usize;
        let concat_dim = 2 * in_channels + cond_dim;
        let inner_dim = 2048usize;
        let ff_inner_dim = 8192usize;
        let n_heads = 32usize;
        let head_dim = 64usize;
        let rotary_dim = 32usize;
        let num_layers = 36usize;

        let fourier_w = src.load_f32("time_proj.weight")?;
        let t_lin1_w = src.load_f32("time_embed.linear_1.weight")?;
        let t_lin1_b = src.load_f32("time_embed.linear_1.bias")?;
        let t_lin2_w = src.load_f32("time_embed.linear_2.weight")?;
        let t_lin2_b = src.load_f32("time_embed.linear_2.bias")?;

        let pre_w = src.load_f32("preprocess_conv.weight")?;
        let preprocess_conv = build_gpu_linear_from_f32(s, &pre_w, None, concat_dim, concat_dim, fmt)?;
        let proj_in = src.load_linear_gpu("proj_in.weight", None, fmt)?;
        let proj_out = src.load_linear_gpu("proj_out.weight", None, fmt)?;
        let post_w = src.load_f32("postprocess_conv.weight")?;
        let postprocess_conv = build_gpu_linear_from_f32(s, &post_w, None, in_channels, in_channels, LinearFormat::F32)?;

        let mut blocks = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("transformer_blocks.{i}");
            let ff_w_raw = src.load_f32(&format!("{p}.ff_in.weight"))?;
            let ff_b_raw = src.load_f32(&format!("{p}.ff_in.bias"))?;
            let half_w = ff_inner_dim * inner_dim;
            let mut ff_w_swap = vec![0.0f32; 2 * half_w];
            ff_w_swap[..half_w].copy_from_slice(&ff_w_raw[half_w..]);
            ff_w_swap[half_w..].copy_from_slice(&ff_w_raw[..half_w]);
            let mut ff_b_swap = vec![0.0f32; 2 * ff_inner_dim];
            ff_b_swap[..ff_inner_dim].copy_from_slice(&ff_b_raw[ff_inner_dim..]);
            ff_b_swap[ff_inner_dim..].copy_from_slice(&ff_b_raw[..ff_inner_dim]);
            let ff_in = build_gpu_linear_from_f32(s, &ff_w_swap, Some(&ff_b_swap), 2 * ff_inner_dim, inner_dim, fmt)?;

            blocks.push(FlowBlock {
                norm1_w: src.load_f32_dev(&format!("{p}.norm1.weight"))?,
                norm1_b: src.load_f32_dev(&format!("{p}.norm1.bias"))?,
                wq: src.load_linear_gpu(&format!("{p}.attn.to_q.weight"), None, fmt)?,
                wk: src.load_linear_gpu(&format!("{p}.attn.to_k.weight"), None, fmt)?,
                wv: src.load_linear_gpu(&format!("{p}.attn.to_v.weight"), None, fmt)?,
                wo: src.load_linear_gpu(&format!("{p}.attn.to_out.0.weight"), None, fmt)?,
                norm2_w: src.load_f32_dev(&format!("{p}.norm2.weight"))?,
                norm2_b: src.load_f32_dev(&format!("{p}.norm2.bias"))?,
                ff_in,
                ff_out: src.load_linear_gpu(&format!("{p}.ff_out.weight"), Some(&format!("{p}.ff_out.bias")), fmt)?,
            });
        }
        Ok(Self {
            in_channels,
            cond_dim,
            concat_dim,
            inner_dim,
            ff_inner_dim,
            n_heads,
            head_dim,
            rotary_dim,
            fourier_w,
            t_lin1_w,
            t_lin1_b,
            t_lin2_w,
            t_lin2_b,
            preprocess_conv,
            proj_in,
            blocks,
            proj_out,
            postprocess_conv,
            use_q8: fmt == LinearFormat::Q8_0 || fmt == LinearFormat::Q4_0,
        })
    }

    fn time_embedding(&self, t: f32) -> Vec<f32> {
        let half = self.fourier_w.len();
        let mut f = vec![0.0f32; 2 * half];
        for i in 0..half {
            let ang = std::f32::consts::TAU * t * self.fourier_w[i];
            f[i] = ang.cos();
            f[half + i] = ang.sin();
        }
        let d = self.inner_dim;
        let in_d = 2 * half;
        let mut h1 = vec![0.0f32; d];
        for o in 0..d {
            let mut acc = self.t_lin1_b[o];
            let row = &self.t_lin1_w[o * in_d..(o + 1) * in_d];
            for i in 0..in_d {
                acc += row[i] * f[i];
            }
            h1[o] = acc / (1.0 + (-acc).exp());
        }
        let mut h2 = vec![0.0f32; d];
        for o in 0..d {
            let mut acc = self.t_lin2_b[o];
            let row = &self.t_lin2_w[o * d..(o + 1) * d];
            for i in 0..d {
                acc += row[i] * h1[i];
            }
            h2[o] = acc;
        }
        h2
    }

    fn forward(
        &self,
        s: HipStream,
        sc: &mut FlowScratch,
        latents: &[f32],
        seq_len: usize,
        timestep: f32,
        cond_opt: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        sc.ensure(self, seq_len)?;
        let cdim = self.concat_dim;
        let ic = self.in_channels;
        let cd = self.cond_dim;
        let mut concat = vec![0.0f32; seq_len * cdim];
        for t in 0..seq_len {
            let dst = &mut concat[t * cdim..(t + 1) * cdim];
            dst[..ic].copy_from_slice(&latents[t * ic..(t + 1) * ic]);
            if let Some(cond) = cond_opt {
                dst[2 * ic..2 * ic + cd].copy_from_slice(&cond[t * cd..(t + 1) * cd]);
            }
        }
        h2d_f32(s, &mut sc.d_concat, &concat)?;
        self.preprocess_conv.matmul(s, sc.d_concat.ptr as *const f32, sc.d_xq.ptr, sc.d_pre.ptr as *mut f32, seq_len)?;
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, sc.d_concat.ptr as *mut f32, sc.d_pre.ptr as *const f32, cdim as i32, seq_len as i32);
        }
        let t_emb = self.time_embedding(timestep);
        let d = self.inner_dim;
        let sp1 = seq_len + 1;
        h2d_f32(s, &mut sc.d_x, &t_emb)?;
        let x_body_ptr = unsafe { (sc.d_x.ptr as *mut f32).add(d) };
        self.proj_in.matmul(s, sc.d_concat.ptr as *const f32, sc.d_xq.ptr, x_body_ptr, seq_len)?;

        let positions: Vec<i32> = (0..sp1 as i32).collect();
        h2d_i32(s, &mut sc.d_pos, &positions)?;
        let need_q8 = if self.use_q8 { 1 } else { 0 };

        for blk in &self.blocks {
            unsafe {
                ops::rad_layernorm_f32(s, sc.d_x.ptr as *const f32, blk.norm1_w.ptr as *const f32, blk.norm1_b.ptr as *const f32, sc.d_norm.ptr as *mut f32, d as i32, sp1 as i32, 1e-5);
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, d as i32, sp1 as i32);
                }
            }
            blk.wq.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_q.ptr as *mut f32, sp1)?;
            blk.wk.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_k.ptr as *mut f32, sp1)?;
            blk.wv.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_v.ptr as *mut f32, sp1)?;
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    sc.d_q.ptr as *mut f32,
                    sc.d_k.ptr as *mut f32,
                    sc.d_v.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    sc.d_dummy_kv.ptr as *mut u16,
                    sc.d_dummy_kv.ptr as *mut u16,
                    sc.d_pos.ptr as *const i32,
                    sc.d_pos.ptr as *const i32,
                    sp1 as i32,
                    self.n_heads as i32,
                    self.n_heads as i32,
                    self.head_dim as i32,
                    self.rotary_dim as i32,
                    sp1 as i32,
                    10_000.0,
                    1e-6,
                    1,
                    0.0,
                    0,
                );
                ops_ext::rad_flux_bidir_attn(
                    s,
                    sc.d_q.ptr as *const f32,
                    sc.d_k.ptr as *const f32,
                    sc.d_v.ptr as *const f32,
                    sc.d_attn.ptr as *mut f32,
                    sp1 as i32,
                    self.n_heads as i32,
                    self.head_dim as i32,
                );
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_attn.ptr as *const f32, sc.d_xq.ptr, d as i32, sp1 as i32);
                }
            }
            blk.wo.matmul_prequant(s, sc.d_xq.ptr, sc.d_attn.ptr as *const f32, sc.d_proj.ptr as *mut f32, sp1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, d as i32, sp1 as i32);
                ops::rad_layernorm_f32(s, sc.d_x.ptr as *const f32, blk.norm2_w.ptr as *const f32, blk.norm2_b.ptr as *const f32, sc.d_norm.ptr as *mut f32, d as i32, sp1 as i32, 1e-5);
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, d as i32, sp1 as i32);
                }
            }
            blk.ff_in.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_ff.ptr as *mut f32, sp1)?;
            unsafe {
                ops_ext::rad_flux_swiglu_split(s, sc.d_ff.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_xq.ptr, self.ff_inner_dim as i32, sp1 as i32, need_q8);
            }
            blk.ff_out.matmul_prequant(s, sc.d_xq.ptr, sc.d_mid.ptr as *const f32, sc.d_proj.ptr as *mut f32, sp1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, d as i32, sp1 as i32);
            }
        }

        let body_in_ptr = unsafe { (sc.d_x.ptr as *const f32).add(d) };
        self.proj_out.matmul(s, body_in_ptr, sc.d_xq.ptr, sc.d_out.ptr as *mut f32, seq_len)?;
        self.postprocess_conv.matmul(s, sc.d_out.ptr as *const f32, sc.d_xq.ptr, sc.d_post.ptr as *mut f32, seq_len)?;
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, sc.d_out.ptr as *mut f32, sc.d_post.ptr as *const f32, ic as i32, seq_len as i32);
        }
        let mut vel = vec![0.0f32; seq_len * ic];
        d2h_f32(s, &sc.d_out, &mut vel)?;
        Ok(vel)
    }
}

fn fold_wn(g: &[f32], v: &[f32], dim0: usize) -> Vec<f32> {
    let inner = v.len() / dim0.max(1);
    let mut w = vec![0.0f32; v.len()];
    for o in 0..dim0 {
        let row = &v[o * inner..(o + 1) * inner];
        let mut sq = 0.0f64;
        for &x in row {
            sq += (x as f64) * (x as f64);
        }
        let scale = g[o] / (sq.sqrt() as f32).max(1e-12);
        let dst = &mut w[o * inner..(o + 1) * inner];
        for i in 0..inner {
            dst[i] = row[i] * scale;
        }
    }
    w
}

fn n_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get().clamp(1, 16)).unwrap_or(4)
}

struct VocScratch {
    d_x: Option<DevBuf>,
    d_y: Option<DevBuf>,
}

impl VocScratch {
    fn new() -> Self {
        Self { d_x: None, d_y: None }
    }

    fn gemm(&mut self, s: HipStream, d_w: &DevBuf, x_bk: &[f32], n: usize, k: usize, b: usize) -> Result<Vec<f32>> {
        if b == 0 {
            return Ok(Vec::new());
        }
        let xb = x_bk.len() * 4;
        let yb = b * n * 4;
        if self.d_x.as_ref().map(|d| d.len < xb).unwrap_or(true) {
            self.d_x = Some(dev_alloc(xb.max(4))?);
        }
        if self.d_y.as_ref().map(|d| d.len < yb).unwrap_or(true) {
            self.d_y = Some(dev_alloc(yb.max(4))?);
        }
        let dx = self.d_x.as_mut().unwrap();
        h2d_f32(s, dx, x_bk)?;
        let dy = self.d_y.as_mut().unwrap();
        unsafe {
            ops::rad_gemm_f32(s, d_w.ptr as *const f32, dx.ptr as *const f32, dy.ptr as *mut f32, n as i32, k as i32, b as i32);
        }
        let mut y = vec![0.0f32; b * n];
        d2h_f32(s, dy, &mut y)?;
        Ok(y)
    }
}

struct SymConv1d {
    c_in: usize,
    c_out: usize,
    k: usize,
    dilation: usize,
    pad: usize,
    d_w: DevBuf,
    w_cpu: Vec<f32>,
    bias: Vec<f32>,
}

impl SymConv1d {
    fn load(src: &WeightSource, s: HipStream, prefix: &str, c_in: usize, c_out: usize, k: usize, dilation: usize, pad: usize, wn: bool) -> Result<Self> {
        let w = if wn {
            let g = src.load_f32(&format!("{prefix}.weight_g"))?;
            let v = src.load_f32(&format!("{prefix}.weight_v"))?;
            fold_wn(&g, &v, c_out)
        } else {
            src.load_f32(&format!("{prefix}.weight"))?
        };
        let bias = src.load_f32(&format!("{prefix}.bias"))?;
        let mut w_nk = vec![0.0f32; c_out * k * c_in];
        for o in 0..c_out {
            for ki in 0..k {
                for ci in 0..c_in {
                    w_nk[o * (k * c_in) + ki * c_in + ci] = w[(o * c_in + ci) * k + ki];
                }
            }
        }
        let d_w = upload_f32_buf(s, &w_nk)?;
        let w_cpu = if c_out == 1 { w_nk } else { Vec::new() };
        Ok(Self { c_in, c_out, k, dilation, pad, d_w, w_cpu, bias })
    }

    fn forward_tc(&self, x_tc: &[f32], t_len: usize, s: HipStream, sc: &mut VocScratch) -> Result<Vec<f32>> {
        if self.c_out == 1 {
            let c_in = self.c_in;
            let k = self.k;
            let dil = self.dilation;
            let pad = self.pad as isize;
            let w_nk = &self.w_cpu;
            let b0 = self.bias[0];
            let mut y = vec![0.0f32; t_len];
            let nt = n_threads();
            let rows_per = (t_len + nt - 1) / nt;
            std::thread::scope(|scp| {
                for (bi, chunk) in y.chunks_mut(rows_per).enumerate() {
                    let t0 = bi * rows_per;
                    scp.spawn(move || {
                        for (r, out_v) in chunk.iter_mut().enumerate() {
                            let t = t0 + r;
                            let mut acc = b0;
                            for ki in 0..k {
                                let ti = (t as isize) + (ki * dil) as isize - pad;
                                if ti >= 0 && (ti as usize) < t_len {
                                    let xr = &x_tc[(ti as usize) * c_in..(ti as usize + 1) * c_in];
                                    let wr = &w_nk[ki * c_in..(ki + 1) * c_in];
                                    for ci in 0..c_in {
                                        acc += xr[ci] * wr[ci];
                                    }
                                }
                            }
                            *out_v = acc;
                        }
                    });
                }
            });
            return Ok(y);
        }
        let mut y = if self.k == 1 && self.pad == 0 {
            sc.gemm(s, &self.d_w, x_tc, self.c_out, self.c_in, t_len)?
        } else {
            let k_col = self.k * self.c_in;
            let mut col = vec![0.0f32; t_len * k_col];
            let nt = n_threads();
            let c_in = self.c_in;
            let k = self.k;
            let dil = self.dilation;
            let pad = self.pad as isize;
            if nt <= 1 || t_len * k_col < 65536 {
                for t in 0..t_len {
                    for ki in 0..k {
                        let ti = (t as isize) + (ki * dil) as isize - pad;
                        if ti >= 0 && (ti as usize) < t_len {
                            let ti = ti as usize;
                            col[t * k_col + ki * c_in..t * k_col + (ki + 1) * c_in]
                                .copy_from_slice(&x_tc[ti * c_in..(ti + 1) * c_in]);
                        }
                    }
                }
            } else {
                let rows_per = (t_len + nt - 1) / nt;
                std::thread::scope(|scp| {
                    for (bi, chunk) in col.chunks_mut(rows_per * k_col).enumerate() {
                        let t0 = bi * rows_per;
                        scp.spawn(move || {
                            let nr = chunk.len() / k_col;
                            for r in 0..nr {
                                let t = t0 + r;
                                for ki in 0..k {
                                    let ti = (t as isize) + (ki * dil) as isize - pad;
                                    if ti >= 0 && (ti as usize) < t_len {
                                        let ti = ti as usize;
                                        chunk[r * k_col + ki * c_in..r * k_col + (ki + 1) * c_in]
                                            .copy_from_slice(&x_tc[ti * c_in..(ti + 1) * c_in]);
                                    }
                                }
                            }
                        });
                    }
                });
            }
            sc.gemm(s, &self.d_w, &col, self.c_out, k_col, t_len)?
        };
        let co = self.c_out;
        let bias = &self.bias;
        for t in 0..t_len {
            let row = &mut y[t * co..(t + 1) * co];
            for o in 0..co {
                row[o] += bias[o];
            }
        }
        Ok(y)
    }
}

struct SymConvT1d {
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    d_w: DevBuf,
    bias: Vec<f32>,
}

impl SymConvT1d {
    fn load(src: &WeightSource, s: HipStream, prefix: &str, c_in: usize, c_out: usize, k: usize, stride: usize, pad: usize) -> Result<Self> {
        let g = src.load_f32(&format!("{prefix}.weight_g"))?;
        let v = src.load_f32(&format!("{prefix}.weight_v"))?;
        let bias = src.load_f32(&format!("{prefix}.bias"))?;
        let w = fold_wn(&g, &v, c_in);
        let n_out = k * c_out;
        let mut w_nk = vec![0.0f32; n_out * c_in];
        for ci in 0..c_in {
            for co in 0..c_out {
                for ki in 0..k {
                    w_nk[(ki * c_out + co) * c_in + ci] = w[(ci * c_out + co) * k + ki];
                }
            }
        }
        let d_w = upload_f32_buf(s, &w_nk)?;
        Ok(Self { c_in, c_out, k, stride, pad, d_w, bias })
    }

    fn forward_tc(&self, x_tc: &[f32], t_in: usize, s: HipStream, sc: &mut VocScratch) -> Result<(Vec<f32>, usize)> {
        let n_col = self.k * self.c_out;
        let cols = sc.gemm(s, &self.d_w, x_tc, n_col, self.c_in, t_in)?;
        let full_t = (t_in - 1) * self.stride + self.k;
        let t_out = full_t.saturating_sub(2 * self.pad);
        let mut y = vec![0.0f32; t_out * self.c_out];
        let co = self.c_out;
        let stride = self.stride;
        let k = self.k;
        let pad = self.pad;
        let bias = &self.bias;
        let nt = n_threads();
        if nt <= 1 || t_out * co < 65536 {
            for to in 0..t_out {
                let raw_to = to + pad;
                let dst = &mut y[to * co..(to + 1) * co];
                dst.copy_from_slice(bias);
                let ti_start = (raw_to + 1).saturating_sub(k).div_ceil(stride);
                let ti_end = (raw_to / stride + 1).min(t_in);
                for ti in ti_start..ti_end {
                    let ki = raw_to - ti * stride;
                    let src_s = &cols[ti * n_col + ki * co..ti * n_col + (ki + 1) * co];
                    for c in 0..co {
                        dst[c] += src_s[c];
                    }
                }
            }
        } else {
            let rows_per = (t_out + nt - 1) / nt;
            std::thread::scope(|scp| {
                for (bi, chunk) in y.chunks_mut(rows_per * co).enumerate() {
                    let to0 = bi * rows_per;
                    let cols_ref = &cols;
                    scp.spawn(move || {
                        let nr = chunk.len() / co;
                        for r in 0..nr {
                            let to = to0 + r;
                            let raw_to = to + pad;
                            let dst = &mut chunk[r * co..(r + 1) * co];
                            dst.copy_from_slice(bias);
                            let ti_start = (raw_to + 1).saturating_sub(k).div_ceil(stride);
                            let ti_end = (raw_to / stride + 1).min(t_in);
                            for ti in ti_start..ti_end {
                                let ki = raw_to - ti * stride;
                                let src_s = &cols_ref[ti * n_col + ki * co..ti * n_col + (ki + 1) * co];
                                for c in 0..co {
                                    dst[c] += src_s[c];
                                }
                            }
                        }
                    });
                }
            });
        }
        Ok((y, t_out))
    }
}

fn apply_snake1d(x_tc: &mut [f32], t: usize, c: usize, alpha: &[f32]) {
    let nt = n_threads();
    if nt <= 1 || t * c < 65536 {
        for ti in 0..t {
            let row = &mut x_tc[ti * c..(ti + 1) * c];
            for ci in 0..c {
                let a = alpha[ci];
                let sn = (a * row[ci]).sin();
                row[ci] += (sn * sn) / (a + 1e-9);
            }
        }
    } else {
        let rows_per = (t + nt - 1) / nt;
        std::thread::scope(|scp| {
            for chunk in x_tc.chunks_mut(rows_per * c) {
                scp.spawn(move || {
                    let nr = chunk.len() / c;
                    for r in 0..nr {
                        let row = &mut chunk[r * c..(r + 1) * c];
                        for ci in 0..c {
                            let a = alpha[ci];
                            let sn = (a * row[ci]).sin();
                            row[ci] += (sn * sn) / (a + 1e-9);
                        }
                    }
                });
            }
        });
    }
}

struct VocResUnit {
    a1: Vec<f32>,
    c1: SymConv1d,
    a2: Vec<f32>,
    c2: SymConv1d,
    dim: usize,
}

impl VocResUnit {
    fn load(src: &WeightSource, s: HipStream, prefix: &str, dim: usize, dilation: usize) -> Result<Self> {
        let pad = 3 * dilation;
        Ok(Self {
            a1: src.load_f32(&format!("{prefix}.snake1.alpha"))?,
            c1: SymConv1d::load(src, s, &format!("{prefix}.conv1"), dim, dim, 7, dilation, pad, true)?,
            a2: src.load_f32(&format!("{prefix}.snake2.alpha"))?,
            c2: SymConv1d::load(src, s, &format!("{prefix}.conv2"), dim, dim, 1, 1, 0, true)?,
            dim,
        })
    }

    fn forward_tc(&self, x_tc: &mut [f32], t: usize, s: HipStream, sc: &mut VocScratch) -> Result<()> {
        let mut h = x_tc.to_vec();
        apply_snake1d(&mut h, t, self.dim, &self.a1);
        let mut h = self.c1.forward_tc(&h, t, s, sc)?;
        apply_snake1d(&mut h, t, self.dim, &self.a2);
        let r = self.c2.forward_tc(&h, t, s, sc)?;
        for i in 0..x_tc.len() {
            x_tc[i] += r[i];
        }
        Ok(())
    }
}

struct VocBlock {
    a1: Vec<f32>,
    in_dim: usize,
    conv_t: SymConvT1d,
    r1: VocResUnit,
    r2: VocResUnit,
    r3: VocResUnit,
}

struct Music3Vocoder {
    dec_in_proj: SymConv1d,
    conv_in: SymConv1d,
    blocks: Vec<VocBlock>,
    snake_out: Vec<f32>,
    conv_out: SymConv1d,
    hop_length: usize,
}

impl Music3Vocoder {
    fn load(dir: &Path, s: HipStream) -> Result<Self> {
        let src = WeightSource::open(dir)?;
        let dec_in_proj = SymConv1d::load(&src, s, "dec_in_proj", 64, 1024, 1, 1, 0, false)?;
        let conv_in = SymConv1d::load(&src, s, "conv_in", 1024, 1536, 7, 1, 3, true)?;
        let ratios = [8usize, 8, 4, 2];
        let mut blocks = Vec::with_capacity(4);
        let mut cur_dim = 1536usize;
        for (i, &stride) in ratios.iter().enumerate() {
            let out_dim = cur_dim / 2;
            let p = format!("blocks.{i}");
            blocks.push(VocBlock {
                a1: src.load_f32(&format!("{p}.snake1.alpha"))?,
                in_dim: cur_dim,
                conv_t: SymConvT1d::load(&src, s, &format!("{p}.conv_t1"), cur_dim, out_dim, 2 * stride, stride, (stride + 1) / 2)?,
                r1: VocResUnit::load(&src, s, &format!("{p}.res_unit1"), out_dim, 1)?,
                r2: VocResUnit::load(&src, s, &format!("{p}.res_unit2"), out_dim, 3)?,
                r3: VocResUnit::load(&src, s, &format!("{p}.res_unit3"), out_dim, 9)?,
            });
            cur_dim = out_dim;
        }
        let snake_out = src.load_f32("snake_out.alpha")?;
        let conv_out = SymConv1d::load(&src, s, "conv_out", cur_dim, 1, 7, 1, 3, true)?;
        Ok(Self {
            dec_in_proj,
            conv_in,
            blocks,
            snake_out,
            conv_out,
            hop_length: 512,
        })
    }

    fn decode_channel(&self, s: HipStream, sc: &mut VocScratch, lat_64: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let h = self.dec_in_proj.forward_tc(lat_64, seq_len, s, sc)?;
        let mut x = self.conv_in.forward_tc(&h, seq_len, s, sc)?;
        let mut t = seq_len;
        for blk in &self.blocks {
            apply_snake1d(&mut x, t, blk.in_dim, &blk.a1);
            let (mut y, t_next) = blk.conv_t.forward_tc(&x, t, s, sc)?;
            t = t_next;
            blk.r1.forward_tc(&mut y, t, s, sc)?;
            blk.r2.forward_tc(&mut y, t, s, sc)?;
            blk.r3.forward_tc(&mut y, t, s, sc)?;
            x = y;
        }
        apply_snake1d(&mut x, t, 96, &self.snake_out);
        let mut wav = self.conv_out.forward_tc(&x, t, s, sc)?;
        for v in &mut wav {
            *v = v.tanh();
        }
        Ok(wav)
    }

    fn decode_stereo_chunk(&self, s: HipStream, sc: &mut VocScratch, lat_128: &[f32], seq_len: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut l_in = vec![0.0f32; seq_len * 64];
        let mut r_in = vec![0.0f32; seq_len * 64];
        for t in 0..seq_len {
            l_in[t * 64..(t + 1) * 64].copy_from_slice(&lat_128[t * 128..t * 128 + 64]);
            r_in[t * 64..(t + 1) * 64].copy_from_slice(&lat_128[t * 128 + 64..(t + 1) * 128]);
        }
        let left = self.decode_channel(s, sc, &l_in, seq_len)?;
        let right = self.decode_channel(s, sc, &r_in, seq_len)?;
        Ok((left, right))
    }
}

pub struct MiniMaxMusic3Engine {
    pub cfg: AudioConfig,
    stream: HipStream,
    tokenizer: Tokenizer,
    lm: Music3Lm,
    rvq: RvqDepthDecoder,
    cond_enc: ConditionEncoder,
    flow: FlowTransformer,
    vocoder: Music3Vocoder,
}

impl MiniMaxMusic3Engine {
    pub fn load(base: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let t0 = Instant::now();
        let force_bf16 = std::env::var("RAD_MUSIC3_BF16").map(|v| v != "0").unwrap_or(false);
        let force_q4 = std::env::var("RAD_MUSIC3_Q4").map(|v| v != "0").unwrap_or(false);
        let fmt = if force_bf16 {
            LinearFormat::Bf16
        } else if force_q4 {
            LinearFormat::Q4_0
        } else {
            LinearFormat::Q8_0
        };
        let tok_path = base.join("tokenizer").join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("load music3 tokenizer {}: {e}", tok_path.display()))?;
        let lm = Music3Lm::load(&base.join("language_model"), stream, fmt)?;
        let rvq = RvqDepthDecoder::load(&base.join("rvq_depth_decoder"), fmt)?;
        let cond_enc = ConditionEncoder::load(&base.join("condition_encoder"), stream)?;
        let flow = FlowTransformer::load(&base.join("transformer"), stream, fmt)?;
        let vocoder = Music3Vocoder::load(&base.join("vocoder"), stream)?;
        cfg.sample_rate = 44100;
        cfg.channels = 2;
        cfg.frame_rate = 25.0;
        cfg.default_steps = 30;
        cfg.default_guidance = 1.7;
        eprintln!(
            "minimax-music3 loaded in {:.2}s (fmt={:?}, sr=44100Hz stereo)",
            t0.elapsed().as_secs_f64(),
            fmt
        );
        Ok(Self { cfg, stream, tokenizer, lm, rvq, cond_enc, flow, vocoder })
    }

    pub fn generate(&self, params: &MiniMaxMusic3Params<'_>) -> Result<(Vec<f32>, usize)> {
        let t_all = Instant::now();
        let lyrics_raw = params
            .lyrics
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("[Instrumental]");
        let prompt_text = build_prompt_text(params.prompt, lyrics_raw);
        let enc = self
            .tokenizer
            .encode(prompt_text.as_str(), false)
            .map_err(|e| anyhow!("music3 tokenize failed: {e}"))?;
        let cond_ids: Vec<u32> = enc.get_ids().to_vec();
        if cond_ids.len() < 3 {
            anyhow::bail!("assembled music3 prompt has < 3 tokens");
        }
        if cond_ids.len() > MAX_PROMPT_TOKENS {
            anyhow::bail!("assembled music3 prompt exceeds {} tokens", MAX_PROMPT_TOKENS);
        }
        let mut uncond_ids = cond_ids.clone();
        let u_end = uncond_ids.len() - 2;
        for tok in &mut uncond_ids[1..u_end] {
            *tok = AUDIO_CFG_TOKEN_ID;
        }

        let dur_s = params.duration_seconds.clamp(2.0, 300.0);
        let max_frames = ((dur_s * 25.0).round() as usize).clamp(25, 7500);
        let max_ctx = (cond_ids.len() + max_frames + 16).min(10240);
        let mut kv = self.lm.alloc_kv(max_ctx)?;
        let mut lm_sc = LmScratch::alloc(&self.lm, cond_ids.len().max(2))?;
        let mut rvq_sc = RvqScratch::alloc(&self.rvq)?;
        let mut rng = SplitMix64::new(params.seed);

        let t_s1 = Instant::now();
        let last0 = self.lm.prefill_slot(self.stream, &mut lm_sc, &mut kv, 0, &cond_ids)?;
        let last1 = self.lm.prefill_slot(self.stream, &mut lm_sc, &mut kv, 1, &uncond_ids)?;
        kv.len = cond_ids.len();
        let h = self.lm.hidden_size;
        let mut last_hidden = vec![0.0f32; 2 * h];
        last_hidden[..h].copy_from_slice(&last0);
        last_hidden[h..].copy_from_slice(&last1);

        let mut frame_hiddens = Vec::with_capacity(max_frames * 8 * h);
        let mut n_frames = 0usize;
        let ar_cfg = params.ar_cfg_scale;
        let top_k = params.top_k.max(1);
        let active_v = 1 + SEMANTIC_VOCAB_SIZE;

        for frame_index in 0..=max_frames {
            let logits = self.lm.compute_active_logits(self.stream, &mut lm_sc, &last_hidden)?;
            let sampled_idx = sample_semantic_guided(
                &logits[..active_v],
                &logits[active_v..2 * active_v],
                ar_cfg,
                top_k,
                &mut rng,
            );
            if sampled_idx == 0 {
                break;
            }
            let sem_code = sampled_idx - 1;
            let (codes, depth_h) = self.rvq.generate_depth_codes(
                self.stream,
                &mut rvq_sc,
                &self.lm,
                &last_hidden,
                sem_code,
                ar_cfg,
                top_k,
                &mut rng,
            )?;
            if frame_index > 0 {
                frame_hiddens.extend_from_slice(&last_hidden[..h]);
                frame_hiddens.extend_from_slice(&depth_h);
                n_frames += 1;
                if n_frames >= max_frames {
                    break;
                }
            }
            if kv.len + 1 >= kv.max_ctx {
                break;
            }
            let feedback = self.rvq.embed_audio_frame(&self.lm, &codes);
            last_hidden = self.lm.decode_pair(self.stream, &mut lm_sc, &mut kv, &feedback)?;
        }
        drop(kv);
        drop(lm_sc);
        drop(rvq_sc);
        if n_frames == 0 {
            anyhow::bail!("minimax-music3 generated zero audio frames");
        }
        let s1_sec = t_s1.elapsed().as_secs_f64();
        eprintln!(
            "minimax-music3 stage1: {} frames ({:.1}s audio) in {:.2}s ({:.1} fps)",
            n_frames,
            n_frames as f64 / 25.0,
            s1_sec,
            n_frames as f64 / s1_sec.max(1e-6)
        );

        let t_s3 = Instant::now();
        let starts: Vec<usize> = if n_frames <= CHUNK_FRAMES {
            vec![0]
        } else {
            (0..n_frames - CHUNK_HOP).step_by(CHUNK_HOP).collect()
        };
        let steps = params.steps.max(1);
        let flow_cfg = params.flow_cfg_scale;
        let ic = self.flow.in_channels;
        let cd = self.flow.cond_dim;
        let mut flow_sc = FlowScratch::alloc(&self.flow, 720)?;
        let mut latent_chunks: Vec<(Vec<f32>, usize)> = Vec::with_capacity(starts.len());
        let mut prev_latent: Option<(Vec<f32>, usize)> = None;
        let mut prev_cond: Option<(Vec<f32>, usize)> = None;

        for &start in &starts {
            let end = (start + CHUNK_FRAMES).min(n_frames);
            let sub_n = end - start;
            let (mut cond, seq_len) = self.cond_enc.forward(
                self.stream,
                &frame_hiddens[start * 8 * h..end * 8 * h],
                sub_n,
            )?;
            let mut overlap = 0usize;
            if let (Some((ref pl, pl_len)), Some((ref pc, _))) = (&prev_latent, &prev_cond) {
                overlap = (*pl_len).min(seq_len);
                cond[..overlap * cd].copy_from_slice(&pc[..overlap * cd]);
                let _ = pl;
            }
            let mut latents = vec![0.0f32; seq_len * ic];
            for v in &mut latents {
                *v = rng.next_normal();
            }
            let noise_prompt = latents[..overlap * ic].to_vec();
            let inv_steps = 1.0f32 / (steps as f32);

            for step_idx in 0..steps {
                let t = (step_idx as f32) * inv_steps;
                if overlap > 0 {
                    let (ref pl, _) = prev_latent.as_ref().unwrap();
                    let a = 1.0 - (1.0 - 1e-6) * t;
                    for i in 0..overlap * ic {
                        latents[i] = a * noise_prompt[i] + t * pl[i];
                    }
                }
                let v_cond = self.flow.forward(self.stream, &mut flow_sc, &latents, seq_len, t, Some(&cond))?;
                let v_uncond = self.flow.forward(self.stream, &mut flow_sc, &latents, seq_len, t, None)?;
                for i in 0..latents.len() {
                    let vel = v_uncond[i] + flow_cfg * (v_cond[i] - v_uncond[i]);
                    latents[i] += vel * inv_steps;
                }
            }
            if overlap > 0 {
                let (ref pl, _) = prev_latent.as_ref().unwrap();
                latents[..overlap * ic].copy_from_slice(&pl[..overlap * ic]);
            }
            let c_start = seq_len.saturating_sub(2 * OVERLAP_LATENT_LENGTH);
            let c_end = seq_len.saturating_sub(OVERLAP_LATENT_LENGTH).max(c_start);
            let carry_len = c_end - c_start;
            prev_latent = Some((latents[c_start * ic..c_end * ic].to_vec(), carry_len));
            prev_cond = Some((cond[c_start * cd..c_end * cd].to_vec(), carry_len));
            latent_chunks.push((latents, seq_len));
        }
        drop(flow_sc);
        eprintln!(
            "minimax-music3 stage3 flow: {} chunks x {} steps in {:.2}s",
            latent_chunks.len(),
            steps,
            t_s3.elapsed().as_secs_f64()
        );

        let t_s4 = Instant::now();
        let mut voc_sc = VocScratch::new();
        let n_chunks = latent_chunks.len();
        let hop = self.vocoder.hop_length;
        let mut out_interleaved = Vec::new();
        for (ci, (lat, seq_len)) in latent_chunks.iter().enumerate() {
            let (left, right) = self.vocoder.decode_stereo_chunk(self.stream, &mut voc_sc, lat, *seq_len)?;
            let crop_l = if ci == 0 { 0 } else { CROP_LEFT_LATENT * hop };
            let crop_r = if ci == n_chunks - 1 { 0 } else { CROP_RIGHT_LATENT * hop };
            let total = left.len().min(right.len());
            let end = total.saturating_sub(crop_r).max(crop_l);
            out_interleaved.reserve((end - crop_l) * 2);
            for i in crop_l..end {
                out_interleaved.push(left[i].clamp(-1.0, 1.0));
                out_interleaved.push(right[i].clamp(-1.0, 1.0));
            }
        }
        eprintln!(
            "minimax-music3 stage4 vocoder: {:.2}s (total {:.2}s, {:.2}s stereo audio)",
            t_s4.elapsed().as_secs_f64(),
            t_all.elapsed().as_secs_f64(),
            (out_interleaved.len() / 2) as f64 / 44100.0
        );
        Ok((out_interleaved, n_frames))
    }
}
