use crate::codec::fold_weight_norm;
use crate::config::{AudioArch, AudioConfig, AudioModality};
use crate::music::pingpong_step;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::dequant::quantize_f32_rows_to_q;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_bytes, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

pub struct StableAudio3Params<'a> {
    pub prompt: &'a str,
    pub duration_seconds: f32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
}

struct Rng64(u64);

impl Rng64 {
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

    fn randn(&mut self) -> f32 {
        let u1 = (((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

struct GpuScratch {
    d_x: Option<DevBuf>,
    d_xq: Option<DevBuf>,
    d_y: Option<DevBuf>,
    d_h: Option<DevBuf>,
    d_norm: Option<DevBuf>,
    d_qkv: Option<DevBuf>,
    d_q1: Option<DevBuf>,
    d_k1: Option<DevBuf>,
    d_q2: Option<DevBuf>,
    d_k2: Option<DevBuf>,
    d_v: Option<DevBuf>,
    d_attn: Option<DevBuf>,
    d_attn2: Option<DevBuf>,
    d_proj: Option<DevBuf>,
    d_ff: Option<DevBuf>,
    d_act: Option<DevBuf>,
    d_vec0: Option<DevBuf>,
    d_vec1: Option<DevBuf>,
}

unsafe impl Send for GpuScratch {}

impl GpuScratch {
    fn new() -> Self {
        Self {
            d_x: None,
            d_xq: None,
            d_y: None,
            d_h: None,
            d_norm: None,
            d_qkv: None,
            d_q1: None,
            d_k1: None,
            d_q2: None,
            d_k2: None,
            d_v: None,
            d_attn: None,
            d_attn2: None,
            d_proj: None,
            d_ff: None,
            d_act: None,
            d_vec0: None,
            d_vec1: None,
        }
    }

    fn ensure(slot: &mut Option<DevBuf>, bytes: usize) -> Result<&mut DevBuf> {
        let need = bytes.max(64);
        if slot.as_ref().map(|b| b.len < need).unwrap_or(true) {
            *slot = Some(dev_alloc(need)?);
        }
        Ok(slot.as_mut().unwrap())
    }

    fn upload_into(slot: &mut Option<DevBuf>, s: HipStream, data: &[f32]) -> Result<*mut core::ffi::c_void> {
        let bytes = data.len() * 4;
        let buf = Self::ensure(slot, bytes)?;
        if bytes > 0 {
            let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
            dev_copy_from(buf, raw, Some(s))?;
        }
        Ok(buf.ptr)
    }

    fn linear(&mut self, s: HipStream, lin: &GpuLinear, x: &[f32], b: usize) -> Result<Vec<f32>> {
        if b == 0 {
            return Ok(Vec::new());
        }
        let k = lin.n_in;
        let n = lin.n_out;
        let x_bytes = b * k * 4;
        let y_bytes = b * n * 4;
        let xq_bytes = b * ((k + 31) / 32).max(1) * 40;
        let dx = Self::ensure(&mut self.d_x, x_bytes)?;
        let raw_x = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x_bytes) };
        dev_copy_from(dx, raw_x, Some(s))?;
        let x_ptr = dx.ptr as *const f32;
        let xq_ptr = Self::ensure(&mut self.d_xq, xq_bytes)?.ptr;
        let y_ptr = Self::ensure(&mut self.d_y, y_bytes)?.ptr as *mut f32;
        lin.matmul(s, x_ptr, xq_ptr, y_ptr, b)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut y = vec![0.0f32; b * n];
        let raw_y = unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y_bytes) };
        dev_copy_to_host(self.d_y.as_ref().unwrap(), raw_y)?;
        Ok(y)
    }
}

fn load_lin_swapped_halves(src: &WeightSource, w_name: &str, b_name: Option<&str>, fmt: LinearFormat) -> Result<GpuLinear> {
    let sh = src.tensor_shape(w_name)?;
    let n_out = sh[0];
    let n_in = sh[1];
    let half = n_out / 2;
    let w_orig = src.load_f32(w_name)?;
    let mut w = vec![0.0f32; w_orig.len()];
    w[..half * n_in].copy_from_slice(&w_orig[half * n_in..n_out * n_in]);
    w[half * n_in..n_out * n_in].copy_from_slice(&w_orig[..half * n_in]);
    let bias = match b_name {
        Some(bn) if src.has_tensor(bn) => {
            let b_orig = src.load_f32(bn)?;
            let mut b = vec![0.0f32; b_orig.len()];
            b[..half].copy_from_slice(&b_orig[half..n_out]);
            b[half..n_out].copy_from_slice(&b_orig[..half]);
            Some(b)
        }
        _ => None,
    };
    gpu_linear_from_f32(&w, bias.as_deref(), n_out, n_in, fmt)
}

fn gpu_linear_from_f32(vals: &[f32], bias: Option<&[f32]>, n_out: usize, n_in: usize, fmt: LinearFormat) -> Result<GpuLinear> {
    let (w, actual_fmt) = match fmt {
        LinearFormat::Q8_0 if (n_in & 31) == 0 => {
            let q = quantize_f32_rows_to_q(vals, false);
            (upload_bytes(&q)?, LinearFormat::Q8_0)
        }
        LinearFormat::Q4_0 if (n_in & 31) == 0 => {
            let q = quantize_f32_rows_to_q(vals, true);
            (upload_bytes(&q)?, LinearFormat::Q4_0)
        }
        _ => (upload_f32(vals)?, LinearFormat::F32),
    };
    let b = match bias {
        Some(bv) => Some(upload_f32(bv)?),
        None => None,
    };
    Ok(GpuLinear { w, bias: b, fmt: actual_fmt, n_out, n_in, lora: Vec::new() })
}

fn load_lin(src: &WeightSource, w_name: &str, b_name: Option<&str>, fmt: LinearFormat) -> Result<GpuLinear> {
    let sh = src.tensor_shape(w_name)?;
    let n_out = sh[0];
    let n_in = sh[1];
    let w = src.load_f32(w_name)?;
    let bias = match b_name {
        Some(bn) if src.has_tensor(bn) => Some(src.load_f32(bn)?),
        _ => None,
    };
    gpu_linear_from_f32(&w, bias.as_deref(), n_out, n_in, fmt)
}

fn read_safetensors_raw_tensor(path: &Path, tensor_name: &str) -> Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes)?;
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)?;
    let info = hdr.get(tensor_name).ok_or_else(|| anyhow!("missing tensor {tensor_name} in {}", path.display()))?;
    let offs = info.get("data_offsets").and_then(|v| v.as_array()).ok_or_else(|| anyhow!("missing data_offsets for {tensor_name}"))?;
    let start = offs[0].as_u64().ok_or_else(|| anyhow!("bad start offset"))?;
    let end = offs[1].as_u64().ok_or_else(|| anyhow!("bad end offset"))?;
    let data_base = 8u64 + hdr_len as u64;
    f.seek(SeekFrom::Start(data_base + start))?;
    let mut out = vec![0u8; (end - start) as usize];
    f.read_exact(&mut out)?;
    Ok(out)
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut res = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 64 {
        let b = buf[*pos];
        *pos += 1;
        res |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(res);
        }
        shift += 7;
    }
    None
}

fn parse_spiece_piece(buf: &[u8]) -> (String, f32, u64) {
    let mut pos = 0usize;
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut ptype = 1u64;
    while pos < buf.len() {
        let tag = match read_varint(buf, &mut pos) {
            Some(v) => v,
            None => break,
        };
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (1, 2) => {
                if let Some(len) = read_varint(buf, &mut pos) {
                    let end = (pos + len as usize).min(buf.len());
                    piece = String::from_utf8_lossy(&buf[pos..end]).into_owned();
                    pos = end;
                }
            }
            (2, 5) => {
                if pos + 4 <= buf.len() {
                    score = f32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                    pos += 4;
                }
            }
            (3, 0) => {
                if let Some(v) = read_varint(buf, &mut pos) {
                    ptype = v;
                }
            }
            (_, 0) => { let _ = read_varint(buf, &mut pos); }
            (_, 1) => { pos = (pos + 8).min(buf.len()); }
            (_, 2) => {
                if let Some(len) = read_varint(buf, &mut pos) {
                    pos = (pos + len as usize).min(buf.len());
                }
            }
            (_, 5) => { pos = (pos + 4).min(buf.len()); }
            _ => break,
        }
    }
    (piece, score, ptype)
}

struct SpieceTokenizer {
    vocab: HashMap<String, (usize, f32)>,
    byte_tokens: [usize; 256],
    max_piece_bytes: usize,
    unk_id: usize,
    is_bpe: bool,
}

impl SpieceTokenizer {
    fn from_proto_bytes(data: &[u8]) -> Result<Self> {
        let mut vocab: HashMap<String, (usize, f32)> = HashMap::with_capacity(262144);
        let mut byte_tokens = [0usize; 256];
        let mut max_piece_bytes = 1usize;
        let mut unk_id = 3usize;
        let mut idx = 0usize;
        let mut pos = 0usize;
        let mut zero_score_cnt = 0usize;
        let mut neg_score_cnt = 0usize;
        while pos < data.len() {
            let tag = match read_varint(data, &mut pos) {
                Some(v) => v,
                None => break,
            };
            let field = tag >> 3;
            let wire = tag & 7;
            if field == 1 && wire == 2 {
                let len = read_varint(data, &mut pos).ok_or_else(|| anyhow!("corrupt spiece proto"))? as usize;
                let end = (pos + len).min(data.len());
                let (piece, score, ptype) = parse_spiece_piece(&data[pos..end]);
                pos = end;
                if ptype == 2 {
                    unk_id = idx;
                } else if ptype == 6 && piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                        byte_tokens[b as usize] = idx;
                    }
                } else if (ptype == 1 || ptype == 4) && !piece.is_empty() {
                    max_piece_bytes = max_piece_bytes.max(piece.len());
                    if score < 0.0 { neg_score_cnt += 1; } else { zero_score_cnt += 1; }
                    vocab.entry(piece).or_insert((idx, score));
                }
                idx += 1;
            } else {
                match wire {
                    0 => { let _ = read_varint(data, &mut pos); }
                    1 => { pos = (pos + 8).min(data.len()); }
                    2 => {
                        if let Some(len) = read_varint(data, &mut pos) {
                            pos = (pos + len as usize).min(data.len());
                        }
                    }
                    5 => { pos = (pos + 4).min(data.len()); }
                    _ => break,
                }
            }
        }
        if vocab.is_empty() {
            return Err(anyhow!("failed to parse spiece_model pieces"));
        }
        let is_bpe = neg_score_cnt > zero_score_cnt && vocab.values().any(|(_, s)| *s < -1000.0);
        Ok(Self { vocab, byte_tokens, max_piece_bytes, unk_id, is_bpe })
    }

    fn encode(&self, text: &str, max_len: usize) -> Vec<usize> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let mut norm = String::with_capacity(trimmed.len() + 8);
        let mut prev_space = true;
        for ch in trimmed.chars() {
            if ch.is_whitespace() {
                if !prev_space {
                    norm.push('\u{2581}');
                    prev_space = true;
                }
            } else {
                if prev_space && norm.is_empty() {
                    norm.push('\u{2581}');
                }
                norm.push(ch);
                prev_space = false;
            }
        }
        if self.is_bpe {
            let mut ids = self.encode_bpe(&norm);
            ids.truncate(max_len);
            return ids;
        }
        let n = norm.len();
        let mut dp = vec![f64::NEG_INFINITY; n + 1];
        let mut back: Vec<(usize, usize)> = vec![(0, self.unk_id); n + 1];
        dp[0] = 0.0;
        let char_bounds: Vec<usize> = norm.char_indices().map(|(i, _)| i).chain(std::iter::once(n)).collect();
        for ci in 0..char_bounds.len() - 1 {
            let start = char_bounds[ci];
            if !dp[start].is_finite() {
                continue;
            }
            let base = dp[start];
            let mut matched = false;
            for cj in (ci + 1)..char_bounds.len() {
                let end = char_bounds[cj];
                if end - start > self.max_piece_bytes {
                    break;
                }
                if let Some(&(id, sc)) = self.vocab.get(&norm[start..end]) {
                    let cand = base + (sc as f64);
                    if cand > dp[end] {
                        dp[end] = cand;
                        back[end] = (start, id);
                    }
                    matched = true;
                }
            }
            let next_c = char_bounds[ci + 1];
            if !matched {
                let cand = base - 100.0;
                if cand > dp[next_c] {
                    dp[next_c] = cand;
                    back[next_c] = (start, usize::MAX);
                }
            }
        }
        let mut rev_spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let (prev, id) = back[cur];
            rev_spans.push((prev, cur, id));
            if prev == cur { break; }
            cur = prev;
        }
        rev_spans.reverse();
        let mut ids = Vec::with_capacity(rev_spans.len().min(max_len));
        for (s, e, id) in rev_spans {
            if id == usize::MAX {
                for &b in norm[s..e].as_bytes() {
                    let bt = self.byte_tokens[b as usize];
                    ids.push(if bt != 0 { bt } else { self.unk_id });
                }
            } else {
                ids.push(id);
            }
            if ids.len() >= max_len {
                ids.truncate(max_len);
                break;
            }
        }
        ids
    }

    fn encode_bpe(&self, norm: &str) -> Vec<usize> {
        let mut syms: Vec<String> = norm.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = None;
            for i in 0..syms.len().saturating_sub(1) {
                let mut merged = String::with_capacity(syms[i].len() + syms[i + 1].len());
                merged.push_str(&syms[i]);
                merged.push_str(&syms[i + 1]);
                if let Some(&(_, sc)) = self.vocab.get(&merged) {
                    if sc > best_score {
                        best_score = sc;
                        best_idx = Some((i, merged));
                    }
                }
            }
            if let Some((i, merged)) = best_idx {
                syms[i] = merged;
                syms.remove(i + 1);
            } else {
                break;
            }
        }
        let mut ids = Vec::with_capacity(syms.len());
        for s in syms {
            if let Some(&(id, _)) = self.vocab.get(&s) {
                ids.push(id);
            } else {
                for &b in s.as_bytes() {
                    let bt = self.byte_tokens[b as usize];
                    ids.push(if bt != 0 { bt } else { self.unk_id });
                }
            }
        }
        ids
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn apply_qk_rms_norm(x: &mut [f32], gamma: &[f32], _s: usize, n_heads: usize, hd: usize, eps: f32) {
    let d = n_heads * hd;
    let per_head_full = gamma.len() == d;
    x.par_chunks_mut(d).for_each(|row| {
        for h in 0..n_heads {
            let sl = &mut row[h * hd..(h + 1) * hd];
            let mut sq = 0.0f64;
            for &v in sl.iter() {
                sq += (v as f64) * (v as f64);
            }
            let inv = (1.0 / (sq / hd as f64 + eps as f64).sqrt()) as f32;
            let g_off = if per_head_full { h * hd } else { 0 };
            for i in 0..hd {
                sl[i] = sl[i] * inv * gamma[g_off + i];
            }
        }
    });
}

fn apply_partial_rope(x: &mut [f32], _s: usize, n_heads: usize, hd: usize, inv_freq: &[f32]) {
    let half = inv_freq.len();
    let d = n_heads * hd;
    x.par_chunks_mut(d).enumerate().for_each(|(ti, row)| {
        let tf = ti as f64;
        for h in 0..n_heads {
            let sl = &mut row[h * hd..(h + 1) * hd];
            for i in 0..half {
                let ang = tf * (inv_freq[i] as f64);
                let c = ang.cos() as f32;
                let sn = ang.sin() as f32;
                let a = sl[i];
                let b = sl[half + i];
                sl[i] = a * c - b * sn;
                sl[half + i] = b * c + a * sn;
            }
        }
    });
}

fn expo_fourier_features(val: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_min = (0.5f64).ln();
    let log_max = (10000.0f64).ln();
    let denom = (half.saturating_sub(1)).max(1) as f64;
    for j in 0..half {
        let ramp = (j as f64) / denom;
        let freq = (ramp * (log_max - log_min) + log_min).exp();
        let arg = (val as f64) * freq * std::f64::consts::TAU;
        out[j] = arg.cos() as f32;
        out[half + j] = arg.sin() as f32;
    }
    out
}

fn sdpa_heads(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sq: usize,
    sk: usize,
    n_heads: usize,
    hd: usize,
    softcap: f32,
    band: Option<usize>,
) -> Vec<f32> {
    let d = n_heads * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let head_outs: Vec<Vec<f32>> = (0..n_heads).into_par_iter().map(|h| {
        let mut h_out = vec![0.0f32; sq * hd];
        let mut scores = vec![0.0f32; sk];
        for i in 0..sq {
            let qi = &q[(i * n_heads + h) * hd..(i * n_heads + h + 1) * hd];
            let (j0, j1) = match band {
                Some(bw) => (i.saturating_sub(bw), (i + bw + 1).min(sk)),
                None => (0, sk),
            };
            let mut mx = f32::NEG_INFINITY;
            for j in j0..j1 {
                let kj = &k[(j * n_heads + h) * hd..(j * n_heads + h + 1) * hd];
                let mut dot = 0.0f32;
                for c in 0..hd {
                    dot += qi[c] * kj[c];
                }
                let mut sc = dot * scale;
                if softcap > 0.0 {
                    sc = softcap * (sc / softcap).tanh();
                }
                scores[j] = sc;
                if sc > mx { mx = sc; }
            }
            let mut sum = 0.0f32;
            for j in j0..j1 {
                let e = (scores[j] - mx).exp();
                scores[j] = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let dst = &mut h_out[i * hd..(i + 1) * hd];
            for j in j0..j1 {
                let w = scores[j] * inv;
                let vj = &v[(j * n_heads + h) * hd..(j * n_heads + h + 1) * hd];
                for c in 0..hd {
                    dst[c] += w * vj[c];
                }
            }
        }
        h_out
    }).collect();
    let mut out = vec![0.0f32; sq * d];
    for h in 0..n_heads {
        let ho = &head_outs[h];
        for i in 0..sq {
            let dst = &mut out[(i * n_heads + h) * hd..(i * n_heads + h + 1) * hd];
            dst.copy_from_slice(&ho[i * hd..(i + 1) * hd]);
        }
    }
    out
}

fn diff_sdpa_heads(
    q1: &[f32],
    k1: &[f32],
    q2: &[f32],
    k2: &[f32],
    v: &[f32],
    sq: usize,
    sk: usize,
    n_heads: usize,
    hd: usize,
    band: Option<usize>,
) -> Vec<f32> {
    let d = n_heads * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let head_outs: Vec<Vec<f32>> = (0..n_heads).into_par_iter().map(|h| {
        let mut h_out = vec![0.0f32; sq * hd];
        let mut s1 = vec![0.0f32; sk];
        let mut s2 = vec![0.0f32; sk];
        for i in 0..sq {
            let q1i = &q1[(i * n_heads + h) * hd..(i * n_heads + h + 1) * hd];
            let q2i = &q2[(i * n_heads + h) * hd..(i * n_heads + h + 1) * hd];
            let (j0, j1) = match band {
                Some(bw) => (i.saturating_sub(bw), (i + bw + 1).min(sk)),
                None => (0, sk),
            };
            let mut m1 = f32::NEG_INFINITY;
            let mut m2 = f32::NEG_INFINITY;
            for j in j0..j1 {
                let k1j = &k1[(j * n_heads + h) * hd..(j * n_heads + h + 1) * hd];
                let k2j = &k2[(j * n_heads + h) * hd..(j * n_heads + h + 1) * hd];
                let mut d1 = 0.0f32;
                let mut d2 = 0.0f32;
                for c in 0..hd {
                    d1 += q1i[c] * k1j[c];
                    d2 += q2i[c] * k2j[c];
                }
                let v1 = d1 * scale;
                let v2 = d2 * scale;
                s1[j] = v1;
                s2[j] = v2;
                if v1 > m1 { m1 = v1; }
                if v2 > m2 { m2 = v2; }
            }
            let mut sum1 = 0.0f32;
            let mut sum2 = 0.0f32;
            for j in j0..j1 {
                let e1 = (s1[j] - m1).exp();
                let e2 = (s2[j] - m2).exp();
                s1[j] = e1;
                s2[j] = e2;
                sum1 += e1;
                sum2 += e2;
            }
            let inv1 = if sum1 > 0.0 { 1.0 / sum1 } else { 0.0 };
            let inv2 = if sum2 > 0.0 { 1.0 / sum2 } else { 0.0 };
            let dst = &mut h_out[i * hd..(i + 1) * hd];
            for j in j0..j1 {
                let w = s1[j] * inv1 - s2[j] * inv2;
                let vj = &v[(j * n_heads + h) * hd..(j * n_heads + h + 1) * hd];
                for c in 0..hd {
                    dst[c] += w * vj[c];
                }
            }
        }
        h_out
    }).collect();
    let mut out = vec![0.0f32; sq * d];
    for h in 0..n_heads {
        let ho = &head_outs[h];
        for i in 0..sq {
            let dst = &mut out[(i * n_heads + h) * hd..(i * n_heads + h + 1) * hd];
            dst.copy_from_slice(&ho[i * hd..(i + 1) * hd]);
        }
    }
    out
}

fn split_chunks_last(x: &[f32], rows: usize, n_chunks: usize, chunk_dim: usize) -> Vec<Vec<f32>> {
    let stride = n_chunks * chunk_dim;
    let mut outs: Vec<Vec<f32>> = (0..n_chunks).map(|_| vec![0.0f32; rows * chunk_dim]).collect();
    for r in 0..rows {
        let src = &x[r * stride..(r + 1) * stride];
        for c in 0..n_chunks {
            outs[c][r * chunk_dim..(r + 1) * chunk_dim].copy_from_slice(&src[c * chunk_dim..(c + 1) * chunk_dim]);
        }
    }
    outs
}

struct DynamicTanh {
    alpha: Vec<f32>,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl DynamicTanh {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let alpha = src.load_f32(&format!("{prefix}.alpha"))?;
        let gamma = src.load_f32(&format!("{prefix}.gamma")).or_else(|_| src.load_f32(&format!("{prefix}.weight")))?;
        let beta = src.load_f32(&format!("{prefix}.beta")).or_else(|_| src.load_f32(&format!("{prefix}.bias"))).unwrap_or_else(|_| vec![0.0f32; gamma.len()]);
        Ok(Self { alpha, gamma, beta })
    }

    fn apply_rows(&self, x: &[f32], s: usize, d: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; s * d];
        let scalar_a = self.alpha.len() == 1;
        let a0 = self.alpha[0];
        out.par_chunks_mut(d).enumerate().for_each(|(ti, dst)| {
            let row = &x[ti * d..(ti + 1) * d];
            for i in 0..d {
                let a = if scalar_a { a0 } else { self.alpha[i] };
                dst[i] = self.gamma[i] * (a * row[i]).tanh() + self.beta[i];
            }
        });
        out
    }

    fn apply_heads_inplace(&self, x: &mut [f32], n_heads: usize, hd: usize) {
        let d = n_heads * hd;
        let scalar_a = self.alpha.len() == 1;
        let per_head_full = self.gamma.len() == d;
        let a0 = self.alpha[0];
        x.par_chunks_mut(d).for_each(|row| {
            for h in 0..n_heads {
                let sl = &mut row[h * hd..(h + 1) * hd];
                let off = if per_head_full { h * hd } else { 0 };
                for i in 0..hd {
                    let a = if scalar_a { a0 } else { self.alpha[off + i] };
                    sl[i] = self.gamma[off + i] * (a * sl[i]).tanh() + self.beta[off + i];
                }
            }
        });
    }
}

struct T5GemmaLayer {
    pre_attn_norm: DevBuf,
    post_attn_norm: DevBuf,
    pre_ff_norm: DevBuf,
    post_ff_norm: DevBuf,
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    o_proj: GpuLinear,
    gate_proj: GpuLinear,
    up_proj: GpuLinear,
    down_proj: GpuLinear,
}

struct T5GemmaEncoder {
    tokenizer: SpieceTokenizer,
    embed_path: PathBuf,
    embed_key: String,
    embed_dtype_bf16: bool,
    embed_data_offset: u64,
    vocab_size: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    layers: Vec<T5GemmaLayer>,
    final_norm: DevBuf,
}

impl T5GemmaEncoder {
    fn load(path: &Path, fmt: LinearFormat) -> Result<Self> {
        let sp_bytes = read_safetensors_raw_tensor(path, "spiece_model")?;
        let tokenizer = SpieceTokenizer::from_proto_bytes(&sp_bytes)?;
        let src = WeightSource::open(path)?;
        let embed_key = "model.encoder.embed_tokens.weight".to_string();
        let sh = src.tensor_shape(&embed_key)?;
        let vocab_size = sh[0];
        let hidden_size = sh[1];
        let num_heads = 12usize;
        let head_dim = hidden_size / num_heads;

        let mut f = File::open(path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_bytes)?;
        let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)?;
        let info = hdr.get(&embed_key).ok_or_else(|| anyhow!("missing {embed_key}"))?;
        let dtype_str = info.get("dtype").and_then(|v| v.as_str()).unwrap_or("BF16");
        let embed_dtype_bf16 = dtype_str.eq_ignore_ascii_case("BF16");
        let start = info["data_offsets"][0].as_u64().ok_or_else(|| anyhow!("missing embed offset"))?;
        let embed_data_offset = 8u64 + hdr_len as u64 + start;

        let mut num_layers = 0usize;
        while src.has_tensor(&format!("model.encoder.layers.{num_layers}.self_attn.q_proj.weight")) {
            num_layers += 1;
        }
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("model.encoder.layers.{i}");
            layers.push(T5GemmaLayer {
                pre_attn_norm: upload_f32(&src.load_f32(&format!("{p}.pre_self_attn_layernorm.weight"))?)?,
                post_attn_norm: upload_f32(&src.load_f32(&format!("{p}.post_self_attn_layernorm.weight"))?)?,
                pre_ff_norm: upload_f32(&src.load_f32(&format!("{p}.pre_feedforward_layernorm.weight"))?)?,
                post_ff_norm: upload_f32(&src.load_f32(&format!("{p}.post_feedforward_layernorm.weight"))?)?,
                q_proj: load_lin(&src, &format!("{p}.self_attn.q_proj.weight"), None, fmt)?,
                k_proj: load_lin(&src, &format!("{p}.self_attn.k_proj.weight"), None, fmt)?,
                v_proj: load_lin(&src, &format!("{p}.self_attn.v_proj.weight"), None, fmt)?,
                o_proj: load_lin(&src, &format!("{p}.self_attn.o_proj.weight"), None, fmt)?,
                gate_proj: load_lin(&src, &format!("{p}.mlp.gate_proj.weight"), None, fmt)?,
                up_proj: load_lin(&src, &format!("{p}.mlp.up_proj.weight"), None, fmt)?,
                down_proj: load_lin(&src, &format!("{p}.mlp.down_proj.weight"), None, fmt)?,
            });
        }
        let final_norm = upload_f32(&src.load_f32("model.encoder.norm.weight")?)?;
        Ok(Self {
            tokenizer,
            embed_path: path.to_path_buf(),
            embed_key,
            embed_dtype_bf16,
            embed_data_offset,
            vocab_size,
            hidden_size,
            num_heads,
            head_dim,
            layers,
            final_norm,
        })
    }

    fn lookup_embeds(&self, ids: &[usize]) -> Result<Vec<f32>> {
        let mut f = File::open(&self.embed_path)?;
        let d = self.hidden_size;
        let scale = (d as f32).sqrt();
        let row_bytes = if self.embed_dtype_bf16 { d * 2 } else { d * 4 };
        let mut raw = vec![0u8; row_bytes];
        let mut out = vec![0.0f32; ids.len() * d];
        for (ti, &id) in ids.iter().enumerate() {
            let cid = id.min(self.vocab_size.saturating_sub(1));
            f.seek(SeekFrom::Start(self.embed_data_offset + (cid as u64) * (row_bytes as u64)))?;
            f.read_exact(&mut raw)?;
            let dst = &mut out[ti * d..(ti + 1) * d];
            if self.embed_dtype_bf16 {
                for i in 0..d {
                    let bits = (u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as u32) << 16;
                    dst[i] = f32::from_bits(bits) * scale;
                }
            } else {
                for i in 0..d {
                    dst[i] = f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]) * scale;
                }
            }
        }
        let _ = &self.embed_key;
        Ok(out)
    }

    fn encode_prompt(&self, s: HipStream, sc: &mut GpuScratch, prompt: &str, pad_emb: &[f32]) -> Result<Vec<f32>> {
        let ids = self.tokenizer.encode(prompt, 256);
        let d = self.hidden_size;
        let mut padded = vec![0.0f32; 256 * d];
        for i in 0..256 {
            padded[i * d..(i + 1) * d].copy_from_slice(pad_emb);
        }
        if ids.is_empty() {
            return Ok(padded);
        }
        let n = ids.len();
        let x_init = self.lookup_embeds(&ids)?;
        let n_ff = self.layers.first().map(|l| l.gate_proj.n_out).unwrap_or(d * 4);
        let max_k = d.max(n_ff);
        let d_h_ptr = GpuScratch::upload_into(&mut sc.d_h, s, &x_init)? as *mut f32;
        let d_xq_ptr = GpuScratch::ensure(&mut sc.d_xq, n * ((max_k + 31) / 32).max(1) * 40)?.ptr;
        let d_norm_ptr = GpuScratch::ensure(&mut sc.d_norm, n * d * 4)?.ptr as *mut f32;
        let d_q_ptr = GpuScratch::ensure(&mut sc.d_q1, n * d * 4)?.ptr as *mut f32;
        let d_k_ptr = GpuScratch::ensure(&mut sc.d_k1, n * d * 4)?.ptr as *mut f32;
        let d_v_ptr = GpuScratch::ensure(&mut sc.d_v, n * d * 4)?.ptr as *mut f32;
        let d_attn_ptr = GpuScratch::ensure(&mut sc.d_attn, n * d * 4)?.ptr as *mut f32;
        let d_proj_ptr = GpuScratch::ensure(&mut sc.d_proj, n * d * 4)?.ptr as *mut f32;
        let d_g_ptr = GpuScratch::ensure(&mut sc.d_ff, n * n_ff * 4)?.ptr as *mut f32;
        let d_u_ptr = GpuScratch::ensure(&mut sc.d_qkv, n * n_ff * 4)?.ptr as *mut f32;
        let d_m_ptr = GpuScratch::ensure(&mut sc.d_act, n * n_ff * 4)?.ptr as *mut f32;

        let half = self.head_dim / 2;
        let mut cos_tbl = vec![0.0f32; n * self.num_heads * half];
        let mut sin_tbl = vec![0.0f32; n * self.num_heads * half];
        for i in 0..half {
            let inv_f = 1.0 / (10000.0f64).powf((2 * i) as f64 / self.head_dim as f64);
            for ti in 0..n {
                let ang = (ti as f64) * inv_f;
                let cv = ang.cos() as f32;
                let sv = ang.sin() as f32;
                for h in 0..self.num_heads {
                    let idx = (ti * self.num_heads + h) * half + i;
                    cos_tbl[idx] = cv;
                    sin_tbl[idx] = sv;
                }
            }
        }
        let d_cos = upload_f32(&cos_tbl)?;
        let d_sin = upload_f32(&sin_tbl)?;

        let mut q_h = vec![0.0f32; n * d];
        let mut k_h = vec![0.0f32; n * d];
        let mut v_h = vec![0.0f32; n * d];
        for l in &self.layers {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_h_ptr, l.pre_attn_norm.ptr as *const f32, d_norm_ptr, d as i32, n as i32, 1e-6, 1.0);
            }
            l.q_proj.matmul(s, d_norm_ptr, d_xq_ptr, d_q_ptr, n)?;
            l.k_proj.matmul(s, d_norm_ptr, d_xq_ptr, d_k_ptr, n)?;
            l.v_proj.matmul(s, d_norm_ptr, d_xq_ptr, d_v_ptr, n)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(
                    s,
                    d_q_ptr,
                    d_k_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_cos.ptr as *const f32,
                    d_sin.ptr as *const f32,
                    n as i32,
                    self.num_heads as i32,
                    self.head_dim as i32,
                    -2.0,
                );
                rad_hip::hipStreamSynchronize(s);
                dev_copy_to_host(sc.d_q1.as_ref().unwrap(), std::slice::from_raw_parts_mut(q_h.as_mut_ptr() as *mut u8, n * d * 4))?;
                dev_copy_to_host(sc.d_k1.as_ref().unwrap(), std::slice::from_raw_parts_mut(k_h.as_mut_ptr() as *mut u8, n * d * 4))?;
                dev_copy_to_host(sc.d_v.as_ref().unwrap(), std::slice::from_raw_parts_mut(v_h.as_mut_ptr() as *mut u8, n * d * 4))?;
            }
            let attn = sdpa_heads(&q_h, &k_h, &v_h, n, n, self.num_heads, self.head_dim, 50.0, None);
            let raw_a = unsafe { std::slice::from_raw_parts(attn.as_ptr() as *const u8, n * d * 4) };
            dev_copy_from(sc.d_attn.as_mut().unwrap(), raw_a, Some(s))?;
            l.o_proj.matmul(s, d_attn_ptr, d_xq_ptr, d_proj_ptr, n)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_proj_ptr, l.post_attn_norm.ptr as *const f32, d_norm_ptr, d as i32, n as i32, 1e-6, 1.0);
                ops_ext::rad_llm_res_add_batch(s, d_h_ptr, d_norm_ptr, d as i32, n as i32);
                ops_ext::rad_llm_rmsnorm(s, d_h_ptr, l.pre_ff_norm.ptr as *const f32, d_norm_ptr, d as i32, n as i32, 1e-6, 1.0);
            }
            l.gate_proj.matmul(s, d_norm_ptr, d_xq_ptr, d_g_ptr, n)?;
            l.up_proj.matmul(s, d_norm_ptr, d_xq_ptr, d_u_ptr, n)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, d_g_ptr, d_u_ptr, d_m_ptr, d_xq_ptr, l.gate_proj.n_out as i32, n as i32, 1, 0);
            }
            l.down_proj.matmul(s, d_m_ptr, d_xq_ptr, d_proj_ptr, n)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_proj_ptr, l.post_ff_norm.ptr as *const f32, d_norm_ptr, d as i32, n as i32, 1e-6, 1.0);
                ops_ext::rad_llm_res_add_batch(s, d_h_ptr, d_norm_ptr, d as i32, n as i32);
            }
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, d_h_ptr, self.final_norm.ptr as *const f32, d_norm_ptr, d as i32, n as i32, 1e-6, 1.0);
            rad_hip::hipStreamSynchronize(s);
        }
        let raw_enc = unsafe { std::slice::from_raw_parts_mut(padded[..n * d].as_mut_ptr() as *mut u8, n * d * 4) };
        dev_copy_to_host(sc.d_norm.as_ref().unwrap(), raw_enc)?;
        Ok(padded)
    }
}

struct Mlp2 {
    l0: GpuLinear,
    l2: GpuLinear,
}

impl Mlp2 {
    fn load(src: &WeightSource, prefix: &str, fmt: LinearFormat) -> Result<Self> {
        let l0 = load_lin(src, &format!("{prefix}.0.weight"), Some(&format!("{prefix}.0.bias")), fmt)?;
        let l2 = load_lin(src, &format!("{prefix}.2.weight"), Some(&format!("{prefix}.2.bias")), fmt)?;
        Ok(Self { l0, l2 })
    }

    fn forward(&self, s: HipStream, sc: &mut GpuScratch, x: &[f32], b: usize) -> Result<Vec<f32>> {
        if b == 0 {
            return Ok(Vec::new());
        }
        let max_k = self.l0.n_in.max(self.l2.n_in);
        let dx_ptr = GpuScratch::upload_into(&mut sc.d_x, s, x)? as *const f32;
        let xq_ptr = GpuScratch::ensure(&mut sc.d_xq, b * ((max_k + 31) / 32).max(1) * 40)?.ptr;
        let mid_ptr = GpuScratch::ensure(&mut sc.d_act, b * self.l0.n_out * 4)?.ptr as *mut f32;
        let out_ptr = GpuScratch::ensure(&mut sc.d_y, b * self.l2.n_out * 4)?.ptr as *mut f32;
        self.l0.matmul(s, dx_ptr, xq_ptr, mid_ptr, b)?;
        unsafe {
            ops_ext::rad_flux_silu(s, mid_ptr, mid_ptr, (b * self.l0.n_out) as i32);
        }
        self.l2.matmul(s, mid_ptr, xq_ptr, out_ptr, b)?;
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut y = vec![0.0f32; b * self.l2.n_out];
        let raw_y = unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y.len() * 4) };
        dev_copy_to_host(sc.d_y.as_ref().unwrap(), raw_y)?;
        Ok(y)
    }
}

struct DitBlock {
    pre_norm: Vec<f32>,
    d_cross_norm: DevBuf,
    ff_norm: Vec<f32>,
    to_scale_shift_gate: Vec<f32>,
    self_qkv: GpuLinear,
    self_q_norm: Vec<f32>,
    self_k_norm: Vec<f32>,
    self_out: GpuLinear,
    cross_q: GpuLinear,
    cross_kv: GpuLinear,
    cross_q_norm: Vec<f32>,
    d_cross_q_norm: Option<DevBuf>,
    cross_k_norm: Vec<f32>,
    cross_out: GpuLinear,
    ff_in: GpuLinear,
    ff_out: GpuLinear,
}

struct SameLayer {
    pre_norm: DynamicTanh,
    ff_norm: DynamicTanh,
    q_norm: DynamicTanh,
    k_norm: DynamicTanh,
    to_qkv: GpuLinear,
    to_out: GpuLinear,
    rope_inv_freq: Vec<f32>,
    ff_in: GpuLinear,
    ff_out: GpuLinear,
    is_sinusoidal: bool,
}

struct SameDecoder {
    running_std: Vec<f32>,
    in_proj: GpuLinear,
    new_tokens: Vec<f32>,
    layers: Vec<SameLayer>,
    mapping_lin: GpuLinear,
    mapping_k: usize,
    tdim: usize,
    num_heads: usize,
    head_dim: usize,
    is_diff: bool,
    is_large: bool,
}

impl SameDecoder {
    fn load(src: &WeightSource, fmt: LinearFormat) -> Result<Self> {
        let running_std = src.load_f32("pretransform.model.bottleneck.running_std")?;
        let in_proj = load_lin(
            src,
            "pretransform.model.decoder.layers.1.weight",
            Some("pretransform.model.decoder.layers.1.bias"),
            fmt,
        )?;
        let tdim = in_proj.n_out;
        let head_dim = 64usize;
        let num_heads = tdim / head_dim;
        let trb_pref = if src.has_tensor("pretransform.model.decoder.layers.3.new_tokens") {
            "pretransform.model.decoder.layers.3"
        } else {
            "pretransform.model.decoder.layers.2"
        };
        let new_tokens = src.load_f32(&format!("{trb_pref}.new_tokens"))?;
        let layer_pref = if src.has_tensor(&format!("{trb_pref}.transformers.0.self_attn.to_out.weight")) {
            format!("{trb_pref}.transformers")
        } else {
            format!("{trb_pref}.transformer.layers")
        };
        let mut depth = 0usize;
        while src.has_tensor(&format!("{layer_pref}.{depth}.self_attn.to_out.weight")) {
            depth += 1;
        }
        let is_large = depth >= 12 || tdim >= 1536;
        let sinusoidal_blocks = if is_large { 8usize } else { 0usize };
        let qkv0_sh = src.tensor_shape(&format!("{layer_pref}.0.self_attn.to_qkv.weight"))?;
        let is_diff = qkv0_sh[0] == 5 * tdim;
        let default_inv_freq = src
            .load_f32(&format!("{trb_pref}.transformer.rotary_pos_emb.inv_freq"))
            .or_else(|_| src.load_f32("model.model.transformer.rotary_pos_emb.inv_freq"))
            .unwrap_or_else(|_| (0..16).map(|i| 1.0f32 / (10000.0f32).powf((2 * i) as f32 / 32.0)).collect());

        let mut layers = Vec::with_capacity(depth);
        for i in 0..depth {
            let lp = format!("{layer_pref}.{i}");
            let rope_inv_freq = src
                .load_f32(&format!("{lp}.self_attn.rope.inv_freq"))
                .or_else(|_| src.load_f32(&format!("{lp}.rope.inv_freq")))
                .unwrap_or_else(|_| default_inv_freq.clone());
            let is_sinusoidal = (depth - i) < sinusoidal_blocks;
            let ff_in = if is_sinusoidal {
                load_lin(src, &format!("{lp}.ff.ff.0.proj.weight"), Some(&format!("{lp}.ff.ff.0.proj.bias")), fmt)?
            } else {
                load_lin_swapped_halves(src, &format!("{lp}.ff.ff.0.proj.weight"), Some(&format!("{lp}.ff.ff.0.proj.bias")), fmt)?
            };
            layers.push(SameLayer {
                pre_norm: DynamicTanh::load(src, &format!("{lp}.pre_norm"))?,
                ff_norm: DynamicTanh::load(src, &format!("{lp}.ff_norm"))?,
                q_norm: DynamicTanh::load(src, &format!("{lp}.self_attn.q_norm"))?,
                k_norm: DynamicTanh::load(src, &format!("{lp}.self_attn.k_norm"))?,
                to_qkv: load_lin(src, &format!("{lp}.self_attn.to_qkv.weight"), None, fmt)?,
                to_out: load_lin(src, &format!("{lp}.self_attn.to_out.weight"), None, fmt)?,
                rope_inv_freq,
                ff_in,
                ff_out: load_lin(src, &format!("{lp}.ff.ff.2.weight"), Some(&format!("{lp}.ff.ff.2.bias")), fmt)?,
                is_sinusoidal,
            });
        }
        let mp = format!("{trb_pref}.mapping");
        let (mapping_w, mapping_k) = if src.has_tensor(&format!("{mp}.weight_g")) {
            let g = src.load_f32(&format!("{mp}.weight_g"))?;
            let v = src.load_f32(&format!("{mp}.weight_v"))?;
            let sh = src.tensor_shape(&format!("{mp}.weight_v"))?;
            let out_ch = sh[0];
            let k = if sh.len() >= 3 { sh[2] } else { 1 };
            (fold_weight_norm(&g, &v, out_ch), k)
        } else if src.has_tensor(&format!("{mp}.parametrizations.weight.original0")) {
            let g = src.load_f32(&format!("{mp}.parametrizations.weight.original0"))?;
            let v = src.load_f32(&format!("{mp}.parametrizations.weight.original1"))?;
            let sh = src.tensor_shape(&format!("{mp}.parametrizations.weight.original1"))?;
            let out_ch = sh[0];
            let k = if sh.len() >= 3 { sh[2] } else { 1 };
            (fold_weight_norm(&g, &v, out_ch), k)
        } else {
            let w = src.load_f32(&format!("{mp}.weight"))?;
            let sh = src.tensor_shape(&format!("{mp}.weight"))?;
            let k = if sh.len() >= 3 { sh[2] } else { 1 };
            (w, k)
        };
        let mapping_b = src.load_f32(&format!("{mp}.bias")).unwrap_or_else(|_| vec![0.0f32; 512]);
        let out_ch = 512usize;
        let mapping_lin = if mapping_k == 1 {
            gpu_linear_from_f32(&mapping_w, Some(&mapping_b), out_ch, tdim, LinearFormat::F32)?
        } else {
            let kcin = mapping_k * tdim;
            let mut w_t = vec![0.0f32; out_ch * kcin];
            for o in 0..out_ch {
                for c in 0..tdim {
                    for kk in 0..mapping_k {
                        w_t[o * kcin + kk * tdim + c] = mapping_w[(o * tdim + c) * mapping_k + kk];
                    }
                }
            }
            gpu_linear_from_f32(&w_t, Some(&mapping_b), out_ch, kcin, LinearFormat::F32)?
        };
        Ok(Self {
            running_std,
            in_proj,
            new_tokens,
            layers,
            mapping_lin,
            mapping_k,
            tdim,
            num_heads,
            head_dim,
            is_diff,
            is_large,
        })
    }

    fn run_layer(&self, s: HipStream, sc: &mut GpuScratch, l: &SameLayer, h: &mut [f32], seq: usize, band: Option<usize>) -> Result<()> {
        let d = self.tdim;
        let u = l.pre_norm.apply_rows(h, seq, d);
        let qkv = sc.linear(s, &l.to_qkv, &u, seq)?;
        let a_out = if band.is_none() {
            let xq_ptr = GpuScratch::ensure(&mut sc.d_xq, seq * ((d + 31) / 32).max(1) * 40)?.ptr;
            let d_attn_ptr = GpuScratch::ensure(&mut sc.d_attn, seq * d * 4)?.ptr as *mut f32;
            let d_proj_ptr = GpuScratch::ensure(&mut sc.d_proj, seq * d * 4)?.ptr as *mut f32;
            if self.is_diff {
                let mut parts = split_chunks_last(&qkv, seq, 5, d);
                let mut k2 = parts.pop().unwrap();
                let mut q2 = parts.pop().unwrap();
                let v = parts.pop().unwrap();
                let mut k1 = parts.pop().unwrap();
                let mut q1 = parts.pop().unwrap();
                l.q_norm.apply_heads_inplace(&mut q1, self.num_heads, self.head_dim);
                l.q_norm.apply_heads_inplace(&mut q2, self.num_heads, self.head_dim);
                l.k_norm.apply_heads_inplace(&mut k1, self.num_heads, self.head_dim);
                l.k_norm.apply_heads_inplace(&mut k2, self.num_heads, self.head_dim);
                apply_partial_rope(&mut q1, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                apply_partial_rope(&mut q2, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                apply_partial_rope(&mut k1, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                apply_partial_rope(&mut k2, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                let dq1 = GpuScratch::upload_into(&mut sc.d_q1, s, &q1)? as *const f32;
                let dk1 = GpuScratch::upload_into(&mut sc.d_k1, s, &k1)? as *const f32;
                let dq2 = GpuScratch::upload_into(&mut sc.d_q2, s, &q2)? as *const f32;
                let dk2 = GpuScratch::upload_into(&mut sc.d_k2, s, &k2)? as *const f32;
                let dv = GpuScratch::upload_into(&mut sc.d_v, s, &v)? as *const f32;
                let d_attn2_ptr = GpuScratch::ensure(&mut sc.d_attn2, seq * d * 4)?.ptr as *mut f32;
                unsafe {
                    ops_ext::rad_flux_bidir_attn(s, dq1, dk1, dv, d_attn_ptr, seq as i32, self.num_heads as i32, self.head_dim as i32);
                    ops_ext::rad_flux_bidir_attn(s, dq2, dk2, dv, d_attn2_ptr, seq as i32, self.num_heads as i32, self.head_dim as i32);
                    ops_ext::rad_llm_scale_add(s, d_attn_ptr, d_attn2_ptr, -1.0, (seq * d) as i32, 1);
                }
            } else {
                let mut parts = split_chunks_last(&qkv, seq, 3, d);
                let v = parts.pop().unwrap();
                let mut k = parts.pop().unwrap();
                let mut q = parts.pop().unwrap();
                l.q_norm.apply_heads_inplace(&mut q, self.num_heads, self.head_dim);
                l.k_norm.apply_heads_inplace(&mut k, self.num_heads, self.head_dim);
                apply_partial_rope(&mut q, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                apply_partial_rope(&mut k, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                let dq = GpuScratch::upload_into(&mut sc.d_q1, s, &q)? as *const f32;
                let dk = GpuScratch::upload_into(&mut sc.d_k1, s, &k)? as *const f32;
                let dv = GpuScratch::upload_into(&mut sc.d_v, s, &v)? as *const f32;
                unsafe {
                    ops_ext::rad_flux_bidir_attn(s, dq, dk, dv, d_attn_ptr, seq as i32, self.num_heads as i32, self.head_dim as i32);
                }
            }
            l.to_out.matmul(s, d_attn_ptr, xq_ptr, d_proj_ptr, seq)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let mut out = vec![0.0f32; seq * d];
            let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
            dev_copy_to_host(sc.d_proj.as_ref().unwrap(), raw)?;
            out
        } else {
            let attn = if self.is_diff {
                let mut parts = split_chunks_last(&qkv, seq, 5, d);
                let mut k2 = parts.pop().unwrap();
                let mut q2 = parts.pop().unwrap();
                let v = parts.pop().unwrap();
                let mut k1 = parts.pop().unwrap();
                let mut q1 = parts.pop().unwrap();
                l.q_norm.apply_heads_inplace(&mut q1, self.num_heads, self.head_dim);
                l.q_norm.apply_heads_inplace(&mut q2, self.num_heads, self.head_dim);
                l.k_norm.apply_heads_inplace(&mut k1, self.num_heads, self.head_dim);
                l.k_norm.apply_heads_inplace(&mut k2, self.num_heads, self.head_dim);
                apply_partial_rope(&mut q1, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                apply_partial_rope(&mut q2, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                apply_partial_rope(&mut k1, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                apply_partial_rope(&mut k2, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                diff_sdpa_heads(&q1, &k1, &q2, &k2, &v, seq, seq, self.num_heads, self.head_dim, band)
            } else {
                let mut parts = split_chunks_last(&qkv, seq, 3, d);
                let v = parts.pop().unwrap();
                let mut k = parts.pop().unwrap();
                let mut q = parts.pop().unwrap();
                l.q_norm.apply_heads_inplace(&mut q, self.num_heads, self.head_dim);
                l.k_norm.apply_heads_inplace(&mut k, self.num_heads, self.head_dim);
                apply_partial_rope(&mut q, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                apply_partial_rope(&mut k, seq, self.num_heads, self.head_dim, &l.rope_inv_freq);
                sdpa_heads(&q, &k, &v, seq, seq, self.num_heads, self.head_dim, 0.0, band)
            };
            sc.linear(s, &l.to_out, &attn, seq)?
        };
        for i in 0..h.len() {
            h[i] += a_out[i];
        }
        let u2 = l.ff_norm.apply_rows(h, seq, d);
        let inner = l.ff_out.n_in;
        let f_out = if l.is_sinusoidal {
            let ag = sc.linear(s, &l.ff_in, &u2, seq)?;
            let mut act = vec![0.0f32; seq * inner];
            act.par_chunks_mut(inner).enumerate().for_each(|(ti, dst)| {
                let row = &ag[ti * 2 * inner..(ti + 1) * 2 * inner];
                let a = &row[..inner];
                let g = &row[inner..];
                for i in 0..inner {
                    dst[i] = a[i] * (std::f32::consts::PI * g[i]).sin();
                }
            });
            sc.linear(s, &l.ff_out, &act, seq)?
        } else {
            let max_k = d.max(inner);
            let du2_ptr = GpuScratch::upload_into(&mut sc.d_norm, s, &u2)? as *const f32;
            let xq_ptr = GpuScratch::ensure(&mut sc.d_xq, seq * ((max_k + 31) / 32).max(1) * 40)?.ptr;
            let d_ff_ptr = GpuScratch::ensure(&mut sc.d_ff, seq * 2 * inner * 4)?.ptr as *mut f32;
            let d_act_ptr = GpuScratch::ensure(&mut sc.d_act, seq * inner * 4)?.ptr as *mut f32;
            let d_proj_ptr = GpuScratch::ensure(&mut sc.d_proj, seq * d * 4)?.ptr as *mut f32;
            l.ff_in.matmul(s, du2_ptr, xq_ptr, d_ff_ptr, seq)?;
            unsafe {
                ops_ext::rad_flux_swiglu_split(s, d_ff_ptr, d_act_ptr, xq_ptr, inner as i32, seq as i32, 0);
            }
            l.ff_out.matmul(s, d_act_ptr, xq_ptr, d_proj_ptr, seq)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let mut out = vec![0.0f32; seq * d];
            let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
            dev_copy_to_host(sc.d_proj.as_ref().unwrap(), raw)?;
            out
        };
        for i in 0..h.len() {
            h[i] += f_out[i];
        }
        Ok(())
    }

    fn decode(&self, s: HipStream, sc: &mut GpuScratch, latents_tc: &[f32], t_frames: usize, target_samples: usize) -> Result<Vec<f32>> {
        let io = 256usize;
        let mut x = vec![0.0f32; t_frames * io];
        let rstd_len = self.running_std.len();
        for t in 0..t_frames {
            for c in 0..io {
                let s_val = if rstd_len == 1 {
                    self.running_std[0]
                } else if c < rstd_len {
                    self.running_std[c]
                } else {
                    1.0
                };
                x[t * io + c] = latents_tc[t * io + c] * s_val;
            }
        }
        let h_in = sc.linear(s, &self.in_proj, &x, t_frames)?;
        let d = self.tdim;
        let t_pad = if !self.is_large && (t_frames % 2 != 0) { t_frames + 1 } else { t_frames };
        let seq = t_pad * 17;
        let mut h = vec![0.0f32; seq * d];
        let nt_is_16 = self.new_tokens.len() == 16 * d;
        for t in 0..t_pad {
            if t < t_frames {
                h[(t * 17) * d..(t * 17 + 1) * d].copy_from_slice(&h_in[t * d..(t + 1) * d]);
            }
            for k in 0..16 {
                let dst = &mut h[(t * 17 + 1 + k) * d..(t * 17 + 2 + k) * d];
                if nt_is_16 {
                    dst.copy_from_slice(&self.new_tokens[k * d..(k + 1) * d]);
                } else {
                    dst.copy_from_slice(&self.new_tokens[..d]);
                }
            }
        }

        if self.is_large {
            for l in &self.layers {
                self.run_layer(s, sc, l, &mut h, seq, Some(17))?;
            }
        } else {
            let eff_chunk = 34usize;
            let mid = self.layers.len() / 2;
            let n_chunks = seq / eff_chunk;
            for l in &self.layers[..mid] {
                for ch in 0..n_chunks {
                    let c0 = ch * eff_chunk * d;
                    let c1 = (ch + 1) * eff_chunk * d;
                    self.run_layer(s, sc, l, &mut h[c0..c1], eff_chunk, None)?;
                }
            }
            let shift = 17usize;
            let mut h_sh = vec![0.0f32; (seq + 2 * shift) * d];
            h_sh[0..shift * d].copy_from_slice(&h[0..shift * d]);
            h_sh[shift * d..(shift + seq) * d].copy_from_slice(&h);
            h_sh[(shift + seq) * d..(seq + 2 * shift) * d].copy_from_slice(&h[(seq - shift) * d..seq * d]);
            let n_sh = (seq + 2 * shift) / eff_chunk;
            for l in &self.layers[mid..] {
                for ch in 0..n_sh {
                    let c0 = ch * eff_chunk * d;
                    let c1 = (ch + 1) * eff_chunk * d;
                    self.run_layer(s, sc, l, &mut h_sh[c0..c1], eff_chunk, None)?;
                }
            }
            h.copy_from_slice(&h_sh[shift * d..(shift + seq) * d]);
        }

        let n_out_toks = t_frames * 16;
        let mut feat = vec![0.0f32; n_out_toks * d];
        for t in 0..t_frames {
            for k in 0..16 {
                let src = &h[(t * 17 + 1 + k) * d..(t * 17 + 2 + k) * d];
                feat[(t * 16 + k) * d..(t * 16 + k + 1) * d].copy_from_slice(src);
            }
        }

        let mapped = if self.mapping_k == 1 {
            sc.linear(s, &self.mapping_lin, &feat, n_out_toks)?
        } else {
            let pad = self.mapping_k / 2;
            let kcin = self.mapping_k * d;
            let mut col = vec![0.0f32; n_out_toks * kcin];
            for t in 0..n_out_toks {
                for kk in 0..self.mapping_k {
                    let ti = t as isize + kk as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < n_out_toks {
                        let tu = ti as usize;
                        col[t * kcin + kk * d..t * kcin + (kk + 1) * d].copy_from_slice(&feat[tu * d..(tu + 1) * d]);
                    }
                }
            }
            sc.linear(s, &self.mapping_lin, &col, n_out_toks)?
        };

        let total_frames = n_out_toks * 256;
        let keep_frames = target_samples.min(total_frames);
        let mut stereo = vec![0.0f32; keep_frames * 2];
        for tok in 0..n_out_toks {
            let row = &mapped[tok * 512..(tok + 1) * 512];
            let base = tok * 256;
            if base >= keep_frames {
                break;
            }
            let lim = 256.min(keep_frames - base);
            for i in 0..lim {
                let l_samp = row[i].clamp(-1.0, 1.0);
                let r_samp = row[256 + i].clamp(-1.0, 1.0);
                stereo[(base + i) * 2] = l_samp;
                stereo[(base + i) * 2 + 1] = r_samp;
            }
        }
        Ok(stereo)
    }
}

pub struct StableAudio3Engine {
    pub cfg: AudioConfig,
    stream: HipStream,
    scratch: Mutex<GpuScratch>,
    text_enc: T5GemmaEncoder,
    pad_emb: Vec<f32>,
    dur_embed: GpuLinear,
    preprocess_conv: GpuLinear,
    postprocess_conv: GpuLinear,
    to_timestep_embed: Mlp2,
    to_cond_embed: Mlp2,
    to_global_embed: Mlp2,
    global_cond_embedder: Mlp2,
    project_in: GpuLinear,
    project_out: GpuLinear,
    memory_tokens: Vec<f32>,
    rope_inv_freq: Vec<f32>,
    blocks: Vec<DitBlock>,
    same: SameDecoder,
    embed_dim: usize,
    num_heads: usize,
    head_dim: usize,
    is_diff: bool,
    is_distilled: bool,
}

unsafe impl Send for StableAudio3Engine {}

fn find_sa3_files(base: &Path) -> Result<(PathBuf, PathBuf)> {
    let mut candidates = Vec::new();
    for dir in [base.to_path_buf(), base.join("checkpoints"), base.join("text_encoders")] {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) == Some("safetensors") {
                    candidates.push(p);
                }
            }
        }
    }
    candidates.sort();
    let mut main_ckpt: Option<PathBuf> = None;
    let mut text_ckpt: Option<PathBuf> = None;
    for p in &candidates {
        let name = p.file_name().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
        if name.contains("t5gemma") {
            text_ckpt = Some(p.clone());
        } else if name.contains("stable_audio_3") || name == "model.safetensors" {
            if main_ckpt.is_none() || (name.contains("medium") && !name.contains("base")) {
                main_ckpt = Some(p.clone());
            }
        }
    }
    if main_ckpt.is_none() || text_ckpt.is_none() {
        for p in &candidates {
            if let Ok(src) = WeightSource::open(p) {
                if main_ckpt.is_none() && src.has_tensor("model.model.transformer.project_in.weight") {
                    main_ckpt = Some(p.clone());
                }
                if text_ckpt.is_none() && src.has_tensor("model.encoder.embed_tokens.weight") {
                    text_ckpt = Some(p.clone());
                }
            }
        }
    }
    let mc = main_ckpt.ok_or_else(|| anyhow!("missing Stable Audio 3 checkpoint (.safetensors) in {}", base.display()))?;
    let tc = text_ckpt.ok_or_else(|| anyhow!("missing T5Gemma text encoder (t5gemma_b_b_ul2.safetensors) in {}", base.display()))?;
    Ok((mc, tc))
}

impl StableAudio3Engine {
    pub fn load(base: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let t0 = Instant::now();
        let (main_path, text_path) = find_sa3_files(base)?;
        let use_f32 = std::env::var("RAD_SA3_F32").map(|v| v == "1").unwrap_or(false);
        let fmt = if use_f32 { LinearFormat::F32 } else { LinearFormat::Q8_0 };
        let text_enc = T5GemmaEncoder::load(&text_path, fmt)?;
        let src = WeightSource::open(&main_path)?;

        let pad_emb = src.load_f32("conditioner.conditioners.prompt.padding_embedding")?;
        let dur_embed = load_lin(
            &src,
            "conditioner.conditioners.seconds_total.embedder.embedding.1.weight",
            Some("conditioner.conditioners.seconds_total.embedder.embedding.1.bias"),
            LinearFormat::F32,
        )?;
        let pre_w = src.load_f32("model.model.preprocess_conv.weight")?;
        let pre_b = if src.has_tensor("model.model.preprocess_conv.bias") { Some(src.load_f32("model.model.preprocess_conv.bias")?) } else { None };
        let preprocess_conv = gpu_linear_from_f32(&pre_w, pre_b.as_deref(), 256, 256, LinearFormat::F32)?;
        let post_w = src.load_f32("model.model.postprocess_conv.weight")?;
        let post_b = if src.has_tensor("model.model.postprocess_conv.bias") { Some(src.load_f32("model.model.postprocess_conv.bias")?) } else { None };
        let postprocess_conv = gpu_linear_from_f32(&post_w, post_b.as_deref(), 256, 256, LinearFormat::F32)?;

        let to_timestep_embed = Mlp2::load(&src, "model.model.to_timestep_embed", LinearFormat::F32)?;
        let to_cond_embed = Mlp2::load(&src, "model.model.to_cond_embed", fmt)?;
        let to_global_embed = Mlp2::load(&src, "model.model.to_global_embed", LinearFormat::F32)?;
        let global_cond_embedder = Mlp2::load(&src, "model.model.transformer.global_cond_embedder", LinearFormat::F32)?;

        let project_in = load_lin(&src, "model.model.transformer.project_in.weight", None, fmt)?;
        let project_out = load_lin(&src, "model.model.transformer.project_out.weight", None, fmt)?;
        let embed_dim = project_in.n_out;
        let head_dim = 64usize;
        let num_heads = embed_dim / head_dim;
        let memory_tokens = src.load_f32("model.model.transformer.memory_tokens")?;
        let rope_inv_freq = src.load_f32("model.model.transformer.rotary_pos_emb.inv_freq")?;

        let mut depth = 0usize;
        while src.has_tensor(&format!("model.model.transformer.layers.{depth}.self_attn.to_out.weight")) {
            depth += 1;
        }
        let qkv0_sh = src.tensor_shape("model.model.transformer.layers.0.self_attn.to_qkv.weight")?;
        let is_diff = qkv0_sh[0] == 5 * embed_dim;

        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let lp = format!("model.model.transformer.layers.{i}");
            let cross_norm_v = src.load_f32(&format!("{lp}.cross_attend_norm.gamma"))?;
            let cross_q_norm = src.load_f32(&format!("{lp}.cross_attn.q_norm.gamma"))?;
            let d_cross_q_norm = if cross_q_norm.len() == head_dim {
                Some(upload_f32(&cross_q_norm)?)
            } else {
                None
            };
            blocks.push(DitBlock {
                pre_norm: src.load_f32(&format!("{lp}.pre_norm.gamma"))?,
                d_cross_norm: upload_f32(&cross_norm_v)?,
                ff_norm: src.load_f32(&format!("{lp}.ff_norm.gamma"))?,
                to_scale_shift_gate: src.load_f32(&format!("{lp}.to_scale_shift_gate"))?,
                self_qkv: load_lin(&src, &format!("{lp}.self_attn.to_qkv.weight"), None, fmt)?,
                self_q_norm: src.load_f32(&format!("{lp}.self_attn.q_norm.gamma"))?,
                self_k_norm: src.load_f32(&format!("{lp}.self_attn.k_norm.gamma"))?,
                self_out: load_lin(&src, &format!("{lp}.self_attn.to_out.weight"), None, fmt)?,
                cross_q: load_lin(&src, &format!("{lp}.cross_attn.to_q.weight"), None, fmt)?,
                cross_kv: load_lin(&src, &format!("{lp}.cross_attn.to_kv.weight"), None, fmt)?,
                cross_q_norm,
                d_cross_q_norm,
                cross_k_norm: src.load_f32(&format!("{lp}.cross_attn.k_norm.gamma"))?,
                cross_out: load_lin(&src, &format!("{lp}.cross_attn.to_out.weight"), None, fmt)?,
                ff_in: load_lin_swapped_halves(&src, &format!("{lp}.ff.ff.0.proj.weight"), Some(&format!("{lp}.ff.ff.0.proj.bias")), fmt)?,
                ff_out: load_lin(&src, &format!("{lp}.ff.ff.2.weight"), Some(&format!("{lp}.ff.ff.2.bias")), fmt)?,
            });
        }
        let same = SameDecoder::load(&src, fmt)?;
        let fname = main_path.file_name().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
        let is_distilled = !fname.contains("base");

        cfg.arch = AudioArch::StableAudio3;
        cfg.modality = if fname.contains("sfx") { AudioModality::AudioSfx } else { AudioModality::Music };
        cfg.name = if embed_dim >= 1536 {
            "Stable-Audio-3-Medium".to_string()
        } else if fname.contains("sfx") {
            "Stable-Audio-3-Small-SFX".to_string()
        } else {
            "Stable-Audio-3-Small-Music".to_string()
        };
        cfg.sample_rate = 44100;
        cfg.channels = 2;
        cfg.frame_rate = 44100.0 / 4096.0;
        cfg.hidden_size = embed_dim;
        cfg.num_layers = depth;
        cfg.num_heads = num_heads;
        cfg.num_kv_heads = num_heads;
        cfg.head_dim = head_dim;
        cfg.latent_dim = 256;
        cfg.default_steps = if is_distilled { 8 } else { 50 };
        cfg.default_guidance = if is_distilled { 1.0 } else { 6.0 };

        eprintln!(
            "rad-audio {} ready in {:.2}s (D={}, L={}, H={}, diff={}, distilled={}, SAME-{}, fmt={:?})",
            cfg.name,
            t0.elapsed().as_secs_f64(),
            embed_dim,
            depth,
            num_heads,
            is_diff,
            is_distilled,
            if same.is_large { "L" } else { "S" },
            fmt
        );
        Ok(Self {
            cfg,
            stream,
            scratch: Mutex::new(GpuScratch::new()),
            text_enc,
            pad_emb,
            dur_embed,
            preprocess_conv,
            postprocess_conv,
            to_timestep_embed,
            to_cond_embed,
            to_global_embed,
            global_cond_embedder,
            project_in,
            project_out,
            memory_tokens,
            rope_inv_freq,
            blocks,
            same,
            embed_dim,
            num_heads,
            head_dim,
            is_diff,
            is_distilled,
        })
    }

    fn precompute_cross_kv(&self, sc: &mut GpuScratch, enc_hs: &[f32]) -> Result<Vec<(DevBuf, Option<DevBuf>, DevBuf)>> {
        let ctx = self.to_cond_embed.forward(self.stream, sc, enc_hs, 257)?;
        let d = self.embed_dim;
        let mut cache = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let kv = sc.linear(self.stream, &blk.cross_kv, &ctx, 257)?;
            if self.is_diff {
                let mut parts = split_chunks_last(&kv, 257, 3, d);
                let v = parts.pop().unwrap();
                let mut k2 = parts.pop().unwrap();
                let mut k1 = parts.pop().unwrap();
                apply_qk_rms_norm(&mut k1, &blk.cross_k_norm, 257, self.num_heads, self.head_dim, 1e-6);
                apply_qk_rms_norm(&mut k2, &blk.cross_k_norm, 257, self.num_heads, self.head_dim, 1e-6);
                cache.push((upload_f32(&k1)?, Some(upload_f32(&k2)?), upload_f32(&v)?));
            } else {
                let mut parts = split_chunks_last(&kv, 257, 2, d);
                let v = parts.pop().unwrap();
                let mut k1 = parts.pop().unwrap();
                apply_qk_rms_norm(&mut k1, &blk.cross_k_norm, 257, self.num_heads, self.head_dim, 1e-6);
                cache.push((upload_f32(&k1)?, None, upload_f32(&v)?));
            }
        }
        Ok(cache)
    }

    fn forward_dit(
        &self,
        sc: &mut GpuScratch,
        x_tc: &[f32],
        t_frames: usize,
        sigma: f32,
        global_proj: &[f32],
        cross_kv: &[(DevBuf, Option<DevBuf>, DevBuf)],
    ) -> Result<Vec<f32>> {
        let s = self.stream;
        let d = self.embed_dim;
        let ts_ff = expo_fourier_features(sigma, 256);
        let ts_emb = self.to_timestep_embed.forward(s, sc, &ts_ff, 1)?;
        let mut g_emb = vec![0.0f32; d];
        for i in 0..d {
            g_emb[i] = global_proj[i] + ts_emb[i];
        }
        let global_mod = self.global_cond_embedder.forward(s, sc, &g_emb, 1)?;

        let n_mem = self.memory_tokens.len() / d;
        let seq = n_mem + t_frames;
        let max_inner = self.blocks.first().map(|b| b.ff_out.n_in).unwrap_or(d * 4);
        let max_k = d.max(max_inner);
        let qkv_mult = if self.is_diff { 5 } else { 3 };
        let xq_ptr = GpuScratch::ensure(&mut sc.d_xq, seq * ((max_k + 31) / 32).max(1) * 40)?.ptr;
        let d_xtc_ptr = GpuScratch::upload_into(&mut sc.d_x, s, x_tc)? as *const f32;
        let d_xpre_ptr = GpuScratch::ensure(&mut sc.d_y, t_frames * 256 * 4)?.ptr as *mut f32;
        self.preprocess_conv.matmul(s, d_xtc_ptr, xq_ptr, d_xpre_ptr, t_frames)?;
        unsafe {
            ops::rad_vec_add(s, d_xpre_ptr, d_xtc_ptr, d_xpre_ptr, (t_frames * 256) as i32);
        }
        let d_h_buf = GpuScratch::ensure(&mut sc.d_h, seq * d * 4)?;
        if n_mem > 0 {
            let raw_mem = unsafe { std::slice::from_raw_parts(self.memory_tokens.as_ptr() as *const u8, n_mem * d * 4) };
            dev_copy_from(d_h_buf, raw_mem, Some(s))?;
        }
        let d_h_ptr = d_h_buf.ptr as *mut f32;
        let d_h_body = unsafe { d_h_ptr.add(n_mem * d) };
        self.project_in.matmul(s, d_xpre_ptr, xq_ptr, d_h_body, t_frames)?;

        let d_norm_ptr = GpuScratch::ensure(&mut sc.d_norm, seq * d * 4)?.ptr as *mut f32;
        let d_qkv_ptr = GpuScratch::ensure(&mut sc.d_qkv, seq * qkv_mult * d * 4)?.ptr as *mut f32;
        let d_attn_ptr = GpuScratch::ensure(&mut sc.d_attn, seq * d * 4)?.ptr as *mut f32;
        let d_attn2_ptr = GpuScratch::ensure(&mut sc.d_attn2, seq * d * 4)?.ptr as *mut f32;
        let d_proj_ptr = GpuScratch::ensure(&mut sc.d_proj, seq * d * 4)?.ptr as *mut f32;
        let d_ff_ptr = GpuScratch::ensure(&mut sc.d_ff, seq * 2 * max_inner * 4)?.ptr as *mut f32;
        let d_act_ptr = GpuScratch::ensure(&mut sc.d_act, seq * max_inner * 4)?.ptr as *mut f32;
        let d_q1_ptr = GpuScratch::ensure(&mut sc.d_q1, seq * d * 4)?.ptr as *mut f32;
        let d_q2_ptr = GpuScratch::ensure(&mut sc.d_q2, seq * d * 4)?.ptr as *mut f32;

        let mut mod_v = vec![0.0f32; 6 * d];
        let mut eff_g = vec![0.0f32; d];
        let mut gate_s = vec![0.0f32; d];
        let mut qkv_host = vec![0.0f32; seq * qkv_mult * d];

        for (bi, blk) in self.blocks.iter().enumerate() {
            for i in 0..6 * d {
                mod_v[i] = blk.to_scale_shift_gate[i] + global_mod[i];
            }
            let scale_a = &mod_v[0..d];
            let shift_a = &mod_v[d..2 * d];
            let gate_a = &mod_v[2 * d..3 * d];
            let scale_f = &mod_v[3 * d..4 * d];
            let shift_f = &mod_v[4 * d..5 * d];
            let gate_f = &mod_v[5 * d..6 * d];

            for i in 0..d {
                eff_g[i] = blk.pre_norm[i] * (1.0 + scale_a[i]);
            }
            let d_eg = GpuScratch::upload_into(&mut sc.d_vec0, s, &eff_g)? as *const f32;
            let d_sh = GpuScratch::upload_into(&mut sc.d_vec1, s, shift_a)? as *const f32;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_h_ptr, d_eg, d_norm_ptr, d as i32, seq as i32, 1e-6, 0.0);
                ops_ext::rad_llm_add_bias(s, d_norm_ptr, d_sh, d as i32, seq as i32);
            }
            blk.self_qkv.matmul(s, d_norm_ptr, xq_ptr, d_qkv_ptr, seq)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw_qkv = unsafe { std::slice::from_raw_parts_mut(qkv_host.as_mut_ptr() as *mut u8, qkv_host.len() * 4) };
            dev_copy_to_host(sc.d_qkv.as_ref().unwrap(), raw_qkv)?;
            if self.is_diff {
                let mut parts = split_chunks_last(&qkv_host, seq, 5, d);
                let mut k2 = parts.pop().unwrap();
                let mut q2 = parts.pop().unwrap();
                let v = parts.pop().unwrap();
                let mut k1 = parts.pop().unwrap();
                let mut q1 = parts.pop().unwrap();
                apply_qk_rms_norm(&mut q1, &blk.self_q_norm, seq, self.num_heads, self.head_dim, 1e-6);
                apply_qk_rms_norm(&mut q2, &blk.self_q_norm, seq, self.num_heads, self.head_dim, 1e-6);
                apply_qk_rms_norm(&mut k1, &blk.self_k_norm, seq, self.num_heads, self.head_dim, 1e-6);
                apply_qk_rms_norm(&mut k2, &blk.self_k_norm, seq, self.num_heads, self.head_dim, 1e-6);
                apply_partial_rope(&mut q1, seq, self.num_heads, self.head_dim, &self.rope_inv_freq);
                apply_partial_rope(&mut q2, seq, self.num_heads, self.head_dim, &self.rope_inv_freq);
                apply_partial_rope(&mut k1, seq, self.num_heads, self.head_dim, &self.rope_inv_freq);
                apply_partial_rope(&mut k2, seq, self.num_heads, self.head_dim, &self.rope_inv_freq);
                let dq1 = GpuScratch::upload_into(&mut sc.d_q1, s, &q1)? as *const f32;
                let dk1 = GpuScratch::upload_into(&mut sc.d_k1, s, &k1)? as *const f32;
                let dq2 = GpuScratch::upload_into(&mut sc.d_q2, s, &q2)? as *const f32;
                let dk2 = GpuScratch::upload_into(&mut sc.d_k2, s, &k2)? as *const f32;
                let dv = GpuScratch::upload_into(&mut sc.d_v, s, &v)? as *const f32;
                unsafe {
                    ops_ext::rad_flux_bidir_attn(s, dq1, dk1, dv, d_attn_ptr, seq as i32, self.num_heads as i32, self.head_dim as i32);
                    ops_ext::rad_flux_bidir_attn(s, dq2, dk2, dv, d_attn2_ptr, seq as i32, self.num_heads as i32, self.head_dim as i32);
                    ops_ext::rad_llm_scale_add(s, d_attn_ptr, d_attn2_ptr, -1.0, (seq * d) as i32, 1);
                }
            } else {
                let mut parts = split_chunks_last(&qkv_host, seq, 3, d);
                let v = parts.pop().unwrap();
                let mut k = parts.pop().unwrap();
                let mut q = parts.pop().unwrap();
                apply_qk_rms_norm(&mut q, &blk.self_q_norm, seq, self.num_heads, self.head_dim, 1e-6);
                apply_qk_rms_norm(&mut k, &blk.self_k_norm, seq, self.num_heads, self.head_dim, 1e-6);
                apply_partial_rope(&mut q, seq, self.num_heads, self.head_dim, &self.rope_inv_freq);
                apply_partial_rope(&mut k, seq, self.num_heads, self.head_dim, &self.rope_inv_freq);
                let dq = GpuScratch::upload_into(&mut sc.d_q1, s, &q)? as *const f32;
                let dk = GpuScratch::upload_into(&mut sc.d_k1, s, &k)? as *const f32;
                let dv = GpuScratch::upload_into(&mut sc.d_v, s, &v)? as *const f32;
                unsafe {
                    ops_ext::rad_flux_bidir_attn(s, dq, dk, dv, d_attn_ptr, seq as i32, self.num_heads as i32, self.head_dim as i32);
                }
            }
            blk.self_out.matmul(s, d_attn_ptr, xq_ptr, d_proj_ptr, seq)?;
            for i in 0..d {
                gate_s[i] = sigmoid(1.0 - gate_a[i]);
            }
            let d_ga = GpuScratch::upload_into(&mut sc.d_vec0, s, &gate_s)? as *const f32;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, d_h_ptr, d_proj_ptr, std::ptr::null(), d_ga, d as i32, seq as i32);
                ops_ext::rad_llm_rmsnorm(s, d_h_ptr, blk.d_cross_norm.ptr as *const f32, d_norm_ptr, d as i32, seq as i32, 1e-6, 0.0);
            }
            blk.cross_q.matmul(s, d_norm_ptr, xq_ptr, d_qkv_ptr, seq)?;
            let (ref d_ck1, ref d_ck2, ref d_cv) = cross_kv[bi];
            if self.is_diff {
                if let Some(ref d_qn) = blk.d_cross_q_norm {
                    unsafe {
                        ops_ext::rad_llm_q_gate_split(s, d_qkv_ptr, d_q1_ptr, d_q2_ptr, 1, d as i32, seq as i32);
                        ops_ext::rad_llm_rmsnorm(s, d_q1_ptr, d_qn.ptr as *const f32, d_q1_ptr, self.head_dim as i32, (seq * self.num_heads) as i32, 1e-6, 0.0);
                        ops_ext::rad_llm_rmsnorm(s, d_q2_ptr, d_qn.ptr as *const f32, d_q2_ptr, self.head_dim as i32, (seq * self.num_heads) as i32, 1e-6, 0.0);
                        ops_ext::rad_flux_cross_attn(s, d_q1_ptr, d_ck1.ptr as *const f32, d_cv.ptr as *const f32, d_attn_ptr, seq as i32, 257, self.num_heads as i32, self.head_dim as i32, 0);
                        ops_ext::rad_flux_cross_attn(s, d_q2_ptr, d_ck2.as_ref().unwrap().ptr as *const f32, d_cv.ptr as *const f32, d_attn2_ptr, seq as i32, 257, self.num_heads as i32, self.head_dim as i32, 0);
                        ops_ext::rad_llm_scale_add(s, d_attn_ptr, d_attn2_ptr, -1.0, (seq * d) as i32, 1);
                    }
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s); }
                    let mut cq_h = vec![0.0f32; seq * 2 * d];
                    let raw_cq = unsafe { std::slice::from_raw_parts_mut(cq_h.as_mut_ptr() as *mut u8, cq_h.len() * 4) };
                    dev_copy_to_host(sc.d_qkv.as_ref().unwrap(), raw_cq)?;
                    let mut parts = split_chunks_last(&cq_h, seq, 2, d);
                    let mut q2 = parts.pop().unwrap();
                    let mut q1 = parts.pop().unwrap();
                    apply_qk_rms_norm(&mut q1, &blk.cross_q_norm, seq, self.num_heads, self.head_dim, 1e-6);
                    apply_qk_rms_norm(&mut q2, &blk.cross_q_norm, seq, self.num_heads, self.head_dim, 1e-6);
                    let dq1 = GpuScratch::upload_into(&mut sc.d_q1, s, &q1)? as *const f32;
                    let dq2 = GpuScratch::upload_into(&mut sc.d_q2, s, &q2)? as *const f32;
                    unsafe {
                        ops_ext::rad_flux_cross_attn(s, dq1, d_ck1.ptr as *const f32, d_cv.ptr as *const f32, d_attn_ptr, seq as i32, 257, self.num_heads as i32, self.head_dim as i32, 0);
                        ops_ext::rad_flux_cross_attn(s, dq2, d_ck2.as_ref().unwrap().ptr as *const f32, d_cv.ptr as *const f32, d_attn2_ptr, seq as i32, 257, self.num_heads as i32, self.head_dim as i32, 0);
                        ops_ext::rad_llm_scale_add(s, d_attn_ptr, d_attn2_ptr, -1.0, (seq * d) as i32, 1);
                    }
                }
            } else if let Some(ref d_qn) = blk.d_cross_q_norm {
                unsafe {
                    ops_ext::rad_llm_rmsnorm(s, d_qkv_ptr, d_qn.ptr as *const f32, d_qkv_ptr, self.head_dim as i32, (seq * self.num_heads) as i32, 1e-6, 0.0);
                    ops_ext::rad_flux_cross_attn(s, d_qkv_ptr, d_ck1.ptr as *const f32, d_cv.ptr as *const f32, d_attn_ptr, seq as i32, 257, self.num_heads as i32, self.head_dim as i32, 0);
                }
            } else {
                unsafe { rad_hip::hipStreamSynchronize(s); }
                let mut q = vec![0.0f32; seq * d];
                let raw_q = unsafe { std::slice::from_raw_parts_mut(q.as_mut_ptr() as *mut u8, q.len() * 4) };
                dev_copy_to_host(sc.d_qkv.as_ref().unwrap(), raw_q)?;
                apply_qk_rms_norm(&mut q, &blk.cross_q_norm, seq, self.num_heads, self.head_dim, 1e-6);
                let dq = GpuScratch::upload_into(&mut sc.d_q1, s, &q)? as *const f32;
                unsafe {
                    ops_ext::rad_flux_cross_attn(s, dq, d_ck1.ptr as *const f32, d_cv.ptr as *const f32, d_attn_ptr, seq as i32, 257, self.num_heads as i32, self.head_dim as i32, 0);
                }
            }
            blk.cross_out.matmul(s, d_attn_ptr, xq_ptr, d_proj_ptr, seq)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, d_h_ptr, d_proj_ptr, d as i32, seq as i32);
            }

            for i in 0..d {
                eff_g[i] = blk.ff_norm[i] * (1.0 + scale_f[i]);
            }
            let d_egf = GpuScratch::upload_into(&mut sc.d_vec0, s, &eff_g)? as *const f32;
            let d_shf = GpuScratch::upload_into(&mut sc.d_vec1, s, shift_f)? as *const f32;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_h_ptr, d_egf, d_norm_ptr, d as i32, seq as i32, 1e-6, 0.0);
                ops_ext::rad_llm_add_bias(s, d_norm_ptr, d_shf, d as i32, seq as i32);
            }
            blk.ff_in.matmul(s, d_norm_ptr, xq_ptr, d_ff_ptr, seq)?;
            let inner = blk.ff_out.n_in;
            unsafe {
                ops_ext::rad_flux_swiglu_split(s, d_ff_ptr, d_act_ptr, xq_ptr, inner as i32, seq as i32, 0);
            }
            blk.ff_out.matmul(s, d_act_ptr, xq_ptr, d_proj_ptr, seq)?;
            for i in 0..d {
                gate_s[i] = sigmoid(1.0 - gate_f[i]);
            }
            let d_gf = GpuScratch::upload_into(&mut sc.d_vec0, s, &gate_s)? as *const f32;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, d_h_ptr, d_proj_ptr, std::ptr::null(), d_gf, d as i32, seq as i32);
            }
        }

        let d_outp_ptr = GpuScratch::ensure(&mut sc.d_x, t_frames * 256 * 4)?.ptr as *mut f32;
        let d_post_ptr = GpuScratch::ensure(&mut sc.d_y, t_frames * 256 * 4)?.ptr as *mut f32;
        self.project_out.matmul(s, d_h_body, xq_ptr, d_outp_ptr, t_frames)?;
        self.postprocess_conv.matmul(s, d_outp_ptr, xq_ptr, d_post_ptr, t_frames)?;
        unsafe {
            ops::rad_vec_add(s, d_post_ptr, d_outp_ptr, d_post_ptr, (t_frames * 256) as i32);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut out_post = vec![0.0f32; t_frames * 256];
        let raw_out = unsafe { std::slice::from_raw_parts_mut(out_post.as_mut_ptr() as *mut u8, out_post.len() * 4) };
        dev_copy_to_host(sc.d_y.as_ref().unwrap(), raw_out)?;
        Ok(out_post)
    }

    pub fn generate(&self, params: &StableAudio3Params<'_>) -> Result<(Vec<f32>, usize)> {
        let dur = params.duration_seconds.clamp(1.0, 384.0);
        let target_samples = ((dur * 44100.0).round() as usize).max(4096);
        let t_frames = (target_samples + 4095) / 4096;
        let steps = if params.steps > 0 { params.steps } else { self.cfg.default_steps };
        let cfg_scale = if self.is_distilled { 1.0 } else { params.guidance_scale.max(1.0) };

        let mut sc = self.scratch.lock().map_err(|_| anyhow!("sa3 scratch poisoned"))?;
        let prompt_256 = self.text_enc.encode_prompt(self.stream, &mut sc, params.prompt, &self.pad_emb)?;
        let dur_norm = dur / 384.0;
        let dur_ff = expo_fourier_features(dur_norm, 256);
        let dur_emb = sc.linear(self.stream, &self.dur_embed, &dur_ff, 1)?;
        let mut enc_hs = vec![0.0f32; 257 * 768];
        enc_hs[..256 * 768].copy_from_slice(&prompt_256);
        enc_hs[256 * 768..].copy_from_slice(&dur_emb);

        let global_proj = self.to_global_embed.forward(self.stream, &mut sc, &dur_emb, 1)?;
        let cross_kv = self.precompute_cross_kv(&mut sc, &enc_hs)?;
        let uncond_kv = if cfg_scale > 1.001 {
            let mut u_hs = vec![0.0f32; 257 * 768];
            for i in 0..256 {
                u_hs[i * 768..(i + 1) * 768].copy_from_slice(&self.pad_emb);
            }
            u_hs[256 * 768..].copy_from_slice(&dur_emb);
            Some(self.precompute_cross_kv(&mut sc, &u_hs)?)
        } else {
            None
        };

        let sigmas = sa3_logsnr_sigmas(steps);
        let mut rng = Rng64::new(params.seed);
        let mut latents = vec![0.0f32; t_frames * 256];
        for v in &mut latents {
            *v = rng.randn();
        }

        for k in 0..steps {
            let sigma = sigmas[k];
            let sigma_next = sigmas[k + 1];
            let v_cond = self.forward_dit(&mut sc, &latents, t_frames, sigma, &global_proj, &cross_kv)?;
            let v = if let Some(ref ukv) = uncond_kv {
                let v_uncond = self.forward_dit(&mut sc, &latents, t_frames, sigma, &global_proj, ukv)?;
                let mut guided = vec![0.0f32; v_cond.len()];
                for i in 0..guided.len() {
                    guided[i] = v_uncond[i] + cfg_scale * (v_cond[i] - v_uncond[i]);
                }
                guided
            } else {
                v_cond
            };
            if self.is_distilled {
                let mut denoised = vec![0.0f32; latents.len()];
                for i in 0..latents.len() {
                    denoised[i] = latents[i] - sigma * v[i];
                }
                pingpong_step(&mut latents, &denoised, sigma, sigma_next, params.seed.wrapping_add(k as u64 + 1));
            } else {
                let dt = sigma_next - sigma;
                for i in 0..latents.len() {
                    latents[i] += dt * v[i];
                }
            }
        }

        let stereo = self.same.decode(self.stream, &mut sc, &latents, t_frames, target_samples)?;
        Ok((stereo, t_frames))
    }
}

pub fn sa3_logsnr_sigmas(steps: usize) -> Vec<f32> {
    let n = steps.max(1);
    let logsnr_min = -6.2f64;
    let logsnr_max = 2.0f64;
    let mut out = Vec::with_capacity(n + 1);
    for k in 0..=n {
        if k == 0 {
            out.push(1.0f32);
        } else if k == n {
            out.push(0.0f32);
        } else {
            let t = 1.0 - (k as f64) / (n as f64);
            let logsnr = logsnr_max - t * (logsnr_max - logsnr_min);
            out.push((1.0 / (1.0 + logsnr.exp())) as f32);
        }
    }
    out
}
