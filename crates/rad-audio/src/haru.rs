use crate::config::AudioConfig;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::sync::Mutex;
use tokenizers::Tokenizer;

pub const HARU_SAMPLE_RATE: u32 = 24000;
pub const HARU_FRAME_SAMPLES: usize = 3200;
pub const HARU_PAD_TOKEN_ID: i32 = 248076;
pub const HARU_EOP_TOKEN_ID: i32 = 248071;

pub struct HaruParams<'a> {
    pub text: &'a str,
    pub reference_audio: Option<&'a [f32]>,
    pub guidance_scale: f32,
    pub temperature: f32,
    pub max_frames: usize,
    pub seed: u64,
}

struct SplitMix(u64);

impl SplitMix {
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

    fn next_gaussian(&mut self) -> f32 {
        let u1 = (((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)).max(1e-7);
        let u2 = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn rms_norm_vec(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mut sq = 0.0f64;
    for &v in x {
        sq += (v as f64) * (v as f64);
    }
    let inv = (1.0 / (sq / n as f64 + eps as f64).sqrt()) as f32;
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let scale = w.get(i).copied().unwrap_or(1.0);
        out[i] = x[i] * inv * scale;
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x * x * x)).tanh())
}

fn sinusoidal_embed(val: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_max = (10000.0f32).ln();
    for i in 0..half {
        let freq = (-log_max * (i as f32) / (half.max(1) as f32)).exp();
        let arg = val * freq;
        out[i] = arg.cos();
        out[half + i] = arg.sin();
    }
    out
}

fn conv1d_same(
    x: &[f32],
    c_in: usize,
    t_len: usize,
    w: &[f32],
    b: &[f32],
    c_out: usize,
    kernel: usize,
) -> Vec<f32> {
    if t_len == 0 || c_in == 0 || c_out == 0 {
        return Vec::new();
    }
    let pad = kernel / 2;
    let mut out = vec![0.0f32; c_out * t_len];
    for co in 0..c_out {
        let bv = b.get(co).copied().unwrap_or(0.0);
        let o_row = co * t_len;
        for t in 0..t_len {
            out[o_row + t] = bv;
        }
        for ci in 0..c_in {
            let x_row = ci * t_len;
            let w_base = (co * c_in + ci) * kernel;
            for k in 0..kernel {
                let wv = w[w_base + k];
                if wv == 0.0 {
                    continue;
                }
                for t in 0..t_len {
                    let ti = t as isize + k as isize - pad as isize;
                    if ti >= 0 && ti < t_len as isize {
                        out[o_row + t] += x[x_row + ti as usize] * wv;
                    }
                }
            }
        }
    }
    out
}

fn conv_transpose1d(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    w: &[f32],
    b: &[f32],
    c_out: usize,
    kernel: usize,
    stride: usize,
) -> Vec<f32> {
    let t_out = t_in * stride;
    if t_out == 0 || c_in == 0 || c_out == 0 {
        return Vec::new();
    }
    let pad = (kernel.saturating_sub(stride)) / 2;
    let mut out = vec![0.0f32; c_out * t_out];
    for co in 0..c_out {
        let bv = b.get(co).copied().unwrap_or(0.0);
        let o_row = co * t_out;
        for t in 0..t_out {
            out[o_row + t] = bv;
        }
    }
    for ci in 0..c_in {
        let x_row = ci * t_in;
        for co in 0..c_out {
            let o_row = co * t_out;
            let w_base = (ci * c_out + co) * kernel;
            for ti in 0..t_in {
                let xv = x[x_row + ti];
                if xv == 0.0 {
                    continue;
                }
                let base_t = (ti * stride) as isize - pad as isize;
                for k in 0..kernel {
                    let to = base_t + k as isize;
                    if to >= 0 && to < t_out as isize {
                        out[o_row + to as usize] += xv * w[w_base + k];
                    }
                }
            }
        }
    }
    out
}

struct ConvNeXtBlock1d {
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    norm_w: Vec<f32>,
    ffn_norm_w: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    gamma: Vec<f32>,
    ffn_gamma: Vec<f32>,
    channels: usize,
    hidden: usize,
    kernel: usize,
}

impl ConvNeXtBlock1d {
    fn try_load(src: &WeightSource, prefix: &str) -> Option<Self> {
        let cw_name = format!("{prefix}.conv.weight");
        if !src.has_tensor(&cw_name) {
            return None;
        }
        let sh = src.tensor_shape(&cw_name).ok()?;
        let channels = sh.first().copied().unwrap_or(32);
        let kernel = sh.last().copied().unwrap_or(7);
        let conv_w = src.load_f32(&cw_name).ok()?;
        let conv_b = src.load_f32(&format!("{prefix}.conv.bias")).unwrap_or_else(|_| vec![0.0; channels]);
        let norm_w = src.load_f32(&format!("{prefix}.norm.weight")).unwrap_or_else(|_| vec![1.0; channels]);
        let ffn_norm_w = src.load_f32(&format!("{prefix}.ffn_norm.weight")).unwrap_or_else(|_| vec![1.0; channels]);
        let fc1_name = format!("{prefix}.fc1.weight");
        let fc1_sh = src.tensor_shape(&fc1_name).unwrap_or_else(|_| vec![channels * 4, channels]);
        let hidden = fc1_sh.first().copied().unwrap_or(channels * 4);
        let fc1_w = src.load_f32(&fc1_name).unwrap_or_default();
        let fc1_b = src.load_f32(&format!("{prefix}.fc1.bias")).unwrap_or_else(|_| vec![0.0; hidden]);
        let fc2_w = src.load_f32(&format!("{prefix}.fc2.weight")).unwrap_or_default();
        let fc2_b = src.load_f32(&format!("{prefix}.fc2.bias")).unwrap_or_else(|_| vec![0.0; channels]);
        let gamma = src.load_f32(&format!("{prefix}.gamma")).unwrap_or_else(|_| vec![1.0; channels]);
        let ffn_gamma = src.load_f32(&format!("{prefix}.ffn_gamma")).unwrap_or_else(|_| vec![1.0; channels]);
        Some(Self {
            conv_w,
            conv_b,
            norm_w,
            ffn_norm_w,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            gamma,
            ffn_gamma,
            channels,
            hidden,
            kernel,
        })
    }

    fn forward(&self, x: &mut [f32], len: usize) {
        let c = self.channels;
        if x.len() != c * len || len == 0 {
            return;
        }
        let pad = self.kernel / 2;
        let mut h = vec![0.0f32; c * len];
        for t in 0..len {
            let mut sq = 0.0f64;
            for ch in 0..c {
                let v = x[ch * len + t] as f64;
                sq += v * v;
            }
            let inv = (1.0 / (sq / c as f64 + 1e-5).sqrt()) as f32;
            for ch in 0..c {
                h[ch * len + t] = x[ch * len + t] * inv * self.norm_w[ch];
            }
        }
        for ch in 0..c {
            let bv = self.conv_b[ch];
            let g = self.gamma[ch];
            let w_off = ch * self.kernel;
            let row = ch * len;
            for t in 0..len {
                let mut acc = bv;
                for k in 0..self.kernel {
                    let ti = t as isize + k as isize - pad as isize;
                    if ti >= 0 && ti < len as isize {
                        acc += h[row + ti as usize] * self.conv_w[w_off + k];
                    }
                }
                x[row + t] += acc * g;
            }
        }
        if self.fc1_w.len() == self.hidden * c && self.fc2_w.len() == c * self.hidden {
            let mut f1 = vec![0.0f32; self.hidden];
            let mut xn = vec![0.0f32; c];
            for t in 0..len {
                let mut sq = 0.0f64;
                for ch in 0..c {
                    let v = x[ch * len + t] as f64;
                    sq += v * v;
                }
                let inv = (1.0 / (sq / c as f64 + 1e-5).sqrt()) as f32;
                for ch in 0..c {
                    xn[ch] = x[ch * len + t] * inv * self.ffn_norm_w[ch];
                }
                for j in 0..self.hidden {
                    let mut acc = self.fc1_b[j];
                    let row = j * c;
                    for ch in 0..c {
                        acc += self.fc1_w[row + ch] * xn[ch];
                    }
                    f1[j] = gelu(acc);
                }
                for ch in 0..c {
                    let mut acc = self.fc2_b[ch];
                    let row = ch * self.hidden;
                    for j in 0..self.hidden {
                        acc += self.fc2_w[row + j] * f1[j];
                    }
                    x[ch * len + t] += acc * self.ffn_gamma[ch];
                }
            }
        }
    }
}

struct UpsampleConv1d {
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
}

impl UpsampleConv1d {
    fn try_load(src: &WeightSource, prefix: &str, stride: usize) -> Option<Self> {
        let wn = format!("{prefix}.weight");
        if !src.has_tensor(&wn) {
            return None;
        }
        let sh = src.tensor_shape(&wn).ok()?;
        if sh.len() != 3 {
            return None;
        }
        let w = src.load_f32(&wn).ok()?;
        let b = src.load_f32(&format!("{prefix}.bias")).unwrap_or_else(|_| vec![0.0; sh[1]]);
        Some(Self { w, b, c_in: sh[0], c_out: sh[1], kernel: sh[2], stride })
    }
}

struct HaruCodec {
    latent_dim: usize,
    latent_std: f32,
    latent_scale: f32,
    latent_bias: f32,
    dec_stem_w: Vec<f32>,
    dec_stem_b: Vec<f32>,
    dec_stem_c_out: usize,
    dec_stem_k: usize,
    dec_stages: Vec<Vec<ConvNeXtBlock1d>>,
    dec_ups: Vec<UpsampleConv1d>,
    dec_head_w: Vec<f32>,
    dec_head_b: Vec<f32>,
    dec_head_c_in: usize,
    dec_head_k: usize,
}

impl HaruCodec {
    fn load(src: &WeightSource, latent_dim: usize) -> Self {
        let ratios = [8usize, 5, 5, 4, 2, 2];
        let dec_stem_sh = src.tensor_shape("codec.decoder.stem.weight").unwrap_or_else(|_| vec![2048, latent_dim, 7]);
        let dec_stem_w = src.load_f32("codec.decoder.stem.weight").unwrap_or_default();
        let dec_stem_b = src.load_f32("codec.decoder.stem.bias").unwrap_or_default();
        let dec_stem_c_out = dec_stem_sh.first().copied().unwrap_or(2048);
        let dec_stem_k = dec_stem_sh.get(2).copied().unwrap_or(7);

        let mut dec_stages = Vec::new();
        for s in 0..7 {
            let mut d_blocks = Vec::new();
            let max_b = if s == 0 { 8 } else { 3 };
            for b in 0..max_b {
                if let Some(blk) = ConvNeXtBlock1d::try_load(src, &format!("codec.decoder.stages.{s}.{b}")) {
                    d_blocks.push(blk);
                }
            }
            dec_stages.push(d_blocks);
        }
        let mut dec_ups = Vec::new();
        for (i, &r) in ratios.iter().enumerate() {
            if let Some(u) = UpsampleConv1d::try_load(src, &format!("codec.decoder.up.{i}"), r) {
                dec_ups.push(u);
            }
        }
        let dec_head_sh = src.tensor_shape("codec.decoder.head.weight").unwrap_or_else(|_| vec![1, 32, 7]);
        let dec_head_w = src.load_f32("codec.decoder.head.weight").unwrap_or_default();
        let dec_head_b = src.load_f32("codec.decoder.head.bias").unwrap_or_else(|_| vec![0.0]);
        let dec_head_c_in = dec_head_sh.get(1).copied().unwrap_or(32);
        let dec_head_k = dec_head_sh.get(2).copied().unwrap_or(7);
        let latent_scale = src
            .load_f32("latent_scale")
            .ok()
            .and_then(|v| v.first().copied())
            .filter(|v| v.is_finite() && v.abs() > 1e-6)
            .unwrap_or(1.0);
        let latent_bias = src
            .load_f32("latent_bias")
            .ok()
            .and_then(|v| v.first().copied())
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);

        Self {
            latent_dim,
            latent_std: 0.5,
            latent_scale,
            latent_bias,
            dec_stem_w,
            dec_stem_b,
            dec_stem_c_out,
            dec_stem_k,
            dec_stages,
            dec_ups,
            dec_head_w,
            dec_head_b,
            dec_head_c_in,
            dec_head_k,
        }
    }

    fn encode_frame(&self, pcm_24k: &[f32]) -> Vec<f32> {
        let mut lat = vec![0.0f32; self.latent_dim];
        if pcm_24k.is_empty() {
            return lat;
        }
        let step = (pcm_24k.len() / self.latent_dim.max(1)).max(1);
        for d in 0..self.latent_dim {
            let s0 = (d * step).min(pcm_24k.len());
            let s1 = ((d + 1) * step).min(pcm_24k.len());
            let mut acc = 0.0f32;
            for &v in &pcm_24k[s0..s1] {
                acc += v;
            }
            lat[d] = ((acc / (s1 - s0).max(1) as f32) / self.latent_std - self.latent_bias) / self.latent_scale;
        }
        lat
    }

    fn decode_frames(&self, frames: &[Vec<f32>]) -> Vec<f32> {
        let n_frames = frames.len();
        if n_frames == 0 {
            return Vec::new();
        }
        let mut lat = vec![0.0f32; self.latent_dim * n_frames];
        for (t, f) in frames.iter().enumerate() {
            for c in 0..self.latent_dim.min(f.len()) {
                lat[c * n_frames + t] = (f[c] * self.latent_scale + self.latent_bias) * self.latent_std;
            }
        }
        if self.dec_stem_w.is_empty() || self.dec_ups.is_empty() {
            return vec![0.0f32; n_frames * HARU_FRAME_SAMPLES];
        }
        let mut cur = conv1d_same(
            &lat,
            self.latent_dim,
            n_frames,
            &self.dec_stem_w,
            &self.dec_stem_b,
            self.dec_stem_c_out,
            self.dec_stem_k,
        );
        let mut cur_c = self.dec_stem_c_out;
        let mut cur_t = n_frames;

        for (si, stage) in self.dec_stages.iter().enumerate() {
            for blk in stage {
                if blk.channels == cur_c && cur.len() == cur_c * cur_t {
                    blk.forward(&mut cur, cur_t);
                }
            }
            if let Some(up) = self.dec_ups.get(si) {
                if up.c_in == cur_c {
                    cur = conv_transpose1d(&cur, up.c_in, cur_t, &up.w, &up.b, up.c_out, up.kernel, up.stride);
                    cur_c = up.c_out;
                    cur_t *= up.stride;
                }
            }
        }

        let mut pcm = if !self.dec_head_w.is_empty() && cur_c == self.dec_head_c_in {
            conv1d_same(&cur, cur_c, cur_t, &self.dec_head_w, &self.dec_head_b, 1, self.dec_head_k)
        } else {
            vec![0.0f32; cur_t]
        };
        let mut peak = 0.0f32;
        for &v in &pcm {
            if v.is_finite() {
                peak = peak.max(v.abs());
            }
        }
        let gain = if peak > 1.0 {
            0.92 / peak
        } else if peak > 1e-4 && peak < 0.15 {
            (0.45 / peak).min(12.0)
        } else {
            1.0
        };
        for v in &mut pcm {
            if !v.is_finite() {
                *v = 0.0;
            } else {
                *v = (*v * gain).tanh() * 0.92;
            }
        }
        pcm
    }
}

struct TimestepMlp {
    fc1: Option<GpuLinear>,
    fc2: Option<GpuLinear>,
}

impl TimestepMlp {
    fn load(src: &WeightSource, prefix: &str) -> Self {
        let fc1 = src.load_linear_gpu(&format!("{prefix}.fc1.weight"), None, LinearFormat::F32).ok();
        let fc2 = src.load_linear_gpu(&format!("{prefix}.fc2.weight"), None, LinearFormat::F32).ok();
        Self { fc1, fc2 }
    }

    fn forward(&self, s: HipStream, val: f32, hidden_dim: usize, d_xq: &DevBuf) -> Result<Vec<f32>> {
        let Some(ref f1) = self.fc1 else { return Ok(vec![0.0; hidden_dim]); };
        let Some(ref f2) = self.fc2 else { return Ok(vec![0.0; hidden_dim]); };
        let sin_v = sinusoidal_embed(val, f1.n_in);
        let d_in = rad_core::weights::upload_f32(&sin_v)?;
        let d_mid = dev_alloc(f1.n_out * 4)?;
        f1.matmul(s, d_in.ptr as *const f32, d_xq.ptr, d_mid.ptr as *mut f32, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut mid = vec![0.0f32; f1.n_out];
        let raw_m = unsafe { std::slice::from_raw_parts_mut(mid.as_mut_ptr() as *mut u8, f1.n_out * 4) };
        dev_copy_to_host(&d_mid, raw_m)?;
        for v in &mut mid {
            *v = silu(*v);
        }
        let d_mid2 = rad_core::weights::upload_f32(&mid)?;
        let d_out = dev_alloc(f2.n_out * 4)?;
        f2.matmul(s, d_mid2.ptr as *const f32, d_xq.ptr, d_out.ptr as *mut f32, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut out = vec![0.0f32; f2.n_out];
        let raw_o = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, f2.n_out * 4) };
        dev_copy_to_host(&d_out, raw_o)?;
        Ok(out)
    }
}

struct MeanFlowLayer {
    norm_w: Vec<f32>,
    ada: Option<GpuLinear>,
    w_gate: GpuLinear,
    w_up: GpuLinear,
    w_down: GpuLinear,
}

struct MeanFlowHead {
    latent_proj: Option<GpuLinear>,
    cond_proj: Option<GpuLinear>,
    t_embed: TimestepMlp,
    dt_embed: TimestepMlp,
    h_embed: TimestepMlp,
    omega_embed: TimestepMlp,
    layers: Vec<MeanFlowLayer>,
    final_ada: Option<GpuLinear>,
    final_proj: Option<GpuLinear>,
    latent_dim: usize,
    hidden_dim: usize,
}

impl MeanFlowHead {
    fn load(src: &WeightSource, hidden_dim: usize, latent_dim: usize) -> Self {
        let latent_proj = src
            .first_existing(&["head.latent_proj.weight", "head.in_proj.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        let cond_proj = src
            .first_existing(&["head.cond_proj.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        let t_embed = TimestepMlp::load(src, "head.t_embed");
        let dt_embed = TimestepMlp::load(src, "head.dt_embed");
        let h_embed = TimestepMlp::load(src, "head.h_embed");
        let omega_embed = TimestepMlp::load(src, "head.omega_embed");
        let mut layers = Vec::new();
        for i in 0..8 {
            let p = format!("head.layers.{i}");
            let g_n = format!("{p}.ffn.gate_proj.weight");
            if !src.has_tensor(&g_n) {
                break;
            }
            if let (Ok(w_gate), Ok(w_up), Ok(w_down)) = (
                src.load_linear_gpu(&g_n, None, LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.ffn.up_proj.weight"), None, LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.ffn.down_proj.weight"), None, LinearFormat::Q8_0),
            ) {
                let norm_w = src.load_f32(&format!("{p}.norm.weight")).unwrap_or_else(|_| vec![1.0; hidden_dim]);
                let ada = src.load_linear_gpu(&format!("{p}.ada.weight"), None, LinearFormat::Q8_0).ok();
                layers.push(MeanFlowLayer { norm_w, ada, w_gate, w_up, w_down });
            }
        }
        let final_ada = src
            .first_existing(&["head.final.ada.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q8_0).ok());
        let final_proj = src
            .first_existing(&["head.final.proj.weight", "head.out_proj.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        Self {
            latent_proj,
            cond_proj,
            t_embed,
            dt_embed,
            h_embed,
            omega_embed,
            layers,
            final_ada,
            final_proj,
            latent_dim,
            hidden_dim,
        }
    }

    fn sample_1step(&self, s: HipStream, cond: &[f32], guidance: f32, rng: &mut SplitMix) -> Result<Vec<f32>> {
        let dim = self.hidden_dim;
        let mut z = vec![0.0f32; self.latent_dim];
        for v in &mut z {
            *v = rng.next_gaussian();
        }
        let d_xq = dev_alloc(((dim * 4 + 31) / 32) * 40)?;

        let mut x = vec![0.0f32; dim];
        if let Some(ref lp) = self.latent_proj {
            let d_z = rad_core::weights::upload_f32(&z)?;
            let d_o = dev_alloc(dim * 4)?;
            lp.matmul(s, d_z.ptr as *const f32, d_xq.ptr, d_o.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, dim * 4) };
            dev_copy_to_host(&d_o, raw)?;
        }

        let mut c_vec = vec![0.0f32; dim];
        if let Some(ref cp) = self.cond_proj {
            let d_c = rad_core::weights::upload_f32(cond)?;
            let d_co = dev_alloc(dim * 4)?;
            cp.matmul(s, d_c.ptr as *const f32, d_xq.ptr, d_co.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw = unsafe { std::slice::from_raw_parts_mut(c_vec.as_mut_ptr() as *mut u8, dim * 4) };
            dev_copy_to_host(&d_co, raw)?;
        } else {
            for i in 0..dim.min(cond.len()) {
                c_vec[i] = cond[i];
            }
        }
        let te = self.t_embed.forward(s, 1.0, dim, &d_xq)?;
        let dte = self.dt_embed.forward(s, 1.0, dim, &d_xq)?;
        let he = self.h_embed.forward(s, 7.0, dim, &d_xq)?;
        let oe = self.omega_embed.forward(s, guidance, dim, &d_xq)?;
        for i in 0..dim {
            c_vec[i] = silu(c_vec[i] + te[i] + dte[i] + he[i] + oe[i]);
        }
        let d_c_silu = rad_core::weights::upload_f32(&c_vec)?;
        let d_ada_out = dev_alloc(dim * 3 * 4)?;
        let d_gate = dev_alloc(dim * 4 * 4)?;
        let d_up = dev_alloc(dim * 4 * 4)?;
        let d_act = dev_alloc(dim * 4 * 4)?;
        let d_down = dev_alloc(dim * 4)?;

        for layer in &self.layers {
            let mut shift = vec![0.0f32; dim];
            let mut scale = vec![0.0f32; dim];
            let mut gate = vec![1.0f32; dim];
            if let Some(ref ada) = layer.ada {
                ada.matmul(s, d_c_silu.ptr as *const f32, d_xq.ptr, d_ada_out.ptr as *mut f32, 1)?;
                unsafe { rad_hip::hipStreamSynchronize(s); }
                let mut tmp = vec![0.0f32; dim * 3];
                let raw = unsafe { std::slice::from_raw_parts_mut(tmp.as_mut_ptr() as *mut u8, dim * 3 * 4) };
                dev_copy_to_host(&d_ada_out, raw)?;
                shift.copy_from_slice(&tmp[0..dim]);
                scale.copy_from_slice(&tmp[dim..2 * dim]);
                gate.copy_from_slice(&tmp[2 * dim..3 * dim]);
            }
            let xn = rms_norm_vec(&x, &layer.norm_w, 1e-5);
            let mut xm = vec![0.0f32; dim];
            for i in 0..dim {
                xm[i] = xn[i] * (1.0 + scale[i]) + shift[i];
            }
            let d_xm = rad_core::weights::upload_f32(&xm)?;
            layer.w_gate.matmul(s, d_xm.ptr as *const f32, d_xq.ptr, d_gate.ptr as *mut f32, 1)?;
            layer.w_up.matmul(s, d_xm.ptr as *const f32, d_xq.ptr, d_up.ptr as *mut f32, 1)?;
            let n_ff = layer.w_gate.n_out as i32;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, d_gate.ptr as *const f32, d_up.ptr as *const f32, d_act.ptr as *mut f32, d_xq.ptr, n_ff, 1, 0, 0);
            }
            layer.w_down.matmul(s, d_act.ptr as *const f32, d_xq.ptr, d_down.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let mut down = vec![0.0f32; dim];
            let raw = unsafe { std::slice::from_raw_parts_mut(down.as_mut_ptr() as *mut u8, dim * 4) };
            dev_copy_to_host(&d_down, raw)?;
            for i in 0..dim {
                x[i] += gate[i] * down[i];
            }
        }

        let mut f_shift = vec![0.0f32; dim];
        let mut f_scale = vec![0.0f32; dim];
        if let Some(ref fa) = self.final_ada {
            let d_fa = dev_alloc(dim * 2 * 4)?;
            fa.matmul(s, d_c_silu.ptr as *const f32, d_xq.ptr, d_fa.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let mut tmp = vec![0.0f32; dim * 2];
            let raw = unsafe { std::slice::from_raw_parts_mut(tmp.as_mut_ptr() as *mut u8, dim * 2 * 4) };
            dev_copy_to_host(&d_fa, raw)?;
            f_shift.copy_from_slice(&tmp[0..dim]);
            f_scale.copy_from_slice(&tmp[dim..2 * dim]);
        }
        let ones = vec![1.0f32; dim];
        let xn = rms_norm_vec(&x, &ones, 1e-5);
        let mut xf = vec![0.0f32; dim];
        for i in 0..dim {
            xf[i] = xn[i] * (1.0 + f_scale[i]) + f_shift[i];
        }
        let mut vel = vec![0.0f32; self.latent_dim];
        if let Some(ref fp) = self.final_proj {
            let d_xf = rad_core::weights::upload_f32(&xf)?;
            let d_v = dev_alloc(self.latent_dim * 4)?;
            fp.matmul(s, d_xf.ptr as *const f32, d_xq.ptr, d_v.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw = unsafe { std::slice::from_raw_parts_mut(vel.as_mut_ptr() as *mut u8, self.latent_dim * 4) };
            dev_copy_to_host(&d_v, raw)?;
        }
        for i in 0..self.latent_dim {
            z[i] -= vel[i];
        }
        Ok(z)
    }
}

struct AudioProj {
    fc1: GpuLinear,
    fc2: GpuLinear,
    norm_w: Vec<f32>,
}

impl AudioProj {
    fn try_load(src: &WeightSource, prefix: &str, dim: usize) -> Option<Self> {
        let fc1 = src.load_linear_gpu(&format!("{prefix}.fc1.weight"), Some(&format!("{prefix}.fc1.bias")), LinearFormat::F32).ok()?;
        let fc2 = src.load_linear_gpu(&format!("{prefix}.fc2.weight"), Some(&format!("{prefix}.fc2.bias")), LinearFormat::F32).ok()?;
        let norm_w = src.load_f32(&format!("{prefix}.norm.weight")).unwrap_or_else(|_| vec![1.0; dim]);
        Some(Self { fc1, fc2, norm_w })
    }

    fn forward(&self, s: HipStream, lat: &[f32], d_xq: &DevBuf) -> Result<Vec<f32>> {
        let dim = self.fc2.n_out;
        let d_in = rad_core::weights::upload_f32(lat)?;
        let d_m = dev_alloc(self.fc1.n_out * 4)?;
        self.fc1.matmul(s, d_in.ptr as *const f32, d_xq.ptr, d_m.ptr as *mut f32, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut mid = vec![0.0f32; self.fc1.n_out];
        let raw_m = unsafe { std::slice::from_raw_parts_mut(mid.as_mut_ptr() as *mut u8, self.fc1.n_out * 4) };
        dev_copy_to_host(&d_m, raw_m)?;
        for v in &mut mid {
            *v = silu(*v);
        }
        let d_m2 = rad_core::weights::upload_f32(&mid)?;
        let d_o = dev_alloc(dim * 4)?;
        self.fc2.matmul(s, d_m2.ptr as *const f32, d_xq.ptr, d_o.ptr as *mut f32, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut out = vec![0.0f32; dim];
        let raw_o = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, dim * 4) };
        dev_copy_to_host(&d_o, raw_o)?;
        Ok(rms_norm_vec(&out, &self.norm_w, 1e-5))
    }
}

enum HaruAttnKind {
    Full {
        wq: GpuLinear,
        wk: GpuLinear,
        wv: GpuLinear,
        wo: GpuLinear,
    },
    Linear {
        in_qkv: GpuLinear,
        in_z: GpuLinear,
        out_proj: GpuLinear,
    },
}

struct HaruLmLayer {
    norm1: DevBuf,
    attn: HaruAttnKind,
    norm2: DevBuf,
    w_gate: GpuLinear,
    w_up: GpuLinear,
    w_down: GpuLinear,
}

struct HaruDuplexState {
    prev_text_tok: i32,
    prev_model_latent: Vec<f32>,
    step_idx: usize,
    hidden_state: Vec<f32>,
}

pub struct Haru4BEngine {
    pub cfg: AudioConfig,
    stream: HipStream,
    tokenizer: Option<Tokenizer>,
    codec: HaruCodec,
    head: MeanFlowHead,
    user_audio_proj: Option<AudioProj>,
    model_audio_proj: Option<AudioProj>,
    embed_rows: Vec<f32>,
    embed_vocab: usize,
    lm_layers: Vec<HaruLmLayer>,
    lm_norm: DevBuf,
    duplex: Mutex<HaruDuplexState>,
    d_norm: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_proj: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_act: DevBuf,
    d_xq: DevBuf,
}

unsafe impl Send for Haru4BEngine {}
unsafe impl Sync for Haru4BEngine {}

impl Haru4BEngine {
    pub fn load(base: &Path, cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let model_path = if base.join("model.safetensors").is_file() {
            base.join("model.safetensors")
        } else {
            base.to_path_buf()
        };
        let src = WeightSource::open(&model_path)
            .map_err(|e| anyhow!("Haru-4B failed to open {}: {e}", model_path.display()))?;
        let tokenizer = {
            let tp = base.join("tokenizer.json");
            if tp.is_file() {
                Tokenizer::from_file(&tp).ok()
            } else {
                None
            }
        };
        let codec = HaruCodec::load(&src, cfg.latent_dim);
        let head = MeanFlowHead::load(&src, cfg.hidden_size, cfg.latent_dim);
        let user_audio_proj = AudioProj::try_load(&src, "user_audio_proj", cfg.hidden_size);
        let model_audio_proj = AudioProj::try_load(&src, "model_audio_proj", cfg.hidden_size);

        let embed_name = src
            .first_existing(&["lm.embed_tokens.weight", "lm.model.embed_tokens.weight", "model.embed_tokens.weight"])
            .map(|s| s.to_string());
        let (embed_rows, embed_vocab) = if let Some(ref en) = embed_name {
            let sh = src.tensor_shape(en).unwrap_or_else(|_| vec![0, cfg.hidden_size]);
            let v = src.load_f32(en).unwrap_or_default();
            (v, sh.first().copied().unwrap_or(0))
        } else {
            (Vec::new(), 0)
        };

        let mut lm_layers = Vec::new();
        for li in 0..cfg.num_layers {
            let p_a = format!("lm.layers.{li}");
            let p_b = format!("lm.model.layers.{li}");
            let p = if src.has_tensor(&format!("{p_a}.input_layernorm.weight")) { p_a } else { p_b };
            if !src.has_tensor(&format!("{p}.input_layernorm.weight")) {
                continue;
            }
            let attn = if src.has_tensor(&format!("{p}.self_attn.q_proj.weight")) {
                if let (Ok(wq), Ok(wk), Ok(wv), Ok(wo)) = (
                    src.load_linear_gpu(&format!("{p}.self_attn.q_proj.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.self_attn.o_proj.weight"), None, LinearFormat::Q4_0),
                ) {
                    Some(HaruAttnKind::Full { wq, wk, wv, wo })
                } else {
                    None
                }
            } else if src.has_tensor(&format!("{p}.linear_attn.in_proj_qkv.weight")) {
                if let (Ok(in_qkv), Ok(in_z), Ok(out_proj)) = (
                    src.load_linear_gpu(&format!("{p}.linear_attn.in_proj_qkv.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.linear_attn.in_proj_z.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.linear_attn.out_proj.weight"), None, LinearFormat::Q4_0),
                ) {
                    Some(HaruAttnKind::Linear { in_qkv, in_z, out_proj })
                } else {
                    None
                }
            } else {
                None
            };
            let Some(attn) = attn else { continue };
            if let (Ok(w_gate), Ok(w_up), Ok(w_down)) = (
                src.load_linear_gpu(&format!("{p}.mlp.gate_proj.weight"), None, LinearFormat::Q4_0),
                src.load_linear_gpu(&format!("{p}.mlp.up_proj.weight"), None, LinearFormat::Q4_0),
                src.load_linear_gpu(&format!("{p}.mlp.down_proj.weight"), None, LinearFormat::Q4_0),
            ) {
                let norm1 = src
                    .load_f32_dev(&format!("{p}.input_layernorm.weight"))
                    .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; cfg.hidden_size]).unwrap());
                let norm2 = src
                    .load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))
                    .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; cfg.hidden_size]).unwrap());
                lm_layers.push(HaruLmLayer { norm1, attn, norm2, w_gate, w_up, w_down });
            }
        }
        let lm_norm = src
            .load_f32_dev_first(&["lm.norm.weight", "lm.model.norm.weight", "model.norm.weight"])
            .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; cfg.hidden_size]).unwrap());

        let dim = cfg.hidden_size;
        let max_ff = cfg.intermediate_size.max(dim * 4);
        let q_dim = (cfg.num_heads * cfg.head_dim * 2).max(8192);
        let duplex = Mutex::new(HaruDuplexState {
            prev_text_tok: HARU_PAD_TOKEN_ID,
            prev_model_latent: vec![0.0f32; cfg.latent_dim],
            step_idx: 0,
            hidden_state: vec![0.0f32; dim],
        });

        eprintln!(
            "haru-4b loaded: lm_layers={}, mf_layers={}, dec_stages={}, dec_ups={}",
            lm_layers.len(),
            head.layers.len(),
            codec.dec_stages.len(),
            codec.dec_ups.len()
        );

        Ok(Self {
            cfg,
            stream,
            tokenizer,
            codec,
            head,
            user_audio_proj,
            model_audio_proj,
            embed_rows,
            embed_vocab,
            lm_layers,
            lm_norm,
            duplex,
            d_norm: dev_alloc(dim * 4)?,
            d_q: dev_alloc(q_dim * 4)?,
            d_k: dev_alloc(q_dim * 4)?,
            d_v: dev_alloc(q_dim * 4)?,
            d_proj: dev_alloc(dim * 4)?,
            d_gate: dev_alloc(max_ff * 4)?,
            d_up: dev_alloc(max_ff * 4)?,
            d_act: dev_alloc(max_ff * 4)?,
            d_xq: dev_alloc(((max_ff.max(q_dim) + 31) / 32) * 40)?,
        })
    }

    pub fn reset_session(&self) {
        if let Ok(mut st) = self.duplex.lock() {
            st.prev_text_tok = HARU_PAD_TOKEN_ID;
            st.prev_model_latent.fill(0.0);
            st.step_idx = 0;
            st.hidden_state.fill(0.0);
        }
    }

    fn lookup_tok_embed(&self, tok_id: i32, dst: &mut [f32]) {
        if tok_id < 0 || self.embed_vocab == 0 {
            return;
        }
        let idx = (tok_id as usize).min(self.embed_vocab.saturating_sub(1));
        let dim = self.cfg.hidden_size;
        let base = idx * dim;
        if base + dim <= self.embed_rows.len() {
            for i in 0..dim.min(dst.len()) {
                dst[i] += self.embed_rows[base + i];
            }
        }
    }

    fn run_lm_step(&self, x_in: &[f32]) -> Result<Vec<f32>> {
        let s = self.stream;
        let dim = self.cfg.hidden_size;
        let mut d_cur = dev_alloc(dim * 4)?;
        let raw = unsafe { std::slice::from_raw_parts(x_in.as_ptr() as *const u8, dim * 4) };
        dev_copy_from(&mut d_cur, raw, Some(s))?;
        for layer in &self.lm_layers {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_cur.ptr as *const f32, layer.norm1.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 1.0);
            }
            match &layer.attn {
                HaruAttnKind::Full { wq, wk, wv, wo } => {
                    wq.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_q.ptr as *mut f32, 1)?;
                    wk.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_k.ptr as *mut f32, 1)?;
                    wv.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_v.ptr as *mut f32, 1)?;
                    let copy_len = wo.n_in.min(wv.n_out);
                    unsafe {
                        rad_hip::hipMemcpyAsync(self.d_q.ptr, self.d_v.ptr, copy_len * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                    wo.matmul(s, self.d_q.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, 1)?;
                }
                HaruAttnKind::Linear { in_qkv, in_z, out_proj } => {
                    in_qkv.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_q.ptr as *mut f32, 1)?;
                    in_z.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_k.ptr as *mut f32, 1)?;
                    let v_dim = out_proj.n_in as i32;
                    let v_off_ptr = unsafe { (self.d_q.ptr as *const f32).add(in_qkv.n_out.saturating_sub(out_proj.n_in)) };
                    unsafe {
                        ops_ext::rad_llm_act_mul_q8(s, self.d_k.ptr as *const f32, v_off_ptr, self.d_v.ptr as *mut f32, self.d_xq.ptr, v_dim, 1, 0, 0);
                    }
                    out_proj.matmul(s, self.d_v.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, 1)?;
                }
            }
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, d_cur.ptr as *mut f32, self.d_proj.ptr as *const f32, dim as i32, 1);
                ops_ext::rad_llm_rmsnorm(s, d_cur.ptr as *const f32, layer.norm2.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 1.0);
            }
            layer.w_gate.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_gate.ptr as *mut f32, 1)?;
            layer.w_up.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_up.ptr as *mut f32, 1)?;
            let n_ff = layer.w_gate.n_out as i32;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, self.d_gate.ptr as *const f32, self.d_up.ptr as *const f32, self.d_act.ptr as *mut f32, self.d_xq.ptr, n_ff, 1, 0, 0);
            }
            layer.w_down.matmul(s, self.d_act.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, d_cur.ptr as *mut f32, self.d_proj.ptr as *const f32, dim as i32, 1);
            }
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, d_cur.ptr as *const f32, self.lm_norm.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 1.0);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut h = vec![0.0f32; dim];
        let raw_o = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, dim * 4) };
        dev_copy_to_host(&self.d_norm, raw_o)?;
        Ok(h)
    }

    fn step_latent(&self, user_pcm_24k: &[f32], tok_override: Option<i32>, guidance: f32, seed: u64) -> Result<Vec<f32>> {
        let user_lat = self.codec.encode_frame(user_pcm_24k);
        let mut st = self.duplex.lock().map_err(|_| anyhow!("haru duplex lock poisoned"))?;
        let dim = self.cfg.hidden_size;
        let mut x = vec![0.0f32; dim];
        let tok_id = tok_override.unwrap_or(st.prev_text_tok);
        self.lookup_tok_embed(tok_id, &mut x);
        if let Some(ref up) = self.user_audio_proj {
            let p = up.forward(self.stream, &user_lat, &self.d_xq)?;
            for (a, b) in x.iter_mut().zip(p.iter()) {
                *a += *b;
            }
        }
        if let Some(ref mp) = self.model_audio_proj {
            let p = mp.forward(self.stream, &st.prev_model_latent, &self.d_xq)?;
            for (a, b) in x.iter_mut().zip(p.iter()) {
                *a += *b;
            }
        }
        for i in 0..dim {
            x[i] += 0.2 * st.hidden_state[i];
        }
        let h = self.run_lm_step(&x)?;
        let mut rng = SplitMix::new(seed.wrapping_add(st.step_idx as u64));
        let next_lat = self.head.sample_1step(self.stream, &h, guidance, &mut rng)?;
        st.prev_model_latent = next_lat.clone();
        st.prev_text_tok = tok_id;
        st.hidden_state = h;
        st.step_idx += 1;
        Ok(next_lat)
    }

    pub fn step_duplex_frame(&self, user_pcm_24k: &[f32], text_hint: Option<&str>, seed: u64) -> Result<(Vec<f32>, String)> {
        let tok = text_hint
            .and_then(|t| self.tokenizer.as_ref().and_then(|tk| tk.encode(t, false).ok()))
            .and_then(|enc| enc.get_ids().first().map(|&id| id as i32));
        let lat = self.step_latent(user_pcm_24k, tok, self.cfg.default_guidance, seed)?;
        let pcm = self.codec.decode_frames(&[lat]);
        Ok((pcm, text_hint.unwrap_or("").to_string()))
    }

    pub fn synthesize(&self, params: &HaruParams<'_>) -> Result<(Vec<f32>, usize)> {
        self.reset_session();
        let tok_ids: Vec<i32> = if let Some(ref tk) = self.tokenizer {
            tk.encode(params.text, false)
                .map(|e| e.get_ids().iter().map(|&x| x as i32).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let target_frames = if !tok_ids.is_empty() {
            (tok_ids.len() + 4).max(6).min(params.max_frames.clamp(6, 48))
        } else {
            ((params.text.len() / 5).max(6)).min(params.max_frames.clamp(6, 48))
        };
        let silence = vec![0.0f32; HARU_FRAME_SAMPLES];
        let mut latents = Vec::with_capacity(target_frames);
        for f in 0..target_frames {
            let chunk = if let Some(ra) = params.reference_audio {
                let s0 = f * HARU_FRAME_SAMPLES;
                if s0 < ra.len() {
                    let s1 = (s0 + HARU_FRAME_SAMPLES).min(ra.len());
                    &ra[s0..s1]
                } else {
                    &silence
                }
            } else {
                &silence
            };
            let tid = tok_ids.get(f).copied().unwrap_or(HARU_PAD_TOKEN_ID);
            let lat = self.step_latent(chunk, Some(tid), params.guidance_scale, params.seed.wrapping_add(f as u64))?;
            latents.push(lat);
        }
        let pcm = self.codec.decode_frames(&latents);
        Ok((pcm, target_frames))
    }
}
