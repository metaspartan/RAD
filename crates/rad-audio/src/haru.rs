use crate::config::AudioConfig;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::arch::standard::StandardLlm;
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
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(c_out).max(1);
    let chunk_co = (c_out + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti_idx, slice) in out.chunks_mut(chunk_co * t_len).enumerate() {
            let co0 = ti_idx * chunk_co;
            let co_cnt = slice.len() / t_len;
            sc.spawn(move || {
                for lco in 0..co_cnt {
                    let co = co0 + lco;
                    let bv = b.get(co).copied().unwrap_or(0.0);
                    let o_row = &mut slice[lco * t_len..(lco + 1) * t_len];
                    o_row.fill(bv);
                    for ci in 0..c_in {
                        let x_row = &x[ci * t_len..(ci + 1) * t_len];
                        let w_base = (co * c_in + ci) * kernel;
                        for k in 0..kernel {
                            let wv = w[w_base + k];
                            if wv == 0.0 {
                                continue;
                            }
                            let t_start = if k < pad { pad - k } else { 0 };
                            let t_end = if k > pad { t_len.saturating_sub(k - pad) } else { t_len };
                            for t in t_start..t_end {
                                let src_i = (t as isize + k as isize - pad as isize) as usize;
                                o_row[t] += x_row[src_i] * wv;
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

fn conv_transpose1d_cpu(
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
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(c_out).max(1);
    let chunk_co = (c_out + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti_idx, slice) in out.chunks_mut(chunk_co * t_out).enumerate() {
            let co0 = ti_idx * chunk_co;
            let co_cnt = slice.len() / t_out;
            sc.spawn(move || {
                for lco in 0..co_cnt {
                    let co = co0 + lco;
                    let bv = b.get(co).copied().unwrap_or(0.0);
                    let o_row = &mut slice[lco * t_out..(lco + 1) * t_out];
                    o_row.fill(bv);
                    for ci in 0..c_in {
                        let x_row = &x[ci * t_in..(ci + 1) * t_in];
                        let w_base = (ci * c_out + co) * kernel;
                        for ti in 0..t_in {
                            let xv = x_row[ti];
                            if xv == 0.0 {
                                continue;
                            }
                            let base_t = (ti * stride) as isize - pad as isize;
                            for k in 0..kernel {
                                let to = base_t + k as isize;
                                if to >= 0 && to < t_out as isize {
                                    o_row[to as usize] += xv * w[w_base + k];
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

fn gpu_matmul_batched(
    s: HipStream,
    lin: &GpuLinear,
    x_tc: &[f32],
    batch: usize,
    d_xq: &mut DevBuf,
) -> Result<Vec<f32>> {
    let k = lin.n_in;
    let n = lin.n_out;
    let tile_b = 1024usize;
    let mut out = vec![0.0f32; batch * n];
    let need_xq = tile_b.min(batch) * ((k + 31) / 32) * 40;
    if d_xq.len < need_xq {
        *d_xq = dev_alloc(need_xq.max(4096))?;
    }
    let mut d_in = dev_alloc(tile_b.min(batch) * k * 4)?;
    let d_out = dev_alloc(tile_b.min(batch) * n * 4)?;
    let mut off = 0usize;
    while off < batch {
        let cur = (batch - off).min(tile_b);
        let in_slice = &x_tc[off * k..(off + cur) * k];
        let raw_in = unsafe { std::slice::from_raw_parts(in_slice.as_ptr() as *const u8, in_slice.len() * 4) };
        dev_copy_from(&mut d_in, raw_in, Some(s))?;
        lin.matmul(s, d_in.ptr as *const f32, d_xq.ptr, d_out.ptr as *mut f32, cur)?;
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let out_slice = &mut out[off * n..(off + cur) * n];
        let raw_out = unsafe { std::slice::from_raw_parts_mut(out_slice.as_mut_ptr() as *mut u8, out_slice.len() * 4) };
        dev_copy_to_host(&d_out, raw_out)?;
        off += cur;
    }
    Ok(out)
}

struct ConvNeXtBlock1d {
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    norm_w: Vec<f32>,
    ffn_norm_w: Vec<f32>,
    fc1_gpu: Option<GpuLinear>,
    fc2_gpu: Option<GpuLinear>,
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
        let fc1_b_name = format!("{prefix}.fc1.bias");
        let fc2_name = format!("{prefix}.fc2.weight");
        let fc2_b_name = format!("{prefix}.fc2.bias");
        let fc1_sh = src.tensor_shape(&fc1_name).unwrap_or_else(|_| vec![channels * 4, channels]);
        let hidden = fc1_sh.first().copied().unwrap_or(channels * 4);
        let (fc1_gpu, fc2_gpu, fc1_w, fc1_b, fc2_w, fc2_b) = if channels >= 128 && (channels & 31) == 0 && (hidden & 31) == 0 {
            let g1 = src.load_linear_gpu(&fc1_name, Some(&fc1_b_name), LinearFormat::Q8_0).ok();
            let g2 = src.load_linear_gpu(&fc2_name, Some(&fc2_b_name), LinearFormat::Q8_0).ok();
            if g1.is_some() && g2.is_some() {
                (g1, g2, Vec::new(), Vec::new(), Vec::new(), Vec::new())
            } else {
                (
                    None,
                    None,
                    src.load_f32(&fc1_name).unwrap_or_default(),
                    src.load_f32(&fc1_b_name).unwrap_or_else(|_| vec![0.0; hidden]),
                    src.load_f32(&fc2_name).unwrap_or_default(),
                    src.load_f32(&fc2_b_name).unwrap_or_else(|_| vec![0.0; channels]),
                )
            }
        } else {
            (
                None,
                None,
                src.load_f32(&fc1_name).unwrap_or_default(),
                src.load_f32(&fc1_b_name).unwrap_or_else(|_| vec![0.0; hidden]),
                src.load_f32(&fc2_name).unwrap_or_default(),
                src.load_f32(&fc2_b_name).unwrap_or_else(|_| vec![0.0; channels]),
            )
        };
        let gamma = src.load_f32(&format!("{prefix}.gamma")).unwrap_or_else(|_| vec![1.0; channels]);
        let ffn_gamma = src.load_f32(&format!("{prefix}.ffn_gamma")).unwrap_or_else(|_| vec![1.0; channels]);
        Some(Self {
            conv_w,
            conv_b,
            norm_w,
            ffn_norm_w,
            fc1_gpu,
            fc2_gpu,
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

    fn forward(&self, s: HipStream, x: &mut [f32], len: usize, d_xq: &mut DevBuf) -> Result<()> {
        let c = self.channels;
        if x.len() != c * len || len == 0 {
            return Ok(());
        }
        let pad = self.kernel / 2;
        let mut inv_rms = vec![0.0f32; len];
        for t in 0..len {
            let mut sq = 0.0f64;
            for ch in 0..c {
                let v = x[ch * len + t] as f64;
                sq += v * v;
            }
            inv_rms[t] = (1.0 / (sq / c as f64 + 1e-5).sqrt()) as f32;
        }
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(c).max(1);
        let chunk_c = (c + n_threads - 1) / n_threads;
        std::thread::scope(|sc| {
            for (ti_idx, slice) in x.chunks_mut(chunk_c * len).enumerate() {
                let c0 = ti_idx * chunk_c;
                let cnt = slice.len() / len;
                let inv_ref = &inv_rms;
                sc.spawn(move || {
                    let mut hrow = vec![0.0f32; len];
                    for lc in 0..cnt {
                        let ch = c0 + lc;
                        let row = &mut slice[lc * len..(lc + 1) * len];
                        let nw = self.norm_w[ch];
                        for t in 0..len {
                            hrow[t] = row[t] * inv_ref[t] * nw;
                        }
                        let bv = self.conv_b[ch];
                        let g = self.gamma[ch];
                        let w_off = ch * self.kernel;
                        for t in 0..len {
                            let mut acc = bv;
                            for k in 0..self.kernel {
                                let ti = t as isize + k as isize - pad as isize;
                                if ti >= 0 && ti < len as isize {
                                    acc += hrow[ti as usize] * self.conv_w[w_off + k];
                                }
                            }
                            row[t] += acc * g;
                        }
                    }
                });
            }
        });
        if let (Some(ref g1), Some(ref g2)) = (&self.fc1_gpu, &self.fc2_gpu) {
            let mut x_tc = vec![0.0f32; len * c];
            for t in 0..len {
                let mut sq = 0.0f64;
                for ch in 0..c {
                    let v = x[ch * len + t] as f64;
                    sq += v * v;
                }
                let inv = (1.0 / (sq / c as f64 + 1e-5).sqrt()) as f32;
                let dst = &mut x_tc[t * c..(t + 1) * c];
                for ch in 0..c {
                    dst[ch] = x[ch * len + t] * inv * self.ffn_norm_w[ch];
                }
            }
            let mut h1 = gpu_matmul_batched(s, g1, &x_tc, len, d_xq)?;
            for v in &mut h1 {
                *v = gelu(*v);
            }
            let h2 = gpu_matmul_batched(s, g2, &h1, len, d_xq)?;
            for ch in 0..c {
                let fg = self.ffn_gamma[ch];
                let row = &mut x[ch * len..(ch + 1) * len];
                for t in 0..len {
                    row[t] += h2[t * c + ch] * fg;
                }
            }
        } else if self.fc1_w.len() == self.hidden * c && self.fc2_w.len() == c * self.hidden {
            let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(len).max(1);
            let chunk_t = (len + nt - 1) / nt;
            let mut delta_tc = vec![0.0f32; len * c];
            let x_ref: &[f32] = x;
            std::thread::scope(|sc| {
                for (ti_idx, out_chunk) in delta_tc.chunks_mut(chunk_t * c).enumerate() {
                    let t0 = ti_idx * chunk_t;
                    let t_cnt = out_chunk.len() / c;
                    sc.spawn(move || {
                        let mut f1 = vec![0.0f32; self.hidden];
                        let mut xn = vec![0.0f32; c];
                        for lt in 0..t_cnt {
                            let t = t0 + lt;
                            let mut sq = 0.0f64;
                            for ch in 0..c {
                                let v = x_ref[ch * len + t] as f64;
                                sq += v * v;
                            }
                            let inv = (1.0 / (sq / c as f64 + 1e-5).sqrt()) as f32;
                            for ch in 0..c {
                                xn[ch] = x_ref[ch * len + t] * inv * self.ffn_norm_w[ch];
                            }
                            for j in 0..self.hidden {
                                let mut acc = self.fc1_b[j];
                                let row = &self.fc1_w[j * c..(j + 1) * c];
                                for ch in 0..c {
                                    acc += row[ch] * xn[ch];
                                }
                                f1[j] = gelu(acc);
                            }
                            let dst = &mut out_chunk[lt * c..(lt + 1) * c];
                            for ch in 0..c {
                                let mut acc = self.fc2_b[ch];
                                let row = &self.fc2_w[ch * self.hidden..(ch + 1) * self.hidden];
                                for j in 0..self.hidden {
                                    acc += row[j] * f1[j];
                                }
                                dst[ch] = acc * self.ffn_gamma[ch];
                            }
                        }
                    });
                }
            });
            for ch in 0..c {
                let row = &mut x[ch * len..(ch + 1) * len];
                for t in 0..len {
                    row[t] += delta_tc[t * c + ch];
                }
            }
        }
        Ok(())
    }
}

struct UpsampleConv1d {
    gpu_w: Option<GpuLinear>,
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
        let c_in = sh[0];
        let c_out = sh[1];
        let kernel = sh[2];
        let w = src.load_f32(&wn).ok()?;
        let b = src.load_f32(&format!("{prefix}.bias")).unwrap_or_else(|_| vec![0.0; c_out]);
        let gpu_w = if c_in >= 256 && (c_in & 31) == 0 {
            let n_out = c_out * kernel;
            let mut w_col = vec![0.0f32; n_out * c_in];
            for ci in 0..c_in {
                for co in 0..c_out {
                    let src_base = (ci * c_out + co) * kernel;
                    for k in 0..kernel {
                        let row = co * kernel + k;
                        w_col[row * c_in + ci] = w[src_base + k];
                    }
                }
            }
            GpuLinear::from_f32_rows(&w_col, n_out, c_in).ok()
        } else {
            None
        };
        let keep_w = if gpu_w.is_some() { Vec::new() } else { w };
        Some(Self { gpu_w, w: keep_w, b, c_in, c_out, kernel, stride })
    }

    fn forward(&self, s: HipStream, x: &[f32], t_in: usize, d_xq: &mut DevBuf) -> Result<Vec<f32>> {
        if let Some(ref gw) = self.gpu_w {
            let t_out = t_in * self.stride;
            let pad = (self.kernel.saturating_sub(self.stride)) / 2;
            let mut x_tc = vec![0.0f32; t_in * self.c_in];
            for ci in 0..self.c_in {
                let src = &x[ci * t_in..(ci + 1) * t_in];
                for ti in 0..t_in {
                    x_tc[ti * self.c_in + ci] = src[ti];
                }
            }
            let cols = gpu_matmul_batched(s, gw, &x_tc, t_in, d_xq)?;
            let n_col = self.c_out * self.kernel;
            let mut out = vec![0.0f32; self.c_out * t_out];
            let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(self.c_out).max(1);
            let chunk_co = (self.c_out + n_threads - 1) / n_threads;
            std::thread::scope(|sc| {
                for (ti_idx, slice) in out.chunks_mut(chunk_co * t_out).enumerate() {
                    let co0 = ti_idx * chunk_co;
                    let co_cnt = slice.len() / t_out;
                    let cols_ref = &cols;
                    sc.spawn(move || {
                        for lco in 0..co_cnt {
                            let co = co0 + lco;
                            let bv = self.b.get(co).copied().unwrap_or(0.0);
                            let o_row = &mut slice[lco * t_out..(lco + 1) * t_out];
                            o_row.fill(bv);
                            let col_off = co * self.kernel;
                            for ti in 0..t_in {
                                let base_t = (ti * self.stride) as isize - pad as isize;
                                let c_row = &cols_ref[ti * n_col + col_off..ti * n_col + col_off + self.kernel];
                                for k in 0..self.kernel {
                                    let to = base_t + k as isize;
                                    if to >= 0 && to < t_out as isize {
                                        o_row[to as usize] += c_row[k];
                                    }
                                }
                            }
                        }
                    });
                }
            });
            Ok(out)
        } else {
            Ok(conv_transpose1d_cpu(x, self.c_in, t_in, &self.w, &self.b, self.c_out, self.kernel, self.stride))
        }
    }
}

struct HaruCodec {
    latent_dim: usize,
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
            lat[d] = (acc / (s1 - s0).max(1) as f32 + self.latent_bias) * self.latent_scale;
        }
        lat
    }

    fn decode_frames(&self, s: HipStream, frames: &[Vec<f32>]) -> Result<Vec<f32>> {
        let n_frames = frames.len();
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let inv_scale = 1.0 / self.latent_scale.max(1e-4);
        let mut lat = vec![0.0f32; self.latent_dim * n_frames];
        for (t, f) in frames.iter().enumerate() {
            for c in 0..self.latent_dim.min(f.len()) {
                lat[c * n_frames + t] = f[c] * inv_scale - self.latent_bias;
            }
        }
        if self.dec_stem_w.is_empty() || self.dec_ups.is_empty() {
            return Ok(vec![0.0f32; n_frames * HARU_FRAME_SAMPLES]);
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
        let mut d_xq = dev_alloc(64 * 1024)?;

        for (si, stage) in self.dec_stages.iter().enumerate() {
            for blk in stage {
                if blk.channels == cur_c && cur.len() == cur_c * cur_t {
                    blk.forward(s, &mut cur, cur_t, &mut d_xq)?;
                }
            }
            if let Some(up) = self.dec_ups.get(si) {
                if up.c_in == cur_c {
                    cur = up.forward(s, &cur, cur_t, &mut d_xq)?;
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
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for &v in &pcm {
            if v.is_finite() {
                sum += v as f64;
                cnt += 1;
            }
        }
        let dc = if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 };
        let mut peak = 0.0f32;
        for v in &mut pcm {
            if !v.is_finite() {
                *v = 0.0;
            } else {
                *v -= dc;
                peak = peak.max(v.abs());
            }
        }
        let gain = if peak > 1.0 {
            0.90 / peak
        } else if peak > 1e-4 && peak < 0.25 {
            (0.60 / peak).min(12.0)
        } else {
            1.0
        };
        for v in &mut pcm {
            *v = (*v * gain).tanh() * 0.92;
        }
        Ok(pcm)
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

struct HaruDuplexState {
    prev_text_tok: i32,
    prev_model_latent: Vec<f32>,
    step_idx: usize,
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
    llm: Mutex<StandardLlm>,
    duplex: Mutex<HaruDuplexState>,
    d_xq: DevBuf,
}

unsafe impl Send for Haru4BEngine {}
unsafe impl Sync for Haru4BEngine {}

impl Haru4BEngine {
    pub fn load(base: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let src = WeightSource::open(base).map_err(|e| anyhow!("Haru-4B failed to open {}: {e}", base.display()))?;
        let tokenizer = {
            let tp = base.join("tokenizer.json");
            if tp.is_file() { Tokenizer::from_file(&tp).ok() } else { None }
        };
        let cfg_path = base.join("config.json");
        if cfg_path.is_file() {
            if let Ok(txt) = std::fs::read_to_string(&cfg_path) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    if let Some(d) = v["lm"]["hidden_size"].as_u64() {
                        cfg.hidden_size = d as usize;
                    }
                    if let Some(n) = v["lm"]["num_hidden_layers"].as_u64() {
                        cfg.num_layers = n as usize;
                    }
                    if let Some(ff) = v["lm"]["intermediate_size"].as_u64() {
                        cfg.intermediate_size = ff as usize;
                    }
                    if let Some(ld) = v["latent_dim"].as_u64() {
                        cfg.latent_dim = ld as usize;
                    }
                    if let Some(g) = v["head"]["guidance_scale"].as_f64() {
                        cfg.default_guidance = g as f32;
                    }
                }
            }
        }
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
        drop(src);

        let llm = StandardLlm::load(base, 4096, true)
            .map_err(|e| anyhow!("Haru-4B Qwen3.5 LM load failed: {e}"))?;
        let dim = cfg.hidden_size;
        let max_ff = cfg.intermediate_size.max(dim * 4);
        let duplex = Mutex::new(HaruDuplexState {
            prev_text_tok: HARU_PAD_TOKEN_ID,
            prev_model_latent: vec![0.0f32; cfg.latent_dim],
            step_idx: 0,
        });

        eprintln!(
            "haru-4b loaded: llm_layers={}, mf_layers={}, dec_stages={}, dec_ups={}, latent_scale={:.4}",
            llm.cfg.n_layer,
            head.layers.len(),
            codec.dec_stages.len(),
            codec.dec_ups.len(),
            codec.latent_scale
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
            llm: Mutex::new(llm),
            duplex,
            d_xq: dev_alloc(((max_ff + 31) / 32) * 40)?,
        })
    }

    pub fn reset_session(&self) {
        if let Ok(mut llm) = self.llm.lock() {
            llm.reset();
        }
        if let Ok(mut st) = self.duplex.lock() {
            st.prev_text_tok = HARU_PAD_TOKEN_ID;
            st.prev_model_latent.fill(0.0);
            st.step_idx = 0;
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
        let h = {
            let mut llm = self.llm.lock().map_err(|_| anyhow!("haru llm lock poisoned"))?;
            llm.step_hidden_in(&x)?
        };
        let mut rng = SplitMix::new(seed.wrapping_add(st.step_idx as u64));
        let next_lat = self.head.sample_1step(self.stream, &h, guidance, &mut rng)?;
        st.prev_model_latent = next_lat.clone();
        st.prev_text_tok = tok_id;
        st.step_idx += 1;
        Ok(next_lat)
    }

    pub fn step_duplex_frame(&self, user_pcm_24k: &[f32], text_hint: Option<&str>, seed: u64) -> Result<(Vec<f32>, String)> {
        let tok_ids: Vec<i32> = text_hint
            .and_then(|t| self.tokenizer.as_ref().and_then(|tk| tk.encode(t, false).ok()))
            .map(|enc| enc.get_ids().iter().map(|&id| id as i32).collect())
            .unwrap_or_default();
        let n_in_frames = ((user_pcm_24k.len() + HARU_FRAME_SAMPLES - 1) / HARU_FRAME_SAMPLES).clamp(1, 16);
        let n_out_frames = n_in_frames.max(tok_ids.len() + 2).clamp(8, 24);
        let silence = vec![0.0f32; HARU_FRAME_SAMPLES];
        let mut latents = Vec::with_capacity(n_out_frames);
        for f in 0..n_out_frames {
            let s0 = f * HARU_FRAME_SAMPLES;
            let chunk = if s0 < user_pcm_24k.len() {
                let s1 = (s0 + HARU_FRAME_SAMPLES).min(user_pcm_24k.len());
                &user_pcm_24k[s0..s1]
            } else {
                &silence
            };
            let tid = tok_ids.get(f).copied().unwrap_or(HARU_PAD_TOKEN_ID);
            let lat = self.step_latent(chunk, Some(tid), self.cfg.default_guidance, seed.wrapping_add(f as u64))?;
            latents.push(lat);
        }
        let pcm = self.codec.decode_frames(self.stream, &latents)?;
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
        let word_cnt = params.text.split_whitespace().count().max(1);
        let natural_frames = ((word_cnt * 3) + 4).max(tok_ids.len() + 3);
        let target_frames = natural_frames.clamp(8, params.max_frames.clamp(8, 36));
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
        let pcm = self.codec.decode_frames(self.stream, &latents)?;
        Ok((pcm, target_frames))
    }
}
