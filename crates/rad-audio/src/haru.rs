use crate::config::AudioConfig;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::arch::standard::StandardLlm;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::sync::Mutex;
use tokenizers::Tokenizer;

#[cfg(target_os = "macos")]
extern "C" {
    fn rad_mtl_audio_bias_add(s: HipStream, x: *mut f32, bias: *const f32, t: i32, c: i32, act_mode: i32) -> i32;
    fn rad_mtl_audio_haru_conv1d_ct(s: HipStream, x: *const f32, w: *const f32, b: *const f32, out: *mut f32, c_in: i32, t_in: i32, c_out: i32, k: i32, stride: i32) -> i32;
    fn rad_mtl_audio_haru_conv_tr1d_ct(s: HipStream, x: *const f32, w: *const f32, b: *const f32, out: *mut f32, c_in: i32, t_in: i32, c_out: i32, k: i32, stride: i32) -> i32;
    fn rad_mtl_audio_haru_convnext_dw_ct(s: HipStream, x: *const f32, inv_rms: *mut f32, norm_w: *const f32, conv_w: *const f32, conv_b: *const f32, gamma: *const f32, out: *mut f32, c: i32, len: i32, k: i32) -> i32;
    fn rad_mtl_audio_haru_ct_rmsnorm_to_tc(s: HipStream, x_ct: *const f32, norm_w: *const f32, out_tc: *mut f32, c: i32, len: i32) -> i32;
    fn rad_mtl_audio_haru_tc_scale_add_to_ct(s: HipStream, x_ct: *mut f32, h_tc: *const f32, gamma: *const f32, c: i32, len: i32) -> i32;
    fn rad_mtl_audio_haru_ct_to_tc(s: HipStream, x_ct: *const f32, out_tc: *mut f32, c: i32, len: i32) -> i32;
    fn rad_mtl_audio_haru_up_col_to_ct(s: HipStream, cols: *const f32, b: *const f32, out_ct: *mut f32, t_in: i32, c_out: i32, k: i32, stride: i32) -> i32;
}

fn haru_ensure_buf(slot: &mut Option<DevBuf>, bytes: usize) -> Result<&mut DevBuf> {
    let need = bytes.max(4);
    let realloc = slot.as_ref().map(|b| b.len < need).unwrap_or(true);
    if realloc {
        *slot = Some(dev_alloc(need)?);
    }
    Ok(slot.as_mut().unwrap())
}

#[cfg(target_os = "macos")]
struct HaruCodecGpuScratch {
    cur: Option<DevBuf>,
    tmp: Option<DevBuf>,
    inv_rms: Option<DevBuf>,
    tc_in: Option<DevBuf>,
    tc_mid: Option<DevBuf>,
    tc_out: Option<DevBuf>,
    d_xq: Option<DevBuf>,
}

#[cfg(target_os = "macos")]
unsafe impl Send for HaruCodecGpuScratch {}

#[cfg(target_os = "macos")]
impl HaruCodecGpuScratch {
    fn new() -> Self {
        Self { cur: None, tmp: None, inv_rms: None, tc_in: None, tc_mid: None, tc_out: None, d_xq: None }
    }
}

struct MeanFlowScratch {
    d_xq: DevBuf,
    d_z: DevBuf,
    d_c_in: Option<DevBuf>,
    d_cond_proj: DevBuf,
    d_x: DevBuf,
    d_c: DevBuf,
    d_sin: DevBuf,
    d_tmid: DevBuf,
    d_tout: DevBuf,
    d_ada_out: DevBuf,
    d_xn: DevBuf,
    d_xm: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_act: DevBuf,
    d_down: DevBuf,
    d_fa: DevBuf,
    d_vel: DevBuf,
}

unsafe impl Send for MeanFlowScratch {}

struct AudioProjScratch {
    d_in: DevBuf,
    d_m: DevBuf,
    d_m2: DevBuf,
    d_o: DevBuf,
}

unsafe impl Send for AudioProjScratch {}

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

fn conv1d_causal(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    w: &[f32],
    b: &[f32],
    c_out: usize,
    kernel: usize,
    stride: usize,
) -> (Vec<f32>, usize) {
    let stride = stride.max(1);
    if t_in == 0 || c_in == 0 || c_out == 0 || kernel == 0 {
        return (Vec::new(), 0);
    }
    let t_out = (t_in + stride - 1) / stride;
    let pad_left = kernel.saturating_sub(stride);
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
                        let w_base = (co * c_in + ci) * kernel;
                        for k in 0..kernel {
                            let wv = w[w_base + k];
                            if wv == 0.0 {
                                continue;
                            }
                            for to in 0..t_out {
                                let src_i = (to * stride + k) as isize - pad_left as isize;
                                if src_i >= 0 && (src_i as usize) < t_in {
                                    o_row[to] += x_row[src_i as usize] * wv;
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    (out, t_out)
}

fn conv_transpose1d_causal_cpu(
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
                            let base_t = ti * stride;
                            let k_max = kernel.min(t_out.saturating_sub(base_t));
                            for k in 0..k_max {
                                o_row[base_t + k] += xv * w[w_base + k];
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
    #[cfg(target_os = "macos")]
    d_conv_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_conv_b: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_norm_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_ffn_norm_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_fc1_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_fc1_b: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_fc2_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_fc2_b: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_gamma: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_ffn_gamma: Option<DevBuf>,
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
        #[cfg(target_os = "macos")]
        let (d_conv_w, d_conv_b, d_norm_w, d_ffn_norm_w, d_fc1_w, d_fc1_b, d_fc2_w, d_fc2_b, d_gamma, d_ffn_gamma) = (
            upload_f32(&conv_w).ok(),
            upload_f32(&conv_b).ok(),
            upload_f32(&norm_w).ok(),
            upload_f32(&ffn_norm_w).ok(),
            if fc1_gpu.is_none() && !fc1_w.is_empty() { upload_f32(&fc1_w).ok() } else { None },
            if fc1_gpu.is_none() && !fc1_b.is_empty() { upload_f32(&fc1_b).ok() } else { None },
            if fc2_gpu.is_none() && !fc2_w.is_empty() { upload_f32(&fc2_w).ok() } else { None },
            if fc2_gpu.is_none() && !fc2_b.is_empty() { upload_f32(&fc2_b).ok() } else { None },
            upload_f32(&gamma).ok(),
            upload_f32(&ffn_gamma).ok(),
        );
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
            #[cfg(target_os = "macos")]
            d_conv_w,
            #[cfg(target_os = "macos")]
            d_conv_b,
            #[cfg(target_os = "macos")]
            d_norm_w,
            #[cfg(target_os = "macos")]
            d_ffn_norm_w,
            #[cfg(target_os = "macos")]
            d_fc1_w,
            #[cfg(target_os = "macos")]
            d_fc1_b,
            #[cfg(target_os = "macos")]
            d_fc2_w,
            #[cfg(target_os = "macos")]
            d_fc2_b,
            #[cfg(target_os = "macos")]
            d_gamma,
            #[cfg(target_os = "macos")]
            d_ffn_gamma,
        })
    }

    #[cfg(target_os = "macos")]
    fn forward_gpu(&self, s: HipStream, sc: &mut HaruCodecGpuScratch, len: usize) -> Result<bool> {
        let c = self.channels;
        if len == 0 {
            return Ok(true);
        }
        let (Some(ref cw), Some(ref cb), Some(ref nw), Some(ref fnw), Some(ref gm), Some(ref fgm)) =
            (&self.d_conv_w, &self.d_conv_b, &self.d_norm_w, &self.d_ffn_norm_w, &self.d_gamma, &self.d_ffn_gamma)
        else {
            return Ok(false);
        };
        let bytes = c * len * 4;
        let inv_ptr = haru_ensure_buf(&mut sc.inv_rms, len * 4)?.ptr as *mut f32;
        let tmp_ptr = haru_ensure_buf(&mut sc.tmp, bytes)?.ptr as *mut f32;
        let cur_ptr = sc.cur.as_ref().unwrap().ptr as *const f32;
        unsafe {
            rad_mtl_audio_haru_convnext_dw_ct(
                s, cur_ptr, inv_ptr, nw.ptr as *const f32, cw.ptr as *const f32, cb.ptr as *const f32, gm.ptr as *const f32, tmp_ptr, c as i32, len as i32, self.kernel as i32,
            );
        }
        std::mem::swap(&mut sc.cur, &mut sc.tmp);
        let cur_mut = sc.cur.as_ref().unwrap().ptr as *mut f32;
        let tc_in_ptr = haru_ensure_buf(&mut sc.tc_in, bytes)?.ptr as *mut f32;
        let tc_mid_ptr = haru_ensure_buf(&mut sc.tc_mid, len * self.hidden * 4)?.ptr as *mut f32;
        let tc_out_ptr = haru_ensure_buf(&mut sc.tc_out, bytes)?.ptr as *mut f32;
        unsafe {
            rad_mtl_audio_haru_ct_rmsnorm_to_tc(s, cur_mut as *const f32, fnw.ptr as *const f32, tc_in_ptr, c as i32, len as i32);
        }
        if let (Some(ref g1), Some(ref g2)) = (&self.fc1_gpu, &self.fc2_gpu) {
            let max_k = c.max(self.hidden);
            let xq_ptr = haru_ensure_buf(&mut sc.d_xq, len * ((max_k + 31) / 32) * 40)?.ptr;
            g1.matmul(s, tc_in_ptr as *const f32, xq_ptr, tc_mid_ptr, len)?;
            unsafe { ops::rad_gelu_f32(s, tc_mid_ptr, len * self.hidden); }
            g2.matmul(s, tc_mid_ptr as *const f32, xq_ptr, tc_out_ptr, len)?;
            unsafe {
                rad_mtl_audio_haru_tc_scale_add_to_ct(s, cur_mut, tc_out_ptr as *const f32, fgm.ptr as *const f32, c as i32, len as i32);
            }
            return Ok(true);
        }
        if let (Some(ref w1), Some(ref b1), Some(ref w2), Some(ref b2)) = (&self.d_fc1_w, &self.d_fc1_b, &self.d_fc2_w, &self.d_fc2_b) {
            unsafe {
                ops::rad_gemm_f32(s, w1.ptr as *const f32, tc_in_ptr as *const f32, tc_mid_ptr, self.hidden as i32, c as i32, len as i32);
                rad_mtl_audio_bias_add(s, tc_mid_ptr, b1.ptr as *const f32, len as i32, self.hidden as i32, 1);
                ops::rad_gemm_f32(s, w2.ptr as *const f32, tc_mid_ptr as *const f32, tc_out_ptr, c as i32, self.hidden as i32, len as i32);
                rad_mtl_audio_bias_add(s, tc_out_ptr, b2.ptr as *const f32, len as i32, c as i32, 0);
                rad_mtl_audio_haru_tc_scale_add_to_ct(s, cur_mut, tc_out_ptr as *const f32, fgm.ptr as *const f32, c as i32, len as i32);
            }
            return Ok(true);
        }
        Ok(false)
    }

    fn forward(&self, s: HipStream, x: &mut [f32], len: usize, d_xq: &mut DevBuf) -> Result<()> {
        let c = self.channels;
        if x.len() != c * len || len == 0 {
            return Ok(());
        }
        let pad_left = self.kernel.saturating_sub(1);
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
                                let ti = t as isize + k as isize - pad_left as isize;
                                if ti >= 0 && (ti as usize) < len {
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
            let tile_b = 1024usize;
            let max_cur = tile_b.min(len);
            let max_k = c.max(self.hidden);
            let need_xq = max_cur * ((max_k + 31) / 32) * 40;
            if d_xq.len < need_xq {
                *d_xq = dev_alloc(need_xq.max(4096))?;
            }
            let mut d_in = dev_alloc(max_cur * c * 4)?;
            let d_mid = dev_alloc(max_cur * self.hidden * 4)?;
            let d_out = dev_alloc(max_cur * c * 4)?;
            let mut h2 = vec![0.0f32; len * c];
            let mut off = 0usize;
            while off < len {
                let cur = (len - off).min(tile_b);
                let in_sl = &x_tc[off * c..(off + cur) * c];
                let raw_in = unsafe { std::slice::from_raw_parts(in_sl.as_ptr() as *const u8, in_sl.len() * 4) };
                dev_copy_from(&mut d_in, raw_in, Some(s))?;
                g1.matmul(s, d_in.ptr as *const f32, d_xq.ptr, d_mid.ptr as *mut f32, cur)?;
                unsafe {
                    ops::rad_gelu_f32(s, d_mid.ptr as *mut f32, cur * self.hidden);
                }
                g2.matmul(s, d_mid.ptr as *const f32, d_xq.ptr, d_out.ptr as *mut f32, cur)?;
                unsafe { rad_hip::hipStreamSynchronize(s); }
                let out_sl = &mut h2[off * c..(off + cur) * c];
                let raw_out = unsafe { std::slice::from_raw_parts_mut(out_sl.as_mut_ptr() as *mut u8, out_sl.len() * 4) };
                dev_copy_to_host(&d_out, raw_out)?;
                off += cur;
            }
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
    #[cfg(target_os = "macos")]
    d_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_b: Option<DevBuf>,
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
        #[cfg(target_os = "macos")]
        let d_w = if gpu_w.is_none() && !keep_w.is_empty() { upload_f32(&keep_w).ok() } else { None };
        #[cfg(target_os = "macos")]
        let d_b = upload_f32(&b).ok();
        Some(Self {
            gpu_w,
            w: keep_w,
            b,
            c_in,
            c_out,
            kernel,
            stride,
            #[cfg(target_os = "macos")]
            d_w,
            #[cfg(target_os = "macos")]
            d_b,
        })
    }

    #[cfg(target_os = "macos")]
    fn forward_gpu(&self, s: HipStream, sc: &mut HaruCodecGpuScratch, t_in: usize) -> Result<bool> {
        let Some(ref db) = self.d_b else { return Ok(false); };
        let t_out = t_in * self.stride;
        let out_ptr = haru_ensure_buf(&mut sc.tmp, self.c_out * t_out * 4)?.ptr as *mut f32;
        if let Some(ref gw) = self.gpu_w {
            let tc_in_ptr = haru_ensure_buf(&mut sc.tc_in, t_in * self.c_in * 4)?.ptr as *mut f32;
            let n_col = self.c_out * self.kernel;
            let cols_ptr = haru_ensure_buf(&mut sc.tc_mid, t_in * n_col * 4)?.ptr as *mut f32;
            let xq_ptr = haru_ensure_buf(&mut sc.d_xq, t_in * ((self.c_in + 31) / 32) * 40)?.ptr;
            let cur_ptr = sc.cur.as_ref().unwrap().ptr as *const f32;
            unsafe {
                rad_mtl_audio_haru_ct_to_tc(s, cur_ptr, tc_in_ptr, self.c_in as i32, t_in as i32);
            }
            gw.matmul(s, tc_in_ptr as *const f32, xq_ptr, cols_ptr, t_in)?;
            unsafe {
                rad_mtl_audio_haru_up_col_to_ct(s, cols_ptr as *const f32, db.ptr as *const f32, out_ptr, t_in as i32, self.c_out as i32, self.kernel as i32, self.stride as i32);
            }
            std::mem::swap(&mut sc.cur, &mut sc.tmp);
            return Ok(true);
        }
        if let Some(ref dw) = self.d_w {
            let cur_ptr = sc.cur.as_ref().unwrap().ptr as *const f32;
            unsafe {
                rad_mtl_audio_haru_conv_tr1d_ct(s, cur_ptr, dw.ptr as *const f32, db.ptr as *const f32, out_ptr, self.c_in as i32, t_in as i32, self.c_out as i32, self.kernel as i32, self.stride as i32);
            }
            std::mem::swap(&mut sc.cur, &mut sc.tmp);
            return Ok(true);
        }
        Ok(false)
    }

    fn forward(&self, s: HipStream, x: &[f32], t_in: usize, d_xq: &mut DevBuf) -> Result<Vec<f32>> {
        if let Some(ref gw) = self.gpu_w {
            let t_out = t_in * self.stride;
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
                                let base_t = ti * self.stride;
                                let c_row = &cols_ref[ti * n_col + col_off..ti * n_col + col_off + self.kernel];
                                let k_max = self.kernel.min(t_out.saturating_sub(base_t));
                                for k in 0..k_max {
                                    o_row[base_t + k] += c_row[k];
                                }
                            }
                        }
                    });
                }
            });
            Ok(out)
        } else {
            Ok(conv_transpose1d_causal_cpu(x, self.c_in, t_in, &self.w, &self.b, self.c_out, self.kernel, self.stride))
        }
    }
}

struct DownsampleConv1d {
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    #[cfg(target_os = "macos")]
    d_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_b: Option<DevBuf>,
}

impl DownsampleConv1d {
    fn try_load(src: &WeightSource, prefix: &str, stride: usize) -> Option<Self> {
        let wn = format!("{prefix}.weight");
        if !src.has_tensor(&wn) {
            return None;
        }
        let sh = src.tensor_shape(&wn).ok()?;
        if sh.len() != 3 {
            return None;
        }
        let c_out = sh[0];
        let c_in = sh[1];
        let kernel = sh[2];
        let w = src.load_f32(&wn).ok()?;
        let b = src.load_f32(&format!("{prefix}.bias")).unwrap_or_else(|_| vec![0.0; c_out]);
        #[cfg(target_os = "macos")]
        let (d_w, d_b) = (upload_f32(&w).ok(), upload_f32(&b).ok());
        Some(Self {
            w,
            b,
            c_in,
            c_out,
            kernel,
            stride,
            #[cfg(target_os = "macos")]
            d_w,
            #[cfg(target_os = "macos")]
            d_b,
        })
    }
}

struct HaruCodec {
    latent_dim: usize,
    latent_scale: f32,
    latent_bias: f32,
    enc_stem_w: Vec<f32>,
    enc_stem_b: Vec<f32>,
    enc_stem_c_out: usize,
    enc_stem_k: usize,
    enc_stages: Vec<Vec<ConvNeXtBlock1d>>,
    enc_downs: Vec<DownsampleConv1d>,
    enc_head_w: Vec<f32>,
    enc_head_b: Vec<f32>,
    enc_head_c_in: usize,
    enc_head_k: usize,
    silence_norm: Vec<f32>,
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
    #[cfg(target_os = "macos")]
    d_enc_stem_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_enc_stem_b: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_enc_head_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_enc_head_b: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_dec_stem_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_dec_stem_b: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_dec_head_w: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    d_dec_head_b: Option<DevBuf>,
    #[cfg(target_os = "macos")]
    gpu_sc: Mutex<HaruCodecGpuScratch>,
}

impl HaruCodec {
    fn load(src: &WeightSource, latent_dim: usize, stream: HipStream) -> Self {
        let ratios = [8usize, 5, 5, 4, 2, 2];
        let enc_strides = [2usize, 2, 4, 5, 5, 8];
        let enc_stem_sh = src.tensor_shape("codec.encoder.stem.weight").unwrap_or_else(|_| vec![32, 1, 7]);
        let enc_stem_w = src.load_f32("codec.encoder.stem.weight").unwrap_or_default();
        let enc_stem_b = src.load_f32("codec.encoder.stem.bias").unwrap_or_default();
        let enc_stem_c_out = enc_stem_sh.first().copied().unwrap_or(32);
        let enc_stem_k = enc_stem_sh.get(2).copied().unwrap_or(7);
        let mut enc_stages = Vec::new();
        for s in 0..7 {
            let mut e_blocks = Vec::new();
            let max_b = if s == 6 { 8 } else { 3 };
            for b in 0..max_b {
                if let Some(blk) = ConvNeXtBlock1d::try_load(src, &format!("codec.encoder.stages.{s}.{b}")) {
                    e_blocks.push(blk);
                }
            }
            enc_stages.push(e_blocks);
        }
        let mut enc_downs = Vec::new();
        for (i, &st) in enc_strides.iter().enumerate() {
            if let Some(d) = DownsampleConv1d::try_load(src, &format!("codec.encoder.down.{i}"), st) {
                enc_downs.push(d);
            }
        }
        let enc_head_sh = src.tensor_shape("codec.encoder.head.weight").unwrap_or_else(|_| vec![latent_dim, 2048, 7]);
        let enc_head_w = src.load_f32("codec.encoder.head.weight").unwrap_or_default();
        let enc_head_b = src.load_f32("codec.encoder.head.bias").unwrap_or_else(|_| vec![0.0; latent_dim]);
        let enc_head_c_in = enc_head_sh.get(1).copied().unwrap_or(2048);
        let enc_head_k = enc_head_sh.get(2).copied().unwrap_or(7);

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

        #[cfg(target_os = "macos")]
        let (d_enc_stem_w, d_enc_stem_b, d_enc_head_w, d_enc_head_b, d_dec_stem_w, d_dec_stem_b, d_dec_head_w, d_dec_head_b) = (
            if !enc_stem_w.is_empty() { upload_f32(&enc_stem_w).ok() } else { None },
            if !enc_stem_b.is_empty() { upload_f32(&enc_stem_b).ok() } else { None },
            if !enc_head_w.is_empty() { upload_f32(&enc_head_w).ok() } else { None },
            if !enc_head_b.is_empty() { upload_f32(&enc_head_b).ok() } else { None },
            if !dec_stem_w.is_empty() { upload_f32(&dec_stem_w).ok() } else { None },
            if !dec_stem_b.is_empty() { upload_f32(&dec_stem_b).ok() } else { None },
            if !dec_head_w.is_empty() { upload_f32(&dec_head_w).ok() } else { None },
            if !dec_head_b.is_empty() { upload_f32(&dec_head_b).ok() } else { None },
        );

        let mut codec = Self {
            latent_dim,
            latent_scale,
            latent_bias,
            enc_stem_w,
            enc_stem_b,
            enc_stem_c_out,
            enc_stem_k,
            enc_stages,
            enc_downs,
            enc_head_w,
            enc_head_b,
            enc_head_c_in,
            enc_head_k,
            silence_norm: vec![0.0f32; latent_dim],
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
            #[cfg(target_os = "macos")]
            d_enc_stem_w,
            #[cfg(target_os = "macos")]
            d_enc_stem_b,
            #[cfg(target_os = "macos")]
            d_enc_head_w,
            #[cfg(target_os = "macos")]
            d_enc_head_b,
            #[cfg(target_os = "macos")]
            d_dec_stem_w,
            #[cfg(target_os = "macos")]
            d_dec_stem_b,
            #[cfg(target_os = "macos")]
            d_dec_head_w,
            #[cfg(target_os = "macos")]
            d_dec_head_b,
            #[cfg(target_os = "macos")]
            gpu_sc: Mutex::new(HaruCodecGpuScratch::new()),
        };
        let sil_pcm = vec![0.0f32; 4 * HARU_FRAME_SAMPLES];
        if let Ok(frames) = codec.encode_pcm_raw(stream, &sil_pcm) {
            if let Some(last) = frames.last() {
                codec.silence_norm = codec.scale_latent(last);
            }
        }
        codec
    }

    fn scale_latent(&self, raw: &[f32]) -> Vec<f32> {
        raw.iter().map(|&v| (v + self.latent_bias) * self.latent_scale).collect()
    }

    #[cfg(target_os = "macos")]
    fn encode_pcm_raw_gpu(&self, s: HipStream, x: &[f32], pad_len: usize) -> Result<Option<Vec<Vec<f32>>>> {
        let (Some(ref sw), Some(ref sb), Some(ref hw), Some(ref hb)) =
            (&self.d_enc_stem_w, &self.d_enc_stem_b, &self.d_enc_head_w, &self.d_enc_head_b)
        else {
            return Ok(None);
        };
        let mut sc_guard = self.gpu_sc.lock().map_err(|_| anyhow!("haru codec scratch poisoned"))?;
        let sc = &mut *sc_guard;
        {
            let b = haru_ensure_buf(&mut sc.tmp, pad_len * 4)?;
            let raw = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, pad_len * 4) };
            dev_copy_from(b, raw, Some(s))?;
        }
        let mut cur_t = pad_len;
        let mut cur_c = self.enc_stem_c_out;
        let out_ptr = haru_ensure_buf(&mut sc.cur, cur_c * cur_t * 4)?.ptr as *mut f32;
        let in_ptr = sc.tmp.as_ref().unwrap().ptr as *const f32;
        unsafe {
            rad_mtl_audio_haru_conv1d_ct(s, in_ptr, sw.ptr as *const f32, sb.ptr as *const f32, out_ptr, 1, pad_len as i32, cur_c as i32, self.enc_stem_k as i32, 1);
        }
        for (si, stage) in self.enc_stages.iter().enumerate() {
            for blk in stage {
                if blk.channels == cur_c {
                    if !blk.forward_gpu(s, sc, cur_t)? {
                        return Ok(None);
                    }
                }
            }
            if let Some(dn) = self.enc_downs.get(si) {
                if dn.c_in == cur_c {
                    let (Some(ref dw), Some(ref db)) = (&dn.d_w, &dn.d_b) else { return Ok(None); };
                    let nt = (cur_t + dn.stride - 1) / dn.stride;
                    let dst_ptr = haru_ensure_buf(&mut sc.tmp, dn.c_out * nt * 4)?.ptr as *mut f32;
                    let src_ptr = sc.cur.as_ref().unwrap().ptr as *const f32;
                    unsafe {
                        rad_mtl_audio_haru_conv1d_ct(s, src_ptr, dw.ptr as *const f32, db.ptr as *const f32, dst_ptr, dn.c_in as i32, cur_t as i32, dn.c_out as i32, dn.kernel as i32, dn.stride as i32);
                    }
                    std::mem::swap(&mut sc.cur, &mut sc.tmp);
                    cur_c = dn.c_out;
                    cur_t = nt;
                }
            }
        }
        if cur_c != self.enc_head_c_in {
            return Ok(None);
        }
        let dst_ptr = haru_ensure_buf(&mut sc.tmp, self.latent_dim * cur_t * 4)?.ptr as *mut f32;
        let src_ptr = sc.cur.as_ref().unwrap().ptr as *const f32;
        unsafe {
            rad_mtl_audio_haru_conv1d_ct(s, src_ptr, hw.ptr as *const f32, hb.ptr as *const f32, dst_ptr, cur_c as i32, cur_t as i32, self.latent_dim as i32, self.enc_head_k as i32, 1);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut out_ct = vec![0.0f32; self.latent_dim * cur_t];
        let raw = unsafe { std::slice::from_raw_parts_mut(out_ct.as_mut_ptr() as *mut u8, out_ct.len() * 4) };
        dev_copy_to_host(sc.tmp.as_ref().unwrap(), raw)?;
        let mut frames = Vec::with_capacity(cur_t);
        for t in 0..cur_t {
            let mut f = vec![0.0f32; self.latent_dim];
            for c in 0..self.latent_dim {
                f[c] = out_ct[c * cur_t + t];
            }
            frames.push(f);
        }
        Ok(Some(frames))
    }

    #[cfg(target_os = "macos")]
    fn decode_frames_gpu(&self, s: HipStream, lat: &[f32], n_frames: usize) -> Result<Option<Vec<f32>>> {
        let (Some(ref sw), Some(ref sb), Some(ref hw), Some(ref hb)) =
            (&self.d_dec_stem_w, &self.d_dec_stem_b, &self.d_dec_head_w, &self.d_dec_head_b)
        else {
            return Ok(None);
        };
        let mut sc_guard = self.gpu_sc.lock().map_err(|_| anyhow!("haru codec scratch poisoned"))?;
        let sc = &mut *sc_guard;
        {
            let b = haru_ensure_buf(&mut sc.tmp, lat.len() * 4)?;
            let raw = unsafe { std::slice::from_raw_parts(lat.as_ptr() as *const u8, lat.len() * 4) };
            dev_copy_from(b, raw, Some(s))?;
        }
        let mut cur_t = n_frames;
        let mut cur_c = self.dec_stem_c_out;
        let out_ptr = haru_ensure_buf(&mut sc.cur, cur_c * cur_t * 4)?.ptr as *mut f32;
        let in_ptr = sc.tmp.as_ref().unwrap().ptr as *const f32;
        unsafe {
            rad_mtl_audio_haru_conv1d_ct(s, in_ptr, sw.ptr as *const f32, sb.ptr as *const f32, out_ptr, self.latent_dim as i32, n_frames as i32, cur_c as i32, self.dec_stem_k as i32, 1);
        }
        for (si, stage) in self.dec_stages.iter().enumerate() {
            for blk in stage {
                if blk.channels == cur_c {
                    if !blk.forward_gpu(s, sc, cur_t)? {
                        return Ok(None);
                    }
                }
            }
            if let Some(up) = self.dec_ups.get(si) {
                if up.c_in == cur_c {
                    if !up.forward_gpu(s, sc, cur_t)? {
                        return Ok(None);
                    }
                    cur_c = up.c_out;
                    cur_t *= up.stride;
                }
            }
        }
        if cur_c != self.dec_head_c_in {
            return Ok(None);
        }
        let dst_ptr = haru_ensure_buf(&mut sc.tmp, cur_t * 4)?.ptr as *mut f32;
        let src_ptr = sc.cur.as_ref().unwrap().ptr as *const f32;
        unsafe {
            rad_mtl_audio_haru_conv1d_ct(s, src_ptr, hw.ptr as *const f32, hb.ptr as *const f32, dst_ptr, cur_c as i32, cur_t as i32, 1, self.dec_head_k as i32, 1);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut pcm = vec![0.0f32; cur_t];
        let raw = unsafe { std::slice::from_raw_parts_mut(pcm.as_mut_ptr() as *mut u8, cur_t * 4) };
        dev_copy_to_host(sc.tmp.as_ref().unwrap(), raw)?;
        Ok(Some(pcm))
    }

    fn encode_pcm_raw(&self, s: HipStream, pcm_24k: &[f32]) -> Result<Vec<Vec<f32>>> {
        if pcm_24k.is_empty() || self.enc_stem_w.is_empty() || self.enc_downs.is_empty() || self.enc_head_w.is_empty() {
            let n = ((pcm_24k.len() + HARU_FRAME_SAMPLES - 1) / HARU_FRAME_SAMPLES).max(1);
            return Ok(vec![vec![0.0f32; self.latent_dim]; n]);
        }
        let n_frames = (pcm_24k.len() + HARU_FRAME_SAMPLES - 1) / HARU_FRAME_SAMPLES;
        let pad_len = n_frames * HARU_FRAME_SAMPLES;
        let mut x = vec![0.0f32; pad_len];
        x[..pcm_24k.len()].copy_from_slice(pcm_24k);
        #[cfg(target_os = "macos")]
        {
            if std::env::var("RAD_AUDIO_GPU_CODEC").map(|v| v != "0").unwrap_or(true) {
                if let Some(frames) = self.encode_pcm_raw_gpu(s, &x, pad_len)? {
                    return Ok(frames);
                }
            }
        }
        let (mut cur, mut cur_t) = conv1d_causal(&x, 1, pad_len, &self.enc_stem_w, &self.enc_stem_b, self.enc_stem_c_out, self.enc_stem_k, 1);
        let mut cur_c = self.enc_stem_c_out;
        let mut d_xq = dev_alloc(64 * 1024)?;
        for (si, stage) in self.enc_stages.iter().enumerate() {
            for blk in stage {
                if blk.channels == cur_c && cur.len() == cur_c * cur_t {
                    blk.forward(s, &mut cur, cur_t, &mut d_xq)?;
                }
            }
            if let Some(dn) = self.enc_downs.get(si) {
                if dn.c_in == cur_c {
                    let (next, nt) = conv1d_causal(&cur, dn.c_in, cur_t, &dn.w, &dn.b, dn.c_out, dn.kernel, dn.stride);
                    cur = next;
                    cur_c = dn.c_out;
                    cur_t = nt;
                }
            }
        }
        let (out_ct, out_t) = if cur_c == self.enc_head_c_in {
            conv1d_causal(&cur, cur_c, cur_t, &self.enc_head_w, &self.enc_head_b, self.latent_dim, self.enc_head_k, 1)
        } else {
            (vec![0.0f32; self.latent_dim * n_frames], n_frames)
        };
        let mut frames = Vec::with_capacity(out_t);
        for t in 0..out_t {
            let mut f = vec![0.0f32; self.latent_dim];
            for c in 0..self.latent_dim {
                f[c] = out_ct[c * out_t + t];
            }
            frames.push(f);
        }
        Ok(frames)
    }

    fn encode_pcm_norm(&self, s: HipStream, pcm_24k: &[f32]) -> Vec<Vec<f32>> {
        let is_silent = pcm_24k.iter().all(|&v| v.abs() < 1e-6);
        if is_silent {
            let n = ((pcm_24k.len() + HARU_FRAME_SAMPLES - 1) / HARU_FRAME_SAMPLES).max(1);
            return vec![self.silence_norm.clone(); n];
        }
        match self.encode_pcm_raw(s, pcm_24k) {
            Ok(raws) => raws.iter().map(|r| self.scale_latent(r)).collect(),
            Err(_) => {
                let n = ((pcm_24k.len() + HARU_FRAME_SAMPLES - 1) / HARU_FRAME_SAMPLES).max(1);
                vec![self.silence_norm.clone(); n]
            }
        }
    }

    fn decode_frames(&self, s: HipStream, frames_norm: &[Vec<f32>]) -> Result<Vec<f32>> {
        let n_frames = frames_norm.len();
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let inv_scale = 1.0 / self.latent_scale.max(1e-4);
        let mut lat = vec![0.0f32; self.latent_dim * n_frames];
        for (t, f) in frames_norm.iter().enumerate() {
            for c in 0..self.latent_dim.min(f.len()) {
                lat[c * n_frames + t] = f[c] * inv_scale - self.latent_bias;
            }
        }
        if self.dec_stem_w.is_empty() || self.dec_ups.is_empty() {
            return Ok(vec![0.0f32; n_frames * HARU_FRAME_SAMPLES]);
        }
        #[cfg(target_os = "macos")]
        let gpu_pcm = if std::env::var("RAD_AUDIO_GPU_CODEC").map(|v| v != "0").unwrap_or(true) {
            self.decode_frames_gpu(s, &lat, n_frames)?
        } else {
            None
        };
        #[cfg(not(target_os = "macos"))]
        let gpu_pcm: Option<Vec<f32>> = None;
        let mut pcm = if let Some(p) = gpu_pcm {
            p
        } else {
            let (mut cur, mut cur_t) = conv1d_causal(
                &lat,
                self.latent_dim,
                n_frames,
                &self.dec_stem_w,
                &self.dec_stem_b,
                self.dec_stem_c_out,
                self.dec_stem_k,
                1,
            );
            let mut cur_c = self.dec_stem_c_out;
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

            if !self.dec_head_w.is_empty() && cur_c == self.dec_head_c_in {
                conv1d_causal(&cur, cur_c, cur_t, &self.dec_head_w, &self.dec_head_b, 1, self.dec_head_k, 1).0
            } else {
                vec![0.0f32; cur_t]
            }
        };
        let mut peak = 0.0f32;
        for v in &mut pcm {
            if !v.is_finite() {
                *v = 0.0;
            } else {
                *v = v.clamp(-1.0, 1.0);
                peak = peak.max(v.abs());
            }
        }
        if peak > 1e-4 && peak < 0.15 {
            let gain = (0.45 / peak).min(6.0);
            for v in &mut pcm {
                *v = (*v * gain).clamp(-1.0, 1.0);
            }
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

    fn forward_add_dev(
        &self,
        s: HipStream,
        val: f32,
        d_xq: &DevBuf,
        d_sin: &mut DevBuf,
        d_mid: &DevBuf,
        d_out: &DevBuf,
        d_accum: &DevBuf,
        hidden_dim: usize,
    ) -> Result<()> {
        let (Some(ref f1), Some(ref f2)) = (&self.fc1, &self.fc2) else {
            return Ok(());
        };
        let sin_v = sinusoidal_embed(val, f1.n_in);
        let raw_s = unsafe { std::slice::from_raw_parts(sin_v.as_ptr() as *const u8, sin_v.len() * 4) };
        dev_copy_from(d_sin, raw_s, Some(s))?;
        f1.matmul(s, d_sin.ptr as *const f32, d_xq.ptr, d_mid.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(s, d_mid.ptr as *const f32, d_mid.ptr as *mut f32, f1.n_out as i32);
        }
        f2.matmul(s, d_mid.ptr as *const f32, d_xq.ptr, d_out.ptr as *mut f32, 1)?;
        unsafe {
            ops::rad_vec_add(s, d_accum.ptr as *const f32, d_out.ptr as *const f32, d_accum.ptr as *mut f32, hidden_dim.min(f2.n_out) as i32);
        }
        Ok(())
    }
}

struct MeanFlowLayer {
    norm_w: DevBuf,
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
    ones_norm: DevBuf,
    latent_dim: usize,
    hidden_dim: usize,
    interval_embed: f32,
    num_steps: usize,
    norm_eps: f32,
    scratch: Mutex<Option<MeanFlowScratch>>,
}

impl MeanFlowHead {
    fn load(src: &WeightSource, hidden_dim: usize, latent_dim: usize, interval_embed: f32, num_steps: usize, norm_eps: f32) -> Self {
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
                let norm_v = src.load_f32(&format!("{p}.norm.weight")).unwrap_or_else(|_| vec![1.0; hidden_dim]);
                if let Ok(norm_w) = upload_f32(&norm_v) {
                    let ada = src.load_linear_gpu(&format!("{p}.ada.weight"), None, LinearFormat::Q8_0).ok();
                    layers.push(MeanFlowLayer { norm_w, ada, w_gate, w_up, w_down });
                }
            }
        }
        let final_ada = src
            .first_existing(&["head.final.ada.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q8_0).ok());
        let final_proj = src
            .first_existing(&["head.final.proj.weight", "head.out_proj.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        let ones_norm = upload_f32(&vec![1.0f32; hidden_dim]).unwrap_or_else(|_| dev_alloc(hidden_dim * 4).unwrap());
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
            ones_norm,
            latent_dim,
            hidden_dim,
            interval_embed,
            num_steps: num_steps.max(1),
            norm_eps,
            scratch: Mutex::new(None),
        }
    }

    fn sample(&self, s: HipStream, cond: &[f32], guidance: f32, rng: &mut SplitMix) -> Result<Vec<f32>> {
        let dim = self.hidden_dim;
        let mut z = vec![0.0f32; self.latent_dim];
        for v in &mut z {
            *v = rng.next_gaussian();
        }
        let max_ff = self.layers.iter().map(|l| l.w_gate.n_out).max().unwrap_or(dim * 4);
        let max_sin = self.t_embed.fc1.as_ref().map(|f| f.n_in).unwrap_or(dim).max(dim);
        let max_tmid = self.t_embed.fc1.as_ref().map(|f| f.n_out).unwrap_or(dim).max(dim);
        let mut guard = self.scratch.lock().map_err(|_| anyhow!("meanflow scratch poisoned"))?;
        if guard.is_none() {
            *guard = Some(MeanFlowScratch {
                d_xq: dev_alloc(((max_ff.max(dim) + 31) / 32) * 40)?,
                d_z: dev_alloc(self.latent_dim * 4)?,
                d_c_in: None,
                d_cond_proj: dev_alloc(dim * 4)?,
                d_x: dev_alloc(dim * 4)?,
                d_c: dev_alloc(dim * 4)?,
                d_sin: dev_alloc(max_sin * 4)?,
                d_tmid: dev_alloc(max_tmid * 4)?,
                d_tout: dev_alloc(dim * 4)?,
                d_ada_out: dev_alloc(dim * 3 * 4)?,
                d_xn: dev_alloc(dim * 4)?,
                d_xm: dev_alloc(dim * 4)?,
                d_gate: dev_alloc(max_ff * 4)?,
                d_up: dev_alloc(max_ff * 4)?,
                d_act: dev_alloc(max_ff * 4)?,
                d_down: dev_alloc(dim * 4)?,
                d_fa: dev_alloc(dim * 2 * 4)?,
                d_vel: dev_alloc(self.latent_dim * 4)?,
            });
        }
        let sc = guard.as_mut().unwrap();
        let raw_z_in = unsafe { std::slice::from_raw_parts(z.as_ptr() as *const u8, self.latent_dim * 4) };
        dev_copy_from(&mut sc.d_z, raw_z_in, Some(s))?;
        if let Some(ref cp) = self.cond_proj {
            let d_cin = haru_ensure_buf(&mut sc.d_c_in, cond.len() * 4)?;
            let raw_c = unsafe { std::slice::from_raw_parts(cond.as_ptr() as *const u8, cond.len() * 4) };
            dev_copy_from(d_cin, raw_c, Some(s))?;
            cp.matmul(s, d_cin.ptr as *const f32, sc.d_xq.ptr, sc.d_cond_proj.ptr as *mut f32, 1)?;
        } else {
            let mut cv = vec![0.0f32; dim];
            for i in 0..dim.min(cond.len()) {
                cv[i] = cond[i];
            }
            let raw_c = unsafe { std::slice::from_raw_parts(cv.as_ptr() as *const u8, dim * 4) };
            dev_copy_from(&mut sc.d_cond_proj, raw_c, Some(s))?;
        }

        let steps = self.num_steps.max(1);
        let h = 1.0 / (steps as f32);
        let omega = 1.0 - 1.0 / guidance.max(1.0);
        for i in 0..steps {
            let t = (i as f32) * h;
            if let Some(ref lp) = self.latent_proj {
                lp.matmul(s, sc.d_z.ptr as *const f32, sc.d_xq.ptr, sc.d_x.ptr as *mut f32, 1)?;
            } else {
                unsafe { ops::rad_zero_f32(s, sc.d_x.ptr as *mut f32, dim as i32); }
            }
            unsafe {
                ops::rad_copy_f32(s, sc.d_cond_proj.ptr as *const f32, sc.d_c.ptr as *mut f32, dim as i32);
            }
            self.t_embed.forward_add_dev(s, t, &sc.d_xq, &mut sc.d_sin, &sc.d_tmid, &sc.d_tout, &sc.d_c, dim)?;
            self.dt_embed.forward_add_dev(s, self.interval_embed, &sc.d_xq, &mut sc.d_sin, &sc.d_tmid, &sc.d_tout, &sc.d_c, dim)?;
            self.h_embed.forward_add_dev(s, h, &sc.d_xq, &mut sc.d_sin, &sc.d_tmid, &sc.d_tout, &sc.d_c, dim)?;
            self.omega_embed.forward_add_dev(s, omega, &sc.d_xq, &mut sc.d_sin, &sc.d_tmid, &sc.d_tout, &sc.d_c, dim)?;
            unsafe {
                ops_ext::rad_flux_silu(s, sc.d_c.ptr as *const f32, sc.d_c.ptr as *mut f32, dim as i32);
            }
            for layer in &self.layers {
                unsafe {
                    ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, layer.norm_w.ptr as *const f32, sc.d_xn.ptr as *mut f32, dim as i32, 1, self.norm_eps, 0.0);
                }
                if let Some(ref ada) = layer.ada {
                    ada.matmul(s, sc.d_c.ptr as *const f32, sc.d_xq.ptr, sc.d_ada_out.ptr as *mut f32, 1)?;
                    unsafe {
                        ops_ext::rad_flux_adaln_mod(s, sc.d_xn.ptr as *const f32, sc.d_ada_out.ptr as *const f32, sc.d_xm.ptr as *mut f32, dim as i32, 1, self.norm_eps, 3);
                    }
                } else {
                    unsafe {
                        ops::rad_copy_f32(s, sc.d_xn.ptr as *const f32, sc.d_xm.ptr as *mut f32, dim as i32);
                    }
                }
                layer.w_gate.matmul(s, sc.d_xm.ptr as *const f32, sc.d_xq.ptr, sc.d_gate.ptr as *mut f32, 1)?;
                layer.w_up.matmul(s, sc.d_xm.ptr as *const f32, sc.d_xq.ptr, sc.d_up.ptr as *mut f32, 1)?;
                let n_ff = layer.w_gate.n_out as i32;
                unsafe {
                    ops_ext::rad_llm_act_mul_q8(s, sc.d_gate.ptr as *const f32, sc.d_up.ptr as *const f32, sc.d_act.ptr as *mut f32, sc.d_xq.ptr, n_ff, 1, 0, 0);
                }
                layer.w_down.matmul(s, sc.d_act.ptr as *const f32, sc.d_xq.ptr, sc.d_down.ptr as *mut f32, 1)?;
                if layer.ada.is_some() {
                    unsafe {
                        let gate_ptr = (sc.d_ada_out.ptr as *const f32).add(2 * dim);
                        ops_ext::rad_flux_gated_res_add(s, sc.d_x.ptr as *mut f32, sc.d_down.ptr as *const f32, std::ptr::null(), gate_ptr, dim as i32, 1);
                    }
                } else {
                    unsafe {
                        ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_down.ptr as *const f32, dim as i32, 1);
                    }
                }
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, sc.d_x.ptr as *const f32, self.ones_norm.ptr as *const f32, sc.d_xn.ptr as *mut f32, dim as i32, 1, self.norm_eps, 0.0);
            }
            if let Some(ref fa) = self.final_ada {
                fa.matmul(s, sc.d_c.ptr as *const f32, sc.d_xq.ptr, sc.d_fa.ptr as *mut f32, 1)?;
                unsafe {
                    ops_ext::rad_flux_adaln_mod(s, sc.d_xn.ptr as *const f32, sc.d_fa.ptr as *const f32, sc.d_xm.ptr as *mut f32, dim as i32, 1, self.norm_eps, 3);
                }
            } else {
                unsafe {
                    ops::rad_copy_f32(s, sc.d_xn.ptr as *const f32, sc.d_xm.ptr as *mut f32, dim as i32);
                }
            }
            if let Some(ref fp) = self.final_proj {
                fp.matmul(s, sc.d_xm.ptr as *const f32, sc.d_xq.ptr, sc.d_vel.ptr as *mut f32, 1)?;
                unsafe {
                    ops_ext::rad_flux_euler_step(s, sc.d_z.ptr as *mut f32, sc.d_vel.ptr as *const f32, h, self.latent_dim as i32);
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let raw_z = unsafe { std::slice::from_raw_parts_mut(z.as_mut_ptr() as *mut u8, self.latent_dim * 4) };
        dev_copy_to_host(&sc.d_z, raw_z)?;
        Ok(z)
    }
}

struct AudioProj {
    fc1: GpuLinear,
    fc2: GpuLinear,
    norm_w: DevBuf,
    scratch: Mutex<Option<AudioProjScratch>>,
}

impl AudioProj {
    fn try_load(src: &WeightSource, prefix: &str, dim: usize) -> Option<Self> {
        let fc1 = src.load_linear_gpu(&format!("{prefix}.fc1.weight"), Some(&format!("{prefix}.fc1.bias")), LinearFormat::F32).ok()?;
        let fc2 = src.load_linear_gpu(&format!("{prefix}.fc2.weight"), Some(&format!("{prefix}.fc2.bias")), LinearFormat::F32).ok()?;
        let nw_v = src.load_f32(&format!("{prefix}.norm.weight")).unwrap_or_else(|_| vec![1.0; dim]);
        let norm_w = upload_f32(&nw_v).ok()?;
        Some(Self { fc1, fc2, norm_w, scratch: Mutex::new(None) })
    }

    fn forward(&self, s: HipStream, lat_norm: &[f32], d_xq: &DevBuf) -> Result<Vec<f32>> {
        let dim = self.fc2.n_out;
        let mut guard = self.scratch.lock().map_err(|_| anyhow!("audio proj scratch poisoned"))?;
        if guard.is_none() {
            *guard = Some(AudioProjScratch {
                d_in: dev_alloc(self.fc1.n_in.max(lat_norm.len()) * 4)?,
                d_m: dev_alloc(self.fc1.n_out * 4)?,
                d_m2: dev_alloc(self.fc1.n_out * 4)?,
                d_o: dev_alloc(dim * 4)?,
            });
        }
        let sc = guard.as_mut().unwrap();
        let raw_in = unsafe { std::slice::from_raw_parts(lat_norm.as_ptr() as *const u8, lat_norm.len() * 4) };
        dev_copy_from(&mut sc.d_in, raw_in, Some(s))?;
        self.fc1.matmul(s, sc.d_in.ptr as *const f32, d_xq.ptr, sc.d_m.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, sc.d_m.ptr as *const f32, self.norm_w.ptr as *const f32, sc.d_m2.ptr as *mut f32, self.fc1.n_out as i32, 1, 1e-6, 0.0);
        }
        self.fc2.matmul(s, sc.d_m2.ptr as *const f32, d_xq.ptr, sc.d_o.ptr as *mut f32, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let mut out = vec![0.0f32; dim];
        let raw_o = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, dim * 4) };
        dev_copy_to_host(&sc.d_o, raw_o)?;
        Ok(out)
    }
}

struct HaruDuplexState {
    initialized: bool,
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
        let mut interval_embed = 7.0f32;
        let mut num_steps = 1usize;
        let mut norm_eps = 1e-5f32;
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
                    if let Some(ie) = v["head"]["interval_embed"].as_f64() {
                        interval_embed = ie as f32;
                    }
                    if let Some(ns) = v["head"]["num_steps"].as_u64() {
                        num_steps = (ns as usize).max(1);
                    }
                    if let Some(ne) = v["head"]["norm_eps"].as_f64() {
                        norm_eps = ne as f32;
                    }
                }
            }
        }
        let codec = HaruCodec::load(&src, cfg.latent_dim, stream);
        let head = MeanFlowHead::load(&src, cfg.hidden_size, cfg.latent_dim, interval_embed, num_steps, norm_eps);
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
        let sil_lat = codec.silence_norm.clone();
        let duplex = Mutex::new(HaruDuplexState {
            initialized: false,
            prev_text_tok: HARU_PAD_TOKEN_ID,
            prev_model_latent: sil_lat,
            step_idx: 0,
        });

        eprintln!(
            "haru-4b loaded: llm_layers={}, mf_layers={}, enc_stages={}, dec_stages={}, dec_ups={}, latent_scale={:.4}, guidance={:.2}",
            llm.cfg.n_layer,
            head.layers.len(),
            codec.enc_stages.len(),
            codec.dec_stages.len(),
            codec.dec_ups.len(),
            codec.latent_scale,
            cfg.default_guidance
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
            st.initialized = false;
            st.prev_text_tok = HARU_PAD_TOKEN_ID;
            st.prev_model_latent = self.codec.silence_norm.clone();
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

    fn build_step_embed(&self, tok_id: i32, model_lat_norm: Option<&[f32]>, user_lat_norm: Option<&[f32]>) -> Result<Vec<f32>> {
        let dim = self.cfg.hidden_size;
        let mut x = vec![0.0f32; dim];
        self.lookup_tok_embed(tok_id, &mut x);
        if let (Some(ref mp), Some(ml)) = (&self.model_audio_proj, model_lat_norm) {
            let p = mp.forward(self.stream, ml, &self.d_xq)?;
            for (a, b) in x.iter_mut().zip(p.iter()) {
                *a += *b;
            }
        }
        if let (Some(ref up), Some(ul)) = (&self.user_audio_proj, user_lat_norm) {
            let p = up.forward(self.stream, ul, &self.d_xq)?;
            for (a, b) in x.iter_mut().zip(p.iter()) {
                *a += *b;
            }
        }
        Ok(x)
    }

    fn init_prompt_and_first_hidden(&self, system_prompt: &str, reference_audio: Option<&[f32]>) -> Result<(Vec<f32>, i32)> {
        let card = format!("<|im_start|>system\n{system_prompt}<|im_end|>\n");
        let card_ids: Vec<i32> = self
            .tokenizer
            .as_ref()
            .and_then(|tk| tk.encode(card.as_str(), false).ok())
            .map(|e| e.get_ids().iter().map(|&id| id as i32).collect())
            .unwrap_or_default();
        let ref_lats = reference_audio
            .filter(|a| !a.is_empty())
            .map(|a| self.codec.encode_pcm_norm(self.stream, a))
            .unwrap_or_default();
        let room_tone = ref_lats.last().cloned().unwrap_or_else(|| self.codec.silence_norm.clone());
        let sil = &self.codec.silence_norm;

        let mut llm = self.llm.lock().map_err(|_| anyhow!("haru llm lock poisoned"))?;
        llm.reset();
        if !card_ids.is_empty() {
            let _ = llm.prefill(&card_ids)?;
        }
        if !ref_lats.is_empty() {
            for (i, rl) in ref_lats.iter().enumerate() {
                let tid = if i + 1 == ref_lats.len() { HARU_EOP_TOKEN_ID } else { HARU_PAD_TOKEN_ID };
                let emb = self.build_step_embed(tid, Some(rl), None)?;
                let _ = llm.step_hidden_in(&emb)?;
            }
        }
        let emb_pad = self.build_step_embed(HARU_PAD_TOKEN_ID, Some(&room_tone), Some(sil))?;
        let _ = llm.step_hidden_in(&emb_pad)?;
        let emb_eop = self.build_step_embed(HARU_EOP_TOKEN_ID, Some(&room_tone), Some(sil))?;
        let (h0, raw_tok0) = llm.step_hidden_in_with_tok(&emb_eop)?;
        let tok0 = if raw_tok0 == HARU_PAD_TOKEN_ID || raw_tok0 == HARU_EOP_TOKEN_ID || raw_tok0 == 248044 {
            if let Ok(mut logits) = llm.copy_logits() {
                for &ban in &[HARU_PAD_TOKEN_ID, HARU_EOP_TOKEN_ID, 248044] {
                    if let Some(slot) = logits.get_mut(ban as usize) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i as i32)
                    .unwrap_or(raw_tok0)
            } else {
                raw_tok0
            }
        } else {
            raw_tok0
        };
        Ok((h0, tok0))
    }

    pub fn step_duplex_frame(&self, user_pcm_24k: &[f32], text_hint: Option<&str>, seed: u64) -> Result<(Vec<f32>, String)> {
        let user_lats = self.codec.encode_pcm_norm(self.stream, user_pcm_24k);
        let n_out_frames = user_lats.len().max(18).clamp(12, 36);
        let mut st = self.duplex.lock().map_err(|_| anyhow!("haru duplex lock poisoned"))?;
        let mut latents = Vec::with_capacity(n_out_frames);
        let mut generated_toks: Vec<u32> = Vec::new();
        let guidance = self.cfg.default_guidance;

        if !st.initialized {
            drop(st);
            let prompt = if let Some(hint) = text_hint.filter(|s| !s.trim().is_empty()) {
                format!(
                    "You are the person described below, talking with the other person by voice.\n[Your persona]\nYou are Haru, a warm, natural, concise English voice assistant.\n[Your name]\nHaru\n[Your gender]\nFemale\n[Situation]\nSay the following naturally in English: {hint}"
                )
            } else {
                "You are the person described below, talking with the other person by voice.\n[Your persona]\nYou are Haru, a warm, natural, concise English voice assistant.\n[Your name]\nHaru\n[Your gender]\nFemale\n[Situation]\nHave a natural, helpful voice conversation in English.".to_string()
            };
            let (h0, tok0) = self.init_prompt_and_first_hidden(&prompt, None)?;
            st = self.duplex.lock().map_err(|_| anyhow!("haru duplex lock poisoned"))?;
            let mut rng0 = SplitMix::new(seed);
            let lat0 = self.head.sample(self.stream, &h0, guidance, &mut rng0)?;
            st.initialized = true;
            st.prev_model_latent = lat0.clone();
            st.prev_text_tok = tok0;
            st.step_idx = 1;
            if tok0 >= 0 && tok0 != HARU_PAD_TOKEN_ID && tok0 != HARU_EOP_TOKEN_ID {
                generated_toks.push(tok0 as u32);
            }
            latents.push(lat0);
        }

        let start_f = latents.len();
        let mut trailing_pads = 0usize;
        for f in start_f..n_out_frames {
            let u_lat = user_lats.get(f).unwrap_or(&self.codec.silence_norm);
            let emb = self.build_step_embed(st.prev_text_tok, Some(&st.prev_model_latent), Some(u_lat))?;
            let (h, pred_tok) = {
                let mut llm = self.llm.lock().map_err(|_| anyhow!("haru llm lock poisoned"))?;
                llm.step_hidden_in_with_tok(&emb)?
            };
            let mut rng = SplitMix::new(seed.wrapping_add(st.step_idx as u64));
            let next_lat = self.head.sample(self.stream, &h, guidance, &mut rng)?;
            st.prev_model_latent = next_lat.clone();
            st.prev_text_tok = pred_tok;
            st.step_idx += 1;
            if pred_tok >= 0 && pred_tok != HARU_PAD_TOKEN_ID && pred_tok != HARU_EOP_TOKEN_ID && pred_tok != 248044 {
                generated_toks.push(pred_tok as u32);
                trailing_pads = 0;
            } else {
                trailing_pads += 1;
            }
            latents.push(next_lat);
            if !generated_toks.is_empty() && f >= 12 && (pred_tok == HARU_EOP_TOKEN_ID || trailing_pads >= 8) {
                break;
            }
        }
        drop(st);
        let pcm = self.codec.decode_frames(self.stream, &latents)?;
        let out_text = if let Some(ref tk) = self.tokenizer {
            let dec = tk.decode(&generated_toks, true).unwrap_or_default();
            if !dec.trim().is_empty() {
                dec
            } else {
                text_hint.unwrap_or("").to_string()
            }
        } else {
            text_hint.unwrap_or("").to_string()
        };
        Ok((pcm, out_text))
    }

    pub fn synthesize(&self, params: &HaruParams<'_>) -> Result<(Vec<f32>, usize)> {
        self.reset_session();
        let word_cnt = params.text.split_whitespace().count().max(1);
        let natural_frames = word_cnt * 4 + 10;
        let target_frames = natural_frames.clamp(16, params.max_frames.clamp(16, 64));
        let guidance = if params.guidance_scale > 0.0 { params.guidance_scale } else { self.cfg.default_guidance };
        let sys_card = format!(
            "You are the person described below, talking with the other person by voice.\n[Your persona]\nYou are Haru, a warm, articulate English-speaking AI voice assistant. You speak in clear, natural English.\n[Your name]\nHaru\n[Your gender]\nFemale\n[Situation]\nSay the following response out loud clearly and naturally in English: \"{}\"",
            params.text.trim()
        );
        let (h0, mut prev_tok) = self.init_prompt_and_first_hidden(&sys_card, params.reference_audio)?;
        let mut latents = Vec::with_capacity(target_frames);
        let mut generated_toks: Vec<u32> = Vec::new();
        if prev_tok >= 0 && prev_tok != HARU_PAD_TOKEN_ID && prev_tok != HARU_EOP_TOKEN_ID && prev_tok != 248044 {
            generated_toks.push(prev_tok as u32);
        }
        let mut rng0 = SplitMix::new(params.seed);
        let mut prev_lat = self.head.sample(self.stream, &h0, guidance, &mut rng0)?;
        latents.push(prev_lat.clone());

        let sil = &self.codec.silence_norm;
        let mut llm = self.llm.lock().map_err(|_| anyhow!("haru llm lock poisoned"))?;
        let min_toks = (word_cnt * 3 / 4).max(3);
        let mut trailing_pads = 0usize;
        for f in 1..target_frames {
            let emb = self.build_step_embed(prev_tok, Some(&prev_lat), Some(sil))?;
            let (h, pred_tok) = llm.step_hidden_in_with_tok(&emb)?;
            let mut rng = SplitMix::new(params.seed.wrapping_add(f as u64));
            prev_lat = self.head.sample(self.stream, &h, guidance, &mut rng)?;
            prev_tok = pred_tok;
            if pred_tok >= 0 && pred_tok != HARU_PAD_TOKEN_ID && pred_tok != HARU_EOP_TOKEN_ID && pred_tok != 248044 {
                generated_toks.push(pred_tok as u32);
                trailing_pads = 0;
            } else {
                trailing_pads += 1;
            }
            latents.push(prev_lat.clone());
            if generated_toks.len() >= min_toks && f >= 12 && (pred_tok == HARU_EOP_TOKEN_ID || trailing_pads >= 10) {
                break;
            }
            if !generated_toks.is_empty() && f >= 16 && trailing_pads >= 12 {
                break;
            }
        }
        drop(llm);
        if let Some(ref tk) = self.tokenizer {
            let spoken = tk.decode(&generated_toks, true).unwrap_or_default();
            eprintln!("haru-4b synth ({} frames): {:?}", latents.len(), spoken.trim());
        }
        let n_gen = latents.len();
        let pcm = self.codec.decode_frames(self.stream, &latents)?;
        Ok((pcm, n_gen))
    }
}
