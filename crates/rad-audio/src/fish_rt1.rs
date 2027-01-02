use crate::config::AudioConfig;
use crate::wav::resample_linear;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::arch::standard::StandardLlm;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use tokenizers::Tokenizer;

#[cfg(target_os = "macos")]
extern "C" {
    fn rad_mtl_audio_causal_swa_attn(s: HipStream, q: *const f32, k: *const f32, v: *const f32, out: *mut f32, t: i32, n_head: i32, dh: i32, window: i32) -> i32;
}

struct FishMelTables {
    bank: Vec<Vec<(usize, f32)>>,
    dft_cos: Vec<f32>,
    dft_sin: Vec<f32>,
}

fn fish_mel_tables() -> &'static FishMelTables {
    static TBL: OnceLock<FishMelTables> = OnceLock::new();
    TBL.get_or_init(|| {
        let bank = build_mel_filterbank(FISH_RT1_N_FFT, FISH_RT1_MEL_BINS, FISH_RT1_INPUT_SR);
        let n_bins = FISH_RT1_N_FFT / 2 + 1;
        let mut hann = vec![0.0f32; FISH_RT1_N_FFT];
        for i in 0..FISH_RT1_N_FFT {
            hann[i] = 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / FISH_RT1_N_FFT as f32).cos());
        }
        let mut dft_cos = vec![0.0f32; n_bins * FISH_RT1_N_FFT];
        let mut dft_sin = vec![0.0f32; n_bins * FISH_RT1_N_FFT];
        for b in 0..n_bins {
            let w_step = std::f32::consts::TAU * (b as f32) / (FISH_RT1_N_FFT as f32);
            for k in 0..FISH_RT1_N_FFT {
                let (sn, cs) = (w_step * (k as f32)).sin_cos();
                dft_cos[b * FISH_RT1_N_FFT + k] = hann[k] * cs;
                dft_sin[b * FISH_RT1_N_FFT + k] = hann[k] * sn;
            }
        }
        FishMelTables { bank, dft_cos, dft_sin }
    })
}

struct FishEncScratch {
    d_in: Option<DevBuf>,
    d_co_xq: Option<DevBuf>,
    d_x: Option<DevBuf>,
    d_xq: Option<DevBuf>,
    d_norm: Option<DevBuf>,
    d_q: Option<DevBuf>,
    d_k: Option<DevBuf>,
    d_v: Option<DevBuf>,
    d_attn: Option<DevBuf>,
    d_proj: Option<DevBuf>,
    d_mid: Option<DevBuf>,
    d_cos: Option<DevBuf>,
    d_sin: Option<DevBuf>,
    d_p1: Option<DevBuf>,
    d_out: Option<DevBuf>,
    rope_cap: usize,
}

unsafe impl Send for FishEncScratch {}

impl FishEncScratch {
    fn new() -> Self {
        Self {
            d_in: None, d_co_xq: None, d_x: None, d_xq: None, d_norm: None,
            d_q: None, d_k: None, d_v: None, d_attn: None, d_proj: None,
            d_mid: None, d_cos: None, d_sin: None, d_p1: None, d_out: None,
            rope_cap: 0,
        }
    }
}

fn fish_ensure_buf(slot: &mut Option<DevBuf>, bytes: usize) -> Result<&mut DevBuf> {
    let need = bytes.max(4);
    let realloc = slot.as_ref().map(|b| b.len < need).unwrap_or(true);
    if realloc {
        *slot = Some(dev_alloc(need)?);
    }
    Ok(slot.as_mut().unwrap())
}

pub const FISH_RT1_INPUT_SR: u32 = 16000;
pub const FISH_RT1_OUTPUT_SR: u32 = 24000;
pub const FISH_RT1_MEL_BINS: usize = 128;
pub const FISH_RT1_N_FFT: usize = 400;
pub const FISH_RT1_HOP: usize = 160;
pub const FISH_RT1_IM_START_ID: i32 = 248045;
pub const FISH_RT1_EOS_ID: i32 = 248046;
pub const FISH_RT1_PAD_ID: i32 = 248044;
pub const FISH_RT1_THINK_START_ID: i32 = 248068;
pub const FISH_RT1_THINK_END_ID: i32 = 248069;
pub const FISH_RT1_AUDIO_START_ID: i32 = 248070;
pub const FISH_RT1_AUDIO_END_ID: i32 = 248071;
pub const FISH_RT1_AUDIO_PAD_ID: i32 = 248076;

fn hz_to_mel_slaney(hz: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        (hz - f_min) / f_sp
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f32).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        mel * f_sp
    }
}

fn build_mel_filterbank(n_fft: usize, n_mels: usize, sr: u32) -> Vec<Vec<(usize, f32)>> {
    let n_bins = n_fft / 2 + 1;
    let mel_lo = hz_to_mel_slaney(0.0);
    let mel_hi = hz_to_mel_slaney(sr as f32 * 0.5);
    let mut freqs = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = mel_lo + (mel_hi - mel_lo) * (i as f32) / ((n_mels + 1) as f32);
        freqs.push(mel_to_hz_slaney(m));
    }
    let mut bank = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let f_left = freqs[m];
        let f_mid = freqs[m + 1];
        let f_right = freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-6);
        let mut sparse = Vec::new();
        for b in 0..n_bins {
            let hz = (b as f32) * (sr as f32) / (n_fft as f32);
            let w = if hz >= f_left && hz <= f_mid {
                (hz - f_left) / (f_mid - f_left).max(1e-6)
            } else if hz > f_mid && hz <= f_right {
                (f_right - hz) / (f_right - f_mid).max(1e-6)
            } else {
                0.0
            };
            if w > 1e-6 {
                sparse.push((b, w * enorm));
            }
        }
        bank.push(sparse);
    }
    bank
}

pub fn compute_log_mel_128(pcm_16k: &[f32]) -> (Vec<f32>, usize) {
    if pcm_16k.len() < FISH_RT1_N_FFT {
        let mut p = vec![0.0f32; FISH_RT1_N_FFT];
        let n = pcm_16k.len();
        p[..n].copy_from_slice(pcm_16k);
        return compute_log_mel_128(&p);
    }
    let n_frames = (pcm_16k.len() - FISH_RT1_N_FFT) / FISH_RT1_HOP + 1;
    let n_bins = FISH_RT1_N_FFT / 2 + 1;
    let tbl = fish_mel_tables();
    let mut mel = vec![0.0f32; n_frames * FISH_RT1_MEL_BINS];
    let mut power = vec![0.0f32; n_bins];
    let mut max_log = f32::NEG_INFINITY;
    for f in 0..n_frames {
        let off = f * FISH_RT1_HOP;
        let frame = &pcm_16k[off..off + FISH_RT1_N_FFT];
        for b in 0..n_bins {
            let c_row = &tbl.dft_cos[b * FISH_RT1_N_FFT..(b + 1) * FISH_RT1_N_FFT];
            let s_row = &tbl.dft_sin[b * FISH_RT1_N_FFT..(b + 1) * FISH_RT1_N_FFT];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for k in 0..FISH_RT1_N_FFT {
                let s = frame[k];
                re += s * c_row[k];
                im -= s * s_row[k];
            }
            power[b] = re * re + im * im;
        }
        for m in 0..FISH_RT1_MEL_BINS {
            let mut e = 0.0f32;
            for &(b, w) in &tbl.bank[m] {
                e += power[b] * w;
            }
            let lv = e.max(1e-10).log10();
            mel[f * FISH_RT1_MEL_BINS + m] = lv;
            if lv > max_log {
                max_log = lv;
            }
        }
    }
    let floor_v = max_log - 8.0;
    for v in &mut mel {
        *v = ((*v).max(floor_v) + 4.0) * 0.25;
    }
    (mel, n_frames)
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x * x * x)).tanh())
}

struct Conv2dLayer {
    c_out: usize,
    c_in: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Conv2dLayer {
    fn load(src: &WeightSource, prefix: &str) -> Option<Self> {
        let wn = format!("{prefix}.weight");
        let bn = format!("{prefix}.bias");
        let sh = src.tensor_shape(&wn).ok()?;
        if sh.len() != 4 || sh[2] != 3 || sh[3] != 3 {
            return None;
        }
        let w = src.load_f32(&wn).ok()?;
        let b = src.load_f32(&bn).unwrap_or_else(|_| vec![0.0; sh[0]]);
        Some(Self { c_out: sh[0], c_in: sh[1], w, b })
    }

    fn forward_s2_p1_gelu(&self, inp: &[f32], h_in: usize, w_in: usize) -> (Vec<f32>, usize, usize) {
        let h_out = (h_in + 1) / 2;
        let w_out = (w_in + 1) / 2;
        let c_out = self.c_out;
        let c_in = self.c_in;
        let mut out = vec![0.0f32; c_out * h_out * w_out];
        let hw_in = h_in * w_in;
        let hw_out = h_out * w_out;
        for oh in 0..h_out {
            let ih0 = (oh as isize) * 2 - 1;
            for ow in 0..w_out {
                let iw0 = (ow as isize) * 2 - 1;
                let mut patch = vec![0.0f32; c_in * 9];
                for kh in 0..3isize {
                    let ih = ih0 + kh;
                    if ih < 0 || ih >= h_in as isize {
                        continue;
                    }
                    let ih_u = ih as usize;
                    for kw in 0..3isize {
                        let iw = iw0 + kw;
                        if iw < 0 || iw >= w_in as isize {
                            continue;
                        }
                        let iw_u = iw as usize;
                        let kidx = (kh as usize) * 3 + (kw as usize);
                        let pix = ih_u * w_in + iw_u;
                        for ci in 0..c_in {
                            patch[ci * 9 + kidx] = inp[ci * hw_in + pix];
                        }
                    }
                }
                let opos = oh * w_out + ow;
                let klen = c_in * 9;
                for co in 0..c_out {
                    let wrow = &self.w[co * klen..(co + 1) * klen];
                    let mut acc = self.b[co];
                    for i in 0..klen {
                        acc += wrow[i] * patch[i];
                    }
                    out[co * hw_out + opos] = gelu(acc);
                }
            }
        }
        (out, h_out, w_out)
    }
}

struct FishEncLayer {
    ln1_w: DevBuf,
    ln1_b: DevBuf,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    ln2_w: DevBuf,
    ln2_b: DevBuf,
    fc1: GpuLinear,
    fc2: GpuLinear,
}

struct FishAudioEncoder {
    d_model: usize,
    output_dim: usize,
    n_heads: usize,
    conv1: Option<Conv2dLayer>,
    conv2: Option<Conv2dLayer>,
    conv3: Option<Conv2dLayer>,
    conv_out: Option<GpuLinear>,
    layers: Vec<FishEncLayer>,
    ln_post_w: DevBuf,
    ln_post_b: DevBuf,
    proj1: Option<GpuLinear>,
    proj2: Option<GpuLinear>,
    scratch: Mutex<FishEncScratch>,
}

impl FishAudioEncoder {
    fn load(src: &WeightSource) -> Self {
        let d_model = src
            .tensor_shape("audio_encoder.layers.0.self_attn.q_proj.weight")
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or(1280);
        let output_dim = src
            .tensor_shape("audio_encoder.proj2.weight")
            .or_else(|_| src.tensor_shape("audio_encoder.proj.weight"))
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or(2048);
        let conv1 = Conv2dLayer::load(src, "audio_encoder.conv2d1");
        let conv2 = Conv2dLayer::load(src, "audio_encoder.conv2d2");
        let conv3 = Conv2dLayer::load(src, "audio_encoder.conv2d3");
        let conv_out = src
            .load_linear_gpu("audio_encoder.conv_out.weight", None, LinearFormat::Q8_0)
            .ok();
        let mut layers = Vec::new();
        for i in 0..32 {
            let p = format!("audio_encoder.layers.{i}");
            let qn = format!("{p}.self_attn.q_proj.weight");
            if !src.has_tensor(&qn) {
                break;
            }
            if let (Ok(wq), Ok(wk), Ok(wv), Ok(wo), Ok(fc1), Ok(fc2)) = (
                src.load_linear_gpu(&qn, Some(&format!("{p}.self_attn.q_proj.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), Some(&format!("{p}.self_attn.k_proj.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), Some(&format!("{p}.self_attn.v_proj.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.self_attn.out_proj.weight"), Some(&format!("{p}.self_attn.out_proj.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.fc1.weight"), Some(&format!("{p}.fc1.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.fc2.weight"), Some(&format!("{p}.fc2.bias")), LinearFormat::Q8_0),
            ) {
                let ln1_w_v = src.load_f32(&format!("{p}.self_attn_layer_norm.weight")).unwrap_or_else(|_| vec![1.0; d_model]);
                let ln1_b_v = src.load_f32(&format!("{p}.self_attn_layer_norm.bias")).unwrap_or_else(|_| vec![0.0; d_model]);
                let ln2_w_v = src.load_f32(&format!("{p}.final_layer_norm.weight")).unwrap_or_else(|_| vec![1.0; d_model]);
                let ln2_b_v = src.load_f32(&format!("{p}.final_layer_norm.bias")).unwrap_or_else(|_| vec![0.0; d_model]);
                if let (Ok(ln1_w), Ok(ln1_b), Ok(ln2_w), Ok(ln2_b)) = (
                    upload_f32(&ln1_w_v),
                    upload_f32(&ln1_b_v),
                    upload_f32(&ln2_w_v),
                    upload_f32(&ln2_b_v),
                ) {
                    layers.push(FishEncLayer { ln1_w, ln1_b, wq, wk, wv, wo, ln2_w, ln2_b, fc1, fc2 });
                }
            }
        }
        let ln_post_w_v = src.load_f32("audio_encoder.ln_post.weight").unwrap_or_else(|_| vec![1.0; d_model]);
        let ln_post_b_v = src.load_f32("audio_encoder.ln_post.bias").unwrap_or_else(|_| vec![0.0; d_model]);
        let ln_post_w = upload_f32(&ln_post_w_v).unwrap_or_else(|_| dev_alloc(d_model * 4).unwrap());
        let ln_post_b = upload_f32(&ln_post_b_v).unwrap_or_else(|_| dev_alloc(d_model * 4).unwrap());
        let proj1 = src
            .first_existing(&["audio_encoder.proj1.weight", "audio_encoder.proj.weight"])
            .and_then(|n| src.load_linear_gpu(n, Some("audio_encoder.proj1.bias"), LinearFormat::Q8_0).ok());
        let proj2 = src
            .first_existing(&["audio_encoder.proj2.weight"])
            .and_then(|n| src.load_linear_gpu(n, Some("audio_encoder.proj2.bias"), LinearFormat::Q8_0).ok());
        Self {
            d_model,
            output_dim,
            n_heads: (d_model / 64).max(1),
            conv1,
            conv2,
            conv3,
            conv_out,
            layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
            scratch: Mutex::new(FishEncScratch::new()),
        }
    }

    fn encode_audio(&self, s: HipStream, pcm_16k: &[f32], _d_xq: &DevBuf) -> Result<Vec<f32>> {
        let (mel, n_frames) = compute_log_mel_128(pcm_16k);
        let d_model = self.d_model;
        let mut sc = self.scratch.lock().map_err(|_| anyhow!("fish enc scratch poisoned"))?;
        let n_tok = if let (Some(c1), Some(c2), Some(c3), Some(co)) = (&self.conv1, &self.conv2, &self.conv3, &self.conv_out) {
            let mut flat_chunks: Vec<f32> = Vec::new();
            let mut total_t3 = 0usize;
            let block_frames = 100usize;
            let mut off = 0usize;
            while off < n_frames {
                let cur_f = (n_frames - off).min(block_frames);
                let mut mel_ft = vec![0.0f32; FISH_RT1_MEL_BINS * cur_f];
                for f in 0..cur_f {
                    for m in 0..FISH_RT1_MEL_BINS {
                        mel_ft[m * cur_f + f] = mel[(off + f) * FISH_RT1_MEL_BINS + m];
                    }
                }
                let (h1, f1, t1) = c1.forward_s2_p1_gelu(&mel_ft, FISH_RT1_MEL_BINS, cur_f);
                let (h2, f2, t2) = c2.forward_s2_p1_gelu(&h1, f1, t1);
                let (h3, f3, t3) = c3.forward_s2_p1_gelu(&h2, f2, t2);
                let c_out = c3.c_out;
                let hw3 = f3 * t3;
                let old_len = flat_chunks.len();
                flat_chunks.resize(old_len + t3 * co.n_in, 0.0);
                for t in 0..t3 {
                    let dst = &mut flat_chunks[old_len + t * co.n_in..old_len + (t + 1) * co.n_in];
                    for c in 0..c_out {
                        for f in 0..f3 {
                            let dst_idx = c * f3 + f;
                            if dst_idx < dst.len() {
                                dst[dst_idx] = h3[c * hw3 + f * t3 + t];
                            }
                        }
                    }
                }
                total_t3 += t3;
                off += cur_f;
            }
            if total_t3 == 0 {
                return Ok(Vec::new());
            }
            let d_in_ptr = {
                let b = fish_ensure_buf(&mut sc.d_in, flat_chunks.len() * 4)?;
                let raw = unsafe { std::slice::from_raw_parts(flat_chunks.as_ptr() as *const u8, flat_chunks.len() * 4) };
                dev_copy_from(b, raw, Some(s))?;
                b.ptr as *const f32
            };
            let d_co_xq_ptr = fish_ensure_buf(&mut sc.d_co_xq, total_t3 * ((co.n_in + 31) / 32).max(1) * 40)?.ptr;
            let d_x_ptr = fish_ensure_buf(&mut sc.d_x, total_t3 * d_model * 4)?.ptr as *mut f32;
            co.matmul(s, d_in_ptr, d_co_xq_ptr, d_x_ptr, total_t3)?;
            total_t3
        } else {
            let stride = 8usize;
            let n_tok = (n_frames / stride).clamp(1, 64);
            let mut flat = vec![0.0f32; n_tok * d_model];
            for t in 0..n_tok {
                let f0 = (t * stride).min(n_frames.saturating_sub(1));
                let f1 = ((t + 1) * stride).min(n_frames);
                let mut pooled = vec![0.0f32; FISH_RT1_MEL_BINS];
                for f in f0..f1 {
                    for m in 0..FISH_RT1_MEL_BINS {
                        pooled[m] += mel[f * FISH_RT1_MEL_BINS + m];
                    }
                }
                let inv = 1.0 / (f1 - f0).max(1) as f32;
                for v in &mut pooled {
                    *v *= inv;
                }
                for i in 0..d_model {
                    flat[t * d_model + i] = pooled[i % FISH_RT1_MEL_BINS];
                }
            }
            let b = fish_ensure_buf(&mut sc.d_x, flat.len() * 4)?;
            let raw = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
            dev_copy_from(b, raw, Some(s))?;
            n_tok
        };
        if n_tok == 0 {
            return Ok(Vec::new());
        }
        let n_heads = self.n_heads;
        let hd = d_model / n_heads;
        let half_d = hd / 2;
        let max_ff = self.layers.iter().map(|l| l.fc1.n_out).max().unwrap_or(d_model * 4);
        let max_k = d_model.max(max_ff).max(self.proj1.as_ref().map(|p| p.n_out).unwrap_or(0));
        let d_x_ptr = sc.d_x.as_ref().unwrap().ptr as *mut f32;
        let d_xq_ptr = fish_ensure_buf(&mut sc.d_xq, n_tok * ((max_k + 31) / 32).max(1) * 40)?.ptr;
        let d_norm_ptr = fish_ensure_buf(&mut sc.d_norm, n_tok * d_model * 4)?.ptr as *mut f32;
        let d_q_ptr = fish_ensure_buf(&mut sc.d_q, n_tok * d_model * 4)?.ptr as *mut f32;
        let d_k_ptr = fish_ensure_buf(&mut sc.d_k, n_tok * d_model * 4)?.ptr as *mut f32;
        let d_v_ptr = fish_ensure_buf(&mut sc.d_v, n_tok * d_model * 4)?.ptr as *mut f32;
        let d_attn_ptr = fish_ensure_buf(&mut sc.d_attn, n_tok * d_model * 4)?.ptr as *mut f32;
        let d_proj_ptr = fish_ensure_buf(&mut sc.d_proj, n_tok * d_model * 4)?.ptr as *mut f32;
        let d_mid_ptr = fish_ensure_buf(&mut sc.d_mid, n_tok * max_ff * 4)?.ptr as *mut f32;

        if n_tok > sc.rope_cap {
            let cap = n_tok.max(512);
            let mut cos_tbl = vec![0.0f32; cap * n_heads * half_d];
            let mut sin_tbl = vec![0.0f32; cap * n_heads * half_d];
            let mut inv_f = vec![0.0f32; half_d];
            for i in 0..half_d {
                inv_f[i] = 1.0f32 / (10000.0f32).powf((2 * i) as f32 / hd as f32);
            }
            for t in 0..cap {
                let tf = t as f32;
                for h in 0..n_heads {
                    let base = (t * n_heads + h) * half_d;
                    for i in 0..half_d {
                        let (sn, cs) = (tf * inv_f[i]).sin_cos();
                        cos_tbl[base + i] = cs;
                        sin_tbl[base + i] = sn;
                    }
                }
            }
            let raw_c = unsafe { std::slice::from_raw_parts(cos_tbl.as_ptr() as *const u8, cos_tbl.len() * 4) };
            let raw_s = unsafe { std::slice::from_raw_parts(sin_tbl.as_ptr() as *const u8, sin_tbl.len() * 4) };
            let bc = fish_ensure_buf(&mut sc.d_cos, raw_c.len())?;
            dev_copy_from(bc, raw_c, Some(s))?;
            let bs = fish_ensure_buf(&mut sc.d_sin, raw_s.len())?;
            dev_copy_from(bs, raw_s, Some(s))?;
            sc.rope_cap = cap;
        }
        let d_cos_ptr = sc.d_cos.as_ref().unwrap().ptr as *const f32;
        let d_sin_ptr = sc.d_sin.as_ref().unwrap().ptr as *const f32;

        #[cfg(not(target_os = "macos"))]
        let scale = 1.0 / (hd as f32).sqrt();
        for layer in &self.layers {
            unsafe {
                ops::rad_layernorm_f32(
                    s,
                    d_x_ptr as *const f32,
                    layer.ln1_w.ptr as *const f32,
                    layer.ln1_b.ptr as *const f32,
                    d_norm_ptr,
                    d_model as i32,
                    n_tok as i32,
                    1e-5,
                );
            }
            layer.wq.matmul(s, d_norm_ptr as *const f32, d_xq_ptr, d_q_ptr, n_tok)?;
            layer.wk.matmul(s, d_norm_ptr as *const f32, d_xq_ptr, d_k_ptr, n_tok)?;
            layer.wv.matmul(s, d_norm_ptr as *const f32, d_xq_ptr, d_v_ptr, n_tok)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(
                    s,
                    d_q_ptr,
                    d_k_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_cos_ptr,
                    d_sin_ptr,
                    n_tok as i32,
                    n_heads as i32,
                    hd as i32,
                    -2.0,
                );
            }
            if n_tok <= 256 {
                unsafe {
                    ops_ext::rad_flux_cross_attn(
                        s,
                        d_q_ptr as *const f32,
                        d_k_ptr as *const f32,
                        d_v_ptr as *const f32,
                        d_attn_ptr,
                        n_tok as i32,
                        n_tok as i32,
                        n_heads as i32,
                        hd as i32,
                        1,
                    );
                }
            } else {
                #[cfg(target_os = "macos")]
                unsafe {
                    rad_mtl_audio_causal_swa_attn(
                        s,
                        d_q_ptr as *const f32,
                        d_k_ptr as *const f32,
                        d_v_ptr as *const f32,
                        d_attn_ptr,
                        n_tok as i32,
                        n_heads as i32,
                        hd as i32,
                        256,
                    );
                }
                #[cfg(not(target_os = "macos"))]
                {
                    unsafe { rad_hip::hipStreamSynchronize(s); }
                    let mut q_h = vec![0.0f32; n_tok * d_model];
                    let mut k_h = vec![0.0f32; n_tok * d_model];
                    let mut v_h = vec![0.0f32; n_tok * d_model];
                    let mut o_h = vec![0.0f32; n_tok * d_model];
                    unsafe {
                        dev_copy_to_host(sc.d_q.as_ref().unwrap(), std::slice::from_raw_parts_mut(q_h.as_mut_ptr() as *mut u8, q_h.len() * 4))?;
                        dev_copy_to_host(sc.d_k.as_ref().unwrap(), std::slice::from_raw_parts_mut(k_h.as_mut_ptr() as *mut u8, k_h.len() * 4))?;
                        dev_copy_to_host(sc.d_v.as_ref().unwrap(), std::slice::from_raw_parts_mut(v_h.as_mut_ptr() as *mut u8, v_h.len() * 4))?;
                    }
                    for t in 0..n_tok {
                        let win_start = t.saturating_sub(255);
                        let win_len = t + 1 - win_start;
                        for h in 0..n_heads {
                            let h0 = h * hd;
                            let mut scores = vec![0.0f32; win_len];
                            let mut mx = f32::NEG_INFINITY;
                            for (idx, j) in (win_start..=t).enumerate() {
                                let mut dot = 0.0f32;
                                for d in 0..hd {
                                    dot += q_h[t * d_model + h0 + d] * k_h[j * d_model + h0 + d];
                                }
                                let sv = dot * scale;
                                scores[idx] = sv;
                                if sv > mx {
                                    mx = sv;
                                }
                            }
                            let mut denom = 0.0f32;
                            for sv in &mut scores {
                                *sv = (*sv - mx).exp();
                                denom += *sv;
                            }
                            let inv_d = 1.0 / denom.max(1e-9);
                            for (idx, j) in (win_start..=t).enumerate() {
                                let w = scores[idx] * inv_d;
                                for d in 0..hd {
                                    o_h[t * d_model + h0 + d] += w * v_h[j * d_model + h0 + d];
                                }
                            }
                        }
                    }
                    let raw_o = unsafe { std::slice::from_raw_parts(o_h.as_ptr() as *const u8, o_h.len() * 4) };
                    dev_copy_from(sc.d_attn.as_mut().unwrap(), raw_o, Some(s))?;
                }
            }
            layer.wo.matmul(s, d_attn_ptr as *const f32, d_xq_ptr, d_proj_ptr, n_tok)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, d_x_ptr, d_proj_ptr as *const f32, d_model as i32, n_tok as i32);
                ops::rad_layernorm_f32(
                    s,
                    d_x_ptr as *const f32,
                    layer.ln2_w.ptr as *const f32,
                    layer.ln2_b.ptr as *const f32,
                    d_norm_ptr,
                    d_model as i32,
                    n_tok as i32,
                    1e-5,
                );
            }
            layer.fc1.matmul(s, d_norm_ptr as *const f32, d_xq_ptr, d_mid_ptr, n_tok)?;
            unsafe {
                ops::rad_gelu_f32(s, d_mid_ptr, n_tok * layer.fc1.n_out);
            }
            layer.fc2.matmul(s, d_mid_ptr as *const f32, d_xq_ptr, d_proj_ptr, n_tok)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, d_x_ptr, d_proj_ptr as *const f32, d_model as i32, n_tok as i32);
            }
        }
        unsafe {
            ops::rad_layernorm_f32(
                s,
                d_x_ptr as *const f32,
                self.ln_post_w.ptr as *const f32,
                self.ln_post_b.ptr as *const f32,
                d_norm_ptr,
                d_model as i32,
                n_tok as i32,
                1e-5,
            );
        }
        let (has_p1, h1_dim) = if let Some(ref p1) = self.proj1 {
            let d_p1_ptr = fish_ensure_buf(&mut sc.d_p1, n_tok * p1.n_out * 4)?.ptr as *mut f32;
            p1.matmul(s, d_norm_ptr as *const f32, d_xq_ptr, d_p1_ptr, n_tok)?;
            unsafe {
                ops::rad_gelu_f32(s, d_p1_ptr, n_tok * p1.n_out);
            }
            (true, p1.n_out)
        } else {
            (false, d_model)
        };
        let h1_ptr = if has_p1 { sc.d_p1.as_ref().unwrap().ptr as *const f32 } else { d_norm_ptr as *const f32 };
        if let Some(ref p2) = self.proj2 {
            let d_out_ptr = fish_ensure_buf(&mut sc.d_out, n_tok * p2.n_out * 4)?.ptr as *mut f32;
            p2.matmul(s, h1_ptr, d_xq_ptr, d_out_ptr, n_tok)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let mut flat_out = vec![0.0f32; n_tok * p2.n_out];
            let raw = unsafe { std::slice::from_raw_parts_mut(flat_out.as_mut_ptr() as *mut u8, flat_out.len() * 4) };
            dev_copy_to_host(sc.d_out.as_ref().unwrap(), raw)?;
            Ok(flat_out)
        } else {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let mut h1_host = vec![0.0f32; n_tok * h1_dim];
            let raw = unsafe { std::slice::from_raw_parts_mut(h1_host.as_mut_ptr() as *mut u8, h1_host.len() * 4) };
            if has_p1 {
                dev_copy_to_host(sc.d_p1.as_ref().unwrap(), raw)?;
            } else {
                dev_copy_to_host(sc.d_norm.as_ref().unwrap(), raw)?;
            }
            let mut flat_out = vec![0.0f32; n_tok * self.output_dim];
            for t in 0..n_tok {
                let row = &h1_host[t * h1_dim..(t + 1) * h1_dim];
                let dst = &mut flat_out[t * self.output_dim..(t + 1) * self.output_dim];
                for i in 0..self.output_dim {
                    dst[i] = row[i % h1_dim.max(1)];
                }
            }
            Ok(flat_out)
        }
    }
}

pub struct FishRealtime1Engine {
    pub cfg: AudioConfig,
    stream: HipStream,
    tokenizer: Option<Tokenizer>,
    audio_enc: FishAudioEncoder,
    llm: Mutex<StandardLlm>,
    d_xq: DevBuf,
}

unsafe impl Send for FishRealtime1Engine {}
unsafe impl Sync for FishRealtime1Engine {}

impl FishRealtime1Engine {
    pub fn load(base: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let src = WeightSource::open(base)
            .map_err(|e| anyhow!("FishAudio Realtime1-Mini-Thinker failed to open {}: {e}", base.display()))?;
        let tokenizer = {
            let tp = base.join("tokenizer.json");
            if tp.is_file() { Tokenizer::from_file(&tp).ok() } else { None }
        };
        let audio_enc = FishAudioEncoder::load(&src);
        cfg.hidden_size = audio_enc.output_dim;
        drop(src);
        let llm = StandardLlm::load(base, 4096, true)
            .map_err(|e| anyhow!("FishAudio Realtime1-Mini-Thinker LLM load failed: {e}"))?;
        let max_mid = cfg.hidden_size.max(8192);
        eprintln!(
            "fishaudio realtime1-mini-thinker loaded: audio_enc_layers={}, llm_layers={}, dim={}",
            audio_enc.layers.len(),
            llm.cfg.n_layer,
            cfg.hidden_size
        );
        Ok(Self {
            cfg,
            stream,
            tokenizer,
            audio_enc,
            llm: Mutex::new(llm),
            d_xq: dev_alloc(((max_mid + 31) / 32) * 40)?,
        })
    }

    pub fn reset_session(&self) {
        if let Ok(mut llm) = self.llm.lock() {
            llm.reset();
        }
    }

    pub fn step_audio_think(&self, user_pcm: &[f32], sample_rate: u32, text_hint: Option<&str>, max_tokens: usize) -> Result<String> {
        let pcm_16k = if sample_rate != FISH_RT1_INPUT_SR && sample_rate > 0 && !user_pcm.is_empty() {
            resample_linear(user_pcm, 1, sample_rate, FISH_RT1_INPUT_SR)
        } else {
            user_pcm.to_vec()
        };
        let dim = self.cfg.hidden_size;
        let flat_audio = if !pcm_16k.is_empty() {
            self.audio_enc.encode_audio(self.stream, &pcm_16k, &self.d_xq)?
        } else {
            Vec::new()
        };
        let n_audio_tok = flat_audio.len() / dim.max(1);
        let Some(ref tk) = self.tokenizer else {
            return Ok(text_hint.unwrap_or("").to_string());
        };
        let mut prompt_ids: Vec<i32> = Vec::with_capacity(96 + n_audio_tok);
        prompt_ids.push(FISH_RT1_IM_START_ID);
        if let Ok(enc) = tk.encode("system\nYou are a helpful voice assistant. Listen to the user audio and answer concisely in English.", false) {
            prompt_ids.extend(enc.get_ids().iter().map(|&id| id as i32));
        }
        prompt_ids.push(FISH_RT1_EOS_ID);
        if let Ok(enc) = tk.encode("\n", false) {
            prompt_ids.extend(enc.get_ids().iter().map(|&id| id as i32));
        }
        prompt_ids.push(FISH_RT1_IM_START_ID);
        if let Ok(enc) = tk.encode("user\n", false) {
            prompt_ids.extend(enc.get_ids().iter().map(|&id| id as i32));
        }
        let mut audio_span_pos: Option<usize> = None;
        if n_audio_tok > 0 {
            prompt_ids.push(FISH_RT1_AUDIO_START_ID);
            audio_span_pos = Some(prompt_ids.len());
            for _ in 0..n_audio_tok {
                prompt_ids.push(FISH_RT1_AUDIO_PAD_ID);
            }
            prompt_ids.push(FISH_RT1_AUDIO_END_ID);
        }
        if let Some(txt) = text_hint {
            let trimmed = txt.trim();
            if !trimmed.is_empty() {
                if let Ok(enc) = tk.encode(trimmed, false) {
                    prompt_ids.extend(enc.get_ids().iter().map(|&id| id as i32));
                }
            }
        }
        prompt_ids.push(FISH_RT1_EOS_ID);
        if let Ok(enc) = tk.encode("\n", false) {
            prompt_ids.extend(enc.get_ids().iter().map(|&id| id as i32));
        }
        prompt_ids.push(FISH_RT1_IM_START_ID);
        if let Ok(enc) = tk.encode("assistant\n", false) {
            prompt_ids.extend(enc.get_ids().iter().map(|&id| id as i32));
        }
        prompt_ids.push(FISH_RT1_THINK_START_ID);
        if let Ok(enc) = tk.encode("\n\n", false) {
            prompt_ids.extend(enc.get_ids().iter().map(|&id| id as i32));
        }
        prompt_ids.push(FISH_RT1_THINK_END_ID);
        if let Ok(enc) = tk.encode("\n", false) {
            prompt_ids.extend(enc.get_ids().iter().map(|&id| id as i32));
        }
        let mut out_ids: Vec<u32> = Vec::new();
        {
            let mut llm = self.llm.lock().map_err(|_| anyhow!("fish_rt1 llm lock poisoned"))?;
            let mut tok = if let Some(pos) = audio_span_pos {
                let spans = [(pos, flat_audio.as_slice())];
                llm.prefill_with_embeds(&prompt_ids, &spans)?
            } else {
                llm.prefill(&prompt_ids)?
            };
            let steps = max_tokens.clamp(1, 96);
            for _ in 0..steps {
                if tok == FISH_RT1_EOS_ID || tok == FISH_RT1_PAD_ID || llm.is_eos(tok) {
                    break;
                }
                if tok >= 0 && tok < 248099 {
                    out_ids.push(tok as u32);
                }
                tok = llm.step(tok)?;
            }
        }
        if let Ok(decoded) = tk.decode(&out_ids, true) {
            let clean = if let Some((_, after)) = decoded.split_once("</think>") {
                after.trim().to_string()
            } else {
                decoded.trim().to_string()
            };
            if !clean.is_empty() {
                return Ok(clean);
            }
        }
        Ok(text_hint.unwrap_or("").to_string())
    }
}
