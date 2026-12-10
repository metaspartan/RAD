use crate::mux::{encode_video_with_audio, VideoFormat};
use anyhow::{anyhow, Result};
use image::{imageops::FilterType, RgbImage};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

const MUSETALK_VAE_SCALE: f32 = 0.18215;

pub struct MuseTalkRequest<'a> {
    pub video_path: &'a Path,
    pub audio_path: &'a Path,
    pub face_box: Option<[usize; 4]>,
    pub fps_override: Option<usize>,
    pub format: VideoFormat,
}

pub struct MuseTalkResult {
    pub bytes: Vec<u8>,
    pub format: VideoFormat,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: usize,
    pub elapsed_secs: f64,
}

fn h2d_f32(s: HipStream, dst: &mut DevBuf, src: &[f32]) -> Result<()> {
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

fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_exact(x: f32) -> f32 {
    let z = (x as f64) * std::f64::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z.abs());
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = (1.0 - poly * (-z * z).exp()) * z.signum();
    (0.5 * (x as f64) * (1.0 + erf)) as f32
}

struct GpuBufPool {
    a: Option<DevBuf>,
    b: Option<DevBuf>,
    c: Option<DevBuf>,
    d: Option<DevBuf>,
    e: Option<DevBuf>,
    gx: Option<DevBuf>,
    gy: Option<DevBuf>,
}

impl GpuBufPool {
    fn new() -> Self {
        Self { a: None, b: None, c: None, d: None, e: None, gx: None, gy: None }
    }

    fn ensure(slot: &mut Option<DevBuf>, bytes: usize) -> Result<*mut f32> {
        let need = bytes.max(16);
        if slot.as_ref().map(|b| b.len < need).unwrap_or(true) {
            *slot = Some(dev_alloc(need)?);
        }
        Ok(slot.as_ref().unwrap().ptr as *mut f32)
    }

    fn gemm_host(&mut self, s: HipStream, d_w: &DevBuf, bias: Option<&[f32]>, x: &[f32], n: usize, k: usize, b: usize) -> Result<Vec<f32>> {
        if b == 0 {
            return Ok(Vec::new());
        }
        let xb = x.len() * 4;
        let yb = b * n * 4;
        Self::ensure(&mut self.gx, xb)?;
        Self::ensure(&mut self.gy, yb)?;
        let dx = self.gx.as_mut().unwrap();
        h2d_f32(s, dx, x)?;
        let dy = self.gy.as_ref().unwrap();
        unsafe {
            ops::rad_gemm_f32(s, d_w.ptr as *const f32, dx.ptr as *const f32, dy.ptr as *mut f32, n as i32, k as i32, b as i32);
        }
        let mut y = vec![0.0f32; b * n];
        d2h_f32(s, dy, &mut y)?;
        if let Some(bv) = bias {
            for r in 0..b {
                let row = &mut y[r * n..(r + 1) * n];
                for j in 0..n {
                    row[j] += bv[j];
                }
            }
        }
        Ok(y)
    }
}

fn detect_ohwi(src: &WeightSource, probe_keys: &[&str]) -> bool {
    for &k in probe_keys {
        if let Ok(sh) = src.tensor_shape(k) {
            if sh.len() == 4 {
                if (sh[1] == 3 && sh[2] == 3 && sh[3] != 3) || (sh[1] == 1 && sh[2] == 1 && sh[3] != 1) {
                    return true;
                }
                if sh[2] == 3 && sh[3] == 3 && sh[1] != 3 {
                    return false;
                }
            }
        }
    }
    false
}

fn transpose_ohwi_to_oihw(raw: &[f32], cout: usize, kh: usize, kw: usize, cin: usize) -> Vec<f32> {
    if kh == 1 && kw == 1 {
        return raw.to_vec();
    }
    let mut out = vec![0.0f32; raw.len()];
    for o in 0..cout {
        for y in 0..kh {
            for x in 0..kw {
                for ci in 0..cin {
                    let src_i = ((o * kh + y) * kw + x) * cin + ci;
                    let dst_i = ((o * cin + ci) * kh + y) * kw + x;
                    out[dst_i] = raw[src_i];
                }
            }
        }
    }
    out
}

fn load_conv2d_oihw(src: &WeightSource, key: &str, expect_cin: usize, expect_kh: usize, expect_kw: usize, file_is_ohwi: bool) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
    let sh = src.tensor_shape(key)?;
    let raw = src.load_f32(key)?;
    if sh.len() == 2 {
        return Ok((raw, sh[0], sh[1], 1, 1));
    }
    if sh.len() != 4 {
        anyhow::bail!("unexpected conv2d rank {} for {key}: {:?}", sh.len(), sh);
    }
    let cout = sh[0];
    let is_ohwi = if file_is_ohwi && sh[1] == expect_kh && sh[2] == expect_kw && sh[3] == expect_cin {
        true
    } else if !file_is_ohwi && sh[1] == expect_cin && sh[2] == expect_kh && sh[3] == expect_kw {
        false
    } else if sh[1] == expect_kh && sh[2] == expect_kw && sh[3] == expect_cin {
        true
    } else if sh[1] == expect_cin && sh[2] == expect_kh && sh[3] == expect_kw {
        false
    } else {
        file_is_ohwi
    };
    if is_ohwi {
        let kh = sh[1];
        let kw = sh[2];
        let cin = sh[3];
        let out = transpose_ohwi_to_oihw(&raw, cout, kh, kw, cin);
        return Ok((out, cout, cin, kh, kw));
    }
    Ok((raw, sh[0], sh[1], sh[2], sh[3]))
}

struct Conv2d {
    w: DevBuf,
    b: DevBuf,
    cin: usize,
    cout: usize,
    kh: usize,
    kw: usize,
}

impl Conv2d {
    fn load(src: &WeightSource, prefix: &str, expect_cin: usize, expect_kh: usize, expect_kw: usize, is_ohwi: bool) -> Result<Self> {
        let (w_f32, cout, cin, kh, kw) = load_conv2d_oihw(src, &format!("{prefix}.weight"), expect_cin, expect_kh, expect_kw, is_ohwi)?;
        let b_f32 = src.load_f32(&format!("{prefix}.bias"))?;
        Ok(Self {
            w: upload_f32(&w_f32)?,
            b: upload_f32(&b_f32)?,
            cin,
            cout,
            kh,
            kw,
        })
    }

    fn load_with_extra_bias(src: &WeightSource, prefix: &str, expect_cin: usize, expect_kh: usize, expect_kw: usize, extra_b: &[f32], is_ohwi: bool) -> Result<Self> {
        let (w_f32, cout, cin, kh, kw) = load_conv2d_oihw(src, &format!("{prefix}.weight"), expect_cin, expect_kh, expect_kw, is_ohwi)?;
        let mut b_f32 = src.load_f32(&format!("{prefix}.bias"))?;
        for i in 0..b_f32.len().min(extra_b.len()) {
            b_f32[i] += extra_b[i];
        }
        Ok(Self {
            w: upload_f32(&w_f32)?,
            b: upload_f32(&b_f32)?,
            cin,
            cout,
            kh,
            kw,
        })
    }

    fn forward_into(&self, s: HipStream, x: *const f32, out: *mut f32, hin: usize, win: usize, stride: usize, pad: usize) -> Result<(usize, usize)> {
        let hout = if stride == 2 && pad == 0 {
            hin / 2
        } else {
            (hin + 2 * pad - self.kh) / stride + 1
        };
        let wout = if stride == 2 && pad == 0 {
            win / 2
        } else {
            (win + 2 * pad - self.kw) / stride + 1
        };
        unsafe {
            let rc = ops_ext::rad_vae_conv2d(
                s,
                x,
                self.w.ptr as *const f32,
                self.b.ptr as *const f32,
                out,
                self.cin as i32,
                self.cout as i32,
                hin as i32,
                win as i32,
                hout as i32,
                wout as i32,
                self.kh as i32,
                self.kw as i32,
                stride as i32,
                pad as i32,
            );
            if rc != 0 {
                anyhow::bail!("musetalk rad_vae_conv2d failed rc={rc}");
            }
        }
        Ok((hout, wout))
    }
}

struct Gn {
    w: DevBuf,
    b: DevBuf,
    eps: f32,
}

impl Gn {
    fn load(src: &WeightSource, prefix: &str, eps: f32) -> Result<Self> {
        Ok(Self {
            w: src.load_f32_dev(&format!("{prefix}.weight"))?,
            b: src.load_f32_dev(&format!("{prefix}.bias"))?,
            eps,
        })
    }

    fn forward_into(&self, s: HipStream, x: *const f32, out: *mut f32, c: usize, h: usize, w: usize, do_silu: bool) -> Result<()> {
        unsafe {
            let rc = ops_ext::rad_vae_groupnorm_silu(
                s,
                x,
                self.w.ptr as *const f32,
                self.b.ptr as *const f32,
                out,
                c as i32,
                h as i32,
                w as i32,
                32,
                self.eps,
                if do_silu { 1 } else { 0 },
            );
            if rc != 0 {
                anyhow::bail!("musetalk groupnorm failed rc={rc}");
            }
        }
        Ok(())
    }
}

struct LinearF32 {
    w: DevBuf,
    b: Option<Vec<f32>>,
    n_out: usize,
    n_in: usize,
}

impl LinearF32 {
    fn load(src: &WeightSource, prefix: &str, has_bias: bool) -> Result<Self> {
        let wn = format!("{prefix}.weight");
        let sh = src.tensor_shape(&wn)?;
        let n_out = sh[0];
        let n_in = sh[1];
        let w = src.load_f32_dev(&wn)?;
        let b = if has_bias && src.has_tensor(&format!("{prefix}.bias")) {
            Some(src.load_f32(&format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(Self { w, b, n_out, n_in })
    }

    fn forward_host(&self, s: HipStream, pool: &mut GpuBufPool, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        pool.gemm_host(s, &self.w, self.b.as_deref(), x, self.n_out, self.n_in, rows)
    }
}

fn layernorm_cpu(x: &[f32], w: &[f32], b: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut y[r * dim..(r + 1) * dim];
        let mut mean = 0.0f64;
        for &v in xr {
            mean += v as f64;
        }
        mean /= dim as f64;
        let mut var = 0.0f64;
        for &v in xr {
            let d = (v as f64) - mean;
            var += d * d;
        }
        let inv = (1.0 / (var / (dim as f64) + eps as f64).sqrt()) as f32;
        let mf = mean as f32;
        for i in 0..dim {
            yr[i] = (xr[i] - mf) * inv * w[i] + b[i];
        }
    }
    y
}

fn mha_sdpa_cpu(q: &[f32], k: &[f32], v: &[f32], q_len: usize, kv_len: usize, n_heads: usize, dh: usize) -> Vec<f32> {
    let dim = n_heads * dh;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let mut out = vec![0.0f32; q_len * dim];
    let nt = std::thread::available_parallelism().map(|n| n.get().clamp(1, 8)).unwrap_or(4);
    if nt <= 1 || q_len * kv_len < 8192 {
        let mut scores = vec![0.0f32; kv_len];
        for tq in 0..q_len {
            for h in 0..n_heads {
                let qv = &q[tq * dim + h * dh..tq * dim + (h + 1) * dh];
                let mut mx = f32::NEG_INFINITY;
                for tk in 0..kv_len {
                    let kv = &k[tk * dim + h * dh..tk * dim + (h + 1) * dh];
                    let mut dot = 0.0f32;
                    for d in 0..dh {
                        dot += qv[d] * kv[d];
                    }
                    let sc = dot * scale;
                    scores[tk] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut sum = 0.0f32;
                for tk in 0..kv_len {
                    let e = (scores[tk] - mx).exp();
                    scores[tk] = e;
                    sum += e;
                }
                let inv = 1.0f32 / sum.max(1e-12);
                let dst = &mut out[tq * dim + h * dh..tq * dim + (h + 1) * dh];
                for tk in 0..kv_len {
                    let w = scores[tk] * inv;
                    let vv = &v[tk * dim + h * dh..tk * dim + (h + 1) * dh];
                    for d in 0..dh {
                        dst[d] += w * vv[d];
                    }
                }
            }
        }
    } else {
        let rows_per = (q_len + nt - 1) / nt;
        std::thread::scope(|scp| {
            for (bi, chunk) in out.chunks_mut(rows_per * dim).enumerate() {
                let t0 = bi * rows_per;
                scp.spawn(move || {
                    let nr = chunk.len() / dim;
                    let mut scores = vec![0.0f32; kv_len];
                    for r in 0..nr {
                        let tq = t0 + r;
                        for h in 0..n_heads {
                            let qv = &q[tq * dim + h * dh..tq * dim + (h + 1) * dh];
                            let mut mx = f32::NEG_INFINITY;
                            for tk in 0..kv_len {
                                let kv = &k[tk * dim + h * dh..tk * dim + (h + 1) * dh];
                                let mut dot = 0.0f32;
                                for d in 0..dh {
                                    dot += qv[d] * kv[d];
                                }
                                let sc = dot * scale;
                                scores[tk] = sc;
                                if sc > mx {
                                    mx = sc;
                                }
                            }
                            let mut sum = 0.0f32;
                            for tk in 0..kv_len {
                                let e = (scores[tk] - mx).exp();
                                scores[tk] = e;
                                sum += e;
                            }
                            let inv = 1.0f32 / sum.max(1e-12);
                            let dst = &mut chunk[r * dim + h * dh..r * dim + (h + 1) * dh];
                            for tk in 0..kv_len {
                                let w = scores[tk] * inv;
                                let vv = &v[tk * dim + h * dh..tk * dim + (h + 1) * dh];
                                for d in 0..dh {
                                    dst[d] += w * vv[d];
                                }
                            }
                        }
                    }
                });
            }
        });
    }
    out
}

struct WhisperConv1d {
    w_nk: DevBuf,
    bias: Vec<f32>,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
}

impl WhisperConv1d {
    fn load(src: &WeightSource, prefix: &str, c_in: usize, c_out: usize, k: usize, stride: usize, pad: usize) -> Result<Self> {
        let wn = format!("{prefix}.weight");
        let sh = src.tensor_shape(&wn)?;
        let raw = src.load_f32(&wn)?;
        let bias = src.load_f32(&format!("{prefix}.bias"))?;
        let mut w_nk = vec![0.0f32; c_out * k * c_in];
        if sh.len() == 3 && sh[1] == k && sh[2] == c_in {
            w_nk.copy_from_slice(&raw);
        } else {
            for o in 0..c_out {
                for ki in 0..k {
                    for ci in 0..c_in {
                        w_nk[o * (k * c_in) + ki * c_in + ci] = raw[(o * c_in + ci) * k + ki];
                    }
                }
            }
        }
        Ok(Self { w_nk: upload_f32(&w_nk)?, bias, c_in, c_out, k, stride, pad })
    }

    fn forward(&self, s: HipStream, pool: &mut GpuBufPool, x_tc: &[f32], t_in: usize) -> Result<(Vec<f32>, usize)> {
        let t_out = (t_in + 2 * self.pad - self.k) / self.stride + 1;
        let k_col = self.k * self.c_in;
        let mut col = vec![0.0f32; t_out * k_col];
        for t in 0..t_out {
            let base = (t * self.stride) as isize - self.pad as isize;
            for ki in 0..self.k {
                let ti = base + ki as isize;
                if ti >= 0 && (ti as usize) < t_in {
                    let ti = ti as usize;
                    col[t * k_col + ki * self.c_in..t * k_col + (ki + 1) * self.c_in]
                        .copy_from_slice(&x_tc[ti * self.c_in..(ti + 1) * self.c_in]);
                }
            }
        }
        let y = pool.gemm_host(s, &self.w_nk, Some(&self.bias), &col, self.c_out, k_col, t_out)?;
        Ok((y, t_out))
    }
}

struct WhisperLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    wq: LinearF32,
    wk: LinearF32,
    wv: LinearF32,
    wo: LinearF32,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1: LinearF32,
    fc2: LinearF32,
}

struct WhisperEncoder {
    conv1: WhisperConv1d,
    conv2: WhisperConv1d,
    pos_embed: Vec<f32>,
    layers: Vec<WhisperLayer>,
    ln_out_w: Vec<f32>,
    ln_out_b: Vec<f32>,
    mel_filters: Vec<f32>,
}

fn build_whisper_mel_filters() -> Vec<f32> {
    let n_fft = 400usize;
    let n_freqs = n_fft / 2 + 1;
    let n_mels = 80usize;
    let sr = 16000.0f64;
    let f_min = 0.0f64;
    let f_max = 8000.0f64;
    let hz_to_mel = |f: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            f_sp * m
        }
    };
    let m_min = hz_to_mel(f_min);
    let m_max = hz_to_mel(f_max);
    let mut f_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64);
        f_pts.push(mel_to_hz(m));
    }
    let mut fft_freqs = Vec::with_capacity(n_freqs);
    for i in 0..n_freqs {
        fft_freqs.push((i as f64) * sr / (n_fft as f64));
    }
    let mut filters = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for k in 0..n_freqs {
            let f = fft_freqs[k];
            let lower = (f - f_left) / (f_center - f_left).max(1e-12);
            let upper = (f_right - f) / (f_right - f_center).max(1e-12);
            let w = lower.min(upper).max(0.0) * enorm;
            filters[m * n_freqs + k] = w as f32;
        }
    }
    filters
}

fn whisper_log_mel(samples_16k: &[f32], mel_filters: &[f32]) -> Vec<f32> {
    let n_fft = 400usize;
    let hop = 160usize;
    let n_freqs = n_fft / 2 + 1;
    let n_mels = 80usize;
    let n_frames = 3000usize;
    let target_len = 30 * 16000;
    let mut wav = vec![0.0f32; target_len];
    let copy_n = samples_16k.len().min(target_len);
    wav[..copy_n].copy_from_slice(&samples_16k[..copy_n]);

    let pad = n_fft / 2;
    let mut padded = vec![0.0f32; target_len + 2 * pad];
    for i in 0..pad {
        padded[i] = wav[pad - i];
        padded[pad + target_len + i] = wav[target_len - 2 - i];
    }
    padded[pad..pad + target_len].copy_from_slice(&wav);

    let mut hann = vec![0.0f32; n_fft];
    for i in 0..n_fft {
        hann[i] = 0.5 * (1.0 - (std::f64::consts::TAU * (i as f64) / (n_fft as f64)).cos()) as f32;
    }
    let mut cos_tbl = vec![0.0f32; n_freqs * n_fft];
    let mut sin_tbl = vec![0.0f32; n_freqs * n_fft];
    for k in 0..n_freqs {
        let base = -std::f64::consts::TAU * (k as f64) / (n_fft as f64);
        for n in 0..n_fft {
            let a = base * (n as f64);
            cos_tbl[k * n_fft + n] = (a.cos() as f32) * hann[n];
            sin_tbl[k * n_fft + n] = (a.sin() as f32) * hann[n];
        }
    }

    let mut mel_tc = vec![0.0f32; n_frames * n_mels];
    let nt = std::thread::available_parallelism().map(|n| n.get().clamp(1, 16)).unwrap_or(4);
    let rows_per = (n_frames + nt - 1) / nt;
    std::thread::scope(|scp| {
        for (bi, chunk) in mel_tc.chunks_mut(rows_per * n_mels).enumerate() {
            let f0 = bi * rows_per;
            let padded_ref = &padded;
            let cos_ref = &cos_tbl;
            let sin_ref = &sin_tbl;
            let filt_ref = mel_filters;
            scp.spawn(move || {
                let nr = chunk.len() / n_mels;
                let mut mag2 = vec![0.0f32; n_freqs];
                for r in 0..nr {
                    let fi = f0 + r;
                    let off = fi * hop;
                    let win = &padded_ref[off..off + n_fft];
                    for k in 0..n_freqs {
                        let cr = &cos_ref[k * n_fft..(k + 1) * n_fft];
                        let sr = &sin_ref[k * n_fft..(k + 1) * n_fft];
                        let mut re = 0.0f32;
                        let mut im = 0.0f32;
                        for n in 0..n_fft {
                            let v = win[n];
                            re += v * cr[n];
                            im += v * sr[n];
                        }
                        mag2[k] = re * re + im * im;
                    }
                    let dst = &mut chunk[r * n_mels..(r + 1) * n_mels];
                    for m in 0..n_mels {
                        let fr = &filt_ref[m * n_freqs..(m + 1) * n_freqs];
                        let mut sum = 0.0f32;
                        for k in 0..n_freqs {
                            sum += fr[k] * mag2[k];
                        }
                        dst[m] = sum.max(1e-10).log10();
                    }
                }
            });
        }
    });
    let max_val = mel_tc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor_val = max_val - 8.0;
    for v in &mut mel_tc {
        *v = (v.max(floor_val) + 4.0) * 0.25;
    }
    mel_tc
}

impl WhisperEncoder {
    fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let pfx = if src.has_tensor("model.encoder.conv1.weight") {
            "model.encoder."
        } else if src.has_tensor("encoder.conv1.weight") {
            "encoder."
        } else {
            ""
        };
        let conv1 = WhisperConv1d::load(&src, &format!("{pfx}conv1"), 80, 384, 3, 1, 1)?;
        let conv2 = WhisperConv1d::load(&src, &format!("{pfx}conv2"), 384, 384, 3, 2, 1)?;
        let pos_embed = src.load_f32(&format!("{pfx}embed_positions.weight"))?;
        let mut layers = Vec::with_capacity(4);
        for i in 0..4 {
            let lp = format!("{pfx}layers.{i}");
            layers.push(WhisperLayer {
                ln1_w: src.load_f32(&format!("{lp}.self_attn_layer_norm.weight"))?,
                ln1_b: src.load_f32(&format!("{lp}.self_attn_layer_norm.bias"))?,
                wq: LinearF32::load(&src, &format!("{lp}.self_attn.q_proj"), true)?,
                wk: LinearF32::load(&src, &format!("{lp}.self_attn.k_proj"), false)?,
                wv: LinearF32::load(&src, &format!("{lp}.self_attn.v_proj"), true)?,
                wo: LinearF32::load(&src, &format!("{lp}.self_attn.out_proj"), true)?,
                ln2_w: src.load_f32(&format!("{lp}.final_layer_norm.weight"))?,
                ln2_b: src.load_f32(&format!("{lp}.final_layer_norm.bias"))?,
                fc1: LinearF32::load(&src, &format!("{lp}.fc1"), true)?,
                fc2: LinearF32::load(&src, &format!("{lp}.fc2"), true)?,
            });
        }
        let ln_out_w = src.load_f32(&format!("{pfx}layer_norm.weight"))?;
        let ln_out_b = src.load_f32(&format!("{pfx}layer_norm.bias"))?;
        Ok(Self {
            conv1,
            conv2,
            pos_embed,
            layers,
            ln_out_w,
            ln_out_b,
            mel_filters: build_whisper_mel_filters(),
        })
    }

    fn encode_segment_5h(&self, s: HipStream, pool: &mut GpuBufPool, seg_16k: &[f32]) -> Result<Vec<f32>> {
        let mel = whisper_log_mel(seg_16k, &self.mel_filters);
        let (mut h1, t1) = self.conv1.forward(s, pool, &mel, 3000)?;
        for v in &mut h1 {
            *v = gelu_exact(*v);
        }
        let (mut x, t2) = self.conv2.forward(s, pool, &h1, t1)?;
        for v in &mut x {
            *v = gelu_exact(*v);
        }
        let dim = 384usize;
        for i in 0..(t2 * dim) {
            x[i] += self.pos_embed[i];
        }
        let mut h_states: Vec<Vec<f32>> = Vec::with_capacity(5);
        h_states.push(x.clone());
        for (li, layer) in self.layers.iter().enumerate() {
            let xn = layernorm_cpu(&x, &layer.ln1_w, &layer.ln1_b, t2, dim, 1e-5);
            let q = layer.wq.forward_host(s, pool, &xn, t2)?;
            let k = layer.wk.forward_host(s, pool, &xn, t2)?;
            let v = layer.wv.forward_host(s, pool, &xn, t2)?;
            let attn = mha_sdpa_cpu(&q, &k, &v, t2, t2, 6, 64);
            let proj = layer.wo.forward_host(s, pool, &attn, t2)?;
            for i in 0..x.len() {
                x[i] += proj[i];
            }
            let xn2 = layernorm_cpu(&x, &layer.ln2_w, &layer.ln2_b, t2, dim, 1e-5);
            let mut mid = layer.fc1.forward_host(s, pool, &xn2, t2)?;
            for v in &mut mid {
                *v = gelu_exact(*v);
            }
            let down = layer.fc2.forward_host(s, pool, &mid, t2)?;
            for i in 0..x.len() {
                x[i] += down[i];
            }
            if li + 1 < self.layers.len() {
                h_states.push(x.clone());
            }
        }
        let x_final = layernorm_cpu(&x, &self.ln_out_w, &self.ln_out_b, t2, dim, 1e-5);
        h_states.push(x_final);

        let mut stacked = vec![0.0f32; t2 * 5 * dim];
        for t in 0..t2 {
            for hs in 0..5 {
                let src = &h_states[hs][t * dim..(t + 1) * dim];
                let dst = &mut stacked[(t * 5 + hs) * dim..(t * 5 + hs + 1) * dim];
                dst.copy_from_slice(src);
            }
        }
        Ok(stacked)
    }

    fn extract_frame_chunks(&self, s: HipStream, pool: &mut GpuBufPool, samples_16k: &[f32], fps: usize, n_video_frames: usize) -> Result<Vec<Vec<f32>>> {
        let seg_len = 30 * 16000;
        let dim = 384usize;
        let stride_5 = 5 * dim;
        let mut all_50hz = Vec::new();
        let mut pos = 0usize;
        while pos < samples_16k.len() || all_50hz.is_empty() {
            let end = (pos + seg_len).min(samples_16k.len());
            let seg = &samples_16k[pos..end];
            let stacked = self.encode_segment_5h(s, pool, seg)?;
            all_50hz.extend_from_slice(&stacked);
            pos = end;
            if pos >= samples_16k.len() {
                break;
            }
        }
        let actual_50hz = (((samples_16k.len() as f64) / 16000.0) * 50.0).floor() as usize;
        let keep = actual_50hz.min(all_50hz.len() / stride_5);
        all_50hz.truncate(keep * stride_5);

        let mult = 50.0f64 / (fps.max(1) as f64);
        let pad_nums = mult.ceil() as usize;
        let pad_left = pad_nums * 2;
        let pad_right = pad_nums * 6 + 32;
        let mut padded = vec![0.0f32; (pad_left + keep + pad_right) * stride_5];
        padded[pad_left * stride_5..(pad_left + keep) * stride_5].copy_from_slice(&all_50hz);

        let mut pe = vec![0.0f32; 50 * dim];
        for p in 0..50 {
            for i in (0..dim).step_by(2) {
                let div = ((i as f64) * (-(10000.0f64).ln() / (dim as f64))).exp();
                let ang = (p as f64) * div;
                pe[p * dim + i] = ang.sin() as f32;
                pe[p * dim + i + 1] = ang.cos() as f32;
            }
        }

        let mut chunks = Vec::with_capacity(n_video_frames);
        let total_padded = pad_left + keep + pad_right;
        for fi in 0..n_video_frames {
            let aidx = ((fi as f64) * mult).floor() as usize;
            let start = (pad_left + aidx).saturating_sub(4).min(total_padded.saturating_sub(10));
            let mut clip = padded[start * stride_5..(start + 10) * stride_5].to_vec();
            for j in 0..clip.len() {
                clip[j] += pe[j];
            }
            chunks.push(clip);
        }
        Ok(chunks)
    }
}

struct VaeResnet {
    norm1: Gn,
    conv1: Conv2d,
    norm2: Gn,
    conv2: Conv2d,
    shortcut: Option<Conv2d>,
}

impl VaeResnet {
    fn load(src: &WeightSource, prefix: &str, cin: usize, cout: usize, is_ohwi: bool) -> Result<Self> {
        let sc_key = format!("{prefix}.conv_shortcut.weight");
        Ok(Self {
            norm1: Gn::load(src, &format!("{prefix}.norm1"), 1e-6)?,
            conv1: Conv2d::load(src, &format!("{prefix}.conv1"), cin, 3, 3, is_ohwi)?,
            norm2: Gn::load(src, &format!("{prefix}.norm2"), 1e-6)?,
            conv2: Conv2d::load(src, &format!("{prefix}.conv2"), cout, 3, 3, is_ohwi)?,
            shortcut: if src.has_tensor(&sc_key) {
                Some(Conv2d::load(src, &format!("{prefix}.conv_shortcut"), cin, 1, 1, is_ohwi)?)
            } else {
                None
            },
        })
    }

    fn forward_pool(&self, s: HipStream, pool: &mut GpuBufPool, c: usize, h: usize, w: usize) -> Result<usize> {
        let c1 = self.conv1.cout;
        let cout = self.conv2.cout;
        let hw = h * w;
        let pb = GpuBufPool::ensure(&mut pool.b, c.max(c1).max(cout) * hw * 4)?;
        let pc = GpuBufPool::ensure(&mut pool.c, c1.max(cout) * hw * 4)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.norm1.forward_into(s, pa, pb, c, h, w, true)?;
        self.conv1.forward_into(s, pb, pc, h, w, 1, 1)?;
        self.norm2.forward_into(s, pc, pb, c1, h, w, true)?;
        self.conv2.forward_into(s, pb, pc, h, w, 1, 1)?;
        if let Some(ref sh) = self.shortcut {
            sh.forward_into(s, pa, pb, h, w, 1, 0)?;
            unsafe {
                ops::rad_vec_add(s, pb, pc, pc, (cout * hw) as i32);
            }
        } else {
            unsafe {
                ops::rad_vec_add(s, pa, pc, pc, (cout * hw) as i32);
            }
        }
        std::mem::swap(&mut pool.a, &mut pool.c);
        Ok(cout)
    }
}

struct VaeMidAttn {
    gn: Gn,
    to_q: Conv2d,
    to_k: Conv2d,
    to_v: Conv2d,
    to_out: Conv2d,
}

impl VaeMidAttn {
    fn load(src: &WeightSource, prefix: &str, c: usize, is_ohwi: bool) -> Result<Self> {
        Ok(Self {
            gn: Gn::load(src, &format!("{prefix}.group_norm"), 1e-6)?,
            to_q: Conv2d::load(src, &format!("{prefix}.to_q"), c, 1, 1, is_ohwi)?,
            to_k: Conv2d::load(src, &format!("{prefix}.to_k"), c, 1, 1, is_ohwi)?,
            to_v: Conv2d::load(src, &format!("{prefix}.to_v"), c, 1, 1, is_ohwi)?,
            to_out: Conv2d::load(src, &format!("{prefix}.to_out.0"), c, 1, 1, is_ohwi)?,
        })
    }

    fn forward_pool(&self, s: HipStream, pool: &mut GpuBufPool, c: usize, h: usize, w: usize) -> Result<()> {
        let hw = h * w;
        let bytes = c * hw * 4;
        let pb = GpuBufPool::ensure(&mut pool.b, bytes)?;
        let pc = GpuBufPool::ensure(&mut pool.c, bytes)?;
        let pd = GpuBufPool::ensure(&mut pool.d, bytes)?;
        let pe = GpuBufPool::ensure(&mut pool.e, bytes)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.gn.forward_into(s, pa, pb, c, h, w, false)?;
        self.to_q.forward_into(s, pb, pc, h, w, 1, 0)?;
        self.to_k.forward_into(s, pb, pd, h, w, 1, 0)?;
        self.to_v.forward_into(s, pb, pe, h, w, 1, 0)?;
        unsafe {
            ops_ext::rad_vae_mid_attn(s, pc, pd, pe, pb, c as i32, hw as i32);
        }
        self.to_out.forward_into(s, pb, pc, h, w, 1, 0)?;
        unsafe {
            ops::rad_vec_add(s, pa, pc, pc, (c * hw) as i32);
        }
        std::mem::swap(&mut pool.a, &mut pool.c);
        Ok(())
    }
}

struct SdVae {
    enc_conv_in: Conv2d,
    enc_downs: Vec<(Vec<VaeResnet>, Option<Conv2d>)>,
    enc_mid_r0: VaeResnet,
    enc_mid_attn: VaeMidAttn,
    enc_mid_r1: VaeResnet,
    enc_norm_out: Gn,
    enc_conv_out: Conv2d,
    quant_conv: Conv2d,
    post_quant_conv: Conv2d,
    dec_conv_in: Conv2d,
    dec_mid_r0: VaeResnet,
    dec_mid_attn: VaeMidAttn,
    dec_mid_r1: VaeResnet,
    dec_ups: Vec<(Vec<VaeResnet>, Option<Conv2d>)>,
    dec_norm_out: Gn,
    dec_conv_out: Conv2d,
}

impl SdVae {
    fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let is_ohwi = detect_ohwi(&src, &["decoder.conv_in.weight", "decoder.conv_out.weight", "encoder.conv_out.weight"]);
        let enc_conv_in = Conv2d::load(&src, "encoder.conv_in", 3, 3, 3, is_ohwi)?;
        let down_ch = [128usize, 256, 512, 512];
        let mut enc_downs = Vec::with_capacity(4);
        let mut cur_c = 128usize;
        for (bi, &ch) in down_ch.iter().enumerate() {
            let r0 = VaeResnet::load(&src, &format!("encoder.down_blocks.{bi}.resnets.0"), cur_c, ch, is_ohwi)?;
            let r1 = VaeResnet::load(&src, &format!("encoder.down_blocks.{bi}.resnets.1"), ch, ch, is_ohwi)?;
            let ds_p = format!("encoder.down_blocks.{bi}.downsamplers.0.conv");
            let ds = if src.has_tensor(&format!("{ds_p}.weight")) {
                Some(Conv2d::load(&src, &ds_p, ch, 3, 3, is_ohwi)?)
            } else {
                None
            };
            enc_downs.push((vec![r0, r1], ds));
            cur_c = ch;
        }
        let enc_mid_r0 = VaeResnet::load(&src, "encoder.mid_block.resnets.0", 512, 512, is_ohwi)?;
        let enc_mid_attn = VaeMidAttn::load(&src, "encoder.mid_block.attentions.0", 512, is_ohwi)?;
        let enc_mid_r1 = VaeResnet::load(&src, "encoder.mid_block.resnets.1", 512, 512, is_ohwi)?;
        let enc_norm_out = Gn::load(&src, "encoder.conv_norm_out", 1e-6)?;
        let enc_conv_out = Conv2d::load(&src, "encoder.conv_out", 512, 3, 3, is_ohwi)?;
        let quant_conv = Conv2d::load(&src, "quant_conv", 8, 1, 1, is_ohwi)?;

        let post_quant_conv = Conv2d::load(&src, "post_quant_conv", 4, 1, 1, is_ohwi)?;
        let dec_conv_in = Conv2d::load(&src, "decoder.conv_in", 4, 3, 3, is_ohwi)?;
        let dec_mid_r0 = VaeResnet::load(&src, "decoder.mid_block.resnets.0", 512, 512, is_ohwi)?;
        let dec_mid_attn = VaeMidAttn::load(&src, "decoder.mid_block.attentions.0", 512, is_ohwi)?;
        let dec_mid_r1 = VaeResnet::load(&src, "decoder.mid_block.resnets.1", 512, 512, is_ohwi)?;
        let up_ch = [512usize, 512, 256, 128];
        let mut dec_ups = Vec::with_capacity(4);
        let mut cur_u = 512usize;
        for (bi, &ch) in up_ch.iter().enumerate() {
            let r0 = VaeResnet::load(&src, &format!("decoder.up_blocks.{bi}.resnets.0"), cur_u, ch, is_ohwi)?;
            let r1 = VaeResnet::load(&src, &format!("decoder.up_blocks.{bi}.resnets.1"), ch, ch, is_ohwi)?;
            let r2 = VaeResnet::load(&src, &format!("decoder.up_blocks.{bi}.resnets.2"), ch, ch, is_ohwi)?;
            let up_p = format!("decoder.up_blocks.{bi}.upsamplers.0.conv");
            let up = if src.has_tensor(&format!("{up_p}.weight")) {
                Some(Conv2d::load(&src, &up_p, ch, 3, 3, is_ohwi)?)
            } else {
                None
            };
            dec_ups.push((vec![r0, r1, r2], up));
            cur_u = ch;
        }
        let dec_norm_out = Gn::load(&src, "decoder.conv_norm_out", 1e-6)?;
        let dec_conv_out = Conv2d::load(&src, "decoder.conv_out", 128, 3, 3, is_ohwi)?;
        Ok(Self {
            enc_conv_in,
            enc_downs,
            enc_mid_r0,
            enc_mid_attn,
            enc_mid_r1,
            enc_norm_out,
            enc_conv_out,
            quant_conv,
            post_quant_conv,
            dec_conv_in,
            dec_mid_r0,
            dec_mid_attn,
            dec_mid_r1,
            dec_ups,
            dec_norm_out,
            dec_conv_out,
        })
    }

    fn encode_256(&self, s: HipStream, pool: &mut GpuBufPool, rgb_chw: &[f32]) -> Result<Vec<f32>> {
        let mut h = 256usize;
        let mut w = 256usize;
        GpuBufPool::ensure(&mut pool.a, rgb_chw.len() * 4)?;
        h2d_f32(s, pool.a.as_mut().unwrap(), rgb_chw)?;
        let pc = GpuBufPool::ensure(&mut pool.c, 128 * h * w * 4)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.enc_conv_in.forward_into(s, pa, pc, h, w, 1, 1)?;
        std::mem::swap(&mut pool.a, &mut pool.c);
        let mut c = 128usize;
        for (resnets, ds) in &self.enc_downs {
            for r in resnets {
                c = r.forward_pool(s, pool, c, h, w)?;
            }
            if let Some(ref dconv) = ds {
                let (hn, wn) = (h / 2, w / 2);
                let pc = GpuBufPool::ensure(&mut pool.c, c * hn * wn * 4)?;
                let pa = pool.a.as_ref().unwrap().ptr as *const f32;
                dconv.forward_into(s, pa, pc, h, w, 2, 0)?;
                std::mem::swap(&mut pool.a, &mut pool.c);
                h = hn;
                w = wn;
            }
        }
        c = self.enc_mid_r0.forward_pool(s, pool, c, h, w)?;
        self.enc_mid_attn.forward_pool(s, pool, c, h, w)?;
        c = self.enc_mid_r1.forward_pool(s, pool, c, h, w)?;
        let pb = GpuBufPool::ensure(&mut pool.b, c * h * w * 4)?;
        let pc = GpuBufPool::ensure(&mut pool.c, 8 * h * w * 4)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.enc_norm_out.forward_into(s, pa, pb, c, h, w, true)?;
        self.enc_conv_out.forward_into(s, pb, pc, h, w, 1, 1)?;
        let pb2 = GpuBufPool::ensure(&mut pool.b, 8 * h * w * 4)?;
        self.quant_conv.forward_into(s, pc, pb2, h, w, 1, 0)?;
        let mut moments = vec![0.0f32; 8 * h * w];
        d2h_f32(s, pool.b.as_ref().unwrap(), &mut moments)?;
        let mut mean = moments[..4 * h * w].to_vec();
        for v in &mut mean {
            *v *= MUSETALK_VAE_SCALE;
        }
        Ok(mean)
    }

    fn decode_32(&self, s: HipStream, pool: &mut GpuBufPool, lat_4x32x32: &[f32]) -> Result<Vec<f32>> {
        let mut h = 32usize;
        let mut w = 32usize;
        let scaled: Vec<f32> = lat_4x32x32.iter().map(|&v| v / MUSETALK_VAE_SCALE).collect();
        GpuBufPool::ensure(&mut pool.a, scaled.len() * 4)?;
        h2d_f32(s, pool.a.as_mut().unwrap(), &scaled)?;
        let pb = GpuBufPool::ensure(&mut pool.b, 4 * h * w * 4)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.post_quant_conv.forward_into(s, pa, pb, h, w, 1, 0)?;
        let pc = GpuBufPool::ensure(&mut pool.c, 512 * h * w * 4)?;
        self.dec_conv_in.forward_into(s, pb, pc, h, w, 1, 1)?;
        std::mem::swap(&mut pool.a, &mut pool.c);
        let mut c = 512usize;
        c = self.dec_mid_r0.forward_pool(s, pool, c, h, w)?;
        self.dec_mid_attn.forward_pool(s, pool, c, h, w)?;
        c = self.dec_mid_r1.forward_pool(s, pool, c, h, w)?;
        for (resnets, up) in &self.dec_ups {
            for r in resnets {
                c = r.forward_pool(s, pool, c, h, w)?;
            }
            if let Some(ref uconv) = up {
                let (hn, wn) = (h * 2, w * 2);
                let pb = GpuBufPool::ensure(&mut pool.b, c * hn * wn * 4)?;
                let pc = GpuBufPool::ensure(&mut pool.c, c * hn * wn * 4)?;
                let pa = pool.a.as_ref().unwrap().ptr as *const f32;
                unsafe {
                    ops_ext::rad_vae_upsample2x(s, pa, pb, c as i32, h as i32, w as i32);
                }
                uconv.forward_into(s, pb, pc, hn, wn, 1, 1)?;
                std::mem::swap(&mut pool.a, &mut pool.c);
                h = hn;
                w = wn;
            }
        }
        let pb = GpuBufPool::ensure(&mut pool.b, c * h * w * 4)?;
        let pc = GpuBufPool::ensure(&mut pool.c, 3 * h * w * 4)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.dec_norm_out.forward_into(s, pa, pb, c, h, w, true)?;
        self.dec_conv_out.forward_into(s, pb, pc, h, w, 1, 1)?;
        let mut out = vec![0.0f32; 3 * h * w];
        d2h_f32(s, pool.c.as_ref().unwrap(), &mut out)?;
        Ok(out)
    }
}

struct UnetResnet {
    norm1: Gn,
    conv1: Conv2d,
    norm2: Gn,
    conv2: Conv2d,
    shortcut: Option<Conv2d>,
}

impl UnetResnet {
    fn load(src: &WeightSource, prefix: &str, cin: usize, cout: usize, t_emb_silu: &[f32], is_ohwi: bool) -> Result<Self> {
        let tw = src.load_f32(&format!("{prefix}.time_emb_proj.weight"))?;
        let tb = src.load_f32(&format!("{prefix}.time_emb_proj.bias"))?;
        let td = t_emb_silu.len();
        let mut extra = vec![0.0f32; cout];
        for o in 0..cout {
            let mut acc = tb[o];
            let row = &tw[o * td..(o + 1) * td];
            for i in 0..td {
                acc += row[i] * t_emb_silu[i];
            }
            extra[o] = acc;
        }
        let sc_key = format!("{prefix}.conv_shortcut.weight");
        Ok(Self {
            norm1: Gn::load(src, &format!("{prefix}.norm1"), 1e-5)?,
            conv1: Conv2d::load_with_extra_bias(src, &format!("{prefix}.conv1"), cin, 3, 3, &extra, is_ohwi)?,
            norm2: Gn::load(src, &format!("{prefix}.norm2"), 1e-5)?,
            conv2: Conv2d::load(src, &format!("{prefix}.conv2"), cout, 3, 3, is_ohwi)?,
            shortcut: if src.has_tensor(&sc_key) {
                Some(Conv2d::load(src, &format!("{prefix}.conv_shortcut"), cin, 1, 1, is_ohwi)?)
            } else {
                None
            },
        })
    }

    fn forward_chw(&self, s: HipStream, pool: &mut GpuBufPool, x_chw: &[f32], c: usize, h: usize, w: usize) -> Result<Vec<f32>> {
        let c1 = self.conv1.cout;
        let cout = self.conv2.cout;
        let hw = h * w;
        GpuBufPool::ensure(&mut pool.a, c * hw * 4)?;
        h2d_f32(s, pool.a.as_mut().unwrap(), x_chw)?;
        let pb = GpuBufPool::ensure(&mut pool.b, c.max(c1).max(cout) * hw * 4)?;
        let pc = GpuBufPool::ensure(&mut pool.c, c1.max(cout) * hw * 4)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.norm1.forward_into(s, pa, pb, c, h, w, true)?;
        self.conv1.forward_into(s, pb, pc, h, w, 1, 1)?;
        self.norm2.forward_into(s, pc, pb, c1, h, w, true)?;
        self.conv2.forward_into(s, pb, pc, h, w, 1, 1)?;
        if let Some(ref sh) = self.shortcut {
            sh.forward_into(s, pa, pb, h, w, 1, 0)?;
            unsafe {
                ops::rad_vec_add(s, pb, pc, pc, (cout * hw) as i32);
            }
        } else {
            unsafe {
                ops::rad_vec_add(s, pa, pc, pc, (cout * hw) as i32);
            }
        }
        let mut out = vec![0.0f32; cout * hw];
        d2h_f32(s, pool.c.as_ref().unwrap(), &mut out)?;
        Ok(out)
    }
}

struct SpatialTransformer {
    norm: Gn,
    proj_in: Conv2d,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    a1_q: LinearF32,
    a1_k: LinearF32,
    a1_v: LinearF32,
    a1_o: LinearF32,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    a2_q: LinearF32,
    a2_k: LinearF32,
    a2_v: LinearF32,
    a2_o: LinearF32,
    norm3_w: Vec<f32>,
    norm3_b: Vec<f32>,
    ff_in: LinearF32,
    ff_out: LinearF32,
    proj_out: Conv2d,
    c: usize,
    n_heads: usize,
}

impl SpatialTransformer {
    fn load(src: &WeightSource, prefix: &str, c: usize, is_ohwi: bool) -> Result<Self> {
        let tb = format!("{prefix}.transformer_blocks.0");
        Ok(Self {
            norm: Gn::load(src, &format!("{prefix}.norm"), 1e-6)?,
            proj_in: Conv2d::load(src, &format!("{prefix}.proj_in"), c, 1, 1, is_ohwi)?,
            norm1_w: src.load_f32(&format!("{tb}.norm1.weight"))?,
            norm1_b: src.load_f32(&format!("{tb}.norm1.bias"))?,
            a1_q: LinearF32::load(src, &format!("{tb}.attn1.to_q"), false)?,
            a1_k: LinearF32::load(src, &format!("{tb}.attn1.to_k"), false)?,
            a1_v: LinearF32::load(src, &format!("{tb}.attn1.to_v"), false)?,
            a1_o: LinearF32::load(src, &format!("{tb}.attn1.to_out.0"), true)?,
            norm2_w: src.load_f32(&format!("{tb}.norm2.weight"))?,
            norm2_b: src.load_f32(&format!("{tb}.norm2.bias"))?,
            a2_q: LinearF32::load(src, &format!("{tb}.attn2.to_q"), false)?,
            a2_k: LinearF32::load(src, &format!("{tb}.attn2.to_k"), false)?,
            a2_v: LinearF32::load(src, &format!("{tb}.attn2.to_v"), false)?,
            a2_o: LinearF32::load(src, &format!("{tb}.attn2.to_out.0"), true)?,
            norm3_w: src.load_f32(&format!("{tb}.norm3.weight"))?,
            norm3_b: src.load_f32(&format!("{tb}.norm3.bias"))?,
            ff_in: LinearF32::load(src, &format!("{tb}.ff.net.0.proj"), true)?,
            ff_out: LinearF32::load(src, &format!("{tb}.ff.net.2"), true)?,
            proj_out: Conv2d::load(src, &format!("{prefix}.proj_out"), c, 1, 1, is_ohwi)?,
            c,
            n_heads: 8,
        })
    }

    fn forward_chw(&self, s: HipStream, pool: &mut GpuBufPool, x_chw: &[f32], h: usize, w: usize, ctx_50x384: &[f32]) -> Result<Vec<f32>> {
        let c = self.c;
        let hw = h * w;
        let dh = c / self.n_heads;
        GpuBufPool::ensure(&mut pool.a, c * hw * 4)?;
        h2d_f32(s, pool.a.as_mut().unwrap(), x_chw)?;
        let pb = GpuBufPool::ensure(&mut pool.b, c * hw * 4)?;
        let pc = GpuBufPool::ensure(&mut pool.c, c * hw * 4)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.norm.forward_into(s, pa, pb, c, h, w, false)?;
        self.proj_in.forward_into(s, pb, pc, h, w, 1, 0)?;
        let mut h_chw = vec![0.0f32; c * hw];
        d2h_f32(s, pool.c.as_ref().unwrap(), &mut h_chw)?;

        let mut seq = vec![0.0f32; hw * c];
        for ci in 0..c {
            for p in 0..hw {
                seq[p * c + ci] = h_chw[ci * hw + p];
            }
        }

        let n1 = layernorm_cpu(&seq, &self.norm1_w, &self.norm1_b, hw, c, 1e-5);
        let q1 = self.a1_q.forward_host(s, pool, &n1, hw)?;
        let k1 = self.a1_k.forward_host(s, pool, &n1, hw)?;
        let v1 = self.a1_v.forward_host(s, pool, &n1, hw)?;
        let o1 = mha_sdpa_cpu(&q1, &k1, &v1, hw, hw, self.n_heads, dh);
        let p1 = self.a1_o.forward_host(s, pool, &o1, hw)?;
        for i in 0..seq.len() {
            seq[i] += p1[i];
        }

        let n2 = layernorm_cpu(&seq, &self.norm2_w, &self.norm2_b, hw, c, 1e-5);
        let q2 = self.a2_q.forward_host(s, pool, &n2, hw)?;
        let k2 = self.a2_k.forward_host(s, pool, ctx_50x384, 50)?;
        let v2 = self.a2_v.forward_host(s, pool, ctx_50x384, 50)?;
        let o2 = mha_sdpa_cpu(&q2, &k2, &v2, hw, 50, self.n_heads, dh);
        let p2 = self.a2_o.forward_host(s, pool, &o2, hw)?;
        for i in 0..seq.len() {
            seq[i] += p2[i];
        }

        let n3 = layernorm_cpu(&seq, &self.norm3_w, &self.norm3_b, hw, c, 1e-5);
        let ff2 = self.ff_in.forward_host(s, pool, &n3, hw)?;
        let inner = self.ff_out.n_in;
        let mut geglu = vec![0.0f32; hw * inner];
        for r in 0..hw {
            let src = &ff2[r * 2 * inner..(r + 1) * 2 * inner];
            let dst = &mut geglu[r * inner..(r + 1) * inner];
            for j in 0..inner {
                dst[j] = src[j] * gelu_exact(src[inner + j]);
            }
        }
        let p3 = self.ff_out.forward_host(s, pool, &geglu, hw)?;
        for i in 0..seq.len() {
            seq[i] += p3[i];
        }

        for ci in 0..c {
            for p in 0..hw {
                h_chw[ci * hw + p] = seq[p * c + ci];
            }
        }
        GpuBufPool::ensure(&mut pool.b, c * hw * 4)?;
        h2d_f32(s, pool.b.as_mut().unwrap(), &h_chw)?;
        let pc2 = GpuBufPool::ensure(&mut pool.c, c * hw * 4)?;
        let pb2 = pool.b.as_ref().unwrap().ptr as *const f32;
        self.proj_out.forward_into(s, pb2, pc2, h, w, 1, 0)?;
        let mut out = vec![0.0f32; c * hw];
        d2h_f32(s, pool.c.as_ref().unwrap(), &mut out)?;
        for i in 0..out.len() {
            out[i] += x_chw[i];
        }
        Ok(out)
    }
}

struct UnetDownBlock {
    resnets: Vec<UnetResnet>,
    attns: Vec<SpatialTransformer>,
    downsample: Option<Conv2d>,
}

struct UnetUpBlock {
    resnets: Vec<UnetResnet>,
    attns: Vec<SpatialTransformer>,
    upsample: Option<Conv2d>,
}

struct MuseTalkUnet {
    conv_in: Conv2d,
    downs: Vec<UnetDownBlock>,
    mid_r0: UnetResnet,
    mid_attn: SpatialTransformer,
    mid_r1: UnetResnet,
    ups: Vec<UnetUpBlock>,
    conv_norm_out: Gn,
    conv_out: Conv2d,
}

impl MuseTalkUnet {
    fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let mut t0_sin = vec![0.0f32; 320];
        for i in 0..160 {
            t0_sin[i] = 1.0;
        }
        let l1_w = src.load_f32("time_embedding.linear_1.weight")?;
        let l1_b = src.load_f32("time_embedding.linear_1.bias")?;
        let l2_w = src.load_f32("time_embedding.linear_2.weight")?;
        let l2_b = src.load_f32("time_embedding.linear_2.bias")?;
        let mut t1 = vec![0.0f32; 1280];
        for o in 0..1280 {
            let mut acc = l1_b[o];
            let row = &l1_w[o * 320..(o + 1) * 320];
            for i in 0..320 {
                acc += row[i] * t0_sin[i];
            }
            t1[o] = silu_f32(acc);
        }
        let mut t_emb_silu = vec![0.0f32; 1280];
        for o in 0..1280 {
            let mut acc = l2_b[o];
            let row = &l2_w[o * 1280..(o + 1) * 1280];
            for i in 0..1280 {
                acc += row[i] * t1[i];
            }
            t_emb_silu[o] = silu_f32(acc);
        }

        let is_ohwi = detect_ohwi(&src, &["conv_in.weight", "conv_out.weight"]);
        let conv_in = Conv2d::load(&src, "conv_in", 8, 3, 3, is_ohwi)?;
        let chs = [320usize, 640, 1280, 1280];
        let mut downs = Vec::with_capacity(4);
        let mut cur_c = 320usize;
        let mut skip_chs = vec![320usize];
        for (bi, &ch) in chs.iter().enumerate() {
            let has_attn = bi < 3;
            let mut resnets = Vec::with_capacity(2);
            let mut attns = Vec::new();
            for ri in 0..2 {
                let in_c = if ri == 0 { cur_c } else { ch };
                resnets.push(UnetResnet::load(&src, &format!("down_blocks.{bi}.resnets.{ri}"), in_c, ch, &t_emb_silu, is_ohwi)?);
                if has_attn {
                    attns.push(SpatialTransformer::load(&src, &format!("down_blocks.{bi}.attentions.{ri}"), ch, is_ohwi)?);
                }
                skip_chs.push(ch);
            }
            let downsample = if bi < 3 {
                skip_chs.push(ch);
                Some(Conv2d::load(&src, &format!("down_blocks.{bi}.downsamplers.0.conv"), ch, 3, 3, is_ohwi)?)
            } else {
                None
            };
            downs.push(UnetDownBlock { resnets, attns, downsample });
            cur_c = ch;
        }
        let mid_r0 = UnetResnet::load(&src, "mid_block.resnets.0", 1280, 1280, &t_emb_silu, is_ohwi)?;
        let mid_attn = SpatialTransformer::load(&src, "mid_block.attentions.0", 1280, is_ohwi)?;
        let mid_r1 = UnetResnet::load(&src, "mid_block.resnets.1", 1280, 1280, &t_emb_silu, is_ohwi)?;

        let rev_chs = [1280usize, 1280, 640, 320];
        let mut ups = Vec::with_capacity(4);
        let mut up_cur = 1280usize;
        for (bi, &ch) in rev_chs.iter().enumerate() {
            let has_attn = bi > 0;
            let mut resnets = Vec::with_capacity(3);
            let mut attns = Vec::new();
            for ri in 0..3 {
                let skip_c = skip_chs.pop().unwrap();
                let in_c = up_cur + skip_c;
                resnets.push(UnetResnet::load(&src, &format!("up_blocks.{bi}.resnets.{ri}"), in_c, ch, &t_emb_silu, is_ohwi)?);
                if has_attn {
                    attns.push(SpatialTransformer::load(&src, &format!("up_blocks.{bi}.attentions.{ri}"), ch, is_ohwi)?);
                }
                up_cur = ch;
            }
            let upsample = if bi < 3 {
                Some(Conv2d::load(&src, &format!("up_blocks.{bi}.upsamplers.0.conv"), ch, 3, 3, is_ohwi)?)
            } else {
                None
            };
            ups.push(UnetUpBlock { resnets, attns, upsample });
        }
        let conv_norm_out = Gn::load(&src, "conv_norm_out", 1e-5)?;
        let conv_out = Conv2d::load(&src, "conv_out", 320, 3, 3, is_ohwi)?;
        Ok(Self { conv_in, downs, mid_r0, mid_attn, mid_r1, ups, conv_norm_out, conv_out })
    }

    fn forward_single(&self, s: HipStream, pool: &mut GpuBufPool, lat_8x32x32: &[f32], audio_50x384: &[f32]) -> Result<Vec<f32>> {
        let mut h = 32usize;
        let mut w = 32usize;
        GpuBufPool::ensure(&mut pool.a, lat_8x32x32.len() * 4)?;
        h2d_f32(s, pool.a.as_mut().unwrap(), lat_8x32x32)?;
        let pc = GpuBufPool::ensure(&mut pool.c, 320 * h * w * 4)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.conv_in.forward_into(s, pa, pc, h, w, 1, 1)?;
        let mut x = vec![0.0f32; 320 * h * w];
        d2h_f32(s, pool.c.as_ref().unwrap(), &mut x)?;
        let mut c = 320usize;
        let mut skips: Vec<(Vec<f32>, usize, usize, usize)> = Vec::with_capacity(12);
        skips.push((x.clone(), c, h, w));

        for blk in &self.downs {
            for ri in 0..blk.resnets.len() {
                x = blk.resnets[ri].forward_chw(s, pool, &x, c, h, w)?;
                c = blk.resnets[ri].conv2.cout;
                if ri < blk.attns.len() {
                    x = blk.attns[ri].forward_chw(s, pool, &x, h, w, audio_50x384)?;
                }
                skips.push((x.clone(), c, h, w));
            }
            if let Some(ref ds) = blk.downsample {
                GpuBufPool::ensure(&mut pool.a, x.len() * 4)?;
                h2d_f32(s, pool.a.as_mut().unwrap(), &x)?;
                let (hn, wn) = (h / 2, w / 2);
                let pc = GpuBufPool::ensure(&mut pool.c, c * hn * wn * 4)?;
                let pa = pool.a.as_ref().unwrap().ptr as *const f32;
                ds.forward_into(s, pa, pc, h, w, 2, 1)?;
                x = vec![0.0f32; c * hn * wn];
                d2h_f32(s, pool.c.as_ref().unwrap(), &mut x)?;
                h = hn;
                w = wn;
                skips.push((x.clone(), c, h, w));
            }
        }

        x = self.mid_r0.forward_chw(s, pool, &x, c, h, w)?;
        x = self.mid_attn.forward_chw(s, pool, &x, h, w, audio_50x384)?;
        x = self.mid_r1.forward_chw(s, pool, &x, c, h, w)?;

        for blk in &self.ups {
            for ri in 0..blk.resnets.len() {
                let (skip, sc, _, _) = skips.pop().unwrap();
                let mut cat = Vec::with_capacity(x.len() + skip.len());
                cat.extend_from_slice(&x);
                cat.extend_from_slice(&skip);
                x = blk.resnets[ri].forward_chw(s, pool, &cat, c + sc, h, w)?;
                c = blk.resnets[ri].conv2.cout;
                if ri < blk.attns.len() {
                    x = blk.attns[ri].forward_chw(s, pool, &x, h, w, audio_50x384)?;
                }
            }
            if let Some(ref up) = blk.upsample {
                GpuBufPool::ensure(&mut pool.a, x.len() * 4)?;
                h2d_f32(s, pool.a.as_mut().unwrap(), &x)?;
                let (hn, wn) = (h * 2, w * 2);
                let pb = GpuBufPool::ensure(&mut pool.b, c * hn * wn * 4)?;
                let pc = GpuBufPool::ensure(&mut pool.c, c * hn * wn * 4)?;
                let pa = pool.a.as_ref().unwrap().ptr as *const f32;
                unsafe {
                    ops_ext::rad_vae_upsample2x(s, pa, pb, c as i32, h as i32, w as i32);
                }
                up.forward_into(s, pb, pc, hn, wn, 1, 1)?;
                x = vec![0.0f32; c * hn * wn];
                d2h_f32(s, pool.c.as_ref().unwrap(), &mut x)?;
                h = hn;
                w = wn;
            }
        }

        GpuBufPool::ensure(&mut pool.a, x.len() * 4)?;
        h2d_f32(s, pool.a.as_mut().unwrap(), &x)?;
        let pb = GpuBufPool::ensure(&mut pool.b, c * h * w * 4)?;
        let pc = GpuBufPool::ensure(&mut pool.c, 4 * h * w * 4)?;
        let pa = pool.a.as_ref().unwrap().ptr as *const f32;
        self.conv_norm_out.forward_into(s, pa, pb, c, h, w, true)?;
        self.conv_out.forward_into(s, pb, pc, h, w, 1, 1)?;
        let mut out = vec![0.0f32; 4 * h * w];
        d2h_f32(s, pool.c.as_ref().unwrap(), &mut out)?;
        Ok(out)
    }
}

fn decode_wav_mono_16k(path: &Path) -> Result<(Vec<f32>, Vec<f32>, u32, usize)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        anyhow::bail!("unsupported audio file (expected WAV): {}", path.display());
    }
    let mut off = 12usize;
    let mut audio_fmt = 1u16;
    let mut channels = 1u16;
    let mut sr = 16000u32;
    let mut bps = 16u16;
    let mut pcm_bytes: &[u8] = &[];
    while off + 8 <= bytes.len() {
        let tag = &bytes[off..off + 4];
        let sz = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]) as usize;
        let data_s = off + 8;
        let data_e = (data_s + sz).min(bytes.len());
        if tag == b"fmt " && data_e >= data_s + 16 {
            audio_fmt = u16::from_le_bytes([bytes[data_s], bytes[data_s + 1]]);
            channels = u16::from_le_bytes([bytes[data_s + 2], bytes[data_s + 3]]);
            sr = u32::from_le_bytes([bytes[data_s + 4], bytes[data_s + 5], bytes[data_s + 6], bytes[data_s + 7]]);
            bps = u16::from_le_bytes([bytes[data_s + 14], bytes[data_s + 15]]);
        } else if tag == b"data" {
            pcm_bytes = &bytes[data_s..data_e];
            break;
        }
        off = data_s + ((sz + 1) & !1);
    }
    if pcm_bytes.is_empty() {
        anyhow::bail!("WAV file missing data chunk: {}", path.display());
    }
    let ch = channels.max(1) as usize;
    let mut interleaved = Vec::new();
    if audio_fmt == 3 && bps == 32 {
        for c in pcm_bytes.chunks_exact(4) {
            interleaved.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    } else if audio_fmt == 1 && bps == 16 {
        for c in pcm_bytes.chunks_exact(2) {
            interleaved.push(i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0);
        }
    } else {
        anyhow::bail!("unsupported WAV format fmt={audio_fmt} bps={bps}");
    }
    let n_frames = interleaved.len() / ch;
    let mut mono = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let mut s = 0.0f32;
        for c in 0..ch {
            s += interleaved[i * ch + c];
        }
        mono.push(s / (ch as f32));
    }
    let mono_16k = if sr == 16000 {
        mono
    } else {
        let out_n = (((mono.len() as f64) * 16000.0) / (sr as f64)).round() as usize;
        let mut res = Vec::with_capacity(out_n);
        for i in 0..out_n {
            let pos = (i as f64) * (sr as f64) / 16000.0;
            let idx = (pos.floor() as usize).min(mono.len().saturating_sub(1));
            let next = (idx + 1).min(mono.len().saturating_sub(1));
            let frac = (pos - idx as f64) as f32;
            res.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
        }
        res
    };
    Ok((mono_16k, interleaved, sr, ch))
}

fn probe_and_decode_video_rgb(path: &Path, fps_override: Option<usize>) -> Result<(Vec<Vec<u8>>, usize, usize, usize)> {
    let probe = Command::new("ffprobe")
        .args([
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "csv=p=0",
        ])
        .arg(path)
        .output()?;
    if !probe.status.success() {
        anyhow::bail!("ffprobe failed on {}", path.display());
    }
    let line = String::from_utf8_lossy(&probe.stdout);
    let parts: Vec<&str> = line.trim().split(',').collect();
    if parts.len() < 3 {
        anyhow::bail!("unexpected ffprobe output: {line}");
    }
    let width: usize = parts[0].trim().parse()?;
    let height: usize = parts[1].trim().parse()?;
    let fps_native = if let Some((num, den)) = parts[2].trim().split_once('/') {
        let n: f64 = num.parse().unwrap_or(24.0);
        let d: f64 = den.parse().unwrap_or(1.0);
        (n / d.max(1.0)).round() as usize
    } else {
        parts[2].trim().parse::<f64>().unwrap_or(24.0).round() as usize
    };
    let fps = fps_override.unwrap_or(fps_native).max(1);

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"]).arg(path);
    if fps_override.is_some() {
        cmd.args(["-vf", &format!("fps={fps}")]);
    }
    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let out = cmd.output()?;
    if !out.status.success() {
        anyhow::bail!("ffmpeg decode failed on {}", path.display());
    }
    let frame_bytes = width * height * 3;
    let n_frames = out.stdout.len() / frame_bytes;
    let mut frames = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        frames.push(out.stdout[i * frame_bytes..(i + 1) * frame_bytes].to_vec());
    }
    if frames.is_empty() {
        anyhow::bail!("decoded 0 video frames from {}", path.display());
    }
    Ok((frames, width, height, fps))
}

fn estimate_face_box(frame: &[u8], w: usize, h: usize) -> [usize; 4] {
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_w = 0.0f64;
    let x_lo = w / 6;
    let x_hi = (w * 5) / 6;
    let y_lo = h / 12;
    let y_hi = (h * 3) / 4;
    for y in y_lo..y_hi {
        for x in x_lo..x_hi {
            let idx = (y * w + x) * 3;
            let r = frame[idx] as f64;
            let g = frame[idx + 1] as f64;
            let b = frame[idx + 2] as f64;
            let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
            let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
            if (77.0..=127.0).contains(&cb) && (133.0..=173.0).contains(&cr) && r > 60.0 {
                let wt = 1.0;
                sum_x += (x as f64) * wt;
                sum_y += (y as f64) * wt;
                sum_w += wt;
            }
        }
    }
    let (cx, cy) = if sum_w > ((w * h) as f64 * 0.01) {
        ((sum_x / sum_w) as usize, (sum_y / sum_w) as usize)
    } else {
        (w / 2, (h * 42) / 100)
    };
    let side = (h.min(w) * 52 / 100).max(128).min(h.min(w));
    let half = side / 2;
    let x1 = cx.saturating_sub(half).min(w.saturating_sub(side));
    let y1 = cy.saturating_sub(half).min(h.saturating_sub(side));
    [x1, y1, (x1 + side).min(w), (y1 + side).min(h)]
}

fn crop_and_preprocess(frame: &[u8], w: usize, h: usize, bbox: [usize; 4]) -> (Vec<f32>, Vec<f32>) {
    let [x1, y1, x2, y2] = bbox;
    let cw = (x2 - x1).max(1);
    let ch = (y2 - y1).max(1);
    let mut crop = RgbImage::new(cw as u32, ch as u32);
    for y in 0..ch {
        let sy = (y1 + y).min(h - 1);
        for x in 0..cw {
            let sx = (x1 + x).min(w - 1);
            let i = (sy * w + sx) * 3;
            crop.put_pixel(x as u32, y as u32, image::Rgb([frame[i], frame[i + 1], frame[i + 2]]));
        }
    }
    let resized = image::imageops::resize(&crop, 256, 256, FilterType::Lanczos3);
    let mut ref_chw = vec![0.0f32; 3 * 256 * 256];
    let mut masked_chw = vec![0.0f32; 3 * 256 * 256];
    for y in 0..256usize {
        for x in 0..256usize {
            let px = resized.get_pixel(x as u32, y as u32);
            for ci in 0..3usize {
                let v01 = (px[ci] as f32) / 255.0;
                let norm_ref = (v01 - 0.5) * 2.0;
                let norm_mask = if y < 128 { norm_ref } else { -1.0 };
                let idx = ci * 256 * 256 + y * 256 + x;
                ref_chw[idx] = norm_ref;
                masked_chw[idx] = norm_mask;
            }
        }
    }
    (masked_chw, ref_chw)
}

fn paste_back_lower_face(frame: &mut [u8], w: usize, h: usize, bbox: [usize; 4], dec_chw: &[f32]) {
    let [x1, y1, x2, y2] = bbox;
    let cw = (x2 - x1).max(1);
    let ch = (y2 - y1).max(1);
    let mut gen = RgbImage::new(256, 256);
    for y in 0..256usize {
        for x in 0..256usize {
            let mut rgb = [0u8; 3];
            for ci in 0..3usize {
                let v = (dec_chw[ci * 256 * 256 + y * 256 + x] * 0.5 + 0.5).clamp(0.0, 1.0);
                rgb[ci] = (v * 255.0).round() as u8;
            }
            gen.put_pixel(x as u32, y as u32, image::Rgb(rgb));
        }
    }
    let scaled = image::imageops::resize(&gen, cw as u32, ch as u32, FilterType::Lanczos3);
    for y in 0..ch {
        let fy = (y as f32 + 0.5) / (ch as f32);
        if fy < 0.48 || fy > 0.98 {
            continue;
        }
        let v_top = ((fy - 0.48) / 0.10).clamp(0.0, 1.0);
        let v_bot = ((0.98 - fy) / 0.10).clamp(0.0, 1.0);
        let ey = (fy - 0.74) / 0.24;
        let sy = (y1 + y).min(h - 1);
        for x in 0..cw {
            let fx = ((x as f32 + 0.5) / (cw as f32) - 0.5) * 2.0;
            let ex = fx / 0.72;
            let r2 = ex * ex + ey * ey * 0.45;
            let ell = ((1.0 - r2) / 0.35).clamp(0.0, 1.0);
            let alpha = (v_top * v_bot * ell).clamp(0.0, 1.0);
            if alpha <= 1e-4 {
                continue;
            }
            let alpha_s = alpha * alpha * (3.0 - 2.0 * alpha);
            let sx = (x1 + x).min(w - 1);
            let px = scaled.get_pixel(x as u32, y as u32);
            let idx = (sy * w + sx) * 3;
            for ci in 0..3usize {
                let orig = frame[idx + ci] as f32;
                let pred = px[ci] as f32;
                frame[idx + ci] = (orig * (1.0 - alpha_s) + pred * alpha_s).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

pub struct MuseTalkPipeline {
    stream: HipStream,
    whisper: WhisperEncoder,
    vae: SdVae,
    unet: MuseTalkUnet,
}

unsafe impl Send for MuseTalkPipeline {}

impl Drop for MuseTalkPipeline {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                rad_hip::hipStreamSynchronize(self.stream);
            }
            self.stream = std::ptr::null_mut();
        }
    }
}

impl MuseTalkPipeline {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        extern "C" {
            fn hipStreamCreate(s: *mut HipStream) -> i32;
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe { hipStreamCreate(&mut stream) };

        let whisper_path = [
            model_dir.join("whisper_encoder.safetensors"),
            model_dir.join("whisper-tiny").join("model.safetensors"),
            model_dir.join("whisper").join("model.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| anyhow!("missing whisper_encoder.safetensors or whisper-tiny/model.safetensors in {}", model_dir.display()))?;

        let vae_path = [
            model_dir.join("vae.safetensors"),
            model_dir.join("sd-vae-ft-mse").join("diffusion_pytorch_model.safetensors"),
            model_dir.join("vae").join("diffusion_pytorch_model.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| anyhow!("missing vae.safetensors or sd-vae-ft-mse/diffusion_pytorch_model.safetensors in {}", model_dir.display()))?;

        let unet_path = [
            model_dir.join("unet.safetensors"),
            model_dir.join("musetalkV15").join("unet.safetensors"),
            model_dir.join("unet").join("diffusion_pytorch_model.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| anyhow!("missing unet.safetensors in {}", model_dir.display()))?;

        let whisper = WhisperEncoder::load(&whisper_path)?;
        let vae = SdVae::load(&vae_path)?;
        let unet = MuseTalkUnet::load(&unet_path)?;
        eprintln!(
            "rad-video MuseTalk 1.5 loaded in {:.2}s (native GPU across Metal/CUDA/ROCm)",
            t0.elapsed().as_secs_f64()
        );
        Ok(Self { stream, whisper, vae, unet })
    }

    pub fn lipsync(&self, req: &MuseTalkRequest<'_>) -> Result<MuseTalkResult> {
        let t0 = Instant::now();
        let (mut frames, width, height, fps) = probe_and_decode_video_rgb(req.video_path, req.fps_override)?;
        let (audio_16k, orig_pcm, orig_sr, orig_ch) = decode_wav_mono_16k(req.audio_path)?;
        let n_frames = frames.len();
        let mut pool = GpuBufPool::new();
        let audio_chunks = self.whisper.extract_frame_chunks(self.stream, &mut pool, &audio_16k, fps, n_frames)?;

        let fixed_box = req.face_box;
        let auto_box = if fixed_box.is_none() {
            let b = estimate_face_box(&frames[0], width, height);
            eprintln!("musetalk auto face_box={:?} ({}x{} @ {}fps, {} frames)", b, width, height, fps, n_frames);
            b
        } else {
            fixed_box.unwrap()
        };

        for fi in 0..n_frames {
            let (masked_chw, ref_chw) = crop_and_preprocess(&frames[fi], width, height, auto_box);
            let m_lat = self.vae.encode_256(self.stream, &mut pool, &masked_chw)?;
            let r_lat = self.vae.encode_256(self.stream, &mut pool, &ref_chw)?;
            let mut in_lat = Vec::with_capacity(m_lat.len() + r_lat.len());
            in_lat.extend_from_slice(&m_lat);
            in_lat.extend_from_slice(&r_lat);
            let pred_lat = self.unet.forward_single(self.stream, &mut pool, &in_lat, &audio_chunks[fi])?;
            let dec_chw = self.vae.decode_32(self.stream, &mut pool, &pred_lat)?;
            paste_back_lower_face(&mut frames[fi], width, height, auto_box, &dec_chw);
        }

        let (bytes, format) = encode_video_with_audio(
            &frames,
            width,
            height,
            fps,
            req.format,
            Some((&orig_pcm, orig_sr, orig_ch)),
        )?;
        let elapsed_secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "musetalk lip-sync done: {} frames ({}x{} @ {}fps) in {:.2}s ({:.1} fps)",
            n_frames,
            width,
            height,
            fps,
            elapsed_secs,
            n_frames as f64 / elapsed_secs.max(1e-6)
        );
        Ok(MuseTalkResult {
            bytes,
            format,
            width,
            height,
            num_frames: n_frames,
            fps,
            elapsed_secs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_mel_and_face_blend_smoke() {
        let filters = build_whisper_mel_filters();
        assert_eq!(filters.len(), 80 * 201);
        let sine: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();
        let mel = whisper_log_mel(&sine, &filters);
        assert_eq!(mel.len(), 3000 * 80);
        assert!(mel.iter().all(|v| v.is_finite()));
        let mut frame = vec![128u8; 64 * 64 * 3];
        let dec = vec![0.5f32; 3 * 256 * 256];
        paste_back_lower_face(&mut frame, 64, 64, [8, 8, 56, 56], &dec);
        assert_eq!(frame[0], 128);
        assert!(frame[(40 * 64 + 32) * 3] > 128);
        assert_eq!(frame[(10 * 64 + 32) * 3], 128);
    }

    #[test]
    fn ohwi_to_oihw_3x3x3_regression() {
        let mut ohwi = vec![0.0f32; 2 * 3 * 3 * 3];
        for o in 0..2 {
            for y in 0..3 {
                for x in 0..3 {
                    for ci in 0..3 {
                        ohwi[((o * 3 + y) * 3 + x) * 3 + ci] = (o * 1000 + ci * 100 + y * 10 + x) as f32;
                    }
                }
            }
        }
        let oihw = transpose_ohwi_to_oihw(&ohwi, 2, 3, 3, 3);
        for o in 0..2 {
            for ci in 0..3 {
                for y in 0..3 {
                    for x in 0..3 {
                        let v = oihw[((o * 3 + ci) * 3 + y) * 3 + x];
                        assert_eq!(v, (o * 1000 + ci * 100 + y * 10 + x) as f32);
                    }
                }
            }
        }
    }
}
