use anyhow::{anyhow, Result};
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;

pub const H3_AUDIO_SAMPLE_RATE: u32 = 32000;
pub const H3_AUDIO_HOP_LENGTH: usize = 800;
pub const H3_AUDIO_LATENT_CHANNELS: usize = 32;

pub const H3_AUDIO_LATENTS_MEAN: [f32; 32] = [
    -0.020211687, 0.38764665, -0.0439828, -0.28591514, 0.08179686, -0.3578264, 0.04062381, -0.015525345,
    -0.22336248, 0.18210068, 0.29417788, -0.079011676, -0.056815073, -0.36990282, -0.31616316, 0.5905951,
    -0.052139568, 0.01367316, -0.036916478, 0.09732661, -0.33946624, -0.30685678, -0.24504599, -0.034698524,
    0.028680322, -0.2121778, -0.16782631, 0.32212878, -0.122305585, 0.4356605, -0.05025992, 0.39792582,
];

pub const H3_AUDIO_LATENTS_STD: [f32; 32] = [
    1.6895524, 2.7626374, 1.7945344, 1.6801682, 1.6390226, 2.7788298, 1.765909, 1.6199758,
    2.6336527, 1.8539357, 2.5056498, 1.8110192, 1.9579657, 1.6685498, 1.4922469, 3.2986703,
    1.9491805, 1.8720003, 1.833408, 1.648807, 1.6176958, 1.9131449, 1.5695245, 1.694366,
    1.831842, 1.5540637, 1.934493, 1.5991982, 1.718046, 1.630722, 1.8661226, 1.5613768,
];

fn n_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get().min(12)).unwrap_or(4)
}

fn load_conv_weight(src: &WeightSource, prefix: &str, c_out: usize) -> Result<Vec<f32>> {
    let wn = format!("{prefix}.weight");
    if src.has_tensor(&wn) {
        return src.load_f32(&wn);
    }
    let g = src.load_f32(&format!("{prefix}.weight_g"))?;
    let v = src.load_f32(&format!("{prefix}.weight_v"))?;
    let stride = v.len() / c_out.max(1);
    let mut out = vec![0.0f32; v.len()];
    for o in 0..c_out {
        let mut sq = 0.0f64;
        for i in 0..stride {
            let x = v[o * stride + i] as f64;
            sq += x * x;
        }
        let inv = if sq > 0.0 { g[o] as f64 / sq.sqrt() } else { 0.0 };
        for i in 0..stride {
            out[o * stride + i] = (v[o * stride + i] as f64 * inv) as f32;
        }
    }
    Ok(out)
}

fn upload_f32_buf(s: HipStream, v: &[f32]) -> Result<DevBuf> {
    let mut b = dev_alloc((v.len() * 4).max(4))?;
    if !v.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        dev_copy_from(&mut b, raw, Some(s))?;
    }
    Ok(b)
}

struct GemmScratch {
    d_x: DevBuf,
    x_cap: usize,
    d_y: DevBuf,
    y_cap: usize,
}

impl GemmScratch {
    fn new() -> Result<Self> {
        Ok(Self {
            d_x: dev_alloc(1024)?,
            x_cap: 256,
            d_y: dev_alloc(1024)?,
            y_cap: 256,
        })
    }

    fn gemm(&mut self, s: HipStream, d_w: &DevBuf, x: &[f32], n: usize, k: usize, b: usize) -> Result<Vec<f32>> {
        let max_rows = (64 * 1024 * 1024 / (k.max(1) * 4)).max(1).min(b.max(1));
        let mut out = vec![0.0f32; b * n];
        let mut r0 = 0usize;
        while r0 < b {
            let rc = (b - r0).min(max_rows);
            let need_x = rc * k;
            if need_x > self.x_cap {
                self.d_x = dev_alloc(need_x * 4)?;
                self.x_cap = need_x;
            }
            let need_y = rc * n;
            if need_y > self.y_cap {
                self.d_y = dev_alloc(need_y * 4)?;
                self.y_cap = need_y;
            }
            let x_slice = &x[r0 * k..(r0 + rc) * k];
            let x_raw = unsafe { std::slice::from_raw_parts(x_slice.as_ptr() as *const u8, need_x * 4) };
            dev_copy_from(&mut self.d_x, x_raw, Some(s))?;
            let status = unsafe {
                ops::rad_gemm_f32(
                    s,
                    d_w.ptr as *const f32,
                    self.d_x.ptr as *const f32,
                    self.d_y.ptr as *mut f32,
                    n as i32,
                    k as i32,
                    rc as i32,
                )
            };
            if status != 0 {
                return Err(anyhow!("H3AudioVae rad_gemm_f32 failed rc={status}"));
            }
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let y_slice = &mut out[r0 * n..(r0 + rc) * n];
            let y_raw = unsafe { std::slice::from_raw_parts_mut(y_slice.as_mut_ptr() as *mut u8, need_y * 4) };
            dev_copy_to_host(&self.d_y, y_raw)?;
            r0 += rc;
        }
        Ok(out)
    }
}

struct Conv1dGpu {
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
    d_w: DevBuf,
    bias: Vec<f32>,
}

impl Conv1dGpu {
    fn load(
        src: &WeightSource,
        s: HipStream,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        k: usize,
        stride: usize,
        dilation: usize,
        pad: usize,
    ) -> Result<Self> {
        let w = load_conv_weight(src, prefix, c_out)?;
        let bn = format!("{prefix}.bias");
        let bias = if src.has_tensor(&bn) { src.load_f32(&bn)? } else { vec![0.0f32; c_out] };
        let mut w_nk = vec![0.0f32; c_out * k * c_in];
        for o in 0..c_out {
            for ki in 0..k {
                for ci in 0..c_in {
                    w_nk[o * (k * c_in) + ki * c_in + ci] = w[(o * c_in + ci) * k + ki];
                }
            }
        }
        let d_w = upload_f32_buf(s, &w_nk)?;
        Ok(Self { c_in, c_out, k, stride, dilation, pad, d_w, bias })
    }

    fn forward_tc(&self, x_tc: &[f32], t_in: usize, s: HipStream, sc: &mut GemmScratch) -> Result<(Vec<f32>, usize)> {
        let eff_k = (self.k - 1) * self.dilation + 1;
        let t_out = (t_in + 2 * self.pad - eff_k) / self.stride + 1;
        let mut y = if self.k == 1 && self.stride == 1 && self.pad == 0 {
            sc.gemm(s, &self.d_w, x_tc, self.c_out, self.c_in, t_out)?
        } else {
            let k_col = self.k * self.c_in;
            let mut col = vec![0.0f32; t_out * k_col];
            let nt = n_threads();
            let c_in = self.c_in;
            let k = self.k;
            let st = self.stride;
            let dil = self.dilation;
            let pad = self.pad as isize;
            if nt <= 1 || t_out * k_col < 65536 {
                for t in 0..t_out {
                    let base_t = (t * st) as isize - pad;
                    for ki in 0..k {
                        let ti = base_t + (ki * dil) as isize;
                        if ti >= 0 && (ti as usize) < t_in {
                            let ti = ti as usize;
                            col[t * k_col + ki * c_in..t * k_col + (ki + 1) * c_in]
                                .copy_from_slice(&x_tc[ti * c_in..(ti + 1) * c_in]);
                        }
                    }
                }
            } else {
                let rows_per = (t_out + nt - 1) / nt;
                std::thread::scope(|scp| {
                    for (bi, chunk) in col.chunks_mut(rows_per * k_col).enumerate() {
                        let t0 = bi * rows_per;
                        scp.spawn(move || {
                            let nr = chunk.len() / k_col;
                            for r in 0..nr {
                                let base_t = ((t0 + r) * st) as isize - pad;
                                for ki in 0..k {
                                    let ti = base_t + (ki * dil) as isize;
                                    if ti >= 0 && (ti as usize) < t_in {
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
            sc.gemm(s, &self.d_w, &col, self.c_out, k_col, t_out)?
        };
        let co = self.c_out;
        let bias = &self.bias;
        for t in 0..t_out {
            let row = &mut y[t * co..(t + 1) * co];
            for o in 0..co {
                row[o] += bias[o];
            }
        }
        Ok((y, t_out))
    }
}

struct ConvT1dGpu {
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    d_w: DevBuf,
    bias: Vec<f32>,
}

impl ConvT1dGpu {
    fn load(src: &WeightSource, s: HipStream, prefix: &str, c_in: usize, c_out: usize, k: usize, stride: usize) -> Result<Self> {
        let w = load_conv_weight(src, prefix, c_in)?;
        let bn = format!("{prefix}.bias");
        let bias = if src.has_tensor(&bn) { src.load_f32(&bn)? } else { vec![0.0f32; c_out] };
        let n_out = k * c_out;
        let mut w_nk = vec![0.0f32; n_out * c_in];
        for ci in 0..c_in {
            for co in 0..c_out {
                for ki in 0..k {
                    let row = ki * c_out + co;
                    w_nk[row * c_in + ci] = w[(ci * c_out + co) * k + ki];
                }
            }
        }
        let d_w = upload_f32_buf(s, &w_nk)?;
        let pad = (k - stride) / 2;
        Ok(Self { c_in, c_out, k, stride, pad, d_w, bias })
    }

    fn forward_tc(&self, x_tc: &[f32], t_in: usize, s: HipStream, sc: &mut GemmScratch) -> Result<(Vec<f32>, usize)> {
        let t_out = (t_in - 1) * self.stride + self.k - 2 * self.pad;
        let patches = sc.gemm(s, &self.d_w, x_tc, self.k * self.c_out, self.c_in, t_in)?;
        let co = self.c_out;
        let mut y = vec![0.0f32; t_out * co];
        for t in 0..t_out {
            y[t * co..(t + 1) * co].copy_from_slice(&self.bias);
        }
        let p_stride = self.k * co;
        for ti in 0..t_in {
            let p_row = &patches[ti * p_stride..(ti + 1) * p_stride];
            for ki in 0..self.k {
                let to = (ti * self.stride + ki) as isize - self.pad as isize;
                if to >= 0 && (to as usize) < t_out {
                    let dst = &mut y[(to as usize) * co..(to as usize + 1) * co];
                    let src_k = &p_row[ki * co..(ki + 1) * co];
                    for c in 0..co {
                        dst[c] += src_k[c];
                    }
                }
            }
        }
        Ok((y, t_out))
    }
}

fn apply_snake1d_tc(x: &mut [f32], t_len: usize, alpha: &[f32]) {
    let c = alpha.len();
    let nt = n_threads();
    if nt <= 1 || t_len * c < 65536 {
        for t in 0..t_len {
            let row = &mut x[t * c..(t + 1) * c];
            for ch in 0..c {
                let a = alpha[ch];
                let s = (a * row[ch]).sin();
                row[ch] += (s * s) / (a + 1e-9);
            }
        }
    } else {
        let rows_per = (t_len + nt - 1) / nt;
        std::thread::scope(|scp| {
            for chunk in x.chunks_mut(rows_per * c) {
                scp.spawn(move || {
                    for row in chunk.chunks_exact_mut(c) {
                        for ch in 0..c {
                            let a = alpha[ch];
                            let s = (a * row[ch]).sin();
                            row[ch] += (s * s) / (a + 1e-9);
                        }
                    }
                });
            }
        });
    }
}

struct Act1dSnakeBeta {
    alpha: Vec<f32>,
    beta: Vec<f32>,
    up_filter: Vec<f32>,
    down_filter: Vec<f32>,
}

impl Act1dSnakeBeta {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let alpha = src.load_f32(&format!("{prefix}.act.alpha"))?;
        let beta = src.load_f32(&format!("{prefix}.act.beta"))?;
        let up_filter = src.load_f32(&format!("{prefix}.upsample.filter"))?;
        let down_filter = src.load_f32(&format!("{prefix}.downsample.lowpass.filter"))?;
        Ok(Self { alpha, beta, up_filter, down_filter })
    }

    fn forward_tc(&self, x_tc: &[f32], t_len: usize) -> Vec<f32> {
        let c = self.alpha.len();
        let ratio = 2usize;
        let k_up = self.up_filter.len();
        let pad_up = k_up / ratio - 1;
        let pad_left_up = pad_up * ratio + (k_up - ratio) / 2;
        let pad_right_up = pad_up * ratio + (k_up - ratio + 1) / 2;
        let k_dn = self.down_filter.len();
        let pad_left_dn = (k_dn - 1) / 2;
        let pad_right_dn = k_dn - 1 - pad_left_dn;
        let mut x_ct = vec![0.0f32; c * t_len];
        for t in 0..t_len {
            let row = &x_tc[t * c..(t + 1) * c];
            for ch in 0..c {
                x_ct[ch * t_len + t] = row[ch];
            }
        }
        let mut out_ct = vec![0.0f32; c * t_len];
        let alpha = &self.alpha;
        let beta = &self.beta;
        let up_f = &self.up_filter;
        let dn_f = &self.down_filter;
        let nt = n_threads();
        let ch_per = (c + nt - 1) / nt;
        std::thread::scope(|scp| {
            for (bi, out_chunk) in out_ct.chunks_mut(ch_per * t_len).enumerate() {
                let c0 = bi * ch_per;
                let x_ct_ref = &x_ct;
                scp.spawn(move || {
                    let nc = out_chunk.len() / t_len;
                    let t_pad_in = t_len + 2 * pad_up;
                    let t_up_full = (t_pad_in - 1) * ratio + k_up;
                    let t_up = t_up_full - pad_left_up - pad_right_up;
                    let mut xp = vec![0.0f32; t_pad_in];
                    let mut up_buf = vec![0.0f32; t_up_full];
                    let mut dn_in = vec![0.0f32; t_up + pad_left_dn + pad_right_dn];
                    for lc in 0..nc {
                        let ch = c0 + lc;
                        let src_c = &x_ct_ref[ch * t_len..(ch + 1) * t_len];
                        for i in 0..pad_up {
                            xp[i] = src_c[0];
                        }
                        xp[pad_up..pad_up + t_len].copy_from_slice(src_c);
                        for i in 0..pad_up {
                            xp[pad_up + t_len + i] = src_c[t_len - 1];
                        }
                        up_buf.fill(0.0);
                        for ti in 0..t_pad_in {
                            let v = xp[ti] * (ratio as f32);
                            let base = ti * ratio;
                            for ki in 0..k_up {
                                up_buf[base + ki] += v * up_f[ki];
                            }
                        }
                        let a = alpha[ch].exp();
                        let inv_b = 1.0 / (beta[ch].exp() + 1e-9);
                        let cropped = &up_buf[pad_left_up..pad_left_up + t_up];
                        for i in 0..pad_left_dn {
                            let v = cropped[0];
                            let s = (a * v).sin();
                            dn_in[i] = v + s * s * inv_b;
                        }
                        for i in 0..t_up {
                            let v = cropped[i];
                            let s = (a * v).sin();
                            dn_in[pad_left_dn + i] = v + s * s * inv_b;
                        }
                        for i in 0..pad_right_dn {
                            let v = cropped[t_up - 1];
                            let s = (a * v).sin();
                            dn_in[pad_left_dn + t_up + i] = v + s * s * inv_b;
                        }
                        let dst_c = &mut out_chunk[lc * t_len..(lc + 1) * t_len];
                        for t in 0..t_len {
                            let base = t * ratio;
                            let mut acc = 0.0f32;
                            for ki in 0..k_dn {
                                acc += dn_in[base + ki] * dn_f[ki];
                            }
                            dst_c[t] = acc;
                        }
                    }
                });
            }
        });
        let mut out_tc = vec![0.0f32; t_len * c];
        for t in 0..t_len {
            let row = &mut out_tc[t * c..(t + 1) * c];
            for ch in 0..c {
                row[ch] = out_ct[ch * t_len + t];
            }
        }
        out_tc
    }
}

struct EncResUnit {
    a1: Vec<f32>,
    c1: Conv1dGpu,
    a2: Vec<f32>,
    c2: Conv1dGpu,
}

struct EncBlock {
    res: [EncResUnit; 3],
    a_down: Vec<f32>,
    down: Conv1dGpu,
}

struct PreBlock {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    norm3_w: Vec<f32>,
    norm3_b: Vec<f32>,
    qkv_w: DevBuf,
    q_bias: Vec<f32>,
    v_bias: Vec<f32>,
    attn_proj_w: Vec<f32>,
    attn_proj_b: Vec<f32>,
    skip_proj_w: DevBuf,
    skip_proj_b: Vec<f32>,
    mlp_norm_w: Vec<f32>,
    mlp_norm_b: Vec<f32>,
    mlp_w0: Vec<f32>,
    mlp_b0: Vec<f32>,
    mlp_w1: Vec<f32>,
    mlp_b1: Vec<f32>,
    mlp_w2: Vec<f32>,
    mlp_b2: Vec<f32>,
}

struct DecAmpBlock {
    convs1: [Conv1dGpu; 3],
    convs2: [Conv1dGpu; 3],
    acts: [Act1dSnakeBeta; 6],
}

pub struct H3AudioVae {
    stream: HipStream,
    enc_in: Conv1dGpu,
    enc_blocks: Vec<EncBlock>,
    enc_a_out: Vec<f32>,
    enc_out: Conv1dGpu,
    pre_block: PreBlock,
    mean_proj: Conv1dGpu,
    dec_in_proj: Option<Conv1dGpu>,
    dec_conv_pre: Option<Conv1dGpu>,
    dec_ups: Vec<ConvT1dGpu>,
    dec_resblocks: Vec<DecAmpBlock>,
    dec_act_post: Option<Act1dSnakeBeta>,
    dec_conv_post: Option<Conv1dGpu>,
}

unsafe impl Send for H3AudioVae {}

fn layer_norm_rows(x: &[f32], w: &[f32], b: &[f32], t_len: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        let xr = &x[t * d..(t + 1) * d];
        let mut mean = 0.0f64;
        for &v in xr {
            mean += v as f64;
        }
        mean /= d as f64;
        let mut var = 0.0f64;
        for &v in xr {
            let dv = v as f64 - mean;
            var += dv * dv;
        }
        let inv = (1.0 / (var / d as f64 + 1e-5).sqrt()) as f32;
        let yr = &mut out[t * d..(t + 1) * d];
        for i in 0..d {
            yr[i] = (xr[i] - mean as f32) * inv * w[i] + b[i];
        }
    }
    out
}

fn linear_cpu(x: &[f32], w: &[f32], b: &[f32], t_len: usize, n_in: usize, n_out: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; t_len * n_out];
    for t in 0..t_len {
        let xr = &x[t * n_in..(t + 1) * n_in];
        let yr = &mut y[t * n_out..(t + 1) * n_out];
        for o in 0..n_out {
            let wr = &w[o * n_in..(o + 1) * n_in];
            let mut acc = b[o];
            for i in 0..n_in {
                acc += xr[i] * wr[i];
            }
            yr[o] = acc;
        }
    }
    y
}

fn gelu_tanh(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

impl H3AudioVae {
    pub fn load(path: &Path, load_decoder: bool) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("H3AudioVae hipStreamCreate failed rc={rc}"));
            }
        }
        let enc_in = Conv1dGpu::load(&src, stream, "encoder.block.0", 1, 64, 7, 1, 1, 3)?;
        let enc_rates = [2usize, 4, 4, 5, 5];
        let mut enc_blocks = Vec::with_capacity(5);
        let mut c_cur = 64usize;
        for (si, &st) in enc_rates.iter().enumerate() {
            let bp = format!("encoder.block.{}", si + 1);
            let dils = [1usize, 3, 9];
            let mut res_v = Vec::with_capacity(3);
            for (ui, &dil) in dils.iter().enumerate() {
                let up = format!("{bp}.block.{ui}");
                res_v.push(EncResUnit {
                    a1: src.load_f32(&format!("{up}.block.0.alpha"))?,
                    c1: Conv1dGpu::load(&src, stream, &format!("{up}.block.1"), c_cur, c_cur, 7, 1, dil, 3 * dil)?,
                    a2: src.load_f32(&format!("{up}.block.2.alpha"))?,
                    c2: Conv1dGpu::load(&src, stream, &format!("{up}.block.3"), c_cur, c_cur, 1, 1, 1, 0)?,
                });
            }
            let res: [EncResUnit; 3] = res_v.try_into().map_err(|_| anyhow!("res unit count"))?;
            let a_down = src.load_f32(&format!("{bp}.block.3.alpha"))?;
            let c_next = c_cur * 2;
            let down = Conv1dGpu::load(
                &src, stream, &format!("{bp}.block.4"),
                c_cur, c_next, 2 * st, st, 1, (st + 1) / 2,
            )?;
            enc_blocks.push(EncBlock { res, a_down, down });
            c_cur = c_next;
        }
        let enc_a_out = src.load_f32("encoder.block.6.alpha")?;
        let enc_out = Conv1dGpu::load(&src, stream, "encoder.block.7", 2048, 2048, 3, 1, 1, 1)?;
        let pre_block = PreBlock {
            norm1_w: src.load_f32("pre_block.norm1.weight")?,
            norm1_b: src.load_f32("pre_block.norm1.bias")?,
            norm2_w: src.load_f32("pre_block.norm2.weight")?,
            norm2_b: src.load_f32("pre_block.norm2.bias")?,
            norm3_w: src.load_f32("pre_block.norm3.weight")?,
            norm3_b: src.load_f32("pre_block.norm3.bias")?,
            qkv_w: upload_f32_buf(stream, &src.load_f32("pre_block.attn.qkv.weight")?)?,
            q_bias: src.load_f32("pre_block.attn.q_bias")?,
            v_bias: src.load_f32("pre_block.attn.v_bias")?,
            attn_proj_w: src.load_f32("pre_block.attn.proj.weight")?,
            attn_proj_b: src.load_f32("pre_block.attn.proj.bias")?,
            skip_proj_w: upload_f32_buf(stream, &src.load_f32("pre_block.proj.weight")?)?,
            skip_proj_b: src.load_f32("pre_block.proj.bias")?,
            mlp_norm_w: src.load_f32("pre_block.mlp.norm.weight")?,
            mlp_norm_b: src.load_f32("pre_block.mlp.norm.bias")?,
            mlp_w0: src.load_f32("pre_block.mlp.w0.weight")?,
            mlp_b0: src.load_f32("pre_block.mlp.w0.bias")?,
            mlp_w1: src.load_f32("pre_block.mlp.w1.weight")?,
            mlp_b1: src.load_f32("pre_block.mlp.w1.bias")?,
            mlp_w2: src.load_f32("pre_block.mlp.w2.weight")?,
            mlp_b2: src.load_f32("pre_block.mlp.w2.bias")?,
        };
        let mean_proj = Conv1dGpu::load(&src, stream, "mean_proj", 32, 32, 1, 1, 1, 0)?;

        let mut dec_in_proj = None;
        let mut dec_conv_pre = None;
        let mut dec_ups = Vec::new();
        let mut dec_resblocks = Vec::new();
        let mut dec_act_post = None;
        let mut dec_conv_post = None;
        if load_decoder && src.has_tensor("dec_in_proj.weight") {
            dec_in_proj = Some(Conv1dGpu::load(&src, stream, "dec_in_proj", 32, 2048, 1, 1, 1, 0)?);
            dec_conv_pre = Some(Conv1dGpu::load(&src, stream, "decoder.conv_pre", 2048, 1024, 7, 1, 1, 3)?);
            let d_rates = [5usize, 5, 2, 2, 2, 2, 2];
            let d_ks = [9usize, 9, 4, 4, 4, 4, 4];
            let r_ks = [3usize, 7, 11];
            let r_dils = [1usize, 3, 5];
            let mut dc = 1024usize;
            for (i, (&dr, &dk)) in d_rates.iter().zip(d_ks.iter()).enumerate() {
                let nc = dc / 2;
                dec_ups.push(ConvT1dGpu::load(&src, stream, &format!("decoder.ups.{i}.0"), dc, nc, dk, dr)?);
                for (j, &rk) in r_ks.iter().enumerate() {
                    let rb_idx = i * 3 + j;
                    let rp = format!("decoder.resblocks.{rb_idx}");
                    let mut c1v = Vec::with_capacity(3);
                    let mut c2v = Vec::with_capacity(3);
                    let mut av = Vec::with_capacity(6);
                    for (di, &dil) in r_dils.iter().enumerate() {
                        c1v.push(Conv1dGpu::load(&src, stream, &format!("{rp}.convs1.{di}"), nc, nc, rk, 1, dil, (rk * dil - dil) / 2)?);
                        c2v.push(Conv1dGpu::load(&src, stream, &format!("{rp}.convs2.{di}"), nc, nc, rk, 1, 1, (rk - 1) / 2)?);
                    }
                    for ai in 0..6 {
                        av.push(Act1dSnakeBeta::load(&src, &format!("{rp}.activations.{ai}"))?);
                    }
                    dec_resblocks.push(DecAmpBlock {
                        convs1: c1v.try_into().map_err(|_| anyhow!("c1 count"))?,
                        convs2: c2v.try_into().map_err(|_| anyhow!("c2 count"))?,
                        acts: av.try_into().map_err(|_| anyhow!("act count"))?,
                    });
                }
                dc = nc;
            }
            dec_act_post = Some(Act1dSnakeBeta::load(&src, "decoder.activation_post")?);
            dec_conv_post = Some(Conv1dGpu::load(&src, stream, "decoder.conv_post", 8, 1, 7, 1, 1, 3)?);
        }
        Ok(Self {
            stream,
            enc_in,
            enc_blocks,
            enc_a_out,
            enc_out,
            pre_block,
            mean_proj,
            dec_in_proj,
            dec_conv_pre,
            dec_ups,
            dec_resblocks,
            dec_act_post,
            dec_conv_post,
        })
    }

    fn encode_mono_32k(&self, mono: &[f32], sc: &mut GemmScratch) -> Result<(Vec<f32>, usize)> {
        let s = self.stream;
        let pad_len = ((mono.len() + H3_AUDIO_HOP_LENGTH - 1) / H3_AUDIO_HOP_LENGTH).max(1) * H3_AUDIO_HOP_LENGTH;
        let mut x = vec![0.0f32; pad_len];
        x[..mono.len()].copy_from_slice(mono);
        let (mut cur, mut t_len) = self.enc_in.forward_tc(&x, pad_len, s, sc)?;
        for blk in &self.enc_blocks {
            for ru in &blk.res {
                let mut h = cur.clone();
                apply_snake1d_tc(&mut h, t_len, &ru.a1);
                let (mut h1, t1) = ru.c1.forward_tc(&h, t_len, s, sc)?;
                apply_snake1d_tc(&mut h1, t1, &ru.a2);
                let (h2, _) = ru.c2.forward_tc(&h1, t1, s, sc)?;
                for (dst, &src_v) in cur.iter_mut().zip(h2.iter()) {
                    *dst += src_v;
                }
            }
            apply_snake1d_tc(&mut cur, t_len, &blk.a_down);
            let (next, t_next) = blk.down.forward_tc(&cur, t_len, s, sc)?;
            cur = next;
            t_len = t_next;
        }
        apply_snake1d_tc(&mut cur, t_len, &self.enc_a_out);
        let (cur, t_len) = self.enc_out.forward_tc(&cur, t_len, s, sc)?;

        let pb = &self.pre_block;
        let n3 = layer_norm_rows(&cur, &pb.norm3_w, &pb.norm3_b, t_len, 2048);
        let mut skip = sc.gemm(s, &pb.skip_proj_w, &n3, 32, 2048, t_len)?;
        for t in 0..t_len {
            for c in 0..32 {
                skip[t * 32 + c] += pb.skip_proj_b[c];
            }
        }
        let n1 = layer_norm_rows(&cur, &pb.norm1_w, &pb.norm1_b, t_len, 2048);
        let mut qkv = sc.gemm(s, &pb.qkv_w, &n1, 6144, 2048, t_len)?;
        for t in 0..t_len {
            let row = &mut qkv[t * 6144..(t + 1) * 6144];
            for i in 0..2048 {
                row[i] += pb.q_bias[i];
                row[4096 + i] += pb.v_bias[i];
            }
        }
        let n_heads = 8usize;
        let hd = 256usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut pooled = vec![0.0f32; t_len * 32];
        for ti in 0..t_len {
            let mut mean_hd = [0.0f32; 256];
            for hi in 0..n_heads {
                let q_off = ti * 6144 + hi * hd;
                let mut scores = vec![0.0f32; ti + 1];
                let mut mx = f32::NEG_INFINITY;
                for tj in 0..=ti {
                    let k_off = tj * 6144 + 2048 + hi * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qkv[q_off + d] * qkv[k_off + d];
                    }
                    let sv = dot * scale;
                    scores[tj] = sv;
                    if sv > mx {
                        mx = sv;
                    }
                }
                let mut sum_e = 0.0f32;
                for v in &mut scores {
                    *v = (*v - mx).exp();
                    sum_e += *v;
                }
                let inv_e = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for tj in 0..=ti {
                    let w = scores[tj] * inv_e;
                    let v_off = tj * 6144 + 4096 + hi * hd;
                    for d in 0..hd {
                        mean_hd[d] += w * qkv[v_off + d];
                    }
                }
            }
            for o in 0..32 {
                let mut acc = 0.0f32;
                for j in 0..8 {
                    acc += mean_hd[o * 8 + j];
                }
                pooled[ti * 32 + o] = acc / (8.0 * n_heads as f32);
            }
        }
        let attn_out = linear_cpu(&pooled, &pb.attn_proj_w, &pb.attn_proj_b, t_len, 32, 32);
        let mut h = vec![0.0f32; t_len * 32];
        for i in 0..h.len() {
            h[i] = skip[i] + attn_out[i];
        }
        let n2 = layer_norm_rows(&h, &pb.norm2_w, &pb.norm2_b, t_len, 32);
        let mn = layer_norm_rows(&n2, &pb.mlp_norm_w, &pb.mlp_norm_b, t_len, 32);
        let m0 = linear_cpu(&mn, &pb.mlp_w0, &pb.mlp_b0, t_len, 32, 64);
        let m1 = linear_cpu(&mn, &pb.mlp_w1, &pb.mlp_b1, t_len, 32, 64);
        let mut mg = vec![0.0f32; t_len * 64];
        for i in 0..mg.len() {
            mg[i] = gelu_tanh(m0[i]) * m1[i];
        }
        let mo = linear_cpu(&mg, &pb.mlp_w2, &pb.mlp_b2, t_len, 64, 32);
        for i in 0..h.len() {
            h[i] += mo[i];
        }
        let (mut mean_tc, t_out) = self.mean_proj.forward_tc(&h, t_len, s, sc)?;
        for t in 0..t_out {
            let row = &mut mean_tc[t * 32..(t + 1) * 32];
            for c in 0..32 {
                row[c] = (row[c] - H3_AUDIO_LATENTS_MEAN[c]) / H3_AUDIO_LATENTS_STD[c];
            }
        }
        Ok((mean_tc, t_out))
    }

    pub fn encode_wav_stereo_bytes(&self, wav_bytes: &[u8], max_latents: Option<usize>) -> Result<(Vec<f32>, usize)> {
        let (left_sr, right_sr, sr) = decode_wav_stereo_f32(wav_bytes)?;
        let mut left = resample_mono_linear(&left_sr, sr, H3_AUDIO_SAMPLE_RATE);
        let mut right = resample_mono_linear(&right_sr, sr, H3_AUDIO_SAMPLE_RATE);
        if let Some(ml) = max_latents {
            let max_s = ml * H3_AUDIO_HOP_LENGTH;
            if left.len() > max_s {
                left.truncate(max_s);
            }
            if right.len() > max_s {
                right.truncate(max_s);
            }
        }
        let mut sc = GemmScratch::new()?;
        let (mut lat_l, t_l) = self.encode_mono_32k(&left, &mut sc)?;
        let (mut lat_r, t_r) = self.encode_mono_32k(&right, &mut sc)?;
        let mut t_out = t_l.min(t_r);
        if let Some(ml) = max_latents {
            t_out = t_out.min(ml);
        }
        lat_l.truncate(t_out * 32);
        lat_r.truncate(t_out * 32);
        let mut packed = Vec::with_capacity(2 * t_out * 32);
        packed.extend_from_slice(&lat_l);
        packed.extend_from_slice(&lat_r);
        Ok((packed, t_out))
    }

    fn decode_mono_32k(&self, norm_tc: &[f32], t_len: usize, sc: &mut GemmScratch) -> Result<Vec<f32>> {
        let dec_in = self.dec_in_proj.as_ref().ok_or_else(|| anyhow!("H3AudioVae decoder not loaded"))?;
        let conv_pre = self.dec_conv_pre.as_ref().ok_or_else(|| anyhow!("H3AudioVae conv_pre not loaded"))?;
        let act_post = self.dec_act_post.as_ref().ok_or_else(|| anyhow!("H3AudioVae act_post not loaded"))?;
        let conv_post = self.dec_conv_post.as_ref().ok_or_else(|| anyhow!("H3AudioVae conv_post not loaded"))?;
        let s = self.stream;
        let mut denorm = vec![0.0f32; t_len * 32];
        for t in 0..t_len {
            for c in 0..32 {
                denorm[t * 32 + c] = norm_tc[t * 32 + c] * H3_AUDIO_LATENTS_STD[c] + H3_AUDIO_LATENTS_MEAN[c];
            }
        }
        let (h0, t0) = dec_in.forward_tc(&denorm, t_len, s, sc)?;
        let (mut cur, mut tc) = conv_pre.forward_tc(&h0, t0, s, sc)?;
        for (i, up) in self.dec_ups.iter().enumerate() {
            let (u, tu) = up.forward_tc(&cur, tc, s, sc)?;
            let mut sum_rb = vec![0.0f32; u.len()];
            for j in 0..3 {
                let rb = &self.dec_resblocks[i * 3 + j];
                let mut x_rb = u.clone();
                for k in 0..3 {
                    let a1 = rb.acts[2 * k].forward_tc(&x_rb, tu);
                    let (h1, _) = rb.convs1[k].forward_tc(&a1, tu, s, sc)?;
                    let a2 = rb.acts[2 * k + 1].forward_tc(&h1, tu);
                    let (h2, _) = rb.convs2[k].forward_tc(&a2, tu, s, sc)?;
                    for (d, &v) in x_rb.iter_mut().zip(h2.iter()) {
                        *d += v;
                    }
                }
                for (d, &v) in sum_rb.iter_mut().zip(x_rb.iter()) {
                    *d += v * (1.0 / 3.0);
                }
            }
            cur = sum_rb;
            tc = tu;
        }
        let ap = act_post.forward_tc(&cur, tc);
        let (mut pcm, _) = conv_post.forward_tc(&ap, tc, s, sc)?;
        for v in &mut pcm {
            *v = v.clamp(-1.0, 1.0);
        }
        Ok(pcm)
    }

    pub fn decode_latents_stereo(&self, packed_lr: &[f32], audio_t: usize) -> Result<Vec<f32>> {
        let mut sc = GemmScratch::new()?;
        let half = audio_t * 32;
        if packed_lr.len() < 2 * half {
            return Err(anyhow!("H3AudioVae decode input too short: {} < {}", packed_lr.len(), 2 * half));
        }
        let l = self.decode_mono_32k(&packed_lr[..half], audio_t, &mut sc)?;
        let r = self.decode_mono_32k(&packed_lr[half..2 * half], audio_t, &mut sc)?;
        let n = l.len().min(r.len());
        let mut interleaved = vec![0.0f32; n * 2];
        for i in 0..n {
            interleaved[i * 2] = l[i];
            interleaved[i * 2 + 1] = r[i];
        }
        Ok(interleaved)
    }
}

pub fn decode_wav_stereo_f32(bytes: &[u8]) -> Result<(Vec<f32>, Vec<f32>, u32)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(anyhow!("invalid WAV header"));
    }
    let mut off = 12usize;
    let mut audio_fmt = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 32000u32;
    let mut bits_per_sample = 16u16;
    let mut data_slice: Option<&[u8]> = None;
    while off + 8 <= bytes.len() {
        let tag = &bytes[off..off + 4];
        let sz = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]) as usize;
        let body_start = off + 8;
        let body_end = (body_start + sz).min(bytes.len());
        if tag == b"fmt " && body_end - body_start >= 16 {
            audio_fmt = u16::from_le_bytes([bytes[body_start], bytes[body_start + 1]]);
            channels = u16::from_le_bytes([bytes[body_start + 2], bytes[body_start + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[body_start + 4], bytes[body_start + 5], bytes[body_start + 6], bytes[body_start + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[body_start + 14], bytes[body_start + 15]]);
        } else if tag == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
            break;
        }
        off = body_start + sz + (sz & 1);
    }
    let data = data_slice.ok_or_else(|| anyhow!("WAV missing data chunk"))?;
    let ch = channels.max(1) as usize;
    let mut samples = Vec::new();
    match (audio_fmt, bits_per_sample) {
        (1, 16) => {
            samples.reserve(data.len() / 2);
            for c in data.chunks_exact(2) {
                samples.push(i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0);
            }
        }
        (1, 24) => {
            samples.reserve(data.len() / 3);
            for c in data.chunks_exact(3) {
                let raw = ((c[0] as i32) | ((c[1] as i32) << 8) | ((c[2] as i32) << 16)) << 8 >> 8;
                samples.push(raw as f32 / 8388608.0);
            }
        }
        (1, 32) => {
            samples.reserve(data.len() / 4);
            for c in data.chunks_exact(4) {
                samples.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2147483648.0);
            }
        }
        (3, 32) => {
            samples.reserve(data.len() / 4);
            for c in data.chunks_exact(4) {
                samples.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        _ => return Err(anyhow!("unsupported WAV format fmt={audio_fmt} bits={bits_per_sample}")),
    }
    let frames = samples.len() / ch;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for f in 0..frames {
        let l = samples[f * ch];
        let r = if ch >= 2 { samples[f * ch + 1] } else { l };
        left.push(l);
        right.push(r);
    }
    Ok((left, right, sample_rate))
}

pub fn resample_mono_linear(src: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src.is_empty() || src_sr == 0 || dst_sr == 0 || src_sr == dst_sr {
        return src.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((src.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let i0 = (pos.floor() as usize).min(src.len() - 1);
        let i1 = (i0 + 1).min(src.len() - 1);
        let frac = (pos - i0 as f64) as f32;
        out.push(src[i0] * (1.0 - frac) + src[i1] * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h3_audio_wav_decode_and_resample_smoke() {
        let mut pcm = Vec::new();
        for i in 0..441 {
            let v = ((i as f32 * 0.05).sin() * 16000.0) as i16;
            pcm.extend_from_slice(&v.to_le_bytes());
            pcm.extend_from_slice(&(-v).to_le_bytes());
        }
        let mut wav = Vec::new();
        let data_sz = pcm.len() as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_sz).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&44100u32.to_le_bytes());
        wav.extend_from_slice(&(44100u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_sz.to_le_bytes());
        wav.extend_from_slice(&pcm);
        let (l, r, sr) = decode_wav_stereo_f32(&wav).unwrap();
        assert_eq!(sr, 44100);
        assert_eq!(l.len(), 441);
        assert_eq!(r.len(), 441);
        assert!((l[10] + r[10]).abs() < 1e-3);
        let rs = resample_mono_linear(&l, 44100, H3_AUDIO_SAMPLE_RATE);
        assert_eq!(rs.len(), 320);
    }
}
