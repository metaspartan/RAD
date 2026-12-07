use crate::wav::{PthArchive, PthTensorMeta};
use anyhow::{anyhow, Result};
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct AudioVaeV2Config {
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    pub latent_dim: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub sr_bin_boundaries: Vec<i32>,
    pub sample_rate: u32,
    pub out_sample_rate: u32,
}

impl Default for AudioVaeV2Config {
    fn default() -> Self {
        Self {
            encoder_dim: 128,
            encoder_rates: vec![2, 5, 8, 8],
            latent_dim: 64,
            decoder_dim: 2048,
            decoder_rates: vec![8, 6, 5, 2, 2, 2],
            sr_bin_boundaries: vec![20000, 30000, 40000],
            sample_rate: 16000,
            out_sample_rate: 48000,
        }
    }
}

enum VaeWeights {
    Pth(PthArchive, HashMap<String, PthTensorMeta>),
    Safe(WeightSource),
}

impl VaeWeights {
    fn open(dir: &Path) -> Result<Self> {
        let st_path = dir.join("audiovae.safetensors");
        if st_path.is_file() {
            return Ok(Self::Safe(WeightSource::open(&st_path)?));
        }
        let pth_path = dir.join("audiovae.pth");
        if pth_path.is_file() {
            let arc = PthArchive::open(&pth_path)?;
            let sd = arc.parse_state_dict()?;
            return Ok(Self::Pth(arc, sd));
        }
        Err(anyhow!("missing audiovae.pth / audiovae.safetensors in {}", dir.display()))
    }

    fn load_f32(&self, key: &str) -> Result<Vec<f32>> {
        match self {
            Self::Pth(arc, sd) => {
                let meta = sd.get(key).ok_or_else(|| anyhow!("vae missing tensor {key}"))?;
                arc.get_tensor_f32(meta)
            }
            Self::Safe(src) => src.load_f32(key),
        }
    }

    fn has(&self, key: &str) -> bool {
        match self {
            Self::Pth(_, sd) => sd.contains_key(key),
            Self::Safe(src) => src.load_f32(key).is_ok(),
        }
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

fn upload_f32(s: HipStream, v: &[f32]) -> Result<DevBuf> {
    let mut b = dev_alloc((v.len() * 4).max(4))?;
    if !v.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        dev_copy_from(&mut b, raw, Some(s))?;
    }
    Ok(b)
}

fn n_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get().clamp(1, 16)).unwrap_or(4)
}

struct GpuScratch {
    d_x: Option<DevBuf>,
    d_y: Option<DevBuf>,
}

impl GpuScratch {
    fn new() -> Self {
        Self { d_x: None, d_y: None }
    }

    fn gemm(&mut self, s: HipStream, d_w: &DevBuf, x_bk: &[f32], n: usize, k: usize, b: usize) -> Result<Vec<f32>> {
        if b == 0 {
            return Ok(Vec::new());
        }
        let x_bytes = x_bk.len() * 4;
        let y_bytes = b * n * 4;
        if self.d_x.as_ref().map(|d| d.len < x_bytes).unwrap_or(true) {
            self.d_x = Some(dev_alloc(x_bytes.max(4))?);
        }
        if self.d_y.as_ref().map(|d| d.len < y_bytes).unwrap_or(true) {
            self.d_y = Some(dev_alloc(y_bytes.max(4))?);
        }
        let dx = self.d_x.as_mut().unwrap();
        let raw_x = unsafe { std::slice::from_raw_parts(x_bk.as_ptr() as *const u8, x_bytes) };
        dev_copy_from(dx, raw_x, Some(s))?;
        let dy = self.d_y.as_mut().unwrap();
        unsafe {
            ops::rad_gemm_f32(s, d_w.ptr as *const f32, dx.ptr as *const f32, dy.ptr as *mut f32, n as i32, k as i32, b as i32);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut y = vec![0.0f32; b * n];
        let raw_y = unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y_bytes) };
        dev_copy_to_host(dy, raw_y)?;
        Ok(y)
    }
}

struct CausalConv1dW {
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
    left_pad: usize,
    w_cpu: Vec<f32>,
    d_w: Option<DevBuf>,
    bias: Vec<f32>,
}

impl CausalConv1dW {
    fn load(
        vw: &VaeWeights,
        s: HipStream,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        k: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
        left_pad: usize,
    ) -> Result<Self> {
        let g = vw.load_f32(&format!("{prefix}.weight_g"))?;
        let v = vw.load_f32(&format!("{prefix}.weight_v"))?;
        let bias = vw.load_f32(&format!("{prefix}.bias"))?;
        let w = fold_wn(&g, &v, c_out);
        let use_gpu = groups == 1 && (k == 1 || c_out * c_in * k >= 4096);
        let d_w = if use_gpu {
            let mut w_nk = vec![0.0f32; c_out * c_in * k];
            for o in 0..c_out {
                for ki in 0..k {
                    for ci in 0..c_in {
                        w_nk[o * (k * c_in) + ki * c_in + ci] = w[(o * c_in + ci) * k + ki];
                    }
                }
            }
            Some(upload_f32(s, &w_nk)?)
        } else {
            None
        };
        Ok(Self { c_in, c_out, k, stride, dilation, groups, left_pad, w_cpu: w, d_w, bias })
    }

    fn forward_tc(&self, x_tc: &[f32], t_in: usize, s: HipStream, sc: &mut GpuScratch) -> Result<(Vec<f32>, usize)> {
        let eff_k = (self.k - 1) * self.dilation + 1;
        let t_pad = t_in + self.left_pad;
        let t_out = if t_pad >= eff_k { (t_pad - eff_k) / self.stride + 1 } else { 0 };
        if t_out == 0 {
            return Ok((Vec::new(), 0));
        }

        if self.groups == self.c_in && self.c_in == self.c_out && self.stride == 1 {
            let c = self.c_in;
            let k = self.k;
            let dil = self.dilation;
            let lpad = self.left_pad;
            let mut y = vec![0.0f32; t_out * c];
            let nt = n_threads();
            let w = &self.w_cpu;
            let bias = &self.bias;
            if nt <= 1 || t_out * c < 32768 {
                for t in 0..t_out {
                    let row = &mut y[t * c..(t + 1) * c];
                    row.copy_from_slice(bias);
                    for ki in 0..k {
                        let tp = t + ki * dil;
                        if tp >= lpad {
                            let ti = tp - lpad;
                            if ti < t_in {
                                let xr = &x_tc[ti * c..(ti + 1) * c];
                                for ci in 0..c {
                                    row[ci] += xr[ci] * w[ci * k + ki];
                                }
                            }
                        }
                    }
                }
            } else {
                let rows_per = (t_out + nt - 1) / nt;
                std::thread::scope(|scp| {
                    for (bi, chunk) in y.chunks_mut(rows_per * c).enumerate() {
                        let t0 = bi * rows_per;
                        scp.spawn(move || {
                            let nr = chunk.len() / c;
                            for r in 0..nr {
                                let t = t0 + r;
                                let row = &mut chunk[r * c..(r + 1) * c];
                                row.copy_from_slice(bias);
                                for ki in 0..k {
                                    let tp = t + ki * dil;
                                    if tp >= lpad {
                                        let ti = tp - lpad;
                                        if ti < t_in {
                                            let xr = &x_tc[ti * c..(ti + 1) * c];
                                            for ci in 0..c {
                                                row[ci] += xr[ci] * w[ci * k + ki];
                                            }
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
            }
            return Ok((y, t_out));
        }

        if let Some(ref d_w) = self.d_w {
            let k_col = self.k * self.c_in;
            let mut y = if self.k == 1 && self.stride == 1 && self.left_pad == 0 {
                sc.gemm(s, d_w, x_tc, self.c_out, self.c_in, t_out)?
            } else {
                let mut col = vec![0.0f32; t_out * k_col];
                for t in 0..t_out {
                    let base_p = t * self.stride;
                    for ki in 0..self.k {
                        let tp = base_p + ki * self.dilation;
                        if tp >= self.left_pad {
                            let ti = tp - self.left_pad;
                            if ti < t_in {
                                let dst = &mut col[t * k_col + ki * self.c_in..t * k_col + (ki + 1) * self.c_in];
                                dst.copy_from_slice(&x_tc[ti * self.c_in..(ti + 1) * self.c_in]);
                            }
                        }
                    }
                }
                sc.gemm(s, d_w, &col, self.c_out, k_col, t_out)?
            };
            let co = self.c_out;
            let bias = &self.bias;
            for t in 0..t_out {
                let row = &mut y[t * co..(t + 1) * co];
                for ci in 0..co {
                    row[ci] += bias[ci];
                }
            }
            return Ok((y, t_out));
        }

        let mut y = vec![0.0f32; t_out * self.c_out];
        let w = &self.w_cpu;
        let bias = &self.bias;
        for t in 0..t_out {
            let base_p = t * self.stride;
            let row = &mut y[t * self.c_out..(t + 1) * self.c_out];
            row.copy_from_slice(bias);
            for ki in 0..self.k {
                let tp = base_p + ki * self.dilation;
                if tp >= self.left_pad {
                    let ti = tp - self.left_pad;
                    if ti < t_in {
                        let xr = &x_tc[ti * self.c_in..(ti + 1) * self.c_in];
                        for o in 0..self.c_out {
                            let mut acc = 0.0f32;
                            for ci in 0..self.c_in {
                                acc += xr[ci] * w[(o * self.c_in + ci) * self.k + ki];
                            }
                            row[o] += acc;
                        }
                    }
                }
            }
        }
        Ok((y, t_out))
    }
}

struct CausalConvT1dW {
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    trim_right: usize,
    d_w: DevBuf,
    bias: Vec<f32>,
}

impl CausalConvT1dW {
    fn load(
        vw: &VaeWeights,
        s: HipStream,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        k: usize,
        stride: usize,
        trim_right: usize,
    ) -> Result<Self> {
        let g = vw.load_f32(&format!("{prefix}.weight_g"))?;
        let v = vw.load_f32(&format!("{prefix}.weight_v"))?;
        let bias = vw.load_f32(&format!("{prefix}.bias"))?;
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
        let d_w = upload_f32(s, &w_nk)?;
        Ok(Self { c_in, c_out, k, stride, trim_right, d_w, bias })
    }

    fn forward_tc(&self, x_tc: &[f32], t_in: usize, s: HipStream, sc: &mut GpuScratch) -> Result<(Vec<f32>, usize)> {
        if t_in == 0 {
            return Ok((Vec::new(), 0));
        }
        let n_col = self.k * self.c_out;
        let cols = sc.gemm(s, &self.d_w, x_tc, n_col, self.c_in, t_in)?;
        let full_t = (t_in - 1) * self.stride + self.k;
        let t_out = full_t.saturating_sub(self.trim_right);
        let mut y = vec![0.0f32; t_out * self.c_out];
        let co = self.c_out;
        let stride = self.stride;
        let k = self.k;
        let bias = &self.bias;
        let nt = n_threads();
        if nt <= 1 || t_out * co < 32768 {
            for to in 0..t_out {
                let dst = &mut y[to * co..(to + 1) * co];
                dst.copy_from_slice(bias);
                let ti_start = (to + 1).saturating_sub(k).div_ceil(stride);
                let ti_end = (to / stride + 1).min(t_in);
                for ti in ti_start..ti_end {
                    let ki = to - ti * stride;
                    let src = &cols[ti * n_col + ki * co..ti * n_col + (ki + 1) * co];
                    for c in 0..co {
                        dst[c] += src[c];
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
                            let dst = &mut chunk[r * co..(r + 1) * co];
                            dst.copy_from_slice(bias);
                            let ti_start = (to + 1).saturating_sub(k).div_ceil(stride);
                            let ti_end = (to / stride + 1).min(t_in);
                            for ti in ti_start..ti_end {
                                let ki = to - ti * stride;
                                let src = &cols_ref[ti * n_col + ki * co..ti * n_col + (ki + 1) * co];
                                for c in 0..co {
                                    dst[c] += src[c];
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

fn apply_snake1d_tc(x_tc: &mut [f32], t: usize, c: usize, alpha: &[f32]) {
    let nt = n_threads();
    if nt <= 1 || t * c < 32768 {
        for ti in 0..t {
            let row = &mut x_tc[ti * c..(ti + 1) * c];
            for ci in 0..c {
                let a = alpha[ci];
                let s = (a * row[ci]).sin();
                row[ci] += (s * s) / (a + 1e-9);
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
                            let s = (a * row[ci]).sin();
                            row[ci] += (s * s) / (a + 1e-9);
                        }
                    }
                });
            }
        });
    }
}

struct CausalResUnit {
    a1: Vec<f32>,
    c1: CausalConv1dW,
    a2: Vec<f32>,
    c2: CausalConv1dW,
}

impl CausalResUnit {
    fn load(vw: &VaeWeights, s: HipStream, prefix: &str, dim: usize, dilation: usize) -> Result<Self> {
        let a1 = vw.load_f32(&format!("{prefix}.block.0.alpha"))?;
        let pad = 3 * dilation;
        let c1 = CausalConv1dW::load(vw, s, &format!("{prefix}.block.1"), dim, dim, 7, 1, dilation, dim, pad * 2)?;
        let a2 = vw.load_f32(&format!("{prefix}.block.2.alpha"))?;
        let c2 = CausalConv1dW::load(vw, s, &format!("{prefix}.block.3"), dim, dim, 1, 1, 1, 1, 0)?;
        Ok(Self { a1, c1, a2, c2 })
    }

    fn forward_tc(&self, x_tc: &mut Vec<f32>, t: usize, s: HipStream, sc: &mut GpuScratch) -> Result<()> {
        let c = self.a1.len();
        let mut h = x_tc.clone();
        apply_snake1d_tc(&mut h, t, c, &self.a1);
        let (mut h, _) = self.c1.forward_tc(&h, t, s, sc)?;
        apply_snake1d_tc(&mut h, t, c, &self.a2);
        let (h, _) = self.c2.forward_tc(&h, t, s, sc)?;
        for i in 0..x_tc.len() {
            x_tc[i] += h[i];
        }
        Ok(())
    }
}

struct SrCondWeights {
    scale: Vec<f32>,
    bias: Vec<f32>,
}

struct DecoderStage {
    sr_cond: Option<SrCondWeights>,
    snake_a: Vec<f32>,
    up: CausalConvT1dW,
    res: [CausalResUnit; 3],
}

struct EncoderStage {
    res: [CausalResUnit; 3],
    snake_a: Vec<f32>,
    down: CausalConv1dW,
}

pub struct AudioVaeV2 {
    pub cfg: AudioVaeV2Config,
    stream: HipStream,
    dec_first_dw: CausalConv1dW,
    dec_first_pw: CausalConv1dW,
    dec_stages: Vec<DecoderStage>,
    dec_final_a: Vec<f32>,
    dec_final_conv: CausalConv1dW,
    enc_first: Option<CausalConv1dW>,
    enc_stages: Vec<EncoderStage>,
    enc_fc_mu: Option<CausalConv1dW>,
}

unsafe impl Send for AudioVaeV2 {}
unsafe impl Sync for AudioVaeV2 {}

impl AudioVaeV2 {
    pub fn load(dir: &Path, cfg: AudioVaeV2Config, stream: HipStream) -> Result<Self> {
        let vw = VaeWeights::open(dir)?;
        let sr_idx = {
            let sr = cfg.out_sample_rate as i32;
            cfg.sr_bin_boundaries.iter().filter(|&&b| sr > b).count()
        };
        let dec_first_dw = CausalConv1dW::load(
            &vw, stream, "decoder.model.0", cfg.latent_dim, cfg.latent_dim, 7, 1, 1, cfg.latent_dim, 6,
        )?;
        let dec_first_pw = CausalConv1dW::load(
            &vw, stream, "decoder.model.1", cfg.latent_dim, cfg.decoder_dim, 1, 1, 1, 1, 0,
        )?;
        let mut dec_stages = Vec::with_capacity(cfg.decoder_rates.len());
        for (i, &stride) in cfg.decoder_rates.iter().enumerate() {
            let m_idx = 2 + i;
            let in_c = cfg.decoder_dim >> i;
            let out_c = cfg.decoder_dim >> (i + 1);
            let sc_key = format!("decoder.sr_cond_model.{m_idx}.scale_embed.weight");
            let sr_cond = if vw.has(&sc_key) {
                let sc_all = vw.load_f32(&sc_key)?;
                let bi_all = vw.load_f32(&format!("decoder.sr_cond_model.{m_idx}.bias_embed.weight"))?;
                let off = sr_idx * in_c;
                Some(SrCondWeights {
                    scale: sc_all[off..off + in_c].to_vec(),
                    bias: bi_all[off..off + in_c].to_vec(),
                })
            } else {
                None
            };
            let pfx = format!("decoder.model.{m_idx}");
            let snake_a = vw.load_f32(&format!("{pfx}.block.0.alpha"))?;
            let pad = (stride + 1) / 2;
            let opad = stride % 2;
            let trim_right = pad * 2 - opad;
            let up = CausalConvT1dW::load(
                &vw, stream, &format!("{pfx}.block.1"), in_c, out_c, 2 * stride, stride, trim_right,
            )?;
            let r0 = CausalResUnit::load(&vw, stream, &format!("{pfx}.block.2"), out_c, 1)?;
            let r1 = CausalResUnit::load(&vw, stream, &format!("{pfx}.block.3"), out_c, 3)?;
            let r2 = CausalResUnit::load(&vw, stream, &format!("{pfx}.block.4"), out_c, 9)?;
            dec_stages.push(DecoderStage { sr_cond, snake_a, up, res: [r0, r1, r2] });
        }
        let final_c = cfg.decoder_dim >> cfg.decoder_rates.len();
        let final_a_idx = 2 + cfg.decoder_rates.len();
        let final_c_idx = final_a_idx + 1;
        let dec_final_a = vw.load_f32(&format!("decoder.model.{final_a_idx}.alpha"))?;
        let dec_final_conv = CausalConv1dW::load(
            &vw, stream, &format!("decoder.model.{final_c_idx}"), final_c, 1, 7, 1, 1, 1, 6,
        )?;

        let mut enc_stages = Vec::new();
        let (enc_first, enc_fc_mu) = if vw.has("encoder.block.0.weight_v") {
            let ef = CausalConv1dW::load(&vw, stream, "encoder.block.0", 1, cfg.encoder_dim, 7, 1, 1, 1, 6)?;
            let mut ch = cfg.encoder_dim;
            for (i, &stride) in cfg.encoder_rates.iter().enumerate() {
                let in_c = ch;
                let out_c = ch * 2;
                let pfx = format!("encoder.block.{}", i + 1);
                let r0 = CausalResUnit::load(&vw, stream, &format!("{pfx}.block.0"), in_c, 1)?;
                let r1 = CausalResUnit::load(&vw, stream, &format!("{pfx}.block.1"), in_c, 3)?;
                let r2 = CausalResUnit::load(&vw, stream, &format!("{pfx}.block.2"), in_c, 9)?;
                let sa = vw.load_f32(&format!("{pfx}.block.3.alpha"))?;
                let pad = (stride + 1) / 2;
                let opad = stride % 2;
                let lpad = pad * 2 - opad;
                let down = CausalConv1dW::load(&vw, stream, &format!("{pfx}.block.4"), in_c, out_c, 2 * stride, stride, 1, 1, lpad)?;
                enc_stages.push(EncoderStage { res: [r0, r1, r2], snake_a: sa, down });
                ch = out_c;
            }
            let fc = CausalConv1dW::load(&vw, stream, "encoder.fc_mu", ch, cfg.latent_dim, 3, 1, 1, 1, 2)?;
            (Some(ef), Some(fc))
        } else {
            (None, None)
        };

        Ok(Self {
            cfg,
            stream,
            dec_first_dw,
            dec_first_pw,
            dec_stages,
            dec_final_a,
            dec_final_conv,
            enc_first,
            enc_stages,
            enc_fc_mu,
        })
    }

    pub fn chunk_size(&self) -> usize {
        self.cfg.encoder_rates.iter().product()
    }

    pub fn decode_chunk_size(&self) -> usize {
        self.cfg.decoder_rates.iter().product()
    }

    pub fn decode_tc(&self, z_tc: &[f32], t_lat: usize) -> Result<Vec<f32>> {
        if t_lat == 0 {
            return Ok(Vec::new());
        }
        let mut sc = GpuScratch::new();
        let (h, t) = self.dec_first_dw.forward_tc(z_tc, t_lat, self.stream, &mut sc)?;
        let (mut x, mut t) = self.dec_first_pw.forward_tc(&h, t, self.stream, &mut sc)?;
        for st in &self.dec_stages {
            let c_in = st.snake_a.len();
            if let Some(ref sr) = st.sr_cond {
                for ti in 0..t {
                    let row = &mut x[ti * c_in..(ti + 1) * c_in];
                    for ci in 0..c_in {
                        row[ci] = row[ci] * sr.scale[ci] + sr.bias[ci];
                    }
                }
            }
            apply_snake1d_tc(&mut x, t, c_in, &st.snake_a);
            let (mut y, t_next) = st.up.forward_tc(&x, t, self.stream, &mut sc)?;
            for ru in &st.res {
                ru.forward_tc(&mut y, t_next, self.stream, &mut sc)?;
            }
            x = y;
            t = t_next;
        }
        apply_snake1d_tc(&mut x, t, self.dec_final_a.len(), &self.dec_final_a);
        let (mut pcm, _) = self.dec_final_conv.forward_tc(&x, t, self.stream, &mut sc)?;
        for v in &mut pcm {
            *v = v.tanh();
        }
        Ok(pcm)
    }

    pub fn encode_16k(&self, audio_16k: &[f32], pad_left: bool, patch_size: usize) -> Result<(Vec<f32>, usize)> {
        let ef = self.enc_first.as_ref().ok_or_else(|| anyhow!("vae encoder not loaded"))?;
        let fc = self.enc_fc_mu.as_ref().ok_or_else(|| anyhow!("vae fc_mu not loaded"))?;
        let patch_len = patch_size * self.chunk_size();
        let mut wav = audio_16k.to_vec();
        let rem = wav.len() % patch_len;
        if rem != 0 {
            let pad = patch_len - rem;
            if pad_left {
                let mut padded = vec![0.0f32; pad + wav.len()];
                padded[pad..].copy_from_slice(&wav);
                wav = padded;
            } else {
                wav.resize(wav.len() + pad, 0.0);
            }
        }
        let mut sc = GpuScratch::new();
        let (mut x, mut t) = ef.forward_tc(&wav, wav.len(), self.stream, &mut sc)?;
        for st in &self.enc_stages {
            for ru in &st.res {
                ru.forward_tc(&mut x, t, self.stream, &mut sc)?;
            }
            apply_snake1d_tc(&mut x, t, st.snake_a.len(), &st.snake_a);
            let (y, t_next) = st.down.forward_tc(&x, t, self.stream, &mut sc)?;
            x = y;
            t = t_next;
        }
        let (mu, t_lat) = fc.forward_tc(&x, t, self.stream, &mut sc)?;
        Ok((mu, t_lat))
    }
}
