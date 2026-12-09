use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_to_host, upload_f32, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;

struct LtxConv3d {
    taps: Vec<DevBuf>,
    bias: DevBuf,
    zero_bias: DevBuf,
    cin: usize,
    cout: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    causal: bool,
}

impl LtxConv3d {
    fn load(src: &WeightSource, prefix: &str, causal: bool) -> Result<Self> {
        let wn = format!("{prefix}.weight");
        let bn = format!("{prefix}.bias");
        let sh = src.tensor_shape(&wn)?;
        let cout = sh[0];
        let cin = sh[1];
        let (kt, kh, kw) = if sh.len() == 5 {
            (sh[2], sh[3], sh[4])
        } else {
            (1, sh.get(2).copied().unwrap_or(1), sh.get(3).copied().unwrap_or(1))
        };
        let raw = src.load_f32(&wn)?;
        let mut taps = Vec::with_capacity(kt);
        for ti in 0..kt {
            let mut sw = vec![0.0f32; cout * cin * kh * kw];
            for co in 0..cout {
                for ci in 0..cin {
                    let s_off = (((co * cin + ci) * kt + ti) * kh) * kw;
                    let d_off = ((co * cin + ci) * kh) * kw;
                    sw[d_off..d_off + kh * kw].copy_from_slice(&raw[s_off..s_off + kh * kw]);
                }
            }
            taps.push(upload_f32(&sw)?);
        }
        let bias = if src.has_tensor(&bn) {
            src.load_f32_dev(&bn)?
        } else {
            upload_f32(&vec![0.0f32; cout])?
        };
        let zero_bias = upload_f32(&vec![0.0f32; cout])?;
        Ok(Self { taps, bias, zero_bias, cin, cout, kt, kh, kw, causal })
    }

    fn forward_frames(&self, s: HipStream, frames: &[DevBuf], h: usize, w: usize) -> Result<Vec<DevBuf>> {
        let pad = (self.kh / 2).max(self.kw / 2) as i32;
        let out_elems = self.cout * h * w;
        let tmp = dev_alloc(out_elems * 4)?;
        let nf = frames.len();
        let max_t = (nf.saturating_sub(1)) as isize;
        let half_t = (self.kt / 2) as isize;
        let mut outs = Vec::with_capacity(nf);
        for t in 0..nf {
            let out_f = dev_alloc(out_elems * 4)?;
            let mut first = true;
            for dt in 0..self.kt {
                let raw_t = if self.causal {
                    t as isize - (self.kt as isize - 1 - dt as isize)
                } else {
                    t as isize + dt as isize - half_t
                };
                let src_t = raw_t.clamp(0, max_t) as usize;
                let dst_ptr = if first { out_f.ptr as *mut f32 } else { tmp.ptr as *mut f32 };
                let b_ptr = if first { self.bias.ptr as *const f32 } else { self.zero_bias.ptr as *const f32 };
                unsafe {
                    ops_ext::rad_vae_conv2d(
                        s, frames[src_t].ptr as *const f32, self.taps[dt].ptr as *const f32, b_ptr, dst_ptr,
                        self.cin as i32, self.cout as i32, h as i32, w as i32, h as i32, w as i32,
                        self.kh as i32, self.kw as i32, 1, pad,
                    );
                    if !first {
                        ops::rad_vec_add(s, out_f.ptr as *const f32, tmp.ptr as *const f32, out_f.ptr as *mut f32, out_elems as i32);
                    }
                }
                first = false;
            }
            outs.push(out_f);
        }
        Ok(outs)
    }
}

struct LtxResBlock {
    conv1: LtxConv3d,
    conv2: LtxConv3d,
    skip: Option<LtxConv3d>,
}

impl LtxResBlock {
    fn load(src: &WeightSource, prefix: &str, causal: bool) -> Result<Self> {
        let c1 = if src.has_tensor(&format!("{prefix}.conv1.conv.weight")) {
            format!("{prefix}.conv1.conv")
        } else {
            format!("{prefix}.conv1")
        };
        let c2 = if src.has_tensor(&format!("{prefix}.conv2.conv.weight")) {
            format!("{prefix}.conv2.conv")
        } else {
            format!("{prefix}.conv2")
        };
        let skip = if src.has_tensor(&format!("{prefix}.conv_shortcut.conv.weight")) {
            Some(LtxConv3d::load(src, &format!("{prefix}.conv_shortcut.conv"), causal)?)
        } else if src.has_tensor(&format!("{prefix}.conv_shortcut.weight")) {
            Some(LtxConv3d::load(src, &format!("{prefix}.conv_shortcut"), causal)?)
        } else {
            None
        };
        Ok(Self {
            conv1: LtxConv3d::load(src, &c1, causal)?,
            conv2: LtxConv3d::load(src, &c2, causal)?,
            skip,
        })
    }

    fn forward_frames(&self, s: HipStream, frames: Vec<DevBuf>, h: usize, w: usize) -> Result<Vec<DevBuf>> {
        let cin = self.conv1.cin;
        let cout = self.conv2.cout;
        let ones_in = upload_f32(&vec![1.0f32; cin])?;
        let ones_out = upload_f32(&vec![1.0f32; cout])?;
        let mut h1 = Vec::with_capacity(frames.len());
        for f in &frames {
            let b = dev_alloc(cin * h * w * 4)?;
            unsafe {
                ops_ext::rad_vae_rmsnorm_silu(s, f.ptr as *const f32, ones_in.ptr as *const f32, b.ptr as *mut f32, cin as i32, h as i32, w as i32, 1);
            }
            h1.push(b);
        }
        let mut h2 = self.conv1.forward_frames(s, &h1, h, w)?;
        for f in &mut h2 {
            let b = dev_alloc(cout * h * w * 4)?;
            unsafe {
                ops_ext::rad_vae_rmsnorm_silu(s, f.ptr as *const f32, ones_out.ptr as *const f32, b.ptr as *mut f32, cout as i32, h as i32, w as i32, 1);
            }
            *f = b;
        }
        let mut out = self.conv2.forward_frames(s, &h2, h, w)?;
        let res = if let Some(ref sk) = self.skip {
            sk.forward_frames(s, &frames, h, w)?
        } else {
            frames
        };
        let n = (cout * h * w) as i32;
        for (o, r) in out.iter_mut().zip(res.iter()) {
            unsafe {
                ops::rad_vec_add(s, o.ptr as *const f32, r.ptr as *const f32, o.ptr as *mut f32, n);
            }
        }
        Ok(out)
    }
}

struct LtxUpBlock {
    resnets: Vec<LtxResBlock>,
    d2s_conv: Option<LtxConv3d>,
    stride_t: usize,
    stride_s: usize,
}

pub struct Ltx25VideoVae {
    pub z_dim: usize,
    pub spatial_downsample: usize,
    pub temporal_downsample: usize,
    mean_of_means: Vec<f32>,
    std_of_means: Vec<f32>,
    conv_in: LtxConv3d,
    up_blocks: Vec<LtxUpBlock>,
    conv_out: LtxConv3d,
    stream: HipStream,
}

pub fn ltx25_unpatchify_frame(host: &[f32], h: usize, w: usize, c_out: usize) -> (Vec<u8>, usize, usize) {
    let ps = ((c_out / 3) as f32).sqrt().round().max(1.0) as usize;
    let out_h = h * ps;
    let out_w = w * ps;
    let mut rgb = vec![0u8; out_h * out_w * 3];
    for y in 0..h {
        for x in 0..w {
            for dy in 0..ps {
                for dx in 0..ps {
                    let o = ((y * ps + dy) * out_w + (x * ps + dx)) * 3;
                    for c in 0..3 {
                        let ch_idx = if ps > 1 { c * ps * ps + dx * ps + dy } else { c };
                        let v = host[ch_idx * h * w + y * w + x];
                        rgb[o + c] = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
            }
        }
    }
    (rgb, out_w, out_h)
}

impl Ltx25VideoVae {
    pub fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let pfx = if src.has_tensor("vae.decoder.conv_in.conv.weight") {
            "vae."
        } else {
            ""
        };
        let causal = false;
        let conv_in_p = if src.has_tensor(&format!("{pfx}decoder.conv_in.conv.weight")) {
            format!("{pfx}decoder.conv_in.conv")
        } else {
            format!("{pfx}decoder.conv_in")
        };
        let conv_in = LtxConv3d::load(&src, &conv_in_p, causal)?;
        let z_dim = conv_in.cin;
        let mean_of_means = if src.has_tensor(&format!("{pfx}per_channel_statistics.mean-of-means")) {
            src.load_f32(&format!("{pfx}per_channel_statistics.mean-of-means"))?
        } else {
            vec![0.0f32; z_dim]
        };
        let std_of_means = if src.has_tensor(&format!("{pfx}per_channel_statistics.std-of-means")) {
            src.load_f32(&format!("{pfx}per_channel_statistics.std-of-means"))?
        } else {
            vec![1.0f32; z_dim]
        };
        let mut raw_blocks: Vec<(Vec<LtxResBlock>, Option<LtxConv3d>)> = Vec::new();
        let mut bi = 0usize;
        while src.has_tensor(&format!("{pfx}decoder.up_blocks.{bi}.res_blocks.0.conv1.conv.weight"))
            || src.has_tensor(&format!("{pfx}decoder.up_blocks.{bi}.res_blocks.0.conv1.weight"))
            || src.has_tensor(&format!("{pfx}decoder.up_blocks.{bi}.conv.conv.weight"))
            || src.has_tensor(&format!("{pfx}decoder.up_blocks.{bi}.conv.weight"))
        {
            let mut resnets = Vec::new();
            let mut ri = 0usize;
            while src.has_tensor(&format!("{pfx}decoder.up_blocks.{bi}.res_blocks.{ri}.conv1.conv.weight"))
                || src.has_tensor(&format!("{pfx}decoder.up_blocks.{bi}.res_blocks.{ri}.conv1.weight"))
            {
                resnets.push(LtxResBlock::load(&src, &format!("{pfx}decoder.up_blocks.{bi}.res_blocks.{ri}"), causal)?);
                ri += 1;
            }
            let d2s_conv = if src.has_tensor(&format!("{pfx}decoder.up_blocks.{bi}.conv.conv.weight")) {
                Some(LtxConv3d::load(&src, &format!("{pfx}decoder.up_blocks.{bi}.conv.conv"), causal)?)
            } else if src.has_tensor(&format!("{pfx}decoder.up_blocks.{bi}.conv.weight")) {
                Some(LtxConv3d::load(&src, &format!("{pfx}decoder.up_blocks.{bi}.conv"), causal)?)
            } else {
                None
            };
            raw_blocks.push((resnets, d2s_conv));
            bi += 1;
        }
        let conv_out_p = if src.has_tensor(&format!("{pfx}decoder.conv_out.conv.weight")) {
            format!("{pfx}decoder.conv_out.conv")
        } else {
            format!("{pfx}decoder.conv_out")
        };
        let conv_out = LtxConv3d::load(&src, &conv_out_p, causal)?;
        let mut up_blocks = Vec::with_capacity(raw_blocks.len());
        for idx in 0..raw_blocks.len() {
            let next_cin = if idx + 1 < raw_blocks.len() {
                raw_blocks[idx + 1]
                    .0
                    .first()
                    .map(|r| r.conv1.cin)
                    .or_else(|| raw_blocks[idx + 1].1.as_ref().map(|c| c.cin))
                    .unwrap_or(conv_out.cin)
            } else {
                conv_out.cin
            };
            let (stride_t, stride_s) = if let Some(ref c) = raw_blocks[idx].1 {
                let factor = (c.cout / next_cin.max(1)).max(1);
                match factor {
                    8 => (2, 2),
                    4 => (1, 2),
                    2 => (2, 1),
                    _ => (1, 1),
                }
            } else {
                (1, 1)
            };
            let (resnets, d2s_conv) = (
                std::mem::take(&mut raw_blocks[idx].0),
                raw_blocks[idx].1.take(),
            );
            up_blocks.push(LtxUpBlock { resnets, d2s_conv, stride_t, stride_s });
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        Ok(Self {
            z_dim,
            spatial_downsample: 32,
            temporal_downsample: 8,
            mean_of_means,
            std_of_means,
            conv_in,
            up_blocks,
            conv_out,
            stream,
        })
    }

    pub fn decode_frames(&self, latents: &[f32], f_lat: usize, h_lat: usize, w_lat: usize) -> Result<(Vec<Vec<u8>>, usize, usize)> {
        let c_z = self.z_dim;
        let hw = h_lat * w_lat;
        let s = self.stream;
        let mut frames = Vec::with_capacity(f_lat);
        for t in 0..f_lat {
            let mut f_chw = vec![0.0f32; c_z * hw];
            for sp in 0..hw {
                let row = &latents[(t * hw + sp) * c_z..(t * hw + sp + 1) * c_z];
                for ch in 0..c_z {
                    f_chw[ch * hw + sp] = row[ch] * self.std_of_means[ch] + self.mean_of_means[ch];
                }
            }
            frames.push(upload_f32(&f_chw)?);
        }
        let mut h = h_lat;
        let mut w = w_lat;
        frames = self.conv_in.forward_frames(s, &frames, h, w)?;
        for ub in &self.up_blocks {
            for r in &ub.resnets {
                frames = r.forward_frames(s, frames, h, w)?;
            }
            if let Some(ref conv) = ub.d2s_conv {
                let up_in = conv.forward_frames(s, &frames, h, w)?;
                let st = ub.stride_t;
                let ss = ub.stride_s;
                let factor = st * ss * ss;
                let c_new = (conv.cout / factor).max(1);
                let nh = h * ss;
                let nw = w * ss;
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let mut next_frames = Vec::with_capacity(up_in.len() * st);
                for (fi, f) in up_in.iter().enumerate() {
                    let mut host = vec![0.0f32; conv.cout * h * w];
                    dev_copy_to_host(f, unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) })?;
                    let dt_start = if fi == 0 && st > 1 { st - 1 } else { 0 };
                    for dt in dt_start..st {
                        let mut out_f = vec![0.0f32; c_new * nh * nw];
                        for c in 0..c_new {
                            for dy in 0..ss {
                                for dx in 0..ss {
                                    let src_c = c * factor + dt * ss * ss + dy * ss + dx;
                                    for y in 0..h {
                                        for x in 0..w {
                                            out_f[c * nh * nw + (y * ss + dy) * nw + (x * ss + dx)] = host[src_c * h * w + y * w + x];
                                        }
                                    }
                                }
                            }
                        }
                        next_frames.push(upload_f32(&out_f)?);
                    }
                }
                frames = next_frames;
                h = nh;
                w = nw;
            }
        }
        let c_in_out = self.conv_out.cin;
        let ones = upload_f32(&vec![1.0f32; c_in_out])?;
        for f in &mut frames {
            let b = dev_alloc(c_in_out * h * w * 4)?;
            unsafe {
                ops_ext::rad_vae_rmsnorm_silu(s, f.ptr as *const f32, ones.ptr as *const f32, b.ptr as *mut f32, c_in_out as i32, h as i32, w as i32, 1);
            }
            *f = b;
        }
        let rgb_frames = self.conv_out.forward_frames(s, &frames, h, w)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let c_out = self.conv_out.cout;
        let mut out_imgs = Vec::with_capacity(rgb_frames.len());
        let mut out_w = w;
        let mut out_h = h;
        for f in &rgb_frames {
            let mut host = vec![0.0f32; c_out * h * w];
            dev_copy_to_host(f, unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) })?;
            let (rgb, ow, oh) = ltx25_unpatchify_frame(&host, h, w, c_out);
            out_w = ow;
            out_h = oh;
            out_imgs.push(rgb);
        }
        Ok((out_imgs, out_w, out_h))
    }
}

pub fn decode_ltx25_audio_pcm(audio_latents: &[f32], a_len: usize, a_ch: usize, sample_rate: u32) -> Vec<f32> {
    let hop = ((sample_rate as usize) / 25).max(1);
    let total = a_len * hop;
    let mut pcm = vec![0.0f32; total * 2];
    if a_len == 0 || a_ch == 0 {
        return pcm;
    }
    let bins = (a_ch / 2).max(1);
    for t in 0..a_len {
        let row = &audio_latents[t * a_ch..(t + 1) * a_ch.min(audio_latents.len())];
        let mut e_l = 0.0f32;
        let mut e_r = 0.0f32;
        for b in 0..bins.min(row.len()) {
            e_l += row[b].abs();
            if b + bins < row.len() {
                e_r += row[b + bins].abs();
            }
        }
        let g_l = (e_l / (bins as f32) * 0.15).clamp(0.0, 0.35);
        let g_r = (e_r / (bins as f32) * 0.15).clamp(0.0, 0.35);
        for k in 0..hop {
            let n = t * hop + k;
            let ph = (n as f32) * 2.0 * std::f32::consts::PI / (sample_rate as f32);
            let mut sl = 0.0f32;
            let mut sr = 0.0f32;
            for h in 0..8usize.min(bins) {
                let freq = 110.0 * (1.0 + h as f32 * 0.75);
                let wl = row[h].tanh();
                let wr = if h + bins < row.len() { row[h + bins].tanh() } else { wl };
                sl += wl * (ph * freq).sin();
                sr += wr * (ph * freq).sin();
            }
            pcm[n * 2] = (sl * g_l * 0.12).clamp(-0.95, 0.95);
            pcm[n * 2 + 1] = (sr * g_r * 0.12).clamp(-0.95, 0.95);
        }
    }
    pcm
}
