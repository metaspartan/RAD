use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, WeightSource};
use rad_hip::{DevBuf, HipStream};
use rayon::prelude::*;
use std::path::Path;
use crate::config::{H3_LATENTS_MEAN, H3_LATENTS_STD};

struct SymConv3d {
    taps: Vec<DevBuf>,
    bias: DevBuf,
    zero_bias: DevBuf,
    cin: usize,
    cout: usize,
    kt: usize,
    kh: usize,
    kw: usize,
}

impl SymConv3d {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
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
            let mut slice_w = vec![0.0f32; cout * cin * kh * kw];
            for co in 0..cout {
                for ci in 0..cin {
                    let s_off = (((co * cin + ci) * kt + ti) * kh) * kw;
                    let d_off = ((co * cin + ci) * kh) * kw;
                    slice_w[d_off..d_off + kh * kw].copy_from_slice(&raw[s_off..s_off + kh * kw]);
                }
            }
            taps.push(upload_f32(&slice_w)?);
        }
        let bias = if src.has_tensor(&bn) {
            src.load_f32_dev(&bn)?
        } else {
            upload_f32(&vec![0.0f32; cout])?
        };
        let zero_bias = upload_f32(&vec![0.0f32; cout])?;
        Ok(Self { taps, bias, zero_bias, cin, cout, kt, kh, kw })
    }

    fn forward_clip_into(
        &self,
        s: HipStream,
        frames_in: &[DevBuf],
        outs: &mut [DevBuf],
        h: usize,
        w: usize,
        tmp: &mut DevBuf,
    ) -> Result<()> {
        let n_t = frames_in.len();
        let pad_t = (self.kt / 2) as isize;
        let pad_h = (self.kh / 2) as i32;
        let pad_w = (self.kw / 2) as i32;
        let out_elems = self.cout * h * w;
        if tmp.len < out_elems * 4 {
            *tmp = dev_alloc(out_elems * 4)?;
        }
        for t in 0..n_t {
            if outs[t].len < out_elems * 4 {
                outs[t] = dev_alloc(out_elems * 4)?;
            }
            let out_f = &outs[t];
            let mut first = true;
            for dt in 0..self.kt {
                let src_t = t as isize + (dt as isize - pad_t);
                if src_t < 0 || src_t >= n_t as isize {
                    continue;
                }
                let x_ptr = frames_in[src_t as usize].ptr as *const f32;
                let dst_ptr = if first { out_f.ptr as *mut f32 } else { tmp.ptr as *mut f32 };
                let b_ptr = if first { self.bias.ptr as *const f32 } else { self.zero_bias.ptr as *const f32 };
                unsafe {
                    ops_ext::rad_vae_conv2d(
                        s, x_ptr, self.taps[dt].ptr as *const f32, b_ptr, dst_ptr,
                        self.cin as i32, self.cout as i32, h as i32, w as i32, h as i32, w as i32,
                        self.kh as i32, self.kw as i32, 1, pad_h.max(pad_w),
                    );
                    if !first {
                        ops::rad_vec_add(s, out_f.ptr as *const f32, tmp.ptr as *const f32, out_f.ptr as *mut f32, out_elems as i32);
                    }
                }
                first = false;
            }
        }
        Ok(())
    }
}

pub struct GroupNormParams {
    w: Vec<f32>,
    b: Vec<f32>,
    groups: usize,
    eps: f32,
}

impl GroupNormParams {
    fn load(src: &WeightSource, prefix: &str, groups: usize) -> Result<Self> {
        let w = src.load_f32(&format!("{prefix}.weight"))?;
        let b = src.load_f32(&format!("{prefix}.bias"))?;
        Ok(Self { w, b, groups, eps: 1e-5 })
    }
}

struct ResBlockEmb3D {
    in_norm: GroupNormParams,
    in_conv: SymConv3d,
    emb_w: Vec<f32>,
    emb_b: Vec<f32>,
    out_norm: GroupNormParams,
    out_conv: SymConv3d,
}

struct TemporalConv {
    norm: GroupNormParams,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    kt: usize,
    pw_conv: SymConv3d,
}

enum UpBlock {
    Res(ResBlockEmb3D),
    Temp(TemporalConv),
}

pub struct H3LatentUpscaler {
    conv_in: SymConv3d,
    emb0_w: Vec<f32>,
    emb0_b: Vec<f32>,
    emb2_w: Vec<f32>,
    emb2_b: Vec<f32>,
    in_blocks: Vec<UpBlock>,
    out_blocks: Vec<UpBlock>,
    norm_out: GroupNormParams,
    conv_out: SymConv3d,
    channels: usize,
    stream: HipStream,
}

unsafe impl Send for H3LatentUpscaler {}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn load_blocks(src: &WeightSource, group: &str) -> Result<Vec<UpBlock>> {
    let mut blocks = Vec::new();
    let mut i = 0usize;
    loop {
        let p = format!("{group}.{i}");
        if src.has_tensor(&format!("{p}.dwconv.weight")) {
            let norm = GroupNormParams::load(src, &format!("{p}.norm"), 32)?;
            let sh = src.tensor_shape(&format!("{p}.dwconv.weight"))?;
            let kt = sh.get(2).copied().unwrap_or(5);
            let dw_w = src.load_f32(&format!("{p}.dwconv.weight"))?;
            let dw_b = src.load_f32(&format!("{p}.dwconv.bias"))?;
            let pw_conv = SymConv3d::load(src, &format!("{p}.pwconv"))?;
            blocks.push(UpBlock::Temp(TemporalConv { norm, dw_w, dw_b, kt, pw_conv }));
        } else if src.has_tensor(&format!("{p}.in_layers.2.weight")) {
            let in_norm = GroupNormParams::load(src, &format!("{p}.in_layers.0"), 32)?;
            let in_conv = SymConv3d::load(src, &format!("{p}.in_layers.2"))?;
            let emb_w = src.load_f32(&format!("{p}.emb_layers.1.weight"))?;
            let emb_b = src.load_f32(&format!("{p}.emb_layers.1.bias"))?;
            let out_norm = GroupNormParams::load(src, &format!("{p}.out_norm"), 32)?;
            let out_conv = SymConv3d::load(src, &format!("{p}.out_layers.2"))?;
            blocks.push(UpBlock::Res(ResBlockEmb3D { in_norm, in_conv, emb_w, emb_b, out_norm, out_conv }));
        } else {
            break;
        }
        i += 1;
    }
    Ok(blocks)
}

fn download_frames_into(s: HipStream, frames: &[DevBuf], out: &mut Vec<Vec<f32>>, c: usize, h: usize, w: usize) -> Result<()> {
    unsafe { rad_hip::hipStreamSynchronize(s); }
    let n = c * h * w;
    if out.len() != frames.len() {
        out.resize_with(frames.len(), || vec![0.0f32; n]);
    }
    for (f, dst) in frames.iter().zip(out.iter_mut()) {
        if dst.len() != n {
            dst.resize(n, 0.0f32);
        }
        let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4) };
        dev_copy_to_host(f, raw)?;
    }
    Ok(())
}

fn upload_frames_into(s: HipStream, frames: &[Vec<f32>], dst: &mut Vec<DevBuf>) -> Result<()> {
    if dst.len() != frames.len() {
        dst.clear();
        dst.reserve(frames.len());
        for f in frames {
            dst.push(dev_alloc((f.len() * 4).max(64))?);
        }
    }
    for (f, buf) in frames.iter().zip(dst.iter_mut()) {
        let need = f.len() * 4;
        if buf.len < need {
            *buf = dev_alloc(need.max(64))?;
        }
        let raw = unsafe { std::slice::from_raw_parts(f.as_ptr() as *const u8, need) };
        dev_copy_from(buf, raw, Some(s))?;
    }
    Ok(())
}

pub fn clip_group_norm_silu_host(
    frames: &[Vec<f32>],
    c: usize,
    hw: usize,
    gn: &GroupNormParams,
    scale_mod: Option<&[f32]>,
    shift_mod: Option<&[f32]>,
) -> Vec<Vec<f32>> {
    let t = frames.len();
    let g = gn.groups.min(c).max(1);
    let cpg = c / g;
    let count = (cpg * t * hw) as f64;
    let stats: Vec<(f32, f32)> = (0..g)
        .into_par_iter()
        .map(|gi| {
            let c0 = gi * cpg;
            let c1 = c0 + cpg;
            let mut s = 0.0f64;
            let mut sq = 0.0f64;
            for fr in frames {
                for ch in c0..c1 {
                    let sl = &fr[ch * hw..(ch + 1) * hw];
                    for &v in sl {
                        let vd = v as f64;
                        s += vd;
                        sq += vd * vd;
                    }
                }
            }
            let m = s / count;
            let var = (sq / count - m * m).max(0.0);
            let inv = (1.0 / (var + gn.eps as f64).sqrt()) as f32;
            (m as f32, inv)
        })
        .collect();
    let mut w_eff_v = vec![0.0f32; c];
    let mut b_eff_v = vec![0.0f32; c];
    for ch in 0..c {
        let mut w_eff = gn.w[ch];
        let mut b_eff = gn.b[ch];
        if let (Some(sc), Some(sh)) = (scale_mod, shift_mod) {
            let mult = 1.0 + sc[ch];
            w_eff *= mult;
            b_eff = b_eff * mult + sh[ch];
        }
        w_eff_v[ch] = w_eff;
        b_eff_v[ch] = b_eff;
    }
    frames
        .par_iter()
        .map(|fr| {
            let mut dst = vec![0.0f32; c * hw];
            for gi in 0..g {
                let (m, inv) = stats[gi];
                let c0 = gi * cpg;
                let c1 = c0 + cpg;
                for ch in c0..c1 {
                    let we = w_eff_v[ch] * inv;
                    let be = b_eff_v[ch] - m * we;
                    let src_sl = &fr[ch * hw..(ch + 1) * hw];
                    let dst_sl = &mut dst[ch * hw..(ch + 1) * hw];
                    for i in 0..hw {
                        dst_sl[i] = silu(src_sl[i] * we + be);
                    }
                }
            }
            dst
        })
        .collect()
}

pub fn bilinear_resize_frames(
    frames: &[Vec<f32>],
    c: usize,
    hin: usize,
    win: usize,
    hout: usize,
    wout: usize,
) -> Vec<Vec<f32>> {
    if hin == hout && win == wout {
        return frames.to_vec();
    }
    let sy = (hin as f32) / (hout as f32);
    let sx = (win as f32) / (wout as f32);
    let mut y0s = Vec::with_capacity(hout);
    let mut y1s = Vec::with_capacity(hout);
    let mut wys = Vec::with_capacity(hout);
    for yo in 0..hout {
        let yi = ((yo as f32 + 0.5) * sy - 0.5).clamp(0.0, (hin - 1) as f32);
        let y0 = yi.floor() as usize;
        let y1 = (y0 + 1).min(hin - 1);
        y0s.push(y0);
        y1s.push(y1);
        wys.push(yi - y0 as f32);
    }
    let mut x0s = Vec::with_capacity(wout);
    let mut x1s = Vec::with_capacity(wout);
    let mut wxs = Vec::with_capacity(wout);
    for xo in 0..wout {
        let xi = ((xo as f32 + 0.5) * sx - 0.5).clamp(0.0, (win - 1) as f32);
        let x0 = xi.floor() as usize;
        let x1 = (x0 + 1).min(win - 1);
        x0s.push(x0);
        x1s.push(x1);
        wxs.push(xi - x0 as f32);
    }
    let hw_in = hin * win;
    let hw_out = hout * wout;
    frames
        .par_iter()
        .map(|fr| {
            let mut dst = vec![0.0f32; c * hw_out];
            for ch in 0..c {
                let src_c = &fr[ch * hw_in..(ch + 1) * hw_in];
                let dst_c = &mut dst[ch * hw_out..(ch + 1) * hw_out];
                for yo in 0..hout {
                    let r0 = y0s[yo] * win;
                    let r1 = y1s[yo] * win;
                    let wy = wys[yo];
                    let omy = 1.0 - wy;
                    let drow = yo * wout;
                    for xo in 0..wout {
                        let x0 = x0s[xo];
                        let x1 = x1s[xo];
                        let wx = wxs[xo];
                        let omx = 1.0 - wx;
                        let v00 = src_c[r0 + x0];
                        let v01 = src_c[r0 + x1];
                        let v10 = src_c[r1 + x0];
                        let v11 = src_c[r1 + x1];
                        dst_c[drow + xo] = omy * (omx * v00 + wx * v01) + wy * (omx * v10 + wx * v11);
                    }
                }
            }
            dst
        })
        .collect()
}

impl H3LatentUpscaler {
    pub fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let conv_in = SymConv3d::load(&src, "conv_in")?;
        let channels = conv_in.cout;
        let emb0_w = src.load_f32("embed.0.weight")?;
        let emb0_b = src.load_f32("embed.0.bias")?;
        let emb2_w = src.load_f32("embed.2.weight")?;
        let emb2_b = src.load_f32("embed.2.bias")?;
        let in_blocks = load_blocks(&src, "in_blocks")?;
        let out_blocks = load_blocks(&src, "out_blocks")?;
        let norm_out = GroupNormParams::load(&src, "norm_out", 32)?;
        let conv_out = SymConv3d::load(&src, "conv_out")?;
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipStreamCreate failed rc={rc}"));
            }
        }
        Ok(Self {
            conv_in,
            emb0_w,
            emb0_b,
            emb2_w,
            emb2_b,
            in_blocks,
            out_blocks,
            norm_out,
            conv_out,
            channels,
            stream,
        })
    }

    fn compute_emb(&self, scale_minus_1: f32) -> Vec<f32> {
        let hdim = self.emb0_b.len();
        let mut h = vec![0.0f32; hdim];
        for i in 0..hdim {
            h[i] = silu(self.emb0_w[i] * scale_minus_1 + self.emb0_b[i]);
        }
        let odim = self.emb2_b.len();
        let mut out = vec![0.0f32; odim];
        for r in 0..odim {
            let mut acc = self.emb2_b[r];
            for k in 0..hdim {
                acc += self.emb2_w[r * hdim + k] * h[k];
            }
            out[r] = acc;
        }
        out
    }

    fn run_blocks(
        &self,
        blocks: &[UpBlock],
        mut cur_h: Vec<Vec<f32>>,
        h: usize,
        w: usize,
        emb: &[f32],
        tmp: &mut DevBuf,
        dev_in: &mut Vec<DevBuf>,
        dev_out: &mut Vec<DevBuf>,
        host_tmp: &mut Vec<Vec<f32>>,
    ) -> Result<Vec<Vec<f32>>> {
        let c = self.channels;
        let hw = h * w;
        let n_t = cur_h.len();
        let edim = emb.len();
        let mut emb_silu = vec![0.0f32; edim];
        for i in 0..edim {
            emb_silu[i] = silu(emb[i]);
        }
        for blk in blocks {
            match blk {
                UpBlock::Res(rb) => {
                    let mut ss = vec![0.0f32; 2 * c];
                    for r in 0..2 * c {
                        let mut acc = rb.emb_b[r];
                        for k in 0..edim {
                            acc += rb.emb_w[r * edim + k] * emb_silu[k];
                        }
                        ss[r] = acc;
                    }
                    let (scale_m, shift_m) = ss.split_at(c);
                    let h1 = clip_group_norm_silu_host(&cur_h, c, hw, &rb.in_norm, None, None);
                    upload_frames_into(self.stream, &h1, dev_in)?;
                    rb.in_conv.forward_clip_into(self.stream, dev_in, dev_out, h, w, tmp)?;
                    download_frames_into(self.stream, dev_out, host_tmp, c, h, w)?;
                    let h2 = clip_group_norm_silu_host(host_tmp, c, hw, &rb.out_norm, Some(scale_m), Some(shift_m));
                    upload_frames_into(self.stream, &h2, dev_in)?;
                    rb.out_conv.forward_clip_into(self.stream, dev_in, dev_out, h, w, tmp)?;
                    download_frames_into(self.stream, dev_out, host_tmp, c, h, w)?;
                    cur_h.par_iter_mut().zip(host_tmp.par_iter()).for_each(|(dst, src)| {
                        for i in 0..dst.len() {
                            dst[i] += src[i];
                        }
                    });
                }
                UpBlock::Temp(tc) => {
                    let hn = clip_group_norm_silu_host(&cur_h, c, hw, &tc.norm, None, None);
                    let pad = (tc.kt / 2) as isize;
                    let dw_out: Vec<Vec<f32>> = (0..n_t)
                        .into_par_iter()
                        .map(|t| {
                            let mut fr = vec![0.0f32; c * hw];
                            for ch in 0..c {
                                let b = tc.dw_b[ch];
                                let dsl = &mut fr[ch * hw..(ch + 1) * hw];
                                dsl.fill(b);
                                for dt in 0..tc.kt {
                                    let st = t as isize + (dt as isize - pad);
                                    if st < 0 || st >= n_t as isize {
                                        continue;
                                    }
                                    let wt = tc.dw_w[ch * tc.kt + dt];
                                    let ssl = &hn[st as usize][ch * hw..(ch + 1) * hw];
                                    for i in 0..hw {
                                        dsl[i] += ssl[i] * wt;
                                    }
                                }
                            }
                            fr
                        })
                        .collect();
                    upload_frames_into(self.stream, &dw_out, dev_in)?;
                    tc.pw_conv.forward_clip_into(self.stream, dev_in, dev_out, h, w, tmp)?;
                    download_frames_into(self.stream, dev_out, host_tmp, c, h, w)?;
                    cur_h.par_iter_mut().zip(host_tmp.par_iter()).for_each(|(dst, src)| {
                        for i in 0..dst.len() {
                            dst[i] += src[i];
                        }
                    });
                }
            }
        }
        Ok(cur_h)
    }

    pub fn upscale_latents(
        &self,
        latents: &[f32],
        f_lat: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
    ) -> Result<Vec<f32>> {
        let c_in = 24usize;
        let hw_in = h_in * w_in;
        let frames_in: Vec<Vec<f32>> = (0..f_lat)
            .into_par_iter()
            .map(|t| {
                let mut fr = vec![0.0f32; c_in * hw_in];
                for ch in 0..c_in {
                    let m = H3_LATENTS_MEAN[ch];
                    let inv_s = 1.0f32 / H3_LATENTS_STD[ch];
                    let src_off = (ch * f_lat + t) * hw_in;
                    let dst_off = ch * hw_in;
                    for i in 0..hw_in {
                        fr[dst_off + i] = (latents[src_off + i] - m) * inv_s;
                    }
                }
                fr
            })
            .collect();
        let scale = ((w_out as f32) / (w_in as f32) + (h_out as f32) / (h_in as f32)) * 0.5;
        let emb = self.compute_emb(scale - 1.0);
        let max_bytes = self.channels * h_out.max(h_in) * w_out.max(w_in) * 4;
        let mut tmp = dev_alloc(max_bytes)?;
        let mut dev_in: Vec<DevBuf> = (0..f_lat).map(|_| dev_alloc(max_bytes)).collect::<Result<Vec<_>>>()?;
        let mut dev_out: Vec<DevBuf> = (0..f_lat).map(|_| dev_alloc(max_bytes)).collect::<Result<Vec<_>>>()?;
        let mut host_tmp: Vec<Vec<f32>> = Vec::new();
        upload_frames_into(self.stream, &frames_in, &mut dev_in)?;
        self.conv_in.forward_clip_into(self.stream, &dev_in, &mut dev_out, h_in, w_in, &mut tmp)?;
        let mut x_h = Vec::new();
        download_frames_into(self.stream, &dev_out, &mut x_h, self.channels, h_in, w_in)?;
        let x_h = self.run_blocks(&self.in_blocks, x_h, h_in, w_in, &emb, &mut tmp, &mut dev_in, &mut dev_out, &mut host_tmp)?;
        let x_h = bilinear_resize_frames(&x_h, self.channels, h_in, w_in, h_out, w_out);
        let x_h = self.run_blocks(&self.out_blocks, x_h, h_out, w_out, &emb, &mut tmp, &mut dev_in, &mut dev_out, &mut host_tmp)?;
        let hw_out = h_out * w_out;
        let x_norm = clip_group_norm_silu_host(&x_h, self.channels, hw_out, &self.norm_out, None, None);
        upload_frames_into(self.stream, &x_norm, &mut dev_in)?;
        self.conv_out.forward_clip_into(self.stream, &dev_in, &mut dev_out, h_out, w_out, &mut tmp)?;
        let mut out_h = Vec::new();
        download_frames_into(self.stream, &dev_out, &mut out_h, c_in, h_out, w_out)?;
        let mut out_lat = vec![0.0f32; c_in * f_lat * hw_out];
        for t in 0..f_lat {
            for ch in 0..c_in {
                let m = H3_LATENTS_MEAN[ch];
                let s = H3_LATENTS_STD[ch];
                let src_off = ch * hw_out;
                let dst_off = (ch * f_lat + t) * hw_out;
                for i in 0..hw_out {
                    out_lat[dst_off + i] = out_h[t][src_off + i] * s + m;
                }
            }
        }
        Ok(out_lat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_resize_preserves_constant_field() {
        let fr = vec![vec![3.25f32; 2 * 4 * 6], vec![-1.5f32; 2 * 4 * 6]];
        let out = bilinear_resize_frames(&fr, 2, 4, 6, 8, 12);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].len(), 2 * 8 * 12);
        assert!(out[0].iter().all(|&v| (v - 3.25).abs() < 1e-5));
        assert!(out[1].iter().all(|&v| (v + 1.5).abs() < 1e-5));
    }

    #[test]
    fn clip_group_norm_silu_mod_matches_exact() {
        let fr = vec![vec![0.0f32, 2.0, 4.0, 6.0]];
        let gn = GroupNormParams { w: vec![1.0, 1.0], b: vec![0.0, 0.0], groups: 1, eps: 1e-5 };
        let sc = vec![0.5, 0.5];
        let sh = vec![0.25, 0.25];
        let out = clip_group_norm_silu_host(&fr, 2, 2, &gn, Some(&sc), Some(&sh));
        let mean = 3.0f32;
        let inv = 1.0f32 / (5.0f32 + 1e-5).sqrt();
        for (i, &x) in fr[0].iter().enumerate() {
            let expected = silu(((x - mean) * inv) * 1.5 + 0.25);
            assert!((out[0][i] - expected).abs() < 1e-5);
        }
    }
}
