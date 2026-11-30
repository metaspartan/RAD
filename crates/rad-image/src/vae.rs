use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_to_host, upload_f32, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::VaeConfig;

struct Conv2dW {
    w: DevBuf,
    b: DevBuf,
    cin: usize,
    cout: usize,
    kh: usize,
    kw: usize,
}

impl Conv2dW {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let wn = format!("{prefix}.weight");
        let bn = format!("{prefix}.bias");
        let shape = src.tensor_shape(&wn)?;
        let cout = shape[0];
        let cin = shape[1];
        let kh = shape.get(2).copied().unwrap_or(1);
        let kw = shape.get(3).copied().unwrap_or(1);
        Ok(Self {
            w: src.load_f32_dev(&wn)?,
            b: src.load_f32_dev(&bn)?,
            cin,
            cout,
            kh,
            kw,
        })
    }

    fn forward(&self, s: HipStream, x: &DevBuf, hin: usize, win: usize, stride: usize, pad: usize) -> Result<(DevBuf, usize, usize)> {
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
        let out = dev_alloc(self.cout * hout * wout * 4)?;
        unsafe {
            let rc = ops_ext::rad_vae_conv2d(
                s,
                x.ptr as *const f32,
                self.w.ptr as *const f32,
                self.b.ptr as *const f32,
                out.ptr as *mut f32,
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
                anyhow::bail!("rad_vae_conv2d failed rc={rc}");
            }
        }
        Ok((out, hout, wout))
    }
}

struct GnW {
    w: DevBuf,
    b: DevBuf,
}

impl GnW {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        Ok(Self {
            w: src.load_f32_dev(&format!("{prefix}.weight"))?,
            b: src.load_f32_dev(&format!("{prefix}.bias"))?,
        })
    }

    fn forward(&self, s: HipStream, x: &DevBuf, c: usize, h: usize, w: usize, groups: usize, do_silu: bool) -> Result<DevBuf> {
        let out = dev_alloc(c * h * w * 4)?;
        unsafe {
            let rc = ops_ext::rad_vae_groupnorm_silu(
                s,
                x.ptr as *const f32,
                self.w.ptr as *const f32,
                self.b.ptr as *const f32,
                out.ptr as *mut f32,
                c as i32,
                h as i32,
                w as i32,
                groups as i32,
                1e-6,
                if do_silu { 1 } else { 0 },
            );
            if rc != 0 {
                anyhow::bail!("rad_vae_groupnorm_silu failed rc={rc}");
            }
        }
        Ok(out)
    }
}

struct Resnet2D {
    norm1: GnW,
    conv1: Conv2dW,
    norm2: GnW,
    conv2: Conv2dW,
    shortcut: Option<Conv2dW>,
}

impl Resnet2D {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let sc_key = format!("{prefix}.conv_shortcut.weight");
        Ok(Self {
            norm1: GnW::load(src, &format!("{prefix}.norm1"))?,
            conv1: Conv2dW::load(src, &format!("{prefix}.conv1"))?,
            norm2: GnW::load(src, &format!("{prefix}.norm2"))?,
            conv2: Conv2dW::load(src, &format!("{prefix}.conv2"))?,
            shortcut: if src.has_tensor(&sc_key) {
                Some(Conv2dW::load(src, &format!("{prefix}.conv_shortcut"))?)
            } else {
                None
            },
        })
    }

    fn forward(&self, s: HipStream, x: &DevBuf, c: usize, h: usize, w: usize, groups: usize) -> Result<(DevBuf, usize)> {
        let h1 = self.norm1.forward(s, x, c, h, w, groups, true)?;
        let (h2, _, _) = self.conv1.forward(s, &h1, h, w, 1, 1)?;
        let h3 = self.norm2.forward(s, &h2, self.conv1.cout, h, w, groups, true)?;
        let (h4, _, _) = self.conv2.forward(s, &h3, h, w, 1, 1)?;
        let cout = self.conv2.cout;
        let res = if let Some(ref sc) = self.shortcut {
            let (sx, _, _) = sc.forward(s, x, h, w, 1, 0)?;
            unsafe {
                ops::ink_vec_add(s, sx.ptr as *const f32, h4.ptr as *const f32, h4.ptr as *mut f32, (cout * h * w) as i32);
                rad_hip::hipStreamSynchronize(s);
            }
            h4
        } else {
            unsafe {
                ops::ink_vec_add(s, x.ptr as *const f32, h4.ptr as *const f32, h4.ptr as *mut f32, (cout * h * w) as i32);
                rad_hip::hipStreamSynchronize(s);
            }
            h4
        };
        Ok((res, cout))
    }
}

struct MidAttn {
    gn: GnW,
    to_q: Conv2dW,
    to_k: Conv2dW,
    to_v: Conv2dW,
    to_out: Conv2dW,
}

impl MidAttn {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        Ok(Self {
            gn: GnW::load(src, &format!("{prefix}.group_norm"))?,
            to_q: Conv2dW::load(src, &format!("{prefix}.to_q"))?,
            to_k: Conv2dW::load(src, &format!("{prefix}.to_k"))?,
            to_v: Conv2dW::load(src, &format!("{prefix}.to_v"))?,
            to_out: Conv2dW::load(src, &format!("{prefix}.to_out.0"))?,
        })
    }

    fn forward(&self, s: HipStream, x: &DevBuf, c: usize, h: usize, w: usize, groups: usize) -> Result<DevBuf> {
        let hw = h * w;
        let nx = self.gn.forward(s, x, c, h, w, groups, false)?;
        let (qd, _, _) = self.to_q.forward(s, &nx, h, w, 1, 0)?;
        let (kd, _, _) = self.to_k.forward(s, &nx, h, w, 1, 0)?;
        let (vd, _, _) = self.to_v.forward(s, &nx, h, w, 1, 0)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let q_hwc = transpose_dev_chw_to_hwc(&qd, c, hw)?;
        let k_hwc = transpose_dev_chw_to_hwc(&kd, c, hw)?;
        let v_hwc = transpose_dev_chw_to_hwc(&vd, c, hw)?;
        let out_hwc = dev_alloc(c * hw * 4)?;
        unsafe {
            ops_ext::rad_vae_mid_attn(
                s,
                q_hwc.ptr as *const f32,
                k_hwc.ptr as *const f32,
                v_hwc.ptr as *const f32,
                out_hwc.ptr as *mut f32,
                c as i32,
                hw as i32,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        let out_chw = transpose_dev_hwc_to_chw(&out_hwc, c, hw)?;
        let (proj, _, _) = self.to_out.forward(s, &out_chw, h, w, 1, 0)?;
        unsafe {
            ops::ink_vec_add(s, x.ptr as *const f32, proj.ptr as *const f32, proj.ptr as *mut f32, (c * hw) as i32);
            rad_hip::hipStreamSynchronize(s);
        }
        Ok(proj)
    }
}

fn transpose_dev_chw_to_hwc(src: &DevBuf, c: usize, hw: usize) -> Result<DevBuf> {
    let mut host = vec![0.0f32; c * hw];
    let raw = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) };
    dev_copy_to_host(src, raw)?;
    let mut out = vec![0.0f32; c * hw];
    for ch in 0..c {
        let base = ch * hw;
        for sp in 0..hw {
            out[sp * c + ch] = host[base + sp];
        }
    }
    upload_f32(&out)
}

fn transpose_dev_hwc_to_chw(src: &DevBuf, c: usize, hw: usize) -> Result<DevBuf> {
    let mut host = vec![0.0f32; c * hw];
    let raw = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) };
    dev_copy_to_host(src, raw)?;
    let mut out = vec![0.0f32; c * hw];
    for sp in 0..hw {
        let base = sp * c;
        for ch in 0..c {
            out[ch * hw + sp] = host[base + ch];
        }
    }
    upload_f32(&out)
}

struct UpBlock {
    resnets: Vec<Resnet2D>,
    upsample: Option<Conv2dW>,
}

struct DownBlock {
    resnets: Vec<Resnet2D>,
    downsample: Option<Conv2dW>,
}

pub struct Flux2Vae {
    pub cfg: VaeConfig,
    bn_mean: DevBuf,
    bn_var: DevBuf,
    post_quant_conv: Option<Conv2dW>,
    quant_conv: Option<Conv2dW>,
    dec_conv_in: Conv2dW,
    dec_mid_res0: Resnet2D,
    dec_mid_attn: MidAttn,
    dec_mid_res1: Resnet2D,
    dec_ups: Vec<UpBlock>,
    dec_norm_out: GnW,
    dec_conv_out: Conv2dW,
    enc_conv_in: Option<Conv2dW>,
    enc_downs: Vec<DownBlock>,
    enc_mid_res0: Option<Resnet2D>,
    enc_mid_attn: Option<MidAttn>,
    enc_mid_res1: Option<Resnet2D>,
    enc_norm_out: Option<GnW>,
    enc_conv_out: Option<Conv2dW>,
    stream: HipStream,
}

impl Flux2Vae {
    pub fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let cfg = VaeConfig::from_dir(src.base_dir());
        let bn_mean = src.load_f32_dev("bn.running_mean")?;
        let bn_var = src.load_f32_dev("bn.running_var")?;
        let post_quant_conv = if src.has_tensor("post_quant_conv.weight") {
            Some(Conv2dW::load(&src, "post_quant_conv")?)
        } else {
            None
        };
        let quant_conv = if src.has_tensor("quant_conv.weight") {
            Some(Conv2dW::load(&src, "quant_conv")?)
        } else {
            None
        };
        let dec_conv_in = Conv2dW::load(&src, "decoder.conv_in")?;
        let dec_mid_res0 = Resnet2D::load(&src, "decoder.mid_block.resnets.0")?;
        let dec_mid_attn = MidAttn::load(&src, "decoder.mid_block.attentions.0")?;
        let dec_mid_res1 = Resnet2D::load(&src, "decoder.mid_block.resnets.1")?;
        let mut dec_ups = Vec::new();
        for bi in 0..cfg.block_out_channels.len() {
            let mut resnets = Vec::new();
            for ri in 0..(cfg.layers_per_block + 1) {
                let p = format!("decoder.up_blocks.{bi}.resnets.{ri}");
                if src.has_tensor(&format!("{p}.conv1.weight")) {
                    resnets.push(Resnet2D::load(&src, &p)?);
                }
            }
            let up_p = format!("decoder.up_blocks.{bi}.upsamplers.0.conv");
            let upsample = if src.has_tensor(&format!("{up_p}.weight")) {
                Some(Conv2dW::load(&src, &up_p)?)
            } else {
                None
            };
            dec_ups.push(UpBlock { resnets, upsample });
        }
        let dec_norm_out = GnW::load(&src, "decoder.conv_norm_out")?;
        let dec_conv_out = Conv2dW::load(&src, "decoder.conv_out")?;

        let has_enc = src.has_tensor("encoder.conv_in.weight");
        let mut enc_downs = Vec::new();
        if has_enc {
            for bi in 0..cfg.block_out_channels.len() {
                let mut resnets = Vec::new();
                for ri in 0..cfg.layers_per_block {
                    let p = format!("encoder.down_blocks.{bi}.resnets.{ri}");
                    if src.has_tensor(&format!("{p}.conv1.weight")) {
                        resnets.push(Resnet2D::load(&src, &p)?);
                    }
                }
                let dn_p = format!("encoder.down_blocks.{bi}.downsamplers.0.conv");
                let downsample = if src.has_tensor(&format!("{dn_p}.weight")) {
                    Some(Conv2dW::load(&src, &dn_p)?)
                } else {
                    None
                };
                enc_downs.push(DownBlock { resnets, downsample });
            }
        }

        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }

        Ok(Self {
            cfg,
            bn_mean,
            bn_var,
            post_quant_conv,
            quant_conv,
            dec_conv_in,
            dec_mid_res0,
            dec_mid_attn,
            dec_mid_res1,
            dec_ups,
            dec_norm_out,
            dec_conv_out,
            enc_conv_in: if has_enc { Some(Conv2dW::load(&src, "encoder.conv_in")?) } else { None },
            enc_downs,
            enc_mid_res0: if has_enc { Some(Resnet2D::load(&src, "encoder.mid_block.resnets.0")?) } else { None },
            enc_mid_attn: if has_enc { Some(MidAttn::load(&src, "encoder.mid_block.attentions.0")?) } else { None },
            enc_mid_res1: if has_enc { Some(Resnet2D::load(&src, "encoder.mid_block.resnets.1")?) } else { None },
            enc_norm_out: if has_enc { Some(GnW::load(&src, "encoder.conv_norm_out")?) } else { None },
            enc_conv_out: if has_enc { Some(Conv2dW::load(&src, "encoder.conv_out")?) } else { None },
            stream,
        })
    }

    pub fn decode_to_rgb(&self, d_latents_seq: &DevBuf, lat_h: usize, lat_w: usize) -> Result<(Vec<u8>, usize, usize)> {
        let s = self.stream;
        let c_lat = self.cfg.latent_channels;
        let groups = self.cfg.norm_num_groups;
        let mut h = lat_h * 2;
        let mut w = lat_w * 2;
        let z_unpatch = dev_alloc(c_lat * h * w * 4)?;
        unsafe {
            ops_ext::rad_vae_bn_unpatchify(
                s,
                d_latents_seq.ptr as *const f32,
                self.bn_mean.ptr as *const f32,
                self.bn_var.ptr as *const f32,
                z_unpatch.ptr as *mut f32,
                c_lat as i32,
                lat_h as i32,
                lat_w as i32,
                self.cfg.batch_norm_eps,
            );
        }
        let z_post = if let Some(ref pqc) = self.post_quant_conv {
            let r = pqc.forward(s, &z_unpatch, h, w, 1, 0)?.0;
            unsafe { rad_hip::hipStreamSynchronize(s) };
            r
        } else {
            unsafe { rad_hip::hipStreamSynchronize(s) };
            z_unpatch
        };
        let (mut cur, _, _) = self.dec_conv_in.forward(s, &z_post, h, w, 1, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut c = self.dec_conv_in.cout;
        (cur, c) = self.dec_mid_res0.forward(s, &cur, c, h, w, groups)?;
        cur = self.dec_mid_attn.forward(s, &cur, c, h, w, groups)?;
        (cur, c) = self.dec_mid_res1.forward(s, &cur, c, h, w, groups)?;

        for up in &self.dec_ups {
            for res in &up.resnets {
                (cur, c) = res.forward(s, &cur, c, h, w, groups)?;
            }
            if let Some(ref conv) = up.upsample {
                let up_buf = dev_alloc(c * (h * 2) * (w * 2) * 4)?;
                unsafe {
                    ops_ext::rad_vae_upsample2x(s, cur.ptr as *const f32, up_buf.ptr as *mut f32, c as i32, h as i32, w as i32);
                }
                h *= 2;
                w *= 2;
                let (next_cur, _, _) = conv.forward(s, &up_buf, h, w, 1, 1)?;
                unsafe { rad_hip::hipStreamSynchronize(s) };
                cur = next_cur;
                c = conv.cout;
            }
        }

        let norm_out = self.dec_norm_out.forward(s, &cur, c, h, w, groups, true)?;
        let (rgb_dev, out_h, out_w) = self.dec_conv_out.forward(s, &norm_out, h, w, 1, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let hw = out_h * out_w;
        let mut host = vec![0.0f32; 3 * hw];
        let raw = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) };
        dev_copy_to_host(&rgb_dev, raw)?;
        if std::env::var_os("RAD_FLUX_DEBUG").is_some() {
            let (mut mn, mut mx, mut sq, mut na) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64, 0usize);
            for &x in &host {
                if !x.is_finite() { na += 1; continue; }
                if x < mn { mn = x; }
                if x > mx { mx = x; }
                sq += (x as f64) * (x as f64);
            }
            eprintln!("[flux3-dbg] vae_rgb min={:.4} max={:.4} rms={:.4} nan={}", mn, mx, (sq / host.len().max(1) as f64).sqrt(), na);
        }

        let mut rgb = vec![0u8; hw * 3];
        for i in 0..hw {
            for ch in 0..3 {
                let v = (host[ch * hw + i] * 0.5 + 0.5).clamp(0.0, 1.0);
                rgb[i * 3 + ch] = (v * 255.0 + 0.5) as u8;
            }
        }
        Ok((rgb, out_w, out_h))
    }

    pub fn encode_rgb_to_tokens(&self, rgb: &[u8], width: usize, height: usize) -> Result<(DevBuf, usize, usize)> {
        let enc_in = self.enc_conv_in.as_ref().ok_or_else(|| anyhow::anyhow!("VAE has no encoder weights"))?;
        let s = self.stream;
        let groups = self.cfg.norm_num_groups;
        let hw = width * height;
        let mut chw = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            for ch in 0..3 {
                chw[ch * hw + i] = (rgb[i * 3 + ch] as f32) / 127.5 - 1.0;
            }
        }
        let x_dev = upload_f32(&chw)?;
        let (mut cur, mut h, mut w) = enc_in.forward(s, &x_dev, height, width, 1, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut c = enc_in.cout;
        for dn in &self.enc_downs {
            for res in &dn.resnets {
                (cur, c) = res.forward(s, &cur, c, h, w, groups)?;
            }
            if let Some(ref conv) = dn.downsample {
                let (next_cur, nh, nw) = conv.forward(s, &cur, h, w, 2, 0)?;
                unsafe { rad_hip::hipStreamSynchronize(s) };
                cur = next_cur;
                h = nh;
                w = nw;
                c = conv.cout;
            }
        }
        (cur, c) = self.enc_mid_res0.as_ref().unwrap().forward(s, &cur, c, h, w, groups)?;
        cur = self.enc_mid_attn.as_ref().unwrap().forward(s, &cur, c, h, w, groups)?;
        (cur, c) = self.enc_mid_res1.as_ref().unwrap().forward(s, &cur, c, h, w, groups)?;
        let enc_norm = self.enc_norm_out.as_ref().unwrap().forward(s, &cur, c, h, w, groups, true)?;
        let (moments, mh, mw) = self.enc_conv_out.as_ref().unwrap().forward(s, &enc_norm, h, w, 1, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let q_out = if let Some(ref qc) = self.quant_conv {
            let r = qc.forward(s, &moments, mh, mw, 1, 0)?.0;
            unsafe { rad_hip::hipStreamSynchronize(s) };
            r
        } else {
            moments
        };
        let lat_h = mh / 2;
        let lat_w = mw / 2;
        let c_lat = self.cfg.latent_channels;
        let out_seq = dev_alloc(lat_h * lat_w * (c_lat * 4) * 4)?;
        unsafe {
            ops_ext::rad_vae_patchify_bn(
                s,
                q_out.ptr as *const f32,
                self.bn_mean.ptr as *const f32,
                self.bn_var.ptr as *const f32,
                out_seq.ptr as *mut f32,
                c_lat as i32,
                lat_h as i32,
                lat_w as i32,
                self.cfg.batch_norm_eps,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        Ok((out_seq, lat_h, lat_w))
    }
}
