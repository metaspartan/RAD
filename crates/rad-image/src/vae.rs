use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_to_host, upload_f32, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::sync::Mutex;
use crate::config::VaeConfig;

struct VaeScratch {
    a: Option<DevBuf>,
    b: Option<DevBuf>,
    c: Option<DevBuf>,
    d: Option<DevBuf>,
    e: Option<DevBuf>,
}

impl VaeScratch {
    fn new() -> Self {
        Self { a: None, b: None, c: None, d: None, e: None }
    }

    fn ensure(slot: &mut Option<DevBuf>, bytes: usize) -> Result<*mut f32> {
        let need = bytes.max(16);
        let realloc = match slot {
            Some(b) => b.len < need,
            None => true,
        };
        if realloc {
            *slot = Some(dev_alloc(need)?);
        }
        Ok(slot.as_ref().unwrap().ptr as *mut f32)
    }

    fn swap_ac(&mut self) {
        std::mem::swap(&mut self.a, &mut self.c);
    }
}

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

    fn out_dims(&self, hin: usize, win: usize, stride: usize, pad: usize) -> (usize, usize) {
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
        (hout, wout)
    }

    fn forward_into(&self, s: HipStream, x: *const f32, out: *mut f32, hin: usize, win: usize, stride: usize, pad: usize) -> Result<(usize, usize)> {
        let (hout, wout) = self.out_dims(hin, win, stride, pad);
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
                anyhow::bail!("rad_vae_conv2d failed rc={rc}");
            }
        }
        Ok((hout, wout))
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

    fn forward_into(&self, s: HipStream, x: *const f32, out: *mut f32, c: usize, h: usize, w: usize, groups: usize, do_silu: bool) -> Result<()> {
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
                groups as i32,
                1e-6,
                if do_silu { 1 } else { 0 },
            );
            if rc != 0 {
                anyhow::bail!("rad_vae_groupnorm_silu failed rc={rc}");
            }
        }
        Ok(())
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

    fn forward_scratch(&self, s: HipStream, sc: &mut VaeScratch, c: usize, h: usize, w: usize, groups: usize) -> Result<usize> {
        let c1 = self.conv1.cout;
        let cout = self.conv2.cout;
        let hw = h * w;
        let max_b = c.max(c1).max(cout) * hw * 4;
        let max_c = c1.max(cout) * hw * 4;
        let p_b = VaeScratch::ensure(&mut sc.b, max_b)?;
        let p_c = VaeScratch::ensure(&mut sc.c, max_c)?;
        let p_a = sc.a.as_ref().unwrap().ptr as *const f32;
        self.norm1.forward_into(s, p_a, p_b, c, h, w, groups, true)?;
        self.conv1.forward_into(s, p_b, p_c, h, w, 1, 1)?;
        self.norm2.forward_into(s, p_c, p_b, c1, h, w, groups, true)?;
        self.conv2.forward_into(s, p_b, p_c, h, w, 1, 1)?;
        if let Some(ref sh) = self.shortcut {
            sh.forward_into(s, p_a, p_b, h, w, 1, 0)?;
            unsafe {
                ops::rad_vec_add(s, p_b, p_c, p_c, (cout * hw) as i32);
            }
        } else {
            unsafe {
                ops::rad_vec_add(s, p_a, p_c, p_c, (cout * hw) as i32);
            }
        }
        std::mem::swap(&mut sc.a, &mut sc.c);
        Ok(cout)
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

    fn forward_scratch(&self, s: HipStream, sc: &mut VaeScratch, c: usize, h: usize, w: usize, groups: usize) -> Result<()> {
        let hw = h * w;
        let bytes = c * hw * 4;
        let p_b = VaeScratch::ensure(&mut sc.b, bytes)?;
        let p_c = VaeScratch::ensure(&mut sc.c, bytes)?;
        let p_d = VaeScratch::ensure(&mut sc.d, bytes)?;
        let p_e = VaeScratch::ensure(&mut sc.e, bytes)?;
        let p_a = sc.a.as_ref().unwrap().ptr as *const f32;
        self.gn.forward_into(s, p_a, p_b, c, h, w, groups, false)?;
        self.to_q.forward_into(s, p_b, p_c, h, w, 1, 0)?;
        self.to_k.forward_into(s, p_b, p_d, h, w, 1, 0)?;
        self.to_v.forward_into(s, p_b, p_e, h, w, 1, 0)?;
        unsafe {
            ops_ext::rad_vae_mid_attn(s, p_c, p_d, p_e, p_b, c as i32, hw as i32);
        }
        self.to_out.forward_into(s, p_b, p_c, h, w, 1, 0)?;
        unsafe {
            ops::rad_vec_add(s, p_a, p_c, p_c, (c * hw) as i32);
        }
        std::mem::swap(&mut sc.a, &mut sc.c);
        Ok(())
    }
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
    bn_mean: Option<DevBuf>,
    bn_var: Option<DevBuf>,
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
    scratch: Mutex<VaeScratch>,
}

impl Flux2Vae {
    pub fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let mut cfg = VaeConfig::from_dir(src.base_dir());
        let bn_mean = if src.has_tensor("bn.running_mean") {
            Some(src.load_f32_dev("bn.running_mean")?)
        } else {
            None
        };
        let bn_var = if src.has_tensor("bn.running_var") {
            Some(src.load_f32_dev("bn.running_var")?)
        } else {
            None
        };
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
        if dec_conv_in.cin > 0 && dec_conv_in.cin != cfg.latent_channels {
            cfg.latent_channels = dec_conv_in.cin;
        }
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
            scratch: Mutex::new(VaeScratch::new()),
        })
    }

    fn decode_tile_f32(&self, d_latents_seq: &DevBuf, lat_h: usize, lat_w: usize) -> Result<(Vec<f32>, usize, usize)> {
        let s = self.stream;
        let c_lat = self.cfg.latent_channels;
        let groups = self.cfg.norm_num_groups;
        let mut h = lat_h * 2;
        let mut w = lat_w * 2;
        let mut sc = self.scratch.lock().map_err(|_| anyhow::anyhow!("vae scratch lock poisoned"))?;
        let p_b = VaeScratch::ensure(&mut sc.b, c_lat * h * w * 4)?;
        if let (Some(ref bm), Some(ref bv)) = (&self.bn_mean, &self.bn_var) {
            unsafe {
                ops_ext::rad_vae_bn_unpatchify(
                    s,
                    d_latents_seq.ptr as *const f32,
                    bm.ptr as *const f32,
                    bv.ptr as *const f32,
                    p_b,
                    c_lat as i32,
                    lat_h as i32,
                    lat_w as i32,
                    self.cfg.batch_norm_eps,
                );
            }
        } else {
            let mut seq_host = vec![0.0f32; lat_h * lat_w * c_lat * 4];
            let raw = unsafe { std::slice::from_raw_parts_mut(seq_host.as_mut_ptr() as *mut u8, seq_host.len() * 4) };
            dev_copy_to_host(d_latents_seq, raw)?;
            let mut chw = vec![0.0f32; c_lat * h * w];
            let inv_sf = 1.0f32 / self.cfg.scaling_factor;
            let sh = self.cfg.shift_factor;
            let hw = h * w;
            for py in 0..lat_h {
                for px in 0..lat_w {
                    let tok = &seq_host[(py * lat_w + px) * (c_lat * 4)..(py * lat_w + px + 1) * (c_lat * 4)];
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let y = py * 2 + dy;
                            let x = px * 2 + dx;
                            let sp = y * w + x;
                            let base = (dy * 2 + dx) * c_lat;
                            for ch in 0..c_lat {
                                chw[ch * hw + sp] = tok[base + ch] * inv_sf + sh;
                            }
                        }
                    }
                }
            }
            let raw_chw = unsafe { std::slice::from_raw_parts(chw.as_ptr() as *const u8, chw.len() * 4) };
            rad_core::weights::dev_copy_from(sc.b.as_mut().unwrap(), raw_chw, Some(s))?;
        }
        let z_in = if let Some(ref pqc) = self.post_quant_conv {
            let p_c = VaeScratch::ensure(&mut sc.c, pqc.cout * h * w * 4)?;
            pqc.forward_into(s, p_b, p_c, h, w, 1, 0)?;
            p_c as *const f32
        } else {
            p_b as *const f32
        };
        let mut c = self.dec_conv_in.cout;
        let p_a = VaeScratch::ensure(&mut sc.a, c * h * w * 4)?;
        self.dec_conv_in.forward_into(s, z_in, p_a, h, w, 1, 1)?;
        c = self.dec_mid_res0.forward_scratch(s, &mut sc, c, h, w, groups)?;
        self.dec_mid_attn.forward_scratch(s, &mut sc, c, h, w, groups)?;
        c = self.dec_mid_res1.forward_scratch(s, &mut sc, c, h, w, groups)?;

        for up in &self.dec_ups {
            for res in &up.resnets {
                c = res.forward_scratch(s, &mut sc, c, h, w, groups)?;
            }
            if let Some(ref conv) = up.upsample {
                let nh = h * 2;
                let nw = w * 2;
                let p_up = VaeScratch::ensure(&mut sc.b, c * nh * nw * 4)?;
                let p_cur = sc.a.as_ref().unwrap().ptr as *const f32;
                unsafe {
                    ops_ext::rad_vae_upsample2x(s, p_cur, p_up, c as i32, h as i32, w as i32);
                }
                h = nh;
                w = nw;
                let p_next = VaeScratch::ensure(&mut sc.c, conv.cout * h * w * 4)?;
                conv.forward_into(s, p_up, p_next, h, w, 1, 1)?;
                sc.swap_ac();
                c = conv.cout;
            }
        }

        let p_norm = VaeScratch::ensure(&mut sc.b, c * h * w * 4)?;
        let p_cur = sc.a.as_ref().unwrap().ptr as *const f32;
        self.dec_norm_out.forward_into(s, p_cur, p_norm, c, h, w, groups, true)?;
        let (out_h, out_w) = self.dec_conv_out.out_dims(h, w, 1, 1);
        let p_rgb = VaeScratch::ensure(&mut sc.c, self.dec_conv_out.cout * out_h * out_w * 4)?;
        self.dec_conv_out.forward_into(s, p_norm, p_rgb, h, w, 1, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let hw = out_h * out_w;
        let mut host = vec![0.0f32; 3 * hw];
        let raw = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) };
        dev_copy_to_host(sc.c.as_ref().unwrap(), raw)?;
        Ok((host, out_h, out_w))
    }

    pub fn decode_to_rgb(&self, d_latents_seq: &DevBuf, lat_h: usize, lat_w: usize) -> Result<(Vec<u8>, usize, usize)> {
        let (host, out_h, out_w) = if lat_h <= 64 && lat_w <= 64 {
            self.decode_tile_f32(d_latents_seq, lat_h, lat_w)?
        } else {
            let c_pack = self.cfg.latent_channels * 4;
            let mut full_lat = vec![0.0f32; lat_h * lat_w * c_pack];
            let raw = unsafe { std::slice::from_raw_parts_mut(full_lat.as_mut_ptr() as *mut u8, full_lat.len() * 4) };
            dev_copy_to_host(d_latents_seq, raw)?;
            let tile = 72usize;
            let ov = 8usize;
            let step = tile - ov;
            let out_h = lat_h * 16;
            let out_w = lat_w * 16;
            let hw = out_h * out_w;
            let mut acc = vec![0.0f32; 3 * hw];
            let mut wsum = vec![0.0f32; hw];
            let starts = |total: usize| -> Vec<(usize, usize)> {
                let mut v = Vec::new();
                if total <= tile {
                    v.push((0, total));
                    return v;
                }
                let mut p = 0usize;
                loop {
                    let e = (p + tile).min(total);
                    let s = e.saturating_sub(tile);
                    v.push((s, e));
                    if e == total {
                        break;
                    }
                    p += step;
                }
                v
            };
            let ys = starts(lat_h);
            let xs = starts(lat_w);
            let fpx = (ov * 16) as f32;
            for &(ty0, ty1) in &ys {
                let th = ty1 - ty0;
                for &(tx0, tx1) in &xs {
                    let tw = tx1 - tx0;
                    let mut sub = vec![0.0f32; th * tw * c_pack];
                    for y in 0..th {
                        let s_off = ((ty0 + y) * lat_w + tx0) * c_pack;
                        let d_off = y * tw * c_pack;
                        sub[d_off..d_off + tw * c_pack].copy_from_slice(&full_lat[s_off..s_off + tw * c_pack]);
                    }
                    let d_sub = upload_f32(&sub)?;
                    let (t_chw, ph, pw) = self.decode_tile_f32(&d_sub, th, tw)?;
                    let py0 = ty0 * 16;
                    let px0 = tx0 * 16;
                    let thw = ph * pw;
                    for y in 0..ph {
                        let mut wy = 1.0f32;
                        if ty0 > 0 && (y as f32) < fpx {
                            wy = wy.min((y as f32 + 0.5) / fpx);
                        }
                        if ty1 < lat_h && ((ph - 1 - y) as f32) < fpx {
                            wy = wy.min(((ph - 1 - y) as f32 + 0.5) / fpx);
                        }
                        let gy = py0 + y;
                        for x in 0..pw {
                            let mut wx = 1.0f32;
                            if tx0 > 0 && (x as f32) < fpx {
                                wx = wx.min((x as f32 + 0.5) / fpx);
                            }
                            if tx1 < lat_w && ((pw - 1 - x) as f32) < fpx {
                                wx = wx.min(((pw - 1 - x) as f32 + 0.5) / fpx);
                            }
                            let wt = (wy * wx).max(1e-4);
                            let gi = gy * out_w + px0 + x;
                            let ti = y * pw + x;
                            wsum[gi] += wt;
                            acc[gi] += wt * t_chw[ti];
                            acc[hw + gi] += wt * t_chw[thw + ti];
                            acc[2 * hw + gi] += wt * t_chw[2 * thw + ti];
                        }
                    }
                }
            }
            for i in 0..hw {
                let inv = 1.0f32 / wsum[i].max(1e-6);
                acc[i] *= inv;
                acc[hw + i] *= inv;
                acc[2 * hw + i] *= inv;
            }
            (acc, out_h, out_w)
        };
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

        let hw = out_h * out_w;
        let mut rgb = vec![0u8; hw * 3];
        let (r_p, rest) = host.split_at(hw);
        let (g_p, b_p) = rest.split_at(hw);
        let nt = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8).max(1);
        let chunk_px = (hw + nt - 1) / nt;
        std::thread::scope(|sc| {
            for (ti, dst_chunk) in rgb.chunks_mut(chunk_px * 3).enumerate() {
                let p0 = ti * chunk_px;
                let p1 = (p0 + dst_chunk.len() / 3).min(hw);
                let rs = &r_p[p0..p1];
                let gs = &g_p[p0..p1];
                let bs = &b_p[p0..p1];
                sc.spawn(move || {
                    for (dst, ((&r, &g), &b)) in dst_chunk.chunks_exact_mut(3).zip(rs.iter().zip(gs.iter()).zip(bs.iter())) {
                        dst[0] = ((r * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        dst[1] = ((g * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        dst[2] = ((b * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                });
            }
        });
        Ok((rgb, out_w, out_h))
    }

    fn encode_tile(&self, rgb: &[u8], width: usize, height: usize) -> Result<(DevBuf, usize, usize)> {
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
        let mut sc = self.scratch.lock().map_err(|_| anyhow::anyhow!("vae scratch lock poisoned"))?;
        let (mut h, mut w) = enc_in.out_dims(height, width, 1, 1);
        let mut c = enc_in.cout;
        let p_a = VaeScratch::ensure(&mut sc.a, c * h * w * 4)?;
        enc_in.forward_into(s, x_dev.ptr as *const f32, p_a, height, width, 1, 1)?;
        for dn in &self.enc_downs {
            for res in &dn.resnets {
                c = res.forward_scratch(s, &mut sc, c, h, w, groups)?;
            }
            if let Some(ref conv) = dn.downsample {
                let (nh, nw) = conv.out_dims(h, w, 2, 0);
                let p_next = VaeScratch::ensure(&mut sc.c, conv.cout * nh * nw * 4)?;
                let p_cur = sc.a.as_ref().unwrap().ptr as *const f32;
                conv.forward_into(s, p_cur, p_next, h, w, 2, 0)?;
                sc.swap_ac();
                h = nh;
                w = nw;
                c = conv.cout;
            }
        }
        c = self.enc_mid_res0.as_ref().unwrap().forward_scratch(s, &mut sc, c, h, w, groups)?;
        self.enc_mid_attn.as_ref().unwrap().forward_scratch(s, &mut sc, c, h, w, groups)?;
        c = self.enc_mid_res1.as_ref().unwrap().forward_scratch(s, &mut sc, c, h, w, groups)?;
        let p_norm = VaeScratch::ensure(&mut sc.b, c * h * w * 4)?;
        let p_cur = sc.a.as_ref().unwrap().ptr as *const f32;
        self.enc_norm_out.as_ref().unwrap().forward_into(s, p_cur, p_norm, c, h, w, groups, true)?;
        let enc_out = self.enc_conv_out.as_ref().unwrap();
        let (mh, mw) = enc_out.out_dims(h, w, 1, 1);
        let p_mom = VaeScratch::ensure(&mut sc.c, enc_out.cout * mh * mw * 4)?;
        enc_out.forward_into(s, p_norm, p_mom, h, w, 1, 1)?;
        let q_ptr = if let Some(ref qc) = self.quant_conv {
            let p_q = VaeScratch::ensure(&mut sc.b, qc.cout * mh * mw * 4)?;
            qc.forward_into(s, p_mom, p_q, mh, mw, 1, 0)?;
            p_q as *const f32
        } else {
            p_mom as *const f32
        };
        let lat_h = mh / 2;
        let lat_w = mw / 2;
        let c_lat = self.cfg.latent_channels;
        let out_seq = dev_alloc(lat_h * lat_w * (c_lat * 4) * 4)?;
        let (Some(ref bm), Some(ref bv)) = (&self.bn_mean, &self.bn_var) else {
            anyhow::bail!("VAE encode requires bn running stats");
        };
        unsafe {
            ops_ext::rad_vae_patchify_bn(
                s,
                q_ptr,
                bm.ptr as *const f32,
                bv.ptr as *const f32,
                out_seq.ptr as *mut f32,
                c_lat as i32,
                lat_h as i32,
                lat_w as i32,
                self.cfg.batch_norm_eps,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        drop(x_dev);
        Ok((out_seq, lat_h, lat_w))
    }

    pub fn encode_rgb_to_tokens(&self, rgb: &[u8], width: usize, height: usize) -> Result<(DevBuf, usize, usize)> {
        if width <= 1024 && height <= 1024 {
            return self.encode_tile(rgb, width, height);
        }
        let tile = 1024usize;
        let ov = 128usize;
        let step = tile - ov;
        let lat_h = height / 16;
        let lat_w = width / 16;
        let c_pack = self.cfg.latent_channels * 4;
        let mut out_host = vec![0.0f32; lat_h * lat_w * c_pack];
        let starts = |total: usize| -> Vec<(usize, usize)> {
            let mut v = Vec::new();
            if total <= tile {
                v.push((0, total));
                return v;
            }
            let mut p = 0usize;
            loop {
                let e = (p + tile).min(total);
                let s = e.saturating_sub(tile);
                v.push((s, e));
                if e == total {
                    break;
                }
                p += step;
            }
            v
        };
        let ys = starts(height);
        let xs = starts(width);
        let half_ov_lat = (ov / 2) / 16;
        for &(py0, py1) in &ys {
            let ph = py1 - py0;
            for &(px0, px1) in &xs {
                let pw = px1 - px0;
                let mut sub_rgb = vec![0u8; ph * pw * 3];
                for y in 0..ph {
                    let s_off = ((py0 + y) * width + px0) * 3;
                    let d_off = y * pw * 3;
                    sub_rgb[d_off..d_off + pw * 3].copy_from_slice(&rgb[s_off..s_off + pw * 3]);
                }
                let (d_tok, tlh, tlw) = self.encode_tile(&sub_rgb, pw, ph)?;
                let mut t_host = vec![0.0f32; tlh * tlw * c_pack];
                let raw = unsafe { std::slice::from_raw_parts_mut(t_host.as_mut_ptr() as *mut u8, t_host.len() * 4) };
                dev_copy_to_host(&d_tok, raw)?;
                let ly0 = py0 / 16;
                let lx0 = px0 / 16;
                let cy0 = if py0 > 0 { half_ov_lat } else { 0 };
                let cy1 = if py1 < height { tlh - half_ov_lat } else { tlh };
                let cx0 = if px0 > 0 { half_ov_lat } else { 0 };
                let cx1 = if px1 < width { tlw - half_ov_lat } else { tlw };
                for y in cy0..cy1 {
                    let s_off = (y * tlw + cx0) * c_pack;
                    let d_off = ((ly0 + y) * lat_w + lx0 + cx0) * c_pack;
                    let len = (cx1 - cx0) * c_pack;
                    out_host[d_off..d_off + len].copy_from_slice(&t_host[s_off..s_off + len]);
                }
            }
        }
        Ok((upload_f32(&out_host)?, lat_h, lat_w))
    }
}
