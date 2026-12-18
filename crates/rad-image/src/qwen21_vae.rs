use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_to_host, upload_f32, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::sync::Mutex;

const DEFAULT_MEAN: [f32; 64] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
];

const DEFAULT_STD: [f32; 64] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
];

struct Q21Scratch {
    a: Option<DevBuf>,
    b: Option<DevBuf>,
    c: Option<DevBuf>,
    copy: Option<DevBuf>,
}

impl Q21Scratch {
    fn new() -> Self {
        Self { a: None, b: None, c: None, copy: None }
    }

    fn ensure(slot: &mut Option<DevBuf>, bytes: usize) -> Result<*mut f32> {
        let need = bytes.max(16);
        let realloc = match slot {
            Some(b) => b.len < need,
            None => true,
        };
        if realloc {
            *slot = None;
            *slot = Some(dev_alloc(need)?);
        }
        Ok(slot.as_ref().unwrap().ptr as *mut f32)
    }

    fn swap_ac(&mut self) {
        std::mem::swap(&mut self.a, &mut self.c);
    }
}

struct Q21Conv {
    w: DevBuf,
    b: DevBuf,
    cin: usize,
    cout: usize,
    kh: usize,
    kw: usize,
}

impl Q21Conv {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let wn = format!("{prefix}.weight");
        let bn = format!("{prefix}.bias");
        let sh = src.tensor_shape(&wn)?;
        let cout = sh[0];
        let cin = sh[1];
        let (kh, kw) = if sh.len() == 5 {
            (sh[3], sh[4])
        } else {
            (sh.get(2).copied().unwrap_or(1), sh.get(3).copied().unwrap_or(1))
        };
        Ok(Self {
            w: src.load_f32_dev(&wn)?,
            b: src.load_f32_dev(&bn)?,
            cin,
            cout,
            kh,
            kw,
        })
    }

    fn forward_into(&self, s: HipStream, x: *const f32, out: *mut f32, h: usize, w: usize, pad: usize) -> Result<()> {
        let hout = h + 2 * pad - self.kh + 1;
        let wout = w + 2 * pad - self.kw + 1;
        unsafe {
            let rc = ops_ext::rad_vae_conv2d(
                s,
                x,
                self.w.ptr as *const f32,
                self.b.ptr as *const f32,
                out,
                self.cin as i32,
                self.cout as i32,
                h as i32,
                w as i32,
                hout as i32,
                wout as i32,
                self.kh as i32,
                self.kw as i32,
                1,
                pad as i32,
            );
            if rc != 0 {
                anyhow::bail!("qwen21 vae conv2d failed rc={rc}");
            }
        }
        Ok(())
    }
}

struct Q21ResBlock {
    norm1: DevBuf,
    conv1: Q21Conv,
    norm2: DevBuf,
    conv2: Q21Conv,
    shortcut: Option<Q21Conv>,
}

impl Q21ResBlock {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let sc_key = format!("{prefix}.conv_shortcut.weight");
        Ok(Self {
            norm1: src.load_f32_dev(&format!("{prefix}.norm1.gamma"))?,
            conv1: Q21Conv::load(src, &format!("{prefix}.conv1"))?,
            norm2: src.load_f32_dev(&format!("{prefix}.norm2.gamma"))?,
            conv2: Q21Conv::load(src, &format!("{prefix}.conv2"))?,
            shortcut: if src.has_tensor(&sc_key) {
                Some(Q21Conv::load(src, &format!("{prefix}.conv_shortcut"))?)
            } else {
                None
            },
        })
    }

    fn forward_scratch(&self, s: HipStream, sc: &mut Q21Scratch, c: usize, h: usize, w: usize) -> Result<usize> {
        let c1 = self.conv1.cout;
        let cout = self.conv2.cout;
        let hw = h * w;
        let p_b = Q21Scratch::ensure(&mut sc.b, c.max(c1).max(cout) * hw * 4)?;
        let p_c = Q21Scratch::ensure(&mut sc.c, c1.max(cout) * hw * 4)?;
        let p_a = sc.a.as_ref().unwrap().ptr as *const f32;
        unsafe {
            ops_ext::rad_vae_rmsnorm_silu(s, p_a, self.norm1.ptr as *const f32, p_b, c as i32, h as i32, w as i32, 1);
        }
        self.conv1.forward_into(s, p_b, p_c, h, w, 1)?;
        unsafe {
            ops_ext::rad_vae_rmsnorm_silu(s, p_c, self.norm2.ptr as *const f32, p_b, c1 as i32, h as i32, w as i32, 1);
        }
        self.conv2.forward_into(s, p_b, p_c, h, w, 1)?;
        if let Some(ref sh) = self.shortcut {
            sh.forward_into(s, p_a, p_b, h, w, 0)?;
            unsafe {
                ops::rad_vec_add(s, p_b, p_c, p_c, (cout * hw) as i32);
            }
        } else {
            unsafe {
                ops::rad_vec_add(s, p_a, p_c, p_c, (cout * hw) as i32);
            }
        }
        sc.swap_ac();
        Ok(cout)
    }
}

struct Q21MidAttn {
    norm: DevBuf,
    to_qkv: Q21Conv,
    proj: Q21Conv,
}

impl Q21MidAttn {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        Ok(Self {
            norm: src.load_f32_dev(&format!("{prefix}.norm.gamma"))?,
            to_qkv: Q21Conv::load(src, &format!("{prefix}.to_qkv"))?,
            proj: Q21Conv::load(src, &format!("{prefix}.proj"))?,
        })
    }

    fn forward_scratch(&self, s: HipStream, sc: &mut Q21Scratch, c: usize, h: usize, w: usize) -> Result<()> {
        let hw = h * w;
        let p_b = Q21Scratch::ensure(&mut sc.b, c * hw * 4)?;
        let p_c = Q21Scratch::ensure(&mut sc.c, 3 * c * hw * 4)?;
        let p_a = sc.a.as_ref().unwrap().ptr as *const f32;
        unsafe {
            ops_ext::rad_vae_rmsnorm_silu(s, p_a, self.norm.ptr as *const f32, p_b, c as i32, h as i32, w as i32, 0);
        }
        self.to_qkv.forward_into(s, p_b, p_c, h, w, 0)?;
        unsafe {
            let q = p_c as *const f32;
            let k = p_c.add(c * hw) as *const f32;
            let v = p_c.add(2 * c * hw) as *const f32;
            ops_ext::rad_vae_mid_attn(s, q, k, v, p_b, c as i32, hw as i32);
        }
        self.proj.forward_into(s, p_b, p_c, h, w, 0)?;
        unsafe {
            ops::rad_vec_add(s, p_a, p_c, p_c, (c * hw) as i32);
        }
        sc.swap_ac();
        Ok(())
    }
}

struct Q21UpBlock {
    in_dim: usize,
    out_dim: usize,
    resnets: Vec<Q21ResBlock>,
    upsample: Option<Q21Conv>,
    factor_t: usize,
}

pub struct Qwen21Vae {
    pub z_dim: usize,
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
    post_quant_conv: Q21Conv,
    dec_conv_in: Q21Conv,
    dec_mid_res0: Q21ResBlock,
    dec_mid_attn: Q21MidAttn,
    dec_mid_res1: Q21ResBlock,
    dec_ups: Vec<Q21UpBlock>,
    dec_norm_out: DevBuf,
    dec_conv_out: Q21Conv,
    stream: HipStream,
    scratch: Mutex<Q21Scratch>,
}

impl Qwen21Vae {
    pub fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let mut latents_mean = DEFAULT_MEAN.to_vec();
        let mut latents_std = DEFAULT_STD.to_vec();
        let mut z_dim = 64usize;
        let cfg_p = src.base_dir().join("config.json");
        if let Ok(raw) = std::fs::read_to_string(cfg_p) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(z) = v["z_dim"].as_u64() { z_dim = z as usize; }
                if let Some(arr) = v["latents_mean"].as_array() {
                    let vals: Vec<f32> = arr.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
                    if vals.len() == z_dim { latents_mean = vals; }
                }
                if let Some(arr) = v["latents_std"].as_array() {
                    let vals: Vec<f32> = arr.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
                    if vals.len() == z_dim { latents_std = vals; }
                }
            }
        }
        let post_quant_conv = Q21Conv::load(&src, "post_quant_conv")?;
        if post_quant_conv.cin != z_dim {
            z_dim = post_quant_conv.cin;
        }
        if latents_mean.len() != z_dim {
            const WAN16_MEAN: [f32; 16] = [
                -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
            ];
            const WAN16_STD: [f32; 16] = [
                2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
            ];
            if z_dim == 16 {
                latents_mean = WAN16_MEAN.to_vec();
                latents_std = WAN16_STD.to_vec();
            } else {
                latents_mean.resize(z_dim, 0.0);
                latents_std.resize(z_dim, 1.0);
            }
        }
        let dec_conv_in = Q21Conv::load(&src, "decoder.conv_in")?;
        let dec_mid_res0 = Q21ResBlock::load(&src, "decoder.mid_block.resnets.0")?;
        let dec_mid_attn = Q21MidAttn::load(&src, "decoder.mid_block.attentions.0")?;
        let dec_mid_res1 = Q21ResBlock::load(&src, "decoder.mid_block.resnets.1")?;

        let mut dec_ups = Vec::new();
        let mut bi = 0usize;
        while src.has_tensor(&format!("decoder.up_blocks.{bi}.resnets.0.conv1.weight")) {
            let mut resnets = Vec::new();
            let mut ri = 0usize;
            while src.has_tensor(&format!("decoder.up_blocks.{bi}.resnets.{ri}.conv1.weight")) {
                resnets.push(Q21ResBlock::load(&src, &format!("decoder.up_blocks.{bi}.resnets.{ri}"))?);
                ri += 1;
            }
            let in_dim = resnets[0].conv1.cin;
            let out_dim = resnets.last().unwrap().conv2.cout;
            let up_p = format!("decoder.up_blocks.{bi}.upsampler.resample.1");
            let upsample = if src.has_tensor(&format!("{up_p}.weight")) {
                Some(Q21Conv::load(&src, &up_p)?)
            } else {
                None
            };
            let factor_t = if src.has_tensor(&format!("decoder.up_blocks.{bi}.upsampler.time_conv.weight")) { 2 } else { 1 };
            dec_ups.push(Q21UpBlock { in_dim, out_dim, resnets, upsample, factor_t });
            bi += 1;
        }
        let dec_norm_out = src.load_f32_dev("decoder.norm_out.gamma")?;
        let dec_conv_out = Q21Conv::load(&src, "decoder.conv_out")?;

        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        Ok(Self {
            z_dim,
            latents_mean,
            latents_std,
            post_quant_conv,
            dec_conv_in,
            dec_mid_res0,
            dec_mid_attn,
            dec_mid_res1,
            dec_ups,
            dec_norm_out,
            dec_conv_out,
            stream,
            scratch: Mutex::new(Q21Scratch::new()),
        })
    }

    pub fn decode_to_rgb(&self, d_latents_seq: &DevBuf, lat_h: usize, lat_w: usize) -> Result<(Vec<u8>, usize, usize)> {
        let c_z = self.z_dim;
        let hw0 = lat_h * lat_w;
        let mut seq_host = vec![0.0f32; hw0 * c_z];
        let raw = unsafe { std::slice::from_raw_parts_mut(seq_host.as_mut_ptr() as *mut u8, seq_host.len() * 4) };
        dev_copy_to_host(d_latents_seq, raw)?;
        let mut chw = vec![0.0f32; c_z * hw0];
        for sp in 0..hw0 {
            let src_row = &seq_host[sp * c_z..(sp + 1) * c_z];
            for ch in 0..c_z {
                chw[ch * hw0 + sp] = src_row[ch] * self.latents_std[ch] + self.latents_mean[ch];
            }
        }
        let tile_lat = 64usize;
        if lat_h <= tile_lat && lat_w <= tile_lat {
            let (host, w, h) = self.decode_chw_tile(&chw, lat_h, lat_w)?;
            return Ok((chw_to_rgb(&host, w, h), w, h));
        }
        let ov = 8usize;
        let stride = tile_lat - ov;
        let scale = 1usize << self.dec_ups.iter().filter(|u| u.upsample.is_some()).count();
        let out_h = lat_h * scale;
        let out_w = lat_w * scale;
        let out_hw = out_h * out_w;
        let mut acc = vec![0.0f32; 3 * out_hw];
        let mut wsum = vec![0.0f32; out_hw];
        let mut ys = Vec::new();
        let mut y = 0usize;
        loop {
            let y0 = if y + tile_lat >= lat_h { lat_h.saturating_sub(tile_lat) } else { y };
            if ys.last().copied() != Some(y0) {
                ys.push(y0);
            }
            if y0 + tile_lat >= lat_h { break; }
            y += stride;
        }
        let mut xs = Vec::new();
        let mut x = 0usize;
        loop {
            let x0 = if x + tile_lat >= lat_w { lat_w.saturating_sub(tile_lat) } else { x };
            if xs.last().copied() != Some(x0) {
                xs.push(x0);
            }
            if x0 + tile_lat >= lat_w { break; }
            x += stride;
        }
        let ov_px = (ov * scale).max(1) as f32;
        for &y0 in &ys {
            let th = (lat_h - y0).min(tile_lat);
            for &x0 in &xs {
                let tw = (lat_w - x0).min(tile_lat);
                let mut sub = vec![0.0f32; c_z * th * tw];
                for ch in 0..c_z {
                    let sbase = ch * hw0;
                    let dbase = ch * th * tw;
                    for dy in 0..th {
                        let src_off = sbase + (y0 + dy) * lat_w + x0;
                        let dst_off = dbase + dy * tw;
                        sub[dst_off..dst_off + tw].copy_from_slice(&chw[src_off..src_off + tw]);
                    }
                }
                let (tile_chw, pw, ph) = self.decode_chw_tile(&sub, th, tw)?;
                let py0 = y0 * scale;
                let px0 = x0 * scale;
                let tile_hw = ph * pw;
                let has_top = y0 > 0;
                let has_bot = y0 + th < lat_h;
                let has_left = x0 > 0;
                let has_right = x0 + tw < lat_w;
                for dy in 0..ph {
                    let mut wy = 1.0f32;
                    if has_top && (dy as f32) < ov_px {
                        wy = wy.min((dy as f32 + 0.5) / ov_px);
                    }
                    if has_bot && ((ph - 1 - dy) as f32) < ov_px {
                        wy = wy.min(((ph - 1 - dy) as f32 + 0.5) / ov_px);
                    }
                    let gy = py0 + dy;
                    for dx in 0..pw {
                        let mut wx = 1.0f32;
                        if has_left && (dx as f32) < ov_px {
                            wx = wx.min((dx as f32 + 0.5) / ov_px);
                        }
                        if has_right && ((pw - 1 - dx) as f32) < ov_px {
                            wx = wx.min(((pw - 1 - dx) as f32 + 0.5) / ov_px);
                        }
                        let wgt = (wy * wx).max(1e-4);
                        let gx = px0 + dx;
                        let gidx = gy * out_w + gx;
                        let tidx = dy * pw + dx;
                        wsum[gidx] += wgt;
                        acc[gidx] += tile_chw[tidx] * wgt;
                        acc[out_hw + gidx] += tile_chw[tile_hw + tidx] * wgt;
                        acc[2 * out_hw + gidx] += tile_chw[2 * tile_hw + tidx] * wgt;
                    }
                }
            }
        }
        for i in 0..out_hw {
            let inv = 1.0 / wsum[i].max(1e-6);
            acc[i] *= inv;
            acc[out_hw + i] *= inv;
            acc[2 * out_hw + i] *= inv;
        }
        Ok((chw_to_rgb(&acc, out_w, out_h), out_w, out_h))
    }

    fn decode_chw_tile(&self, chw: &[f32], lat_h: usize, lat_w: usize) -> Result<(Vec<f32>, usize, usize)> {
        let c_z = self.z_dim;
        let hw0 = lat_h * lat_w;
        let d_z = upload_f32(chw)?;
        let s = self.stream;
        let mut sc = self.scratch.lock().map_err(|_| anyhow::anyhow!("qwen21 vae scratch lock poisoned"))?;
        let mut h = lat_h;
        let mut w = lat_w;

        let p_b = Q21Scratch::ensure(&mut sc.b, c_z * hw0 * 4)?;
        self.post_quant_conv.forward_into(s, d_z.ptr as *const f32, p_b, h, w, 0)?;

        let mut c = self.dec_conv_in.cout;
        let p_a = Q21Scratch::ensure(&mut sc.a, c * h * w * 4)?;
        self.dec_conv_in.forward_into(s, p_b, p_a, h, w, 1)?;

        c = self.dec_mid_res0.forward_scratch(s, &mut sc, c, h, w)?;
        self.dec_mid_attn.forward_scratch(s, &mut sc, c, h, w)?;
        c = self.dec_mid_res1.forward_scratch(s, &mut sc, c, h, w)?;

        for up in &self.dec_ups {
            let saved_h = h;
            let saved_w = w;
            if up.upsample.is_some() {
                let p_cp = Q21Scratch::ensure(&mut sc.copy, up.in_dim * saved_h * saved_w * 4)?;
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        p_cp as *mut core::ffi::c_void,
                        sc.a.as_ref().unwrap().ptr,
                        up.in_dim * saved_h * saved_w * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                }
            }
            for res in &up.resnets {
                c = res.forward_scratch(s, &mut sc, c, h, w)?;
            }
            if let Some(ref conv) = up.upsample {
                let nh = h * 2;
                let nw = w * 2;
                let p_up = Q21Scratch::ensure(&mut sc.b, c * nh * nw * 4)?;
                let p_cur = sc.a.as_ref().unwrap().ptr as *const f32;
                unsafe {
                    ops_ext::rad_vae_upsample2x(s, p_cur, p_up, c as i32, h as i32, w as i32);
                }
                h = nh;
                w = nw;
                let p_next = Q21Scratch::ensure(&mut sc.c, conv.cout * h * w * 4)?;
                conv.forward_into(s, p_up, p_next, h, w, 1)?;
                let p_cp = sc.copy.as_ref().unwrap().ptr as *const f32;
                unsafe {
                    ops_ext::rad_vae_dup_up2x_add(
                        s,
                        p_cp,
                        p_next,
                        up.in_dim as i32,
                        up.out_dim as i32,
                        saved_h as i32,
                        saved_w as i32,
                        up.factor_t as i32,
                    );
                }
                sc.swap_ac();
                c = conv.cout;
            }
        }

        let p_norm = Q21Scratch::ensure(&mut sc.b, c * h * w * 4)?;
        let p_cur = sc.a.as_ref().unwrap().ptr as *const f32;
        unsafe {
            ops_ext::rad_vae_rmsnorm_silu(s, p_cur, self.dec_norm_out.ptr as *const f32, p_norm, c as i32, h as i32, w as i32, 1);
        }
        let out_c = self.dec_conv_out.cout;
        let p_out = Q21Scratch::ensure(&mut sc.c, out_c * h * w * 4)?;
        self.dec_conv_out.forward_into(s, p_norm, p_out, h, w, 1)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let hw = h * w;
        let mut host = vec![0.0f32; out_c * hw];
        let out_raw = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) };
        dev_copy_to_host(sc.c.as_ref().unwrap(), out_raw)?;
        Ok((host, w, h))
    }
}

fn chw_to_rgb(host: &[f32], w: usize, h: usize) -> Vec<u8> {
    let hw = w * h;
    let mut rgb = vec![0u8; hw * 3];
    let r_p = &host[0..hw];
    let g_p = &host[hw..2 * hw];
    let b_p = &host[2 * hw..3 * hw];
    for (dst, ((&r, &g), &b)) in rgb.chunks_exact_mut(3).zip(r_p.iter().zip(g_p.iter()).zip(b_p.iter())) {
        dst[0] = ((r.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0 + 0.5) as u8;
        dst[1] = ((g.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0 + 0.5) as u8;
        dst[2] = ((b.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0 + 0.5) as u8;
    }
    rgb
}
