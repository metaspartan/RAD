use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;

const WAN21_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];

const WAN21_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
];

const WAN22_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];

const WAN22_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

struct CacheBank {
    slots: Vec<Vec<DevBuf>>,
    cursor: usize,
}

impl CacheBank {
    fn new() -> Self {
        Self { slots: Vec::new(), cursor: 0 }
    }

    fn reset_cursor(&mut self) {
        self.cursor = 0;
    }

    fn next_slot(&mut self) -> &mut Vec<DevBuf> {
        if self.cursor >= self.slots.len() {
            self.slots.push(Vec::new());
        }
        let i = self.cursor;
        self.cursor += 1;
        &mut self.slots[i]
    }
}

pub fn causal_chunk_sources(kt: usize, cache_len: usize, chunk_len: usize) -> Vec<Vec<Option<isize>>> {
    let mut out = Vec::with_capacity(chunk_len);
    for t in 0..chunk_len {
        let mut row = Vec::with_capacity(kt);
        for dt in 0..kt {
            let src = t as isize - (kt as isize - 1 - dt as isize);
            if src >= 0 {
                row.push(Some(src));
            } else {
                let ci = cache_len as isize + src;
                if ci >= 0 {
                    row.push(Some(src));
                } else {
                    row.push(None);
                }
            }
        }
        out.push(row);
    }
    out
}

struct CausalConv3d {
    taps: Vec<DevBuf>,
    bias: DevBuf,
    zero_bias: DevBuf,
    cin: usize,
    cout: usize,
    kt: usize,
    kh: usize,
    kw: usize,
}

impl CausalConv3d {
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

    fn forward_frames_cached(
        &self,
        s: HipStream,
        frames_in: &[DevBuf],
        h: usize,
        w: usize,
        cache: &mut Vec<DevBuf>,
    ) -> Result<Vec<DevBuf>> {
        let pad_h = self.kh / 2;
        let pad_w = self.kw / 2;
        let n_t = frames_in.len();
        let c_len = cache.len();
        let out_elems = self.cout * h * w;
        let tmp = dev_alloc(out_elems * 4)?;
        let mut outs = Vec::with_capacity(n_t);
        for t in 0..n_t {
            let out_f = dev_alloc(out_elems * 4)?;
            let mut first = true;
            for dt in 0..self.kt {
                let src_t = t as isize - (self.kt as isize - 1 - dt as isize);
                let x_ptr = if src_t >= 0 {
                    frames_in[src_t as usize].ptr as *const f32
                } else {
                    let ci = c_len as isize + src_t;
                    if ci < 0 {
                        continue;
                    }
                    cache[ci as usize].ptr as *const f32
                };
                let dst_ptr = if first { out_f.ptr as *mut f32 } else { tmp.ptr as *mut f32 };
                let b_ptr = if first { self.bias.ptr as *const f32 } else { self.zero_bias.ptr as *const f32 };
                unsafe {
                    ops_ext::rad_vae_conv2d(
                        s, x_ptr, self.taps[dt].ptr as *const f32, b_ptr, dst_ptr,
                        self.cin as i32, self.cout as i32, h as i32, w as i32, h as i32, w as i32,
                        self.kh as i32, self.kw as i32, 1, pad_h.max(pad_w) as i32,
                    );
                    if !first {
                        ops::rad_vec_add(s, out_f.ptr as *const f32, tmp.ptr as *const f32, out_f.ptr as *mut f32, out_elems as i32);
                    }
                }
                first = false;
            }
            if first {
                let b_h = vec![0.0f32; out_elems];
                let mut out_f_m = out_f;
                dev_copy_from(&mut out_f_m, unsafe { std::slice::from_raw_parts(b_h.as_ptr() as *const u8, b_h.len() * 4) }, Some(s))?;
                outs.push(out_f_m);
            } else {
                outs.push(out_f);
            }
        }
        let need_cache = self.kt.saturating_sub(1);
        if need_cache > 0 && n_t > 0 {
            let total = c_len + n_t;
            let keep = need_cache.min(total);
            let start = total - keep;
            let in_bytes = self.cin * h * w * 4;
            let mut old_cache: Vec<Option<DevBuf>> = std::mem::take(cache).into_iter().map(Some).collect();
            let mut new_cache = Vec::with_capacity(keep);
            for k in start..total {
                if k < c_len {
                    if let Some(buf) = old_cache[k].take() {
                        new_cache.push(buf);
                    }
                } else {
                    let cb = dev_alloc(in_bytes)?;
                    unsafe {
                        rad_hip::hipMemcpyAsync(cb.ptr, frames_in[k - c_len].ptr, in_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                    new_cache.push(cb);
                }
            }
            drop(old_cache);
            *cache = new_cache;
        }
        Ok(outs)
    }

    fn forward_frames(&self, s: HipStream, frames_in: &[DevBuf], h: usize, w: usize) -> Result<Vec<DevBuf>> {
        let mut empty = Vec::new();
        self.forward_frames_cached(s, frames_in, h, w, &mut empty)
    }
}

struct Wan22ResBlock {
    norm1: DevBuf,
    conv1: CausalConv3d,
    norm2: DevBuf,
    conv2: CausalConv3d,
    skip: Option<CausalConv3d>,
}

impl Wan22ResBlock {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let n1 = if src.has_tensor(&format!("{prefix}.norm1.gamma")) {
            format!("{prefix}.norm1.gamma")
        } else {
            format!("{prefix}.residual.0.gamma")
        };
        let n2 = if src.has_tensor(&format!("{prefix}.norm2.gamma")) {
            format!("{prefix}.norm2.gamma")
        } else {
            format!("{prefix}.residual.3.gamma")
        };
        let c1 = if src.has_tensor(&format!("{prefix}.conv1.weight")) {
            format!("{prefix}.conv1")
        } else {
            format!("{prefix}.residual.2")
        };
        let c2 = if src.has_tensor(&format!("{prefix}.conv2.weight")) {
            format!("{prefix}.conv2")
        } else {
            format!("{prefix}.residual.6")
        };
        let skip = if src.has_tensor(&format!("{prefix}.conv_shortcut.weight")) {
            Some(CausalConv3d::load(src, &format!("{prefix}.conv_shortcut"))?)
        } else if src.has_tensor(&format!("{prefix}.shortcut.weight")) {
            Some(CausalConv3d::load(src, &format!("{prefix}.shortcut"))?)
        } else {
            None
        };
        Ok(Self {
            norm1: src.load_f32_dev(&n1)?,
            conv1: CausalConv3d::load(src, &c1)?,
            norm2: src.load_f32_dev(&n2)?,
            conv2: CausalConv3d::load(src, &c2)?,
            skip,
        })
    }

    fn forward_frames(&self, s: HipStream, frames: Vec<DevBuf>, h: usize, w: usize, bank: &mut CacheBank) -> Result<Vec<DevBuf>> {
        let cin = self.conv1.cin;
        let cout = self.conv2.cout;
        let mut h1 = Vec::with_capacity(frames.len());
        for f in &frames {
            let b = dev_alloc(cin * h * w * 4)?;
            unsafe {
                ops_ext::rad_vae_rmsnorm_silu(s, f.ptr as *const f32, self.norm1.ptr as *const f32, b.ptr as *mut f32, cin as i32, h as i32, w as i32, 1);
            }
            h1.push(b);
        }
        let mut h2 = self.conv1.forward_frames_cached(s, &h1, h, w, bank.next_slot())?;
        drop(h1);
        for f in &mut h2 {
            let b = dev_alloc(cout * h * w * 4)?;
            unsafe {
                ops_ext::rad_vae_rmsnorm_silu(s, f.ptr as *const f32, self.norm2.ptr as *const f32, b.ptr as *mut f32, cout as i32, h as i32, w as i32, 1);
            }
            *f = b;
        }
        let mut out = self.conv2.forward_frames_cached(s, &h2, h, w, bank.next_slot())?;
        drop(h2);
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

struct Wan22MidAttn {
    norm: DevBuf,
    to_qkv: CausalConv3d,
    proj: CausalConv3d,
}

impl Wan22MidAttn {
    fn try_load_prefix(src: &WeightSource, cands: &[&str]) -> Result<Option<Self>> {
        let mut pfx_opt = None;
        for c in cands {
            if src.has_tensor(&format!("{c}.to_qkv.weight")) {
                pfx_opt = Some(*c);
                break;
            }
        }
        let Some(pfx) = pfx_opt else { return Ok(None); };
        let norm = src.load_f32_dev(&format!("{pfx}.norm.gamma"))?;
        let to_qkv = CausalConv3d::load(src, &format!("{pfx}.to_qkv"))?;
        let proj = CausalConv3d::load(src, &format!("{pfx}.proj"))?;
        Ok(Some(Self { norm, to_qkv, proj }))
    }

    fn try_load(src: &WeightSource) -> Result<Option<Self>> {
        Self::try_load_prefix(src, &["decoder.mid_block.attentions.0", "decoder.middle.1"])
    }

    fn forward_frames(&self, s: HipStream, frames: Vec<DevBuf>, h: usize, w: usize) -> Result<Vec<DevBuf>> {
        let c = self.proj.cout;
        let hw = h * w;
        let mut outs = Vec::with_capacity(frames.len());
        let normed = dev_alloc(c * hw * 4)?;
        let qkv = dev_alloc(3 * c * hw * 4)?;
        let attn_out = dev_alloc(c * hw * 4)?;
        let proj_out = dev_alloc(c * hw * 4)?;
        let c_hw_bytes = c * hw * 4;
        for f in frames {
            unsafe {
                ops_ext::rad_vae_rmsnorm_silu(s, f.ptr as *const f32, self.norm.ptr as *const f32, normed.ptr as *mut f32, c as i32, h as i32, w as i32, 0);
                ops_ext::rad_vae_conv2d(
                    s, normed.ptr as *const f32, self.to_qkv.taps[0].ptr as *const f32, self.to_qkv.bias.ptr as *const f32,
                    qkv.ptr as *mut f32, c as i32, (3 * c) as i32, h as i32, w as i32, h as i32, w as i32, 1, 1, 1, 0,
                );
                let q_ptr = qkv.ptr as *const f32;
                let k_ptr = (qkv.ptr as *const u8).add(c_hw_bytes) as *const f32;
                let v_ptr = (qkv.ptr as *const u8).add(2 * c_hw_bytes) as *const f32;
                ops_ext::rad_vae_mid_attn(s, q_ptr, k_ptr, v_ptr, attn_out.ptr as *mut f32, c as i32, hw as i32);
                ops_ext::rad_vae_conv2d(
                    s, attn_out.ptr as *const f32, self.proj.taps[0].ptr as *const f32, self.proj.bias.ptr as *const f32,
                    proj_out.ptr as *mut f32, c as i32, c as i32, h as i32, w as i32, h as i32, w as i32, 1, 1, 1, 0,
                );
                ops::rad_vec_add(s, f.ptr as *const f32, proj_out.ptr as *const f32, f.ptr as *mut f32, (c * hw) as i32);
            }
            outs.push(f);
        }
        Ok(outs)
    }
}

struct Wan22UpStage {
    in_dim: usize,
    out_dim: usize,
    resnets: Vec<Wan22ResBlock>,
    upsample_conv: Option<CausalConv3d>,
    time_conv: Option<CausalConv3d>,
    has_dup_shortcut: bool,
}

enum Wan22EncOp {
    Res(Wan22ResBlock),
    Down2d(CausalConv3d),
    Down3d { spatial: CausalConv3d, time: CausalConv3d },
}

struct Wan22VaeEncoder {
    conv_in: CausalConv3d,
    ops: Vec<Wan22EncOp>,
    mid_res0: Wan22ResBlock,
    mid_attn: Option<Wan22MidAttn>,
    mid_res1: Wan22ResBlock,
    norm_out: DevBuf,
    conv_out: CausalConv3d,
    quant_conv: Option<CausalConv3d>,
}

impl Wan22VaeEncoder {
    fn try_load(src: &WeightSource) -> Result<Option<Self>> {
        let has_comfy = src.has_tensor("encoder.conv1.weight") && src.has_tensor("encoder.downsamples.0.residual.2.weight");
        let has_diff = src.has_tensor("encoder.conv_in.weight") && src.has_tensor("encoder.down_blocks.0.resnets.0.conv1.weight");
        if !has_comfy && !has_diff {
            return Ok(None);
        }
        let conv_in = if src.has_tensor("encoder.conv1.weight") {
            CausalConv3d::load(src, "encoder.conv1")?
        } else {
            CausalConv3d::load(src, "encoder.conv_in")?
        };
        let mut ops = Vec::new();
        if has_comfy {
            let mut idx = 0usize;
            loop {
                let bp = format!("encoder.downsamples.{idx}");
                if src.has_tensor(&format!("{bp}.residual.2.weight")) {
                    ops.push(Wan22EncOp::Res(Wan22ResBlock::load(src, &bp)?));
                } else if src.has_tensor(&format!("{bp}.resample.1.weight")) {
                    let sp = CausalConv3d::load(src, &format!("{bp}.resample.1"))?;
                    if src.has_tensor(&format!("{bp}.time_conv.weight")) {
                        let tc = CausalConv3d::load(src, &format!("{bp}.time_conv"))?;
                        ops.push(Wan22EncOp::Down3d { spatial: sp, time: tc });
                    } else {
                        ops.push(Wan22EncOp::Down2d(sp));
                    }
                } else {
                    break;
                }
                idx += 1;
            }
        } else {
            let mut bi = 0usize;
            while src.has_tensor(&format!("encoder.down_blocks.{bi}.resnets.0.conv1.weight")) {
                let mut ri = 0usize;
                while src.has_tensor(&format!("encoder.down_blocks.{bi}.resnets.{ri}.conv1.weight")) {
                    ops.push(Wan22EncOp::Res(Wan22ResBlock::load(src, &format!("encoder.down_blocks.{bi}.resnets.{ri}"))?));
                    ri += 1;
                }
                let dp = format!("encoder.down_blocks.{bi}.downsamplers.0.resample.1");
                if src.has_tensor(&format!("{dp}.weight")) {
                    let sp = CausalConv3d::load(src, &dp)?;
                    let tc_p = format!("encoder.down_blocks.{bi}.downsamplers.0.time_conv");
                    if src.has_tensor(&format!("{tc_p}.weight")) {
                        let tc = CausalConv3d::load(src, &tc_p)?;
                        ops.push(Wan22EncOp::Down3d { spatial: sp, time: tc });
                    } else {
                        ops.push(Wan22EncOp::Down2d(sp));
                    }
                }
                bi += 1;
            }
        }
        let mid_res0 = if src.has_tensor("encoder.middle.0.residual.2.weight") {
            Wan22ResBlock::load(src, "encoder.middle.0")?
        } else {
            Wan22ResBlock::load(src, "encoder.mid_block.resnets.0")?
        };
        let mid_attn = Wan22MidAttn::try_load_prefix(src, &["encoder.middle.1", "encoder.mid_block.attentions.0"])?;
        let mid_res1 = if src.has_tensor("encoder.middle.2.residual.2.weight") {
            Wan22ResBlock::load(src, "encoder.middle.2")?
        } else {
            Wan22ResBlock::load(src, "encoder.mid_block.resnets.1")?
        };
        let norm_out_n = if src.has_tensor("encoder.head.0.gamma") {
            "encoder.head.0.gamma"
        } else {
            "encoder.norm_out.gamma"
        };
        let norm_out = src.load_f32_dev(norm_out_n)?;
        let conv_out = if src.has_tensor("encoder.head.2.weight") {
            CausalConv3d::load(src, "encoder.head.2")?
        } else {
            CausalConv3d::load(src, "encoder.conv_out")?
        };
        let quant_conv = if src.has_tensor("conv1.weight") {
            Some(CausalConv3d::load(src, "conv1")?)
        } else if src.has_tensor("quant_conv.weight") {
            Some(CausalConv3d::load(src, "quant_conv")?)
        } else {
            None
        };
        Ok(Some(Self { conv_in, ops, mid_res0, mid_attn, mid_res1, norm_out, conv_out, quant_conv }))
    }

    fn downsample_2d_frames(s: HipStream, conv: &CausalConv3d, frames: &[DevBuf], h: usize, w: usize) -> Result<(Vec<DevBuf>, usize, usize)> {
        let cin = conv.cin;
        let cout = conv.cout;
        let hp = h + 1;
        let wp = w + 1;
        let ho = h / 2;
        let wo = w / 2;
        let mut h_in = vec![0.0f32; cin * h * w];
        let mut h_pad = vec![0.0f32; cin * hp * wp];
        let mut d_pad = dev_alloc(cin * hp * wp * 4)?;
        let mut outs = Vec::with_capacity(frames.len());
        for f in frames {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            dev_copy_to_host(f, unsafe { std::slice::from_raw_parts_mut(h_in.as_mut_ptr() as *mut u8, h_in.len() * 4) })?;
            h_pad.fill(0.0);
            for c in 0..cin {
                let s_base = c * h * w;
                let d_base = c * hp * wp;
                for y in 0..h {
                    h_pad[d_base + y * wp..d_base + y * wp + w].copy_from_slice(&h_in[s_base + y * w..s_base + y * w + w]);
                }
            }
            dev_copy_from(&mut d_pad, unsafe { std::slice::from_raw_parts(h_pad.as_ptr() as *const u8, h_pad.len() * 4) }, Some(s))?;
            let out_f = dev_alloc(cout * ho * wo * 4)?;
            unsafe {
                ops_ext::rad_vae_conv2d(
                    s, d_pad.ptr as *const f32, conv.taps[0].ptr as *const f32, conv.bias.ptr as *const f32,
                    out_f.ptr as *mut f32, cin as i32, cout as i32, hp as i32, wp as i32, ho as i32, wo as i32,
                    conv.kh as i32, conv.kw as i32, 2, 0,
                );
            }
            outs.push(out_f);
        }
        Ok((outs, ho, wo))
    }

    fn downsample_time_frames(s: HipStream, tc: &CausalConv3d, frames: Vec<DevBuf>, h: usize, w: usize) -> Result<Vec<DevBuf>> {
        if frames.len() <= 1 {
            return Ok(frames);
        }
        let cin = tc.cin;
        let cout = tc.cout;
        let out_elems = cout * h * w;
        let tmp = dev_alloc(out_elems * 4)?;
        let mut it = frames.into_iter();
        let f0 = it.next().unwrap();
        let rest: Vec<DevBuf> = it.collect();
        let n_pairs = rest.len() / 2;
        let mut outs = Vec::with_capacity(1 + n_pairs);
        outs.push(f0);
        for m in 0..n_pairs {
            let prev = if m == 0 { &outs[0] } else { &rest[2 * m - 1] };
            let cur_a = &rest[2 * m];
            let cur_b = &rest[2 * m + 1];
            let src_ptrs = [prev.ptr as *const f32, cur_a.ptr as *const f32, cur_b.ptr as *const f32];
            let out_f = dev_alloc(out_elems * 4)?;
            let taps_n = tc.taps.len().min(3);
            for dt in 0..taps_n {
                let dst_ptr = if dt == 0 { out_f.ptr as *mut f32 } else { tmp.ptr as *mut f32 };
                let b_ptr = if dt == 0 { tc.bias.ptr as *const f32 } else { tc.zero_bias.ptr as *const f32 };
                unsafe {
                    ops_ext::rad_vae_conv2d(
                        s, src_ptrs[dt], tc.taps[dt].ptr as *const f32, b_ptr, dst_ptr,
                        cin as i32, cout as i32, h as i32, w as i32, h as i32, w as i32,
                        1, 1, 1, 0,
                    );
                    if dt > 0 {
                        ops::rad_vec_add(s, out_f.ptr as *const f32, tmp.ptr as *const f32, out_f.ptr as *mut f32, out_elems as i32);
                    }
                }
            }
            outs.push(out_f);
        }
        Ok(outs)
    }

    fn encode_frames_mu(&self, s: HipStream, frames_rgb_f32: Vec<DevBuf>, mut h: usize, mut w: usize, z_dim: usize) -> Result<(Vec<f32>, usize, usize, usize)> {
        let mut bank = CacheBank::new();
        let mut frames = self.conv_in.forward_frames_cached(s, &frames_rgb_f32, h, w, bank.next_slot())?;
        drop(frames_rgb_f32);
        for op in &self.ops {
            match op {
                Wan22EncOp::Res(rb) => {
                    frames = rb.forward_frames(s, frames, h, w, &mut bank)?;
                }
                Wan22EncOp::Down2d(sp) => {
                    let (nf, nh, nw) = Self::downsample_2d_frames(s, sp, &frames, h, w)?;
                    frames = nf;
                    h = nh;
                    w = nw;
                }
                Wan22EncOp::Down3d { spatial, time } => {
                    let (nf, nh, nw) = Self::downsample_2d_frames(s, spatial, &frames, h, w)?;
                    frames = Self::downsample_time_frames(s, time, nf, nh, nw)?;
                    h = nh;
                    w = nw;
                }
            }
        }
        frames = self.mid_res0.forward_frames(s, frames, h, w, &mut bank)?;
        if let Some(ref attn) = self.mid_attn {
            frames = attn.forward_frames(s, frames, h, w)?;
        }
        frames = self.mid_res1.forward_frames(s, frames, h, w, &mut bank)?;
        let c_in = self.conv_out.cin;
        for f in &mut frames {
            let b = dev_alloc(c_in * h * w * 4)?;
            unsafe {
                ops_ext::rad_vae_rmsnorm_silu(s, f.ptr as *const f32, self.norm_out.ptr as *const f32, b.ptr as *mut f32, c_in as i32, h as i32, w as i32, 1);
            }
            *f = b;
        }
        frames = self.conv_out.forward_frames_cached(s, &frames, h, w, bank.next_slot())?;
        if let Some(ref qc) = self.quant_conv {
            frames = qc.forward_frames(s, &frames, h, w)?;
        }
        unsafe { rad_hip::hipStreamSynchronize(s); }
        let f_lat = frames.len();
        let hw = h * w;
        let out_c = self.quant_conv.as_ref().map(|q| q.cout).unwrap_or(self.conv_out.cout);
        let mut mu_out = vec![0.0f32; z_dim * f_lat * hw];
        let mut host = vec![0.0f32; out_c * hw];
        for (ti, f) in frames.iter().enumerate() {
            dev_copy_to_host(f, unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) })?;
            for ch in 0..z_dim {
                let dst_off = (ch * f_lat + ti) * hw;
                mu_out[dst_off..dst_off + hw].copy_from_slice(&host[ch * hw..(ch + 1) * hw]);
            }
        }
        Ok((mu_out, f_lat, h, w))
    }
}

pub struct Wan22Vae3D {
    pub z_dim: usize,
    pub spatial_downsample: usize,
    pub temporal_downsample: usize,
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
    post_quant_conv: Option<CausalConv3d>,
    conv_in: CausalConv3d,
    mid_res0: Wan22ResBlock,
    mid_attn: Option<Wan22MidAttn>,
    mid_res1: Wan22ResBlock,
    up_stages: Vec<Wan22UpStage>,
    norm_out: DevBuf,
    conv_out: CausalConv3d,
    encoder: Option<Wan22VaeEncoder>,
    stream: HipStream,
}

impl Wan22Vae3D {
    pub fn load(path: &Path) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let z_dim = if src.has_tensor("post_quant_conv.weight") {
            src.tensor_shape("post_quant_conv.weight")?[1]
        } else if src.has_tensor("conv2.weight") {
            src.tensor_shape("conv2.weight")?[1]
        } else {
            48
        };
        let mut latents_mean = if z_dim == 16 { WAN21_MEAN.to_vec() } else { WAN22_MEAN.to_vec() };
        let mut latents_std = if z_dim == 16 { WAN21_STD.to_vec() } else { WAN22_STD.to_vec() };
        if let Ok(raw) = std::fs::read_to_string(src.base_dir().join("config.json")) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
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
        latents_mean.resize(z_dim, 0.0);
        latents_std.resize(z_dim, 1.0);
        let post_quant_conv = if src.has_tensor("post_quant_conv.weight") {
            Some(CausalConv3d::load(&src, "post_quant_conv")?)
        } else if src.has_tensor("conv2.weight") {
            Some(CausalConv3d::load(&src, "conv2")?)
        } else {
            None
        };
        let conv_in = if src.has_tensor("decoder.conv_in.weight") {
            CausalConv3d::load(&src, "decoder.conv_in")?
        } else {
            CausalConv3d::load(&src, "decoder.conv1")?
        };
        let mid_res0 = if src.has_tensor("decoder.mid_block.resnets.0.conv1.weight") {
            Wan22ResBlock::load(&src, "decoder.mid_block.resnets.0")?
        } else {
            Wan22ResBlock::load(&src, "decoder.middle.0")?
        };
        let mid_attn = Wan22MidAttn::try_load(&src)?;
        let mid_res1 = if src.has_tensor("decoder.mid_block.resnets.1.conv1.weight") {
            Wan22ResBlock::load(&src, "decoder.mid_block.resnets.1")?
        } else {
            Wan22ResBlock::load(&src, "decoder.middle.2")?
        };
        let is_residual = z_dim == 48 || src.has_tensor("decoder.upsamples.0.upsamples.0.residual.2.weight");
        let mut up_stages = Vec::new();
        let mut bi = 0usize;
        if src.has_tensor("decoder.upsamples.0.upsamples.0.residual.2.weight") {
            while src.has_tensor(&format!("decoder.upsamples.{bi}.upsamples.0.residual.2.weight")) {
                let mut resnets = Vec::new();
                let mut ri = 0usize;
                while src.has_tensor(&format!("decoder.upsamples.{bi}.upsamples.{ri}.residual.2.weight")) {
                    resnets.push(Wan22ResBlock::load(&src, &format!("decoder.upsamples.{bi}.upsamples.{ri}"))?);
                    ri += 1;
                }
                let up_p = format!("decoder.upsamples.{bi}.upsamples.{ri}.resample.1");
                let upsample_conv = if src.has_tensor(&format!("{up_p}.weight")) {
                    Some(CausalConv3d::load(&src, &up_p)?)
                } else {
                    None
                };
                let tc_p = format!("decoder.upsamples.{bi}.upsamples.{ri}.time_conv");
                let time_conv = if src.has_tensor(&format!("{tc_p}.weight")) {
                    Some(CausalConv3d::load(&src, &tc_p)?)
                } else {
                    None
                };
                let in_dim = resnets[0].conv1.cin;
                let out_dim = upsample_conv.as_ref().map(|u| u.cout).unwrap_or_else(|| resnets.last().unwrap().conv2.cout);
                let has_dup_shortcut = is_residual && upsample_conv.is_some();
                up_stages.push(Wan22UpStage { in_dim, out_dim, resnets, upsample_conv, time_conv, has_dup_shortcut });
                bi += 1;
            }
        } else if src.has_tensor("decoder.upsamples.0.residual.2.weight") {
            let mut idx = 0usize;
            let mut resnets: Vec<Wan22ResBlock> = Vec::new();
            loop {
                let bp = format!("decoder.upsamples.{idx}");
                if src.has_tensor(&format!("{bp}.residual.2.weight")) {
                    resnets.push(Wan22ResBlock::load(&src, &bp)?);
                } else if src.has_tensor(&format!("{bp}.resample.1.weight")) {
                    let upsample_conv = Some(CausalConv3d::load(&src, &format!("{bp}.resample.1"))?);
                    let time_conv = if src.has_tensor(&format!("{bp}.time_conv.weight")) {
                        Some(CausalConv3d::load(&src, &format!("{bp}.time_conv"))?)
                    } else {
                        None
                    };
                    let in_dim = resnets.first().map(|r| r.conv1.cin).unwrap_or(0);
                    let out_dim = upsample_conv.as_ref().map(|u| u.cout).unwrap_or(0);
                    up_stages.push(Wan22UpStage {
                        in_dim,
                        out_dim,
                        resnets: std::mem::take(&mut resnets),
                        upsample_conv,
                        time_conv,
                        has_dup_shortcut: false,
                    });
                } else {
                    break;
                }
                idx += 1;
            }
            if !resnets.is_empty() {
                let in_dim = resnets[0].conv1.cin;
                let out_dim = resnets.last().unwrap().conv2.cout;
                up_stages.push(Wan22UpStage {
                    in_dim,
                    out_dim,
                    resnets,
                    upsample_conv: None,
                    time_conv: None,
                    has_dup_shortcut: false,
                });
            }
        } else {
            while src.has_tensor(&format!("decoder.up_blocks.{bi}.resnets.0.conv1.weight"))
                || src.has_tensor(&format!("decoder.up_blocks.{bi}.resnets.0.residual.2.weight"))
            {
                let mut resnets = Vec::new();
                let mut ri = 0usize;
                while src.has_tensor(&format!("decoder.up_blocks.{bi}.resnets.{ri}.conv1.weight"))
                    || src.has_tensor(&format!("decoder.up_blocks.{bi}.resnets.{ri}.residual.2.weight"))
                {
                    resnets.push(Wan22ResBlock::load(&src, &format!("decoder.up_blocks.{bi}.resnets.{ri}"))?);
                    ri += 1;
                }
                let up_p = format!("decoder.up_blocks.{bi}.upsamplers.0.resample.1");
                let up_p2 = format!("decoder.up_blocks.{bi}.upsampler.resample.1");
                let upsample_conv = if src.has_tensor(&format!("{up_p}.weight")) {
                    Some(CausalConv3d::load(&src, &up_p)?)
                } else if src.has_tensor(&format!("{up_p2}.weight")) {
                    Some(CausalConv3d::load(&src, &up_p2)?)
                } else {
                    None
                };
                let tc_p = format!("decoder.up_blocks.{bi}.upsamplers.0.time_conv");
                let tc_p2 = format!("decoder.up_blocks.{bi}.upsampler.time_conv");
                let time_conv = if src.has_tensor(&format!("{tc_p}.weight")) {
                    Some(CausalConv3d::load(&src, &tc_p)?)
                } else if src.has_tensor(&format!("{tc_p2}.weight")) {
                    Some(CausalConv3d::load(&src, &tc_p2)?)
                } else {
                    None
                };
                let in_dim = resnets[0].conv1.cin;
                let out_dim = upsample_conv.as_ref().map(|u| u.cout).unwrap_or_else(|| resnets.last().unwrap().conv2.cout);
                let has_dup_shortcut = is_residual && upsample_conv.is_some();
                up_stages.push(Wan22UpStage { in_dim, out_dim, resnets, upsample_conv, time_conv, has_dup_shortcut });
                bi += 1;
            }
        }
        let norm_out_n = if src.has_tensor("decoder.norm_out.gamma") {
            "decoder.norm_out.gamma"
        } else {
            "decoder.head.0.gamma"
        };
        let norm_out = src.load_f32_dev(norm_out_n)?;
        let conv_out = if src.has_tensor("decoder.conv_out.weight") {
            CausalConv3d::load(&src, "decoder.conv_out")?
        } else {
            CausalConv3d::load(&src, "decoder.head.2")?
        };
        let encoder = Wan22VaeEncoder::try_load(&src)?;
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        Ok(Self {
            z_dim,
            spatial_downsample: if z_dim == 48 { 16 } else { 8 },
            temporal_downsample: 4,
            latents_mean,
            latents_std,
            post_quant_conv,
            conv_in,
            mid_res0,
            mid_attn,
            mid_res1,
            up_stages,
            norm_out,
            conv_out,
            encoder,
            stream,
        })
    }

    pub fn decode_frames(&self, latents: &[f32], f_lat: usize, h_lat: usize, w_lat: usize) -> Result<(Vec<Vec<u8>>, usize, usize)> {
        let c_z = self.z_dim;
        let hw = h_lat * w_lat;
        let s = self.stream;
        let c_out = self.conv_out.cout;
        let ps = if c_out == 12 { 2usize } else { 1usize };
        let mut bank = CacheBank::new();
        let mut out_imgs = Vec::with_capacity(f_lat.saturating_mul(4));
        let mut out_w = w_lat;
        let mut out_h = h_lat;
        for chunk_idx in 0..f_lat {
            bank.reset_cursor();
            let first_chunk = chunk_idx == 0;
            let mut f_chw = vec![0.0f32; c_z * hw];
            for ch in 0..c_z {
                let mean = self.latents_mean[ch];
                let std = self.latents_std[ch];
                let base = (ch * f_lat + chunk_idx) * hw;
                for sp in 0..hw {
                    f_chw[ch * hw + sp] = latents[base + sp] * std + mean;
                }
            }
            let mut frames = vec![upload_f32(&f_chw)?];
            if let Some(ref pqc) = self.post_quant_conv {
                frames = pqc.forward_frames(s, &frames, h_lat, w_lat)?;
            }
            let mut h = h_lat;
            let mut w = w_lat;
            frames = self.conv_in.forward_frames_cached(s, &frames, h, w, bank.next_slot())?;
            frames = self.mid_res0.forward_frames(s, frames, h, w, &mut bank)?;
            if let Some(ref attn) = self.mid_attn {
                frames = attn.forward_frames(s, frames, h, w)?;
            }
            frames = self.mid_res1.forward_frames(s, frames, h, w, &mut bank)?;
            for st in &self.up_stages {
                let x_copy_meta = if st.has_dup_shortcut {
                    let mut copies = Vec::with_capacity(frames.len());
                    let bytes = st.in_dim * h * w * 4;
                    for f in &frames {
                        let cbuf = dev_alloc(bytes)?;
                        unsafe {
                            rad_hip::hipMemcpyAsync(cbuf.ptr, f.ptr, bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                        }
                        copies.push(cbuf);
                    }
                    Some((copies, h, w))
                } else {
                    None
                };
                for r in &st.resnets {
                    frames = r.forward_frames(s, frames, h, w, &mut bank)?;
                }
                if let Some(ref tc) = st.time_conv {
                    let tc_slot = bank.next_slot();
                    if !first_chunk {
                        let c_half = tc.cout / 2;
                        let frame_bytes = c_half * h * w * 4;
                        let tc_out = tc.forward_frames_cached(s, &frames, h, w, tc_slot)?;
                        let mut exp = Vec::with_capacity(tc_out.len().saturating_mul(2));
                        for tf in &tc_out {
                            let fa = dev_alloc(frame_bytes)?;
                            let fb = dev_alloc(frame_bytes)?;
                            unsafe {
                                rad_hip::hipMemcpyAsync(fa.ptr, tf.ptr, frame_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                rad_hip::hipMemcpyAsync(fb.ptr, (tf.ptr as *const u8).add(frame_bytes) as *const std::ffi::c_void, frame_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                            }
                            exp.push(fa);
                            exp.push(fb);
                        }
                        frames = exp;
                    }
                }
                if let Some(ref upc) = st.upsample_conv {
                    let c_cur = upc.cin;
                    let mut up_frames = Vec::with_capacity(frames.len());
                    for f in &frames {
                        let u = dev_alloc(c_cur * (h * 2) * (w * 2) * 4)?;
                        unsafe {
                            ops_ext::rad_vae_upsample2x(s, f.ptr as *const f32, u.ptr as *mut f32, c_cur as i32, h as i32, w as i32);
                        }
                        up_frames.push(u);
                    }
                    h *= 2;
                    w *= 2;
                    frames = upc.forward_frames(s, &up_frames, h, w)?;
                }
                if let Some((ref copies, sh, sw)) = x_copy_meta {
                    if st.time_conv.is_some() {
                        if first_chunk {
                            if !frames.is_empty() && !copies.is_empty() {
                                unsafe {
                                    ops_ext::rad_vae_dup_up2x_add(
                                        s, copies[0].ptr as *const f32, frames[0].ptr as *mut f32,
                                        st.in_dim as i32, st.out_dim as i32, sh as i32, sw as i32, 2,
                                    );
                                }
                            }
                        } else {
                            for ti in 0..copies.len() {
                                let o0 = 2 * ti;
                                let o1 = 2 * ti + 1;
                                if o0 < frames.len() {
                                    unsafe {
                                        ops_ext::rad_vae_dup_up2x_add(
                                            s, copies[ti].ptr as *const f32, frames[o0].ptr as *mut f32,
                                            st.in_dim as i32, st.out_dim as i32, sh as i32, sw as i32, -2,
                                        );
                                    }
                                }
                                if o1 < frames.len() {
                                    unsafe {
                                        ops_ext::rad_vae_dup_up2x_add(
                                            s, copies[ti].ptr as *const f32, frames[o1].ptr as *mut f32,
                                            st.in_dim as i32, st.out_dim as i32, sh as i32, sw as i32, 2,
                                        );
                                    }
                                }
                            }
                        }
                    } else {
                        for (ci, f) in copies.iter().zip(frames.iter()) {
                            unsafe {
                                ops_ext::rad_vae_dup_up2x_add(
                                    s, ci.ptr as *const f32, f.ptr as *mut f32,
                                    st.in_dim as i32, st.out_dim as i32, sh as i32, sw as i32, 1,
                                );
                            }
                        }
                    }
                }
            }
            let c_out_in = self.conv_out.cin;
            for f in &mut frames {
                let b = dev_alloc(c_out_in * h * w * 4)?;
                unsafe {
                    ops_ext::rad_vae_rmsnorm_silu(s, f.ptr as *const f32, self.norm_out.ptr as *const f32, b.ptr as *mut f32, c_out_in as i32, h as i32, w as i32, 1);
                }
                *f = b;
            }
            let rgb_frames = self.conv_out.forward_frames_cached(s, &frames, h, w, bank.next_slot())?;
            drop(frames);
            unsafe { rad_hip::hipStreamSynchronize(s) };
            out_h = h * ps;
            out_w = w * ps;
            for f in &rgb_frames {
                let mut host = vec![0.0f32; c_out * h * w];
                dev_copy_to_host(f, unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, host.len() * 4) })?;
                let mut rgb = vec![0u8; out_h * out_w * 3];
                for y in 0..h {
                    for x in 0..w {
                        for dy in 0..ps {
                            for dx in 0..ps {
                                let py = y * ps + dy;
                                let px = x * ps + dx;
                                let o = (py * out_w + px) * 3;
                                for c in 0..3 {
                                    let ch_idx = if ps == 2 { (c * 4) + dy * 2 + dx } else { c };
                                    let v = host[ch_idx * h * w + y * w + x];
                                    rgb[o + c] = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                                }
                            }
                        }
                    }
                }
                out_imgs.push(rgb);
            }
        }
        Ok((out_imgs, out_w, out_h))
    }

    pub fn encode_i2v_cond_rgb(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        num_frames: usize,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        if let Some(ref enc) = self.encoder {
            let t_in = 1 + ((num_frames.max(1) - 1) / 4) * 4;
            let hw = width * height;
            let mut f0_chw = vec![0.0f32; 3 * hw];
            for p in 0..hw {
                f0_chw[p] = (rgb[p * 3] as f32 / 127.5) - 1.0;
                f0_chw[hw + p] = (rgb[p * 3 + 1] as f32 / 127.5) - 1.0;
                f0_chw[2 * hw + p] = (rgb[p * 3 + 2] as f32 / 127.5) - 1.0;
            }
            let zero_chw = vec![0.0f32; 3 * hw];
            let mut frames_dev = Vec::with_capacity(t_in);
            frames_dev.push(upload_f32(&f0_chw)?);
            for _ in 1..t_in {
                frames_dev.push(upload_f32(&zero_chw)?);
            }
            let (mut mu, ef, eh, ew) = enc.encode_frames_mu(self.stream, frames_dev, height, width, self.z_dim)?;
            let ehw = eh * ew;
            for ch in 0..self.z_dim {
                let mean = self.latents_mean[ch];
                let std = self.latents_std[ch].max(1e-4);
                let base = ch * ef * ehw;
                for i in 0..(ef * ehw) {
                    mu[base + i] = (mu[base + i] - mean) / std;
                }
            }
            if ef == f_lat && eh == h_lat && ew == w_lat {
                return Ok(mu);
            }
            let mut out = vec![0.0f32; self.z_dim * f_lat * h_lat * w_lat];
            let copy_f = ef.min(f_lat);
            let copy_h = eh.min(h_lat);
            let copy_w = ew.min(w_lat);
            for ch in 0..self.z_dim {
                for ft in 0..copy_f {
                    for y in 0..copy_h {
                        let s_off = ((ch * ef + ft) * eh + y) * ew;
                        let d_off = ((ch * f_lat + ft) * h_lat + y) * w_lat;
                        out[d_off..d_off + copy_w].copy_from_slice(&mu[s_off..s_off + copy_w]);
                    }
                }
            }
            return Ok(out);
        }
        let mut out = vec![0.0f32; self.z_dim * f_lat * h_lat * w_lat];
        let ff = self.encode_first_frame_rgb(rgb, width, height, h_lat, w_lat);
        let hw = h_lat * w_lat;
        for ch in 0..self.z_dim {
            let d_off = (ch * f_lat) * hw;
            out[d_off..d_off + hw].copy_from_slice(&ff[ch * hw..(ch + 1) * hw]);
        }
        Ok(out)
    }

    pub fn encode_first_frame_rgb(&self, rgb: &[u8], width: usize, height: usize, h_lat: usize, w_lat: usize) -> Vec<f32> {
        if self.encoder.is_some() {
            if let Ok(v) = self.encode_i2v_cond_rgb(rgb, width, height, 1, 1, h_lat, w_lat) {
                return v;
            }
        }
        let mut out = vec![0.0f32; self.z_dim * h_lat * w_lat];
        let sh = (height as f32) / (h_lat.max(1) as f32);
        let sw = (width as f32) / (w_lat.max(1) as f32);
        for ly in 0..h_lat {
            let py = ((ly as f32 + 0.5) * sh).clamp(0.0, (height.saturating_sub(1)) as f32) as usize;
            for lx in 0..w_lat {
                let px = ((lx as f32 + 0.5) * sw).clamp(0.0, (width.saturating_sub(1)) as f32) as usize;
                let off = (py * width + px) * 3;
                let r = (rgb[off] as f32 / 127.5) - 1.0;
                let g = (rgb[off + 1] as f32 / 127.5) - 1.0;
                let b = (rgb[off + 2] as f32 / 127.5) - 1.0;
                for ch in 0..self.z_dim {
                    let base = match ch % 3 { 0 => r, 1 => g, _ => b };
                    out[ch * h_lat * w_lat + ly * w_lat + lx] = (base - self.latents_mean[ch]) / self.latents_std[ch].max(1e-4);
                }
            }
        }
        out
    }
}
