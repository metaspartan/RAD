use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::{H3VaeConfig, H3_IMAGENET_MEAN, H3_IMAGENET_STD};
use crate::dit::build_rope_3d;

pub(crate) fn use_fused_vae_nax_qkv() -> bool {
    #[cfg(target_os = "macos")]
    {
        if std::env::var("RAD_FLUX_SAGE2").map(|v| v == "0").unwrap_or(false) {
            return false;
        }
        unsafe { ops::rad_mtl_has_nax() != 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

struct VaeVitBlock {
    norm1: DevBuf,
    norm2: DevBuf,
    to_qkv: Option<GpuLinear>,
    to_q: Option<GpuLinear>,
    to_k: Option<GpuLinear>,
    to_v: Option<GpuLinear>,
    to_out: GpuLinear,
    ff_in: GpuLinear,
    ff_out: GpuLinear,
    is_swiglu: bool,
    scale1: DevBuf,
    scale2: DevBuf,
}

pub struct H3Vae3D {
    pub cfg: H3VaeConfig,
    is_vit3d_real: bool,
    post_quant_w: Option<Vec<f32>>,
    post_quant_b: Option<Vec<f32>>,
    proj_in: GpuLinear,
    proj_out: GpuLinear,
    norm_out: DevBuf,
    norm_out_ln_mod: Option<DevBuf>,
    d_reg: DevBuf,
    n_suffix: usize,
    d_ones: DevBuf,
    blocks: Vec<VaeVitBlock>,
    stream: HipStream,
    scratch_seq: usize,
    scratch_ntok: usize,
    d_in: DevBuf,
    d_states: DevBuf,
    d_norm: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_attn: DevBuf,
    d_proj: DevBuf,
    d_ff: DevBuf,
    d_ff_act: DevBuf,
    d_xq: DevBuf,
    d_cos: DevBuf,
    d_sin: DevBuf,
    d_rgb: DevBuf,
    rope_key: Option<(usize, usize, usize, usize)>,
    vae_path: std::path::PathBuf,
}

unsafe impl Send for H3Vae3D {}

pub fn build_vae_rope_3d_interleaved(
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    n_suffix: usize,
    hd: usize,
    rot_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n_tok = f_lat * h_lat * w_lat;
    let total = n_tok + n_suffix;
    let mut cos = vec![1.0f32; total * hd];
    let mut sin = vec![0.0f32; total * hd];
    let half_rot = (rot_dim / 2).min(hd / 2);
    let d_axis = half_rot / 3;
    let mut inv_freq = vec![0.0f32; d_axis];
    for i in 0..d_axis {
        inv_freq[i] = 1.0 / theta.powf((i as f32) / (d_axis.max(1) as f32));
    }
    let scale = 2.0 * std::f32::consts::PI;
    let mut idx = 0usize;
    for t in 0..f_lat {
        let ct = 2.0 * ((t as f32 + 0.5) / (f_lat.max(1) as f32)) - 1.0;
        for y in 0..h_lat {
            let cy = 2.0 * ((y as f32 + 0.5) / (h_lat.max(1) as f32)) - 1.0;
            for x in 0..w_lat {
                let cx = 2.0 * ((x as f32 + 0.5) / (w_lat.max(1) as f32)) - 1.0;
                let base = idx * hd;
                for i in 0..d_axis {
                    let at = scale * ct * inv_freq[i];
                    let (st, ct_v) = at.sin_cos();
                    cos[base + 2 * i] = ct_v;
                    cos[base + 2 * i + 1] = ct_v;
                    sin[base + 2 * i] = st;
                    sin[base + 2 * i + 1] = st;
                    let ah = scale * cy * inv_freq[i];
                    let (sh, ch_v) = ah.sin_cos();
                    let jh = d_axis + i;
                    cos[base + 2 * jh] = ch_v;
                    cos[base + 2 * jh + 1] = ch_v;
                    sin[base + 2 * jh] = sh;
                    sin[base + 2 * jh + 1] = sh;
                    let aw = scale * cx * inv_freq[i];
                    let (sw, cw_v) = aw.sin_cos();
                    let jw = 2 * d_axis + i;
                    cos[base + 2 * jw] = cw_v;
                    cos[base + 2 * jw + 1] = cw_v;
                    sin[base + 2 * jw] = sw;
                    sin[base + 2 * jw + 1] = sw;
                }
                idx += 1;
            }
        }
    }
    (cos, sin)
}

pub fn build_head_split_half_perm(nh: usize, hd: usize, rot_dim: usize, qkv_stride: usize, qkv_offset: usize) -> Vec<usize> {
    let half_rot = rot_dim / 2;
    let mut rows = Vec::with_capacity(nh * hd);
    for h in 0..nh {
        let base = h * qkv_stride + qkv_offset;
        for i in 0..half_rot {
            rows.push(base + i);
            rows.push(base + i + half_rot);
        }
        for j in rot_dim..hd {
            rows.push(base + j);
        }
    }
    rows
}

fn finalize_frame_rgb(frame_chw: &[f32], out_h: usize, out_w: usize, imagenet: bool) -> Vec<u8> {
    let hw = out_h * out_w;
    let mut rgb = vec![0u8; hw * 3];
    for p in 0..hw {
        for ch in 0..3 {
            let raw = frame_chw[ch * hw + p];
            let v = if imagenet {
                (raw * H3_IMAGENET_STD[ch] + H3_IMAGENET_MEAN[ch]).clamp(0.0, 1.0)
            } else {
                (raw * 0.5 + 0.5).clamp(0.0, 1.0)
            };
            rgb[p * 3 + ch] = (v * 255.0).round() as u8;
        }
    }
    rgb
}

fn finalize_frames_rgb_par(frames_chw: &[Vec<f32>], limit: usize, out_h: usize, out_w: usize, imagenet: bool) -> Vec<Vec<u8>> {
    let take = frames_chw.len().min(limit);
    if take <= 1 {
        return frames_chw[..take].iter().map(|f| finalize_frame_rgb(f, out_h, out_w, imagenet)).collect();
    }
    let mut out = vec![Vec::new(); take];
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(take).min(8);
    let chunk = (take + n_thr - 1) / n_thr;
    std::thread::scope(|s| {
        for (ci, dst_chunk) in out.chunks_mut(chunk).enumerate() {
            let start = ci * chunk;
            let src_chunk = &frames_chw[start..start + dst_chunk.len()];
            s.spawn(move || {
                for (d, f) in dst_chunk.iter_mut().zip(src_chunk.iter()) {
                    *d = finalize_frame_rgb(f, out_h, out_w, imagenet);
                }
            });
        }
    });
    out
}

pub fn split_vae_tiles(input_len: usize, tile_size: usize, overlap_min: usize, stride: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if tile_size == 0 || tile_size >= input_len {
        return (vec![0], vec![input_len], Vec::new());
    }
    let mut n = (input_len + tile_size - 1) / tile_size;
    let mut overlaps;
    let remaining;
    loop {
        overlaps = vec![overlap_min; n.saturating_sub(1)];
        let sum_ov: usize = overlaps.iter().sum();
        if tile_size * n >= sum_ov + input_len {
            remaining = tile_size * n - sum_ov - input_len;
            break;
        }
        n += 1;
    }
    let rem_units = remaining / stride.max(1);
    let olen = overlaps.len();
    for i in 0..rem_units {
        if olen > 0 {
            overlaps[i % olen] += stride;
        }
    }
    let mut starts = vec![0usize];
    for &ov in &overlaps {
        let prev = *starts.last().unwrap();
        starts.push(prev + tile_size - ov);
    }
    (starts, vec![tile_size; n], overlaps)
}

pub fn unpack_vae_patches_chw(
    h_rgb: &[f32],
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    out_dim: usize,
    td: usize,
    sd: usize,
) -> Vec<Vec<f32>> {
    let out_h = h_lat * sd;
    let out_w = w_lat * sd;
    let hw = out_h * out_w;
    let out_f = f_lat * td;
    let mut frames = vec![vec![0.0f32; 3 * hw]; out_f];
    let pt_stride = sd * sd;
    let ch_stride = td * pt_stride;
    for ft in 0..f_lat {
        for yh in 0..h_lat {
            for xw in 0..w_lat {
                let tidx = (ft * h_lat + yh) * w_lat + xw;
                let p = &h_rgb[tidx * out_dim..(tidx + 1) * out_dim];
                for ch in 0..3 {
                    let ch_off = ch * ch_stride;
                    let dst_ch = ch * hw;
                    for dt in 0..td {
                        let fidx = ft * td + dt;
                        let dt_off = ch_off + dt * pt_stride;
                        let dst = &mut frames[fidx];
                        for dy in 0..sd {
                            let py = yh * sd + dy;
                            let row_src = dt_off + dy * sd;
                            let row_dst = dst_ch + py * out_w + xw * sd;
                            dst[row_dst..row_dst + sd].copy_from_slice(&p[row_src..row_src + sd]);
                        }
                    }
                }
            }
        }
    }
    frames
}

impl H3Vae3D {
    pub fn load(path: &Path, prefer_q4: bool) -> Result<Self> {
        let base_dir = if path.is_dir() { path } else { path.parent().unwrap_or_else(|| Path::new(".")) };
        let cfg_path = if base_dir.join("vae_config.json").is_file() {
            base_dir.join("vae_config.json")
        } else {
            base_dir.join("config.json")
        };
        let mut cfg = H3VaeConfig::from_json_file(&cfg_path);
        let src = WeightSource::open(path)?;
        if src.has_tensor("latents_mean") {
            let m = src.load_f32("latents_mean")?;
            if m.len() == cfg.latent_channels {
                cfg.latents_mean = m;
            }
        }
        if src.has_tensor("latents_std") {
            let st = src.load_f32("latents_std")?;
            if st.len() == cfg.latent_channels {
                cfg.latents_std = st;
            }
        }
        let is_vit3d_real = src.has_tensor("decoder.x_embedder.weight")
            || src.has_tensor("decoder.transformer_blocks.0.attn.to_qkv.weight");
        let post_quant_w = if src.has_tensor("post_quant_conv.weight") {
            Some(src.load_f32("post_quant_conv.weight")?)
        } else {
            None
        };
        let post_quant_b = if src.has_tensor("post_quant_conv.bias") {
            Some(src.load_f32("post_quant_conv.bias")?)
        } else {
            None
        };
        let lin_fmt = if is_vit3d_real || !prefer_q4 { LinearFormat::Q8_0 } else { LinearFormat::Q4_0 };
        let d = cfg.decoder_hidden();
        let nh = cfg.decoder_num_attention_heads;
        let hd = cfg.decoder_attention_head_dim;
        let rot_dim = ((hd as f32) * cfg.decoder_rope_dim_ratio).round() as usize;
        let proj_in = src.load_linear_first_of(
            &["decoder.x_embedder.weight", "decoder.proj_in.weight"],
            &["decoder.x_embedder.bias", "decoder.proj_in.bias"],
            LinearFormat::F32,
        )?;
        let proj_out = src.load_linear_first_of(
            &["decoder.proj_out.weight"],
            &["decoder.proj_out.bias"],
            LinearFormat::F32,
        )?;
        let norm_out_w = if src.has_tensor("decoder.norm_out.weight") {
            src.load_f32("decoder.norm_out.weight")?
        } else {
            vec![1.0f32; d]
        };
        let norm_out = upload_f32(&norm_out_w)?;
        let norm_out_ln_mod = if src.has_tensor("decoder.norm_out.bias") {
            let norm_out_b = src.load_f32("decoder.norm_out.bias")?;
            let mut m = Vec::with_capacity(2 * d);
            for i in 0..d {
                m.push(norm_out_w[i] - 1.0);
            }
            m.extend_from_slice(&norm_out_b[..d]);
            Some(upload_f32(&m)?)
        } else {
            None
        };
        let n_reg = cfg.decoder_num_register_tokens;
        let mut reg_vec = if src.has_tensor("decoder.register_tokens") {
            src.load_f32("decoder.register_tokens")?
        } else {
            vec![0.0f32; n_reg.max(1) * d]
        };
        let n_suffix = if is_vit3d_real {
            reg_vec.resize((n_reg + 1) * d, 0.0);
            n_reg + 1
        } else if n_reg > 0 && reg_vec.len() >= n_reg * d {
            n_reg
        } else {
            0
        };
        let d_reg = upload_f32(&reg_vec)?;
        let d_ones = upload_f32(&vec![1.0f32; hd])?;
        let q_rows = build_head_split_half_perm(nh, hd, rot_dim, 3 * hd, 0);
        let k_rows = build_head_split_half_perm(nh, hd, rot_dim, 3 * hd, hd);
        let mut v_rows = Vec::with_capacity(nh * hd);
        for h in 0..nh {
            for j in 0..hd {
                v_rows.push(h * 3 * hd + 2 * hd + j);
            }
        }
        let mut blocks = Vec::with_capacity(cfg.decoder_num_layers);
        for i in 0..cfg.decoder_num_layers {
            let p = format!("decoder.transformer_blocks.{i}");
            let norm1 = src.load_f32_dev_first(&[&format!("{p}.norm1.weight")]).or_else(|_| upload_f32(&vec![1.0f32; d]))?;
            let norm2 = src.load_f32_dev_first(&[&format!("{p}.norm2.weight")]).or_else(|_| upload_f32(&vec![1.0f32; d]))?;
            let qkv_w = format!("{p}.attn.to_qkv.weight");
            let qkv_b = format!("{p}.attn.to_qkv.bias");
            let (to_qkv, to_q, to_k, to_v) = if src.has_tensor(&qkv_w) {
                let b_opt = if src.has_tensor(&qkv_b) { Some(qkv_b.as_str()) } else { None };
                if use_fused_vae_nax_qkv() && (hd == 128 || hd == 64) {
                    let mut all_rows = Vec::with_capacity(3 * nh * hd);
                    all_rows.extend_from_slice(&q_rows);
                    all_rows.extend_from_slice(&k_rows);
                    all_rows.extend_from_slice(&v_rows);
                    (Some(src.load_linear_row_perm(&qkv_w, b_opt, lin_fmt, &all_rows)?), None, None, None)
                } else {
                    (
                        None,
                        Some(src.load_linear_row_perm(&qkv_w, b_opt, lin_fmt, &q_rows)?),
                        Some(src.load_linear_row_perm(&qkv_w, b_opt, lin_fmt, &k_rows)?),
                        Some(src.load_linear_row_perm(&qkv_w, b_opt, lin_fmt, &v_rows)?),
                    )
                }
            } else {
                (
                    None,
                    Some(src.load_linear_first_of(&[&format!("{p}.attn.to_q.weight")], &[&format!("{p}.attn.to_q.bias")], lin_fmt)?),
                    Some(src.load_linear_first_of(&[&format!("{p}.attn.to_k.weight")], &[&format!("{p}.attn.to_k.bias")], lin_fmt)?),
                    Some(src.load_linear_first_of(&[&format!("{p}.attn.to_v.weight")], &[&format!("{p}.attn.to_v.bias")], lin_fmt)?),
                )
            };
            let to_out = src.load_linear_first_of(
                &[&format!("{p}.attn.to_out.weight"), &format!("{p}.attn.to_out.0.weight")],
                &[&format!("{p}.attn.to_out.bias"), &format!("{p}.attn.to_out.0.bias")],
                lin_fmt,
            )?;
            let ff_in = src.load_linear_first_of(
                &[&format!("{p}.ff.w1.weight"), &format!("{p}.ff.net.0.proj.weight")],
                &[&format!("{p}.ff.w1.bias"), &format!("{p}.ff.net.0.proj.bias")],
                lin_fmt,
            )?;
            let ff_out = src.load_linear_first_of(
                &[&format!("{p}.ff.w2.weight"), &format!("{p}.ff.net.2.weight")],
                &[&format!("{p}.ff.w2.bias"), &format!("{p}.ff.net.2.bias")],
                lin_fmt,
            )?;
            let is_swiglu = ff_in.n_out == ff_out.n_in * 2;
            let scale1 = src.load_f32_dev_first(&[&format!("{p}.scale1")]).or_else(|_| upload_f32(&vec![1.0f32; d]))?;
            let scale2 = src.load_f32_dev_first(&[&format!("{p}.scale2")]).or_else(|_| upload_f32(&vec![1.0f32; d]))?;
            blocks.push(VaeVitBlock { norm1, norm2, to_qkv, to_q, to_k, to_v, to_out, ff_in, ff_out, is_swiglu, scale1, scale2 });
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipStreamCreate failed rc={rc}"));
            }
        }
        Ok(Self {
            cfg,
            is_vit3d_real,
            post_quant_w,
            post_quant_b,
            proj_in,
            proj_out,
            norm_out,
            norm_out_ln_mod,
            d_reg,
            n_suffix,
            d_ones,
            blocks,
            stream,
            scratch_seq: 0,
            scratch_ntok: 0,
            d_in: dev_alloc(16)?,
            d_states: dev_alloc(16)?,
            d_norm: dev_alloc(16)?,
            d_q: dev_alloc(16)?,
            d_k: dev_alloc(16)?,
            d_v: dev_alloc(16)?,
            d_attn: dev_alloc(16)?,
            d_proj: dev_alloc(16)?,
            d_ff: dev_alloc(16)?,
            d_ff_act: dev_alloc(16)?,
            d_xq: dev_alloc(16)?,
            d_cos: dev_alloc(16)?,
            d_sin: dev_alloc(16)?,
            d_rgb: dev_alloc(16)?,
            rope_key: None,
            vae_path: path.to_path_buf(),
        })
    }

    pub fn encode_first_frame_rgb(&self, rgb: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
        let src = WeightSource::open(&self.vae_path)?;
        if !src.has_tensor("encoder.conv_in.weight") {
            return Err(anyhow!("H3 VAE checkpoint missing encoder.conv_in.weight"));
        }
        let mut keep: Vec<DevBuf> = Vec::new();
        let mut load_c3d_t1 = |prefix: &str| -> Result<(*const f32, *const f32, usize, usize, usize, usize)> {
            let wn = format!("{prefix}.weight");
            let sh = src.tensor_shape(&wn)?;
            let raw = src.load_f32(&wn)?;
            let bias = src.load_f32(&format!("{prefix}.bias"))?;
            let (cout, cin, kt, kh, kw) = if sh.len() == 5 {
                (sh[0], sh[1], sh[2], sh[3], sh[4])
            } else if sh.len() == 4 {
                (sh[0], sh[1], 1, sh[2], sh[3])
            } else {
                return Err(anyhow!("unexpected H3 encoder conv shape {:?} for {wn}", sh));
            };
            let mut w2d = vec![0.0f32; cout * cin * kh * kw];
            let spatial = kh * kw;
            let t = kt.saturating_sub(1);
            for o in 0..cout {
                for ci in 0..cin {
                    let dst_base = (o * cin + ci) * spatial;
                    let src_base = ((o * cin + ci) * kt + t) * spatial;
                    w2d[dst_base..dst_base + spatial].copy_from_slice(&raw[src_base..src_base + spatial]);
                }
            }
            let dw = upload_f32(&w2d)?;
            let db = upload_f32(&bias)?;
            let pw = dw.ptr as *const f32;
            let pb = db.ptr as *const f32;
            keep.push(dw);
            keep.push(db);
            Ok((pw, pb, cin, cout, kh, kw))
        };
        let mut h_scratch: Vec<f32> = Vec::new();
        let mut h_padded: Vec<f32> = Vec::new();
        let mut run_conv = |s: HipStream, x_buf: &DevBuf, y_buf: &DevBuf, pad_buf: &mut DevBuf, w: *const f32, b: *const f32, cin: usize, cout: usize, hin: usize, win: usize, kh: usize, kw: usize, stride: usize, pt: usize, pb: usize, pl: usize, pr: usize| -> Result<(usize, usize)> {
            let (in_ptr, hp, wp) = if pt > 0 || pb > 0 || pl > 0 || pr > 0 {
                unsafe { rad_hip::hipStreamSynchronize(s); }
                let n_in = cin * hin * win;
                if h_scratch.len() < n_in {
                    h_scratch.resize(n_in, 0.0);
                }
                let raw_in = unsafe { std::slice::from_raw_parts_mut(h_scratch.as_mut_ptr() as *mut u8, n_in * 4) };
                dev_copy_to_host(x_buf, raw_in)?;
                let hp = hin + pt + pb;
                let wp = win + pl + pr;
                let n_pad = cin * hp * wp;
                if h_padded.len() < n_pad {
                    h_padded.resize(n_pad, 0.0);
                }
                reflect_pad2d_chw(&h_scratch[..n_in], &mut h_padded[..n_pad], cin, hin, win, pt, pb, pl, pr);
                let raw_pad = unsafe { std::slice::from_raw_parts(h_padded.as_ptr() as *const u8, n_pad * 4) };
                dev_copy_from(pad_buf, raw_pad, Some(s))?;
                (pad_buf.ptr as *const f32, hp, wp)
            } else {
                (x_buf.ptr as *const f32, hin, win)
            };
            let hout = (hp - kh) / stride + 1;
            let wout = (wp - kw) / stride + 1;
            let rc = unsafe {
                ops_ext::rad_vae_conv2d(
                    s, in_ptr, w, b, y_buf.ptr as *mut f32,
                    cin as i32, cout as i32, hp as i32, wp as i32,
                    hout as i32, wout as i32, kh as i32, kw as i32,
                    stride as i32, 0,
                )
            };
            if rc != 0 {
                return Err(anyhow!("H3 encoder rad_vae_conv2d failed rc={rc}"));
            }
            Ok((hout, wout))
        };
        let run_gn = |s: HipStream, x: *const f32, y: *mut f32, prefix: &str, c: usize, h: usize, w: usize, keep_v: &mut Vec<DevBuf>| -> Result<()> {
            let gw = src.load_f32_dev(&format!("{prefix}.weight"))?;
            let gb = src.load_f32_dev(&format!("{prefix}.bias"))?;
            let rc = unsafe {
                ops_ext::rad_vae_groupnorm_silu(
                    s, x, gw.ptr as *const f32, gb.ptr as *const f32, y,
                    c as i32, h as i32, w as i32, 32, 1e-6, 1,
                )
            };
            keep_v.push(gw);
            keep_v.push(gb);
            if rc != 0 {
                return Err(anyhow!("H3 encoder groupnorm failed rc={rc}"));
            }
            Ok(())
        };
        let mut keep_gn: Vec<DevBuf> = Vec::new();
        let mut h = height;
        let mut w = width;
        let hw0 = h * w;
        let mut img_chw = vec![0.0f32; 3 * hw0];
        for p in 0..hw0 {
            for ch in 0..3 {
                let v = (rgb[p * 3 + ch] as f32) / 255.0;
                img_chw[ch * hw0 + p] = (v - H3_IMAGENET_MEAN[ch]) / H3_IMAGENET_STD[ch];
            }
        }
        let s = self.stream;
        let hw_pad0 = (height + 2) * (width + 2);
        let hw_pad_lo = ((height / 16).max(1) + 2) * ((width / 16).max(1) + 2);
        let max_bytes = (128 * hw_pad0 * 4).max(1024 * hw_pad_lo * 4) * 2;
        let mut buf_a = dev_alloc(max_bytes)?;
        let mut buf_b = dev_alloc(max_bytes)?;
        let mut buf_c = dev_alloc(max_bytes)?;
        let mut buf_pad = dev_alloc(max_bytes)?;
        let img_bytes = unsafe { std::slice::from_raw_parts(img_chw.as_ptr() as *const u8, img_chw.len() * 4) };
        dev_copy_from(&mut buf_a, img_bytes, Some(s))?;

        let (cw, cb, cin, cout, kh, kw) = load_c3d_t1("encoder.conv_in")?;
        run_conv(s, &buf_a, &buf_c, &mut buf_pad, cw, cb, cin, cout, h, w, kh, kw, 1, 1, 1, 1, 1)?;
        std::mem::swap(&mut buf_a, &mut buf_c);
        let mut cur_c = cout;

        for di in 0..6usize {
            for bi in 0..2usize {
                let bp = format!("encoder.down.{di}.block.{bi}");
                if !src.has_tensor(&format!("{bp}.conv1.weight")) {
                    break;
                }
                run_gn(s, buf_a.ptr as *const f32, buf_b.ptr as *mut f32, &format!("{bp}.norm1"), cur_c, h, w, &mut keep_gn)?;
                let (w1, b1, ci1, co1, kh1, kw1) = load_c3d_t1(&format!("{bp}.conv1"))?;
                run_conv(s, &buf_b, &buf_c, &mut buf_pad, w1, b1, ci1, co1, h, w, kh1, kw1, 1, 1, 1, 1, 1)?;
                run_gn(s, buf_c.ptr as *const f32, buf_b.ptr as *mut f32, &format!("{bp}.norm2"), co1, h, w, &mut keep_gn)?;
                let (w2, b2, ci2, co2, kh2, kw2) = load_c3d_t1(&format!("{bp}.conv2"))?;
                run_conv(s, &buf_b, &buf_c, &mut buf_pad, w2, b2, ci2, co2, h, w, kh2, kw2, 1, 1, 1, 1, 1)?;
                let sc_p = format!("{bp}.nin_shortcut");
                if src.has_tensor(&format!("{sc_p}.weight")) {
                    let (ws, bs, cis, cos, khs, kws) = load_c3d_t1(&sc_p)?;
                    run_conv(s, &buf_a, &buf_b, &mut buf_pad, ws, bs, cis, cos, h, w, khs, kws, 1, 0, 0, 0, 0)?;
                    unsafe {
                        ops::rad_vec_add(s, buf_b.ptr as *const f32, buf_c.ptr as *const f32, buf_c.ptr as *mut f32, (co2 * h * w) as i32);
                    }
                } else {
                    unsafe {
                        ops::rad_vec_add(s, buf_a.ptr as *const f32, buf_c.ptr as *const f32, buf_c.ptr as *mut f32, (co2 * h * w) as i32);
                    }
                }
                std::mem::swap(&mut buf_a, &mut buf_c);
                cur_c = co2;
            }
            let ds_p = format!("encoder.down.{di}.downsample.conv");
            if src.has_tensor(&format!("{ds_p}.weight")) {
                let (wd, bd, cid, cod, khd, kwd) = load_c3d_t1(&ds_p)?;
                let (hn, wn) = run_conv(s, &buf_a, &buf_c, &mut buf_pad, wd, bd, cid, cod, h, w, khd, kwd, 2, 0, 1, 0, 1)?;
                std::mem::swap(&mut buf_a, &mut buf_c);
                h = hn;
                w = wn;
                cur_c = cod;
            }
        }
        run_gn(s, buf_a.ptr as *const f32, buf_b.ptr as *mut f32, "encoder.norm_out", cur_c, h, w, &mut keep_gn)?;
        let (wo, bo, cio, coo, kho, kwo) = load_c3d_t1("encoder.conv_out")?;
        run_conv(s, &buf_b, &buf_c, &mut buf_pad, wo, bo, cio, coo, h, w, kho, kwo, 1, 1, 1, 1, 1)?;
        let out_c = if src.has_tensor("quant_conv.weight") {
            let (wq, bq, ciq, coq, khq, kwq) = load_c3d_t1("quant_conv")?;
            run_conv(s, &buf_c, &buf_b, &mut buf_pad, wq, bq, ciq, coq, h, w, khq, kwq, 1, 0, 0, 0, 0)?;
            std::mem::swap(&mut buf_c, &mut buf_b);
            coq
        } else {
            coo
        };
        unsafe { rad_hip::hipStreamSynchronize(s); }
        drop(keep_gn);
        drop(keep);
        let mut moments = vec![0.0f32; out_c * h * w];
        let raw_out = unsafe { std::slice::from_raw_parts_mut(moments.as_mut_ptr() as *mut u8, moments.len() * 4) };
        dev_copy_to_host(&buf_c, raw_out)?;
        let c_lat = self.cfg.latent_channels;
        let hw_lat = h * w;
        let sample_post = out_c >= 2 * c_lat
            && std::env::var("RAD_H3_VAE_ENCODE_MODE").map(|v| v != "mode").unwrap_or(true);
        let eps = if sample_post {
            crate::randn_vec(c_lat * hw_lat, 42)
        } else {
            Vec::new()
        };
        let mut lat = vec![0.0f32; c_lat * hw_lat];
        for ch in 0..c_lat {
            let mean = self.cfg.latents_mean.get(ch).copied().unwrap_or(0.0);
            let std = self.cfg.latents_std.get(ch).copied().unwrap_or(1.0);
            for p in 0..hw_lat {
                let idx = ch * hw_lat + p;
                let mut z = moments[idx];
                if sample_post {
                    let logvar = moments[(c_lat + ch) * hw_lat + p].clamp(-30.0, 20.0);
                    z += (0.5 * logvar).exp() * eps[idx];
                    z = round_f32_to_f16(z);
                }
                lat[idx] = (z - mean) / std;
            }
        }
        Ok(lat)
    }

    fn ensure_scratch(&mut self, seq: usize, n_tok: usize) -> Result<()> {
        let d = self.cfg.decoder_hidden();
        let ff_max = self.blocks.iter().map(|b| b.ff_in.n_out).max().unwrap_or(d * self.cfg.decoder_ffn_mult);
        let ff_inner = self.blocks.iter().map(|b| b.ff_out.n_in).max().unwrap_or(d * self.cfg.decoder_ffn_mult);
        if seq > self.scratch_seq {
            let max_q8 = d.max(ff_max).max(ff_inner);
            self.d_states = dev_alloc(seq * d * 4)?;
            self.d_norm = dev_alloc(seq * d * 4)?;
            let fused_qkv = self.blocks.iter().any(|b| b.to_qkv.is_some());
            self.d_q = dev_alloc(seq * (if fused_qkv { 3 * d } else { d }) * 4)?;
            self.d_k = dev_alloc(if fused_qkv { 16 } else { seq * d * 4 })?;
            self.d_v = dev_alloc(if fused_qkv { 16 } else { seq * d * 4 })?;
            self.d_attn = dev_alloc(seq * d * 4)?;
            self.d_proj = dev_alloc(seq * d * 4)?;
            self.d_ff = dev_alloc(seq * ff_max * 4)?;
            self.d_ff_act = dev_alloc(seq * ff_inner * 4)?;
            self.d_xq = dev_alloc(seq * (max_q8 / 32).max(1) * 40)?;
            self.d_cos = dev_alloc(seq * self.cfg.decoder_attention_head_dim * 4)?;
            self.d_sin = dev_alloc(seq * self.cfg.decoder_attention_head_dim * 4)?;
            self.scratch_seq = seq;
            self.rope_key = None;
        }
        if n_tok > self.scratch_ntok {
            let c = self.cfg.latent_channels;
            let out_dim = self.proj_out.n_out;
            self.d_in = dev_alloc(n_tok * c * 4)?;
            self.d_rgb = dev_alloc(n_tok * out_dim * 4)?;
            self.scratch_ntok = n_tok;
        }
        Ok(())
    }

    fn decode_chunk_chw(
        &mut self,
        z_denorm: &[f32],
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let c = self.cfg.latent_channels;
        let n_tok = f_lat * h_lat * w_lat;
        let mut tok_in = vec![0.0f32; n_tok * c];
        if let Some(ref pqw) = self.post_quant_w {
            let pqb = self.post_quant_b.as_deref();
            for t in 0..f_lat {
                for y in 0..h_lat {
                    for x in 0..w_lat {
                        let tidx = (t * h_lat + y) * w_lat + x;
                        let mut z_vec = [0.0f32; 32];
                        for ch in 0..c {
                            z_vec[ch] = z_denorm[(((ch * f_lat + t) * h_lat + y) * w_lat) + x];
                        }
                        for co in 0..c {
                            let mut acc = pqb.and_then(|b| b.get(co).copied()).unwrap_or(0.0);
                            let wrow = &pqw[co * c..(co + 1) * c];
                            for ci in 0..c {
                                acc += wrow[ci] * z_vec[ci];
                            }
                            tok_in[tidx * c + co] = acc;
                        }
                    }
                }
            }
        } else {
            for t in 0..f_lat {
                for y in 0..h_lat {
                    for x in 0..w_lat {
                        let tidx = (t * h_lat + y) * w_lat + x;
                        for ch in 0..c {
                            tok_in[tidx * c + ch] = z_denorm[(((ch * f_lat + t) * h_lat + y) * w_lat) + x];
                        }
                    }
                }
            }
        }

        let d = self.cfg.decoder_hidden();
        let nh = self.cfg.decoder_num_attention_heads as i32;
        let hd = self.cfg.decoder_attention_head_dim as i32;
        let n_suf = self.n_suffix;
        let seq = n_tok + n_suf;
        self.ensure_scratch(seq, n_tok)?;
        let s = self.stream;

        let rkey = (f_lat, h_lat, w_lat, n_suf);
        if self.rope_key != Some(rkey) {
            let (cos, sin) = if self.is_vit3d_real {
                let rot_dim = ((self.cfg.decoder_attention_head_dim as f32) * self.cfg.decoder_rope_dim_ratio).round() as usize;
                build_vae_rope_3d_interleaved(f_lat, h_lat, w_lat, n_suf, self.cfg.decoder_attention_head_dim, rot_dim, self.cfg.decoder_rope_theta)
            } else {
                build_rope_3d(f_lat, h_lat, w_lat, n_suf, self.cfg.decoder_attention_head_dim, self.cfg.decoder_rope_theta)
            };
            let cos_raw = unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) };
            let sin_raw = unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) };
            dev_copy_from(&mut self.d_cos, cos_raw, Some(s))?;
            dev_copy_from(&mut self.d_sin, sin_raw, Some(s))?;
            self.rope_key = Some(rkey);
        }

        let in_raw = unsafe { std::slice::from_raw_parts(tok_in.as_ptr() as *const u8, tok_in.len() * 4) };
        dev_copy_from(&mut self.d_in, in_raw, Some(s))?;
        if self.is_vit3d_real {
            self.proj_in.matmul(s, self.d_in.ptr as *const f32, self.d_xq.ptr, self.d_states.ptr as *mut f32, n_tok)?;
            if n_suf > 0 {
                let dst = unsafe { (self.d_states.ptr as *mut f32).add(n_tok * d) as *mut core::ffi::c_void };
                let rc = unsafe { rad_hip::hipMemcpyAsync(dst, self.d_reg.ptr, n_suf * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s) };
                if rc != rad_hip::HIP_SUCCESS {
                    return Err(anyhow!("hipMemcpyAsync suffix_tokens failed rc={rc}"));
                }
            }
        } else {
            if n_suf > 0 {
                let rc = unsafe { rad_hip::hipMemcpyAsync(self.d_states.ptr, self.d_reg.ptr, n_suf * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s) };
                if rc != rad_hip::HIP_SUCCESS {
                    return Err(anyhow!("hipMemcpyAsync reg_tokens failed rc={rc}"));
                }
            }
            let vid_ptr = unsafe { (self.d_states.ptr as *mut f32).add(n_suf * d) };
            self.proj_in.matmul(s, self.d_in.ptr as *const f32, self.d_xq.ptr, vid_ptr, n_tok)?;
        }

        for blk in &self.blocks {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.d_states.ptr as *const f32, blk.norm1.ptr as *const f32, self.d_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.decoder_norm_eps, 0.0);
                ops::rad_quantize_q8_1(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, d as i32, seq as i32);
            }
            if let Some(ref qkv) = blk.to_qkv {
                qkv.matmul_prequant(s, self.d_xq.ptr, self.d_norm.ptr as *const f32, self.d_q.ptr as *mut f32, seq)?;
                unsafe {
                    ops_ext::rad_flux_qk_norm_rope(s, self.d_q.ptr as *mut f32, std::ptr::null_mut(), self.d_ones.ptr as *const f32, self.d_ones.ptr as *const f32, self.d_cos.ptr as *const f32, self.d_sin.ptr as *const f32, seq as i32, nh, hd, self.cfg.decoder_norm_eps);
                    ops_ext::rad_flux_bidir_attn(s, self.d_q.ptr as *const f32, std::ptr::null(), std::ptr::null(), self.d_attn.ptr as *mut f32, seq as i32, nh, hd);
                }
            } else {
                blk.to_q.as_ref().unwrap().matmul_prequant(s, self.d_xq.ptr, self.d_norm.ptr as *const f32, self.d_q.ptr as *mut f32, seq)?;
                blk.to_k.as_ref().unwrap().matmul_prequant(s, self.d_xq.ptr, self.d_norm.ptr as *const f32, self.d_k.ptr as *mut f32, seq)?;
                blk.to_v.as_ref().unwrap().matmul_prequant(s, self.d_xq.ptr, self.d_norm.ptr as *const f32, self.d_v.ptr as *mut f32, seq)?;
                unsafe {
                    ops_ext::rad_flux_qk_norm_rope(s, self.d_q.ptr as *mut f32, self.d_k.ptr as *mut f32, self.d_ones.ptr as *const f32, self.d_ones.ptr as *const f32, self.d_cos.ptr as *const f32, self.d_sin.ptr as *const f32, seq as i32, nh, hd, self.cfg.decoder_norm_eps);
                    ops_ext::rad_flux_bidir_attn(s, self.d_q.ptr as *const f32, self.d_k.ptr as *const f32, self.d_v.ptr as *const f32, self.d_attn.ptr as *mut f32, seq as i32, nh, hd);
                }
            }
            blk.to_out.matmul(s, self.d_attn.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, self.d_states.ptr as *mut f32, self.d_proj.ptr as *const f32, std::ptr::null(), blk.scale1.ptr as *const f32, d as i32, seq as i32);
                ops_ext::rad_llm_rmsnorm(s, self.d_states.ptr as *const f32, blk.norm2.ptr as *const f32, self.d_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.decoder_norm_eps, 0.0);
            }
            blk.ff_in.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_ff.ptr as *mut f32, seq)?;
            if blk.is_swiglu {
                let need_q8 = matches!(blk.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
                unsafe { ops_ext::rad_flux_swiglu_split(s, self.d_ff.ptr as *const f32, self.d_ff_act.ptr as *mut f32, self.d_xq.ptr, blk.ff_out.n_in as i32, seq as i32, need_q8); }
                if need_q8 != 0 {
                    blk.ff_out.matmul_prequant(s, self.d_xq.ptr, self.d_ff_act.ptr as *const f32, self.d_proj.ptr as *mut f32, seq)?;
                } else {
                    blk.ff_out.matmul(s, self.d_ff_act.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, seq)?;
                }
            } else {
                unsafe { ops_ext::rad_flux_silu(s, self.d_ff.ptr as *const f32, self.d_ff_act.ptr as *mut f32, (seq * blk.ff_out.n_in) as i32); }
                blk.ff_out.matmul(s, self.d_ff_act.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, seq)?;
            }
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, self.d_states.ptr as *mut f32, self.d_proj.ptr as *const f32, std::ptr::null(), blk.scale2.ptr as *const f32, d as i32, seq as i32);
            }
        }

        let out_dim = self.proj_out.n_out;
        let vid_src = if self.is_vit3d_real {
            self.d_states.ptr as *const f32
        } else {
            unsafe { (self.d_states.ptr as *const f32).add(n_suf * d) }
        };
        if let Some(ref ln_mod) = self.norm_out_ln_mod {
            unsafe {
                ops_ext::rad_flux_adaln_mod(s, vid_src, ln_mod.ptr as *const f32, self.d_norm.ptr as *mut f32, d as i32, n_tok as i32, self.cfg.decoder_norm_eps, 1);
            }
        } else {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, vid_src, self.norm_out.ptr as *const f32, self.d_norm.ptr as *mut f32, d as i32, n_tok as i32, self.cfg.decoder_norm_eps, 0.0);
            }
        }
        self.proj_out.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_rgb.ptr as *mut f32, n_tok)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let mut h_rgb = vec![0.0f32; n_tok * out_dim];
        let raw = unsafe { std::slice::from_raw_parts_mut(h_rgb.as_mut_ptr() as *mut u8, h_rgb.len() * 4) };
        dev_copy_to_host(&self.d_rgb, raw)?;

        let sd = self.cfg.spatial_downsample;
        let td = self.cfg.temporal_downsample;
        Ok(unpack_vae_patches_chw(&h_rgb, f_lat, h_lat, w_lat, out_dim, td, sd))
    }

    fn decode_chunk_adaptive_chw(
        &mut self,
        z_denorm: &[f32],
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let sd = self.cfg.spatial_downsample;
        let out_h = h_lat * sd;
        let out_w = w_lat * sd;
        let tile_sz = self.cfg.tile_size;
        if !self.is_vit3d_real || !self.cfg.decoder_tiling || (out_h <= tile_sz && out_w <= tile_sz) {
            return self.decode_chunk_chw(z_denorm, f_lat, h_lat, w_lat);
        }
        let c = self.cfg.latent_channels;
        let td = self.cfg.temporal_downsample;
        let out_f = f_lat * td;
        let hw = out_h * out_w;
        let (y_idx, y_len, y_ov) = split_vae_tiles(out_h, tile_sz, self.cfg.tile_overlap_min, sd);
        let (x_idx, x_len, x_ov) = split_vae_tiles(out_w, tile_sz, self.cfg.tile_overlap_min, sd);

        let mut canvas = vec![vec![0.0f32; 3 * hw]; out_f];
        let mut prev_strip: Option<Vec<Vec<f32>>> = None;
        let mut out_y = 0usize;

        for ti in 0..y_idx.len() {
            let zy0 = y_idx[ti] / sd;
            let zyl = y_len[ti] / sd;
            let ov_top = if ti > 0 { y_ov[ti - 1] } else { 0 };
            let ov_bot = if ti + 1 < y_idx.len() { y_ov[ti] } else { 0 };
            let mut new_strip: Option<Vec<Vec<f32>>> = if ov_bot > 0 {
                Some(vec![vec![0.0f32; 3 * ov_bot * out_w]; out_f])
            } else {
                None
            };
            let mut left_tail: Option<Vec<Vec<f32>>> = None;
            let mut out_x = 0usize;
            let mut kept_h = 0usize;

            for tj in 0..x_idx.len() {
                let zx0 = x_idx[tj] / sd;
                let zxl = x_len[tj] / sd;
                let mut z_tile = vec![0.0f32; c * f_lat * zyl * zxl];
                for ch in 0..c {
                    for ft in 0..f_lat {
                        for ly in 0..zyl {
                            let src_off = (((ch * f_lat + ft) * h_lat + (zy0 + ly)) * w_lat) + zx0;
                            let dst_off = ((ch * f_lat + ft) * zyl + ly) * zxl;
                            z_tile[dst_off..dst_off + zxl].copy_from_slice(&z_denorm[src_off..src_off + zxl]);
                        }
                    }
                }
                let mut tile = self.decode_chunk_chw(&z_tile, f_lat, zyl, zxl)?;
                let th = y_len[ti];
                let tw = x_len[tj];
                if ti > 0 {
                    let strip = prev_strip.as_ref().unwrap();
                    let be = ov_top.min(th);
                    let x0 = x_idx[tj];
                    for f in 0..out_f {
                        let a = &strip[f];
                        let b = &mut tile[f];
                        for ch in 0..3 {
                            let a_ch = ch * ov_top * out_w;
                            let b_ch = ch * th * tw;
                            for py in 0..be {
                                let wb = (py as f32) / (be as f32);
                                let wa = 1.0 - wb;
                                let a_row = a_ch + (ov_top - be + py) * out_w + x0;
                                let b_row = b_ch + py * tw;
                                for px in 0..tw {
                                    b[b_row + px] = a[a_row + px] * wa + b[b_row + px] * wb;
                                }
                            }
                        }
                    }
                }
                if tj > 0 {
                    let lt = left_tail.as_ref().unwrap();
                    let ov_l = x_ov[tj - 1];
                    let be = ov_l.min(tw);
                    for f in 0..out_f {
                        let a = &lt[f];
                        let b = &mut tile[f];
                        for ch in 0..3 {
                            let a_ch = ch * th * ov_l;
                            let b_ch = ch * th * tw;
                            for py in 0..th {
                                let a_row = a_ch + py * ov_l + (ov_l - be);
                                let b_row = b_ch + py * tw;
                                for px in 0..be {
                                    let wb = (px as f32) / (be as f32);
                                    let wa = 1.0 - wb;
                                    b[b_row + px] = a[a_row + px] * wa + b[b_row + px] * wb;
                                }
                            }
                        }
                    }
                }
                let ov_r = if tj + 1 < x_idx.len() { x_ov[tj] } else { 0 };
                let keep_w = tw - ov_r;
                if ov_r > 0 {
                    let mut lt = vec![vec![0.0f32; 3 * th * ov_r]; out_f];
                    for f in 0..out_f {
                        let src = &tile[f];
                        let dst = &mut lt[f];
                        for ch in 0..3 {
                            for py in 0..th {
                                let sr = ch * th * tw + py * tw + keep_w;
                                let dr = ch * th * ov_r + py * ov_r;
                                dst[dr..dr + ov_r].copy_from_slice(&src[sr..sr + ov_r]);
                            }
                        }
                    }
                    left_tail = Some(lt);
                } else {
                    left_tail = None;
                }
                let keep_h = th - ov_bot;
                if let Some(ref mut ns) = new_strip {
                    for f in 0..out_f {
                        let src = &tile[f];
                        let dst = &mut ns[f];
                        for ch in 0..3 {
                            for py in 0..ov_bot {
                                let sr = ch * th * tw + (keep_h + py) * tw;
                                let dr = ch * ov_bot * out_w + py * out_w + out_x;
                                dst[dr..dr + keep_w].copy_from_slice(&src[sr..sr + keep_w]);
                            }
                        }
                    }
                }
                for f in 0..out_f {
                    let src = &tile[f];
                    let dst = &mut canvas[f];
                    for ch in 0..3 {
                        for py in 0..keep_h {
                            let sr = ch * th * tw + py * tw;
                            let dr = ch * hw + (out_y + py) * out_w + out_x;
                            dst[dr..dr + keep_w].copy_from_slice(&src[sr..sr + keep_w]);
                        }
                    }
                }
                kept_h = keep_h;
                out_x += keep_w;
            }
            prev_strip = new_strip;
            out_y += kept_h;
        }
        Ok(canvas)
    }

    pub fn decode_frames(
        &mut self,
        latents: &[f32],
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<(Vec<Vec<u8>>, usize, usize)> {
        let c = self.cfg.latent_channels;
        let sd = self.cfg.spatial_downsample;
        let td = self.cfg.temporal_downsample;
        let out_h = h_lat * sd;
        let out_w = w_lat * sd;

        let mut z_denorm = vec![0.0f32; c * f_lat * h_lat * w_lat];
        for ch in 0..c {
            let mean = self.cfg.latents_mean.get(ch).copied().unwrap_or(0.0);
            let std = self.cfg.latents_std.get(ch).copied().unwrap_or(1.0);
            let base = ch * f_lat * h_lat * w_lat;
            for i in 0..(f_lat * h_lat * w_lat) {
                z_denorm[base + i] = latents[base + i] * std + mean;
            }
        }

        if !self.is_vit3d_real {
            let chw_frames = self.decode_chunk_chw(&z_denorm, f_lat, h_lat, w_lat)?;
            let rgb_frames: Vec<Vec<u8>> = chw_frames.iter().map(|f| finalize_frame_rgb(f, out_h, out_w, false)).collect();
            return Ok((rgb_frames, out_w, out_h));
        }

        let clip_len = self.cfg.clip_length.max(td);
        let tokens_chunk = (clip_len + td - 1) / td;
        let token_drop = self.cfg.token_drop;
        let token_overlap = (tokens_chunk - (token_drop % tokens_chunk)) % tokens_chunk;
        let frame_pre_pad = (td - (clip_len % td)) % td;
        let frame_overlap = (token_overlap * td).saturating_sub(frame_pre_pad);
        let chunk_dec = tokens_chunk * td;
        let split_count = if token_drop > 0 { 2 } else { 1 };
        let chunk_tok_len = tokens_chunk + token_overlap;
        let num_chunks = if f_lat <= chunk_tok_len {
            1
        } else {
            ((f_lat - token_overlap) + tokens_chunk - 1) / tokens_chunk
        };
        let total_lat = (num_chunks - 1) * tokens_chunk + chunk_tok_len;
        let hw_lat = h_lat * w_lat;

        let mut z_padded = vec![0.0f32; c * total_lat * hw_lat];
        for ch in 0..c {
            for t in 0..total_lat {
                let st = t.min(f_lat - 1);
                let src = &z_denorm[(ch * f_lat + st) * hw_lat..(ch * f_lat + st + 1) * hw_lat];
                let dst = &mut z_padded[(ch * total_lat + t) * hw_lat..(ch * total_lat + t + 1) * hw_lat];
                dst.copy_from_slice(src);
            }
        }

        let target_frames = if f_lat <= 2 {
            5usize
        } else if f_lat >= 2 && (f_lat - 2) % tokens_chunk == 0 {
            ((f_lat - 2) / tokens_chunk) * clip_len + 5
        } else {
            f_lat * td
        };

        let mut out_frames: Vec<Vec<u8>> = Vec::with_capacity(target_frames);
        let mut dec_overlap: Option<Vec<Vec<f32>>> = None;

        for ci in 0..num_chunks {
            let t0 = ci * tokens_chunk;
            let mut chunk_z = vec![0.0f32; c * chunk_tok_len * hw_lat];
            for ch in 0..c {
                for dt in 0..chunk_tok_len {
                    let src = &z_padded[(ch * total_lat + t0 + dt) * hw_lat..(ch * total_lat + t0 + dt + 1) * hw_lat];
                    let dst = &mut chunk_z[(ch * chunk_tok_len + dt) * hw_lat..(ch * chunk_tok_len + dt + 1) * hw_lat];
                    dst.copy_from_slice(src);
                }
            }
            let clip_dec = self.decode_chunk_adaptive_chw(&chunk_z, chunk_tok_len, h_lat, w_lat)?;
            for j in 0..split_count {
                let f0 = j * chunk_dec;
                let f1 = (f0 + chunk_dec).min(clip_dec.len());
                if f0 + frame_pre_pad >= f1 {
                    continue;
                }
                let mut part: Vec<Vec<f32>> = clip_dec[f0 + frame_pre_pad..f1].to_vec();
                if j == 0 {
                    if let Some(ov) = dec_overlap.take() {
                        let blend_n = ov.len().min(part.len()).min(frame_overlap);
                        for bi in 0..blend_n {
                            let wb = (bi as f32) / (blend_n as f32);
                            let wa = 1.0 - wb;
                            let a_f = &ov[ov.len() - blend_n + bi];
                            let b_f = &mut part[bi];
                            for (bv, &av) in b_f.iter_mut().zip(a_f.iter()) {
                                *bv = av * wa + (*bv) * wb;
                            }
                        }
                    }
                    let rem = target_frames.saturating_sub(out_frames.len());
                    if rem > 0 {
                        out_frames.extend(finalize_frames_rgb_par(&part, rem, out_h, out_w, true));
                    }
                } else {
                    dec_overlap = Some(part);
                }
            }
            if ci == num_chunks - 1 {
                if let Some(ov) = dec_overlap.take() {
                    let rem = target_frames.saturating_sub(out_frames.len());
                    if rem > 0 {
                        out_frames.extend(finalize_frames_rgb_par(&ov, rem, out_h, out_w, true));
                    }
                }
            }
        }
        Ok((out_frames, out_w, out_h))
    }
}

fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    let mut x = i;
    while x < 0 || x > last {
        if x < 0 {
            x = -x;
        }
        if x > last {
            x = 2 * last - x;
        }
    }
    x as usize
}

pub(crate) fn reflect_pad2d_chw(
    src: &[f32],
    dst: &mut [f32],
    c: usize,
    h: usize,
    w: usize,
    pt: usize,
    pb: usize,
    pl: usize,
    pr: usize,
) {
    let hp = h + pt + pb;
    let wp = w + pl + pr;
    let y_map: Vec<usize> = (0..hp).map(|yo| reflect_idx(yo as isize - pt as isize, h)).collect();
    let x_map: Vec<usize> = (0..wp).map(|xo| reflect_idx(xo as isize - pl as isize, w)).collect();
    let src_hw = h * w;
    let dst_hw = hp * wp;
    for ch in 0..c {
        let s_ch = &src[ch * src_hw..(ch + 1) * src_hw];
        let d_ch = &mut dst[ch * dst_hw..(ch + 1) * dst_hw];
        for yo in 0..hp {
            let s_row = &s_ch[y_map[yo] * w..(y_map[yo] + 1) * w];
            let d_row = &mut d_ch[yo * wp..(yo + 1) * wp];
            if pl == 0 && pr == 0 {
                d_row.copy_from_slice(s_row);
            } else {
                for xo in 0..pl {
                    d_row[xo] = s_row[x_map[xo]];
                }
                d_row[pl..pl + w].copy_from_slice(s_row);
                for xo in (pl + w)..wp {
                    d_row[xo] = s_row[x_map[xo]];
                }
            }
        }
    }
}

pub(crate) fn round_f32_to_f16(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    let hbits: u16 = if exp > 15 {
        (sign | 0x7BFF) as u16
    } else if exp < -24 {
        sign as u16
    } else if exp < -14 {
        let full = mant | 0x0080_0000;
        let shift = (-14 - exp + 13) as u32;
        let half_bit = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = full & mask;
        let mut sub = full >> shift;
        if rem > half_bit || (rem == half_bit && (sub & 1) != 0) {
            sub += 1;
        }
        (sign | sub) as u16
    } else {
        let he = (exp + 15) as u32;
        let rem = mant & 0x1FFF;
        let mut hm = mant >> 13;
        if rem > 0x1000 || (rem == 0x1000 && (hm & 1) != 0) {
            hm += 1;
        }
        if hm >= 0x400 {
            let he2 = he + 1;
            if he2 >= 31 {
                (sign | 0x7BFF) as u16
            } else {
                (sign | (he2 << 10)) as u16
            }
        } else {
            (sign | (he << 10) | hm) as u16
        }
    };
    let s32 = ((hbits & 0x8000) as u32) << 16;
    let e16 = ((hbits >> 10) & 0x1F) as i32;
    let m16 = (hbits & 0x03FF) as u32;
    if e16 == 0 {
        if m16 == 0 {
            f32::from_bits(s32)
        } else {
            let mut m = m16;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(s32 | (((e + 127) as u32) << 23) | (m << 13))
        }
    } else {
        f32::from_bits(s32 | (((e16 - 15 + 127) as u32) << 23) | (m16 << 13))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h3_reflect_pad2d_and_f16_round_exact() {
        let src = vec![
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
        ];
        let mut dst = vec![0.0f32; 4 * 5];
        reflect_pad2d_chw(&src, &mut dst, 1, 2, 3, 1, 1, 1, 1);
        assert_eq!(
            dst,
            vec![
                5.0, 4.0, 5.0, 6.0, 5.0,
                2.0, 1.0, 2.0, 3.0, 2.0,
                5.0, 4.0, 5.0, 6.0, 5.0,
                2.0, 1.0, 2.0, 3.0, 2.0,
            ]
        );
        let mut ds = vec![0.0f32; 3 * 4];
        reflect_pad2d_chw(&src, &mut ds, 1, 2, 3, 0, 1, 0, 1);
        assert_eq!(
            ds,
            vec![
                1.0, 2.0, 3.0, 2.0,
                4.0, 5.0, 6.0, 5.0,
                1.0, 2.0, 3.0, 2.0,
            ]
        );
        assert_eq!(round_f32_to_f16(1.0), 1.0);
        assert_eq!(round_f32_to_f16(-0.5), -0.5);
        assert!((round_f32_to_f16(0.123456) - 0.12347412).abs() < 1e-4);
    }
}
