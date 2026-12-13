use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::time::Instant;
use crate::config::{res_multistep_step, time_shift_sigma, H3TransformerConfig, H3_FRAME_PER_TOKEN, H3_FRAME_RESCALE};
use crate::vae::build_head_split_half_perm;

fn hash_f32_slice(data: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let step = (bytes.len() / 256).max(1);
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x100000001b3);
        i += step;
    }
    h ^ (bytes.len() as u64)
}

fn permute_head_vec(v: &[f32], hd: usize, rot_dim: usize) -> Vec<f32> {
    let half_rot = rot_dim / 2;
    let mut out = Vec::with_capacity(hd);
    for i in 0..half_rot {
        out.push(v[i]);
        out.push(v[i + half_rot]);
    }
    for j in rot_dim..hd {
        out.push(v[j]);
    }
    out
}

pub fn lerp_adaln_table(table: &[f32], n_rows: usize, dim: usize, t_val: f32) -> Vec<f32> {
    let pos = t_val.clamp(0.0, 1.0) * (n_rows.saturating_sub(1) as f32);
    let i0 = (pos.floor() as usize).min(n_rows.saturating_sub(2));
    let frac = pos - (i0 as f32);
    let mut out = vec![0.0f32; dim];
    let r0 = &table[i0 * dim..(i0 + 1) * dim];
    let r1 = &table[(i0 + 1) * dim..(i0 + 2) * dim];
    for j in 0..dim {
        out[j] = r0[j] * (1.0 - frac) + r1[j] * frac;
    }
    out
}

pub(crate) fn use_fused_nax_qkv() -> bool {
    #[cfg(target_os = "macos")]
    {
        if !std::env::var("RAD_FLUX_SAGE2").map(|v| v == "1").unwrap_or(false) {
            return false;
        }
        unsafe { ops::rad_mtl_has_nax() != 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

struct H3AttnBlock {
    norm1: DevBuf,
    norm2: DevBuf,
    adaln: Option<GpuLinear>,
    to_qkv: Option<GpuLinear>,
    to_q: Option<GpuLinear>,
    to_k: Option<GpuLinear>,
    to_v: Option<GpuLinear>,
    to_out: GpuLinear,
    norm_q: DevBuf,
    norm_k: DevBuf,
    ff_in: GpuLinear,
    ff_out: GpuLinear,
    is_swiglu: bool,
}

pub struct H3DiT {
    pub cfg: H3TransformerConfig,
    pub is_fl2va_real: bool,
    proj_in: GpuLinear,
    audio_proj_in: Option<GpuLinear>,
    proj_out: GpuLinear,
    audio_proj_out: Option<GpuLinear>,
    ctx_emb: GpuLinear,
    time_lin1: Option<GpuLinear>,
    time_lin2: Option<GpuLinear>,
    adaln_t_table: Option<(Vec<f32>, usize, usize)>,
    rope_inv_freq: Vec<f32>,
    refiner_blocks: Vec<H3AttnBlock>,
    refiner_final_norm: Option<DevBuf>,
    blocks: Vec<H3AttnBlock>,
    norm_out: DevBuf,
    norm_out_lin: GpuLinear,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_temb: DevBuf,
    buf_mod6: DevBuf,
    buf_mod6_all: DevBuf,
    buf_mod_tmp: DevBuf,
    buf_norm_out_mod: DevBuf,
    scratch_cap: usize,
    buf_states: DevBuf,
    buf_vid_proj: DevBuf,
    buf_norm: DevBuf,
    buf_q: DevBuf,
    buf_k: DevBuf,
    buf_v: DevBuf,
    buf_attn: DevBuf,
    buf_proj: DevBuf,
    buf_ff_in: DevBuf,
    buf_ff_act: DevBuf,
    buf_ff_out: DevBuf,
    buf_xq: DevBuf,
    buf_cos: DevBuf,
    buf_sin: DevBuf,
    buf_id_cos: DevBuf,
    buf_id_sin: DevBuf,
    buf_out_patch: DevBuf,
    buf_lat_patch: DevBuf,
    buf_cond_patch: DevBuf,
    buf_aud_in: DevBuf,
    buf_aud_out: DevBuf,
    buf_ref_aud: DevBuf,
    aud_cap: usize,
    ref_aud_cap: usize,
    buf_vel_cond: DevBuf,
    buf_txt_cache: DevBuf,
    buf_uncond_cache: DevBuf,
    rope_cache_key: Option<(usize, usize, usize, usize, usize, usize, usize, bool)>,
    txt_cache_key: Option<(usize, u64)>,
    uncond_cache_key: Option<(usize, u64)>,
    step_cache_key: Option<(u32, usize)>,
}

unsafe impl Send for H3DiT {}

fn load_h3_block(
    src: &WeightSource,
    prefix: &str,
    with_adaln: bool,
    is_fl2va_real: bool,
    hidden: usize,
    nh: usize,
    hd: usize,
    rot_dim: usize,
    lin_fmt: LinearFormat,
    adaln_fmt: LinearFormat,
) -> Result<H3AttnBlock> {
    let norm1 = src
        .load_f32_dev_first(&[&format!("{prefix}.norm1.weight")])
        .or_else(|_| upload_f32(&vec![1.0f32; hidden]))?;
    let norm2 = src
        .load_f32_dev_first(&[&format!("{prefix}.norm2.weight")])
        .or_else(|_| upload_f32(&vec![1.0f32; hidden]))?;
    let adaln = if with_adaln {
        Some(src.load_linear_first_of(
            &[&format!("{prefix}.adaln_proj.linear.weight"), &format!("{prefix}.adaln_proj.weight")],
            &[&format!("{prefix}.adaln_proj.linear.bias"), &format!("{prefix}.adaln_proj.bias")],
            adaln_fmt,
        )?)
    } else {
        None
    };
    let qkv_name = format!("{prefix}.attn.qkv_proj.weight");
    let (to_qkv, to_q, to_k, to_v) = if src.has_tensor(&qkv_name) {
        let q_dim = nh * hd;
        let q_rows = build_head_split_half_perm(nh, hd, rot_dim, hd, 0);
        let k_rows = build_head_split_half_perm(nh, hd, rot_dim, hd, q_dim);
        let v_rows: Vec<usize> = (2 * q_dim..3 * q_dim).collect();
        let qkv_b_name = format!("{prefix}.attn.qkv_proj.bias");
        let b_opt = if src.has_tensor(&qkv_b_name) { Some(qkv_b_name.as_str()) } else { None };
        if use_fused_nax_qkv() && q_dim <= 8192 && (hd == 128 || hd == 64) {
            let mut all_rows = Vec::with_capacity(3 * q_dim);
            all_rows.extend_from_slice(&q_rows);
            all_rows.extend_from_slice(&k_rows);
            all_rows.extend_from_slice(&v_rows);
            (Some(src.load_linear_row_perm(&qkv_name, b_opt, lin_fmt, &all_rows)?), None, None, None)
        } else {
            (
                None,
                Some(src.load_linear_row_perm(&qkv_name, b_opt, lin_fmt, &q_rows)?),
                Some(src.load_linear_row_perm(&qkv_name, b_opt, lin_fmt, &k_rows)?),
                Some(src.load_linear_row_perm(&qkv_name, b_opt, lin_fmt, &v_rows)?),
            )
        }
    } else {
        (
            None,
            Some(src.load_linear_first_of(&[&format!("{prefix}.attn.to_q.weight")], &[&format!("{prefix}.attn.to_q.bias")], lin_fmt)?),
            Some(src.load_linear_first_of(&[&format!("{prefix}.attn.to_k.weight")], &[&format!("{prefix}.attn.to_k.bias")], lin_fmt)?),
            Some(src.load_linear_first_of(&[&format!("{prefix}.attn.to_v.weight")], &[&format!("{prefix}.attn.to_v.bias")], lin_fmt)?),
        )
    };
    let to_out = src.load_linear_first_of(
        &[&format!("{prefix}.attn.out_proj.weight"), &format!("{prefix}.attn.to_out.0.weight"), &format!("{prefix}.attn.to_out.weight")],
        &[&format!("{prefix}.attn.out_proj.bias"), &format!("{prefix}.attn.to_out.0.bias")],
        lin_fmt,
    )?;
    let nq_raw = if let Some(n) = src.first_existing(&[&format!("{prefix}.attn.q_norm.weight"), &format!("{prefix}.attn.norm_q.weight")]) {
        src.load_f32(n)?
    } else {
        vec![1.0f32; hd]
    };
    let nk_raw = if let Some(n) = src.first_existing(&[&format!("{prefix}.attn.k_norm.weight"), &format!("{prefix}.attn.norm_k.weight")]) {
        src.load_f32(n)?
    } else {
        vec![1.0f32; hd]
    };
    let norm_q = if is_fl2va_real { upload_f32(&permute_head_vec(&nq_raw, hd, rot_dim))? } else { upload_f32(&nq_raw)? };
    let norm_k = if is_fl2va_real { upload_f32(&permute_head_vec(&nk_raw, hd, rot_dim))? } else { upload_f32(&nk_raw)? };
    let ff_in = src.load_linear_first_of(
        &[&format!("{prefix}.mlp.fc1.weight"), &format!("{prefix}.ff.net.0.proj.weight")],
        &[&format!("{prefix}.mlp.fc1.bias"), &format!("{prefix}.ff.net.0.proj.bias")],
        lin_fmt,
    )?;
    let ff_out = src.load_linear_first_of(
        &[&format!("{prefix}.mlp.fc2.weight"), &format!("{prefix}.ff.net.2.weight")],
        &[&format!("{prefix}.mlp.fc2.bias"), &format!("{prefix}.ff.net.2.bias")],
        lin_fmt,
    )?;
    let is_swiglu = ff_in.n_out == ff_out.n_in * 2;
    Ok(H3AttnBlock { norm1, norm2, adaln, to_qkv, to_q, to_k, to_v, to_out, norm_q, norm_k, ff_in, ff_out, is_swiglu })
}

pub fn sinusoidal_t_embed(t_scaled: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_max = (10000.0f32).ln();
    for i in 0..half {
        let freq = (-log_max * (i as f32) / (half.max(1) as f32)).exp();
        let ang = t_scaled * freq;
        out[i] = ang.cos();
        out[half + i] = ang.sin();
    }
    out
}

pub fn build_rope_3d(
    f_lat: usize,
    hp: usize,
    wp: usize,
    txt_len: usize,
    hd: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let d_t = half / 3;
    let d_h = half / 3;
    let d_w = half - d_t - d_h;
    let vid_len = f_lat * hp * wp;
    let total = txt_len + vid_len;
    let mut cos = vec![1.0f32; total * hd];
    let mut sin = vec![0.0f32; total * hd];
    let mut inv_t = vec![0.0f32; d_t];
    let mut inv_h = vec![0.0f32; d_h];
    let mut inv_w = vec![0.0f32; d_w];
    for i in 0..d_t { inv_t[i] = 1.0 / theta.powf((2 * i) as f32 / (2 * d_t).max(1) as f32); }
    for i in 0..d_h { inv_h[i] = 1.0 / theta.powf((2 * i) as f32 / (2 * d_h).max(1) as f32); }
    for i in 0..d_w { inv_w[i] = 1.0 / theta.powf((2 * i) as f32 / (2 * d_w).max(1) as f32); }
    for ti in 0..txt_len {
        let p = ti as f32;
        let base = ti * hd;
        for i in 0..d_t {
            let (s, c) = (p * inv_t[i]).sin_cos();
            cos[base + 2 * i] = c; cos[base + 2 * i + 1] = c;
            sin[base + 2 * i] = s; sin[base + 2 * i + 1] = s;
        }
    }
    let mut idx = txt_len;
    for t in 0..f_lat {
        for y in 0..hp {
            for x in 0..wp {
                let base = idx * hd;
                let ft = t as f32;
                let fy = y as f32;
                let fx = x as f32;
                for i in 0..d_t {
                    let (s, c) = (ft * inv_t[i]).sin_cos();
                    cos[base + 2 * i] = c; cos[base + 2 * i + 1] = c;
                    sin[base + 2 * i] = s; sin[base + 2 * i + 1] = s;
                }
                for i in 0..d_h {
                    let (s, c) = (fy * inv_h[i]).sin_cos();
                    let j = d_t + i;
                    cos[base + 2 * j] = c; cos[base + 2 * j + 1] = c;
                    sin[base + 2 * j] = s; sin[base + 2 * j + 1] = s;
                }
                for i in 0..d_w {
                    let (s, c) = (fx * inv_w[i]).sin_cos();
                    let j = d_t + d_h + i;
                    cos[base + 2 * j] = c; cos[base + 2 * j + 1] = c;
                    sin[base + 2 * j] = s; sin[base + 2 * j + 1] = s;
                }
                idx += 1;
            }
        }
    }
    (cos, sin)
}

pub fn build_h3_fl2va_rope_3d(
    txt_len: usize,
    cond_ft: usize,
    audio_t: usize,
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    hd: usize,
    inv_freq: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    build_h3_av_rope_3d(txt_len, cond_ft, 0, audio_t, f_lat, h_lat, w_lat, hd, inv_freq, false)
}

pub fn build_h3_av_rope_3d(
    txt_len: usize,
    cond_ft: usize,
    ref_audio_t: usize,
    audio_t: usize,
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    hd: usize,
    inv_freq: &[f32],
    is_ref2va: bool,
) -> (Vec<f32>, Vec<f32>) {
    let hp = h_lat / 2;
    let wp = w_lat / 2;
    let frame_rows = hp * wp;
    let area = ((h_lat * w_lat) as f64).sqrt();
    let ratio_h = (h_lat as f64) / area;
    let ratio_w = (w_lat as f64) / area;
    let mut h_axis = vec![0.0f64; hp];
    let mut w_axis = vec![0.0f64; wp];
    for y in 0..hp {
        h_axis[y] = ((y as f64) * (ratio_h / (hp as f64)) + (1.0 - ratio_h) * 0.5) * 32.0;
    }
    for x in 0..wp {
        w_axis[x] = ((x as f64) * (ratio_w / (wp as f64)) + (1.0 - ratio_w) * 0.5) * 32.0;
    }
    let cond_len = cond_ft * frame_rows;
    let ref_aud_len = ref_audio_t * 2;
    let aud_len = audio_t * 2;
    let vid_len = f_lat * frame_rows;
    let total = txt_len + cond_len + ref_aud_len + aud_len + vid_len;
    let mut pos = vec![[0.0f32; 3]; total];
    for ti in 0..txt_len {
        pos[ti] = [ti as f32, 0.0, 0.0];
    }
    let mut rotary_time = txt_len as f64;
    let mut cur = txt_len;
    let write_video_grid = |vt: usize, origin: f64, pos_arr: &mut [[f32; 3]], start: usize| -> usize {
        let mut t_acc = origin;
        let mut off = start;
        for ft in 0..vt {
            let pt = t_acc as f32;
            for y in 0..hp {
                let ph = h_axis[y] as f32;
                for x in 0..wp {
                    pos_arr[off] = [pt, ph, w_axis[x] as f32];
                    off += 1;
                }
            }
            t_acc += H3_FRAME_RESCALE * (H3_FRAME_PER_TOKEN[ft % 5] as f64);
        }
        off
    };
    if cond_ft > 0 {
        if is_ref2va {
            for _ in 0..cond_ft {
                let pt = rotary_time as f32;
                for y in 0..hp {
                    let ph = h_axis[y] as f32;
                    for x in 0..wp {
                        pos[cur] = [pt, ph, w_axis[x] as f32];
                        cur += 1;
                    }
                }
                rotary_time += 1.0;
            }
        } else if cond_ft == 2 {
            let mut total_span = 0.0f64;
            for ti in 0..f_lat {
                total_span += H3_FRAME_RESCALE * (H3_FRAME_PER_TOKEN[ti % 5] as f64);
            }
            let last_t = rotary_time + total_span - H3_FRAME_RESCALE;
            for (ci, &t_val) in [rotary_time, last_t].iter().enumerate() {
                let _ = ci;
                let pt = t_val as f32;
                for y in 0..hp {
                    let ph = h_axis[y] as f32;
                    for x in 0..wp {
                        pos[cur] = [pt, ph, w_axis[x] as f32];
                        cur += 1;
                    }
                }
            }
        } else {
            cur = write_video_grid(cond_ft, rotary_time, &mut pos, cur);
        }
    }
    let w_lo = w_axis.first().copied().unwrap_or(0.0) as f32;
    let w_hi = w_axis.last().copied().unwrap_or(0.0) as f32;
    if ref_audio_t > 0 {
        for t in 0..ref_audio_t {
            pos[cur + t] = [(rotary_time + t as f64) as f32, 0.0, w_lo];
            pos[cur + ref_audio_t + t] = [(rotary_time + t as f64) as f32, 0.0, w_hi];
        }
        cur += ref_aud_len;
        rotary_time += ref_audio_t as f64;
    }
    if audio_t > 0 {
        for t in 0..audio_t {
            pos[cur + t] = [(rotary_time + t as f64) as f32, 0.0, w_lo];
            pos[cur + audio_t + t] = [(rotary_time + t as f64) as f32, 0.0, w_hi];
        }
        cur += aud_len;
    }
    let _ = write_video_grid(f_lat, rotary_time, &mut pos, cur);

    let rf = inv_freq.len();
    let mut cos = vec![1.0f32; total * hd];
    let mut sin = vec![0.0f32; total * hd];
    for tok in 0..total {
        let [pt, ph, pw] = pos[tok];
        let base = tok * hd;
        for i in 0..rf {
            let f = inv_freq[i];
            let (st, ct) = (pt * f).sin_cos();
            cos[base + 2 * i] = ct; cos[base + 2 * i + 1] = ct;
            sin[base + 2 * i] = st; sin[base + 2 * i + 1] = st;
            let (sh, ch) = (ph * f).sin_cos();
            let jh = rf + i;
            cos[base + 2 * jh] = ch; cos[base + 2 * jh + 1] = ch;
            sin[base + 2 * jh] = sh; sin[base + 2 * jh + 1] = sh;
            let (sw, cw) = (pw * f).sin_cos();
            let jw = 2 * rf + i;
            cos[base + 2 * jw] = cw; cos[base + 2 * jw + 1] = cw;
            sin[base + 2 * jw] = sw; sin[base + 2 * jw + 1] = sw;
        }
    }
    (cos, sin)
}

pub fn patchify_3d(latents: &[f32], c: usize, f: usize, h: usize, w: usize, pt: usize, ph: usize, pw: usize) -> Vec<f32> {
    let ft = f / pt;
    let hp = h / ph;
    let wp = w / pw;
    let pdim = c * pt * ph * pw;
    let mut out = vec![0.0f32; ft * hp * wp * pdim];
    let mut tok = 0usize;
    for t0 in 0..ft {
        for y0 in 0..hp {
            for x0 in 0..wp {
                let mut k = 0usize;
                for ch in 0..c {
                    for dt in 0..pt {
                        for dy in 0..ph {
                            for dx in 0..pw {
                                let src_idx = (((ch * f + (t0 * pt + dt)) * h + (y0 * ph + dy)) * w) + (x0 * pw + dx);
                                out[tok * pdim + k] = latents[src_idx];
                                k += 1;
                            }
                        }
                    }
                }
                tok += 1;
            }
        }
    }
    out
}

pub fn unpatchify_3d(patches: &[f32], c: usize, f: usize, h: usize, w: usize, pt: usize, ph: usize, pw: usize) -> Vec<f32> {
    let ft = f / pt;
    let hp = h / ph;
    let wp = w / pw;
    let pdim = c * pt * ph * pw;
    let mut out = vec![0.0f32; c * f * h * w];
    let mut tok = 0usize;
    for t0 in 0..ft {
        for y0 in 0..hp {
            for x0 in 0..wp {
                let mut k = 0usize;
                for ch in 0..c {
                    for dt in 0..pt {
                        for dy in 0..ph {
                            for dx in 0..pw {
                                let dst_idx = (((ch * f + (t0 * pt + dt)) * h + (y0 * ph + dy)) * w) + (x0 * pw + dx);
                                out[dst_idx] = patches[tok * pdim + k];
                                k += 1;
                            }
                        }
                    }
                }
                tok += 1;
            }
        }
    }
    out
}

pub(crate) fn gpu_total_mem_bytes() -> usize {
    let mut free_b = 0usize;
    let mut total_b = 0usize;
    unsafe {
        if rad_hip::hipMemGetInfo(&mut free_b, &mut total_b) == rad_hip::HIP_SUCCESS {
            total_b
        } else {
            0
        }
    }
}

impl H3DiT {
    pub fn load(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        let cfg_path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).join("config.json")
        };
        let cfg = H3TransformerConfig::from_json_file(&cfg_path);
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let is_fl2va_real = src.has_tensor("blocks.0.attn.qkv_proj.weight")
            || src.has_tensor("adaln_t_table")
            || src.has_tensor("video_patch_proj.weight");
        let force_q8 = std::env::var("RAD_H3_Q8").map(|v| v == "1").unwrap_or(false);
        let force_q4 = std::env::var("RAD_H3_Q4").map(|v| v == "1").unwrap_or(false);
        let avoid_double_quant = is_fl2va_real && gpu_total_mem_bytes() >= (60usize << 30);
        let lin_fmt = if force_q8 {
            LinearFormat::Q8_0
        } else if force_q4 {
            LinearFormat::Q4_0
        } else if !prefer_q4 || avoid_double_quant {
            LinearFormat::Q8_0
        } else {
            LinearFormat::Q4_0
        };
        let adaln_fmt = if src.has_tensor("adaln_t_table") { LinearFormat::F32 } else { LinearFormat::Bf16 };
        let proj_in = src.load_linear_first_of(&["video_patch_proj.weight", "proj_in.weight"], &["video_patch_proj.bias", "proj_in.bias"], LinearFormat::F32)?;
        let audio_proj_in = if src.has_tensor("audio_patch_proj.weight") {
            Some(src.load_linear_first_of(&["audio_patch_proj.weight"], &["audio_patch_proj.bias"], LinearFormat::F32)?)
        } else {
            None
        };
        let proj_out = src.load_linear_first_of(&["final_layer.video_out.weight", "proj_out.weight"], &["final_layer.video_out.bias", "proj_out.bias"], LinearFormat::F32)?;
        let audio_proj_out = if src.has_tensor("final_layer.audio_out.weight") {
            Some(src.load_linear_first_of(&["final_layer.audio_out.weight"], &["final_layer.audio_out.bias"], LinearFormat::F32)?)
        } else {
            None
        };
        let ctx_emb = src.load_linear_first_of(&["condition_proj.weight", "context_embedder.weight"], &["condition_proj.bias", "context_embedder.bias"], lin_fmt)?;
        let adaln_t_table = if src.has_tensor("adaln_t_table") {
            let sh = src.tensor_shape("adaln_t_table")?;
            let vals = src.load_f32("adaln_t_table")?;
            let (nr, td) = if sh.len() >= 2 { (sh[0], sh[1]) } else { (1025, cfg.time_embed_dim) };
            Some((vals, nr, td))
        } else {
            None
        };
        let (time_lin1, time_lin2) = if adaln_t_table.is_none() {
            (
                Some(src.load_linear_first_of(&["time_embedder.linear_1.weight", "time_embedder.proj_in.weight"], &["time_embedder.linear_1.bias", "time_embedder.proj_in.bias"], LinearFormat::F32)?),
                Some(src.load_linear_first_of(&["time_embedder.linear_2.weight", "time_embedder.proj_out.weight"], &["time_embedder.linear_2.bias", "time_embedder.proj_out.bias"], LinearFormat::F32)?),
            )
        } else {
            (None, None)
        };
        let rope_inv_freq = if src.has_tensor("rope.inv_freq") {
            src.load_f32("rope.inv_freq")?
        } else {
            let rf = cfg.rope_freq_dim;
            (0..rf).map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / (2 * rf).max(1) as f32)).collect()
        };
        let rot_dim = rope_inv_freq.len() * 6;
        let nh = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let mut refiner_blocks = Vec::with_capacity(cfg.num_refiner_layers);
        for i in 0..cfg.num_refiner_layers {
            let p1 = format!("token_refiner.blocks.{i}");
            let p2 = format!("token_refiner.refiner_blocks.{i}");
            if src.has_tensor(&format!("{p1}.attn.qkv_proj.weight")) || src.has_tensor(&format!("{p1}.attn.to_q.weight")) {
                refiner_blocks.push(load_h3_block(&src, &p1, false, is_fl2va_real, cfg.hidden_size, nh, hd, rot_dim, lin_fmt, adaln_fmt)?);
            } else if src.has_tensor(&format!("{p2}.attn.to_q.weight")) {
                refiner_blocks.push(load_h3_block(&src, &p2, false, is_fl2va_real, cfg.hidden_size, nh, hd, rot_dim, lin_fmt, adaln_fmt)?);
            }
        }
        let refiner_final_norm = if src.has_tensor("token_refiner.final_norm.weight") {
            Some(src.load_f32_dev("token_refiner.final_norm.weight")?)
        } else {
            None
        };
        let blk_pfx = if src.has_tensor("blocks.0.attn.qkv_proj.weight") || src.has_tensor("blocks.0.attn.to_q.weight") {
            "blocks"
        } else {
            "transformer_blocks"
        };
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("{blk_pfx}.{i}");
            blocks.push(load_h3_block(&src, &p, true, is_fl2va_real, cfg.hidden_size, nh, hd, rot_dim, lin_fmt, adaln_fmt)?);
        }
        let norm_out = src
            .load_f32_dev_first(&["final_layer.norm.weight", "norm_out.norm.weight"])
            .or_else(|_| upload_f32(&vec![1.0f32; cfg.hidden_size]))?;
        let norm_out_lin = src.load_linear_first_of(
            &["final_layer.adaln_proj.linear.weight", "norm_out.linear.weight"],
            &["final_layer.adaln_proj.linear.bias", "norm_out.linear.bias"],
            LinearFormat::F32,
        )?;
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipStreamCreate failed rc={rc}"));
            }
        }
        let d = cfg.hidden_size;
        let tdim = adaln_t_table.as_ref().map(|t| t.2).unwrap_or(cfg.time_embed_dim);
        let n_blk = blocks.len().max(1);
        let adaln_out_max = blocks.first().and_then(|b| b.adaln.as_ref()).map(|a| a.n_out).unwrap_or(6 * d);
        let mod_all_bytes = if is_fl2va_real { 64 } else { n_blk * 6 * d * 4 };
        Ok(Self {
            buf_tsin: dev_alloc(cfg.freq_dim.max(256) * 4)?,
            buf_th: dev_alloc(cfg.time_embed_hidden_dim.max(d) * 4)?,
            buf_temb: dev_alloc(4 * tdim.max(d) * 4)?,
            buf_mod6: dev_alloc(6 * d * 4)?,
            buf_mod6_all: dev_alloc(mod_all_bytes)?,
            buf_mod_tmp: dev_alloc(4 * adaln_out_max * 4)?,
            buf_norm_out_mod: dev_alloc(4 * 2 * d * 4)?,
            scratch_cap: 0,
            buf_states: dev_alloc(16)?,
            buf_vid_proj: dev_alloc(16)?,
            buf_norm: dev_alloc(16)?,
            buf_q: dev_alloc(16)?,
            buf_k: dev_alloc(16)?,
            buf_v: dev_alloc(16)?,
            buf_attn: dev_alloc(16)?,
            buf_proj: dev_alloc(16)?,
            buf_ff_in: dev_alloc(16)?,
            buf_ff_act: dev_alloc(16)?,
            buf_ff_out: dev_alloc(16)?,
            buf_xq: dev_alloc(16)?,
            buf_cos: dev_alloc(16)?,
            buf_sin: dev_alloc(16)?,
            buf_id_cos: dev_alloc(16)?,
            buf_id_sin: dev_alloc(16)?,
            buf_out_patch: dev_alloc(16)?,
            buf_lat_patch: dev_alloc(16)?,
            buf_cond_patch: dev_alloc(16)?,
            buf_aud_in: dev_alloc(16)?,
            buf_aud_out: dev_alloc(16)?,
            buf_ref_aud: dev_alloc(16)?,
            aud_cap: 0,
            ref_aud_cap: 0,
            buf_vel_cond: dev_alloc(16)?,
            buf_txt_cache: dev_alloc(16)?,
            buf_uncond_cache: dev_alloc(16)?,
            rope_cache_key: None,
            txt_cache_key: None,
            uncond_cache_key: None,
            step_cache_key: None,
            cfg,
            is_fl2va_real,
            proj_in,
            audio_proj_in,
            proj_out,
            audio_proj_out,
            ctx_emb,
            time_lin1,
            time_lin2,
            adaln_t_table,
            rope_inv_freq,
            refiner_blocks,
            refiner_final_norm,
            blocks,
            norm_out,
            norm_out_lin,
            stream,
        })
    }

    fn ensure_scratch(&mut self, seq: usize, aud_len: usize, ref_aud_len: usize) -> Result<()> {
        if ref_aud_len > self.ref_aud_cap {
            self.buf_ref_aud = dev_alloc(ref_aud_len.max(64) * self.cfg.audio_in_channels.max(32) * 4)?;
            self.ref_aud_cap = ref_aud_len.max(64);
        }
        if aud_len > self.aud_cap {
            self.buf_aud_in = dev_alloc(aud_len.max(64) * self.cfg.audio_in_channels.max(32) * 4)?;
            self.buf_aud_out = dev_alloc(aud_len.max(64) * self.cfg.audio_in_channels.max(32) * 4)?;
            self.aud_cap = aud_len.max(64);
        }
        if seq <= self.scratch_cap {
            return Ok(());
        }
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        self.buf_states = dev_alloc(16)?;
        self.buf_vid_proj = dev_alloc(16)?;
        self.buf_norm = dev_alloc(16)?;
        self.buf_q = dev_alloc(16)?;
        self.buf_k = dev_alloc(16)?;
        self.buf_v = dev_alloc(16)?;
        self.buf_attn = dev_alloc(16)?;
        self.buf_proj = dev_alloc(16)?;
        self.buf_ff_in = dev_alloc(16)?;
        self.buf_ff_act = dev_alloc(16)?;
        self.buf_ff_out = dev_alloc(16)?;
        self.buf_xq = dev_alloc(16)?;
        let d = self.cfg.hidden_size;
        let qd = self.cfg.num_attention_heads * self.cfg.attention_head_dim;
        let ff_max = self.blocks.iter().map(|b| b.ff_in.n_out).max().unwrap_or(self.cfg.ffn_dim * 2);
        let ff_inner = self.blocks.iter().map(|b| b.ff_out.n_in).max().unwrap_or(self.cfg.ffn_dim);
        let max_q8 = d.max(qd).max(ff_max).max(ff_inner).max(self.cfg.text_dim);
        let pdim = self.cfg.patch_in_dim();
        self.buf_states = dev_alloc(seq * d * 4)?;
        self.buf_vid_proj = dev_alloc(if self.is_fl2va_real { 64 } else { seq * d * 4 })?;
        self.buf_norm = dev_alloc(seq * d * 4)?;
        let fused_qkv = self.blocks.iter().any(|b| b.to_qkv.is_some())
            || self.refiner_blocks.iter().any(|b| b.to_qkv.is_some());
        self.buf_q = dev_alloc(seq * (if fused_qkv { 3 * qd } else { qd }) * 4)?;
        self.buf_k = dev_alloc(if fused_qkv { 16 } else { seq * qd * 4 })?;
        self.buf_v = dev_alloc(if fused_qkv { 16 } else { seq * qd * 4 })?;
        self.buf_attn = dev_alloc(seq * qd * 4)?;
        self.buf_proj = dev_alloc(seq * d * 4)?;
        self.buf_ff_in = dev_alloc(seq * ff_max * 4)?;
        self.buf_ff_act = dev_alloc(seq * ff_inner * 4)?;
        self.buf_ff_out = dev_alloc(seq * d * 4)?;
        self.buf_xq = dev_alloc(seq * (max_q8 / 32).max(1) * 40)?;
        self.buf_cos = dev_alloc(seq * self.cfg.attention_head_dim * 4)?;
        self.buf_sin = dev_alloc(seq * self.cfg.attention_head_dim * 4)?;
        let id_len = seq.min(1024).max(64);
        let id_c = vec![1.0f32; id_len * self.cfg.attention_head_dim];
        let id_s = vec![0.0f32; id_len * self.cfg.attention_head_dim];
        self.buf_id_cos = upload_f32(&id_c)?;
        self.buf_id_sin = upload_f32(&id_s)?;
        self.buf_out_patch = dev_alloc(seq * pdim * 4)?;
        self.buf_lat_patch = dev_alloc(seq * pdim * 4)?;
        self.buf_cond_patch = dev_alloc(seq * pdim * 4)?;
        self.buf_vel_cond = dev_alloc(seq * pdim * 4)?;
        let txt_cap = seq.min(1024).max(64);
        self.buf_txt_cache = dev_alloc(txt_cap * d * 4)?;
        self.buf_uncond_cache = dev_alloc(txt_cap * d * 4)?;
        self.scratch_cap = seq;
        self.rope_cache_key = None;
        self.txt_cache_key = None;
        self.uncond_cache_key = None;
        self.step_cache_key = None;
        Ok(())
    }

    fn prepare_txt_cache(&mut self, txt_emb: &[f32], txt_len: usize, uncond_slot: bool) -> Result<()> {
        let s = self.stream;
        let d = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads as i32;
        let hd = self.cfg.attention_head_dim as i32;
        let key = (txt_len, hash_f32_slice(txt_emb));
        let hit = if uncond_slot { self.uncond_cache_key == Some(key) } else { self.txt_cache_key == Some(key) };
        if !hit {
            let txt_raw = unsafe { std::slice::from_raw_parts(txt_emb.as_ptr() as *const u8, txt_emb.len() * 4) };
            let mut d_txt_in = dev_alloc(txt_raw.len().max(16))?;
            dev_copy_from(&mut d_txt_in, txt_raw, Some(s))?;
            self.ctx_emb.matmul(s, d_txt_in.ptr as *const f32, self.buf_xq.ptr, self.buf_states.ptr as *mut f32, txt_len)?;
            for rb in &self.refiner_blocks {
                unsafe {
                    ops_ext::rad_llm_rmsnorm(s, self.buf_states.ptr as *const f32, rb.norm1.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, txt_len as i32, self.cfg.norm_eps, 0.0);
                    ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d as i32, txt_len as i32);
                }
                if let Some(ref qkv) = rb.to_qkv {
                    qkv.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, txt_len)?;
                    unsafe {
                        ops_ext::rad_flux_qk_norm_rope(
                            s, self.buf_q.ptr as *mut f32, std::ptr::null_mut(),
                            rb.norm_q.ptr as *const f32, rb.norm_k.ptr as *const f32,
                            self.buf_id_cos.ptr as *const f32, self.buf_id_sin.ptr as *const f32,
                            txt_len as i32, nh, hd, self.cfg.qk_norm_eps,
                        );
                        ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, std::ptr::null(), std::ptr::null(), self.buf_attn.ptr as *mut f32, txt_len as i32, nh, hd);
                    }
                } else {
                    rb.to_q.as_ref().unwrap().matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, txt_len)?;
                    rb.to_k.as_ref().unwrap().matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_k.ptr as *mut f32, txt_len)?;
                    rb.to_v.as_ref().unwrap().matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_v.ptr as *mut f32, txt_len)?;
                    unsafe {
                        ops_ext::rad_flux_qk_norm_rope(
                            s, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                            rb.norm_q.ptr as *const f32, rb.norm_k.ptr as *const f32,
                            self.buf_id_cos.ptr as *const f32, self.buf_id_sin.ptr as *const f32,
                            txt_len as i32, nh, hd, self.cfg.qk_norm_eps,
                        );
                        ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, self.buf_v.ptr as *const f32, self.buf_attn.ptr as *mut f32, txt_len as i32, nh, hd);
                    }
                }
                rb.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_proj.ptr as *mut f32, txt_len)?;
                unsafe {
                    ops::rad_vec_add(s, self.buf_states.ptr as *const f32, self.buf_proj.ptr as *const f32, self.buf_states.ptr as *mut f32, (txt_len * d) as i32);
                    ops_ext::rad_llm_rmsnorm(s, self.buf_states.ptr as *const f32, rb.norm2.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, txt_len as i32, self.cfg.norm_eps, 0.0);
                }
                rb.ff_in.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_in.ptr as *mut f32, txt_len)?;
                if rb.is_swiglu {
                    let need_q8 = matches!(rb.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
                    unsafe { ops_ext::rad_flux_swiglu_split(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, self.buf_xq.ptr, rb.ff_out.n_in as i32, txt_len as i32, need_q8); }
                    if need_q8 != 0 {
                        rb.ff_out.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_act.ptr as *const f32, self.buf_ff_out.ptr as *mut f32, txt_len)?;
                    } else {
                        rb.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_out.ptr as *mut f32, txt_len)?;
                    }
                } else {
                    unsafe { ops_ext::rad_flux_silu(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, (txt_len * rb.ff_out.n_in) as i32); }
                    rb.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_out.ptr as *mut f32, txt_len)?;
                }
                unsafe {
                    ops::rad_vec_add(s, self.buf_states.ptr as *const f32, self.buf_ff_out.ptr as *const f32, self.buf_states.ptr as *mut f32, (txt_len * d) as i32);
                }
            }
            if let Some(ref rfn) = self.refiner_final_norm {
                unsafe {
                    ops_ext::rad_llm_rmsnorm(s, self.buf_states.ptr as *const f32, rfn.ptr as *const f32, self.buf_states.ptr as *mut f32, d as i32, txt_len as i32, self.cfg.final_norm_eps, 0.0);
                }
            }
            let dst = if uncond_slot { self.buf_uncond_cache.ptr } else { self.buf_txt_cache.ptr };
            let rc = unsafe { rad_hip::hipMemcpyAsync(dst, self.buf_states.ptr, txt_len * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s) };
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipMemcpyAsync txt_cache save failed rc={rc}"));
            }
            if uncond_slot { self.uncond_cache_key = Some(key); } else { self.txt_cache_key = Some(key); }
        } else {
            let src_p = if uncond_slot { self.buf_uncond_cache.ptr } else { self.buf_txt_cache.ptr };
            let rc = unsafe { rad_hip::hipMemcpyAsync(self.buf_states.ptr, src_p, txt_len * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s) };
            if rc != rad_hip::HIP_SUCCESS {
                return Err(anyhow!("hipMemcpyAsync txt_cache restore failed rc={rc}"));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step_fl2va_gpu(
        &mut self,
        lat_patch_ptr: *const f32,
        cond_patch_ptr: Option<(*const f32, usize, usize)>,
        ref_aud_ptr: Option<(*const f32, usize)>,
        aud_ptr: Option<(*const f32, usize)>,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        txt_emb: &[f32],
        txt_len: usize,
        sigma_v: f32,
        sigma_a: f32,
        out_vel_ptr: *mut f32,
        out_aud_ptr: Option<*mut f32>,
        use_uncond_slot: bool,
        is_ref2va: bool,
    ) -> Result<()> {
        let s = self.stream;
        let d = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads as i32;
        let hd = self.cfg.attention_head_dim as i32;
        let hp = h_lat / self.cfg.patch_size[1];
        let wp = w_lat / self.cfg.patch_size[2];
        let vid_len = f_lat * hp * wp;
        let (cond_ft, cond_len) = cond_patch_ptr.map(|(_, ft, n)| (ft, n)).unwrap_or((0, 0));
        let ref_aud_t = ref_aud_ptr.map(|(_, rt)| rt).unwrap_or(0);
        let ref_aud_len = ref_aud_t * 2;
        let audio_t = aud_ptr.map(|(_, at)| at).unwrap_or(0);
        let aud_len = audio_t * 2;
        let seq = txt_len + cond_len + ref_aud_len + aud_len + vid_len;
        self.ensure_scratch(seq, aud_len, ref_aud_len)?;

        let rkey = (f_lat, h_lat, w_lat, txt_len, cond_ft, ref_aud_t, audio_t, is_ref2va);
        if self.rope_cache_key != Some(rkey) {
            let (cos, sin) = build_h3_av_rope_3d(txt_len, cond_ft, ref_aud_t, audio_t, f_lat, h_lat, w_lat, self.cfg.attention_head_dim, &self.rope_inv_freq, is_ref2va);
            let cos_raw = unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) };
            let sin_raw = unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) };
            dev_copy_from(&mut self.buf_cos, cos_raw, Some(s))?;
            dev_copy_from(&mut self.buf_sin, sin_raw, Some(s))?;
            self.rope_cache_key = Some(rkey);
        }

        let t_v = 1.0 - sigma_v;
        let t_a = 1.0 - sigma_a;
        let t_cond = t_v.max(0.999);
        let t_ref_aud = 1.0f32;
        let mut unique_t: Vec<f32> = vec![t_v];
        let idx_v = 0usize;
        let idx_a = if aud_len > 0 {
            if let Some(p) = unique_t.iter().position(|&x| (x - t_a).abs() < 1e-7) {
                p
            } else {
                unique_t.push(t_a);
                unique_t.len() - 1
            }
        } else {
            0
        };
        let idx_cond = if cond_len > 0 {
            if let Some(p) = unique_t.iter().position(|&x| (x - t_cond).abs() < 1e-7) {
                p
            } else {
                unique_t.push(t_cond);
                unique_t.len() - 1
            }
        } else {
            0
        };
        let idx_ref_aud = if ref_aud_len > 0 {
            if let Some(p) = unique_t.iter().position(|&x| (x - t_ref_aud).abs() < 1e-7) {
                p
            } else {
                unique_t.push(t_ref_aud);
                unique_t.len() - 1
            }
        } else {
            0
        };
        let n_t = unique_t.len();
        if let Some((ref tbl, nr, td)) = self.adaln_t_table {
            let mut temb_h = Vec::with_capacity(n_t * td);
            for &tv in &unique_t {
                temb_h.extend_from_slice(&lerp_adaln_table(tbl, nr, td, tv));
            }
            let raw = unsafe { std::slice::from_raw_parts(temb_h.as_ptr() as *const u8, temb_h.len() * 4) };
            dev_copy_from(&mut self.buf_temb, raw, Some(s))?;
        } else {
            let t1 = self.time_lin1.as_ref().unwrap();
            let t2 = self.time_lin2.as_ref().unwrap();
            let mut tsin_all = Vec::with_capacity(n_t * self.cfg.freq_dim);
            for &tv in &unique_t {
                tsin_all.extend_from_slice(&sinusoidal_t_embed(tv, self.cfg.freq_dim));
            }
            let need_tsin = tsin_all.len() * 4;
            if self.buf_tsin.len < need_tsin {
                self.buf_tsin = dev_alloc(need_tsin)?;
            }
            let need_th = n_t * self.cfg.time_embed_hidden_dim * 4;
            if self.buf_th.len < need_th {
                self.buf_th = dev_alloc(need_th)?;
            }
            let raw = unsafe { std::slice::from_raw_parts(tsin_all.as_ptr() as *const u8, need_tsin) };
            dev_copy_from(&mut self.buf_tsin, raw, Some(s))?;
            t1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, n_t)?;
            unsafe { ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, (n_t * self.cfg.time_embed_hidden_dim) as i32); }
            t2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, n_t)?;
            unsafe { ops_ext::rad_flux_silu(s, self.buf_temb.ptr as *const f32, self.buf_temb.ptr as *mut f32, (n_t * self.cfg.time_embed_dim) as i32); }
        }

        self.prepare_txt_cache(txt_emb, txt_len, use_uncond_slot)?;

        let mut mod_segs: Vec<(usize, usize, usize)> = Vec::with_capacity(5);
        mod_segs.push((0, txt_len, idx_v * 3 + 1));
        let mut off = txt_len;
        if let Some((c_ptr, _, clen)) = cond_patch_ptr {
            let dst = unsafe { (self.buf_states.ptr as *mut f32).add(off * d) };
            self.proj_in.matmul(s, c_ptr, self.buf_xq.ptr, dst, clen)?;
            mod_segs.push((off, clen, idx_cond * 3 + 0));
            off += clen;
        }
        if let Some((ra_ptr, rat)) = ref_aud_ptr {
            let ralen = rat * 2;
            if let Some(ref aproj) = self.audio_proj_in {
                let dst = unsafe { (self.buf_states.ptr as *mut f32).add(off * d) };
                aproj.matmul(s, ra_ptr, self.buf_xq.ptr, dst, ralen)?;
                mod_segs.push((off, ralen, idx_ref_aud * 3 + 2));
                off += ralen;
            }
        }
        let aud_off = off;
        if let Some((a_ptr, at)) = aud_ptr {
            let alen = at * 2;
            if let Some(ref aproj) = self.audio_proj_in {
                let dst = unsafe { (self.buf_states.ptr as *mut f32).add(off * d) };
                aproj.matmul(s, a_ptr, self.buf_xq.ptr, dst, alen)?;
                mod_segs.push((off, alen, idx_a * 3 + 2));
                off += alen;
            }
        }
        let vid_off = off;
        let vid_dst = unsafe { (self.buf_states.ptr as *mut f32).add(vid_off * d) };
        self.proj_in.matmul(s, lat_patch_ptr, self.buf_xq.ptr, vid_dst, vid_len)?;
        mod_segs.push((vid_off, vid_len, idx_v * 3 + 0));

        let prof = std::env::var("RAD_VIDEO_PROFILE").map(|v| v != "0").unwrap_or(false);
        let mut t_adaln = 0.0f64;
        let mut t_qkv = 0.0f64;
        let mut t_attn = 0.0f64;
        let mut t_out = 0.0f64;
        let mut t_ffn = 0.0f64;

        for blk in &self.blocks {
            let p0 = if prof { unsafe { rad_hip::hipStreamSynchronize(s); } Some(Instant::now()) } else { None };
            let mod_base = self.buf_mod_tmp.ptr as *mut f32;
            if let Some(ref ad) = blk.adaln {
                ad.matmul(s, self.buf_temb.ptr as *const f32, self.buf_xq.ptr, mod_base, n_t)?;
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.buf_states.ptr as *const f32, blk.norm1.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.norm_eps, 0.0);
                for &(sa, slen, mrow) in &mod_segs {
                    let xp = (self.buf_norm.ptr as *mut f32).add(sa * d);
                    let mp = (mod_base as *const f32).add(mrow * 6 * d);
                    ops_ext::rad_flux_adaln_mod(s, xp, mp, xp, d as i32, slen as i32, self.cfg.norm_eps, 3);
                }
                ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d as i32, seq as i32);
            }
            let p1 = if let Some(t0) = p0 { unsafe { rad_hip::hipStreamSynchronize(s); } t_adaln += t0.elapsed().as_secs_f64(); Some(Instant::now()) } else { None };
            if let Some(ref qkv) = blk.to_qkv {
                qkv.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, seq)?;
            } else {
                blk.to_q.as_ref().unwrap().matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, seq)?;
                blk.to_k.as_ref().unwrap().matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_k.ptr as *mut f32, seq)?;
                blk.to_v.as_ref().unwrap().matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_v.ptr as *mut f32, seq)?;
            }
            let p2 = if let Some(t1) = p1 { unsafe { rad_hip::hipStreamSynchronize(s); } t_qkv += t1.elapsed().as_secs_f64(); Some(Instant::now()) } else { None };
            unsafe {
                if blk.to_qkv.is_some() {
                    ops_ext::rad_flux_qk_norm_rope(s, self.buf_q.ptr as *mut f32, std::ptr::null_mut(), blk.norm_q.ptr as *const f32, blk.norm_k.ptr as *const f32, self.buf_cos.ptr as *const f32, self.buf_sin.ptr as *const f32, seq as i32, nh, hd, self.cfg.qk_norm_eps);
                    ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, std::ptr::null(), std::ptr::null(), self.buf_attn.ptr as *mut f32, seq as i32, nh, hd);
                } else {
                    ops_ext::rad_flux_qk_norm_rope(s, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, blk.norm_q.ptr as *const f32, blk.norm_k.ptr as *const f32, self.buf_cos.ptr as *const f32, self.buf_sin.ptr as *const f32, seq as i32, nh, hd, self.cfg.qk_norm_eps);
                    ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, self.buf_v.ptr as *const f32, self.buf_attn.ptr as *mut f32, seq as i32, nh, hd);
                }
            }
            let p3 = if let Some(t2) = p2 { unsafe { rad_hip::hipStreamSynchronize(s); } t_attn += t2.elapsed().as_secs_f64(); Some(Instant::now()) } else { None };
            blk.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_proj.ptr as *mut f32, seq)?;
            unsafe {
                for &(sa, slen, mrow) in &mod_segs {
                    let xp = (self.buf_states.ptr as *mut f32).add(sa * d);
                    let ap = (self.buf_proj.ptr as *const f32).add(sa * d);
                    let gp = (mod_base as *const f32).add(mrow * 6 * d + 2 * d);
                    ops_ext::rad_flux_gated_res_add(s, xp, ap, std::ptr::null(), gp, d as i32, slen as i32);
                }
            }
            let p4 = if let Some(t3) = p3 { unsafe { rad_hip::hipStreamSynchronize(s); } t_out += t3.elapsed().as_secs_f64(); Some(Instant::now()) } else { None };
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.buf_states.ptr as *const f32, blk.norm2.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.norm_eps, 0.0);
                for &(sa, slen, mrow) in &mod_segs {
                    let xp = (self.buf_norm.ptr as *mut f32).add(sa * d);
                    let mp = (mod_base as *const f32).add(mrow * 6 * d + 3 * d);
                    ops_ext::rad_flux_adaln_mod(s, xp, mp, xp, d as i32, slen as i32, self.cfg.norm_eps, 3);
                }
                ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d as i32, seq as i32);
            }
            blk.ff_in.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_ff_in.ptr as *mut f32, seq)?;
            let need_q8 = matches!(blk.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
            unsafe { ops_ext::rad_flux_swiglu_split(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, self.buf_xq.ptr, blk.ff_out.n_in as i32, seq as i32, need_q8); }
            if need_q8 != 0 {
                blk.ff_out.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_act.ptr as *const f32, self.buf_ff_out.ptr as *mut f32, seq)?;
            } else {
                blk.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_out.ptr as *mut f32, seq)?;
            }
            unsafe {
                for &(sa, slen, mrow) in &mod_segs {
                    let xp = (self.buf_states.ptr as *mut f32).add(sa * d);
                    let fp = (self.buf_ff_out.ptr as *const f32).add(sa * d);
                    let gp = (mod_base as *const f32).add(mrow * 6 * d + 5 * d);
                    ops_ext::rad_flux_gated_res_add(s, xp, fp, std::ptr::null(), gp, d as i32, slen as i32);
                }
            }
            if let Some(t4) = p4 { unsafe { rad_hip::hipStreamSynchronize(s); } t_ffn += t4.elapsed().as_secs_f64(); }
        }
        if prof {
            eprintln!("H3DiT step(seq={seq}) profile: adaln={t_adaln:.3}s qkv={t_qkv:.3}s attn={t_attn:.3}s out={t_out:.3}s ffn={t_ffn:.3}s");
        }

        self.norm_out_lin.matmul(s, self.buf_temb.ptr as *const f32, self.buf_xq.ptr, self.buf_norm_out_mod.ptr as *mut f32, n_t)?;
        let vid_src = unsafe { (self.buf_states.ptr as *const f32).add(vid_off * d) };
        let vid_mod = unsafe { (self.buf_norm_out_mod.ptr as *const f32).add(idx_v * 2 * d) };
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, vid_src, self.norm_out.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, vid_len as i32, self.cfg.final_norm_eps, 0.0);
            ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, vid_mod, self.buf_norm.ptr as *mut f32, d as i32, vid_len as i32, self.cfg.final_norm_eps, 4);
        }
        self.proj_out.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, out_vel_ptr, vid_len)?;

        if let (Some(a_out_ptr), Some(ref a_head)) = (out_aud_ptr, self.audio_proj_out.as_ref()) {
            if aud_len > 0 {
                let aud_src = unsafe { (self.buf_states.ptr as *const f32).add(aud_off * d) };
                let aud_mod = unsafe { (self.buf_norm_out_mod.ptr as *const f32).add(idx_a * 2 * d) };
                unsafe {
                    ops_ext::rad_llm_rmsnorm(s, aud_src, self.norm_out.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, aud_len as i32, self.cfg.final_norm_eps, 0.0);
                    ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, aud_mod, self.buf_norm.ptr as *mut f32, d as i32, aud_len as i32, self.cfg.final_norm_eps, 4);
                }
                a_head.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, a_out_ptr, aud_len)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step_legacy_gpu(
        &mut self,
        lat_patch_ptr: *const f32,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        txt_emb: &[f32],
        txt_len: usize,
        sigma: f32,
        out_vel_ptr: *mut f32,
        use_uncond_slot: bool,
        save_vid_proj: bool,
    ) -> Result<()> {
        let s = self.stream;
        let d = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads as i32;
        let hd = self.cfg.attention_head_dim as i32;
        let [pt, ph, pw] = self.cfg.patch_size;
        let ft = f_lat / pt;
        let hp = h_lat / ph;
        let wp = w_lat / pw;
        let vid_len = ft * hp * wp;
        let seq = txt_len + vid_len;
        self.ensure_scratch(seq, 0, 0)?;

        let rkey = (ft, hp, wp, txt_len, 0, 0, 0, false);
        if self.rope_cache_key != Some(rkey) {
            let (cos, sin) = build_rope_3d(ft, hp, wp, txt_len, self.cfg.attention_head_dim, self.cfg.rope_theta);
            let cos_raw = unsafe { std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4) };
            let sin_raw = unsafe { std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4) };
            dev_copy_from(&mut self.buf_cos, cos_raw, Some(s))?;
            dev_copy_from(&mut self.buf_sin, sin_raw, Some(s))?;
            self.rope_cache_key = Some(rkey);
        }

        let step_key = (sigma.to_bits(), seq);
        let reuse_step = save_vid_proj && self.step_cache_key == Some(step_key);
        if !reuse_step {
            let t_sin = sinusoidal_t_embed(sigma * 1000.0, self.cfg.freq_dim);
            let t_raw = unsafe { std::slice::from_raw_parts(t_sin.as_ptr() as *const u8, t_sin.len() * 4) };
            dev_copy_from(&mut self.buf_tsin, t_raw, Some(s))?;
            let t1 = self.time_lin1.as_ref().unwrap();
            let t2 = self.time_lin2.as_ref().unwrap();
            t1.matmul(s, self.buf_tsin.ptr as *const f32, self.buf_xq.ptr, self.buf_th.ptr as *mut f32, 1)?;
            unsafe { ops_ext::rad_flux_silu(s, self.buf_th.ptr as *const f32, self.buf_th.ptr as *mut f32, self.cfg.time_embed_hidden_dim as i32); }
            t2.matmul(s, self.buf_th.ptr as *const f32, self.buf_xq.ptr, self.buf_temb.ptr as *mut f32, 1)?;
            unsafe { ops_ext::rad_flux_silu(s, self.buf_temb.ptr as *const f32, self.buf_temb.ptr as *mut f32, self.cfg.time_embed_dim as i32); }
        }

        self.prepare_txt_cache(txt_emb, txt_len, use_uncond_slot)?;

        let vid_dst = unsafe { (self.buf_states.ptr as *mut f32).add(txt_len * d) };
        if reuse_step {
            let rc = unsafe { rad_hip::hipMemcpyAsync(vid_dst as *mut core::ffi::c_void, self.buf_vid_proj.ptr, vid_len * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s) };
            if rc != rad_hip::HIP_SUCCESS { return Err(anyhow!("hipMemcpyAsync vid_proj failed rc={rc}")); }
        } else {
            self.proj_in.matmul(s, lat_patch_ptr, self.buf_xq.ptr, vid_dst, vid_len)?;
            if save_vid_proj {
                let rc = unsafe { rad_hip::hipMemcpyAsync(self.buf_vid_proj.ptr, vid_dst as *const core::ffi::c_void, vid_len * d * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s) };
                if rc != rad_hip::HIP_SUCCESS { return Err(anyhow!("hipMemcpyAsync vid_proj save failed rc={rc}")); }
            }
        }

        for (bi, blk) in self.blocks.iter().enumerate() {
            let mod6_ptr = if blk.adaln.is_some() {
                let slot = unsafe { (self.buf_mod6_all.ptr as *mut f32).add(bi * 6 * d) };
                if !reuse_step {
                    blk.adaln.as_ref().unwrap().matmul(s, self.buf_temb.ptr as *const f32, self.buf_xq.ptr, slot, 1)?;
                }
                slot as *const f32
            } else {
                self.buf_mod6.ptr as *const f32
            };
            let fused_q8 = !cfg!(target_os = "macos") && (d & 31) == 0 && d <= 8192;
            unsafe {
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, self.buf_states.ptr as *const f32, mod6_ptr, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, d as i32, seq as i32, self.cfg.norm_eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, self.buf_states.ptr as *const f32, mod6_ptr, self.buf_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.norm_eps, 0);
                    ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d as i32, seq as i32);
                }
            }
            blk.to_q.as_ref().unwrap().matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_q.ptr as *mut f32, seq)?;
            blk.to_k.as_ref().unwrap().matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_k.ptr as *mut f32, seq)?;
            blk.to_v.as_ref().unwrap().matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_v.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(s, self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, blk.norm_q.ptr as *const f32, blk.norm_k.ptr as *const f32, self.buf_cos.ptr as *const f32, self.buf_sin.ptr as *const f32, seq as i32, nh, hd, self.cfg.qk_norm_eps);
                ops_ext::rad_flux_bidir_attn(s, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, self.buf_v.ptr as *const f32, self.buf_attn.ptr as *mut f32, seq as i32, nh, hd);
            }
            blk.to_out.matmul(s, self.buf_attn.ptr as *const f32, self.buf_xq.ptr, self.buf_proj.ptr as *mut f32, seq)?;
            let gate_msa = unsafe { mod6_ptr.add(2 * d) };
            let mod_mlp = unsafe { mod6_ptr.add(3 * d) };
            let gate_mlp = unsafe { mod6_ptr.add(5 * d) };
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, self.buf_states.ptr as *mut f32, self.buf_proj.ptr as *const f32, std::ptr::null(), gate_msa, d as i32, seq as i32);
                if fused_q8 && matches!(blk.ff_in.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                    ops_ext::rad_flux_adaln_mod_q8(s, self.buf_states.ptr as *const f32, mod_mlp, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, d as i32, seq as i32, self.cfg.norm_eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, self.buf_states.ptr as *const f32, mod_mlp, self.buf_norm.ptr as *mut f32, d as i32, seq as i32, self.cfg.norm_eps, 0);
                }
            }
            if fused_q8 && matches!(blk.ff_in.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                blk.ff_in.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, self.buf_ff_in.ptr as *mut f32, seq)?;
            } else {
                blk.ff_in.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_in.ptr as *mut f32, seq)?;
            }
            let need_q8 = matches!(blk.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
            if blk.is_swiglu {
                unsafe { ops_ext::rad_flux_swiglu_split(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, self.buf_xq.ptr, blk.ff_out.n_in as i32, seq as i32, need_q8); }
                if need_q8 != 0 {
                    blk.ff_out.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_act.ptr as *const f32, self.buf_ff_out.ptr as *mut f32, seq)?;
                } else {
                    blk.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_out.ptr as *mut f32, seq)?;
                }
            } else {
                unsafe { ops_ext::rad_flux_silu(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, (seq * blk.ff_out.n_in) as i32); }
                blk.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_out.ptr as *mut f32, seq)?;
            }
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, self.buf_states.ptr as *mut f32, self.buf_ff_out.ptr as *const f32, std::ptr::null(), gate_mlp, d as i32, seq as i32);
            }
        }

        if !reuse_step {
            self.norm_out_lin.matmul(s, self.buf_temb.ptr as *const f32, self.buf_xq.ptr, self.buf_norm_out_mod.ptr as *mut f32, 1)?;
            self.step_cache_key = Some(step_key);
        }
        let vid_src = unsafe { (self.buf_states.ptr as *const f32).add(txt_len * d) };
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, vid_src, self.norm_out.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, vid_len as i32, self.cfg.final_norm_eps, 0.0);
            ops_ext::rad_flux_adaln_mod(s, self.buf_norm.ptr as *const f32, self.buf_norm_out_mod.ptr as *const f32, self.buf_norm.ptr as *mut f32, d as i32, vid_len as i32, self.cfg.final_norm_eps, 4);
        }
        self.proj_out.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, out_vel_ptr, vid_len)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn denoise_latents(
        &mut self,
        latents: &[f32],
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        txt_emb: &[f32],
        uncond_emb: Option<&[f32]>,
        txt_len: usize,
        sigmas: &[f32],
        guidance: f32,
    ) -> Result<Vec<f32>> {
        self.denoise_latents_fl2va(latents, None, None, 0, f_lat, h_lat, w_lat, txt_emb, uncond_emb, txt_len, sigmas, guidance)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn denoise_latents_fl2va(
        &mut self,
        latents: &[f32],
        cond_latents: Option<(&[f32], usize)>,
        audio_init: Option<&[f32]>,
        audio_t: usize,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        txt_emb: &[f32],
        uncond_emb: Option<&[f32]>,
        txt_len: usize,
        sigmas: &[f32],
        guidance: f32,
    ) -> Result<Vec<f32>> {
        let (vid, _) = self.denoise_latents_fl2va_av(
            latents, cond_latents, None, audio_init, audio_t,
            f_lat, h_lat, w_lat, txt_emb, uncond_emb, txt_len, sigmas, guidance, 12.0, false,
        )?;
        Ok(vid)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn denoise_latents_fl2va_av(
        &mut self,
        latents: &[f32],
        cond_latents: Option<(&[f32], usize)>,
        ref_audio_cond: Option<(&[f32], usize)>,
        audio_init: Option<&[f32]>,
        audio_t: usize,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        txt_emb: &[f32],
        uncond_emb: Option<&[f32]>,
        txt_len: usize,
        sigmas: &[f32],
        guidance: f32,
        video_shift: f32,
        is_ref2va: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let [pt, ph, pw] = self.cfg.patch_size;
        let ft = f_lat / pt;
        let hp = h_lat / ph;
        let wp = w_lat / pw;
        let vid_len = ft * hp * wp;
        let cond_ft = cond_latents.map(|(_, cf)| cf / pt).unwrap_or(0);
        let cond_len = cond_ft * hp * wp;
        let audio_lock = ref_audio_cond.is_some()
            && std::env::var("RAD_H3_AUDIO_LOCK").map(|v| v != "0").unwrap_or(true);
        let keep_ref_aud = std::env::var("RAD_H3_KEEP_REF_AUD").map(|v| v == "1").unwrap_or(false);
        let ref_aud_t = if is_ref2va && (!audio_lock || keep_ref_aud) {
            ref_audio_cond.map(|(_, rt)| rt).unwrap_or(0)
        } else {
            0
        };
        let ref_aud_len = ref_aud_t * 2;
        let aud_len = audio_t * 2;
        let seq = txt_len + cond_len + ref_aud_len + aud_len + vid_len;
        let pdim = self.cfg.patch_in_dim();
        let n_el = vid_len * pdim;
        self.ensure_scratch(seq, aud_len, ref_aud_len)?;
        let patches = patchify_3d(latents, self.cfg.in_channels, f_lat, h_lat, w_lat, pt, ph, pw);
        let raw_in = unsafe { std::slice::from_raw_parts(patches.as_ptr() as *const u8, patches.len() * 4) };
        dev_copy_from(&mut self.buf_lat_patch, raw_in, Some(self.stream))?;

        let cond_arg = if let Some((c_lat, cf)) = cond_latents {
            let c_patches = patchify_3d(c_lat, self.cfg.in_channels, cf, h_lat, w_lat, pt, ph, pw);
            let c_raw = unsafe { std::slice::from_raw_parts(c_patches.as_ptr() as *const u8, c_patches.len() * 4) };
            dev_copy_from(&mut self.buf_cond_patch, c_raw, Some(self.stream))?;
            Some((self.buf_cond_patch.ptr as *const f32, cond_ft, cond_len))
        } else {
            None
        };

        let ref_aud_arg = if ref_aud_t > 0 {
            if let Some((ra_lat, rat)) = ref_audio_cond {
                if rat > 0 {
                    let ra_n = (rat * 2 * self.cfg.audio_in_channels).min(ra_lat.len());
                    let ra_raw = unsafe { std::slice::from_raw_parts(ra_lat.as_ptr() as *const u8, ra_n * 4) };
                    dev_copy_from(&mut self.buf_ref_aud, ra_raw, Some(self.stream))?;
                    Some((self.buf_ref_aud.ptr as *const f32, rat))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let pin_audio: Option<&[f32]> = if audio_lock || !is_ref2va {
            ref_audio_cond.map(|(ra, _)| ra)
        } else {
            None
        };

        let has_audio = self.is_fl2va_real && audio_t > 0 && self.audio_proj_in.is_some();
        let aud_n_el = aud_len * self.cfg.audio_in_channels;
        if has_audio {
            if audio_lock {
                if let Some((ra_lat, rat)) = ref_audio_cond {
                    let ac = self.cfg.audio_in_channels;
                    let mut locked_aud = vec![0.0f32; aud_n_el];
                    let copy_t = rat.min(audio_t);
                    let src_half = rat * ac;
                    let dst_half = audio_t * ac;
                    if src_half * 2 <= ra_lat.len() && copy_t > 0 {
                        locked_aud[..copy_t * ac].copy_from_slice(&ra_lat[..copy_t * ac]);
                        locked_aud[dst_half..dst_half + copy_t * ac]
                            .copy_from_slice(&ra_lat[src_half..src_half + copy_t * ac]);
                    }
                    let a_raw = unsafe { std::slice::from_raw_parts(locked_aud.as_ptr() as *const u8, aud_n_el * 4) };
                    dev_copy_from(&mut self.buf_aud_in, a_raw, Some(self.stream))?;
                }
            } else if let Some(ai) = audio_init {
                let a_raw = unsafe { std::slice::from_raw_parts(ai.as_ptr() as *const u8, ai.len().min(aud_n_el) * 4) };
                dev_copy_from(&mut self.buf_aud_in, a_raw, Some(self.stream))?;
            }
        }

        let steps = sigmas.len().saturating_sub(1);
        let v_shift = if video_shift > 0.0 { video_shift } else { 12.0 };
        let sigmas_a: Vec<f32> = sigmas.iter().map(|&sv| time_shift_sigma(sv, v_shift, 3.0)).collect();
        let use_res = self.is_fl2va_real
            && match std::env::var("RAD_H3_SAMPLER") {
                Ok(v) if v.eq_ignore_ascii_case("euler") => false,
                Ok(v) if v.eq_ignore_ascii_case("res_multistep") || v.eq_ignore_ascii_case("res") => true,
                _ => steps > 8,
            };
        let mut h_vid_cur = if use_res { patches } else { Vec::new() };
        let mut h_aud_cur = if has_audio {
            let mut v = vec![0.0f32; aud_n_el];
            if let Some(ai) = audio_init {
                let copy_n = ai.len().min(aud_n_el);
                v[..copy_n].copy_from_slice(&ai[..copy_n]);
            }
            v
        } else {
            Vec::new()
        };
        let aud_noise_init = if pin_audio.is_some() { h_aud_cur.clone() } else { Vec::new() };
        let mut old_vid_den: Option<Vec<f32>> = None;
        let mut old_aud_den: Option<Vec<f32>> = None;

        for si in 0..steps {
            let sigma_cur = sigmas[si];
            let sigma_next = sigmas[si + 1];
            let s = self.stream;
            let lat_ptr = self.buf_lat_patch.ptr as *const f32;
            let vel_c_ptr = self.buf_vel_cond.ptr as *mut f32;
            let vel_u_ptr = self.buf_out_patch.ptr as *mut f32;
            if self.is_fl2va_real {
                let sigma_a_cur = if audio_lock { 0.0f32 } else { time_shift_sigma(sigma_cur, v_shift, 3.0) };
                let sigma_a_next = if audio_lock { 0.0f32 } else { time_shift_sigma(sigma_next, v_shift, 3.0) };
                if has_audio && !audio_lock {
                    if let Some(pa) = pin_audio {
                        let copy_n = pa.len().min(aud_n_el);
                        for i in 0..copy_n {
                            h_aud_cur[i] = (1.0 - sigma_a_cur) * pa[i] + sigma_a_cur * aud_noise_init[i];
                        }
                        let raw_ap = unsafe { std::slice::from_raw_parts(h_aud_cur.as_ptr() as *const u8, aud_n_el * 4) };
                        dev_copy_from(&mut self.buf_aud_in, raw_ap, Some(s))?;
                    }
                }
                let dt_v = sigma_cur - sigma_next;
                let dt_a = sigma_a_cur - sigma_a_next;
                let aud_arg = if has_audio { Some((self.buf_aud_in.ptr as *const f32, audio_t)) } else { None };
                let aud_out = if has_audio && !audio_lock { Some(self.buf_aud_out.ptr as *mut f32) } else { None };
                self.forward_step_fl2va_gpu(
                    lat_ptr, cond_arg, ref_aud_arg, aud_arg, f_lat, h_lat, w_lat,
                    txt_emb, txt_len, sigma_cur, sigma_a_cur, vel_c_ptr, aud_out, false, is_ref2va,
                )?;
                let do_cfg = uncond_emb.is_some() && (guidance - 1.0).abs() > 1e-4;
                if do_cfg {
                    self.forward_step_fl2va_gpu(
                        lat_ptr, cond_arg, ref_aud_arg, aud_arg, f_lat, h_lat, w_lat,
                        uncond_emb.unwrap(), txt_len, sigma_cur, sigma_a_cur, vel_u_ptr, None, true, is_ref2va,
                    )?;
                }
                if use_res {
                    unsafe { rad_hip::hipStreamSynchronize(s); }
                    let mut h_vc = vec![0.0f32; n_el];
                    let raw_vc = unsafe { std::slice::from_raw_parts_mut(h_vc.as_mut_ptr() as *mut u8, n_el * 4) };
                    dev_copy_to_host(&self.buf_vel_cond, raw_vc)?;
                    if do_cfg {
                        let mut h_vu = vec![0.0f32; n_el];
                        let raw_vu = unsafe { std::slice::from_raw_parts_mut(h_vu.as_mut_ptr() as *mut u8, n_el * 4) };
                        dev_copy_to_host(&self.buf_out_patch, raw_vu)?;
                        for i in 0..n_el {
                            h_vc[i] = h_vc[i] * guidance + h_vu[i] * (1.0 - guidance);
                        }
                    }
                    let mut vid_den = vec![0.0f32; n_el];
                    for i in 0..n_el {
                        vid_den[i] = h_vid_cur[i] + sigma_cur * h_vc[i];
                    }
                    h_vid_cur = res_multistep_step(&h_vid_cur, &vid_den, old_vid_den.as_deref(), sigmas, si);
                    old_vid_den = Some(vid_den);
                    let raw_next = unsafe { std::slice::from_raw_parts(h_vid_cur.as_ptr() as *const u8, n_el * 4) };
                    dev_copy_from(&mut self.buf_lat_patch, raw_next, Some(s))?;
                    if has_audio && pin_audio.is_none() {
                        let mut h_va = vec![0.0f32; aud_n_el];
                        let raw_va = unsafe { std::slice::from_raw_parts_mut(h_va.as_mut_ptr() as *mut u8, aud_n_el * 4) };
                        dev_copy_to_host(&self.buf_aud_out, raw_va)?;
                        let mut aud_den = vec![0.0f32; aud_n_el];
                        for i in 0..aud_n_el {
                            aud_den[i] = h_aud_cur[i] + sigma_a_cur * h_va[i];
                        }
                        h_aud_cur = res_multistep_step(&h_aud_cur, &aud_den, old_aud_den.as_deref(), &sigmas_a, si);
                        old_aud_den = Some(aud_den);
                        let raw_anext = unsafe { std::slice::from_raw_parts(h_aud_cur.as_ptr() as *const u8, aud_n_el * 4) };
                        dev_copy_from(&mut self.buf_aud_in, raw_anext, Some(s))?;
                    }
                } else {
                    if do_cfg {
                        unsafe {
                            ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, vel_c_ptr, dt_v * guidance, n_el as i32);
                            ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, vel_u_ptr, dt_v * (1.0 - guidance), n_el as i32);
                        }
                    } else {
                        unsafe {
                            ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, vel_c_ptr, dt_v, n_el as i32);
                        }
                    }
                    if has_audio && pin_audio.is_none() {
                        unsafe {
                            ops_ext::rad_flux_euler_step(s, self.buf_aud_in.ptr as *mut f32, self.buf_aud_out.ptr as *const f32, dt_a, aud_n_el as i32);
                        }
                    }
                }
            } else {
                let dt = sigma_next - sigma_cur;
                let use_cfg = uncond_emb.is_some() && (guidance - 1.0).abs() > 1e-4;
                self.forward_step_legacy_gpu(lat_ptr, f_lat, h_lat, w_lat, txt_emb, txt_len, sigma_cur, vel_c_ptr, false, use_cfg)?;
                if let Some(u_emb) = uncond_emb {
                    if use_cfg {
                        self.forward_step_legacy_gpu(lat_ptr, f_lat, h_lat, w_lat, u_emb, txt_len, sigma_cur, vel_u_ptr, true, true)?;
                        unsafe {
                            ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, vel_c_ptr, dt * guidance, n_el as i32);
                            ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, vel_u_ptr, dt * (1.0 - guidance), n_el as i32);
                        }
                    } else {
                        unsafe {
                            ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, vel_c_ptr, dt, n_el as i32);
                        }
                    }
                } else {
                    unsafe {
                        ops_ext::rad_flux_euler_step(s, self.buf_lat_patch.ptr as *mut f32, vel_c_ptr, dt, n_el as i32);
                    }
                }
            }
        }
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
        let mut h_patches = vec![0.0f32; n_el];
        let raw_out = unsafe { std::slice::from_raw_parts_mut(h_patches.as_mut_ptr() as *mut u8, h_patches.len() * 4) };
        dev_copy_to_host(&self.buf_lat_patch, raw_out)?;
        let aud_out_vec = if has_audio {
            let mut h_aud_out = vec![0.0f32; aud_n_el];
            let raw_ao = unsafe { std::slice::from_raw_parts_mut(h_aud_out.as_mut_ptr() as *mut u8, aud_n_el * 4) };
            dev_copy_to_host(&self.buf_aud_in, raw_ao)?;
            Some(h_aud_out)
        } else {
            None
        };
        Ok((unpatchify_3d(&h_patches, self.cfg.in_channels, f_lat, h_lat, w_lat, pt, ph, pw), aud_out_vec))
    }
}
