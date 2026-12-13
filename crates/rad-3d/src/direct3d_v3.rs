use std::collections::HashSet;
use std::path::Path;
use anyhow::{Context, Result};
use rad_core::arch::ops_ext::{
    rad_3d_gelu, rad_3d_layernorm_adaln, rad_3d_qk_rmsnorm_rope3d, rad_3d_strided_gated_add,
    rad_3d_varlen_attn, rad_cache_clear, rad_flux_cross_attn, rad_flux_gated_res_add, rad_flux_silu,
    rad_llm_res_add_batch,
};
use rad_core::weights::{upload_bytes, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use crate::gpu_util::{dev_alloc, hip_memcpy_d2d, hip_memcpy_d2h, hip_memcpy_h2d, hip_stream_sync, matmul_chunked};

use crate::dinov3::DinoV3Encoder;
use crate::marching_cubes::sparse_marching_cubes;
use crate::mesh_export::Mesh3D;

fn rng_normal(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed ^ 0xA0761D6478BD642Fu64;
    let mut next_u = || -> f64 {
        s = s.wrapping_add(0x9E3779B97F4A7C15u64);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9u64);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EBu64);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < n {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

fn build_timestep_emb_sin_cos(t_scaled: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_max = (10000.0f64).ln();
    for k in 0..half {
        let freq = (-log_max * (k as f64) / (half as f64)).exp();
        let ang = (t_scaled as f64) * freq;
        out[k] = ang.sin() as f32;
        out[half + k] = ang.cos() as f32;
    }
    out
}

pub struct WindowPartition {
    d_fwd: DevBuf,
    d_bwd: DevBuf,
    d_cu: DevBuf,
    n_windows: usize,
}

fn build_window_partition(coords: &[[i32; 3]], window_size: i32, shift: i32) -> Result<WindowPartition> {
    let n = coords.len();
    let mut max_c = [0i32; 3];
    let mut shifted = Vec::with_capacity(n);
    for &[x, y, z] in coords {
        let sx = x + shift;
        let sy = y + shift;
        let sz = z + shift;
        if sx > max_c[0] { max_c[0] = sx; }
        if sy > max_c[1] { max_c[1] = sy; }
        if sz > max_c[2] { max_c[2] = sz; }
        shifted.push([sx, sy, sz]);
    }
    let nw1 = ((max_c[1] + 1) + window_size - 1) / window_size;
    let nw2 = ((max_c[2] + 1) + window_size - 1) / window_size;
    let off0 = (nw1 as i64) * (nw2 as i64);
    let off1 = nw2 as i64;
    let mut pairs: Vec<(i64, i32)> = shifted
        .iter()
        .enumerate()
        .map(|(i, &[sx, sy, sz])| {
            let wid = (sx / window_size) as i64 * off0
                + (sy / window_size) as i64 * off1
                + (sz / window_size) as i64;
            (wid, i as i32)
        })
        .collect();
    pairs.sort_unstable_by_key(|&(wid, idx)| (wid, idx));
    let mut fwd = Vec::with_capacity(n);
    let mut bwd = vec![0i32; n];
    let mut cu = vec![0i32];
    let mut cur_wid = i64::MIN;
    for (pos, &(wid, orig_idx)) in pairs.iter().enumerate() {
        if wid != cur_wid {
            if pos > 0 {
                cu.push(pos as i32);
            }
            cur_wid = wid;
        }
        fwd.push(orig_idx);
        bwd[orig_idx as usize] = pos as i32;
    }
    cu.push(n as i32);
    let n_windows = cu.len().saturating_sub(1);
    let d_fwd = upload_bytes(unsafe { std::slice::from_raw_parts(fwd.as_ptr() as *const u8, fwd.len() * 4) })?;
    let d_bwd = upload_bytes(unsafe { std::slice::from_raw_parts(bwd.as_ptr() as *const u8, bwd.len() * 4) })?;
    let d_cu = upload_bytes(unsafe { std::slice::from_raw_parts(cu.as_ptr() as *const u8, cu.len() * 4) })?;
    Ok(WindowPartition { d_fwd, d_bwd, d_cu, n_windows })
}

struct SparseWinAttn {
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    q_norm: Option<DevBuf>,
    k_norm: Option<DevBuf>,
    out_proj: GpuLinear,
}

impl SparseWinAttn {
    fn load(src: &WeightSource, prefix: &str, fmt: LinearFormat) -> Result<Self> {
        let opt_bias = |k: String| if src.has_tensor(&k) { Some(k) } else { None };
        let qb = opt_bias(format!("{prefix}.to_q.bias"));
        let kb = opt_bias(format!("{prefix}.to_k.bias"));
        let vb = opt_bias(format!("{prefix}.to_v.bias"));
        let ob = opt_bias(format!("{prefix}.out_proj.bias"));
        let qn = format!("{prefix}.q_norm.weight");
        let kn = format!("{prefix}.k_norm.weight");
        Ok(Self {
            to_q: src.load_linear_gpu(&format!("{prefix}.to_q.weight"), qb.as_deref(), fmt)?,
            to_k: src.load_linear_gpu(&format!("{prefix}.to_k.weight"), kb.as_deref(), fmt)?,
            to_v: src.load_linear_gpu(&format!("{prefix}.to_v.weight"), vb.as_deref(), fmt)?,
            q_norm: if src.has_tensor(&qn) { Some(upload_f32(&src.load_f32(&qn)?)?) } else { None },
            k_norm: if src.has_tensor(&kn) { Some(upload_f32(&src.load_f32(&kn)?)?) } else { None },
            out_proj: src.load_linear_gpu(&format!("{prefix}.out_proj.weight"), ob.as_deref(), fmt)?,
        })
    }

    fn forward_self(
        &self,
        stream: HipStream,
        d_x: &DevBuf,
        d_coords: &DevBuf,
        win0: &WindowPartition,
        win1: &WindowPartition,
        n_tokens: usize,
        n_heads: usize,
        dh: usize,
        d_q: &DevBuf,
        d_k: &DevBuf,
        d_v: &DevBuf,
        d_attn: &DevBuf,
        d_out: &DevBuf,
        d_q8: &DevBuf,
    ) -> Result<()> {
        self.to_q.matmul(stream, d_x.ptr as *const f32, d_q8.ptr, d_q.ptr as *mut f32, n_tokens)?;
        self.to_k.matmul(stream, d_x.ptr as *const f32, d_q8.ptr, d_k.ptr as *mut f32, n_tokens)?;
        self.to_v.matmul(stream, d_x.ptr as *const f32, d_q8.ptr, d_v.ptr as *mut f32, n_tokens)?;
        unsafe {
            rad_3d_qk_rmsnorm_rope3d(
                stream,
                d_q.ptr as *mut f32,
                d_k.ptr as *mut f32,
                self.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32),
                self.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32),
                d_coords.ptr as *const i32,
                n_tokens as i32,
                n_heads as i32,
                dh as i32,
                1e-6,
                10000.0,
                0,
                0,
            );
            let half_h = n_heads / 2;
            rad_3d_varlen_attn(
                stream,
                d_q.ptr as *const f32,
                d_k.ptr as *const f32,
                d_v.ptr as *const f32,
                d_attn.ptr as *mut f32,
                win0.d_fwd.ptr as *const i32,
                win0.d_bwd.ptr as *const i32,
                win0.d_cu.ptr as *const i32,
                win0.n_windows as i32,
                n_tokens as i32,
                n_heads as i32,
                dh as i32,
                0,
                half_h as i32,
            );
            rad_3d_varlen_attn(
                stream,
                d_q.ptr as *const f32,
                d_k.ptr as *const f32,
                d_v.ptr as *const f32,
                d_attn.ptr as *mut f32,
                win1.d_fwd.ptr as *const i32,
                win1.d_bwd.ptr as *const i32,
                win1.d_cu.ptr as *const i32,
                win1.n_windows as i32,
                n_tokens as i32,
                n_heads as i32,
                dh as i32,
                half_h as i32,
                (n_heads - half_h) as i32,
            );
        }
        self.out_proj.matmul(stream, d_attn.ptr as *const f32, d_q8.ptr, d_out.ptr as *mut f32, n_tokens)?;
        Ok(())
    }

    fn forward_cross(
        &self,
        stream: HipStream,
        d_x: &DevBuf,
        d_cond: &DevBuf,
        n_tokens: usize,
        n_cond: usize,
        n_heads: usize,
        dh: usize,
        d_q: &DevBuf,
        d_ck: &DevBuf,
        d_cv: &DevBuf,
        d_attn: &DevBuf,
        d_out: &DevBuf,
        d_q8: &DevBuf,
    ) -> Result<()> {
        self.to_q.matmul(stream, d_x.ptr as *const f32, d_q8.ptr, d_q.ptr as *mut f32, n_tokens)?;
        self.to_k.matmul(stream, d_cond.ptr as *const f32, d_q8.ptr, d_ck.ptr as *mut f32, n_cond)?;
        self.to_v.matmul(stream, d_cond.ptr as *const f32, d_q8.ptr, d_cv.ptr as *mut f32, n_cond)?;
        unsafe {
            if let Some(ref qn) = self.q_norm {
                rad_3d_qk_rmsnorm_rope3d(
                    stream,
                    d_q.ptr as *mut f32,
                    std::ptr::null_mut(),
                    qn.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    n_tokens as i32,
                    n_heads as i32,
                    dh as i32,
                    1e-6,
                    10000.0,
                    1,
                    0,
                );
            }
            if let Some(ref kn) = self.k_norm {
                rad_3d_qk_rmsnorm_rope3d(
                    stream,
                    d_ck.ptr as *mut f32,
                    std::ptr::null_mut(),
                    kn.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    n_cond as i32,
                    n_heads as i32,
                    dh as i32,
                    1e-6,
                    10000.0,
                    1,
                    0,
                );
            }
            rad_flux_cross_attn(
                stream,
                d_q.ptr as *const f32,
                d_ck.ptr as *const f32,
                d_cv.ptr as *const f32,
                d_attn.ptr as *mut f32,
                n_tokens as i32,
                n_cond as i32,
                n_heads as i32,
                dh as i32,
                0,
            );
        }
        self.out_proj.matmul(stream, d_attn.ptr as *const f32, d_q8.ptr, d_out.ptr as *mut f32, n_tokens)?;
        Ok(())
    }
}

struct SparseDitBlock {
    skip_lin_a: Option<GpuLinear>,
    skip_lin_b: Option<GpuLinear>,
    skip_norm_w: Option<DevBuf>,
    skip_norm_b: Option<DevBuf>,
    norm1_w: DevBuf,
    norm1_b: DevBuf,
    norm2_w: DevBuf,
    norm2_b: DevBuf,
    norm3_w: DevBuf,
    norm3_b: DevBuf,
    adaln: GpuLinear,
    attn1: SparseWinAttn,
    attn2: SparseWinAttn,
    mlp_fc1: GpuLinear,
    mlp_fc2: GpuLinear,
}

struct PixelAttnBlock {
    norm1_w: DevBuf,
    norm1_b: DevBuf,
    norm2_w: DevBuf,
    norm2_b: DevBuf,
    adaln: GpuLinear,
    compact_proj: GpuLinear,
    compact_unproj: GpuLinear,
    attn1: SparseWinAttn,
    mlp_fc1: GpuLinear,
    mlp_fc2: GpuLinear,
}

pub struct Direct3DV3Model {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub dec_hidden: usize,
    pub resolution: usize,
    pub window_size: i32,
    pub shift_window: i32,
    pub time_factor: f32,
    pub mc_threshold: f32,
    x_embedder: GpuLinear,
    t_fc1: GpuLinear,
    t_fc2: GpuLinear,
    blocks: Vec<SparseDitBlock>,
    dec_in: GpuLinear,
    dec_blocks: Vec<PixelAttnBlock>,
    dec_final: GpuLinear,
}

impl Direct3DV3Model {
    pub fn load(stage_dir: &Path, prefer_q4: bool) -> Result<Self> {
        let cfg_p = stage_dir.join("config.json");
        let cfg_txt = std::fs::read_to_string(&cfg_p).with_context(|| format!("read {}", cfg_p.display()))?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_txt)?;
        let resolution = cfg["resolution"].as_u64().unwrap_or(512) as usize;
        let mc_threshold = cfg["mc_threshold"].as_f64().unwrap_or(0.1) as f32;
        let den = &cfg["denoiser"];
        let hidden_size = den["hidden_size"].as_u64().unwrap_or(1536) as usize;
        let depth = den["depth"].as_u64().unwrap_or(17) as usize;
        let num_heads = den["num_heads"].as_u64().unwrap_or(16) as usize;
        let head_dim = hidden_size / num_heads;
        let patch_size = den["patch_size"].as_u64().unwrap_or(8) as usize;
        let dec_hidden = den["decoder_hidden_size"].as_u64().unwrap_or(8) as usize;
        let num_dec = den["num_decoder_blocks"].as_u64().unwrap_or(2) as usize;
        let window_size = den["window_size"].as_i64().unwrap_or(32) as i32;
        let shift_window = den["shift_window"].as_i64().unwrap_or(16) as i32;
        let time_factor = den["time_factor"].as_f64().unwrap_or(1000.0) as f32;

        let st_p = stage_dir.join("model.safetensors");
        let src = WeightSource::open(&st_p).with_context(|| format!("open {}", st_p.display()))?;
        let fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };

        let x_embedder = src.load_linear_gpu("x_embedder.weight", Some("x_embedder.bias"), fmt)?;
        let t_fc1 = src.load_linear_gpu("t_embedder.mlp.0.weight", Some("t_embedder.mlp.0.bias"), LinearFormat::F32)?;
        let t_fc2 = src.load_linear_gpu("t_embedder.mlp.2.weight", Some("t_embedder.mlp.2.bias"), LinearFormat::F32)?;

        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let p = format!("blocks.{i}");
            let sk_k = format!("{p}.skip_linear.weight");
            let (skip_lin_a, skip_lin_b, skip_norm_w, skip_norm_b) = if src.has_tensor(&sk_k) {
                let sk_b = format!("{p}.skip_linear.bias");
                let lin_a = src.load_linear_gpu_sliced(&sk_k, Some(&sk_b), fmt, None, Some(0..hidden_size), true)?;
                let lin_b = src.load_linear_gpu_sliced(&sk_k, None, fmt, None, Some(hidden_size..2 * hidden_size), false)?;
                (
                    Some(lin_a),
                    Some(lin_b),
                    Some(upload_f32(&src.load_f32(&format!("{p}.skip_norm.weight"))?)?),
                    Some(upload_f32(&src.load_f32(&format!("{p}.skip_norm.bias"))?)?),
                )
            } else {
                (None, None, None, None)
            };
            blocks.push(SparseDitBlock {
                skip_lin_a,
                skip_lin_b,
                skip_norm_w,
                skip_norm_b,
                norm1_w: upload_f32(&src.load_f32(&format!("{p}.norm1.weight"))?)?,
                norm1_b: upload_f32(&src.load_f32(&format!("{p}.norm1.bias"))?)?,
                norm2_w: upload_f32(&src.load_f32(&format!("{p}.norm2.weight"))?)?,
                norm2_b: upload_f32(&src.load_f32(&format!("{p}.norm2.bias"))?)?,
                norm3_w: upload_f32(&src.load_f32(&format!("{p}.norm3.weight"))?)?,
                norm3_b: upload_f32(&src.load_f32(&format!("{p}.norm3.bias"))?)?,
                adaln: src.load_linear_gpu(&format!("{p}.adaLN_modulation.1.weight"), Some(&format!("{p}.adaLN_modulation.1.bias")), LinearFormat::F32)?,
                attn1: SparseWinAttn::load(&src, &format!("{p}.attn1"), fmt)?,
                attn2: SparseWinAttn::load(&src, &format!("{p}.attn2"), fmt)?,
                mlp_fc1: src.load_linear_gpu(&format!("{p}.mlp.fc1.weight"), Some(&format!("{p}.mlp.fc1.bias")), fmt)?,
                mlp_fc2: src.load_linear_gpu(&format!("{p}.mlp.fc2.weight"), Some(&format!("{p}.mlp.fc2.bias")), fmt)?,
            });
        }

        let dec_in = src.load_linear_gpu("decoder.input_proj.weight", Some("decoder.input_proj.bias"), LinearFormat::F32)?;
        let mut dec_blocks = Vec::with_capacity(num_dec);
        for j in 0..num_dec {
            let p = format!("decoder.res_blocks.{j}");
            dec_blocks.push(PixelAttnBlock {
                norm1_w: upload_f32(&src.load_f32(&format!("{p}.norm1.weight"))?)?,
                norm1_b: upload_f32(&src.load_f32(&format!("{p}.norm1.bias"))?)?,
                norm2_w: upload_f32(&src.load_f32(&format!("{p}.norm2.weight"))?)?,
                norm2_b: upload_f32(&src.load_f32(&format!("{p}.norm2.bias"))?)?,
                adaln: src.load_linear_gpu(&format!("{p}.adaLN_modulation.1.weight"), Some(&format!("{p}.adaLN_modulation.1.bias")), fmt)?,
                compact_proj: src.load_linear_gpu(&format!("{p}.compact_proj.weight"), Some(&format!("{p}.compact_proj.bias")), fmt)?,
                compact_unproj: src.load_linear_gpu(&format!("{p}.compact_unproj.weight"), Some(&format!("{p}.compact_unproj.bias")), fmt)?,
                attn1: SparseWinAttn::load(&src, &format!("{p}.attn1"), fmt)?,
                mlp_fc1: src.load_linear_gpu(&format!("{p}.mlp.fc1.weight"), Some(&format!("{p}.mlp.fc1.bias")), LinearFormat::F32)?,
                mlp_fc2: src.load_linear_gpu(&format!("{p}.mlp.fc2.weight"), Some(&format!("{p}.mlp.fc2.bias")), LinearFormat::F32)?,
            });
        }
        let dec_final = src.load_linear_gpu("decoder.final_layer.linear.weight", Some("decoder.final_layer.linear.bias"), LinearFormat::F32)?;
        eprintln!(
            "[rad-3d] Direct3D-V3 loaded: res={resolution}, depth={depth}, hidden={hidden_size}, heads={num_heads}x{head_dim}, patch={patch_size}"
        );
        Ok(Self {
            hidden_size,
            num_heads,
            head_dim,
            patch_size,
            dec_hidden,
            resolution,
            window_size,
            shift_window,
            time_factor,
            mc_threshold,
            x_embedder,
            t_fc1,
            t_fc2,
            blocks,
            dec_in,
            dec_blocks,
            dec_final,
        })
    }

    pub fn forward(
        &self,
        stream: HipStream,
        d_x: &DevBuf,
        d_coords: &DevBuf,
        win0: &WindowPartition,
        win1: &WindowPartition,
        n_tokens: usize,
        t_val: f32,
        d_cond: &DevBuf,
        n_cond: usize,
    ) -> Result<Vec<f32>> {
        let d = self.hidden_size;
        let p3 = self.patch_size * self.patch_size * self.patch_size;
        let cd = self.dec_hidden;
        let mlp_h = d * 4;
        let q8 = dev_alloc(n_tokens.max(n_cond) * (mlp_h.max(p3 * 6 * cd) / 32) * 40 + 8192)?;

        let t_freq = build_timestep_emb_sin_cos(t_val * self.time_factor, d);
        let d_t0 = upload_f32(&t_freq)?;
        let d_t1 = dev_alloc(mlp_h * 4)?;
        let d_temb = dev_alloc(d * 4)?;
        let d_tsilu = dev_alloc(d * 4)?;
        self.t_fc1.matmul(stream, d_t0.ptr as *const f32, q8.ptr, d_t1.ptr as *mut f32, 1)?;
        unsafe {
            rad_3d_gelu(stream, d_t1.ptr as *const f32, d_t1.ptr as *mut f32, mlp_h as i32, 0);
        }
        self.t_fc2.matmul(stream, d_t1.ptr as *const f32, q8.ptr, d_temb.ptr as *mut f32, 1)?;
        unsafe {
            rad_flux_silu(stream, d_temb.ptr as *const f32, d_tsilu.ptr as *mut f32, d as i32);
        }

        let d_s = dev_alloc(n_tokens * d * 4)?;
        self.x_embedder.matmul(stream, d_x.ptr as *const f32, q8.ptr, d_s.ptr as *mut f32, n_tokens)?;

        let d_norm = dev_alloc(n_tokens * d * 4)?;
        let d_q = dev_alloc(n_tokens * d * 4)?;
        let d_k = dev_alloc(n_tokens * d * 4)?;
        let d_v = dev_alloc(n_tokens * d * 4)?;
        let d_ck = dev_alloc(n_cond * d * 4)?;
        let d_cv = dev_alloc(n_cond * d * 4)?;
        let d_attn = dev_alloc(n_tokens * d * 4)?;
        let d_proj = dev_alloc(n_tokens * d * 4)?;
        let d_ff = dev_alloc(n_tokens * mlp_h * 4)?;
        let d_mod = dev_alloc(6 * d * 4)?;

        let midpoint = self.blocks.len() / 2;
        let mut skips: Vec<DevBuf> = Vec::new();

        for (i, blk) in self.blocks.iter().enumerate() {
            if i > midpoint {
                if let (Some(ref sl_a), Some(ref sl_b), Some(ref snw), Some(ref snb)) =
                    (&blk.skip_lin_a, &blk.skip_lin_b, &blk.skip_norm_w, &blk.skip_norm_b)
                {
                    if let Some(sk_buf) = skips.pop() {
                        sl_a.matmul(stream, sk_buf.ptr as *const f32, q8.ptr, d_proj.ptr as *mut f32, n_tokens)?;
                        sl_b.matmul(stream, d_s.ptr as *const f32, q8.ptr, d_norm.ptr as *mut f32, n_tokens)?;
                        unsafe {
                            rad_llm_res_add_batch(stream, d_proj.ptr as *mut f32, d_norm.ptr as *const f32, d as i32, n_tokens as i32);
                            rad_3d_layernorm_adaln(stream, d_proj.ptr as *const f32, snw.ptr as *const f32, snb.ptr as *const f32, std::ptr::null(), std::ptr::null(), d_s.ptr as *mut f32, n_tokens as i32, d as i32, 1e-6, 0);
                        }
                    }
                }
            }
            blk.adaln.matmul(stream, d_tsilu.ptr as *const f32, q8.ptr, d_mod.ptr as *mut f32, 1)?;
            let shift_msa = d_mod.ptr as *const f32;
            let scale_msa = unsafe { (d_mod.ptr as *const f32).add(d) };
            let gate_msa = unsafe { (d_mod.ptr as *const f32).add(2 * d) };
            let shift_mlp = unsafe { (d_mod.ptr as *const f32).add(3 * d) };
            let scale_mlp = unsafe { (d_mod.ptr as *const f32).add(4 * d) };
            let gate_mlp = unsafe { (d_mod.ptr as *const f32).add(5 * d) };

            unsafe {
                rad_3d_layernorm_adaln(
                    stream,
                    d_s.ptr as *const f32,
                    blk.norm1_w.ptr as *const f32,
                    blk.norm1_b.ptr as *const f32,
                    shift_msa,
                    scale_msa,
                    d_norm.ptr as *mut f32,
                    n_tokens as i32,
                    d as i32,
                    1e-6,
                    0,
                );
            }
            blk.attn1.forward_self(stream, &d_norm, d_coords, win0, win1, n_tokens, self.num_heads, self.head_dim, &d_q, &d_k, &d_v, &d_attn, &d_proj, &q8)?;
            unsafe {
                rad_flux_gated_res_add(stream, d_s.ptr as *mut f32, d_proj.ptr as *const f32, std::ptr::null(), gate_msa, d as i32, n_tokens as i32);
                rad_3d_layernorm_adaln(stream, d_s.ptr as *const f32, blk.norm2_w.ptr as *const f32, blk.norm2_b.ptr as *const f32, std::ptr::null(), std::ptr::null(), d_norm.ptr as *mut f32, n_tokens as i32, d as i32, 1e-6, 0);
            }
            blk.attn2.forward_cross(stream, &d_norm, d_cond, n_tokens, n_cond, self.num_heads, self.head_dim, &d_q, &d_ck, &d_cv, &d_attn, &d_proj, &q8)?;
            unsafe {
                rad_llm_res_add_batch(stream, d_s.ptr as *mut f32, d_proj.ptr as *const f32, d as i32, n_tokens as i32);
                rad_3d_layernorm_adaln(
                    stream,
                    d_s.ptr as *const f32,
                    blk.norm3_w.ptr as *const f32,
                    blk.norm3_b.ptr as *const f32,
                    shift_mlp,
                    scale_mlp,
                    d_norm.ptr as *mut f32,
                    n_tokens as i32,
                    d as i32,
                    1e-6,
                    0,
                );
            }
            blk.mlp_fc1.matmul(stream, d_norm.ptr as *const f32, q8.ptr, d_ff.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_3d_gelu(stream, d_ff.ptr as *const f32, d_ff.ptr as *mut f32, (n_tokens * mlp_h) as i32, 0);
            }
            blk.mlp_fc2.matmul(stream, d_ff.ptr as *const f32, q8.ptr, d_proj.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_flux_gated_res_add(stream, d_s.ptr as *mut f32, d_proj.ptr as *const f32, std::ptr::null(), gate_mlp, d as i32, n_tokens as i32);
            }
            if i < midpoint {
                let sk_buf = dev_alloc(n_tokens * d * 4)?;
                hip_memcpy_d2d(stream, sk_buf.ptr, d_s.ptr, n_tokens * d * 4)?;
                skips.push(sk_buf);
            }
        }

        let n_vox = n_tokens * p3;
        let d_h = dev_alloc(n_vox * cd * 4)?;
        matmul_chunked(&self.dec_in, stream, d_x.ptr as *const f32, q8.ptr, d_h.ptr as *mut f32, n_vox)?;
        let d_s_silu = dev_alloc(n_tokens * d * 4)?;
        unsafe {
            rad_flux_silu(stream, d_s.ptr as *const f32, d_s_silu.ptr as *mut f32, (n_tokens * d) as i32);
        }
        let d_h_norm = dev_alloc(n_vox * cd * 4)?;
        let d_compact = dev_alloc(n_tokens * d * 4)?;
        let d_unproj = dev_alloc(n_vox * cd * 4)?;
        let d_pix_mlp = dev_alloc(n_vox * cd * 4 * 4)?;
        let d_pix_out = dev_alloc(n_vox * cd * 4)?;
        let d_pmod = dev_alloc(n_tokens * p3 * 6 * cd * 4)?;

        for db in &self.dec_blocks {
            db.adaln.matmul(stream, d_s_silu.ptr as *const f32, q8.ptr, d_pmod.ptr as *mut f32, n_tokens)?;
            let sh1 = d_pmod.ptr as *const f32;
            let sc1 = unsafe { (d_pmod.ptr as *const f32).add(cd) };
            let sh2 = unsafe { (d_pmod.ptr as *const f32).add(3 * cd) };
            let sc2 = unsafe { (d_pmod.ptr as *const f32).add(4 * cd) };

            unsafe {
                rad_3d_layernorm_adaln(stream, d_h.ptr as *const f32, db.norm1_w.ptr as *const f32, db.norm1_b.ptr as *const f32, sh1, sc1, d_h_norm.ptr as *mut f32, n_vox as i32, cd as i32, 1e-6, 2);
            }
            db.compact_proj.matmul(stream, d_h_norm.ptr as *const f32, q8.ptr, d_compact.ptr as *mut f32, n_tokens)?;
            db.attn1.forward_self(stream, &d_compact, d_coords, win0, win1, n_tokens, self.num_heads, self.head_dim, &d_q, &d_k, &d_v, &d_attn, &d_proj, &q8)?;
            db.compact_unproj.matmul(stream, d_proj.ptr as *const f32, q8.ptr, d_unproj.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_3d_strided_gated_add(stream, d_h.ptr as *mut f32, d_unproj.ptr as *const f32, d_pmod.ptr as *const f32, n_vox as i32, cd as i32, (6 * cd) as i32, (2 * cd) as i32);
                rad_3d_layernorm_adaln(stream, d_h.ptr as *const f32, db.norm2_w.ptr as *const f32, db.norm2_b.ptr as *const f32, sh2, sc2, d_h_norm.ptr as *mut f32, n_vox as i32, cd as i32, 1e-6, 2);
            }
            matmul_chunked(&db.mlp_fc1, stream, d_h_norm.ptr as *const f32, q8.ptr, d_pix_mlp.ptr as *mut f32, n_vox)?;
            unsafe {
                rad_3d_gelu(stream, d_pix_mlp.ptr as *const f32, d_pix_mlp.ptr as *mut f32, (n_vox * cd * 4) as i32, 0);
            }
            matmul_chunked(&db.mlp_fc2, stream, d_pix_mlp.ptr as *const f32, q8.ptr, d_pix_out.ptr as *mut f32, n_vox)?;
            unsafe {
                rad_3d_strided_gated_add(stream, d_h.ptr as *mut f32, d_pix_out.ptr as *const f32, d_pmod.ptr as *const f32, n_vox as i32, cd as i32, (6 * cd) as i32, (5 * cd) as i32);
            }
        }

        unsafe {
            rad_3d_layernorm_adaln(stream, d_h.ptr as *const f32, std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), d_h_norm.ptr as *mut f32, n_vox as i32, cd as i32, 1e-6, 0);
        }
        let d_sdf = dev_alloc(n_vox * 4)?;
        matmul_chunked(&self.dec_final, stream, d_h_norm.ptr as *const f32, q8.ptr, d_sdf.ptr as *mut f32, n_vox)?;
        hip_stream_sync(stream)?;
        let mut sdf = vec![0.0f32; n_vox];
        hip_memcpy_d2h(sdf.as_mut_ptr() as *mut u8, d_sdf.ptr, sdf.len() * 4)?;
        for v in &mut sdf {
            *v = v.clamp(-1.0, 1.0);
        }
        Ok(sdf)
    }
}

pub fn voxelize_mesh_to_patches(mesh: &Mesh3D, grid_res: usize, patch_size: usize, dilate: i32) -> Vec<[i32; 3]> {
    let pgrid = (grid_res / patch_size) as i32;
    let mut set: HashSet<[i32; 3]> = HashSet::new();
    for &[vx, vy, vz] in &mesh.vertices {
        let px = (((vx + 0.5).clamp(0.0, 0.9999) * pgrid as f32) as i32).clamp(0, pgrid - 1);
        let py = (((vy + 0.5).clamp(0.0, 0.9999) * pgrid as f32) as i32).clamp(0, pgrid - 1);
        let pz = (((vz + 0.5).clamp(0.0, 0.9999) * pgrid as f32) as i32).clamp(0, pgrid - 1);
        for dx in -dilate..=dilate {
            for dy in -dilate..=dilate {
                for dz in -dilate..=dilate {
                    let nx = (px + dx).clamp(0, pgrid - 1);
                    let ny = (py + dy).clamp(0, pgrid - 1);
                    let nz = (pz + dz).clamp(0, pgrid - 1);
                    set.insert([nx, ny, nz]);
                }
            }
        }
    }
    let mut coords: Vec<[i32; 3]> = set.into_iter().collect();
    coords.sort_unstable();
    coords
}

pub fn default_bounding_patch_grid(grid_res: usize, patch_size: usize) -> Vec<[i32; 3]> {
    let pgrid = (grid_res / patch_size) as i32;
    let lo = pgrid / 4;
    let hi = (3 * pgrid) / 4;
    let mut coords = Vec::new();
    for x in lo..hi {
        for y in lo..hi {
            for z in lo..hi {
                let on_shell = x <= lo + 1 || x >= hi - 2 || y <= lo + 1 || y >= hi - 2 || z <= lo + 1 || z >= hi - 2;
                if on_shell {
                    coords.push([x, y, z]);
                }
            }
        }
    }
    coords
}

pub struct Direct3DV3Config {
    pub steps: usize,
    pub guidance: f32,
    pub seed: u64,
    pub prefer_q4: bool,
}

impl Default for Direct3DV3Config {
    fn default() -> Self {
        Self { steps: 15, guidance: 4.0, seed: 42, prefer_q4: false }
    }
}

pub fn run_direct3d_v3(
    stream: HipStream,
    stage_dir: &Path,
    dino_h_path: &Path,
    img_bytes: &[u8],
    coarse_patches: Vec<[i32; 3]>,
    cfg: &Direct3DV3Config,
) -> Result<Mesh3D> {
    let t0 = std::time::Instant::now();
    let dino = DinoV3Encoder::load(dino_h_path)?;
    let (d_cond, n_cond, c_dim) = dino.encode(stream, img_bytes, 512, false, Some(&[4, 8, 16, 32]), true)?;
    let d_uncond = upload_f32(&vec![0.0f32; n_cond * c_dim])?;
    drop(dino);
    unsafe { rad_cache_clear(); }
    eprintln!("[rad-3d] Direct3D-V3 DINOv3-H+ encoded in {:.2}s ({n_cond}x{c_dim})", t0.elapsed().as_secs_f64());

    let model = Direct3DV3Model::load(stage_dir, cfg.prefer_q4)?;
    let patches = if coarse_patches.is_empty() {
        default_bounding_patch_grid(model.resolution, model.patch_size)
    } else {
        coarse_patches
    };
    let n_tokens = patches.len();
    let p3 = model.patch_size * model.patch_size * model.patch_size;
    let mut flat_coords = Vec::with_capacity(n_tokens * 3);
    for &[px, py, pz] in &patches {
        flat_coords.push(px);
        flat_coords.push(py);
        flat_coords.push(pz);
    }
    let d_coords = upload_bytes(unsafe { std::slice::from_raw_parts(flat_coords.as_ptr() as *const u8, flat_coords.len() * 4) })?;
    let win0 = build_window_partition(&patches, model.window_size, 0)?;
    let win1 = build_window_partition(&patches, model.window_size, model.shift_window)?;

    let mut latents = rng_normal(cfg.seed, n_tokens * p3);
    let d_x = dev_alloc(latents.len() * 4)?;
    let steps = cfg.steps.max(1);
    for i in 0..steps {
        let t = (i as f32) / (steps as f32);
        let t_next = ((i + 1) as f32) / (steps as f32);
        hip_memcpy_h2d(d_x.ptr, latents.as_ptr() as *const u8, latents.len() * 4)?;
        let x_cond = model.forward(stream, &d_x, &d_coords, &win0, &win1, n_tokens, t, &d_cond, n_cond)?;
        let use_cfg = cfg.guidance > 1.0 && t < 0.9 && t > 0.1;
        let out = if use_cfg {
            let x_uncond = model.forward(stream, &d_x, &d_coords, &win0, &win1, n_tokens, t, &d_uncond, n_cond)?;
            let mut blended = vec![0.0f32; x_cond.len()];
            for k in 0..x_cond.len() {
                blended[k] = (x_uncond[k] + cfg.guidance * (x_cond[k] - x_uncond[k])).clamp(-1.0, 1.0);
            }
            blended
        } else {
            x_cond
        };
        if i + 1 < steps {
            let eps = rng_normal(cfg.seed.wrapping_add((i as u64 + 1) * 7919), latents.len());
            for k in 0..latents.len() {
                latents[k] = t_next * out[k] + (1.0 - t_next) * eps[k];
            }
        } else {
            latents = out;
        }
    }
    let mesh = sparse_marching_cubes(&patches, &latents, model.patch_size, model.resolution, model.mc_threshold);
    eprintln!(
        "[rad-3d] Direct3D-V3 mesh extracted: {} verts, {} faces (total {:.2}s)",
        mesh.vertices.len(),
        mesh.faces.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(mesh)
}
