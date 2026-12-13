use std::collections::HashMap;
use anyhow::{bail, Context, Result};
use rad_core::arch::ops_ext::{
    rad_3d_channel_ln_silu, rad_3d_conv3d_dense, rad_3d_gelu, rad_3d_layernorm_adaln,
    rad_3d_pixel_shuffle3d, rad_3d_qk_rmsnorm_rope3d, rad_3d_sparse_conv3d,
    rad_3d_sparse_gather, rad_cache_clear, rad_flux_bidir_attn, rad_flux_cross_attn,
    rad_flux_euler_step, rad_flux_gated_res_add, rad_flux_silu, rad_llm_res_add_batch,
};
use rad_core::ops::rad_vec_add;
use rad_core::weights::{upload_bytes, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use crate::gpu_util::{dev_alloc, hip_memcpy_d2h, hip_memcpy_h2d, hip_stream_sync, matmul_chunked};

use crate::dinov3::DinoV3Encoder;
use crate::marching_cubes::flexible_dual_grid_to_mesh;
use crate::mesh_export::Mesh3D;

const SHAPE_SLAT_MEAN: [f32; 32] = [
    0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252, 1.518149, -0.933218,
    -0.732996, 2.604095, -0.118341, -2.143904, 0.495076, -2.179512, -2.130751, -0.996944,
    0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
    -0.059621, 2.220780, 1.621212, 0.877230, 0.567247, -3.175944, -3.186688, 1.578665,
];

const SHAPE_SLAT_STD: [f32; 32] = [
    5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237, 5.020802, 5.444004,
    5.226681, 5.683095, 4.831436, 5.286469, 5.652043, 5.367606, 5.525084, 4.730578,
    4.805265, 5.124013, 5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194,
    5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207, 5.347008, 5.405691,
];

const TEX_SLAT_MEAN: [f32; 32] = [
    3.501659, 2.212398, 2.226094, 0.251093, -0.026248, -0.687364, 0.439898, -0.928075,
    0.029398, -0.339596, -0.869527, 1.038479, -0.972385, 0.126042, -1.129303, 0.455149,
    -1.209521, 2.069067, 0.544735, 2.569128, -0.323407, 2.293000, -1.925608, -1.217717,
    1.213905, 0.971588, -0.023631, 0.106750, 2.021786, 0.250524, -0.662387, -0.768862,
];

const TEX_SLAT_STD: [f32; 32] = [
    2.665652, 2.743913, 2.765121, 2.595319, 3.037293, 2.291316, 2.144656, 2.911822,
    2.969419, 2.501689, 2.154811, 3.163343, 2.621215, 2.381943, 3.186697, 3.021588,
    2.295916, 3.234985, 3.233086, 2.260140, 2.874801, 2.810596, 3.292720, 2.674999,
    2.680878, 2.372054, 2.451546, 2.353556, 2.995195, 2.379849, 2.786195, 2.775190,
];

fn rng_normal(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed ^ 0x9E3779B97F4A7C15u64;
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

fn build_timestep_emb_cos_sin(t_scaled: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_max = (10000.0f64).ln();
    for k in 0..half {
        let freq = (-log_max * (k as f64) / (half as f64)).exp();
        let ang = (t_scaled as f64) * freq;
        out[k] = ang.cos() as f32;
        out[half + k] = ang.sin() as f32;
    }
    out
}

struct TrellisDitBlock {
    modulation: Vec<f32>,
    norm2_w: DevBuf,
    norm2_b: DevBuf,
    sa_q: GpuLinear,
    sa_k: GpuLinear,
    sa_v: GpuLinear,
    sa_q_gamma: Option<DevBuf>,
    sa_k_gamma: Option<DevBuf>,
    sa_out: GpuLinear,
    ca_q: GpuLinear,
    ca_k: GpuLinear,
    ca_v: GpuLinear,
    ca_q_gamma: Option<DevBuf>,
    ca_k_gamma: Option<DevBuf>,
    ca_out: GpuLinear,
    mlp_fc1: GpuLinear,
    mlp_fc2: GpuLinear,
}

fn split_linear_rows(
    src: &WeightSource,
    w_name: &str,
    b_name: Option<&str>,
    chunks: usize,
    fmt: LinearFormat,
) -> Result<Vec<GpuLinear>> {
    let sh = src.tensor_shape(w_name)?;
    let total_out = sh[0];
    let n_in = sh[1];
    let chunk_out = total_out / chunks;
    let w_all = src.load_f32(w_name)?;
    let b_all = match b_name {
        Some(bn) if src.has_tensor(bn) => Some(src.load_f32(bn)?),
        _ => None,
    };
    let mut out = Vec::with_capacity(chunks);
    for c in 0..chunks {
        let r0 = c * chunk_out;
        let slice_w = &w_all[r0 * n_in..(r0 + chunk_out) * n_in];
        let bias = match b_all {
            Some(ref ba) => Some(upload_f32(&ba[r0..r0 + chunk_out])?),
            None => None,
        };
        let can_q = (n_in % 32) == 0;
        let gl = if fmt == LinearFormat::F32 || !can_q {
            GpuLinear {
                w: upload_f32(slice_w)?,
                bias,
                fmt: LinearFormat::F32,
                n_out: chunk_out,
                n_in,
                lora: Vec::new(),
            }
        } else {
            let q8 = rad_core::weights::dequant::quantize_f32_rows_to_q(slice_w, false);
            GpuLinear {
                w: upload_bytes(&q8)?,
                bias,
                fmt: LinearFormat::Q8_0,
                n_out: chunk_out,
                n_in,
                lora: Vec::new(),
            }
        };
        out.push(gl);
    }
    Ok(out)
}

pub struct TrellisFlowDit {
    pub in_channels: usize,
    pub out_channels: usize,
    pub model_channels: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    t_fc1: GpuLinear,
    t_fc2: GpuLinear,
    adaln_lin: GpuLinear,
    input_layer: GpuLinear,
    blocks: Vec<TrellisDitBlock>,
    out_layer: GpuLinear,
}

impl TrellisFlowDit {
    pub fn load(src: &WeightSource, prefix: &str, prefer_q4: bool) -> Result<Self> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let in_sh = src.tensor_shape(&format!("{p}input_layer.weight"))?;
        let out_sh = src.tensor_shape(&format!("{p}out_layer.weight"))?;
        let model_channels = in_sh[0];
        let in_channels = in_sh[1];
        let out_channels = out_sh[0];
        let mlp_sh = src.tensor_shape(&format!("{p}blocks.0.mlp.mlp.0.weight"))?;
        let mlp_hidden = mlp_sh[0];
        let qg_key = format!("{p}blocks.0.self_attn.q_rms_norm.gamma");
        let (num_heads, head_dim) = if src.has_tensor(&qg_key) {
            let gsh = src.tensor_shape(&qg_key)?;
            (gsh[0], gsh[1])
        } else {
            (model_channels / 128, 128)
        };
        let mut n_blocks = 0usize;
        while src.has_tensor(&format!("{p}blocks.{n_blocks}.norm2.weight")) {
            n_blocks += 1;
        }
        if n_blocks == 0 {
            bail!("no trellis flow blocks found with prefix '{prefix}'");
        }
        let lin_fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let t_fc1 = src.load_linear_gpu(&format!("{p}t_embedder.mlp.0.weight"), Some(&format!("{p}t_embedder.mlp.0.bias")), LinearFormat::F32)?;
        let t_fc2 = src.load_linear_gpu(&format!("{p}t_embedder.mlp.2.weight"), Some(&format!("{p}t_embedder.mlp.2.bias")), LinearFormat::F32)?;
        let adaln_lin = src.load_linear_gpu(&format!("{p}adaLN_modulation.1.weight"), Some(&format!("{p}adaLN_modulation.1.bias")), LinearFormat::F32)?;
        let input_layer = src.load_linear_gpu(&format!("{p}input_layer.weight"), Some(&format!("{p}input_layer.bias")), LinearFormat::F32)?;
        let out_layer = src.load_linear_gpu(&format!("{p}out_layer.weight"), Some(&format!("{p}out_layer.bias")), LinearFormat::F32)?;

        let mut blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let bp = format!("{p}blocks.{i}");
            let modulation = src.load_f32(&format!("{bp}.modulation"))?;
            let norm2_w = upload_f32(&src.load_f32(&format!("{bp}.norm2.weight"))?)?;
            let norm2_b = upload_f32(&src.load_f32(&format!("{bp}.norm2.bias"))?)?;
            let mut qkv = split_linear_rows(
                src,
                &format!("{bp}.self_attn.to_qkv.weight"),
                Some(&format!("{bp}.self_attn.to_qkv.bias")),
                3,
                LinearFormat::Q8_0,
            )?;
            let sa_v = qkv.pop().unwrap();
            let sa_k = qkv.pop().unwrap();
            let sa_q = qkv.pop().unwrap();
            let sa_q_g = format!("{bp}.self_attn.q_rms_norm.gamma");
            let sa_k_g = format!("{bp}.self_attn.k_rms_norm.gamma");
            let sa_q_gamma = if src.has_tensor(&sa_q_g) { Some(upload_f32(&src.load_f32(&sa_q_g)?)?) } else { None };
            let sa_k_gamma = if src.has_tensor(&sa_k_g) { Some(upload_f32(&src.load_f32(&sa_k_g)?)?) } else { None };
            let sa_out = src.load_linear_gpu(&format!("{bp}.self_attn.to_out.weight"), Some(&format!("{bp}.self_attn.to_out.bias")), lin_fmt)?;

            let ca_q = src.load_linear_gpu(&format!("{bp}.cross_attn.to_q.weight"), Some(&format!("{bp}.cross_attn.to_q.bias")), lin_fmt)?;
            let mut kv = split_linear_rows(
                src,
                &format!("{bp}.cross_attn.to_kv.weight"),
                Some(&format!("{bp}.cross_attn.to_kv.bias")),
                2,
                LinearFormat::Q8_0,
            )?;
            let ca_v = kv.pop().unwrap();
            let ca_k = kv.pop().unwrap();
            let ca_q_g = format!("{bp}.cross_attn.q_rms_norm.gamma");
            let ca_k_g = format!("{bp}.cross_attn.k_rms_norm.gamma");
            let ca_q_gamma = if src.has_tensor(&ca_q_g) { Some(upload_f32(&src.load_f32(&ca_q_g)?)?) } else { None };
            let ca_k_gamma = if src.has_tensor(&ca_k_g) { Some(upload_f32(&src.load_f32(&ca_k_g)?)?) } else { None };
            let ca_out = src.load_linear_gpu(&format!("{bp}.cross_attn.to_out.weight"), Some(&format!("{bp}.cross_attn.to_out.bias")), lin_fmt)?;

            let mlp_fc1 = src.load_linear_gpu(&format!("{bp}.mlp.mlp.0.weight"), Some(&format!("{bp}.mlp.mlp.0.bias")), lin_fmt)?;
            let mlp_fc2 = src.load_linear_gpu(&format!("{bp}.mlp.mlp.2.weight"), Some(&format!("{bp}.mlp.mlp.2.bias")), lin_fmt)?;

            blocks.push(TrellisDitBlock {
                modulation,
                norm2_w,
                norm2_b,
                sa_q,
                sa_k,
                sa_v,
                sa_q_gamma,
                sa_k_gamma,
                sa_out,
                ca_q,
                ca_k,
                ca_v,
                ca_q_gamma,
                ca_k_gamma,
                ca_out,
                mlp_fc1,
                mlp_fc2,
            });
        }
        eprintln!(
            "[rad-3d] TrellisFlowDit '{prefix}' loaded: blocks={n_blocks}, dim={model_channels}, in={in_channels}, out={out_channels}, heads={num_heads}x{head_dim}"
        );
        Ok(Self {
            in_channels,
            out_channels,
            model_channels,
            num_heads,
            head_dim,
            mlp_hidden,
            t_fc1,
            t_fc2,
            adaln_lin,
            input_layer,
            blocks,
            out_layer,
        })
    }

    pub fn forward(
        &self,
        stream: HipStream,
        d_x: &DevBuf,
        d_coords: &DevBuf,
        n_tokens: usize,
        t_scaled: f32,
        d_cond: &DevBuf,
        n_cond: usize,
        d_out: &DevBuf,
        ws: &mut TrellisWorkspace,
    ) -> Result<()> {
        let d = self.model_channels;
        ws.ensure(n_tokens, n_cond, d, self.mlp_hidden)?;

        let t_freq = build_timestep_emb_cos_sin(t_scaled, 256);
        let d_t0 = upload_f32(&t_freq)?;
        let d_t1 = dev_alloc(d * 4)?;
        let d_t2 = dev_alloc(d * 4)?;
        let d_tmod = dev_alloc(6 * d * 4)?;
        self.t_fc1.matmul(stream, d_t0.ptr as *const f32, ws.q8.ptr, d_t1.ptr as *mut f32, 1)?;
        unsafe {
            rad_flux_silu(stream, d_t1.ptr as *const f32, d_t1.ptr as *mut f32, d as i32);
        }
        self.t_fc2.matmul(stream, d_t1.ptr as *const f32, ws.q8.ptr, d_t2.ptr as *mut f32, 1)?;
        unsafe {
            rad_flux_silu(stream, d_t2.ptr as *const f32, d_t2.ptr as *mut f32, d as i32);
        }
        self.adaln_lin.matmul(stream, d_t2.ptr as *const f32, ws.q8.ptr, d_tmod.ptr as *mut f32, 1)?;
        hip_stream_sync(stream)?;
        let mut tmod_h = vec![0.0f32; 6 * d];
        hip_memcpy_d2h(tmod_h.as_mut_ptr() as *mut u8, d_tmod.ptr, 6 * d * 4)?;

        self.input_layer.matmul(stream, d_x.ptr as *const f32, ws.q8.ptr, ws.h.ptr as *mut f32, n_tokens)?;

        let mut mod_h = vec![0.0f32; 6 * d];
        let d_mod = dev_alloc(6 * d * 4)?;
        for blk in &self.blocks {
            for i in 0..6 * d {
                mod_h[i] = tmod_h[i] + blk.modulation[i];
            }
            hip_memcpy_h2d(d_mod.ptr, mod_h.as_ptr() as *const u8, 6 * d * 4)?;
            let shift_msa = d_mod.ptr as *const f32;
            let scale_msa = unsafe { (d_mod.ptr as *const f32).add(d) };
            let gate_msa = unsafe { (d_mod.ptr as *const f32).add(2 * d) };
            let shift_mlp = unsafe { (d_mod.ptr as *const f32).add(3 * d) };
            let scale_mlp = unsafe { (d_mod.ptr as *const f32).add(4 * d) };
            let gate_mlp = unsafe { (d_mod.ptr as *const f32).add(5 * d) };

            unsafe {
                rad_3d_layernorm_adaln(
                    stream,
                    ws.h.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    shift_msa,
                    scale_msa,
                    ws.norm.ptr as *mut f32,
                    n_tokens as i32,
                    d as i32,
                    1e-6,
                    0,
                );
            }
            blk.sa_q.matmul(stream, ws.norm.ptr as *const f32, ws.q8.ptr, ws.q.ptr as *mut f32, n_tokens)?;
            blk.sa_k.matmul(stream, ws.norm.ptr as *const f32, ws.q8.ptr, ws.k.ptr as *mut f32, n_tokens)?;
            blk.sa_v.matmul(stream, ws.norm.ptr as *const f32, ws.q8.ptr, ws.v.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_3d_qk_rmsnorm_rope3d(
                    stream,
                    ws.q.ptr as *mut f32,
                    ws.k.ptr as *mut f32,
                    blk.sa_q_gamma.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32),
                    blk.sa_k_gamma.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32),
                    d_coords.ptr as *const i32,
                    n_tokens as i32,
                    self.num_heads as i32,
                    self.head_dim as i32,
                    1e-12,
                    10000.0,
                    1,
                    1,
                );
                rad_flux_bidir_attn(
                    stream,
                    ws.q.ptr as *const f32,
                    ws.k.ptr as *const f32,
                    ws.v.ptr as *const f32,
                    ws.attn.ptr as *mut f32,
                    n_tokens as i32,
                    self.num_heads as i32,
                    self.head_dim as i32,
                );
            }
            blk.sa_out.matmul(stream, ws.attn.ptr as *const f32, ws.q8.ptr, ws.proj.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_flux_gated_res_add(
                    stream,
                    ws.h.ptr as *mut f32,
                    ws.proj.ptr as *const f32,
                    std::ptr::null(),
                    gate_msa,
                    d as i32,
                    n_tokens as i32,
                );
                rad_3d_layernorm_adaln(
                    stream,
                    ws.h.ptr as *const f32,
                    blk.norm2_w.ptr as *const f32,
                    blk.norm2_b.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.norm.ptr as *mut f32,
                    n_tokens as i32,
                    d as i32,
                    1e-6,
                    0,
                );
            }
            blk.ca_q.matmul(stream, ws.norm.ptr as *const f32, ws.q8.ptr, ws.q.ptr as *mut f32, n_tokens)?;
            blk.ca_k.matmul(stream, d_cond.ptr as *const f32, ws.q8.ptr, ws.ck.ptr as *mut f32, n_cond)?;
            blk.ca_v.matmul(stream, d_cond.ptr as *const f32, ws.q8.ptr, ws.cv.ptr as *mut f32, n_cond)?;
            unsafe {
                if blk.ca_q_gamma.is_some() {
                    rad_3d_qk_rmsnorm_rope3d(
                        stream,
                        ws.q.ptr as *mut f32,
                        std::ptr::null_mut(),
                        blk.ca_q_gamma.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32),
                        std::ptr::null(),
                        std::ptr::null(),
                        n_tokens as i32,
                        self.num_heads as i32,
                        self.head_dim as i32,
                        1e-12,
                        10000.0,
                        1,
                        1,
                    );
                }
                if blk.ca_k_gamma.is_some() {
                    rad_3d_qk_rmsnorm_rope3d(
                        stream,
                        ws.ck.ptr as *mut f32,
                        std::ptr::null_mut(),
                        blk.ca_k_gamma.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32),
                        std::ptr::null(),
                        std::ptr::null(),
                        n_cond as i32,
                        self.num_heads as i32,
                        self.head_dim as i32,
                        1e-12,
                        10000.0,
                        1,
                        1,
                    );
                }
                rad_flux_cross_attn(
                    stream,
                    ws.q.ptr as *const f32,
                    ws.ck.ptr as *const f32,
                    ws.cv.ptr as *const f32,
                    ws.attn.ptr as *mut f32,
                    n_tokens as i32,
                    n_cond as i32,
                    self.num_heads as i32,
                    self.head_dim as i32,
                    0,
                );
            }
            blk.ca_out.matmul(stream, ws.attn.ptr as *const f32, ws.q8.ptr, ws.proj.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_llm_res_add_batch(stream, ws.h.ptr as *mut f32, ws.proj.ptr as *const f32, d as i32, n_tokens as i32);
                rad_3d_layernorm_adaln(
                    stream,
                    ws.h.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    shift_mlp,
                    scale_mlp,
                    ws.norm.ptr as *mut f32,
                    n_tokens as i32,
                    d as i32,
                    1e-6,
                    0,
                );
            }
            blk.mlp_fc1.matmul(stream, ws.norm.ptr as *const f32, ws.q8.ptr, ws.ff.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_3d_gelu(stream, ws.ff.ptr as *const f32, ws.ff.ptr as *mut f32, (n_tokens * self.mlp_hidden) as i32, 1);
            }
            blk.mlp_fc2.matmul(stream, ws.ff.ptr as *const f32, ws.q8.ptr, ws.proj.ptr as *mut f32, n_tokens)?;
            unsafe {
                rad_flux_gated_res_add(
                    stream,
                    ws.h.ptr as *mut f32,
                    ws.proj.ptr as *const f32,
                    std::ptr::null(),
                    gate_mlp,
                    d as i32,
                    n_tokens as i32,
                );
            }
        }
        unsafe {
            rad_3d_layernorm_adaln(
                stream,
                ws.h.ptr as *const f32,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                ws.norm.ptr as *mut f32,
                n_tokens as i32,
                d as i32,
                1e-5,
                0,
            );
        }
        self.out_layer.matmul(stream, ws.norm.ptr as *const f32, ws.q8.ptr, d_out.ptr as *mut f32, n_tokens)?;
        Ok(())
    }
}

pub struct TrellisWorkspace {
    cap_tok: usize,
    cap_cond: usize,
    h: DevBuf,
    norm: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    ck: DevBuf,
    cv: DevBuf,
    attn: DevBuf,
    proj: DevBuf,
    ff: DevBuf,
    q8: DevBuf,
}

impl TrellisWorkspace {
    pub fn new() -> Result<Self> {
        Ok(Self {
            cap_tok: 0,
            cap_cond: 0,
            h: dev_alloc(64)?,
            norm: dev_alloc(64)?,
            q: dev_alloc(64)?,
            k: dev_alloc(64)?,
            v: dev_alloc(64)?,
            ck: dev_alloc(64)?,
            cv: dev_alloc(64)?,
            attn: dev_alloc(64)?,
            proj: dev_alloc(64)?,
            ff: dev_alloc(64)?,
            q8: dev_alloc(64)?,
        })
    }

    fn ensure(&mut self, n_tokens: usize, n_cond: usize, d: usize, mlp_h: usize) -> Result<()> {
        if n_tokens > self.cap_tok {
            self.h = dev_alloc(n_tokens * d * 4)?;
            self.norm = dev_alloc(n_tokens * d * 4)?;
            self.q = dev_alloc(n_tokens * d * 4)?;
            self.k = dev_alloc(n_tokens * d * 4)?;
            self.v = dev_alloc(n_tokens * d * 4)?;
            self.attn = dev_alloc(n_tokens * d * 4)?;
            self.proj = dev_alloc(n_tokens * d * 4)?;
            self.ff = dev_alloc(n_tokens * mlp_h * 4)?;
            self.cap_tok = n_tokens;
        }
        if n_cond > self.cap_cond {
            self.ck = dev_alloc(n_cond * d * 4)?;
            self.cv = dev_alloc(n_cond * d * 4)?;
            self.cap_cond = n_cond;
        }
        let max_rows = n_tokens.max(n_cond);
        let q8_need = max_rows * (mlp_h.max(d) / 32) * 40 + 4096;
        if self.q8.len < q8_need {
            self.q8 = dev_alloc(q8_need)?;
        }
        Ok(())
    }
}

struct DenseConv3d {
    w: DevBuf,
    b: DevBuf,
    c_in: usize,
    c_out: usize,
}

impl DenseConv3d {
    fn load(src: &WeightSource, name: &str) -> Result<Self> {
        let sh = src.tensor_shape(&format!("{name}.weight"))?;
        let w = upload_f32(&src.load_f32(&format!("{name}.weight"))?)?;
        let b = upload_f32(&src.load_f32(&format!("{name}.bias"))?)?;
        Ok(Self { w, b, c_in: sh[1], c_out: sh[0] })
    }

    fn forward(&self, stream: HipStream, x: &DevBuf, y: &DevBuf, d: usize, h: usize, w_sp: usize) {
        unsafe {
            rad_3d_conv3d_dense(
                stream,
                x.ptr as *const f32,
                self.w.ptr as *const f32,
                self.b.ptr as *const f32,
                y.ptr as *mut f32,
                self.c_in as i32,
                self.c_out as i32,
                d as i32,
                h as i32,
                w_sp as i32,
            );
        }
    }
}

struct DenseResBlock3d {
    norm1_w: DevBuf,
    norm1_b: DevBuf,
    conv1: DenseConv3d,
    norm2_w: DevBuf,
    norm2_b: DevBuf,
    conv2: DenseConv3d,
}

impl DenseResBlock3d {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        Ok(Self {
            norm1_w: upload_f32(&src.load_f32(&format!("{prefix}.norm1.weight"))?)?,
            norm1_b: upload_f32(&src.load_f32(&format!("{prefix}.norm1.bias"))?)?,
            conv1: DenseConv3d::load(src, &format!("{prefix}.conv1"))?,
            norm2_w: upload_f32(&src.load_f32(&format!("{prefix}.norm2.weight"))?)?,
            norm2_b: upload_f32(&src.load_f32(&format!("{prefix}.norm2.bias"))?)?,
            conv2: DenseConv3d::load(src, &format!("{prefix}.conv2"))?,
        })
    }

    fn forward(&self, stream: HipStream, x: &DevBuf, d: usize, h: usize, w_sp: usize) -> Result<DevBuf> {
        let c = self.conv1.c_in;
        let sp = d * h * w_sp;
        let tmp1 = dev_alloc(c * sp * 4)?;
        let tmp2 = dev_alloc(c * sp * 4)?;
        unsafe {
            rad_3d_channel_ln_silu(stream, x.ptr as *const f32, self.norm1_w.ptr as *const f32, self.norm1_b.ptr as *const f32, tmp1.ptr as *mut f32, c as i32, sp as i32, 1e-5, 1);
        }
        self.conv1.forward(stream, &tmp1, &tmp2, d, h, w_sp);
        unsafe {
            rad_3d_channel_ln_silu(stream, tmp2.ptr as *const f32, self.norm2_w.ptr as *const f32, self.norm2_b.ptr as *const f32, tmp1.ptr as *mut f32, c as i32, sp as i32, 1e-5, 1);
        }
        self.conv2.forward(stream, &tmp1, &tmp2, d, h, w_sp);
        unsafe {
            rad_vec_add(stream, x.ptr as *const f32, tmp2.ptr as *const f32, tmp2.ptr as *mut f32, (c * sp) as i32);
        }
        Ok(tmp2)
    }
}

pub struct SparseStructureDecoder {
    input_layer: DenseConv3d,
    mid0: DenseResBlock3d,
    mid1: DenseResBlock3d,
    b0: DenseResBlock3d,
    b1: DenseResBlock3d,
    up0: DenseConv3d,
    b3: DenseResBlock3d,
    b4: DenseResBlock3d,
    up1: DenseConv3d,
    b6: DenseResBlock3d,
    b7: DenseResBlock3d,
    out_norm_w: DevBuf,
    out_norm_b: DevBuf,
    out_conv: DenseConv3d,
}

impl SparseStructureDecoder {
    pub fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        Ok(Self {
            input_layer: DenseConv3d::load(src, &format!("{p}input_layer"))?,
            mid0: DenseResBlock3d::load(src, &format!("{p}middle_block.0"))?,
            mid1: DenseResBlock3d::load(src, &format!("{p}middle_block.1"))?,
            b0: DenseResBlock3d::load(src, &format!("{p}blocks.0"))?,
            b1: DenseResBlock3d::load(src, &format!("{p}blocks.1"))?,
            up0: DenseConv3d::load(src, &format!("{p}blocks.2.conv"))?,
            b3: DenseResBlock3d::load(src, &format!("{p}blocks.3"))?,
            b4: DenseResBlock3d::load(src, &format!("{p}blocks.4"))?,
            up1: DenseConv3d::load(src, &format!("{p}blocks.5.conv"))?,
            b6: DenseResBlock3d::load(src, &format!("{p}blocks.6"))?,
            b7: DenseResBlock3d::load(src, &format!("{p}blocks.7"))?,
            out_norm_w: upload_f32(&src.load_f32(&format!("{p}out_layer.0.weight"))?)?,
            out_norm_b: upload_f32(&src.load_f32(&format!("{p}out_layer.0.bias"))?)?,
            out_conv: DenseConv3d::load(src, &format!("{p}out_layer.2"))?,
        })
    }

    pub fn decode_active_coords(&self, stream: HipStream, z_lat_chw: &[f32], target_res: usize) -> Result<Vec<[i32; 3]>> {
        let d_in = upload_f32(z_lat_chw)?;
        let mut h = dev_alloc(512 * 16 * 16 * 16 * 4)?;
        self.input_layer.forward(stream, &d_in, &h, 16, 16, 16);
        h = self.mid0.forward(stream, &h, 16, 16, 16)?;
        h = self.mid1.forward(stream, &h, 16, 16, 16)?;
        h = self.b0.forward(stream, &h, 16, 16, 16)?;
        h = self.b1.forward(stream, &h, 16, 16, 16)?;

        let up0_raw = dev_alloc(1024 * 16 * 16 * 16 * 4)?;
        self.up0.forward(stream, &h, &up0_raw, 16, 16, 16);
        h = dev_alloc(128 * 32 * 32 * 32 * 4)?;
        unsafe {
            rad_3d_pixel_shuffle3d(stream, up0_raw.ptr as *const f32, h.ptr as *mut f32, 128, 16, 16, 16);
        }
        drop(up0_raw);
        h = self.b3.forward(stream, &h, 32, 32, 32)?;
        h = self.b4.forward(stream, &h, 32, 32, 32)?;

        let up1_raw = dev_alloc(256 * 32 * 32 * 32 * 4)?;
        self.up1.forward(stream, &h, &up1_raw, 32, 32, 32);
        h = dev_alloc(32 * 64 * 64 * 64 * 4)?;
        unsafe {
            rad_3d_pixel_shuffle3d(stream, up1_raw.ptr as *const f32, h.ptr as *mut f32, 32, 32, 32, 32);
        }
        drop(up1_raw);
        h = self.b6.forward(stream, &h, 64, 64, 64)?;
        h = self.b7.forward(stream, &h, 64, 64, 64)?;

        let tmp = dev_alloc(32 * 64 * 64 * 64 * 4)?;
        unsafe {
            rad_3d_channel_ln_silu(stream, h.ptr as *const f32, self.out_norm_w.ptr as *const f32, self.out_norm_b.ptr as *const f32, tmp.ptr as *mut f32, 32, 64 * 64 * 64, 1e-5, 1);
        }
        let d_occ = dev_alloc(64 * 64 * 64 * 4)?;
        self.out_conv.forward(stream, &tmp, &d_occ, 64, 64, 64);
        hip_stream_sync(stream)?;
        let mut occ = vec![0.0f32; 64 * 64 * 64];
        hip_memcpy_d2h(occ.as_mut_ptr() as *mut u8, d_occ.ptr, occ.len() * 4)?;

        let ratio = (64 / target_res.max(1)).max(1);
        let mut coords = Vec::new();
        for x in 0..target_res {
            for y in 0..target_res {
                for z in 0..target_res {
                    let mut active = false;
                    'blk: for dx in 0..ratio {
                        for dy in 0..ratio {
                            for dz in 0..ratio {
                                let gx = x * ratio + dx;
                                let gy = y * ratio + dy;
                                let gz = z * ratio + dz;
                                if occ[gx * 4096 + gy * 64 + gz] > 0.0 {
                                    active = true;
                                    break 'blk;
                                }
                            }
                        }
                    }
                    if active {
                        coords.push([x as i32, y as i32, z as i32]);
                    }
                }
            }
        }
        Ok(coords)
    }
}

enum SparseConvWeight {
    Direct { w: DevBuf, b: DevBuf, c_in: usize, c_out: usize },
    GemmTaps { taps: Vec<GpuLinear>, c_in: usize, c_out: usize },
}

impl SparseConvWeight {
    fn load(src: &WeightSource, name: &str) -> Result<Self> {
        let sh = src.tensor_shape(&format!("{name}.weight"))?;
        let c_out = sh[0];
        let c_in = sh[4];
        let w_all = src.load_f32(&format!("{name}.weight"))?;
        let b_vec = src.load_f32(&format!("{name}.bias"))?;
        let b = upload_f32(&b_vec)?;
        if c_in >= 256 && (c_in % 32) == 0 {
            let mut taps = Vec::with_capacity(27);
            let mut tap_w = vec![0.0f32; c_out * c_in];
            let mut b_opt = Some(b);
            for k in 0..27 {
                for co in 0..c_out {
                    let src_off = (co * 27 + k) * c_in;
                    tap_w[co * c_in..(co + 1) * c_in].copy_from_slice(&w_all[src_off..src_off + c_in]);
                }
                let q8 = rad_core::weights::dequant::quantize_f32_rows_to_q(&tap_w, false);
                taps.push(GpuLinear {
                    w: upload_bytes(&q8)?,
                    bias: if k == 0 { b_opt.take() } else { None },
                    fmt: LinearFormat::Q8_0,
                    n_out: c_out,
                    n_in: c_in,
                    lora: Vec::new(),
                });
            }
            Ok(Self::GemmTaps { taps, c_in, c_out })
        } else {
            Ok(Self::Direct { w: upload_f32(&w_all)?, b, c_in, c_out })
        }
    }

    fn forward(&self, stream: HipStream, x: &DevBuf, d_nbr: &DevBuf, n_vox: usize, y: &DevBuf, q8: &DevBuf) -> Result<()> {
        match self {
            Self::Direct { w, b, c_in, c_out } => {
                unsafe {
                    rad_3d_sparse_conv3d(
                        stream,
                        x.ptr as *const f32,
                        w.ptr as *const f32,
                        b.ptr as *const f32,
                        d_nbr.ptr as *const i32,
                        y.ptr as *mut f32,
                        n_vox as i32,
                        *c_in as i32,
                        *c_out as i32,
                    );
                }
                Ok(())
            }
            Self::GemmTaps { taps, c_in, c_out } => {
                let gathered = dev_alloc(n_vox * c_in * 4)?;
                let tmp = dev_alloc(n_vox * c_out * 4)?;
                for (k, tap) in taps.iter().enumerate() {
                    unsafe {
                        rad_3d_sparse_gather(
                            stream,
                            x.ptr as *const f32,
                            d_nbr.ptr as *const i32,
                            gathered.ptr as *mut f32,
                            n_vox as i32,
                            *c_in as i32,
                            k as i32,
                        );
                    }
                    if k == 0 {
                        matmul_chunked(tap, stream, gathered.ptr as *const f32, q8.ptr, y.ptr as *mut f32, n_vox)?;
                    } else {
                        matmul_chunked(tap, stream, gathered.ptr as *const f32, q8.ptr, tmp.ptr as *mut f32, n_vox)?;
                        unsafe {
                            rad_vec_add(stream, y.ptr as *const f32, tmp.ptr as *const f32, y.ptr as *mut f32, (n_vox * c_out) as i32);
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

fn build_sparse_neighbors(coords: &[[i32; 3]]) -> Result<DevBuf> {
    let n = coords.len();
    let mut map: HashMap<(i32, i32, i32), i32> = HashMap::with_capacity(n * 2);
    for (i, &[x, y, z]) in coords.iter().enumerate() {
        map.insert((x, y, z), i as i32);
    }
    let mut nbr = vec![-1i32; n * 27];
    for (i, &[x, y, z]) in coords.iter().enumerate() {
        let base = i * 27;
        for kx in 0..3i32 {
            for ky in 0..3i32 {
                for kz in 0..3i32 {
                    let k = (kx * 9 + ky * 3 + kz) as usize;
                    if let Some(&idx) = map.get(&(x + kx - 1, y + ky - 1, z + kz - 1)) {
                        nbr[base + k] = idx;
                    }
                }
            }
        }
    }
    let raw = unsafe { std::slice::from_raw_parts(nbr.as_ptr() as *const u8, nbr.len() * 4) };
    upload_bytes(raw)
}

struct SparseConvNeXtBlock {
    conv: SparseConvWeight,
    norm_w: DevBuf,
    norm_b: DevBuf,
    mlp0: GpuLinear,
    mlp2: GpuLinear,
    dim: usize,
    mlp_h: usize,
}

impl SparseConvNeXtBlock {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let nw = src.load_f32(&format!("{prefix}.norm.weight"))?;
        let dim = nw.len();
        let m0_sh = src.tensor_shape(&format!("{prefix}.mlp.0.weight"))?;
        let mlp_h = m0_sh[0];
        let fmt = if (dim % 32) == 0 { LinearFormat::Q8_0 } else { LinearFormat::F32 };
        Ok(Self {
            conv: SparseConvWeight::load(src, &format!("{prefix}.conv"))?,
            norm_w: upload_f32(&nw)?,
            norm_b: upload_f32(&src.load_f32(&format!("{prefix}.norm.bias"))?)?,
            mlp0: src.load_linear_gpu(&format!("{prefix}.mlp.0.weight"), Some(&format!("{prefix}.mlp.0.bias")), fmt)?,
            mlp2: src.load_linear_gpu(&format!("{prefix}.mlp.2.weight"), Some(&format!("{prefix}.mlp.2.bias")), fmt)?,
            dim,
            mlp_h,
        })
    }

    fn forward(&self, stream: HipStream, x: &DevBuf, d_nbr: &DevBuf, n_vox: usize, q8: &DevBuf) -> Result<DevBuf> {
        let h = dev_alloc(n_vox * self.dim * 4)?;
        let nrm = dev_alloc(n_vox * self.dim * 4)?;
        let mid = dev_alloc(n_vox * self.mlp_h * 4)?;
        self.conv.forward(stream, x, d_nbr, n_vox, &h, q8)?;
        unsafe {
            rad_3d_layernorm_adaln(stream, h.ptr as *const f32, self.norm_w.ptr as *const f32, self.norm_b.ptr as *const f32, std::ptr::null(), std::ptr::null(), nrm.ptr as *mut f32, n_vox as i32, self.dim as i32, 1e-6, 0);
        }
        matmul_chunked(&self.mlp0, stream, nrm.ptr as *const f32, q8.ptr, mid.ptr as *mut f32, n_vox)?;
        unsafe {
            rad_flux_silu(stream, mid.ptr as *const f32, mid.ptr as *mut f32, (n_vox * self.mlp_h) as i32);
        }
        matmul_chunked(&self.mlp2, stream, mid.ptr as *const f32, q8.ptr, h.ptr as *mut f32, n_vox)?;
        unsafe {
            rad_vec_add(stream, x.ptr as *const f32, h.ptr as *const f32, h.ptr as *mut f32, (n_vox * self.dim) as i32);
        }
        Ok(h)
    }
}

struct SparseC2sUpBlock {
    norm1_w: DevBuf,
    norm1_b: DevBuf,
    conv1: SparseConvWeight,
    conv2: SparseConvWeight,
    to_subdiv: Option<GpuLinear>,
    c_in: usize,
    c_out: usize,
}

impl SparseC2sUpBlock {
    fn load(src: &WeightSource, prefix: &str, pred_subdiv: bool) -> Result<Self> {
        let n1w = src.load_f32(&format!("{prefix}.norm1.weight"))?;
        let c_in = n1w.len();
        let c2_sh = src.tensor_shape(&format!("{prefix}.conv2.weight"))?;
        let c_out = c2_sh[0];
        let to_subdiv = if pred_subdiv {
            Some(src.load_linear_gpu(&format!("{prefix}.to_subdiv.weight"), Some(&format!("{prefix}.to_subdiv.bias")), LinearFormat::F32)?)
        } else {
            None
        };
        Ok(Self {
            norm1_w: upload_f32(&n1w)?,
            norm1_b: upload_f32(&src.load_f32(&format!("{prefix}.norm1.bias"))?)?,
            conv1: SparseConvWeight::load(src, &format!("{prefix}.conv1"))?,
            conv2: SparseConvWeight::load(src, &format!("{prefix}.conv2"))?,
            to_subdiv,
            c_in,
            c_out,
        })
    }

    fn forward(
        &self,
        stream: HipStream,
        x: &DevBuf,
        coords: &[[i32; 3]],
        d_nbr: &DevBuf,
        guide_mask: Option<&[bool]>,
        q8: &DevBuf,
    ) -> Result<(DevBuf, Vec<[i32; 3]>, Vec<bool>)> {
        let n = coords.len();
        let mask: Vec<bool> = if let Some(gm) = guide_mask {
            gm.to_vec()
        } else if let Some(ref ts) = self.to_subdiv {
            let d_sub = dev_alloc(n * 8 * 4)?;
            matmul_chunked(ts, stream, x.ptr as *const f32, q8.ptr, d_sub.ptr as *mut f32, n)?;
            hip_stream_sync(stream)?;
            let mut sub_h = vec![0.0f32; n * 8];
            hip_memcpy_d2h(sub_h.as_mut_ptr() as *mut u8, d_sub.ptr, sub_h.len() * 4)?;
            sub_h.into_iter().map(|v| v > 0.0).collect()
        } else {
            vec![true; n * 8]
        };

        let nrm1 = dev_alloc(n * self.c_in * 4)?;
        unsafe {
            rad_3d_layernorm_adaln(stream, x.ptr as *const f32, self.norm1_w.ptr as *const f32, self.norm1_b.ptr as *const f32, std::ptr::null(), std::ptr::null(), nrm1.ptr as *mut f32, n as i32, self.c_in as i32, 1e-6, 0);
            rad_flux_silu(stream, nrm1.ptr as *const f32, nrm1.ptr as *mut f32, (n * self.c_in) as i32);
        }
        let h_raw = dev_alloc(n * 8 * self.c_out * 4)?;
        self.conv1.forward(stream, &nrm1, d_nbr, n, &h_raw, q8)?;
        hip_stream_sync(stream)?;

        let mut h_raw_host = vec![0.0f32; n * 8 * self.c_out];
        hip_memcpy_d2h(h_raw_host.as_mut_ptr() as *mut u8, h_raw.ptr, h_raw_host.len() * 4)?;
        let mut x_host = vec![0.0f32; n * self.c_in];
        hip_memcpy_d2h(x_host.as_mut_ptr() as *mut u8, x.ptr, x_host.len() * 4)?;
        drop(h_raw);

        let x_sub_c = self.c_in / 8;
        let rep = self.c_out / x_sub_c.max(1);
        let mut child_coords = Vec::new();
        let mut child_h = Vec::new();
        let mut child_skip = Vec::new();
        for p in 0..n {
            let [px, py, pz] = coords[p];
            for s in 0..8usize {
                if !mask[p * 8 + s] {
                    continue;
                }
                let dx = (s & 1) as i32;
                let dy = ((s >> 1) & 1) as i32;
                let dz = ((s >> 2) & 1) as i32;
                child_coords.push([px * 2 + dx, py * 2 + dy, pz * 2 + dz]);
                let h_off = (p * 8 + s) * self.c_out;
                child_h.extend_from_slice(&h_raw_host[h_off..h_off + self.c_out]);
                let x_off = p * self.c_in + s * x_sub_c;
                for ci in 0..x_sub_c {
                    let val = x_host[x_off + ci];
                    for _ in 0..rep {
                        child_skip.push(val);
                    }
                }
            }
        }
        let nc = child_coords.len();
        if nc == 0 {
            bail!("TRELLIS.2 subdivision produced 0 active child voxels");
        }
        let d_ch = upload_f32(&child_h)?;
        let d_cskip = upload_f32(&child_skip)?;
        let d_cnbr = build_sparse_neighbors(&child_coords)?;
        let d_cnrm = dev_alloc(nc * self.c_out * 4)?;
        let q8_c = dev_alloc(nc * (self.c_out.max(32) / 32) * 40 + 4096)?;
        unsafe {
            rad_3d_layernorm_adaln(stream, d_ch.ptr as *const f32, std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), d_cnrm.ptr as *mut f32, nc as i32, self.c_out as i32, 1e-6, 0);
            rad_flux_silu(stream, d_cnrm.ptr as *const f32, d_cnrm.ptr as *mut f32, (nc * self.c_out) as i32);
        }
        let d_out = dev_alloc(nc * self.c_out * 4)?;
        self.conv2.forward(stream, &d_cnrm, &d_cnbr, nc, &d_out, &q8_c)?;
        unsafe {
            rad_vec_add(stream, d_out.ptr as *const f32, d_cskip.ptr as *const f32, d_out.ptr as *mut f32, (nc * self.c_out) as i32);
        }
        Ok((d_out, child_coords, mask))
    }
}

struct SparseDecoderStage {
    blocks: Vec<SparseConvNeXtBlock>,
    up: Option<SparseC2sUpBlock>,
}

pub struct SparseVaeDecoder {
    from_latent: GpuLinear,
    stages: Vec<SparseDecoderStage>,
    output_layer: GpuLinear,
    out_channels: usize,
    last_dim: usize,
}

impl SparseVaeDecoder {
    pub fn load(src: &WeightSource, prefix: &str, pred_subdiv: bool) -> Result<Self> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let from_latent = src.load_linear_gpu(&format!("{p}from_latent.weight"), Some(&format!("{p}from_latent.bias")), LinearFormat::F32)?;
        let output_layer = src.load_linear_gpu(&format!("{p}output_layer.weight"), Some(&format!("{p}output_layer.bias")), LinearFormat::F32)?;
        let out_sh = src.tensor_shape(&format!("{p}output_layer.weight"))?;
        let out_channels = out_sh[0];
        let last_dim = out_sh[1];
        let stage_counts = [4usize, 16, 8, 4];
        let mut stages = Vec::with_capacity(4);
        for (si, &nb) in stage_counts.iter().enumerate() {
            let mut blocks = Vec::with_capacity(nb);
            for bi in 0..nb {
                blocks.push(SparseConvNeXtBlock::load(src, &format!("{p}blocks.{si}.{bi}"))?);
            }
            let up_key = format!("{p}blocks.{si}.{nb}.conv1.weight");
            let up = if src.has_tensor(&up_key) {
                Some(SparseC2sUpBlock::load(src, &format!("{p}blocks.{si}.{nb}"), pred_subdiv)?)
            } else {
                None
            };
            stages.push(SparseDecoderStage { blocks, up });
        }
        eprintln!("[rad-3d] SparseVaeDecoder '{prefix}' loaded (out_ch={out_channels}, pred_subdiv={pred_subdiv})");
        Ok(Self { from_latent, stages, output_layer, out_channels, last_dim })
    }

    pub fn forward(
        &self,
        stream: HipStream,
        slat_feats: &[f32],
        init_coords: &[[i32; 3]],
        guide_masks: Option<&[Vec<bool>]>,
    ) -> Result<(Vec<f32>, Vec<[i32; 3]>, Vec<Vec<bool>>)> {
        let mut coords = init_coords.to_vec();
        let mut n = coords.len();
        let d_in = upload_f32(slat_feats)?;
        let d0 = self.from_latent.n_out;
        let mut q8 = dev_alloc(n.min(32768) * (d0 * 4 / 32) * 40 + 4096)?;
        let mut x = dev_alloc(n * d0 * 4)?;
        matmul_chunked(&self.from_latent, stream, d_in.ptr as *const f32, q8.ptr, x.ptr as *mut f32, n)?;
        let mut subs = Vec::new();
        for (si, stg) in self.stages.iter().enumerate() {
            let d_nbr = build_sparse_neighbors(&coords)?;
            let cur_dim = if !stg.blocks.is_empty() { stg.blocks[0].dim } else { self.last_dim };
            let q8_need = n.min(32768) * (cur_dim * 4 / 32) * 40 + 4096;
            if q8.len < q8_need {
                q8 = dev_alloc(q8_need)?;
            }
            for blk in &stg.blocks {
                x = blk.forward(stream, &x, &d_nbr, n, &q8)?;
            }
            if let Some(ref up) = stg.up {
                let gm = guide_masks.and_then(|g| g.get(si)).map(|v| v.as_slice());
                let (nx, nc, mask) = up.forward(stream, &x, &coords, &d_nbr, gm, &q8)?;
                subs.push(mask);
                x = nx;
                coords = nc;
                n = coords.len();
            }
        }
        let d_nrm = dev_alloc(n * self.last_dim * 4)?;
        let d_out = dev_alloc(n * self.out_channels * 4)?;
        let q8_out = dev_alloc(n.min(32768) * (self.last_dim.max(32) / 32) * 40 + 4096)?;
        unsafe {
            rad_3d_layernorm_adaln(stream, x.ptr as *const f32, std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), d_nrm.ptr as *mut f32, n as i32, self.last_dim as i32, 1e-5, 0);
        }
        matmul_chunked(&self.output_layer, stream, d_nrm.ptr as *const f32, q8_out.ptr, d_out.ptr as *mut f32, n)?;
        hip_stream_sync(stream)?;
        let mut out = vec![0.0f32; n * self.out_channels];
        hip_memcpy_d2h(out.as_mut_ptr() as *mut u8, d_out.ptr, out.len() * 4)?;
        Ok((out, coords, subs))
    }
}

pub struct Trellis2Paths {
    pub dino_path: std::path::PathBuf,
    pub dit_path: std::path::PathBuf,
    pub shape_vae_path: std::path::PathBuf,
    pub tex_vae_path: Option<std::path::PathBuf>,
}

pub struct Trellis2GenConfig {
    pub resolution: usize,
    pub ss_steps: usize,
    pub shape_steps: usize,
    pub tex_steps: usize,
    pub guidance: f32,
    pub seed: u64,
    pub generate_texture: bool,
    pub prefer_q4: bool,
}

impl Default for Trellis2GenConfig {
    fn default() -> Self {
        Self {
            resolution: 512,
            ss_steps: 12,
            shape_steps: 12,
            tex_steps: 12,
            guidance: 7.5,
            seed: 42,
            generate_texture: true,
            prefer_q4: false,
        }
    }
}

fn flow_euler_sample(
    stream: HipStream,
    dit: &TrellisFlowDit,
    d_coords: &DevBuf,
    n_tokens: usize,
    d_cond: &DevBuf,
    d_uncond: &DevBuf,
    n_cond: usize,
    steps: usize,
    rescale_t: f32,
    guidance_strength: f32,
    guidance_rescale: f32,
    cfg_lo: f32,
    cfg_hi: f32,
    seed: u64,
    cond_feats_concat: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let c_out = dit.out_channels;
    let c_in = dit.in_channels;
    let mut x = rng_normal(seed, n_tokens * c_out);
    let mut ws = TrellisWorkspace::new()?;
    let d_x_in = dev_alloc(n_tokens * c_in * 4)?;
    let d_v_pos = dev_alloc(n_tokens * c_out * 4)?;
    let d_v_neg = dev_alloc(n_tokens * c_out * 4)?;
    let mut v_pos = vec![0.0f32; n_tokens * c_out];
    let mut v_neg = vec![0.0f32; n_tokens * c_out];
    let mut x_cat = if cond_feats_concat.is_some() {
        vec![0.0f32; n_tokens * c_in]
    } else {
        Vec::new()
    };

    let sigma_min = 1e-5f32;
    let t_sched: Vec<f32> = (0..=steps)
        .map(|i| {
            let u = 1.0 - (i as f32) / (steps as f32);
            (rescale_t * u) / (1.0 + (rescale_t - 1.0) * u)
        })
        .collect();

    for i in 0..steps {
        let t = t_sched[i];
        let t_prev = t_sched[i + 1];
        let dt = t - t_prev;
        let t_scaled = t * 1000.0;
        if let Some(extra) = cond_feats_concat {
            let c_extra = c_in - c_out;
            for tok in 0..n_tokens {
                x_cat[tok * c_in..tok * c_in + c_out].copy_from_slice(&x[tok * c_out..(tok + 1) * c_out]);
                x_cat[tok * c_in + c_out..(tok + 1) * c_in].copy_from_slice(&extra[tok * c_extra..(tok + 1) * c_extra]);
            }
            hip_memcpy_h2d(d_x_in.ptr, x_cat.as_ptr() as *const u8, x_cat.len() * 4)?;
        } else {
            hip_memcpy_h2d(d_x_in.ptr, x.as_ptr() as *const u8, x.len() * 4)?;
        }

        dit.forward(stream, &d_x_in, d_coords, n_tokens, t_scaled, d_cond, n_cond, &d_v_pos, &mut ws)?;
        let use_cfg = t >= cfg_lo && t <= cfg_hi && (guidance_strength - 1.0).abs() > 1e-4 && guidance_strength > 0.0;
        if use_cfg {
            dit.forward(stream, &d_x_in, d_coords, n_tokens, t_scaled, d_uncond, n_cond, &d_v_neg, &mut ws)?;
            hip_stream_sync(stream)?;
            hip_memcpy_d2h(v_pos.as_mut_ptr() as *mut u8, d_v_pos.ptr, v_pos.len() * 4)?;
            hip_memcpy_d2h(v_neg.as_mut_ptr() as *mut u8, d_v_neg.ptr, v_neg.len() * 4)?;
            let alpha_t = 1.0 - sigma_min;
            let beta_t = sigma_min + (1.0 - sigma_min) * t;
            let mut v_cfg = vec![0.0f32; x.len()];
            for k in 0..x.len() {
                v_cfg[k] = guidance_strength * v_pos[k] + (1.0 - guidance_strength) * v_neg[k];
            }
            if guidance_rescale > 0.0 && beta_t > 1e-6 {
                let mut m_pos = 0.0f64;
                let mut m_cfg = 0.0f64;
                for k in 0..x.len() {
                    m_pos += (alpha_t * x[k] - beta_t * v_pos[k]) as f64;
                    m_cfg += (alpha_t * x[k] - beta_t * v_cfg[k]) as f64;
                }
                m_pos /= x.len() as f64;
                m_cfg /= x.len() as f64;
                let mut s_pos = 0.0f64;
                let mut s_cfg = 0.0f64;
                for k in 0..x.len() {
                    let dp = (alpha_t * x[k] - beta_t * v_pos[k]) as f64 - m_pos;
                    let dc = (alpha_t * x[k] - beta_t * v_cfg[k]) as f64 - m_cfg;
                    s_pos += dp * dp;
                    s_cfg += dc * dc;
                }
                let ratio = ((s_pos / (s_cfg + 1e-12)).sqrt()) as f32;
                for k in 0..x.len() {
                    let x0_cfg = alpha_t * x[k] - beta_t * v_cfg[k];
                    let x0_res = x0_cfg * ratio;
                    let x0_f = guidance_rescale * x0_res + (1.0 - guidance_rescale) * x0_cfg;
                    v_cfg[k] = (alpha_t * x[k] - x0_f) / beta_t;
                }
            }
            for k in 0..x.len() {
                x[k] -= dt * v_cfg[k];
            }
        } else if cond_feats_concat.is_none() {
            unsafe {
                rad_flux_euler_step(stream, d_x_in.ptr as *mut f32, d_v_pos.ptr as *const f32, -dt, x.len() as i32);
            }
            hip_stream_sync(stream)?;
            hip_memcpy_d2h(x.as_mut_ptr() as *mut u8, d_x_in.ptr, x.len() * 4)?;
        } else {
            hip_stream_sync(stream)?;
            hip_memcpy_d2h(v_pos.as_mut_ptr() as *mut u8, d_v_pos.ptr, v_pos.len() * 4)?;
            for k in 0..x.len() {
                x[k] -= dt * v_pos[k];
            }
        }
    }
    Ok(x)
}

pub fn run_trellis2(stream: HipStream, paths: &Trellis2Paths, img_bytes: &[u8], cfg: &Trellis2GenConfig) -> Result<Mesh3D> {
    let t0 = std::time::Instant::now();
    let dino = DinoV3Encoder::load(&paths.dino_path)?;
    let (d_cond512, n_cond512, c_dim) = dino.encode(stream, img_bytes, 512, true, None, false)?;
    let d_uncond512 = upload_f32(&vec![0.0f32; n_cond512 * c_dim])?;
    drop(dino);
    unsafe { rad_cache_clear(); }
    eprintln!("[rad-3d] TRELLIS.2 DINOv3 encoded in {:.2}s ({n_cond512}x{c_dim})", t0.elapsed().as_secs_f64());

    let dit_src = WeightSource::open(&paths.dit_path).with_context(|| format!("open {}", paths.dit_path.display()))?;
    let ss_prefix = if dit_src.has_tensor("model.structure_model.input_layer.weight") {
        "model.structure_model"
    } else {
        ""
    };
    let t1 = std::time::Instant::now();
    let ss_dit = TrellisFlowDit::load(&dit_src, ss_prefix, cfg.prefer_q4)?;
    let mut ss_coords = Vec::with_capacity(4096 * 3);
    for x in 0..16i32 {
        for y in 0..16i32 {
            for z in 0..16i32 {
                ss_coords.push(x);
                ss_coords.push(y);
                ss_coords.push(z);
            }
        }
    }
    let d_ss_coords = upload_bytes(unsafe { std::slice::from_raw_parts(ss_coords.as_ptr() as *const u8, ss_coords.len() * 4) })?;
    let ss_lat_tok = flow_euler_sample(
        stream,
        &ss_dit,
        &d_ss_coords,
        4096,
        &d_cond512,
        &d_uncond512,
        n_cond512,
        cfg.ss_steps,
        5.0,
        cfg.guidance,
        0.7,
        0.6,
        1.0,
        cfg.seed,
        None,
    )?;
    drop(ss_dit);
    unsafe { rad_cache_clear(); }
    let mut ss_lat_chw = vec![0.0f32; 8 * 4096];
    for tok in 0..4096 {
        for c in 0..8 {
            ss_lat_chw[c * 4096 + tok] = ss_lat_tok[tok * 8 + c];
        }
    }
    let vae_src = WeightSource::open(&paths.shape_vae_path).with_context(|| format!("open {}", paths.shape_vae_path.display()))?;
    let sd_prefix = if vae_src.has_tensor("struct_dec.input_layer.weight") { "struct_dec" } else { "" };
    let ss_dec = SparseStructureDecoder::load(&vae_src, sd_prefix)?;
    let active_coords = ss_dec.decode_active_coords(stream, &ss_lat_chw, 32)?;
    drop(ss_dec);
    unsafe { rad_cache_clear(); }
    eprintln!(
        "[rad-3d] TRELLIS.2 Stage 1 SparseStructure done in {:.2}s -> {} active 32^3 voxels",
        t1.elapsed().as_secs_f64(),
        active_coords.len()
    );
    if active_coords.is_empty() {
        bail!("TRELLIS.2 Stage 1 produced 0 active voxels");
    }

    let t2 = std::time::Instant::now();
    let shape_prefix = if dit_src.has_tensor("model.img2shape_512.input_layer.weight") {
        "model.img2shape_512"
    } else if dit_src.has_tensor("model.img2shape.input_layer.weight") {
        "model.img2shape"
    } else {
        ""
    };
    let shape_dit = TrellisFlowDit::load(&dit_src, shape_prefix, cfg.prefer_q4)?;
    let mut flat_coords = Vec::with_capacity(active_coords.len() * 3);
    for &[x, y, z] in &active_coords {
        flat_coords.push(x);
        flat_coords.push(y);
        flat_coords.push(z);
    }
    let d_sp_coords = upload_bytes(unsafe { std::slice::from_raw_parts(flat_coords.as_ptr() as *const u8, flat_coords.len() * 4) })?;
    let mut shape_slat_norm = flow_euler_sample(
        stream,
        &shape_dit,
        &d_sp_coords,
        active_coords.len(),
        &d_cond512,
        &d_uncond512,
        n_cond512,
        cfg.shape_steps,
        3.0,
        cfg.guidance,
        0.5,
        0.6,
        1.0,
        cfg.seed.wrapping_add(1),
        None,
    )?;
    drop(shape_dit);
    unsafe { rad_cache_clear(); }
    let mut shape_slat = shape_slat_norm.clone();
    for tok in 0..active_coords.len() {
        for c in 0..32 {
            shape_slat[tok * 32 + c] = shape_slat_norm[tok * 32 + c] * SHAPE_SLAT_STD[c] + SHAPE_SLAT_MEAN[c];
        }
    }
    let sh_dec_prefix = if vae_src.has_tensor("shape_dec.from_latent.weight") { "shape_dec" } else { "" };
    let shape_dec = SparseVaeDecoder::load(&vae_src, sh_dec_prefix, true)?;
    let (fdg_raw, final_coords, guide_subs) = shape_dec.forward(stream, &shape_slat, &active_coords, None)?;
    drop(shape_dec);
    unsafe { rad_cache_clear(); }
    eprintln!(
        "[rad-3d] TRELLIS.2 Stage 2 Shape done in {:.2}s -> {} O-voxels",
        t2.elapsed().as_secs_f64(),
        final_coords.len()
    );

    let pbr_attrs: Option<Vec<[f32; 6]>> = if cfg.generate_texture {
        if let Some(ref tex_vae_p) = paths.tex_vae_path {
            if dit_src.has_tensor("model.shape2txt.input_layer.weight") && tex_vae_p.exists() {
                let t3 = std::time::Instant::now();
                let tex_dit = TrellisFlowDit::load(&dit_src, "model.shape2txt", cfg.prefer_q4)?;
                let tex_slat_norm = flow_euler_sample(
                    stream,
                    &tex_dit,
                    &d_sp_coords,
                    active_coords.len(),
                    &d_cond512,
                    &d_uncond512,
                    n_cond512,
                    cfg.tex_steps,
                    3.0,
                    1.0,
                    0.0,
                    0.6,
                    0.9,
                    cfg.seed.wrapping_add(2),
                    Some(&shape_slat_norm),
                )?;
                drop(tex_dit);
                unsafe { rad_cache_clear(); }
                let mut tex_slat = vec![0.0f32; tex_slat_norm.len()];
                for tok in 0..active_coords.len() {
                    for c in 0..32 {
                        tex_slat[tok * 32 + c] = tex_slat_norm[tok * 32 + c] * TEX_SLAT_STD[c] + TEX_SLAT_MEAN[c];
                    }
                }
                let tex_src = WeightSource::open(tex_vae_p)?;
                let tv_prefix = if tex_src.has_tensor("txt_dec.from_latent.weight") {
                    "txt_dec"
                } else if tex_src.has_tensor("tex_dec.from_latent.weight") {
                    "tex_dec"
                } else {
                    ""
                };
                let tex_dec = SparseVaeDecoder::load(&tex_src, tv_prefix, false)?;
                let (tex_raw, _, _) = tex_dec.forward(stream, &tex_slat, &active_coords, Some(&guide_subs))?;
                drop(tex_dec);
                unsafe { rad_cache_clear(); }
                let nv = final_coords.len();
                let mut attrs = Vec::with_capacity(nv);
                for i in 0..nv {
                    let b = i * 6;
                    attrs.push([
                        (tex_raw[b] * 0.5 + 0.5).clamp(0.0, 1.0),
                        (tex_raw[b + 1] * 0.5 + 0.5).clamp(0.0, 1.0),
                        (tex_raw[b + 2] * 0.5 + 0.5).clamp(0.0, 1.0),
                        (tex_raw[b + 3] * 0.5 + 0.5).clamp(0.0, 1.0),
                        (tex_raw[b + 4] * 0.5 + 0.5).clamp(0.0, 1.0),
                        (tex_raw[b + 5] * 0.5 + 0.5).clamp(0.0, 1.0),
                    ]);
                }
                eprintln!("[rad-3d] TRELLIS.2 Stage 3 PBR Texture done in {:.2}s", t3.elapsed().as_secs_f64());
                Some(attrs)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let _ = &mut shape_slat_norm;
    let nv = final_coords.len();
    let mut dual_verts = Vec::with_capacity(nv);
    let mut intersected = Vec::with_capacity(nv);
    let mut quad_lerp = Vec::with_capacity(nv);
    let sigmoid = |v: f32| -> f32 { 1.0 / (1.0 + (-v).exp()) };
    let softplus = |v: f32| -> f32 { if v > 20.0 { v } else { (1.0 + v.exp()).ln() } };
    for i in 0..nv {
        let b = i * 7;
        dual_verts.push([
            2.0 * sigmoid(fdg_raw[b]) - 0.5,
            2.0 * sigmoid(fdg_raw[b + 1]) - 0.5,
            2.0 * sigmoid(fdg_raw[b + 2]) - 0.5,
        ]);
        intersected.push([fdg_raw[b + 3] > 0.0, fdg_raw[b + 4] > 0.0, fdg_raw[b + 5] > 0.0]);
        quad_lerp.push(softplus(fdg_raw[b + 6]));
    }
    let mesh = flexible_dual_grid_to_mesh(
        &final_coords,
        &dual_verts,
        &intersected,
        &quad_lerp,
        512,
        pbr_attrs.as_deref(),
    );
    eprintln!(
        "[rad-3d] TRELLIS.2 mesh extracted: {} verts, {} faces (total {:.2}s)",
        mesh.vertices.len(),
        mesh.faces.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(mesh)
}
