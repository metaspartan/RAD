use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;

pub const LTX25_DISTILLED_SIGMAS: [f32; 9] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0,
];

pub struct Ltx25Config {
    pub num_layers: usize,
    pub v_dim: usize,
    pub v_heads: usize,
    pub v_head_dim: usize,
    pub v_in_ch: usize,
    pub a_dim: usize,
    pub a_heads: usize,
    pub a_head_dim: usize,
    pub a_in_ch: usize,
    pub caption_dim: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub default_steps: usize,
    pub default_guidance: f32,
    pub is_distilled: bool,
    pub has_cross_adaln: bool,
    pub has_av_ca_adaln: bool,
}

impl Default for Ltx25Config {
    fn default() -> Self {
        Self {
            num_layers: 48,
            v_dim: 4096,
            v_heads: 32,
            v_head_dim: 128,
            v_in_ch: 128,
            a_dim: 2048,
            a_heads: 32,
            a_head_dim: 64,
            a_in_ch: 128,
            caption_dim: 3840,
            eps: 1e-6,
            rope_theta: 10000.0,
            default_steps: 8,
            default_guidance: 1.0,
            is_distilled: true,
            has_cross_adaln: false,
            has_av_ca_adaln: false,
        }
    }
}

struct LtxAdaSingle {
    lin1: GpuLinear,
    lin2: GpuLinear,
    proj: GpuLinear,
    emb_dim: usize,
    out_dim: usize,
}

impl LtxAdaSingle {
    fn load(src: &WeightSource, prefix: &str) -> Result<Self> {
        let lin1 = src.load_linear_gpu(
            &format!("{prefix}.emb.timestep_embedder.linear_1.weight"),
            Some(&format!("{prefix}.emb.timestep_embedder.linear_1.bias")),
            LinearFormat::F32,
        )?;
        let lin2 = src.load_linear_gpu(
            &format!("{prefix}.emb.timestep_embedder.linear_2.weight"),
            Some(&format!("{prefix}.emb.timestep_embedder.linear_2.bias")),
            LinearFormat::F32,
        )?;
        let proj = src.load_linear_gpu(
            &format!("{prefix}.linear.weight"),
            Some(&format!("{prefix}.linear.bias")),
            LinearFormat::F32,
        )?;
        let emb_dim = lin2.n_out;
        let out_dim = proj.n_out;
        Ok(Self { lin1, lin2, proj, emb_dim, out_dim })
    }

    fn try_load(src: &WeightSource, prefix: &str) -> Result<Option<Self>> {
        if src.has_tensor(&format!("{prefix}.linear.weight")) {
            Ok(Some(Self::load(src, prefix)?))
        } else {
            Ok(None)
        }
    }

    fn forward(
        &self,
        s: HipStream,
        d_tsin: *const f32,
        xq: *mut std::ffi::c_void,
        d_tmp: *mut f32,
        d_emb: *mut f32,
        d_out: *mut f32,
    ) -> Result<()> {
        self.lin1.matmul(s, d_tsin, xq, d_tmp, 1)?;
        unsafe { ops_ext::rad_flux_silu(s, d_tmp, d_tmp, self.emb_dim as i32); }
        self.lin2.matmul(s, d_tmp, xq, d_emb, 1)?;
        unsafe { ops_ext::rad_flux_silu(s, d_emb, d_tmp, self.emb_dim as i32); }
        self.proj.matmul(s, d_tmp, xq, d_out, 1)?;
        Ok(())
    }
}

struct LtxAttn {
    q: GpuLinear,
    k: GpuLinear,
    v: GpuLinear,
    o: GpuLinear,
    qn: DevBuf,
    kn: DevBuf,
    gate: Option<GpuLinear>,
}

impl LtxAttn {
    fn load(src: &WeightSource, prefix: &str, fmt: LinearFormat) -> Result<Self> {
        let gb = format!("{prefix}.to_gate_logits.bias");
        let gate = if src.has_tensor(&format!("{prefix}.to_gate_logits.weight")) {
            Some(src.load_linear_gpu(
                &format!("{prefix}.to_gate_logits.weight"),
                if src.has_tensor(&gb) { Some(gb.as_str()) } else { None },
                LinearFormat::F32,
            )?)
        } else {
            None
        };
        let bq = format!("{prefix}.to_q.bias");
        let bk = format!("{prefix}.to_k.bias");
        let bv = format!("{prefix}.to_v.bias");
        let bo = format!("{prefix}.to_out.0.bias");
        Ok(Self {
            q: src.load_linear_gpu(&format!("{prefix}.to_q.weight"), if src.has_tensor(&bq) { Some(&bq) } else { None }, fmt)?,
            k: src.load_linear_gpu(&format!("{prefix}.to_k.weight"), if src.has_tensor(&bk) { Some(&bk) } else { None }, fmt)?,
            v: src.load_linear_gpu(&format!("{prefix}.to_v.weight"), if src.has_tensor(&bv) { Some(&bv) } else { None }, fmt)?,
            o: src.load_linear_gpu(&format!("{prefix}.to_out.0.weight"), if src.has_tensor(&bo) { Some(&bo) } else { None }, fmt)?,
            qn: src.load_f32_dev(&format!("{prefix}.q_norm.weight"))?,
            kn: src.load_f32_dev(&format!("{prefix}.k_norm.weight"))?,
            gate,
        })
    }

    fn apply_gate(
        &self,
        s: HipStream,
        x_in: *const f32,
        attn_out: *mut f32,
        d_gate: *mut f32,
        xq: *mut std::ffi::c_void,
        seq: usize,
        n_head: usize,
        dh: usize,
    ) -> Result<()> {
        if let Some(ref g) = self.gate {
            g.matmul(s, x_in, xq, d_gate, seq)?;
            unsafe {
                ops_ext::rad_llm_head_gate_mul(s, attn_out, d_gate, std::ptr::null_mut(), n_head as i32, dh as i32, seq as i32, 0);
                ops::rad_vec_add(s, attn_out, attn_out, attn_out, (seq * n_head * dh) as i32);
            }
        }
        Ok(())
    }
}

struct LtxConnectorBlock {
    attn1: LtxAttn,
    ff_in: GpuLinear,
    ff_out: GpuLinear,
}

struct LtxConnector1d {
    dim: usize,
    n_head: usize,
    dh: usize,
    registers: Vec<f32>,
    n_reg: usize,
    blocks: Vec<LtxConnectorBlock>,
}

impl LtxConnector1d {
    fn try_load(src: &WeightSource, prefix: &str, fmt: LinearFormat) -> Result<Option<Self>> {
        let b0 = format!("{prefix}.transformer_1d_blocks.0.attn1.to_q.weight");
        if !src.has_tensor(&b0) {
            return Ok(None);
        }
        let sh = src.tensor_shape(&b0)?;
        let dim = sh[0];
        let g_sh = src.tensor_shape(&format!("{prefix}.transformer_1d_blocks.0.attn1.to_gate_logits.weight")).ok();
        let n_head = g_sh.map(|s| s[0]).unwrap_or_else(|| if dim >= 4096 { 32 } else { 32 });
        let dh = (dim / n_head.max(1)).max(1);
        let reg_name = format!("{prefix}.learnable_registers");
        let (registers, n_reg) = if src.has_tensor(&reg_name) {
            let rsh = src.tensor_shape(&reg_name)?;
            (src.load_f32(&reg_name)?, rsh[0])
        } else {
            (Vec::new(), 0)
        };
        let mut blocks = Vec::new();
        let mut bi = 0usize;
        while src.has_tensor(&format!("{prefix}.transformer_1d_blocks.{bi}.attn1.to_q.weight")) {
            let bp = format!("{prefix}.transformer_1d_blocks.{bi}");
            let b0f = format!("{bp}.ff.net.0.proj.bias");
            let b2f = format!("{bp}.ff.net.2.bias");
            blocks.push(LtxConnectorBlock {
                attn1: LtxAttn::load(src, &format!("{bp}.attn1"), fmt)?,
                ff_in: src.load_linear_gpu(&format!("{bp}.ff.net.0.proj.weight"), if src.has_tensor(&b0f) { Some(&b0f) } else { None }, fmt)?,
                ff_out: src.load_linear_gpu(&format!("{bp}.ff.net.2.weight"), if src.has_tensor(&b2f) { Some(&b2f) } else { None }, fmt)?,
            });
            bi += 1;
        }
        Ok(Some(Self { dim, n_head, dh, registers, n_reg, blocks }))
    }

    fn forward(&self, s: HipStream, valid_emb: &[f32], n_valid: usize, target_seq: usize, theta: f64, eps: f32) -> Result<DevBuf> {
        let d = self.dim;
        let seq = if self.n_reg > 0 {
            let m = target_seq.max(n_valid);
            ((m + self.n_reg - 1) / self.n_reg) * self.n_reg
        } else {
            n_valid.max(1)
        };
        let mut host = vec![0.0f32; seq * d];
        let copy_t = n_valid.min(seq);
        host[..copy_t * d].copy_from_slice(&valid_emb[..copy_t * d]);
        if self.n_reg > 0 && copy_t < seq {
            for t in copy_t..seq {
                let r = t % self.n_reg;
                host[t * d..(t + 1) * d].copy_from_slice(&self.registers[r * d..(r + 1) * d]);
            }
        }
        let (rc, rs) = build_ltx_connector_split_rope(seq, d, 4096.0, theta);
        let d_rc = upload_f32(&rc)?;
        let d_rs = upload_f32(&rs)?;
        let d_ones = upload_f32(&vec![1.0f32; d])?;
        let d_x = upload_f32(&host)?;
        let d_n = dev_alloc(seq * d * 4)?;
        let d_q = dev_alloc(seq * d * 4)?;
        let d_k = dev_alloc(seq * d * 4)?;
        let d_v = dev_alloc(seq * d * 4)?;
        let d_a = dev_alloc(seq * d * 4)?;
        let d_g = dev_alloc(seq * self.n_head * 4)?;
        let d_ff = dev_alloc(seq * d * 4 * 4)?;
        let d_xq = dev_alloc(seq * ((d * 4) / 32) * 40 + 64)?;
        for blk in &self.blocks {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_x.ptr as *const f32, d_ones.ptr as *const f32, d_n.ptr as *mut f32, d as i32, seq as i32, eps, 0.0);
            }
            blk.attn1.q.matmul(s, d_n.ptr as *const f32, d_xq.ptr, d_q.ptr as *mut f32, seq)?;
            blk.attn1.k.matmul(s, d_n.ptr as *const f32, d_xq.ptr, d_k.ptr as *mut f32, seq)?;
            blk.attn1.v.matmul(s, d_n.ptr as *const f32, d_xq.ptr, d_v.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_q.ptr as *const f32, blk.attn1.qn.ptr as *const f32, d_q.ptr as *mut f32, d as i32, seq as i32, eps, 0.0);
                ops_ext::rad_llm_rmsnorm(s, d_k.ptr as *const f32, blk.attn1.kn.ptr as *const f32, d_k.ptr as *mut f32, d as i32, seq as i32, eps, 0.0);
                ops_ext::rad_flux_qk_norm_rope(s, d_q.ptr as *mut f32, d_k.ptr as *mut f32, std::ptr::null(), std::ptr::null(), d_rc.ptr as *const f32, d_rs.ptr as *const f32, seq as i32, self.n_head as i32, self.dh as i32, -2.0);
                ops_ext::rad_flux_bidir_attn(s, d_q.ptr as *const f32, d_k.ptr as *const f32, d_v.ptr as *const f32, d_a.ptr as *mut f32, seq as i32, self.n_head as i32, self.dh as i32);
            }
            blk.attn1.apply_gate(s, d_n.ptr as *const f32, d_a.ptr as *mut f32, d_g.ptr as *mut f32, d_xq.ptr, seq, self.n_head, self.dh)?;
            blk.attn1.o.matmul(s, d_a.ptr as *const f32, d_xq.ptr, d_n.ptr as *mut f32, seq)?;
            unsafe {
                ops::rad_vec_add(s, d_x.ptr as *const f32, d_n.ptr as *const f32, d_x.ptr as *mut f32, (seq * d) as i32);
                ops_ext::rad_llm_rmsnorm(s, d_x.ptr as *const f32, d_ones.ptr as *const f32, d_n.ptr as *mut f32, d as i32, seq as i32, eps, 0.0);
            }
            blk.ff_in.matmul(s, d_n.ptr as *const f32, d_xq.ptr, d_ff.ptr as *mut f32, seq)?;
            unsafe {
                ops_ext::rad_flux_vec_op(s, d_ff.ptr as *const f32, std::ptr::null(), d_ff.ptr as *mut f32, (seq * blk.ff_in.n_out) as i32, 1);
            }
            blk.ff_out.matmul(s, d_ff.ptr as *const f32, d_xq.ptr, d_n.ptr as *mut f32, seq)?;
            unsafe {
                ops::rad_vec_add(s, d_x.ptr as *const f32, d_n.ptr as *const f32, d_x.ptr as *mut f32, (seq * d) as i32);
            }
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, d_x.ptr as *const f32, d_ones.ptr as *const f32, d_x.ptr as *mut f32, d as i32, seq as i32, eps, 0.0);
        }
        Ok(d_x)
    }
}

struct Ltx25Block {
    v_sst: DevBuf,
    v_prompt_sst: Option<DevBuf>,
    v_attn1: LtxAttn,
    v_attn2: LtxAttn,
    v_ff_in: GpuLinear,
    v_ff_out: GpuLinear,
    a_sst: Option<DevBuf>,
    a_prompt_sst: Option<DevBuf>,
    a_attn1: Option<LtxAttn>,
    a_attn2: Option<LtxAttn>,
    a_ff_in: Option<GpuLinear>,
    a_ff_out: Option<GpuLinear>,
    a2v_attn: Option<LtxAttn>,
    v2a_attn: Option<LtxAttn>,
    v_ca_sst: Option<DevBuf>,
    a_ca_sst: Option<DevBuf>,
}

pub struct Ltx25DiT {
    pub cfg: Ltx25Config,
    patchify_proj: GpuLinear,
    keyframes_abs_pos: Option<DevBuf>,
    audio_patchify_proj: Option<GpuLinear>,
    adaln: LtxAdaSingle,
    a_adaln: Option<LtxAdaSingle>,
    prompt_adaln: Option<LtxAdaSingle>,
    a_prompt_adaln: Option<LtxAdaSingle>,
    ca_v_ss: Option<LtxAdaSingle>,
    ca_a_ss: Option<LtxAdaSingle>,
    ca_a2v_gate: Option<LtxAdaSingle>,
    ca_v2a_gate: Option<LtxAdaSingle>,
    v_connector: Option<LtxConnector1d>,
    a_connector: Option<LtxConnector1d>,
    v_cap_proj1: Option<GpuLinear>,
    v_cap_proj2: Option<GpuLinear>,
    a_cap_proj1: Option<GpuLinear>,
    a_cap_proj2: Option<GpuLinear>,
    blocks: Vec<Ltx25Block>,
    v_out_sst: DevBuf,
    v_proj_out: GpuLinear,
    a_out_sst: Option<DevBuf>,
    a_proj_out: Option<GpuLinear>,
    stream: HipStream,
    buf_xq: DevBuf,
}

fn sinusoidal_f32(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let f = (-10000.0f32.ln() * (i as f32) / (half as f32)).exp();
        let a = t * f;
        out[i] = a.cos();
        out[half + i] = a.sin();
    }
    out
}

pub fn build_ltx_connector_split_rope(seq: usize, dim: usize, base_seq: f64, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = dim / 2;
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let mut freqs = vec![0.0f64; half];
    for k in 0..half {
        freqs[k] = theta.powf((k as f64) / denom) * (std::f64::consts::PI / 2.0);
    }
    let mut cos_t = vec![1.0f32; seq * half];
    let mut sin_t = vec![0.0f32; seq * half];
    for t in 0..seq {
        let g = (t as f64) / base_seq;
        let s = g * 2.0 - 1.0;
        let base = t * half;
        for k in 0..half {
            let a = (s * (freqs[k] as f32 as f64)) as f32;
            cos_t[base + k] = a.cos();
            sin_t[base + k] = a.sin();
        }
    }
    (cos_t, sin_t)
}

pub fn build_ltx25_video_split_rope(
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    dim: usize,
    fps: f64,
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let expected = dim / 2;
    let steps = dim / 6;
    let pad = expected - steps * 3;
    let denom = (steps.saturating_sub(1)).max(1) as f64;
    let mut freqs = vec![0.0f32; steps];
    for k in 0..steps {
        freqs[k] = (theta.powf((k as f64) / denom) * (std::f64::consts::PI / 2.0)) as f32;
    }
    let n = f_lat * h_lat * w_lat;
    let mut cos_t = vec![1.0f32; n * expected];
    let mut sin_t = vec![0.0f32; n * expected];
    let mut idx = 0usize;
    for ft in 0..f_lat {
        let t0 = ((ft as f64) * 8.0 + 1.0 - 8.0).max(0.0) / fps;
        let t1 = (((ft + 1) as f64) * 8.0 + 1.0 - 8.0).max(0.0) / fps;
        let gt = (((t0 + t1) * 0.5 / 20.0) * 2.0 - 1.0) as f32;
        for py in 0..h_lat {
            let gh = ((((py as f64) + 0.5) * 32.0 / 2048.0) * 2.0 - 1.0) as f32;
            for px in 0..w_lat {
                let gw = ((((px as f64) + 0.5) * 32.0 / 2048.0) * 2.0 - 1.0) as f32;
                let base = idx * expected + pad;
                for k in 0..steps {
                    let fk = freqs[k];
                    let at = gt * fk;
                    let ah = gh * fk;
                    let aw = gw * fk;
                    cos_t[base + k * 3] = at.cos();
                    sin_t[base + k * 3] = at.sin();
                    cos_t[base + k * 3 + 1] = ah.cos();
                    sin_t[base + k * 3 + 1] = ah.sin();
                    cos_t[base + k * 3 + 2] = aw.cos();
                    sin_t[base + k * 3 + 2] = aw.sin();
                }
                idx += 1;
            }
        }
    }
    (cos_t, sin_t)
}

pub fn build_ltx25_video_ca_split_rope(
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    dim: usize,
    fps: f64,
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = dim / 2;
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let mut freqs = vec![0.0f32; half];
    for k in 0..half {
        freqs[k] = (theta.powf((k as f64) / denom) * (std::f64::consts::PI / 2.0)) as f32;
    }
    let n = f_lat * h_lat * w_lat;
    let mut cos_t = vec![1.0f32; n * half];
    let mut sin_t = vec![0.0f32; n * half];
    let hw = h_lat * w_lat;
    for ft in 0..f_lat {
        let t0 = ((ft as f64) * 8.0 + 1.0 - 8.0).max(0.0) / fps;
        let t1 = (((ft + 1) as f64) * 8.0 + 1.0 - 8.0).max(0.0) / fps;
        let gt = (((t0 + t1) * 0.5 / 20.0) * 2.0 - 1.0) as f32;
        let mut fc = vec![0.0f32; half];
        let mut fs = vec![0.0f32; half];
        for k in 0..half {
            let a = gt * freqs[k];
            fc[k] = a.cos();
            fs[k] = a.sin();
        }
        for sp in 0..hw {
            let base = (ft * hw + sp) * half;
            cos_t[base..base + half].copy_from_slice(&fc);
            sin_t[base..base + half].copy_from_slice(&fs);
        }
    }
    (cos_t, sin_t)
}

pub fn build_ltx25_audio_split_rope(a_len: usize, dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = dim / 2;
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let mut freqs = vec![0.0f32; half];
    for k in 0..half {
        freqs[k] = (theta.powf((k as f64) / denom) * (std::f64::consts::PI / 2.0)) as f32;
    }
    let mut cos_t = vec![1.0f32; a_len * half];
    let mut sin_t = vec![0.0f32; a_len * half];
    for t in 0..a_len {
        let t0 = ((t as f64) * 4.0 + 1.0 - 4.0).max(0.0) * 160.0 / 16000.0;
        let t1 = (((t + 1) as f64) * 4.0 + 1.0 - 4.0).max(0.0) * 160.0 / 16000.0;
        let gt = (((t0 + t1) * 0.5 / 20.0) * 2.0 - 1.0) as f32;
        let base = t * half;
        for k in 0..half {
            let a = gt * freqs[k];
            cos_t[base + k] = a.cos();
            sin_t[base + k] = a.sin();
        }
    }
    (cos_t, sin_t)
}

impl Ltx25DiT {
    pub fn load(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let mut cfg = Ltx25Config::default();
        let pfx = if src.has_tensor("model.diffusion_model.patchify_proj.weight") {
            "model.diffusion_model."
        } else if src.has_tensor("diffusion_model.patchify_proj.weight") {
            "diffusion_model."
        } else {
            ""
        };
        if let Ok(sh) = src.tensor_shape(&format!("{pfx}patchify_proj.weight")) {
            cfg.v_dim = sh[0];
            cfg.v_in_ch = sh[1];
            cfg.v_heads = (cfg.v_dim / 128).max(1);
            cfg.v_head_dim = cfg.v_dim / cfg.v_heads;
        }
        if let Ok(sh) = src.tensor_shape(&format!("{pfx}audio_patchify_proj.weight")) {
            cfg.a_dim = sh[0];
            cfg.a_in_ch = sh[1];
            cfg.a_heads = (cfg.a_dim / 64).max(1);
            cfg.a_head_dim = cfg.a_dim / cfg.a_heads;
        }
        let mut nl = 0usize;
        while src.has_tensor(&format!("{pfx}transformer_blocks.{nl}.attn1.to_q.weight")) {
            nl += 1;
        }
        cfg.num_layers = nl.max(1);
        if let Ok(sh) = src.tensor_shape(&format!("{pfx}transformer_blocks.0.scale_shift_table")) {
            cfg.has_cross_adaln = sh[0] >= 9;
        }
        cfg.has_av_ca_adaln = src.has_tensor(&format!("{pfx}transformer_blocks.0.scale_shift_table_a2v_ca_video"));
        let p_low = path.to_string_lossy().to_ascii_lowercase();
        cfg.is_distilled = p_low.contains("distill") || p_low.contains("turbo") || p_low.contains("fast");
        if !cfg.is_distilled {
            cfg.default_steps = 30;
            cfg.default_guidance = 3.0;
        }
        let pb = format!("{pfx}patchify_proj.bias");
        let patchify_proj = src.load_linear_gpu(
            &format!("{pfx}patchify_proj.weight"),
            if src.has_tensor(&pb) { Some(pb.as_str()) } else { None },
            LinearFormat::F32,
        )?;
        let kf_name = format!("{pfx}keyframes_abs_pos_embedding");
        let keyframes_abs_pos = if src.has_tensor(&kf_name) {
            Some(src.load_f32_dev(&kf_name)?)
        } else {
            None
        };
        let apb = format!("{pfx}audio_patchify_proj.bias");
        let audio_patchify_proj = if src.has_tensor(&format!("{pfx}audio_patchify_proj.weight")) {
            Some(src.load_linear_gpu(
                &format!("{pfx}audio_patchify_proj.weight"),
                if src.has_tensor(&apb) { Some(apb.as_str()) } else { None },
                LinearFormat::F32,
            )?)
        } else {
            None
        };
        let adaln = LtxAdaSingle::load(&src, &format!("{pfx}adaln_single"))?;
        let a_adaln = LtxAdaSingle::try_load(&src, &format!("{pfx}audio_adaln_single"))?;
        let prompt_adaln = LtxAdaSingle::try_load(&src, &format!("{pfx}prompt_adaln_single"))?;
        let a_prompt_adaln = LtxAdaSingle::try_load(&src, &format!("{pfx}audio_prompt_adaln_single"))?;
        let ca_v_ss = LtxAdaSingle::try_load(&src, &format!("{pfx}av_ca_video_scale_shift_adaln_single"))?;
        let ca_a_ss = LtxAdaSingle::try_load(&src, &format!("{pfx}av_ca_audio_scale_shift_adaln_single"))?;
        let ca_a2v_gate = LtxAdaSingle::try_load(&src, &format!("{pfx}av_ca_a2v_gate_adaln_single"))?;
        let ca_v2a_gate = LtxAdaSingle::try_load(&src, &format!("{pfx}av_ca_v2a_gate_adaln_single"))?;
        let v_connector = LtxConnector1d::try_load(&src, &format!("{pfx}video_embeddings_connector"), fmt)?;
        let a_connector = LtxConnector1d::try_load(&src, &format!("{pfx}audio_embeddings_connector"), fmt)?;

        let (v_cap_proj1, v_cap_proj2) = if src.has_tensor(&format!("{pfx}caption_projection.linear_1.weight")) {
            (
                Some(src.load_linear_gpu(&format!("{pfx}caption_projection.linear_1.weight"), Some(&format!("{pfx}caption_projection.linear_1.bias")), fmt)?),
                Some(src.load_linear_gpu(&format!("{pfx}caption_projection.linear_2.weight"), Some(&format!("{pfx}caption_projection.linear_2.bias")), fmt)?),
            )
        } else {
            (None, None)
        };
        let (a_cap_proj1, a_cap_proj2) = if src.has_tensor(&format!("{pfx}audio_caption_projection.linear_1.weight")) {
            (
                Some(src.load_linear_gpu(&format!("{pfx}audio_caption_projection.linear_1.weight"), Some(&format!("{pfx}audio_caption_projection.linear_1.bias")), fmt)?),
                Some(src.load_linear_gpu(&format!("{pfx}audio_caption_projection.linear_2.weight"), Some(&format!("{pfx}audio_caption_projection.linear_2.bias")), fmt)?),
            )
        } else {
            (None, None)
        };
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let bp = format!("{pfx}transformer_blocks.{i}");
            let has_a = src.has_tensor(&format!("{bp}.audio_attn1.to_q.weight"));
            let vb0 = format!("{bp}.ff.net.0.proj.bias");
            let vb2 = format!("{bp}.ff.net.2.bias");
            let ab0 = format!("{bp}.audio_ff.net.0.proj.bias");
            let ab2 = format!("{bp}.audio_ff.net.2.bias");
            let vps = format!("{bp}.prompt_scale_shift_table");
            let aps = format!("{bp}.audio_prompt_scale_shift_table");
            let vcs = format!("{bp}.scale_shift_table_a2v_ca_video");
            let acs = format!("{bp}.scale_shift_table_a2v_ca_audio");
            blocks.push(Ltx25Block {
                v_sst: src.load_f32_dev(&format!("{bp}.scale_shift_table"))?,
                v_prompt_sst: if src.has_tensor(&vps) { Some(src.load_f32_dev(&vps)?) } else { None },
                v_attn1: LtxAttn::load(&src, &format!("{bp}.attn1"), fmt)?,
                v_attn2: LtxAttn::load(&src, &format!("{bp}.attn2"), fmt)?,
                v_ff_in: src.load_linear_gpu(&format!("{bp}.ff.net.0.proj.weight"), if src.has_tensor(&vb0) { Some(&vb0) } else { None }, fmt)?,
                v_ff_out: src.load_linear_gpu(&format!("{bp}.ff.net.2.weight"), if src.has_tensor(&vb2) { Some(&vb2) } else { None }, fmt)?,
                a_sst: if has_a { Some(src.load_f32_dev(&format!("{bp}.audio_scale_shift_table"))?) } else { None },
                a_prompt_sst: if src.has_tensor(&aps) { Some(src.load_f32_dev(&aps)?) } else { None },
                a_attn1: if has_a { Some(LtxAttn::load(&src, &format!("{bp}.audio_attn1"), fmt)?) } else { None },
                a_attn2: if has_a { Some(LtxAttn::load(&src, &format!("{bp}.audio_attn2"), fmt)?) } else { None },
                a_ff_in: if has_a {
                    Some(src.load_linear_gpu(&format!("{bp}.audio_ff.net.0.proj.weight"), if src.has_tensor(&ab0) { Some(&ab0) } else { None }, fmt)?)
                } else {
                    None
                },
                a_ff_out: if has_a {
                    Some(src.load_linear_gpu(&format!("{bp}.audio_ff.net.2.weight"), if src.has_tensor(&ab2) { Some(&ab2) } else { None }, fmt)?)
                } else {
                    None
                },
                a2v_attn: if src.has_tensor(&format!("{bp}.audio_to_video_attn.to_q.weight")) {
                    Some(LtxAttn::load(&src, &format!("{bp}.audio_to_video_attn"), fmt)?)
                } else {
                    None
                },
                v2a_attn: if src.has_tensor(&format!("{bp}.video_to_audio_attn.to_q.weight")) {
                    Some(LtxAttn::load(&src, &format!("{bp}.video_to_audio_attn"), fmt)?)
                } else {
                    None
                },
                v_ca_sst: if src.has_tensor(&vcs) { Some(src.load_f32_dev(&vcs)?) } else { None },
                a_ca_sst: if src.has_tensor(&acs) { Some(src.load_f32_dev(&acs)?) } else { None },
            });
        }
        let v_out_sst = src.load_f32_dev(&format!("{pfx}scale_shift_table"))?;
        let v_proj_out = src.load_linear_gpu(&format!("{pfx}proj_out.weight"), Some(&format!("{pfx}proj_out.bias")), LinearFormat::F32)?;
        let a_out_sst = if src.has_tensor(&format!("{pfx}audio_scale_shift_table")) {
            Some(src.load_f32_dev(&format!("{pfx}audio_scale_shift_table"))?)
        } else {
            None
        };
        let a_proj_out = if src.has_tensor(&format!("{pfx}audio_proj_out.weight")) {
            Some(src.load_linear_gpu(&format!("{pfx}audio_proj_out.weight"), Some(&format!("{pfx}audio_proj_out.bias")), LinearFormat::F32)?)
        } else {
            None
        };
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }
        Ok(Self {
            cfg,
            patchify_proj,
            keyframes_abs_pos,
            audio_patchify_proj,
            adaln,
            a_adaln,
            prompt_adaln,
            a_prompt_adaln,
            ca_v_ss,
            ca_a_ss,
            ca_a2v_gate,
            ca_v2a_gate,
            v_connector,
            a_connector,
            v_cap_proj1,
            v_cap_proj2,
            a_cap_proj1,
            a_cap_proj2,
            blocks,
            v_out_sst,
            v_proj_out,
            a_out_sst,
            a_proj_out,
            stream,
            buf_xq: dev_alloc(1024 * 1024)?,
        })
    }

    pub fn has_audio(&self) -> bool {
        self.audio_patchify_proj.is_some() && self.a_proj_out.is_some()
    }

    pub fn denoise_av(
        &mut self,
        v_init: &[f32],
        a_init: Option<&[f32]>,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        a_len: usize,
        v_txt_emb: &[f32],
        a_txt_emb: Option<&[f32]>,
        txt_valid_len: usize,
        fps: f32,
        sigmas: &[f32],
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let s = self.stream;
        let v_seq = f_lat * h_lat * w_lat;
        let v_dim = self.cfg.v_dim;
        let a_dim = self.cfg.a_dim;
        let v_nh = self.cfg.v_heads;
        let v_dh = self.cfg.v_head_dim;
        let a_nh = self.cfg.a_heads;
        let a_dh = self.cfg.a_head_dim;
        let eps = self.cfg.eps;
        let v_nmod = self.adaln.out_dim / v_dim;
        let a_nmod = self.a_adaln.as_ref().map(|x| x.out_dim / a_dim).unwrap_or(6);

        let (d_vtxt, txt_len) = if let Some(ref vc) = self.v_connector {
            let tlen = 1024usize.max(((txt_valid_len + 127) / 128) * 128);
            (vc.forward(s, v_txt_emb, txt_valid_len, tlen, self.cfg.rope_theta, eps)?, tlen)
        } else if let (Some(ref p1), Some(ref p2)) = (&self.v_cap_proj1, &self.v_cap_proj2) {
            let d_raw = upload_f32(v_txt_emb)?;
            let tmp = dev_alloc(txt_valid_len * v_dim * 4)?;
            let out = dev_alloc(txt_valid_len * v_dim * 4)?;
            let xq_t = dev_alloc(txt_valid_len * (v_dim.max(self.cfg.caption_dim) / 32) * 40 + 64)?;
            p1.matmul(s, d_raw.ptr as *const f32, xq_t.ptr, tmp.ptr as *mut f32, txt_valid_len)?;
            unsafe { ops_ext::rad_flux_vec_op(s, tmp.ptr as *const f32, std::ptr::null(), tmp.ptr as *mut f32, (txt_valid_len * v_dim) as i32, 1); }
            p2.matmul(s, tmp.ptr as *const f32, xq_t.ptr, out.ptr as *mut f32, txt_valid_len)?;
            (out, txt_valid_len)
        } else {
            (upload_f32(v_txt_emb)?, txt_valid_len)
        };

        let d_atxt = if let (Some(ref ac), Some(ae)) = (&self.a_connector, a_txt_emb) {
            Some(ac.forward(s, ae, txt_valid_len, txt_len, self.cfg.rope_theta, eps)?)
        } else if let (Some(ref p1), Some(ref p2)) = (&self.a_cap_proj1, &self.a_cap_proj2) {
            let d_raw = upload_f32(a_txt_emb.unwrap_or(v_txt_emb))?;
            let tmp = dev_alloc(txt_valid_len * a_dim * 4)?;
            let out = dev_alloc(txt_valid_len * a_dim * 4)?;
            let xq_t = dev_alloc(txt_valid_len * (a_dim.max(self.cfg.caption_dim) / 32) * 40 + 64)?;
            p1.matmul(s, d_raw.ptr as *const f32, xq_t.ptr, tmp.ptr as *mut f32, txt_valid_len)?;
            unsafe { ops_ext::rad_flux_vec_op(s, tmp.ptr as *const f32, std::ptr::null(), tmp.ptr as *mut f32, (txt_valid_len * a_dim) as i32, 1); }
            p2.matmul(s, tmp.ptr as *const f32, xq_t.ptr, out.ptr as *mut f32, txt_valid_len)?;
            Some(out)
        } else {
            a_txt_emb.map(upload_f32).transpose()?
        };

        let max_seq = v_seq.max(a_len).max(txt_len);
        let max_ff = (v_dim * 4).max(a_dim * 4);
        self.buf_xq = dev_alloc(max_seq * (max_ff / 32) * 40 + 64)?;

        let (vc, vs) = build_ltx25_video_split_rope(f_lat, h_lat, w_lat, v_dim, fps as f64, self.cfg.rope_theta);
        let d_vc = upload_f32(&vc)?;
        let d_vs = upload_f32(&vs)?;
        let run_audio = a_init.is_some() && self.has_audio() && a_len > 0;
        let (d_ac, d_as, d_vc_ca, d_vs_ca) = if run_audio {
            let (ac, as_) = build_ltx25_audio_split_rope(a_len, a_dim, self.cfg.rope_theta);
            let (vcc, vcs) = build_ltx25_video_ca_split_rope(f_lat, h_lat, w_lat, a_dim, fps as f64, self.cfg.rope_theta);
            (Some(upload_f32(&ac)?), Some(upload_f32(&as_)?), Some(upload_f32(&vcc)?), Some(upload_f32(&vcs)?))
        } else {
            (None, None, None, None)
        };

        let d_vones = upload_f32(&vec![1.0f32; v_dim])?;
        let d_aones = upload_f32(&vec![1.0f32; a_dim])?;
        let mut v_lat = v_init.to_vec();
        let mut a_lat = a_init.map(|x| x.to_vec());
        let mut d_v_in = dev_alloc(v_lat.len() * 4)?;
        let d_vx = dev_alloc(v_seq * v_dim * 4)?;
        let d_vn = dev_alloc(v_seq * v_dim * 4)?;
        let d_vn2 = dev_alloc(v_seq * v_dim * 4)?;
        let d_vq = dev_alloc(v_seq * v_dim * 4)?;
        let d_vk = dev_alloc(max_seq * v_dim * 4)?;
        let d_vv = dev_alloc(max_seq * v_dim * 4)?;
        let d_va = dev_alloc(v_seq * v_dim * 4)?;
        let d_vgate = dev_alloc(v_seq * v_nh * 4)?;
        let d_vff = dev_alloc(v_seq * v_dim * 4 * 4)?;
        let d_vout = dev_alloc(v_lat.len() * 4)?;
        let d_vtxt_m = dev_alloc(txt_len * v_dim * 4)?;
        let d_th = dev_alloc(v_dim * 4)?;
        let d_vtemb = dev_alloc(v_dim * 4)?;
        let d_vtmod = dev_alloc(v_nmod * v_dim * 4)?;
        let d_vbmod = dev_alloc(v_nmod * v_dim * 4)?;
        let d_vpmod = dev_alloc(2 * v_dim * 4)?;
        let d_vpbmod = dev_alloc(2 * v_dim * 4)?;
        let d_vhmod = dev_alloc(2 * v_dim * 4)?;
        let d_vca_ss = dev_alloc(4 * v_dim * 4)?;
        let d_vca_g = dev_alloc(v_dim * 4)?;
        let d_vca_bss = dev_alloc(4 * v_dim * 4)?;
        let d_vca_bg = dev_alloc(v_dim * 4)?;
        let d_vca_pair = dev_alloc(2 * v_dim * 4)?;

        let (mut d_a_in, d_ax, d_an, d_an2, d_aq, d_ak, d_av, d_aa, d_agate, d_aff, d_aout, d_atxt_m, d_atemb, d_atmod, d_abmod, d_apmod, d_apbmod, d_ahmod, d_aca_ss, d_aca_g, d_aca_bss, d_aca_bg, d_aca_pair) = if run_audio {
            (
                Some(dev_alloc(a_len * self.cfg.a_in_ch * 4)?),
                Some(dev_alloc(a_len * a_dim * 4)?),
                Some(dev_alloc(a_len * a_dim * 4)?),
                Some(dev_alloc(a_len * a_dim * 4)?),
                Some(dev_alloc(a_len * a_dim * 4)?),
                Some(dev_alloc(max_seq * a_dim * 4)?),
                Some(dev_alloc(max_seq * a_dim * 4)?),
                Some(dev_alloc(a_len * a_dim * 4)?),
                Some(dev_alloc(a_len * a_nh * 4)?),
                Some(dev_alloc(a_len * a_dim * 4 * 4)?),
                Some(dev_alloc(a_len * self.cfg.a_in_ch * 4)?),
                Some(dev_alloc(txt_len * a_dim * 4)?),
                Some(dev_alloc(a_dim * 4)?),
                Some(dev_alloc(a_nmod * a_dim * 4)?),
                Some(dev_alloc(a_nmod * a_dim * 4)?),
                Some(dev_alloc(2 * a_dim * 4)?),
                Some(dev_alloc(2 * a_dim * 4)?),
                Some(dev_alloc(2 * a_dim * 4)?),
                Some(dev_alloc(4 * a_dim * 4)?),
                Some(dev_alloc(a_dim * 4)?),
                Some(dev_alloc(4 * a_dim * 4)?),
                Some(dev_alloc(a_dim * 4)?),
                Some(dev_alloc(2 * a_dim * 4)?),
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None)
        };

        let mut d_tsin_m = dev_alloc(256 * 4)?;
        let mut v_pred_h = vec![0.0f32; v_lat.len()];
        let mut a_pred_h = vec![0.0f32; a_len * self.cfg.a_in_ch];
        let steps = sigmas.len().saturating_sub(1);
        for st in 0..steps {
            let sig = sigmas[st];
            let dt = sigmas[st + 1] - sig;
            let tsin = sinusoidal_f32(sig * 1000.0, 256);
            dev_copy_from(&mut d_tsin_m, unsafe { std::slice::from_raw_parts(tsin.as_ptr() as *const u8, tsin.len() * 4) }, Some(s))?;
            self.adaln.forward(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, d_vtemb.ptr as *mut f32, d_vtmod.ptr as *mut f32)?;
            if let Some(ref pa) = self.prompt_adaln {
                pa.forward(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, d_vca_bg.ptr as *mut f32, d_vpmod.ptr as *mut f32)?;
            }
            if let Some(ref cv) = self.ca_v_ss {
                cv.forward(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, d_vca_bg.ptr as *mut f32, d_vca_ss.ptr as *mut f32)?;
            }
            if let Some(ref cg) = self.ca_a2v_gate {
                cg.forward(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, d_vca_bg.ptr as *mut f32, d_vca_g.ptr as *mut f32)?;
            }

            dev_copy_from(&mut d_v_in, unsafe { std::slice::from_raw_parts(v_lat.as_ptr() as *const u8, v_lat.len() * 4) }, Some(s))?;
            self.patchify_proj.matmul(s, d_v_in.ptr as *const f32, self.buf_xq.ptr, d_vx.ptr as *mut f32, v_seq)?;
            if let Some(ref kf) = self.keyframes_abs_pos {
                let hw0 = h_lat * w_lat;
                unsafe {
                    ops_ext::rad_llm_add_bias(s, d_vx.ptr as *mut f32, kf.ptr as *const f32, v_dim as i32, hw0 as i32);
                }
            }

            if run_audio {
                if let (Some(ref al), Some(ref mut d_ai), Some(ref ap), Some(ref d_axb), Some(ref aa), Some(ref ate), Some(ref atm)) = (
                    &a_lat, &mut d_a_in, &self.audio_patchify_proj, &d_ax, &self.a_adaln, &d_atemb, &d_atmod,
                ) {
                    aa.forward(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, ate.ptr as *mut f32, atm.ptr as *mut f32)?;
                    if let (Some(ref apa), Some(ref apm), Some(ref abg)) = (&self.a_prompt_adaln, &d_apmod, &d_aca_bg) {
                        apa.forward(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, abg.ptr as *mut f32, apm.ptr as *mut f32)?;
                    }
                    if let (Some(ref ca), Some(ref acs), Some(ref abg)) = (&self.ca_a_ss, &d_aca_ss, &d_aca_bg) {
                        ca.forward(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, abg.ptr as *mut f32, acs.ptr as *mut f32)?;
                    }
                    if let (Some(ref cg), Some(ref acg), Some(ref abg)) = (&self.ca_v2a_gate, &d_aca_g, &d_aca_bg) {
                        cg.forward(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, abg.ptr as *mut f32, acg.ptr as *mut f32)?;
                    }
                    dev_copy_from(d_ai, unsafe { std::slice::from_raw_parts(al.as_ptr() as *const u8, al.len() * 4) }, Some(s))?;
                    ap.matmul(s, d_ai.ptr as *const f32, self.buf_xq.ptr, d_axb.ptr as *mut f32, a_len)?;
                }
            }

            let vx = d_vx.ptr as *mut f32;
            let vn = d_vn.ptr as *mut f32;
            let vn2 = d_vn2.ptr as *mut f32;
            let vq = d_vq.ptr as *mut f32;
            let vk = d_vk.ptr as *mut f32;
            let vv = d_vv.ptr as *mut f32;
            let va = d_va.ptr as *mut f32;
            let vff = d_vff.ptr as *mut f32;
            let vb = d_vbmod.ptr as *mut f32;
            let vpb = d_vpbmod.ptr as *mut f32;

            for blk in &self.blocks {
                unsafe {
                    ops::rad_vec_add(s, d_vtmod.ptr as *const f32, blk.v_sst.ptr as *const f32, vb, (v_nmod * v_dim) as i32);
                    ops_ext::rad_llm_rmsnorm(s, vx, d_vones.ptr as *const f32, vn, v_dim as i32, v_seq as i32, eps, 0.0);
                    ops_ext::rad_flux_adaln_mod(s, vn, vb, vn, v_dim as i32, v_seq as i32, eps, 3);
                    ops::rad_quantize_q8_1(s, vn, self.buf_xq.ptr, v_dim as i32, v_seq as i32);
                    blk.v_attn1.q.matmul_prequant(s, self.buf_xq.ptr, vn, vq, v_seq)?;
                    blk.v_attn1.k.matmul_prequant(s, self.buf_xq.ptr, vn, vk, v_seq)?;
                    blk.v_attn1.v.matmul_prequant(s, self.buf_xq.ptr, vn, vv, v_seq)?;
                    ops_ext::rad_llm_rmsnorm(s, vq, blk.v_attn1.qn.ptr as *const f32, vq, v_dim as i32, v_seq as i32, eps, 0.0);
                    ops_ext::rad_llm_rmsnorm(s, vk, blk.v_attn1.kn.ptr as *const f32, vk, v_dim as i32, v_seq as i32, eps, 0.0);
                    ops_ext::rad_flux_qk_norm_rope(s, vq, vk, std::ptr::null(), std::ptr::null(), d_vc.ptr as *const f32, d_vs.ptr as *const f32, v_seq as i32, v_nh as i32, v_dh as i32, -2.0);
                    ops_ext::rad_flux_bidir_attn(s, vq, vk, vv, va, v_seq as i32, v_nh as i32, v_dh as i32);
                    blk.v_attn1.apply_gate(s, vn, va, d_vgate.ptr as *mut f32, self.buf_xq.ptr, v_seq, v_nh, v_dh)?;
                    blk.v_attn1.o.matmul(s, va, self.buf_xq.ptr, vn, v_seq)?;
                    ops_ext::rad_flux_gated_res_add(s, vx, vn, std::ptr::null(), vb.add(2 * v_dim), v_dim as i32, v_seq as i32);

                    if run_audio {
                        if let (Some(ref a_sst), Some(ref a1), Some(ref dax), Some(ref dan), Some(ref daq), Some(ref dak), Some(ref dav), Some(ref daa), Some(ref dag), Some(ref datm), Some(ref dabm), Some(ref ac), Some(ref as_)) = (
                            &blk.a_sst, &blk.a_attn1, &d_ax, &d_an, &d_aq, &d_ak, &d_av, &d_aa, &d_agate, &d_atmod, &d_abmod, &d_ac, &d_as,
                        ) {
                            let ax = dax.ptr as *mut f32;
                            let an = dan.ptr as *mut f32;
                            let aq = daq.ptr as *mut f32;
                            let ak = dak.ptr as *mut f32;
                            let av = dav.ptr as *mut f32;
                            let aa = daa.ptr as *mut f32;
                            let ab = dabm.ptr as *mut f32;
                            ops::rad_vec_add(s, datm.ptr as *const f32, a_sst.ptr as *const f32, ab, (a_nmod * a_dim) as i32);
                            ops_ext::rad_llm_rmsnorm(s, ax, d_aones.ptr as *const f32, an, a_dim as i32, a_len as i32, eps, 0.0);
                            ops_ext::rad_flux_adaln_mod(s, an, ab, an, a_dim as i32, a_len as i32, eps, 3);
                            ops::rad_quantize_q8_1(s, an, self.buf_xq.ptr, a_dim as i32, a_len as i32);
                            a1.q.matmul_prequant(s, self.buf_xq.ptr, an, aq, a_len)?;
                            a1.k.matmul_prequant(s, self.buf_xq.ptr, an, ak, a_len)?;
                            a1.v.matmul_prequant(s, self.buf_xq.ptr, an, av, a_len)?;
                            ops_ext::rad_llm_rmsnorm(s, aq, a1.qn.ptr as *const f32, aq, a_dim as i32, a_len as i32, eps, 0.0);
                            ops_ext::rad_llm_rmsnorm(s, ak, a1.kn.ptr as *const f32, ak, a_dim as i32, a_len as i32, eps, 0.0);
                            ops_ext::rad_flux_qk_norm_rope(s, aq, ak, std::ptr::null(), std::ptr::null(), ac.ptr as *const f32, as_.ptr as *const f32, a_len as i32, a_nh as i32, a_dh as i32, -2.0);
                            ops_ext::rad_flux_bidir_attn(s, aq, ak, av, aa, a_len as i32, a_nh as i32, a_dh as i32);
                            a1.apply_gate(s, an, aa, dag.ptr as *mut f32, self.buf_xq.ptr, a_len, a_nh, a_dh)?;
                            a1.o.matmul(s, aa, self.buf_xq.ptr, an, a_len)?;
                            ops_ext::rad_flux_gated_res_add(s, ax, an, std::ptr::null(), ab.add(2 * a_dim), a_dim as i32, a_len as i32);
                        }
                    }

                    ops_ext::rad_llm_rmsnorm(s, vx, d_vones.ptr as *const f32, vn, v_dim as i32, v_seq as i32, eps, 0.0);
                    if self.cfg.has_cross_adaln {
                        ops_ext::rad_flux_adaln_mod(s, vn, vb.add(6 * v_dim), vn, v_dim as i32, v_seq as i32, eps, 3);
                    }
                    let vtxt_src = if let Some(ref vps) = blk.v_prompt_sst {
                        if self.prompt_adaln.is_some() {
                            ops::rad_vec_add(s, d_vpmod.ptr as *const f32, vps.ptr as *const f32, vpb, (2 * v_dim) as i32);
                            ops_ext::rad_flux_adaln_mod(s, d_vtxt.ptr as *const f32, vpb, d_vtxt_m.ptr as *mut f32, v_dim as i32, txt_len as i32, eps, 3);
                        } else {
                            ops_ext::rad_flux_adaln_mod(s, d_vtxt.ptr as *const f32, vps.ptr as *const f32, d_vtxt_m.ptr as *mut f32, v_dim as i32, txt_len as i32, eps, 3);
                        }
                        d_vtxt_m.ptr as *const f32
                    } else {
                        d_vtxt.ptr as *const f32
                    };
                    blk.v_attn2.q.matmul(s, vn, self.buf_xq.ptr, vq, v_seq)?;
                    blk.v_attn2.k.matmul(s, vtxt_src, self.buf_xq.ptr, vk, txt_len)?;
                    blk.v_attn2.v.matmul(s, vtxt_src, self.buf_xq.ptr, vv, txt_len)?;
                    ops_ext::rad_llm_rmsnorm(s, vq, blk.v_attn2.qn.ptr as *const f32, vq, v_dim as i32, v_seq as i32, eps, 0.0);
                    ops_ext::rad_llm_rmsnorm(s, vk, blk.v_attn2.kn.ptr as *const f32, vk, v_dim as i32, txt_len as i32, eps, 0.0);
                    ops_ext::rad_flux_cross_attn(s, vq, vk, vv, va, v_seq as i32, txt_len as i32, v_nh as i32, v_dh as i32, 0);
                    blk.v_attn2.apply_gate(s, vn, va, d_vgate.ptr as *mut f32, self.buf_xq.ptr, v_seq, v_nh, v_dh)?;
                    blk.v_attn2.o.matmul(s, va, self.buf_xq.ptr, vn, v_seq)?;
                    if self.cfg.has_cross_adaln {
                        ops_ext::rad_flux_gated_res_add(s, vx, vn, std::ptr::null(), vb.add(8 * v_dim), v_dim as i32, v_seq as i32);
                    } else {
                        ops::rad_vec_add(s, vx, vn, vx, (v_seq * v_dim) as i32);
                    }

                    if run_audio {
                        if let (
                            Some(ref a2), Some(ref atx), Some(ref dax), Some(ref dan), Some(ref dan2),
                            Some(ref daq), Some(ref dak), Some(ref dav), Some(ref daa), Some(ref dag),
                            Some(ref dabm), Some(ref dapm), Some(ref dapbm), Some(ref datxm),
                        ) = (
                            &blk.a_attn2, &d_atxt, &d_ax, &d_an, &d_an2,
                            &d_aq, &d_ak, &d_av, &d_aa, &d_agate,
                            &d_abmod, &d_apmod, &d_apbmod, &d_atxt_m,
                        ) {
                            let ax = dax.ptr as *mut f32;
                            let an = dan.ptr as *mut f32;
                            let an2 = dan2.ptr as *mut f32;
                            let aq = daq.ptr as *mut f32;
                            let ak = dak.ptr as *mut f32;
                            let av = dav.ptr as *mut f32;
                            let aa = daa.ptr as *mut f32;
                            let ab = dabm.ptr as *mut f32;
                            ops_ext::rad_llm_rmsnorm(s, ax, d_aones.ptr as *const f32, an, a_dim as i32, a_len as i32, eps, 0.0);
                            if self.cfg.has_cross_adaln {
                                ops_ext::rad_flux_adaln_mod(s, an, ab.add(6 * a_dim), an, a_dim as i32, a_len as i32, eps, 3);
                            }
                            let atxt_src = if let Some(ref aps) = blk.a_prompt_sst {
                                if self.a_prompt_adaln.is_some() {
                                    ops::rad_vec_add(s, dapm.ptr as *const f32, aps.ptr as *const f32, dapbm.ptr as *mut f32, (2 * a_dim) as i32);
                                    ops_ext::rad_flux_adaln_mod(s, atx.ptr as *const f32, dapbm.ptr as *const f32, datxm.ptr as *mut f32, a_dim as i32, txt_len as i32, eps, 3);
                                } else {
                                    ops_ext::rad_flux_adaln_mod(s, atx.ptr as *const f32, aps.ptr as *const f32, datxm.ptr as *mut f32, a_dim as i32, txt_len as i32, eps, 3);
                                }
                                datxm.ptr as *const f32
                            } else {
                                atx.ptr as *const f32
                            };
                            a2.q.matmul(s, an, self.buf_xq.ptr, aq, a_len)?;
                            a2.k.matmul(s, atxt_src, self.buf_xq.ptr, ak, txt_len)?;
                            a2.v.matmul(s, atxt_src, self.buf_xq.ptr, av, txt_len)?;
                            ops_ext::rad_llm_rmsnorm(s, aq, a2.qn.ptr as *const f32, aq, a_dim as i32, a_len as i32, eps, 0.0);
                            ops_ext::rad_llm_rmsnorm(s, ak, a2.kn.ptr as *const f32, ak, a_dim as i32, txt_len as i32, eps, 0.0);
                            ops_ext::rad_flux_cross_attn(s, aq, ak, av, aa, a_len as i32, txt_len as i32, a_nh as i32, a_dh as i32, 0);
                            a2.apply_gate(s, an, aa, dag.ptr as *mut f32, self.buf_xq.ptr, a_len, a_nh, a_dh)?;
                            a2.o.matmul(s, aa, self.buf_xq.ptr, an, a_len)?;
                            if self.cfg.has_cross_adaln {
                                ops_ext::rad_flux_gated_res_add(s, ax, an, std::ptr::null(), ab.add(8 * a_dim), a_dim as i32, a_len as i32);
                            } else {
                                ops::rad_vec_add(s, ax, an, ax, (a_len * a_dim) as i32);
                            }

                            if blk.a2v_attn.is_some() || blk.v2a_attn.is_some() {
                                ops_ext::rad_llm_rmsnorm(s, vx, d_vones.ptr as *const f32, vn2, v_dim as i32, v_seq as i32, eps, 0.0);
                                ops_ext::rad_llm_rmsnorm(s, ax, d_aones.ptr as *const f32, an2, a_dim as i32, a_len as i32, eps, 0.0);
                                let has_ca_mod = self.cfg.has_av_ca_adaln && blk.v_ca_sst.is_some() && blk.a_ca_sst.is_some();
                                if has_ca_mod {
                                    let vcs = blk.v_ca_sst.as_ref().unwrap().ptr as *const f32;
                                    let acs = blk.a_ca_sst.as_ref().unwrap().ptr as *const f32;
                                    ops::rad_vec_add(s, d_vca_ss.ptr as *const f32, vcs, d_vca_bss.ptr as *mut f32, (4 * v_dim) as i32);
                                    ops::rad_vec_add(s, d_vca_g.ptr as *const f32, vcs.add(4 * v_dim), d_vca_bg.ptr as *mut f32, v_dim as i32);
                                    if let (Some(ref ass), Some(ref ag), Some(ref abss), Some(ref abg)) = (&d_aca_ss, &d_aca_g, &d_aca_bss, &d_aca_bg) {
                                        ops::rad_vec_add(s, ass.ptr as *const f32, acs, abss.ptr as *mut f32, (4 * a_dim) as i32);
                                        ops::rad_vec_add(s, ag.ptr as *const f32, acs.add(4 * a_dim), abg.ptr as *mut f32, a_dim as i32);
                                    }
                                }
                                if let Some(ref a2v) = blk.a2v_attn {
                                    let ca_dim = a2v.q.n_out;
                                    let ca_dh = ca_dim / a_nh;
                                    let (v_in_ca, a_in_ca) = if has_ca_mod {
                                        let vp = d_vca_pair.ptr as *mut f32;
                                        let vbss = d_vca_bss.ptr as *const f32;
                                        rad_hip::hipMemcpyAsync(vp as *mut _, vbss.add(v_dim) as *const _, v_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                        rad_hip::hipMemcpyAsync(vp.add(v_dim) as *mut _, vbss as *const _, v_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                        ops_ext::rad_flux_adaln_mod(s, vn2, vp, vn, v_dim as i32, v_seq as i32, eps, 3);
                                        let ap = d_aca_pair.as_ref().unwrap().ptr as *mut f32;
                                        let abss = d_aca_bss.as_ref().unwrap().ptr as *const f32;
                                        rad_hip::hipMemcpyAsync(ap as *mut _, abss.add(a_dim) as *const _, a_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                        rad_hip::hipMemcpyAsync(ap.add(a_dim) as *mut _, abss as *const _, a_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                        ops_ext::rad_flux_adaln_mod(s, an2, ap, an, a_dim as i32, a_len as i32, eps, 3);
                                        (vn as *const f32, an as *const f32)
                                    } else {
                                        (vn2 as *const f32, an2 as *const f32)
                                    };
                                    a2v.q.matmul(s, v_in_ca, self.buf_xq.ptr, vq, v_seq)?;
                                    a2v.k.matmul(s, a_in_ca, self.buf_xq.ptr, ak, a_len)?;
                                    a2v.v.matmul(s, a_in_ca, self.buf_xq.ptr, av, a_len)?;
                                    ops_ext::rad_llm_rmsnorm(s, vq, a2v.qn.ptr as *const f32, vq, ca_dim as i32, v_seq as i32, eps, 0.0);
                                    ops_ext::rad_llm_rmsnorm(s, ak, a2v.kn.ptr as *const f32, ak, ca_dim as i32, a_len as i32, eps, 0.0);
                                    if let (Some(ref vcc), Some(ref vcs), Some(ref acc), Some(ref acs)) = (&d_vc_ca, &d_vs_ca, &d_ac, &d_as) {
                                        ops_ext::rad_flux_qk_norm_rope(s, vq, vq, std::ptr::null(), std::ptr::null(), vcc.ptr as *const f32, vcs.ptr as *const f32, v_seq as i32, a_nh as i32, ca_dh as i32, -3.0);
                                        ops_ext::rad_flux_qk_norm_rope(s, ak, ak, std::ptr::null(), std::ptr::null(), acc.ptr as *const f32, acs.ptr as *const f32, a_len as i32, a_nh as i32, ca_dh as i32, -3.0);
                                    }
                                    ops_ext::rad_flux_cross_attn(s, vq, ak, av, va, v_seq as i32, a_len as i32, a_nh as i32, ca_dh as i32, 0);
                                    a2v.apply_gate(s, v_in_ca, va, d_vgate.ptr as *mut f32, self.buf_xq.ptr, v_seq, a_nh, ca_dh)?;
                                    a2v.o.matmul(s, va, self.buf_xq.ptr, vn, v_seq)?;
                                    if has_ca_mod {
                                        ops_ext::rad_flux_gated_res_add(s, vx, vn, std::ptr::null(), d_vca_bg.ptr as *const f32, v_dim as i32, v_seq as i32);
                                    } else {
                                        ops::rad_vec_add(s, vx, vn, vx, (v_seq * v_dim) as i32);
                                    }
                                }
                                if let Some(ref v2a) = blk.v2a_attn {
                                    let ca_dim = v2a.q.n_out;
                                    let ca_dh = ca_dim / a_nh;
                                    let (v_in_ca, a_in_ca) = if has_ca_mod {
                                        let vp = d_vca_pair.ptr as *mut f32;
                                        let vbss = d_vca_bss.ptr as *const f32;
                                        rad_hip::hipMemcpyAsync(vp as *mut _, vbss.add(3 * v_dim) as *const _, v_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                        rad_hip::hipMemcpyAsync(vp.add(v_dim) as *mut _, vbss.add(2 * v_dim) as *const _, v_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                        ops_ext::rad_flux_adaln_mod(s, vn2, vp, vn, v_dim as i32, v_seq as i32, eps, 3);
                                        let ap = d_aca_pair.as_ref().unwrap().ptr as *mut f32;
                                        let abss = d_aca_bss.as_ref().unwrap().ptr as *const f32;
                                        rad_hip::hipMemcpyAsync(ap as *mut _, abss.add(3 * a_dim) as *const _, a_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                        rad_hip::hipMemcpyAsync(ap.add(a_dim) as *mut _, abss.add(2 * a_dim) as *const _, a_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                                        ops_ext::rad_flux_adaln_mod(s, an2, ap, an, a_dim as i32, a_len as i32, eps, 3);
                                        (vn as *const f32, an as *const f32)
                                    } else {
                                        (vn2 as *const f32, an2 as *const f32)
                                    };
                                    v2a.q.matmul(s, a_in_ca, self.buf_xq.ptr, aq, a_len)?;
                                    v2a.k.matmul(s, v_in_ca, self.buf_xq.ptr, vk, v_seq)?;
                                    v2a.v.matmul(s, v_in_ca, self.buf_xq.ptr, vv, v_seq)?;
                                    ops_ext::rad_llm_rmsnorm(s, aq, v2a.qn.ptr as *const f32, aq, ca_dim as i32, a_len as i32, eps, 0.0);
                                    ops_ext::rad_llm_rmsnorm(s, vk, v2a.kn.ptr as *const f32, vk, ca_dim as i32, v_seq as i32, eps, 0.0);
                                    if let (Some(ref vcc), Some(ref vcs), Some(ref acc), Some(ref acs)) = (&d_vc_ca, &d_vs_ca, &d_ac, &d_as) {
                                        ops_ext::rad_flux_qk_norm_rope(s, aq, aq, std::ptr::null(), std::ptr::null(), acc.ptr as *const f32, acs.ptr as *const f32, a_len as i32, a_nh as i32, ca_dh as i32, -3.0);
                                        ops_ext::rad_flux_qk_norm_rope(s, vk, vk, std::ptr::null(), std::ptr::null(), vcc.ptr as *const f32, vcs.ptr as *const f32, v_seq as i32, a_nh as i32, ca_dh as i32, -3.0);
                                    }
                                    ops_ext::rad_flux_cross_attn(s, aq, vk, vv, aa, a_len as i32, v_seq as i32, a_nh as i32, ca_dh as i32, 0);
                                    v2a.apply_gate(s, a_in_ca, aa, dag.ptr as *mut f32, self.buf_xq.ptr, a_len, a_nh, ca_dh)?;
                                    v2a.o.matmul(s, aa, self.buf_xq.ptr, an, a_len)?;
                                    if has_ca_mod {
                                        ops_ext::rad_flux_gated_res_add(s, ax, an, std::ptr::null(), d_aca_bg.as_ref().unwrap().ptr as *const f32, a_dim as i32, a_len as i32);
                                    } else {
                                        ops::rad_vec_add(s, ax, an, ax, (a_len * a_dim) as i32);
                                    }
                                }
                            }

                            if let (Some(ref aff_i), Some(ref aff_o), Some(ref daff)) = (&blk.a_ff_in, &blk.a_ff_out, &d_aff) {
                                ops_ext::rad_llm_rmsnorm(s, ax, d_aones.ptr as *const f32, an, a_dim as i32, a_len as i32, eps, 0.0);
                                ops_ext::rad_flux_adaln_mod(s, an, ab.add(3 * a_dim), an, a_dim as i32, a_len as i32, eps, 3);
                                aff_i.matmul(s, an, self.buf_xq.ptr, daff.ptr as *mut f32, a_len)?;
                                ops_ext::rad_flux_vec_op(s, daff.ptr as *const f32, std::ptr::null(), daff.ptr as *mut f32, (a_len * aff_i.n_out) as i32, 1);
                                aff_o.matmul(s, daff.ptr as *const f32, self.buf_xq.ptr, an, a_len)?;
                                ops_ext::rad_flux_gated_res_add(s, ax, an, std::ptr::null(), ab.add(5 * a_dim), a_dim as i32, a_len as i32);
                            }
                        }
                    }

                    ops_ext::rad_llm_rmsnorm(s, vx, d_vones.ptr as *const f32, vn, v_dim as i32, v_seq as i32, eps, 0.0);
                    ops_ext::rad_flux_adaln_mod(s, vn, vb.add(3 * v_dim), vn, v_dim as i32, v_seq as i32, eps, 3);
                    blk.v_ff_in.matmul(s, vn, self.buf_xq.ptr, vff, v_seq)?;
                    ops_ext::rad_flux_vec_op(s, vff, std::ptr::null(), vff, (v_seq * blk.v_ff_in.n_out) as i32, 1);
                    blk.v_ff_out.matmul(s, vff, self.buf_xq.ptr, vn, v_seq)?;
                    ops_ext::rad_flux_gated_res_add(s, vx, vn, std::ptr::null(), vb.add(5 * v_dim), v_dim as i32, v_seq as i32);
                }
            }

            let vh = d_vhmod.ptr as *mut f32;
            unsafe {
                ops::rad_vec_add(s, d_vtemb.ptr as *const f32, self.v_out_sst.ptr as *const f32, vh, v_dim as i32);
                ops::rad_vec_add(s, d_vtemb.ptr as *const f32, (self.v_out_sst.ptr as *const f32).add(v_dim), vh.add(v_dim), v_dim as i32);
                ops_ext::rad_flux_adaln_mod(s, vx, vh, vn, v_dim as i32, v_seq as i32, eps, 0);
            }
            self.v_proj_out.matmul(s, vn, self.buf_xq.ptr, d_vout.ptr as *mut f32, v_seq)?;
            if run_audio {
                if let (Some(ref ao_sst), Some(ref apo), Some(ref dax), Some(ref dan), Some(ref daout), Some(ref ate), Some(ref dah)) = (
                    &self.a_out_sst, &self.a_proj_out, &d_ax, &d_an, &d_aout, &d_atemb, &d_ahmod,
                ) {
                    let ah = dah.ptr as *mut f32;
                    unsafe {
                        ops::rad_vec_add(s, ate.ptr as *const f32, ao_sst.ptr as *const f32, ah, a_dim as i32);
                        ops::rad_vec_add(s, ate.ptr as *const f32, (ao_sst.ptr as *const f32).add(a_dim), ah.add(a_dim), a_dim as i32);
                        ops_ext::rad_flux_adaln_mod(s, dax.ptr as *const f32, ah, dan.ptr as *mut f32, a_dim as i32, a_len as i32, eps, 0);
                    }
                    apo.matmul(s, dan.ptr as *const f32, self.buf_xq.ptr, daout.ptr as *mut f32, a_len)?;
                }
            }
            unsafe { rad_hip::hipStreamSynchronize(s) };
            dev_copy_to_host(&d_vout, unsafe { std::slice::from_raw_parts_mut(v_pred_h.as_mut_ptr() as *mut u8, v_pred_h.len() * 4) })?;
            for (x, &v) in v_lat.iter_mut().zip(v_pred_h.iter()) {
                *x += dt * v;
            }
            if run_audio {
                if let (Some(ref mut al), Some(ref daout)) = (&mut a_lat, &d_aout) {
                    dev_copy_to_host(daout, unsafe { std::slice::from_raw_parts_mut(a_pred_h.as_mut_ptr() as *mut u8, a_pred_h.len() * 4) })?;
                    for (x, &v) in al.iter_mut().zip(a_pred_h.iter()) {
                        *x += dt * v;
                    }
                }
            }
        }
        Ok((v_lat, a_lat))
    }
}
