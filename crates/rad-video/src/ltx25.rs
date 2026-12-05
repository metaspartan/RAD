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
        }
    }
}

struct LtxAttn {
    q: GpuLinear,
    k: GpuLinear,
    v: GpuLinear,
    o: GpuLinear,
    qn: DevBuf,
    kn: DevBuf,
    #[allow(dead_code)]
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
}

struct Ltx25Block {
    v_sst: DevBuf,
    v_attn1: LtxAttn,
    v_attn2: LtxAttn,
    v_ff_in: GpuLinear,
    v_ff_out: GpuLinear,
    a_sst: Option<DevBuf>,
    a_attn1: Option<LtxAttn>,
    a_attn2: Option<LtxAttn>,
    a_ff_in: Option<GpuLinear>,
    a_ff_out: Option<GpuLinear>,
    a2v_attn: Option<LtxAttn>,
    v2a_attn: Option<LtxAttn>,
}

pub struct Ltx25DiT {
    pub cfg: Ltx25Config,
    patchify_proj: GpuLinear,
    audio_patchify_proj: Option<GpuLinear>,
    adaln_lin1: GpuLinear,
    adaln_lin2: GpuLinear,
    adaln_proj: GpuLinear,
    a_adaln_lin1: Option<GpuLinear>,
    a_adaln_lin2: Option<GpuLinear>,
    a_adaln_proj: Option<GpuLinear>,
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

fn build_ltx_3d_rope(f_lat: usize, h_lat: usize, w_lat: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let ax = half / 3;
    let rem = half - ax * 3;
    let d0 = ax + rem;
    let d1 = ax;
    let d2 = ax;
    let n = f_lat * h_lat * w_lat;
    let mut cos_t = vec![1.0f32; n * half];
    let mut sin_t = vec![0.0f32; n * half];
    let mut idx = 0usize;
    for ft in 0..f_lat {
        let t_sec = (ft as f64) / 3.0;
        for py in 0..h_lat {
            for px in 0..w_lat {
                let base = idx * half;
                for i in 0..d0 {
                    let f = 1.0 / theta.powf((i as f64) / (d0.max(1) as f64));
                    let a = t_sec * f;
                    cos_t[base + i] = a.cos() as f32;
                    sin_t[base + i] = a.sin() as f32;
                }
                for i in 0..d1 {
                    let f = 1.0 / theta.powf((i as f64) / (d1.max(1) as f64));
                    let a = (py as f64) * f;
                    cos_t[base + d0 + i] = a.cos() as f32;
                    sin_t[base + d0 + i] = a.sin() as f32;
                }
                for i in 0..d2 {
                    let f = 1.0 / theta.powf((i as f64) / (d2.max(1) as f64));
                    let a = (px as f64) * f;
                    cos_t[base + d0 + d1 + i] = a.cos() as f32;
                    sin_t[base + d0 + d1 + i] = a.sin() as f32;
                }
                idx += 1;
            }
        }
    }
    (cos_t, sin_t)
}

fn build_ltx_1d_rope(t_len: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_t = vec![1.0f32; t_len * half];
    let mut sin_t = vec![0.0f32; t_len * half];
    for t in 0..t_len {
        let t_sec = (t as f64) * 0.04;
        for i in 0..half {
            let f = 1.0 / theta.powf((i as f64) / (half.max(1) as f64));
            let a = t_sec * f;
            cos_t[t * half + i] = a.cos() as f32;
            sin_t[t * half + i] = a.sin() as f32;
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
        let adaln_lin1 = src.load_linear_gpu(&format!("{pfx}adaln_single.emb.timestep_embedder.linear_1.weight"), Some(&format!("{pfx}adaln_single.emb.timestep_embedder.linear_1.bias")), LinearFormat::F32)?;
        let adaln_lin2 = src.load_linear_gpu(&format!("{pfx}adaln_single.emb.timestep_embedder.linear_2.weight"), Some(&format!("{pfx}adaln_single.emb.timestep_embedder.linear_2.bias")), LinearFormat::F32)?;
        let adaln_proj = src.load_linear_gpu(&format!("{pfx}adaln_single.linear.weight"), Some(&format!("{pfx}adaln_single.linear.bias")), LinearFormat::F32)?;
        let (a_adaln_lin1, a_adaln_lin2, a_adaln_proj) = if src.has_tensor(&format!("{pfx}audio_adaln_single.linear.weight")) {
            (
                Some(src.load_linear_gpu(&format!("{pfx}audio_adaln_single.emb.timestep_embedder.linear_1.weight"), Some(&format!("{pfx}audio_adaln_single.emb.timestep_embedder.linear_1.bias")), LinearFormat::F32)?),
                Some(src.load_linear_gpu(&format!("{pfx}audio_adaln_single.emb.timestep_embedder.linear_2.weight"), Some(&format!("{pfx}audio_adaln_single.emb.timestep_embedder.linear_2.bias")), LinearFormat::F32)?),
                Some(src.load_linear_gpu(&format!("{pfx}audio_adaln_single.linear.weight"), Some(&format!("{pfx}audio_adaln_single.linear.bias")), LinearFormat::F32)?),
            )
        } else {
            (None, None, None)
        };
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
            blocks.push(Ltx25Block {
                v_sst: src.load_f32_dev(&format!("{bp}.scale_shift_table"))?,
                v_attn1: LtxAttn::load(&src, &format!("{bp}.attn1"), fmt)?,
                v_attn2: LtxAttn::load(&src, &format!("{bp}.attn2"), fmt)?,
                v_ff_in: src.load_linear_gpu(&format!("{bp}.ff.net.0.proj.weight"), Some(&format!("{bp}.ff.net.0.proj.bias")), fmt)?,
                v_ff_out: src.load_linear_gpu(&format!("{bp}.ff.net.2.weight"), Some(&format!("{bp}.ff.net.2.bias")), fmt)?,
                a_sst: if has_a { Some(src.load_f32_dev(&format!("{bp}.audio_scale_shift_table"))?) } else { None },
                a_attn1: if has_a { Some(LtxAttn::load(&src, &format!("{bp}.audio_attn1"), fmt)?) } else { None },
                a_attn2: if has_a { Some(LtxAttn::load(&src, &format!("{bp}.audio_attn2"), fmt)?) } else { None },
                a_ff_in: if has_a { Some(src.load_linear_gpu(&format!("{bp}.audio_ff.net.0.proj.weight"), Some(&format!("{bp}.audio_ff.net.0.proj.bias")), fmt)?) } else { None },
                a_ff_out: if has_a { Some(src.load_linear_gpu(&format!("{bp}.audio_ff.net.2.weight"), Some(&format!("{bp}.audio_ff.net.2.bias")), fmt)?) } else { None },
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
            audio_patchify_proj,
            adaln_lin1,
            adaln_lin2,
            adaln_proj,
            a_adaln_lin1,
            a_adaln_lin2,
            a_adaln_proj,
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
        txt_emb: &[f32],
        txt_len: usize,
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
        let max_seq = v_seq.max(a_len).max(txt_len);
        let max_ff = (v_dim * 4).max(a_dim * 4);
        self.buf_xq = dev_alloc(max_seq * (max_ff / 32) * 40 + 64)?;

        let (vc, vs) = build_ltx_3d_rope(f_lat, h_lat, w_lat, v_dh, self.cfg.rope_theta);
        let d_vc = upload_f32(&vc)?;
        let d_vs = upload_f32(&vs)?;
        let (d_ac, d_as) = if a_init.is_some() && self.has_audio() && a_len > 0 {
            let (ac, as_) = build_ltx_1d_rope(a_len, a_dh, self.cfg.rope_theta);
            (Some(upload_f32(&ac)?), Some(upload_f32(&as_)?))
        } else {
            (None, None)
        };
        let d_txt_raw = upload_f32(txt_emb)?;
        let d_vtxt = if let (Some(ref p1), Some(ref p2)) = (&self.v_cap_proj1, &self.v_cap_proj2) {
            let tmp = dev_alloc(txt_len * v_dim * 4)?;
            let out = dev_alloc(txt_len * v_dim * 4)?;
            p1.matmul(s, d_txt_raw.ptr as *const f32, self.buf_xq.ptr, tmp.ptr as *mut f32, txt_len)?;
            unsafe { ops_ext::rad_flux_vec_op(s, tmp.ptr as *const f32, std::ptr::null(), tmp.ptr as *mut f32, (txt_len * v_dim) as i32, 1); }
            p2.matmul(s, tmp.ptr as *const f32, self.buf_xq.ptr, out.ptr as *mut f32, txt_len)?;
            out
        } else {
            upload_f32(txt_emb)?
        };
        let d_atxt = if let (Some(ref p1), Some(ref p2)) = (&self.a_cap_proj1, &self.a_cap_proj2) {
            let tmp = dev_alloc(txt_len * a_dim * 4)?;
            let out = dev_alloc(txt_len * a_dim * 4)?;
            p1.matmul(s, d_txt_raw.ptr as *const f32, self.buf_xq.ptr, tmp.ptr as *mut f32, txt_len)?;
            unsafe { ops_ext::rad_flux_vec_op(s, tmp.ptr as *const f32, std::ptr::null(), tmp.ptr as *mut f32, (txt_len * a_dim) as i32, 1); }
            p2.matmul(s, tmp.ptr as *const f32, self.buf_xq.ptr, out.ptr as *mut f32, txt_len)?;
            Some(out)
        } else {
            None
        };

        let mut v_lat = v_init.to_vec();
        let mut a_lat = a_init.map(|x| x.to_vec());
        let mut d_v_in = dev_alloc(v_lat.len() * 4)?;
        let d_vx = dev_alloc(v_seq * v_dim * 4)?;
        let d_vn = dev_alloc(v_seq * v_dim * 4)?;
        let d_vq = dev_alloc(v_seq * v_dim * 4)?;
        let d_vk = dev_alloc(max_seq * v_dim * 4)?;
        let d_vv = dev_alloc(max_seq * v_dim * 4)?;
        let d_va = dev_alloc(v_seq * v_dim * 4)?;
        let d_vff = dev_alloc(v_seq * v_dim * 4 * 4)?;
        let d_vout = dev_alloc(v_lat.len() * 4)?;
        let d_th = dev_alloc(v_dim * 4)?;
        let d_vtemb = dev_alloc(v_dim * 4)?;
        let d_vtmod = dev_alloc(6 * v_dim * 4)?;
        let d_vbmod = dev_alloc(6 * v_dim * 4)?;
        let d_vhmod = dev_alloc(2 * v_dim * 4)?;

        let run_audio = a_lat.is_some() && self.has_audio() && a_len > 0;
        let (mut d_a_in, d_ax, d_an, d_aq, d_ak, d_av, d_aa, d_aff, d_aout, d_atemb, d_atmod, d_abmod, d_ahmod) = if run_audio {
            (
                Some(dev_alloc(a_len * self.cfg.a_in_ch * 4)?),
                Some(dev_alloc(a_len * a_dim * 4)?),
                Some(dev_alloc(a_len * a_dim * 4)?),
                Some(dev_alloc(a_len * a_dim * 4)?),
                Some(dev_alloc(max_seq * a_dim * 4)?),
                Some(dev_alloc(max_seq * a_dim * 4)?),
                Some(dev_alloc(a_len * a_dim * 4)?),
                Some(dev_alloc(a_len * a_dim * 4 * 4)?),
                Some(dev_alloc(a_len * self.cfg.a_in_ch * 4)?),
                Some(dev_alloc(a_dim * 4)?),
                Some(dev_alloc(6 * a_dim * 4)?),
                Some(dev_alloc(6 * a_dim * 4)?),
                Some(dev_alloc(2 * a_dim * 4)?),
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None, None, None, None)
        };

        let mut v_pred_h = vec![0.0f32; v_lat.len()];
        let mut a_pred_h = vec![0.0f32; a_len * self.cfg.a_in_ch];
        let steps = sigmas.len().saturating_sub(1);
        for st in 0..steps {
            let sig = sigmas[st];
            let dt = sigmas[st + 1] - sig;
            let tsin = sinusoidal_f32(sig * 1000.0, 256);
            let mut d_tsin_m = dev_alloc(256 * 4)?;
            dev_copy_from(&mut d_tsin_m, unsafe { std::slice::from_raw_parts(tsin.as_ptr() as *const u8, tsin.len() * 4) }, Some(s))?;
            self.adaln_lin1.matmul(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, 1)?;
            unsafe { ops_ext::rad_flux_silu(s, d_th.ptr as *const f32, d_th.ptr as *mut f32, v_dim as i32); }
            self.adaln_lin2.matmul(s, d_th.ptr as *const f32, self.buf_xq.ptr, d_vtemb.ptr as *mut f32, 1)?;
            unsafe { ops_ext::rad_flux_silu(s, d_vtemb.ptr as *const f32, d_th.ptr as *mut f32, v_dim as i32); }
            self.adaln_proj.matmul(s, d_th.ptr as *const f32, self.buf_xq.ptr, d_vtmod.ptr as *mut f32, 1)?;

            dev_copy_from(&mut d_v_in, unsafe { std::slice::from_raw_parts(v_lat.as_ptr() as *const u8, v_lat.len() * 4) }, Some(s))?;
            self.patchify_proj.matmul(s, d_v_in.ptr as *const f32, self.buf_xq.ptr, d_vx.ptr as *mut f32, v_seq)?;

            if run_audio {
                if let (Some(ref al), Some(ref mut d_ai), Some(ref ap), Some(ref d_axb), Some(ref l1), Some(ref l2), Some(ref lp), Some(ref ate), Some(ref atm)) = (
                    &a_lat, &mut d_a_in, &self.audio_patchify_proj, &d_ax,
                    &self.a_adaln_lin1, &self.a_adaln_lin2, &self.a_adaln_proj, &d_atemb, &d_atmod,
                ) {
                    l1.matmul(s, d_tsin_m.ptr as *const f32, self.buf_xq.ptr, d_th.ptr as *mut f32, 1)?;
                    unsafe { ops_ext::rad_flux_silu(s, d_th.ptr as *const f32, d_th.ptr as *mut f32, a_dim as i32); }
                    l2.matmul(s, d_th.ptr as *const f32, self.buf_xq.ptr, ate.ptr as *mut f32, 1)?;
                    unsafe { ops_ext::rad_flux_silu(s, ate.ptr as *const f32, d_th.ptr as *mut f32, a_dim as i32); }
                    lp.matmul(s, d_th.ptr as *const f32, self.buf_xq.ptr, atm.ptr as *mut f32, 1)?;
                    dev_copy_from(d_ai, unsafe { std::slice::from_raw_parts(al.as_ptr() as *const u8, al.len() * 4) }, Some(s))?;
                    ap.matmul(s, d_ai.ptr as *const f32, self.buf_xq.ptr, d_axb.ptr as *mut f32, a_len)?;
                }
            }

            let vx = d_vx.ptr as *mut f32;
            let vn = d_vn.ptr as *mut f32;
            let vq = d_vq.ptr as *mut f32;
            let vk = d_vk.ptr as *mut f32;
            let vv = d_vv.ptr as *mut f32;
            let va = d_va.ptr as *mut f32;
            let vff = d_vff.ptr as *mut f32;
            let vb = d_vbmod.ptr as *mut f32;

            for blk in &self.blocks {
                unsafe {
                    ops::rad_vec_add(s, d_vtmod.ptr as *const f32, blk.v_sst.ptr as *const f32, vb, (6 * v_dim) as i32);
                    ops_ext::rad_flux_adaln_mod(s, vx, vb, vn, v_dim as i32, v_seq as i32, eps, 0);
                    blk.v_attn1.q.matmul(s, vn, self.buf_xq.ptr, vq, v_seq)?;
                    blk.v_attn1.k.matmul(s, vn, self.buf_xq.ptr, vk, v_seq)?;
                    blk.v_attn1.v.matmul(s, vn, self.buf_xq.ptr, vv, v_seq)?;
                    ops_ext::rad_flux_qk_norm_rope(s, vq, vk, blk.v_attn1.qn.ptr as *const f32, blk.v_attn1.kn.ptr as *const f32, d_vc.ptr as *const f32, d_vs.ptr as *const f32, v_seq as i32, v_nh as i32, v_dh as i32, eps);
                    ops_ext::rad_flux_bidir_attn(s, vq, vk, vv, va, v_seq as i32, v_nh as i32, v_dh as i32);
                    blk.v_attn1.o.matmul(s, va, self.buf_xq.ptr, vn, v_seq)?;
                    ops_ext::rad_flux_gated_res_add(s, vx, vx, vn, vb.add(2 * v_dim), v_dim as i32, v_seq as i32);

                    blk.v_attn2.q.matmul(s, vx, self.buf_xq.ptr, vq, v_seq)?;
                    blk.v_attn2.k.matmul(s, d_vtxt.ptr as *const f32, self.buf_xq.ptr, vk, txt_len)?;
                    blk.v_attn2.v.matmul(s, d_vtxt.ptr as *const f32, self.buf_xq.ptr, vv, txt_len)?;
                    ops_ext::rad_llm_rmsnorm(s, vq, blk.v_attn2.qn.ptr as *const f32, vq, v_dh as i32, (v_seq * v_nh) as i32, eps, 0.0);
                    ops_ext::rad_llm_rmsnorm(s, vk, blk.v_attn2.kn.ptr as *const f32, vk, v_dh as i32, (txt_len * v_nh) as i32, eps, 0.0);
                    ops_ext::rad_flux_cross_attn(s, vq, vk, vv, va, v_seq as i32, txt_len as i32, v_nh as i32, v_dh as i32, 0);
                    blk.v_attn2.o.matmul(s, va, self.buf_xq.ptr, vn, v_seq)?;
                    ops::rad_vec_add(s, vx, vn, vx, (v_seq * v_dim) as i32);

                    if run_audio {
                        if let (
                            Some(ref a_sst), Some(ref a1), Some(ref a2), Some(ref aff_i), Some(ref aff_o),
                            Some(ref dax), Some(ref dan), Some(ref daq), Some(ref dak), Some(ref dav),
                            Some(ref daa), Some(ref daff), Some(ref datm), Some(ref dabm),
                            Some(ref ac), Some(ref as_),
                        ) = (
                            &blk.a_sst, &blk.a_attn1, &blk.a_attn2, &blk.a_ff_in, &blk.a_ff_out,
                            &d_ax, &d_an, &d_aq, &d_ak, &d_av,
                            &d_aa, &d_aff, &d_atmod, &d_abmod, &d_ac, &d_as,
                        ) {
                            let ax = dax.ptr as *mut f32;
                            let an = dan.ptr as *mut f32;
                            let aq = daq.ptr as *mut f32;
                            let ak = dak.ptr as *mut f32;
                            let av = dav.ptr as *mut f32;
                            let aa = daa.ptr as *mut f32;
                            let aff = daff.ptr as *mut f32;
                            let ab = dabm.ptr as *mut f32;
                            ops::rad_vec_add(s, datm.ptr as *const f32, a_sst.ptr as *const f32, ab, (6 * a_dim) as i32);
                            ops_ext::rad_flux_adaln_mod(s, ax, ab, an, a_dim as i32, a_len as i32, eps, 0);
                            a1.q.matmul(s, an, self.buf_xq.ptr, aq, a_len)?;
                            a1.k.matmul(s, an, self.buf_xq.ptr, ak, a_len)?;
                            a1.v.matmul(s, an, self.buf_xq.ptr, av, a_len)?;
                            ops_ext::rad_flux_qk_norm_rope(s, aq, ak, a1.qn.ptr as *const f32, a1.kn.ptr as *const f32, ac.ptr as *const f32, as_.ptr as *const f32, a_len as i32, a_nh as i32, a_dh as i32, eps);
                            ops_ext::rad_flux_bidir_attn(s, aq, ak, av, aa, a_len as i32, a_nh as i32, a_dh as i32);
                            a1.o.matmul(s, aa, self.buf_xq.ptr, an, a_len)?;
                            ops_ext::rad_flux_gated_res_add(s, ax, ax, an, ab.add(2 * a_dim), a_dim as i32, a_len as i32);

                            if let Some(ref atx) = d_atxt {
                                a2.q.matmul(s, ax, self.buf_xq.ptr, aq, a_len)?;
                                a2.k.matmul(s, atx.ptr as *const f32, self.buf_xq.ptr, ak, txt_len)?;
                                a2.v.matmul(s, atx.ptr as *const f32, self.buf_xq.ptr, av, txt_len)?;
                                ops_ext::rad_llm_rmsnorm(s, aq, a2.qn.ptr as *const f32, aq, a_dh as i32, (a_len * a_nh) as i32, eps, 0.0);
                                ops_ext::rad_llm_rmsnorm(s, ak, a2.kn.ptr as *const f32, ak, a_dh as i32, (txt_len * a_nh) as i32, eps, 0.0);
                                ops_ext::rad_flux_cross_attn(s, aq, ak, av, aa, a_len as i32, txt_len as i32, a_nh as i32, a_dh as i32, 0);
                                a2.o.matmul(s, aa, self.buf_xq.ptr, an, a_len)?;
                                ops::rad_vec_add(s, ax, an, ax, (a_len * a_dim) as i32);
                            }

                            if let Some(ref a2v) = blk.a2v_attn {
                                let ca_dim = a2v.q.n_out;
                                let ca_dh = ca_dim / a_nh;
                                a2v.q.matmul(s, vx, self.buf_xq.ptr, vq, v_seq)?;
                                a2v.k.matmul(s, ax, self.buf_xq.ptr, ak, a_len)?;
                                a2v.v.matmul(s, ax, self.buf_xq.ptr, av, a_len)?;
                                ops_ext::rad_llm_rmsnorm(s, vq, a2v.qn.ptr as *const f32, vq, ca_dh as i32, (v_seq * a_nh) as i32, eps, 0.0);
                                ops_ext::rad_llm_rmsnorm(s, ak, a2v.kn.ptr as *const f32, ak, ca_dh as i32, (a_len * a_nh) as i32, eps, 0.0);
                                ops_ext::rad_flux_cross_attn(s, vq, ak, av, va, v_seq as i32, a_len as i32, a_nh as i32, ca_dh as i32, 0);
                                a2v.o.matmul(s, va, self.buf_xq.ptr, vn, v_seq)?;
                                ops::rad_vec_add(s, vx, vn, vx, (v_seq * v_dim) as i32);
                            }
                            if let Some(ref v2a) = blk.v2a_attn {
                                let ca_dim = v2a.q.n_out;
                                let ca_dh = ca_dim / a_nh;
                                v2a.q.matmul(s, ax, self.buf_xq.ptr, aq, a_len)?;
                                v2a.k.matmul(s, vx, self.buf_xq.ptr, vk, v_seq)?;
                                v2a.v.matmul(s, vx, self.buf_xq.ptr, vv, v_seq)?;
                                ops_ext::rad_llm_rmsnorm(s, aq, v2a.qn.ptr as *const f32, aq, ca_dh as i32, (a_len * a_nh) as i32, eps, 0.0);
                                ops_ext::rad_llm_rmsnorm(s, vk, v2a.kn.ptr as *const f32, vk, ca_dh as i32, (v_seq * a_nh) as i32, eps, 0.0);
                                ops_ext::rad_flux_cross_attn(s, aq, vk, vv, aa, a_len as i32, v_seq as i32, a_nh as i32, ca_dh as i32, 0);
                                v2a.o.matmul(s, aa, self.buf_xq.ptr, an, a_len)?;
                                ops::rad_vec_add(s, ax, an, ax, (a_len * a_dim) as i32);
                            }

                            ops_ext::rad_flux_adaln_mod(s, ax, ab.add(3 * a_dim), an, a_dim as i32, a_len as i32, eps, 0);
                            aff_i.matmul(s, an, self.buf_xq.ptr, aff, a_len)?;
                            ops_ext::rad_flux_vec_op(s, aff, std::ptr::null(), aff, (a_len * aff_i.n_out) as i32, 1);
                            aff_o.matmul(s, aff, self.buf_xq.ptr, an, a_len)?;
                            ops_ext::rad_flux_gated_res_add(s, ax, ax, an, ab.add(5 * a_dim), a_dim as i32, a_len as i32);
                        }
                    }

                    ops_ext::rad_flux_adaln_mod(s, vx, vb.add(3 * v_dim), vn, v_dim as i32, v_seq as i32, eps, 0);
                    blk.v_ff_in.matmul(s, vn, self.buf_xq.ptr, vff, v_seq)?;
                    ops_ext::rad_flux_vec_op(s, vff, std::ptr::null(), vff, (v_seq * blk.v_ff_in.n_out) as i32, 1);
                    blk.v_ff_out.matmul(s, vff, self.buf_xq.ptr, vn, v_seq)?;
                    ops_ext::rad_flux_gated_res_add(s, vx, vx, vn, vb.add(5 * v_dim), v_dim as i32, v_seq as i32);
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
