use anyhow::Result;
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, upload_f32, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use crate::config::{Flux3Config, FluxArch};
use crate::scheduler::sinusoidal_timestep_embed;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitCacheMode {
    Off,
    Auto,
    FbCache,
    TaylorSeer,
}

impl DitCacheMode {
    pub fn from_env() -> Self {
        match std::env::var("RAD_DIT_CACHE")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0") | Some("off") | Some("none") | Some("false") => Self::Off,
            Some("fbcache") | Some("fb") => Self::FbCache,
            Some("taylorseer") | Some("taylor") => Self::TaylorSeer,
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DitStepDecision {
    Compute,
    TaylorExtrapolate([f32; 3]),
    FbReuse,
}

pub fn taylorseer_order2_weights(t0: f32, t1: f32, t2: f32, t: f32) -> [f32; 3] {
    let d01 = t0 - t1;
    let d02 = t0 - t2;
    let d12 = t1 - t2;
    if d01.abs() > 1e-6 && d02.abs() > 1e-6 && d12.abs() > 1e-6 {
        let w0 = ((t - t1) * (t - t2)) / (d01 * d02);
        let w1 = ((t - t0) * (t - t2)) / ((-d01) * d12);
        let w2 = ((t - t0) * (t - t1)) / ((-d02) * (-d12));
        if w0.is_finite() && w1.is_finite() && w2.is_finite() && w0.abs() < 8.0 && w1.abs() < 8.0 && w2.abs() < 8.0 {
            return [w0, w1, w2];
        }
    }
    if d12.abs() > 1e-6 {
        let w1 = (t - t2) / d12;
        let w2 = (t - t1) / (-d12);
        if w1.is_finite() && w2.is_finite() && w1.abs() < 6.0 && w2.abs() < 6.0 {
            return [0.0, w1, w2];
        }
    }
    [0.0, 0.0, 1.0]
}

pub fn taylorseer_order2_predict_slice(
    y0: &[f32],
    y1: &[f32],
    y2: &[f32],
    weights: [f32; 3],
    out: &mut [f32],
) {
    let n = out.len().min(y0.len()).min(y1.len()).min(y2.len());
    let [w0, w1, w2] = weights;
    for i in 0..n {
        out[i] = w0 * y0[i] + w1 * y1[i] + w2 * y2[i];
    }
}

pub fn fbcache_rel_l1_delta(cur: &[f32], prev: &[f32]) -> f32 {
    let n = cur.len().min(prev.len());
    if n == 0 {
        return f32::INFINITY;
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..n {
        num += (cur[i] - prev[i]).abs() as f64;
        den += prev[i].abs() as f64;
    }
    (num / (den + 1e-6)) as f32
}

#[derive(Clone, Debug)]
pub struct DitBranchCache {
    pub branch_key: usize,
    pub step_idx: usize,
    pub est_steps: usize,
    pub n_hist: usize,
    pub hist_t: [f32; 3],
    pub last_step_t: Option<f32>,
    pub consec_skips: usize,
    pub skipped_steps: usize,
    pub computed_steps: usize,
    pub fbcache_thresh: f32,
}

impl DitBranchCache {
    pub fn new(branch_key: usize, fbcache_thresh: f32) -> Self {
        Self {
            branch_key,
            step_idx: 0,
            est_steps: 0,
            n_hist: 0,
            hist_t: [0.0; 3],
            last_step_t: None,
            consec_skips: 0,
            skipped_steps: 0,
            computed_steps: 0,
            fbcache_thresh,
        }
    }

    pub fn effective_mode(
        &self,
        mode: DitCacheMode,
        flow_map: bool,
        has_target_t: bool,
        configured_steps: Option<usize>,
    ) -> DitCacheMode {
        if flow_map || has_target_t || mode == DitCacheMode::Off {
            return DitCacheMode::Off;
        }
        let steps = configured_steps.unwrap_or(self.est_steps);
        if steps > 0 && steps < 12 {
            return DitCacheMode::Off;
        }
        match mode {
            DitCacheMode::Off => DitCacheMode::Off,
            DitCacheMode::FbCache => {
                if steps == 0 || steps >= 12 { DitCacheMode::FbCache } else { DitCacheMode::Off }
            }
            DitCacheMode::TaylorSeer => {
                if steps == 0 || steps >= 12 { DitCacheMode::TaylorSeer } else { DitCacheMode::Off }
            }
            DitCacheMode::Auto => {
                if steps >= 16 {
                    DitCacheMode::TaylorSeer
                } else if steps >= 12 {
                    DitCacheMode::FbCache
                } else {
                    DitCacheMode::Off
                }
            }
        }
    }

    pub fn decide_step(
        &mut self,
        timestep: f32,
        mode: DitCacheMode,
        flow_map: bool,
        has_target_t: bool,
        configured_steps: Option<usize>,
        fb_delta: Option<f32>,
    ) -> DitStepDecision {
        if let Some(prev_t) = self.last_step_t {
            let dt = (prev_t - timestep).abs();
            if self.est_steps == 0 && dt > 1e-4 {
                self.est_steps = (1.0 / dt).round().clamp(1.0, 256.0) as usize;
            }
        }
        self.last_step_t = Some(timestep);
        let eff = self.effective_mode(mode, flow_map, has_target_t, configured_steps);
        let steps = configured_steps.unwrap_or(self.est_steps);
        let near_end = timestep <= 0.06 || (steps >= 4 && self.step_idx + 1 >= steps);
        let decision = match eff {
            DitCacheMode::Off => DitStepDecision::Compute,
            DitCacheMode::TaylorSeer => {
                let max_consec = if steps >= 28 { 2usize } else { 1usize };
                if self.step_idx < 3 || self.n_hist < 3 || near_end || self.consec_skips >= max_consec {
                    DitStepDecision::Compute
                } else {
                    let w = taylorseer_order2_weights(self.hist_t[0], self.hist_t[1], self.hist_t[2], timestep);
                    DitStepDecision::TaylorExtrapolate(w)
                }
            }
            DitCacheMode::FbCache => {
                let max_consec = 2usize;
                if self.step_idx < 2 || self.n_hist < 1 || near_end || self.consec_skips >= max_consec {
                    DitStepDecision::Compute
                } else if let Some(delta) = fb_delta {
                    if delta < self.fbcache_thresh {
                        DitStepDecision::FbReuse
                    } else {
                        DitStepDecision::Compute
                    }
                } else {
                    DitStepDecision::FbReuse
                }
            }
            DitCacheMode::Auto => DitStepDecision::Compute,
        };
        self.step_idx += 1;
        match decision {
            DitStepDecision::Compute => {
                self.consec_skips = 0;
                self.computed_steps += 1;
            }
            DitStepDecision::TaylorExtrapolate(_) | DitStepDecision::FbReuse => {
                self.consec_skips += 1;
                self.skipped_steps += 1;
            }
        }
        decision
    }

    pub fn record_computed(&mut self, timestep: f32) {
        if self.n_hist < 3 {
            self.hist_t[self.n_hist] = timestep;
            self.n_hist += 1;
        } else {
            self.hist_t[0] = self.hist_t[1];
            self.hist_t[1] = self.hist_t[2];
            self.hist_t[2] = timestep;
        }
    }
}

struct DitGpuBranchHist {
    meta: DitBranchCache,
    out_cap_elems: usize,
    y_bufs: [DevBuf; 3],
    prev_temb: Vec<f32>,
}

impl DitGpuBranchHist {
    fn new(branch_key: usize, fbcache_thresh: f32) -> Self {
        let empty = || DevBuf { ptr: std::ptr::null_mut(), len: 0 };
        Self {
            meta: DitBranchCache::new(branch_key, fbcache_thresh),
            out_cap_elems: 0,
            y_bufs: [empty(), empty(), empty()],
            prev_temb: Vec::new(),
        }
    }

    fn ensure_out_bufs(&mut self, elems: usize) -> Result<()> {
        if elems <= self.out_cap_elems {
            return Ok(());
        }
        let bytes = elems * 4;
        for b in &mut self.y_bufs {
            *b = dev_alloc(bytes)?;
        }
        self.out_cap_elems = elems;
        Ok(())
    }

    fn push_computed_dev(&mut self, s: HipStream, d_out: &DevBuf, elems: usize, timestep: f32) -> Result<()> {
        self.ensure_out_bufs(elems)?;
        let bytes = elems * 4;
        let slot = if self.meta.n_hist < 3 {
            self.meta.n_hist
        } else {
            self.y_bufs.rotate_left(1);
            2
        };
        let rc = unsafe {
            rad_hip::hipMemcpyAsync(
                self.y_bufs[slot].ptr,
                d_out.ptr as *const core::ffi::c_void,
                bytes,
                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                s,
            )
        };
        if rc != rad_hip::HIP_SUCCESS {
            anyhow::bail!("hipMemcpyAsync dit step cache store failed rc={rc}");
        }
        self.meta.record_computed(timestep);
        Ok(())
    }

    fn apply_taylor_dev(&self, s: HipStream, d_out: &mut DevBuf, elems: usize, weights: [f32; 3]) -> Result<()> {
        if self.meta.n_hist < 3 || elems > self.out_cap_elems {
            anyhow::bail!("dit taylor history unavailable");
        }
        let bytes = elems * 4;
        let [w0, w1, w2] = weights;
        let rc = unsafe {
            rad_hip::hipMemcpyAsync(
                d_out.ptr,
                self.y_bufs[2].ptr as *const core::ffi::c_void,
                bytes,
                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                s,
            )
        };
        if rc != rad_hip::HIP_SUCCESS {
            anyhow::bail!("hipMemcpyAsync dit taylor base failed rc={rc}");
        }
        unsafe {
            if (w2 - 1.0).abs() > 1e-6 {
                ops_ext::rad_flux_euler_step(s, d_out.ptr as *mut f32, self.y_bufs[2].ptr as *const f32, w2 - 1.0, elems as i32);
            }
            if w1.abs() > 1e-6 {
                ops_ext::rad_flux_euler_step(s, d_out.ptr as *mut f32, self.y_bufs[1].ptr as *const f32, w1, elems as i32);
            }
            if w0.abs() > 1e-6 {
                ops_ext::rad_flux_euler_step(s, d_out.ptr as *mut f32, self.y_bufs[0].ptr as *const f32, w0, elems as i32);
            }
        }
        Ok(())
    }

    fn apply_fbreuse_dev(&self, s: HipStream, d_out: &mut DevBuf, elems: usize) -> Result<()> {
        if self.meta.n_hist == 0 || elems > self.out_cap_elems {
            anyhow::bail!("dit fbcache history unavailable");
        }
        let last_slot = (self.meta.n_hist - 1).min(2);
        let bytes = elems * 4;
        let rc = unsafe {
            rad_hip::hipMemcpyAsync(
                d_out.ptr,
                self.y_bufs[last_slot].ptr as *const core::ffi::c_void,
                bytes,
                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                s,
            )
        };
        if rc != rad_hip::HIP_SUCCESS {
            anyhow::bail!("hipMemcpyAsync dit fbcache reuse failed rc={rc}");
        }
        Ok(())
    }
}

fn dit_fused_q8_enabled(dim: usize, offset_subslice: bool) -> bool {
    if (dim & 31) != 0 || dim > 8192 {
        return false;
    }
    if let Ok(v) = std::env::var("RAD_DIT_FUSED_Q8") {
        return v != "0";
    }
    if offset_subslice && cfg!(target_os = "macos") {
        return false;
    }
    true
}

struct Flux3Block {
    to_q: GpuLinear,
    to_k: GpuLinear,
    to_v: GpuLinear,
    to_out: GpuLinear,
    norm_q: DevBuf,
    norm_k: DevBuf,
    ff_in: GpuLinear,
    ff_out: GpuLinear,
}

struct TimestepEmbedder {
    linear_1: GpuLinear,
    linear_2: GpuLinear,
}

impl TimestepEmbedder {
    fn forward(
        &self,
        stream: HipStream,
        t_scaled: f32,
        t_channels: usize,
        buf_sin: &mut DevBuf,
        buf_h: &mut DevBuf,
        buf_out: &mut DevBuf,
        xq: *mut core::ffi::c_void,
    ) -> Result<()> {
        let sin_emb = sinusoidal_timestep_embed(t_scaled, t_channels);
        let raw = unsafe { std::slice::from_raw_parts(sin_emb.as_ptr() as *const u8, sin_emb.len() * 4) };
        dev_copy_from(buf_sin, raw, Some(stream))?;
        self.linear_1.matmul(stream, buf_sin.ptr as *const f32, xq, buf_h.ptr as *mut f32, 1)?;
        unsafe {
            ops_ext::rad_flux_silu(stream, buf_h.ptr as *const f32, buf_h.ptr as *mut f32, self.linear_1.n_out as i32);
        }
        self.linear_2.matmul(stream, buf_h.ptr as *const f32, xq, buf_out.ptr as *mut f32, 1)?;
        Ok(())
    }
}

pub struct Flux3DiT {
    pub cfg: Flux3Config,
    x_emb_img: GpuLinear,
    x_emb_cond: Option<GpuLinear>,
    ctx_emb: GpuLinear,
    time_emb: TimestepEmbedder,
    target_time_emb: Option<TimestepEmbedder>,
    guidance_emb: Option<TimestepEmbedder>,
    early_mod_img: GpuLinear,
    early_mod_cond: Option<GpuLinear>,
    early_mod_txt: GpuLinear,
    single_mod_img: GpuLinear,
    single_mod_cond: Option<GpuLinear>,
    single_mod_txt: Option<GpuLinear>,
    img_blocks: Vec<Flux3Block>,
    cond_blocks: Vec<Flux3Block>,
    txt_blocks: Vec<Flux3Block>,
    single_blocks: Vec<Flux3Block>,
    norm_out_lin: GpuLinear,
    proj_out: GpuLinear,
    stream: HipStream,
    buf_tsin: DevBuf,
    buf_th: DevBuf,
    buf_img_temb: DevBuf,
    buf_zero_temb_base: DevBuf,
    buf_zero_temb: DevBuf,
    buf_tgt_temb: DevBuf,
    buf_img_temb_act: DevBuf,
    buf_zero_temb_act: DevBuf,
    buf_mod_img_e: DevBuf,
    buf_mod_cond_e: DevBuf,
    buf_mod_txt_e: DevBuf,
    buf_mod_img_s: DevBuf,
    buf_mod_cond_s: DevBuf,
    buf_mod_txt_s: DevBuf,
    buf_norm_out_mod: DevBuf,
    scratch_cap: usize,
    buf_states: DevBuf,
    buf_norm: DevBuf,
    buf_q: DevBuf,
    buf_k: DevBuf,
    buf_v: DevBuf,
    buf_attn: DevBuf,
    buf_ff_in: DevBuf,
    buf_ff_act: DevBuf,
    buf_xq: DevBuf,
    buf_txt_ctx_cache: DevBuf,
    txt_ctx_cache_key: Option<(usize, usize)>,
    buf_txt_blk_cache: DevBuf,
    txt_blk_cache_key: Option<(usize, usize)>,
    txt_cache_cap: usize,
    step_graph: Option<(([usize; 14], bool), rad_hip::CapturedGraph)>,
    step_graph_warmed: Option<([usize; 14], bool)>,
    step_graph_failed: bool,
    cache_mode: DitCacheMode,
    cache_fb_thresh: f32,
    cache_configured_steps: Option<usize>,
    cache_branches: Vec<DitGpuBranchHist>,
}

fn load_block(src: &WeightSource, dif_p: &str, bfl_p: &str, fmt: LinearFormat) -> Result<Flux3Block> {
    let is_dif = src.has_tensor(&format!("{dif_p}.attn.to_q.weight"));
    if is_dif {
        Ok(Flux3Block {
            to_q: src.load_linear_gpu(&format!("{dif_p}.attn.to_q.weight"), None, fmt)?,
            to_k: src.load_linear_gpu(&format!("{dif_p}.attn.to_k.weight"), None, fmt)?,
            to_v: src.load_linear_gpu(&format!("{dif_p}.attn.to_v.weight"), None, fmt)?,
            to_out: src.load_linear_gpu(&format!("{dif_p}.attn.to_out.0.weight"), None, fmt)?,
            norm_q: src.load_f32_dev(&format!("{dif_p}.attn.norm_q.weight"))?,
            norm_k: src.load_f32_dev(&format!("{dif_p}.attn.norm_k.weight"))?,
            ff_in: src.load_linear_gpu(&format!("{dif_p}.ff.linear_in.weight"), None, fmt)?,
            ff_out: src.load_linear_gpu(&format!("{dif_p}.ff.linear_out.weight"), None, fmt)?,
        })
    } else {
        Ok(Flux3Block {
            to_q: src.load_linear_gpu(&format!("{bfl_p}.q_proj.weight"), None, fmt)?,
            to_k: src.load_linear_gpu(&format!("{bfl_p}.k_proj.weight"), None, fmt)?,
            to_v: src.load_linear_gpu(&format!("{bfl_p}.v_proj.weight"), None, fmt)?,
            to_out: src.load_linear_gpu(&format!("{bfl_p}.attn_out.weight"), None, fmt)?,
            norm_q: src.load_f32_dev(&format!("{bfl_p}.norm.query_norm.scale"))?,
            norm_k: src.load_f32_dev(&format!("{bfl_p}.norm.key_norm.scale"))?,
            ff_in: src.load_linear_gpu(&format!("{bfl_p}.mlp_in.weight"), None, fmt)?,
            ff_out: src.load_linear_gpu(&format!("{bfl_p}.mlp_out.weight"), None, fmt)?,
        })
    }
}

fn load_flux2_double_pair(src: &WeightSource, i: usize, dim: usize, fmt: LinearFormat) -> Result<(Flux3Block, Flux3Block)> {
    let bfl = format!("double_blocks.{i}");
    if src.has_tensor(&format!("{bfl}.img_attn.qkv.weight")) {
        let qkv_i = format!("{bfl}.img_attn.qkv.weight");
        let qkv_t = format!("{bfl}.txt_attn.qkv.weight");
        let img = Flux3Block {
            to_q: src.load_linear_gpu_sliced(&qkv_i, None, fmt, Some(&[0..dim]), None, false)?,
            to_k: src.load_linear_gpu_sliced(&qkv_i, None, fmt, Some(&[dim..2 * dim]), None, false)?,
            to_v: src.load_linear_gpu_sliced(&qkv_i, None, fmt, Some(&[2 * dim..3 * dim]), None, false)?,
            to_out: src.load_linear_gpu(&format!("{bfl}.img_attn.proj.weight"), None, fmt)?,
            norm_q: src.load_f32_dev(&format!("{bfl}.img_attn.norm.query_norm.scale"))?,
            norm_k: src.load_f32_dev(&format!("{bfl}.img_attn.norm.key_norm.scale"))?,
            ff_in: src.load_linear_gpu(&format!("{bfl}.img_mlp.0.weight"), None, fmt)?,
            ff_out: src.load_linear_gpu(&format!("{bfl}.img_mlp.2.weight"), None, fmt)?,
        };
        let txt = Flux3Block {
            to_q: src.load_linear_gpu_sliced(&qkv_t, None, fmt, Some(&[0..dim]), None, false)?,
            to_k: src.load_linear_gpu_sliced(&qkv_t, None, fmt, Some(&[dim..2 * dim]), None, false)?,
            to_v: src.load_linear_gpu_sliced(&qkv_t, None, fmt, Some(&[2 * dim..3 * dim]), None, false)?,
            to_out: src.load_linear_gpu(&format!("{bfl}.txt_attn.proj.weight"), None, fmt)?,
            norm_q: src.load_f32_dev(&format!("{bfl}.txt_attn.norm.query_norm.scale"))?,
            norm_k: src.load_f32_dev(&format!("{bfl}.txt_attn.norm.key_norm.scale"))?,
            ff_in: src.load_linear_gpu(&format!("{bfl}.txt_mlp.0.weight"), None, fmt)?,
            ff_out: src.load_linear_gpu(&format!("{bfl}.txt_mlp.2.weight"), None, fmt)?,
        };
        Ok((img, txt))
    } else {
        let dif = format!("transformer_blocks.{i}");
        let img = Flux3Block {
            to_q: src.load_linear_gpu(&format!("{dif}.attn.to_q.weight"), None, fmt)?,
            to_k: src.load_linear_gpu(&format!("{dif}.attn.to_k.weight"), None, fmt)?,
            to_v: src.load_linear_gpu(&format!("{dif}.attn.to_v.weight"), None, fmt)?,
            to_out: src.load_linear_gpu(&format!("{dif}.attn.to_out.0.weight"), None, fmt)?,
            norm_q: src.load_f32_dev(&format!("{dif}.attn.norm_q.weight"))?,
            norm_k: src.load_f32_dev(&format!("{dif}.attn.norm_k.weight"))?,
            ff_in: src.load_linear_gpu(&format!("{dif}.ff.linear_in.weight"), None, fmt)?,
            ff_out: src.load_linear_gpu(&format!("{dif}.ff.linear_out.weight"), None, fmt)?,
        };
        let txt = Flux3Block {
            to_q: src.load_linear_gpu(&format!("{dif}.attn.add_q_proj.weight"), None, fmt)?,
            to_k: src.load_linear_gpu(&format!("{dif}.attn.add_k_proj.weight"), None, fmt)?,
            to_v: src.load_linear_gpu(&format!("{dif}.attn.add_v_proj.weight"), None, fmt)?,
            to_out: src.load_linear_gpu(&format!("{dif}.attn.to_add_out.weight"), None, fmt)?,
            norm_q: src.load_f32_dev(&format!("{dif}.attn.norm_added_q.weight"))?,
            norm_k: src.load_f32_dev(&format!("{dif}.attn.norm_added_k.weight"))?,
            ff_in: src.load_linear_gpu(&format!("{dif}.ff_context.linear_in.weight"), None, fmt)?,
            ff_out: src.load_linear_gpu(&format!("{dif}.ff_context.linear_out.weight"), None, fmt)?,
        };
        Ok((img, txt))
    }
}

fn load_flux2_single_block(src: &WeightSource, i: usize, dim: usize, mlp_dim: usize, fmt: LinearFormat) -> Result<Flux3Block> {
    let bfl = format!("single_blocks.{i}");
    if src.has_tensor(&format!("{bfl}.linear1.weight")) {
        let l1 = format!("{bfl}.linear1.weight");
        let l2 = format!("{bfl}.linear2.weight");
        Ok(Flux3Block {
            to_q: src.load_linear_gpu_sliced(&l1, None, fmt, Some(&[0..dim]), None, false)?,
            to_k: src.load_linear_gpu_sliced(&l1, None, fmt, Some(&[dim..2 * dim]), None, false)?,
            to_v: src.load_linear_gpu_sliced(&l1, None, fmt, Some(&[2 * dim..3 * dim]), None, false)?,
            to_out: src.load_linear_gpu_sliced(&l2, None, fmt, None, Some(0..dim), false)?,
            norm_q: src.load_f32_dev(&format!("{bfl}.norm.query_norm.scale"))?,
            norm_k: src.load_f32_dev(&format!("{bfl}.norm.key_norm.scale"))?,
            ff_in: src.load_linear_gpu_sliced(&l1, None, fmt, Some(&[3 * dim..3 * dim + 2 * mlp_dim]), None, false)?,
            ff_out: src.load_linear_gpu_sliced(&l2, None, fmt, None, Some(dim..dim + mlp_dim), false)?,
        })
    } else {
        let dif = format!("single_transformer_blocks.{i}");
        let l1 = format!("{dif}.attn.to_qkv_mlp_proj.weight");
        let l2 = format!("{dif}.attn.to_out.weight");
        Ok(Flux3Block {
            to_q: src.load_linear_gpu_sliced(&l1, None, fmt, Some(&[0..dim]), None, false)?,
            to_k: src.load_linear_gpu_sliced(&l1, None, fmt, Some(&[dim..2 * dim]), None, false)?,
            to_v: src.load_linear_gpu_sliced(&l1, None, fmt, Some(&[2 * dim..3 * dim]), None, false)?,
            to_out: src.load_linear_gpu_sliced(&l2, None, fmt, None, Some(0..dim), false)?,
            norm_q: src.load_f32_dev(&format!("{dif}.attn.norm_q.weight"))?,
            norm_k: src.load_f32_dev(&format!("{dif}.attn.norm_k.weight"))?,
            ff_in: src.load_linear_gpu_sliced(&l1, None, fmt, Some(&[3 * dim..3 * dim + 2 * mlp_dim]), None, false)?,
            ff_out: src.load_linear_gpu_sliced(&l2, None, fmt, None, Some(dim..dim + mlp_dim), false)?,
        })
    }
}

impl Flux3DiT {
    pub fn load(path: &Path, prefer_q4: bool) -> Result<Self> {
        Self::load_with_lora(path, prefer_q4, None)
    }

    pub fn load_with_lora(path: &Path, prefer_q4: bool, lora_spec: Option<&str>) -> Result<Self> {
        let src = WeightSource::open_with_lora_spec(path, lora_spec)?;
        let cfg = Flux3Config::from_source(&src)?;
        let fmt = if prefer_q4 && !src.is_gguf() { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let small_fmt = LinearFormat::Bf16;
        let dim = cfg.inner_dim();
        let mlp_dim = cfg.mlp_inner_dim();

        let x_emb_img = src.load_linear_first_of(
            &["x_embedders.image.weight", "emb_in.image.weight", "img_in.weight", "x_embedder.weight"],
            &[],
            small_fmt,
        )?;
        let x_emb_cond = if cfg.arch == FluxArch::Flux3
            && src.first_existing(&["x_embedders.image_cond.weight", "emb_in.image_cond.weight"]).is_some()
        {
            Some(src.load_linear_first_of(
                &["x_embedders.image_cond.weight", "emb_in.image_cond.weight"],
                &[],
                small_fmt,
            )?)
        } else {
            None
        };
        let ctx_emb = src.load_linear_first_of(
            &["context_embedder.weight", "txt_in.weight"],
            &[],
            fmt,
        )?;
        let time_emb = TimestepEmbedder {
            linear_1: src.load_linear_first_of(
                &[
                    "timestep_embedder.linear_1.weight",
                    "time_in.in_layer.weight",
                    "time_guidance_embed.timestep_embedder.linear_1.weight",
                ],
                &[],
                LinearFormat::F32,
            )?,
            linear_2: src.load_linear_first_of(
                &[
                    "timestep_embedder.linear_2.weight",
                    "time_in.out_layer.weight",
                    "time_guidance_embed.timestep_embedder.linear_2.weight",
                ],
                &[],
                LinearFormat::F32,
            )?,
        };
        let target_time_emb = if cfg.flow_map {
            Some(TimestepEmbedder {
                linear_1: src.load_linear_first_of(
                    &["target_timestep_embedder.linear_1.weight", "ref_time_in.in_layer.weight"],
                    &[],
                    LinearFormat::F32,
                )?,
                linear_2: src.load_linear_first_of(
                    &["target_timestep_embedder.linear_2.weight", "ref_time_in.out_layer.weight"],
                    &[],
                    LinearFormat::F32,
                )?,
            })
        } else {
            None
        };
        let guidance_emb = if cfg.has_guidance_embed {
            Some(TimestepEmbedder {
                linear_1: src.load_linear_first_of(
                    &["guidance_in.in_layer.weight", "time_guidance_embed.guidance_embedder.linear_1.weight"],
                    &[],
                    LinearFormat::F32,
                )?,
                linear_2: src.load_linear_first_of(
                    &["guidance_in.out_layer.weight", "time_guidance_embed.guidance_embedder.linear_2.weight"],
                    &[],
                    LinearFormat::F32,
                )?,
            })
        } else {
            None
        };

        let (
            early_mod_img,
            early_mod_cond,
            early_mod_txt,
            single_mod_img,
            single_mod_cond,
            single_mod_txt,
            img_blocks,
            cond_blocks,
            txt_blocks,
            single_blocks,
            norm_out_lin,
            proj_out,
        ) = if cfg.arch == FluxArch::Flux2 {
            let em_i = src.load_linear_first_of(
                &["double_stream_modulation_img.lin.weight", "double_stream_modulation_img.linear.weight"],
                &[],
                LinearFormat::F32,
            )?;
            let em_t = src.load_linear_first_of(
                &["double_stream_modulation_txt.lin.weight", "double_stream_modulation_txt.linear.weight"],
                &[],
                LinearFormat::F32,
            )?;
            let sm = src.load_linear_first_of(
                &["single_stream_modulation.lin.weight", "single_stream_modulation.linear.weight"],
                &[],
                LinearFormat::F32,
            )?;
            let mut ib = Vec::with_capacity(cfg.num_layers);
            let mut tb = Vec::with_capacity(cfg.num_layers);
            for i in 0..cfg.num_layers {
                let (im, tx) = load_flux2_double_pair(&src, i, dim, fmt)?;
                ib.push(im);
                tb.push(tx);
            }
            let mut sb = Vec::with_capacity(cfg.num_single_layers);
            for i in 0..cfg.num_single_layers {
                sb.push(load_flux2_single_block(&src, i, dim, mlp_dim, fmt)?);
            }
            let no = if src.has_tensor("norm_out.linear.weight") {
                src.load_linear_gpu("norm_out.linear.weight", None, LinearFormat::F32)?
            } else {
                src.load_linear_swapped_halves("final_layer.adaLN_modulation.1.weight", LinearFormat::F32)?
            };
            let po = src.load_linear_first_of(&["proj_out.weight", "final_layer.linear.weight"], &[], small_fmt)?;
            (em_i, None, em_t, sm, None, None, ib, Vec::new(), tb, sb, no, po)
        } else {
            let em_i = src.load_linear_first_of(
                &["early_stream_modulations.image.linear.weight", "early_stream_modulations.image.lin.weight"],
                &[],
                LinearFormat::F32,
            )?;
            let em_c = if src
                .first_existing(&[
                    "early_stream_modulations.image_cond.linear.weight",
                    "early_stream_modulations.image_cond.lin.weight",
                ])
                .is_some()
            {
                Some(src.load_linear_first_of(
                    &[
                        "early_stream_modulations.image_cond.linear.weight",
                        "early_stream_modulations.image_cond.lin.weight",
                    ],
                    &[],
                    LinearFormat::F32,
                )?)
            } else {
                None
            };
            let em_t = src.load_linear_first_of(
                &["early_stream_modulations.txt.linear.weight", "early_stream_modulations.txt.lin.weight"],
                &[],
                LinearFormat::F32,
            )?;
            let sm_i = src.load_linear_first_of(
                &["single_stream_modulations.image.linear.weight", "single_stream_modulations.image.lin.weight"],
                &[],
                LinearFormat::F32,
            )?;
            let sm_c = if src
                .first_existing(&[
                    "single_stream_modulations.image_cond.linear.weight",
                    "single_stream_modulations.image_cond.lin.weight",
                ])
                .is_some()
            {
                Some(src.load_linear_first_of(
                    &[
                        "single_stream_modulations.image_cond.linear.weight",
                        "single_stream_modulations.image_cond.lin.weight",
                    ],
                    &[],
                    LinearFormat::F32,
                )?)
            } else {
                None
            };
            let sm_t = Some(src.load_linear_first_of(
                &["single_stream_modulations.txt.linear.weight", "single_stream_modulations.txt.lin.weight"],
                &[],
                LinearFormat::F32,
            )?);
            let mut ib = Vec::with_capacity(cfg.num_layers);
            let mut cb = Vec::with_capacity(cfg.num_layers);
            let mut tb = Vec::with_capacity(cfg.num_layers);
            for i in 0..cfg.num_layers {
                ib.push(load_block(&src, &format!("mode_blocks.image.{i}"), &format!("content_mode_blocks.image.{i}"), fmt)?);
                if x_emb_cond.is_some() {
                    cb.push(load_block(&src, &format!("mode_blocks.image_cond.{i}"), &format!("content_mode_blocks.image_cond.{i}"), fmt)?);
                }
                tb.push(load_block(&src, &format!("txt_mode_blocks.{i}"), &format!("txt_mode_blocks.{i}"), fmt)?);
            }
            let mut sb = Vec::with_capacity(cfg.num_single_layers);
            for i in 0..cfg.num_single_layers {
                sb.push(load_block(&src, &format!("single_transformer_blocks.{i}"), &format!("single_blocks.{i}"), fmt)?);
            }
            let no = if src.has_tensor("norm_out.linear.weight") {
                src.load_linear_gpu("norm_out.linear.weight", None, LinearFormat::F32)?
            } else {
                src.load_linear_swapped_halves("final_layer.image.adaLN_modulation.1.weight", LinearFormat::F32)?
            };
            let po = src.load_linear_first_of(&["proj_out.weight", "final_layer.image.linear.weight"], &[], small_fmt)?;
            (em_i, em_c, em_t, sm_i, sm_c, sm_t, ib, cb, tb, sb, no, po)
        };

        let mut stream: HipStream = std::ptr::null_mut();
        unsafe {
            let rc = rad_hip::hipStreamCreate(&mut stream);
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipStreamCreate failed rc={rc}");
            }
        }

        let init_cap = 1280usize;
        let max_q8_dim = dim.max(mlp_dim).max(cfg.joint_attention_dim);
        let early_mod_mult = if cfg.arch == FluxArch::Flux2 { 6 } else { 3 };

        let mut buf_tsin = dev_alloc(cfg.timestep_channels * 4)?;
        let mut buf_th = dev_alloc(dim * 4)?;
        let mut buf_zero_temb_base = dev_alloc(dim * 4)?;
        let buf_xq = dev_alloc(init_cap * (max_q8_dim / 32) * 40)?;
        time_emb.forward(
            stream,
            0.0,
            cfg.timestep_channels,
            &mut buf_tsin,
            &mut buf_th,
            &mut buf_zero_temb_base,
            buf_xq.ptr,
        )?;
        unsafe { rad_hip::hipStreamSynchronize(stream) };

        Ok(Self {
            x_emb_img,
            x_emb_cond,
            ctx_emb,
            time_emb,
            target_time_emb,
            guidance_emb,
            early_mod_img,
            early_mod_cond,
            early_mod_txt,
            single_mod_img,
            single_mod_cond,
            single_mod_txt,
            img_blocks,
            cond_blocks,
            txt_blocks,
            single_blocks,
            norm_out_lin,
            proj_out,
            stream,
            buf_tsin,
            buf_th,
            buf_img_temb: dev_alloc(dim * 4)?,
            buf_zero_temb_base,
            buf_zero_temb: dev_alloc(dim * 4)?,
            buf_tgt_temb: dev_alloc(dim * 4)?,
            buf_img_temb_act: dev_alloc(dim * 4)?,
            buf_zero_temb_act: dev_alloc(dim * 4)?,
            buf_mod_img_e: dev_alloc(dim * early_mod_mult * 4)?,
            buf_mod_cond_e: dev_alloc(dim * 3 * 4)?,
            buf_mod_txt_e: dev_alloc(dim * early_mod_mult * 4)?,
            buf_mod_img_s: dev_alloc(dim * 3 * 4)?,
            buf_mod_cond_s: dev_alloc(dim * 3 * 4)?,
            buf_mod_txt_s: dev_alloc(dim * 3 * 4)?,
            buf_norm_out_mod: dev_alloc(dim * 2 * 4)?,
            scratch_cap: init_cap,
            buf_states: dev_alloc(init_cap * dim * 4)?,
            buf_norm: dev_alloc(init_cap * dim * 4)?,
            buf_q: dev_alloc(init_cap * dim * 4)?,
            buf_k: dev_alloc(init_cap * dim * 4)?,
            buf_v: dev_alloc(init_cap * dim * 4)?,
            buf_attn: dev_alloc(init_cap * dim * 4)?,
            buf_ff_in: dev_alloc(init_cap * mlp_dim * 2 * 4)?,
            buf_ff_act: dev_alloc(init_cap * mlp_dim * 4)?,
            buf_xq,
            buf_txt_ctx_cache: dev_alloc(512 * dim * 4)?,
            txt_ctx_cache_key: None,
            buf_txt_blk_cache: dev_alloc(512 * dim * 4)?,
            txt_blk_cache_key: None,
            txt_cache_cap: 512,
            step_graph: None,
            step_graph_warmed: None,
            step_graph_failed: false,
            cache_mode: DitCacheMode::from_env(),
            cache_fb_thresh: std::env::var("RAD_DIT_FBCACHE_THRESH")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.08f32),
            cache_configured_steps: None,
            cache_branches: Vec::new(),
            cfg,
        })
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<()> {
        if seq_len <= self.scratch_cap {
            return Ok(());
        }
        self.step_graph = None;
        self.step_graph_warmed = None;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let max_q8_dim = dim.max(mlp_dim).max(self.cfg.joint_attention_dim);
        let empty = || DevBuf { ptr: std::ptr::null_mut(), len: 0 };
        self.buf_states = empty();
        self.buf_norm = empty();
        self.buf_q = empty();
        self.buf_k = empty();
        self.buf_v = empty();
        self.buf_attn = empty();
        self.buf_ff_in = empty();
        self.buf_ff_act = empty();
        self.buf_xq = empty();
        self.scratch_cap = 0;
        self.buf_states = dev_alloc(seq_len * dim * 4)?;
        self.buf_norm = dev_alloc(seq_len * dim * 4)?;
        self.buf_q = dev_alloc(seq_len * dim * 4)?;
        self.buf_k = dev_alloc(seq_len * dim * 4)?;
        self.buf_v = dev_alloc(seq_len * dim * 4)?;
        self.buf_attn = dev_alloc(seq_len * dim * 4)?;
        self.buf_ff_in = dev_alloc(seq_len * mlp_dim * 2 * 4)?;
        self.buf_ff_act = dev_alloc(seq_len * mlp_dim * 4)?;
        self.buf_xq = dev_alloc(seq_len * (max_q8_dim / 32) * 40)?;
        self.txt_ctx_cache_key = None;
        self.txt_blk_cache_key = None;
        self.scratch_cap = seq_len;
        Ok(())
    }

    fn run_block_body(
        stream: HipStream,
        blk: &Flux3Block,
        norm_ptr: *const f32,
        cos_ptr: *const f32,
        sin_ptr: *const f32,
        seq_len: usize,
        dim: usize,
        mlp_dim: usize,
        n_head: usize,
        dh: usize,
        eps: f32,
        q: *mut f32,
        k: *mut f32,
        v: *mut f32,
        attn: *mut f32,
        attn_proj: *mut f32,
        ff_in: *mut f32,
        ff_act: *mut f32,
        ff_out: *mut f32,
        xq: *mut core::ffi::c_void,
        xq_ready: bool,
    ) -> Result<()> {
        if !xq_ready {
            unsafe {
                ops::rad_quantize_q8_1(stream, norm_ptr, xq, dim as i32, seq_len as i32);
            }
        }
        blk.to_q.matmul_prequant(stream, xq, norm_ptr, q, seq_len)?;
        blk.to_k.matmul_prequant(stream, xq, norm_ptr, k, seq_len)?;
        blk.to_v.matmul_prequant(stream, xq, norm_ptr, v, seq_len)?;
        blk.ff_in.matmul_prequant(stream, xq, norm_ptr, ff_in, seq_len)?;

        unsafe {
            ops_ext::rad_flux_qk_norm_rope(
                stream,
                q,
                k,
                blk.norm_q.ptr as *const f32,
                blk.norm_k.ptr as *const f32,
                cos_ptr,
                sin_ptr,
                seq_len as i32,
                n_head as i32,
                dh as i32,
                eps,
            );
            ops_ext::rad_flux_bidir_attn(
                stream,
                q,
                k,
                v,
                attn,
                seq_len as i32,
                n_head as i32,
                dh as i32,
            );
        }
        blk.to_out.matmul(stream, attn, xq, attn_proj, seq_len)?;

        let need_q8 = matches!(blk.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
        unsafe {
            ops_ext::rad_flux_swiglu_split(
                stream,
                ff_in,
                ff_act,
                xq,
                mlp_dim as i32,
                seq_len as i32,
                need_q8,
            );
        }
        if need_q8 != 0 {
            blk.ff_out.matmul_prequant(stream, xq, ff_act, ff_out, seq_len)?;
        } else {
            blk.ff_out.matmul(stream, ff_act, xq, ff_out, seq_len)?;
        }
        Ok(())
    }

    fn enqueue_flux3_cached(
        &self,
        s: HipStream,
        d_img_in: &DevBuf,
        img_len: usize,
        txt_len: usize,
        d_cond_in: Option<(&DevBuf, usize)>,
        static_txt_blocks: bool,
        d_txt_cos: &DevBuf,
        d_txt_sin: &DevBuf,
        d_img_cos: &DevBuf,
        d_img_sin: &DevBuf,
        d_cond_cos: Option<&DevBuf>,
        d_cond_sin: Option<&DevBuf>,
        d_joint_cos: &DevBuf,
        d_joint_sin: &DevBuf,
        d_out_ptr: *mut f32,
    ) -> Result<()> {
        let cond_len = d_cond_in.map(|(_, l)| l).unwrap_or(0);
        let total_len = txt_len + img_len + cond_len;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        self.early_mod_img.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_img_e.ptr as *mut f32, 1)?;
        self.single_mod_img.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_img_s.ptr as *mut f32, 1)?;
        self.early_mod_txt.matmul(s, self.buf_zero_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_txt_e.ptr as *mut f32, 1)?;
        if let Some(ref sm_t) = self.single_mod_txt {
            sm_t.matmul(s, self.buf_zero_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_txt_s.ptr as *mut f32, 1)?;
        }
        if cond_len > 0 {
            if let Some(ref em) = self.early_mod_cond {
                em.matmul(s, self.buf_zero_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_cond_e.ptr as *mut f32, 1)?;
            }
            if let Some(ref sm) = self.single_mod_cond {
                sm.matmul(s, self.buf_zero_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_cond_s.ptr as *mut f32, 1)?;
            }
        }
        self.norm_out_lin.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_norm_out_mod.ptr as *mut f32, 1)?;

        let txt_ptr = self.buf_states.ptr as *mut f32;
        let img_ptr = unsafe { txt_ptr.add(txt_len * dim) };
        let cond_ptr = unsafe { img_ptr.add(img_len * dim) };
        let fused_q8 = dit_fused_q8_enabled(dim, false);
        let fused_q8_single = dit_fused_q8_enabled(dim, true);

        if static_txt_blocks {
            let rc = unsafe {
                rad_hip::hipMemcpyAsync(
                    txt_ptr as *mut core::ffi::c_void,
                    self.buf_txt_blk_cache.ptr,
                    txt_len * dim * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    s,
                )
            };
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipMemcpyAsync txt_blk_cache failed rc={rc}");
            }
        } else {
            let rc = unsafe {
                rad_hip::hipMemcpyAsync(
                    txt_ptr as *mut core::ffi::c_void,
                    self.buf_txt_ctx_cache.ptr,
                    txt_len * dim * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    s,
                )
            };
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipMemcpyAsync txt_ctx_cache failed rc={rc}");
            }
            let txt_gate_e = unsafe { (self.buf_mod_txt_e.ptr as *const f32).add(2 * dim) };
            for blk in &self.txt_blocks {
                unsafe {
                    if fused_q8 {
                        ops_ext::rad_flux_adaln_mod_q8(s, txt_ptr, self.buf_mod_txt_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, txt_len as i32, eps, 0, 1);
                    } else {
                        ops_ext::rad_flux_adaln_mod(s, txt_ptr, self.buf_mod_txt_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0);
                    }
                }
                Self::run_block_body(
                    s, blk, self.buf_norm.ptr as *const f32,
                    d_txt_cos.ptr as *const f32, d_txt_sin.ptr as *const f32,
                    txt_len, dim, mlp_dim, n_head, dh, eps,
                    self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, self.buf_v.ptr as *mut f32,
                    self.buf_attn.ptr as *mut f32, self.buf_q.ptr as *mut f32,
                    self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                    self.buf_xq.ptr, fused_q8,
                )?;
                unsafe {
                    ops_ext::rad_flux_gated_res_add(s, txt_ptr, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, txt_gate_e, dim as i32, txt_len as i32);
                }
            }
        }

        self.x_emb_img.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, img_ptr, img_len)?;
        if let (Some((c_in, c_len)), Some(ref x_cond)) = (d_cond_in, &self.x_emb_cond) {
            x_cond.matmul(s, c_in.ptr as *const f32, self.buf_xq.ptr, cond_ptr, c_len)?;
        }

        let q8_row_b = (dim / 32) * 40;
        let img_gate_e = unsafe { (self.buf_mod_img_e.ptr as *const f32).add(2 * dim) };
        for blk in &self.img_blocks {
            unsafe {
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, img_ptr, self.buf_mod_img_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, img_len as i32, eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, img_ptr, self.buf_mod_img_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 0);
                }
            }
            Self::run_block_body(
                s, blk, self.buf_norm.ptr as *const f32,
                d_img_cos.ptr as *const f32, d_img_sin.ptr as *const f32,
                img_len, dim, mlp_dim, n_head, dh, eps,
                self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, self.buf_v.ptr as *mut f32,
                self.buf_attn.ptr as *mut f32, self.buf_q.ptr as *mut f32,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                self.buf_xq.ptr, fused_q8,
            )?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, img_ptr, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, img_gate_e, dim as i32, img_len as i32);
            }
        }

        if cond_len > 0 {
            if let (Some(c_cos), Some(c_sin)) = (d_cond_cos, d_cond_sin) {
                let cond_gate_e = unsafe { (self.buf_mod_cond_e.ptr as *const f32).add(2 * dim) };
                for blk in &self.cond_blocks {
                    unsafe {
                        if fused_q8 {
                            ops_ext::rad_flux_adaln_mod_q8(s, cond_ptr, self.buf_mod_cond_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, cond_len as i32, eps, 0, 1);
                        } else {
                            ops_ext::rad_flux_adaln_mod(s, cond_ptr, self.buf_mod_cond_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, cond_len as i32, eps, 0);
                        }
                    }
                    Self::run_block_body(
                        s, blk, self.buf_norm.ptr as *const f32,
                        c_cos.ptr as *const f32, c_sin.ptr as *const f32,
                        cond_len, dim, mlp_dim, n_head, dh, eps,
                        self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, self.buf_v.ptr as *mut f32,
                        self.buf_attn.ptr as *mut f32, self.buf_q.ptr as *mut f32,
                        self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                        self.buf_xq.ptr, fused_q8,
                    )?;
                    unsafe {
                        ops_ext::rad_flux_gated_res_add(s, cond_ptr, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, cond_gate_e, dim as i32, cond_len as i32);
                    }
                }
            }
        }

        let txt_gate_s = unsafe { (self.buf_mod_txt_s.ptr as *const f32).add(2 * dim) };
        let img_gate_s = unsafe { (self.buf_mod_img_s.ptr as *const f32).add(2 * dim) };
        let cond_gate_s = unsafe { (self.buf_mod_cond_s.ptr as *const f32).add(2 * dim) };
        let norm_txt_ptr = self.buf_norm.ptr as *mut f32;
        let norm_img_ptr = unsafe { norm_txt_ptr.add(txt_len * dim) };
        let norm_cond_ptr = unsafe { norm_img_ptr.add(img_len * dim) };
        let xq_txt_ptr = self.buf_xq.ptr;
        let xq_img_ptr = unsafe { (self.buf_xq.ptr as *mut u8).add(txt_len * q8_row_b) as *mut core::ffi::c_void };
        let xq_cond_ptr = unsafe { (self.buf_xq.ptr as *mut u8).add((txt_len + img_len) * q8_row_b) as *mut core::ffi::c_void };
        let attn_txt_ptr = self.buf_q.ptr as *const f32;
        let attn_img_ptr = unsafe { attn_txt_ptr.add(txt_len * dim) };
        let attn_cond_ptr = unsafe { attn_img_ptr.add(img_len * dim) };
        let ff_txt_ptr = self.buf_k.ptr as *const f32;
        let ff_img_ptr = unsafe { ff_txt_ptr.add(txt_len * dim) };
        let ff_cond_ptr = unsafe { ff_img_ptr.add(img_len * dim) };

        for blk in &self.single_blocks {
            unsafe {
                if fused_q8_single {
                    ops_ext::rad_flux_adaln_mod_q8(s, txt_ptr, self.buf_mod_txt_s.ptr as *const f32, norm_txt_ptr, xq_txt_ptr, dim as i32, txt_len as i32, eps, 0, 2);
                    ops_ext::rad_flux_adaln_mod_q8(s, img_ptr, self.buf_mod_img_s.ptr as *const f32, norm_img_ptr, xq_img_ptr, dim as i32, img_len as i32, eps, 0, 2);
                    if cond_len > 0 {
                        ops_ext::rad_flux_adaln_mod_q8(s, cond_ptr, self.buf_mod_cond_s.ptr as *const f32, norm_cond_ptr, xq_cond_ptr, dim as i32, cond_len as i32, eps, 0, 2);
                    }
                } else {
                    ops_ext::rad_flux_adaln_mod(s, txt_ptr, self.buf_mod_txt_s.ptr as *const f32, norm_txt_ptr, dim as i32, txt_len as i32, eps, 0);
                    ops_ext::rad_flux_adaln_mod(s, img_ptr, self.buf_mod_img_s.ptr as *const f32, norm_img_ptr, dim as i32, img_len as i32, eps, 0);
                    if cond_len > 0 {
                        ops_ext::rad_flux_adaln_mod(s, cond_ptr, self.buf_mod_cond_s.ptr as *const f32, norm_cond_ptr, dim as i32, cond_len as i32, eps, 0);
                    }
                }
            }
            Self::run_block_body(
                s, blk, self.buf_norm.ptr as *const f32,
                d_joint_cos.ptr as *const f32, d_joint_sin.ptr as *const f32,
                total_len, dim, mlp_dim, n_head, dh, eps,
                self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, self.buf_v.ptr as *mut f32,
                self.buf_attn.ptr as *mut f32, self.buf_q.ptr as *mut f32,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                self.buf_xq.ptr, fused_q8_single,
            )?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, txt_ptr, attn_txt_ptr, ff_txt_ptr, txt_gate_s, dim as i32, txt_len as i32);
                ops_ext::rad_flux_gated_res_add(s, img_ptr, attn_img_ptr, ff_img_ptr, img_gate_s, dim as i32, img_len as i32);
                if cond_len > 0 {
                    ops_ext::rad_flux_gated_res_add(s, cond_ptr, attn_cond_ptr, ff_cond_ptr, cond_gate_s, dim as i32, cond_len as i32);
                }
            }
        }

        unsafe {
            ops_ext::rad_flux_adaln_mod(s, img_ptr, self.buf_norm_out_mod.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 1);
        }
        self.proj_out.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out_ptr, img_len)?;
        Ok(())
    }

    pub fn configure_step_cache(&mut self, total_steps: usize) {
        self.cache_configured_steps = Some(total_steps);
        self.cache_branches.clear();
    }

    fn branch_slot_index(&mut self, branch_key: usize) -> usize {
        if let Some(pos) = self.cache_branches.iter().position(|b| b.meta.branch_key == branch_key) {
            return pos;
        }
        if self.cache_branches.len() >= 2 {
            self.cache_branches.remove(0);
        }
        self.cache_branches.push(DitGpuBranchHist::new(branch_key, self.cache_fb_thresh));
        self.cache_branches.len() - 1
    }

    pub fn forward(
        &mut self,
        d_img_in: &DevBuf,
        img_len: usize,
        d_txt_in: &DevBuf,
        txt_len: usize,
        d_cond_in: Option<(&DevBuf, usize)>,
        timestep: f32,
        target_timestep: Option<f32>,
        guidance_scale: f32,
        d_txt_cos: &DevBuf,
        d_txt_sin: &DevBuf,
        d_img_cos: &DevBuf,
        d_img_sin: &DevBuf,
        d_cond_cos: Option<&DevBuf>,
        d_cond_sin: Option<&DevBuf>,
        d_joint_cos: &DevBuf,
        d_joint_sin: &DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<()> {
        let out_elems = img_len * self.cfg.in_channels;
        let step_cache_eligible = !self.cfg.flow_map && target_timestep.is_none() && self.cache_mode != DitCacheMode::Off;
        let branch_idx = if step_cache_eligible {
            let bidx = self.branch_slot_index(d_txt_in.ptr as usize);
            let cur_sin = sinusoidal_timestep_embed(timestep * 1000.0, self.cfg.timestep_channels);
            let fb_delta = if !self.cache_branches[bidx].prev_temb.is_empty() {
                Some(fbcache_rel_l1_delta(&cur_sin, &self.cache_branches[bidx].prev_temb))
            } else {
                None
            };
            let decision = self.cache_branches[bidx].meta.decide_step(
                timestep,
                self.cache_mode,
                self.cfg.flow_map,
                target_timestep.is_some(),
                self.cache_configured_steps,
                fb_delta,
            );
            self.cache_branches[bidx].prev_temb = cur_sin;
            let s = self.stream;
            match decision {
                DitStepDecision::TaylorExtrapolate(weights) => {
                    if self.cache_branches[bidx].apply_taylor_dev(s, d_out, out_elems, weights).is_ok() {
                        return Ok(());
                    }
                }
                DitStepDecision::FbReuse => {
                    if self.cache_branches[bidx].apply_fbreuse_dev(s, d_out, out_elems).is_ok() {
                        return Ok(());
                    }
                }
                DitStepDecision::Compute => {}
            }
            Some(bidx)
        } else {
            None
        };
        let res = if self.cfg.arch == FluxArch::Flux2 {
            self.forward_flux2(
                d_img_in, img_len, d_txt_in, txt_len, d_cond_in, timestep, guidance_scale,
                d_txt_cos, d_txt_sin, d_joint_cos, d_joint_sin, d_out,
            )
        } else {
            self.forward_flux3_inner(
                d_img_in, img_len, d_txt_in, txt_len, d_cond_in, timestep, target_timestep, guidance_scale,
                d_txt_cos, d_txt_sin, d_img_cos, d_img_sin, d_cond_cos, d_cond_sin, d_joint_cos, d_joint_sin, d_out,
            )
        };
        res?;
        if let Some(bidx) = branch_idx {
            let eff = self.cache_branches[bidx].meta.effective_mode(
                self.cache_mode,
                self.cfg.flow_map,
                target_timestep.is_some(),
                self.cache_configured_steps,
            );
            if eff != DitCacheMode::Off || self.cache_branches[bidx].meta.step_idx <= 3 {
                let s = self.stream;
                let _ = self.cache_branches[bidx].push_computed_dev(s, d_out, out_elems, timestep);
            }
        }
        Ok(())
    }

    fn forward_flux3_inner(
        &mut self,
        d_img_in: &DevBuf,
        img_len: usize,
        d_txt_in: &DevBuf,
        txt_len: usize,
        d_cond_in: Option<(&DevBuf, usize)>,
        timestep: f32,
        target_timestep: Option<f32>,
        _guidance_scale: f32,
        d_txt_cos: &DevBuf,
        d_txt_sin: &DevBuf,
        d_img_cos: &DevBuf,
        d_img_sin: &DevBuf,
        d_cond_cos: Option<&DevBuf>,
        d_cond_sin: Option<&DevBuf>,
        d_joint_cos: &DevBuf,
        d_joint_sin: &DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<()> {
        let cond_len = d_cond_in.map(|(_, l)| l).unwrap_or(0);
        let total_len = txt_len + img_len + cond_len;
        self.ensure_scratch(total_len)?;

        let s = self.stream;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        self.time_emb.forward(
            s,
            timestep * 1000.0,
            self.cfg.timestep_channels,
            &mut self.buf_tsin,
            &mut self.buf_th,
            &mut self.buf_img_temb,
            self.buf_xq.ptr,
        )?;
        let zero_src = if let (Some(ref tgt_emb), Some(tgt_t)) = (&self.target_time_emb, target_timestep) {
            tgt_emb.forward(
                s,
                tgt_t * 1000.0,
                self.cfg.timestep_channels,
                &mut self.buf_tsin,
                &mut self.buf_th,
                &mut self.buf_tgt_temb,
                self.buf_xq.ptr,
            )?;
            unsafe {
                ops::rad_vec_add(
                    s,
                    self.buf_img_temb.ptr as *const f32,
                    self.buf_tgt_temb.ptr as *const f32,
                    self.buf_img_temb.ptr as *mut f32,
                    dim as i32,
                );
                ops::rad_vec_add(
                    s,
                    self.buf_zero_temb_base.ptr as *const f32,
                    self.buf_tgt_temb.ptr as *const f32,
                    self.buf_zero_temb.ptr as *mut f32,
                    dim as i32,
                );
            }
            self.buf_zero_temb.ptr as *const f32
        } else {
            self.buf_zero_temb_base.ptr as *const f32
        };
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_img_temb.ptr as *const f32, self.buf_img_temb_act.ptr as *mut f32, dim as i32);
            ops_ext::rad_flux_silu(s, zero_src, self.buf_zero_temb_act.ptr as *mut f32, dim as i32);
        }

        let txt_key = (d_txt_in.ptr as usize, txt_len);
        let static_txt_blocks = target_timestep.is_none();
        let cache_ready = if static_txt_blocks {
            self.txt_blk_cache_key == Some(txt_key)
        } else {
            self.txt_ctx_cache_key == Some(txt_key)
        };
        let gkey = (
            [
                d_img_in.ptr as usize, img_len, txt_len,
                d_cond_in.map(|(b, _)| b.ptr as usize).unwrap_or(0), cond_len,
                d_txt_cos.ptr as usize, d_txt_sin.ptr as usize,
                d_img_cos.ptr as usize, d_img_sin.ptr as usize,
                d_cond_cos.map(|b| b.ptr as usize).unwrap_or(0),
                d_cond_sin.map(|b| b.ptr as usize).unwrap_or(0),
                d_joint_cos.ptr as usize, d_joint_sin.ptr as usize,
                d_out.ptr as usize,
            ],
            static_txt_blocks,
        );
        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        if !cfg!(target_os = "macos") && !no_graph && !self.step_graph_failed && cache_ready {
            if self.step_graph.as_ref().map(|(k, _)| *k != gkey).unwrap_or(false) {
                self.step_graph = None;
            }
            if self.step_graph.is_none() {
                if self.step_graph_warmed != Some(gkey) {
                    self.step_graph_warmed = Some(gkey);
                    return self.enqueue_flux3_cached(
                        s, d_img_in, img_len, txt_len, d_cond_in, static_txt_blocks,
                        d_txt_cos, d_txt_sin, d_img_cos, d_img_sin, d_cond_cos, d_cond_sin,
                        d_joint_cos, d_joint_sin, d_out.ptr as *mut f32,
                    );
                }
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let out_ptr = d_out.ptr as *mut f32;
                let mut cap_ok = false;
                let cap = unsafe {
                    rad_hip::CapturedGraph::capture(|gs| {
                        if self.enqueue_flux3_cached(
                            gs, d_img_in, img_len, txt_len, d_cond_in, static_txt_blocks,
                            d_txt_cos, d_txt_sin, d_img_cos, d_img_sin, d_cond_cos, d_cond_sin,
                            d_joint_cos, d_joint_sin, out_ptr,
                        ).is_ok() {
                            cap_ok = true;
                        }
                    })
                };
                if let (true, Ok(g)) = (cap_ok, cap) {
                    self.step_graph = Some((gkey, g));
                } else {
                    self.step_graph_failed = true;
                }
            }
            if let Some((_, ref g)) = self.step_graph {
                g.launch_on(s).map_err(rad_hip::HipFail)?;
                return Ok(());
            }
        }
        if cache_ready {
            return self.enqueue_flux3_cached(
                s, d_img_in, img_len, txt_len, d_cond_in, static_txt_blocks,
                d_txt_cos, d_txt_sin, d_img_cos, d_img_sin, d_cond_cos, d_cond_sin,
                d_joint_cos, d_joint_sin, d_out.ptr as *mut f32,
            );
        }

        self.early_mod_img.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_img_e.ptr as *mut f32, 1)?;
        self.single_mod_img.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_img_s.ptr as *mut f32, 1)?;
        self.early_mod_txt.matmul(s, self.buf_zero_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_txt_e.ptr as *mut f32, 1)?;
        if let Some(ref sm_t) = self.single_mod_txt {
            sm_t.matmul(s, self.buf_zero_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_txt_s.ptr as *mut f32, 1)?;
        }
        if cond_len > 0 {
            if let Some(ref em) = self.early_mod_cond {
                em.matmul(s, self.buf_zero_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_cond_e.ptr as *mut f32, 1)?;
            }
            if let Some(ref sm) = self.single_mod_cond {
                sm.matmul(s, self.buf_zero_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_cond_s.ptr as *mut f32, 1)?;
            }
        }
        self.norm_out_lin.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_norm_out_mod.ptr as *mut f32, 1)?;

        let txt_ptr = self.buf_states.ptr as *mut f32;
        let img_ptr = unsafe { txt_ptr.add(txt_len * dim) };
        let cond_ptr = unsafe { img_ptr.add(img_len * dim) };
        if static_txt_blocks && self.txt_blk_cache_key == Some(txt_key) {
            let rc = unsafe {
                rad_hip::hipMemcpyAsync(
                    txt_ptr as *mut core::ffi::c_void,
                    self.buf_txt_blk_cache.ptr,
                    txt_len * dim * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    s,
                )
            };
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipMemcpyAsync txt_blk_cache failed rc={rc}");
            }
        } else {
            if self.txt_ctx_cache_key == Some(txt_key) {
                let rc = unsafe {
                    rad_hip::hipMemcpyAsync(
                        txt_ptr as *mut core::ffi::c_void,
                        self.buf_txt_ctx_cache.ptr,
                        txt_len * dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    )
                };
                if rc != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("hipMemcpyAsync txt_ctx_cache failed rc={rc}");
                }
            } else {
                if txt_len > self.txt_cache_cap {
                    let cap = txt_len.next_power_of_two().max(512);
                    self.buf_txt_ctx_cache = dev_alloc(cap * dim * 4)?;
                    self.buf_txt_blk_cache = dev_alloc(cap * dim * 4)?;
                    self.txt_cache_cap = cap;
                    self.txt_ctx_cache_key = None;
                    self.txt_blk_cache_key = None;
                }
                self.ctx_emb.matmul(s, d_txt_in.ptr as *const f32, self.buf_xq.ptr, txt_ptr, txt_len)?;
                let rc = unsafe {
                    rad_hip::hipMemcpyAsync(
                        self.buf_txt_ctx_cache.ptr,
                        txt_ptr as *const core::ffi::c_void,
                        txt_len * dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    )
                };
                if rc == rad_hip::HIP_SUCCESS {
                    self.txt_ctx_cache_key = Some(txt_key);
                }
            }
            let fused_q8 = dit_fused_q8_enabled(dim, false);
            let txt_gate_e = unsafe { (self.buf_mod_txt_e.ptr as *const f32).add(2 * dim) };
            for blk in &self.txt_blocks {
                unsafe {
                    if fused_q8 {
                        ops_ext::rad_flux_adaln_mod_q8(s, txt_ptr, self.buf_mod_txt_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, txt_len as i32, eps, 0, 1);
                    } else {
                        ops_ext::rad_flux_adaln_mod(s, txt_ptr, self.buf_mod_txt_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0);
                    }
                }
                Self::run_block_body(
                    s, blk, self.buf_norm.ptr as *const f32,
                    d_txt_cos.ptr as *const f32, d_txt_sin.ptr as *const f32,
                    txt_len, dim, mlp_dim, n_head, dh, eps,
                    self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, self.buf_v.ptr as *mut f32,
                    self.buf_attn.ptr as *mut f32, self.buf_q.ptr as *mut f32,
                    self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                    self.buf_xq.ptr, fused_q8,
                )?;
                unsafe {
                    ops_ext::rad_flux_gated_res_add(s, txt_ptr, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, txt_gate_e, dim as i32, txt_len as i32);
                }
            }
            if static_txt_blocks {
                let rc = unsafe {
                    rad_hip::hipMemcpyAsync(
                        self.buf_txt_blk_cache.ptr,
                        txt_ptr as *const core::ffi::c_void,
                        txt_len * dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    )
                };
                if rc == rad_hip::HIP_SUCCESS {
                    self.txt_blk_cache_key = Some(txt_key);
                }
            }
        }
        self.x_emb_img.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, img_ptr, img_len)?;
        if let (Some((c_in, c_len)), Some(ref x_cond)) = (d_cond_in, &self.x_emb_cond) {
            x_cond.matmul(s, c_in.ptr as *const f32, self.buf_xq.ptr, cond_ptr, c_len)?;
        }

        let fused_q8 = dit_fused_q8_enabled(dim, false);
        let fused_q8_single = dit_fused_q8_enabled(dim, true);
        let q8_row_b = (dim / 32) * 40;
        let img_gate_e = unsafe { (self.buf_mod_img_e.ptr as *const f32).add(2 * dim) };
        for blk in &self.img_blocks {
            unsafe {
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, img_ptr, self.buf_mod_img_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, img_len as i32, eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, img_ptr, self.buf_mod_img_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 0);
                }
            }
            Self::run_block_body(
                s, blk, self.buf_norm.ptr as *const f32,
                d_img_cos.ptr as *const f32, d_img_sin.ptr as *const f32,
                img_len, dim, mlp_dim, n_head, dh, eps,
                self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, self.buf_v.ptr as *mut f32,
                self.buf_attn.ptr as *mut f32, self.buf_q.ptr as *mut f32,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                self.buf_xq.ptr, fused_q8,
            )?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, img_ptr, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, img_gate_e, dim as i32, img_len as i32);
            }
        }

        if cond_len > 0 {
            if let (Some(c_cos), Some(c_sin)) = (d_cond_cos, d_cond_sin) {
                let cond_gate_e = unsafe { (self.buf_mod_cond_e.ptr as *const f32).add(2 * dim) };
                for blk in &self.cond_blocks {
                    unsafe {
                        if fused_q8 {
                            ops_ext::rad_flux_adaln_mod_q8(s, cond_ptr, self.buf_mod_cond_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, cond_len as i32, eps, 0, 1);
                        } else {
                            ops_ext::rad_flux_adaln_mod(s, cond_ptr, self.buf_mod_cond_e.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, cond_len as i32, eps, 0);
                        }
                    }
                    Self::run_block_body(
                        s, blk, self.buf_norm.ptr as *const f32,
                        c_cos.ptr as *const f32, c_sin.ptr as *const f32,
                        cond_len, dim, mlp_dim, n_head, dh, eps,
                        self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, self.buf_v.ptr as *mut f32,
                        self.buf_attn.ptr as *mut f32, self.buf_q.ptr as *mut f32,
                        self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                        self.buf_xq.ptr, fused_q8,
                    )?;
                    unsafe {
                        ops_ext::rad_flux_gated_res_add(s, cond_ptr, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, cond_gate_e, dim as i32, cond_len as i32);
                    }
                }
            }
        }

        let txt_gate_s = unsafe { (self.buf_mod_txt_s.ptr as *const f32).add(2 * dim) };
        let img_gate_s = unsafe { (self.buf_mod_img_s.ptr as *const f32).add(2 * dim) };
        let cond_gate_s = unsafe { (self.buf_mod_cond_s.ptr as *const f32).add(2 * dim) };
        let norm_txt_ptr = self.buf_norm.ptr as *mut f32;
        let norm_img_ptr = unsafe { norm_txt_ptr.add(txt_len * dim) };
        let norm_cond_ptr = unsafe { norm_img_ptr.add(img_len * dim) };
        let xq_txt_ptr = self.buf_xq.ptr;
        let xq_img_ptr = unsafe { (self.buf_xq.ptr as *mut u8).add(txt_len * q8_row_b) as *mut core::ffi::c_void };
        let xq_cond_ptr = unsafe { (self.buf_xq.ptr as *mut u8).add((txt_len + img_len) * q8_row_b) as *mut core::ffi::c_void };
        let attn_txt_ptr = self.buf_q.ptr as *const f32;
        let attn_img_ptr = unsafe { attn_txt_ptr.add(txt_len * dim) };
        let attn_cond_ptr = unsafe { attn_img_ptr.add(img_len * dim) };
        let ff_txt_ptr = self.buf_k.ptr as *const f32;
        let ff_img_ptr = unsafe { ff_txt_ptr.add(txt_len * dim) };
        let ff_cond_ptr = unsafe { ff_img_ptr.add(img_len * dim) };

        for blk in &self.single_blocks {
            unsafe {
                if fused_q8_single {
                    ops_ext::rad_flux_adaln_mod_q8(s, txt_ptr, self.buf_mod_txt_s.ptr as *const f32, norm_txt_ptr, xq_txt_ptr, dim as i32, txt_len as i32, eps, 0, 2);
                    ops_ext::rad_flux_adaln_mod_q8(s, img_ptr, self.buf_mod_img_s.ptr as *const f32, norm_img_ptr, xq_img_ptr, dim as i32, img_len as i32, eps, 0, 2);
                    if cond_len > 0 {
                        ops_ext::rad_flux_adaln_mod_q8(s, cond_ptr, self.buf_mod_cond_s.ptr as *const f32, norm_cond_ptr, xq_cond_ptr, dim as i32, cond_len as i32, eps, 0, 2);
                    }
                } else {
                    ops_ext::rad_flux_adaln_mod(s, txt_ptr, self.buf_mod_txt_s.ptr as *const f32, norm_txt_ptr, dim as i32, txt_len as i32, eps, 0);
                    ops_ext::rad_flux_adaln_mod(s, img_ptr, self.buf_mod_img_s.ptr as *const f32, norm_img_ptr, dim as i32, img_len as i32, eps, 0);
                    if cond_len > 0 {
                        ops_ext::rad_flux_adaln_mod(s, cond_ptr, self.buf_mod_cond_s.ptr as *const f32, norm_cond_ptr, dim as i32, cond_len as i32, eps, 0);
                    }
                }
            }
            Self::run_block_body(
                s, blk, self.buf_norm.ptr as *const f32,
                d_joint_cos.ptr as *const f32, d_joint_sin.ptr as *const f32,
                total_len, dim, mlp_dim, n_head, dh, eps,
                self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, self.buf_v.ptr as *mut f32,
                self.buf_attn.ptr as *mut f32, self.buf_q.ptr as *mut f32,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                self.buf_xq.ptr, fused_q8_single,
            )?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, txt_ptr, attn_txt_ptr, ff_txt_ptr, txt_gate_s, dim as i32, txt_len as i32);
                ops_ext::rad_flux_gated_res_add(s, img_ptr, attn_img_ptr, ff_img_ptr, img_gate_s, dim as i32, img_len as i32);
                if cond_len > 0 {
                    ops_ext::rad_flux_gated_res_add(s, cond_ptr, attn_cond_ptr, ff_cond_ptr, cond_gate_s, dim as i32, cond_len as i32);
                }
            }
        }

        unsafe {
            ops_ext::rad_flux_adaln_mod(s, img_ptr, self.buf_norm_out_mod.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 1);
        }
        self.proj_out.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out.ptr as *mut f32, img_len)?;
        self.step_graph_warmed = Some(gkey);
        let _ = upload_f32;
        Ok(())
    }

    pub fn reset_txt_cache(&mut self) {
        self.txt_ctx_cache_key = None;
        self.txt_blk_cache_key = None;
        self.step_graph = None;
        self.step_graph_warmed = None;
        self.cache_branches.clear();
    }

    pub fn stream(&self) -> HipStream {
        self.stream
    }

    fn forward_flux2(
        &mut self,
        d_img_in: &DevBuf,
        img_len: usize,
        d_txt_in: &DevBuf,
        txt_len: usize,
        d_cond_in: Option<(&DevBuf, usize)>,
        timestep: f32,
        guidance_scale: f32,
        d_txt_cos: &DevBuf,
        d_txt_sin: &DevBuf,
        d_joint_cos: &DevBuf,
        d_joint_sin: &DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<()> {
        let cond_len = d_cond_in.map(|(_, l)| l).unwrap_or(0);
        let img_all_len = img_len + cond_len;
        let total_len = txt_len + img_all_len;
        self.ensure_scratch(total_len)?;

        let s = self.stream;
        let dim = self.cfg.inner_dim();
        let mlp_dim = self.cfg.mlp_inner_dim();
        let n_head = self.cfg.num_attention_heads;
        let dh = self.cfg.attention_head_dim;
        let eps = self.cfg.eps;

        self.time_emb.forward(
            s,
            timestep * 1000.0,
            self.cfg.timestep_channels,
            &mut self.buf_tsin,
            &mut self.buf_th,
            &mut self.buf_img_temb,
            self.buf_xq.ptr,
        )?;
        if let Some(ref g_emb) = self.guidance_emb {
            g_emb.forward(
                s,
                guidance_scale * 1000.0,
                self.cfg.timestep_channels,
                &mut self.buf_tsin,
                &mut self.buf_th,
                &mut self.buf_tgt_temb,
                self.buf_xq.ptr,
            )?;
            unsafe {
                ops::rad_vec_add(
                    s,
                    self.buf_img_temb.ptr as *const f32,
                    self.buf_tgt_temb.ptr as *const f32,
                    self.buf_img_temb.ptr as *mut f32,
                    dim as i32,
                );
            }
        }
        unsafe {
            ops_ext::rad_flux_silu(s, self.buf_img_temb.ptr as *const f32, self.buf_img_temb_act.ptr as *mut f32, dim as i32);
        }

        self.early_mod_img.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_img_e.ptr as *mut f32, 1)?;
        self.early_mod_txt.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_txt_e.ptr as *mut f32, 1)?;
        self.single_mod_img.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_mod_img_s.ptr as *mut f32, 1)?;
        self.norm_out_lin.matmul(s, self.buf_img_temb_act.ptr as *const f32, self.buf_xq.ptr, self.buf_norm_out_mod.ptr as *mut f32, 1)?;

        let txt_ptr = self.buf_states.ptr as *mut f32;
        let img_ptr = unsafe { txt_ptr.add(txt_len * dim) };
        let cond_ptr = unsafe { img_ptr.add(img_len * dim) };

        let txt_key = (d_txt_in.ptr as usize, txt_len);
        if self.txt_ctx_cache_key == Some(txt_key) && txt_len <= 512 {
            let rc = unsafe {
                rad_hip::hipMemcpyAsync(
                    txt_ptr as *mut core::ffi::c_void,
                    self.buf_txt_ctx_cache.ptr,
                    txt_len * dim * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    s,
                )
            };
            if rc != rad_hip::HIP_SUCCESS {
                anyhow::bail!("hipMemcpyAsync txt_ctx_cache failed rc={rc}");
            }
        } else {
            self.ctx_emb.matmul(s, d_txt_in.ptr as *const f32, self.buf_xq.ptr, txt_ptr, txt_len)?;
            if txt_len <= 512 {
                let rc = unsafe {
                    rad_hip::hipMemcpyAsync(
                        self.buf_txt_ctx_cache.ptr,
                        txt_ptr as *const core::ffi::c_void,
                        txt_len * dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    )
                };
                if rc == rad_hip::HIP_SUCCESS {
                    self.txt_ctx_cache_key = Some(txt_key);
                }
            }
        }
        self.x_emb_img.matmul(s, d_img_in.ptr as *const f32, self.buf_xq.ptr, img_ptr, img_len)?;
        if let Some((c_in, c_len)) = d_cond_in {
            self.x_emb_img.matmul(s, c_in.ptr as *const f32, self.buf_xq.ptr, cond_ptr, c_len)?;
        }

        let mod_img1 = self.buf_mod_img_e.ptr as *const f32;
        let gate_img1 = unsafe { mod_img1.add(2 * dim) };
        let mod_img2 = unsafe { mod_img1.add(3 * dim) };
        let gate_img2 = unsafe { mod_img1.add(5 * dim) };
        let mod_txt1 = self.buf_mod_txt_e.ptr as *const f32;
        let gate_txt1 = unsafe { mod_txt1.add(2 * dim) };
        let mod_txt2 = unsafe { mod_txt1.add(3 * dim) };
        let gate_txt2 = unsafe { mod_txt1.add(5 * dim) };

        let q_txt = self.buf_q.ptr as *mut f32;
        let k_txt = self.buf_k.ptr as *mut f32;
        let v_txt = self.buf_v.ptr as *mut f32;
        let q_img = unsafe { q_txt.add(txt_len * dim) };
        let k_img = unsafe { k_txt.add(txt_len * dim) };
        let v_img = unsafe { v_txt.add(txt_len * dim) };
        let attn_txt = self.buf_attn.ptr as *const f32;
        let attn_img = unsafe { attn_txt.add(txt_len * dim) };
        let img_cos_ptr = unsafe { (d_joint_cos.ptr as *const f32).add(txt_len * dh) };
        let img_sin_ptr = unsafe { (d_joint_sin.ptr as *const f32).add(txt_len * dh) };

        let fused_q8 = dit_fused_q8_enabled(dim, false);
        for i in 0..self.img_blocks.len() {
            let ib = &self.img_blocks[i];
            let tb = &self.txt_blocks[i];
            unsafe {
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, txt_ptr, mod_txt1, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, txt_len as i32, eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, txt_ptr, mod_txt1, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0);
                    ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, dim as i32, txt_len as i32);
                }
            }
            tb.to_q.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, q_txt, txt_len)?;
            tb.to_k.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, k_txt, txt_len)?;
            tb.to_v.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, v_txt, txt_len)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(s, q_txt, k_txt, tb.norm_q.ptr as *const f32, tb.norm_k.ptr as *const f32, d_txt_cos.ptr as *const f32, d_txt_sin.ptr as *const f32, txt_len as i32, n_head as i32, dh as i32, -eps);
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, img_ptr, mod_img1, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, img_all_len as i32, eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, img_ptr, mod_img1, self.buf_norm.ptr as *mut f32, dim as i32, img_all_len as i32, eps, 0);
                    ops::rad_quantize_q8_1(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, dim as i32, img_all_len as i32);
                }
            }
            ib.to_q.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, q_img, img_all_len)?;
            ib.to_k.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, k_img, img_all_len)?;
            ib.to_v.matmul_prequant(s, self.buf_xq.ptr, self.buf_norm.ptr as *const f32, v_img, img_all_len)?;
            unsafe {
                ops_ext::rad_flux_qk_norm_rope(s, q_img, k_img, ib.norm_q.ptr as *const f32, ib.norm_k.ptr as *const f32, img_cos_ptr, img_sin_ptr, img_all_len as i32, n_head as i32, dh as i32, -eps);
                ops_ext::rad_flux_bidir_attn(s, q_txt, k_txt, v_txt, self.buf_attn.ptr as *mut f32, total_len as i32, n_head as i32, dh as i32);
            }
            tb.to_out.matmul(s, attn_txt, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, txt_len)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, txt_ptr, self.buf_q.ptr as *const f32, std::ptr::null(), gate_txt1, dim as i32, txt_len as i32);
            }
            ib.to_out.matmul(s, attn_img, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, img_all_len)?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, img_ptr, self.buf_q.ptr as *const f32, std::ptr::null(), gate_img1, dim as i32, img_all_len as i32);
                ops_ext::rad_flux_adaln_mod(s, txt_ptr, mod_txt2, self.buf_norm.ptr as *mut f32, dim as i32, txt_len as i32, eps, 0);
            }
            tb.ff_in.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_in.ptr as *mut f32, txt_len)?;
            let t_need_q8 = matches!(tb.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
            unsafe {
                ops_ext::rad_flux_swiglu_split(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, self.buf_xq.ptr, mlp_dim as i32, txt_len as i32, t_need_q8);
            }
            if t_need_q8 != 0 {
                tb.ff_out.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_act.ptr as *const f32, self.buf_q.ptr as *mut f32, txt_len)?;
            } else {
                tb.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, txt_len)?;
            }
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, txt_ptr, self.buf_q.ptr as *const f32, std::ptr::null(), gate_txt2, dim as i32, txt_len as i32);
                ops_ext::rad_flux_adaln_mod(s, img_ptr, mod_img2, self.buf_norm.ptr as *mut f32, dim as i32, img_all_len as i32, eps, 0);
            }
            ib.ff_in.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, self.buf_ff_in.ptr as *mut f32, img_all_len)?;
            let i_need_q8 = matches!(ib.ff_out.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) as i32;
            unsafe {
                ops_ext::rad_flux_swiglu_split(s, self.buf_ff_in.ptr as *const f32, self.buf_ff_act.ptr as *mut f32, self.buf_xq.ptr, mlp_dim as i32, img_all_len as i32, i_need_q8);
            }
            if i_need_q8 != 0 {
                ib.ff_out.matmul_prequant(s, self.buf_xq.ptr, self.buf_ff_act.ptr as *const f32, self.buf_q.ptr as *mut f32, img_all_len)?;
            } else {
                ib.ff_out.matmul(s, self.buf_ff_act.ptr as *const f32, self.buf_xq.ptr, self.buf_q.ptr as *mut f32, img_all_len)?;
            }
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, img_ptr, self.buf_q.ptr as *const f32, std::ptr::null(), gate_img2, dim as i32, img_all_len as i32);
            }
        }

        let single_gate = unsafe { (self.buf_mod_img_s.ptr as *const f32).add(2 * dim) };
        for blk in &self.single_blocks {
            unsafe {
                if fused_q8 {
                    ops_ext::rad_flux_adaln_mod_q8(s, txt_ptr, self.buf_mod_img_s.ptr as *const f32, self.buf_norm.ptr as *mut f32, self.buf_xq.ptr, dim as i32, total_len as i32, eps, 0, 1);
                } else {
                    ops_ext::rad_flux_adaln_mod(s, txt_ptr, self.buf_mod_img_s.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, total_len as i32, eps, 0);
                }
            }
            Self::run_block_body(
                s, blk, self.buf_norm.ptr as *const f32,
                d_joint_cos.ptr as *const f32, d_joint_sin.ptr as *const f32,
                total_len, dim, mlp_dim, n_head, dh, eps,
                self.buf_q.ptr as *mut f32, self.buf_k.ptr as *mut f32, self.buf_v.ptr as *mut f32,
                self.buf_attn.ptr as *mut f32, self.buf_q.ptr as *mut f32,
                self.buf_ff_in.ptr as *mut f32, self.buf_ff_act.ptr as *mut f32, self.buf_k.ptr as *mut f32,
                self.buf_xq.ptr, fused_q8,
            )?;
            unsafe {
                ops_ext::rad_flux_gated_res_add(s, txt_ptr, self.buf_q.ptr as *const f32, self.buf_k.ptr as *const f32, single_gate, dim as i32, total_len as i32);
            }
        }

        unsafe {
            ops_ext::rad_flux_adaln_mod(s, img_ptr, self.buf_norm_out_mod.ptr as *const f32, self.buf_norm.ptr as *mut f32, dim as i32, img_len as i32, eps, 1);
        }
        self.proj_out.matmul(s, self.buf_norm.ptr as *const f32, self.buf_xq.ptr, d_out.ptr as *mut f32, img_len)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_velocity(t: f32, n: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let phase = (i as f32) * 0.13;
            let val = (1.5 * t * t - 0.8 * t + 0.4) * phase.sin() + (0.6 * t - 0.3 * t * t) * phase.cos();
            v.push(val);
        }
        v
    }

    fn compute_psnr_db(pred: &[f32], reference: &[f32], peak: f32) -> f32 {
        let n = pred.len().min(reference.len()).max(1);
        let mse: f64 = pred
            .iter()
            .zip(reference.iter())
            .map(|(&a, &b)| {
                let d = (a - b) as f64;
                d * d
            })
            .sum::<f64>()
            / (n as f64);
        if mse <= 1e-12 {
            return 99.0;
        }
        (10.0 * ((peak as f64 * peak as f64) / mse).log10()) as f32
    }

    #[test]
    fn dit_step_cache_auto_bypasses_4step_flow_map() {
        let mut br = DitBranchCache::new(1, 0.08);
        for step in 0..4 {
            let t = 1.0 - (step as f32) / 4.0;
            let dec = br.decide_step(t, DitCacheMode::Auto, true, true, Some(4), Some(0.01));
            assert_eq!(dec, DitStepDecision::Compute);
            br.record_computed(t);
        }
        assert_eq!(br.skipped_steps, 0);
        assert_eq!(br.computed_steps, 4);

        let mut br_short = DitBranchCache::new(2, 0.08);
        for step in 0..8 {
            let t = 1.0 - (step as f32) / 8.0;
            let dec = br_short.decide_step(t, DitCacheMode::Auto, false, false, None, Some(0.01));
            assert_eq!(dec, DitStepDecision::Compute);
            br_short.record_computed(t);
        }
        assert_eq!(br_short.skipped_steps, 0);
    }

    #[test]
    fn dit_taylorseer_order2_16_step_trajectory_psnr() {
        let steps = 16usize;
        let elems = 256usize;
        let mut x_ref = vec![0.5f32; elems];
        let mut x_cached = vec![0.5f32; elems];
        let mut br = DitBranchCache::new(100, 0.08);
        let mut hist_y: Vec<Vec<f32>> = Vec::new();
        let mut pred_buf = vec![0.0f32; elems];
        let dt = -1.0f32 / (steps as f32);

        for s in 0..steps {
            let t = 1.0 - (s as f32) / (steps as f32);
            let v_exact = synthetic_velocity(t, elems);
            for i in 0..elems {
                x_ref[i] += dt * v_exact[i];
            }
            let dec = br.decide_step(t, DitCacheMode::Auto, false, false, None, None);
            match dec {
                DitStepDecision::Compute => {
                    for i in 0..elems {
                        x_cached[i] += dt * v_exact[i];
                    }
                    if hist_y.len() < 3 {
                        hist_y.push(v_exact);
                    } else {
                        hist_y.remove(0);
                        hist_y.push(v_exact);
                    }
                    br.record_computed(t);
                }
                DitStepDecision::TaylorExtrapolate(w) => {
                    assert_eq!(hist_y.len(), 3);
                    taylorseer_order2_predict_slice(&hist_y[0], &hist_y[1], &hist_y[2], w, &mut pred_buf);
                    for i in 0..elems {
                        x_cached[i] += dt * pred_buf[i];
                    }
                }
                DitStepDecision::FbReuse => panic!("auto mode at 16 steps must select TaylorSeer"),
            }
        }
        assert!(br.skipped_steps >= 6, "expected >= 6 skipped steps out of 16, got {}", br.skipped_steps);
        let psnr = compute_psnr_db(&x_cached, &x_ref, 2.0);
        assert!(psnr > 35.0, "expected TaylorSeer PSNR > 35 dB, got {psnr:.2} dB");
    }

    #[test]
    fn dit_fbcache_threshold_and_cfg_isolation() {
        let mut cond = DitBranchCache::new(10, 0.08);
        let mut uncond = DitBranchCache::new(20, 0.08);
        let deltas = [1.0f32, 0.5, 0.03, 0.04, 0.02, 0.15, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03];
        for (s, &d) in deltas.iter().enumerate() {
            let t = 1.0 - (s as f32) / (deltas.len() as f32);
            let dc = cond.decide_step(t, DitCacheMode::FbCache, false, false, Some(12), Some(d));
            if dc == DitStepDecision::Compute {
                cond.record_computed(t);
            }
            let du = uncond.decide_step(t, DitCacheMode::FbCache, false, false, Some(12), Some(0.5));
            assert_eq!(du, DitStepDecision::Compute);
            uncond.record_computed(t);
        }
        assert!(cond.skipped_steps >= 4);
        assert_eq!(uncond.skipped_steps, 0);
        assert!(dit_fused_q8_enabled(3072, false));
        assert!(!dit_fused_q8_enabled(3073, false));
    }
}
