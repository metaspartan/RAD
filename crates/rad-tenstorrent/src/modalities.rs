use crate::device::{BlackholeBoard, BLACKHOLE_L1_BYTES_PER_CORE};
use crate::dstreamer_sram::{
    DStreamerWeightFormat, SramResidencyMode, BLACKHOLE_L1_ALIGN_BYTES,
    BLACKHOLE_L1_CB_SCRATCH_RESERVE, BLACKHOLE_L1_FW_STACK_RESERVE,
};
use crate::ops::{BlackholeEngine, DualBlackholeMesh};
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DitNormKind {
    LayerNorm = 0,
    RmsNorm = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecisionPoolMode {
    Mean = 0,
    Cls = 1,
    AttentionPool = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModalityKind {
    Image,
    Video,
    AudioVoiceCodec,
    ThreeD,
    DecisionEncoder,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModalityModelProfile {
    pub name: String,
    pub modality: ModalityKind,
    pub param_count: u64,
    pub streaming_state_bytes: u64,
}

impl ModalityModelProfile {
    pub fn dac_oobleck_44khz() -> Self {
        Self {
            name: "dac-oobleck-44khz".to_string(),
            modality: ModalityKind::AudioVoiceCodec,
            param_count: 36_000_000,
            streaming_state_bytes: 524_288,
        }
    }

    pub fn sophon_realtime_v2_codec() -> Self {
        Self {
            name: "sophon-realtime-v2-codec".to_string(),
            modality: ModalityKind::AudioVoiceCodec,
            param_count: 48_000_000,
            streaming_state_bytes: 786_432,
        }
    }

    pub fn fish_realtime_codec() -> Self {
        Self {
            name: "fish-realtime-codec".to_string(),
            modality: ModalityKind::AudioVoiceCodec,
            param_count: 42_000_000,
            streaming_state_bytes: 655_360,
        }
    }

    pub fn jev_router() -> Self {
        Self {
            name: "jev-router".to_string(),
            modality: ModalityKind::DecisionEncoder,
            param_count: 32_000_000,
            streaming_state_bytes: 262_144,
        }
    }

    pub fn clef_2_encoder() -> Self {
        Self {
            name: "clef-2".to_string(),
            modality: ModalityKind::DecisionEncoder,
            param_count: 82_000_000,
            streaming_state_bytes: 524_288,
        }
    }

    pub fn laya_verifier() -> Self {
        Self {
            name: "laya".to_string(),
            modality: ModalityKind::DecisionEncoder,
            param_count: 110_000_000,
            streaming_state_bytes: 524_288,
        }
    }

    pub fn mirage_guard() -> Self {
        Self {
            name: "mirage".to_string(),
            modality: ModalityKind::DecisionEncoder,
            param_count: 86_000_000,
            streaming_state_bytes: 524_288,
        }
    }

    pub fn needle_3_reranker() -> Self {
        Self {
            name: "needle-3".to_string(),
            modality: ModalityKind::DecisionEncoder,
            param_count: 135_000_000,
            streaming_state_bytes: 786_432,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModalitySramPlan {
    pub profile_name: String,
    pub modality: ModalityKind,
    pub board: BlackholeBoard,
    pub chip_count: usize,
    pub active_tensix_cores: usize,
    pub weight_format: DStreamerWeightFormat,
    pub weight_total_bytes: u64,
    pub streaming_state_bytes: u64,
    pub l1_used_per_core: u64,
    pub l1_free_per_core: u64,
    pub l1_utilization_pct: f64,
    pub residency_mode: SramResidencyMode,
    pub zero_dram_weight_reads: bool,
}

impl ModalitySramPlan {
    pub fn summary_line(&self) -> String {
        format!(
            "{} ({:?}, {}) on {}x {:?} ({}c): weights={:.1} MiB, state={:.1} KiB, L1={:.1}% ({:?}, zero_dram_reads={})",
            self.profile_name,
            self.modality,
            self.weight_format.label(),
            self.chip_count,
            self.board,
            self.active_tensix_cores,
            self.weight_total_bytes as f64 / (1024.0 * 1024.0),
            self.streaming_state_bytes as f64 / 1024.0,
            self.l1_utilization_pct,
            self.residency_mode,
            self.zero_dram_weight_reads,
        )
    }
}

#[inline]
fn align_up(v: u64, a: u64) -> u64 {
    ((v + a - 1) / a) * a
}

pub struct ModalitySramPlanner;

impl ModalitySramPlanner {
    pub fn plan(
        profile: &ModalityModelProfile,
        board: BlackholeBoard,
        chip_count: usize,
        weight_format: DStreamerWeightFormat,
    ) -> ModalitySramPlan {
        let chips = chip_count.max(1);
        let spec = board.spec();
        let active_cores = spec.total_tensix_cores * chips;
        let cores_u64 = active_cores as u64;
        let l1_per_core = spec.sram_bytes_per_core.max(BLACKHOLE_L1_BYTES_PER_CORE);
        let base_reserve = BLACKHOLE_L1_FW_STACK_RESERVE + BLACKHOLE_L1_CB_SCRATCH_RESERVE;
        let usable_per_core = l1_per_core.saturating_sub(base_reserve);

        let weight_total_bytes = match weight_format {
            DStreamerWeightFormat::Q4_0 | DStreamerWeightFormat::Bfp4 => (profile.param_count * 9) / 16,
            DStreamerWeightFormat::Q8_0 | DStreamerWeightFormat::Bfp8 => (profile.param_count * 17) / 16,
            DStreamerWeightFormat::Bf16 => profile.param_count * 2,
        };
        let state_per_core = align_up(
            (profile.streaming_state_bytes + cores_u64 - 1) / cores_u64,
            BLACKHOLE_L1_ALIGN_BYTES,
        );
        let weights_per_core = align_up(
            (weight_total_bytes + cores_u64 - 1) / cores_u64,
            BLACKHOLE_L1_ALIGN_BYTES,
        );

        let (residency_mode, l1_used_per_core) = if weights_per_core + state_per_core <= usable_per_core {
            (
                SramResidencyMode::AllL1Resident,
                base_reserve + state_per_core + weights_per_core,
            )
        } else {
            (SramResidencyMode::DramInterleavedSpill, base_reserve + state_per_core)
        };
        let l1_free_per_core = l1_per_core.saturating_sub(l1_used_per_core);
        let l1_utilization_pct = (l1_used_per_core as f64 / l1_per_core as f64) * 100.0;
        ModalitySramPlan {
            profile_name: profile.name.clone(),
            modality: profile.modality,
            board,
            chip_count: chips,
            active_tensix_cores: active_cores,
            weight_format,
            weight_total_bytes,
            streaming_state_bytes: profile.streaming_state_bytes,
            l1_used_per_core,
            l1_free_per_core,
            l1_utilization_pct,
            residency_mode,
            zero_dram_weight_reads: residency_mode == SramResidencyMode::AllL1Resident,
        }
    }
}

#[cfg(unix)]
struct NativeModalityOps {
    dit_adaln_mrope_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, f32) -> i32>,
    mm_dit_attn_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32) -> i32>,
    tp2_ring_attn_dev: Option<unsafe extern "C" fn(i32, i32, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32) -> i32>,
    vae_gn_silu_conv2d_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, i32) -> i32>,
    vae_upsample2d_dev: Option<unsafe extern "C" fn(i32, *const f32, *mut f32, i32, i32, i32, i32) -> i32>,
    vae_conv3d_causal_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, i32) -> i32>,
    vae_upsample3d_dev: Option<unsafe extern "C" fn(i32, *const f32, *mut f32, i32, i32, i32, i32, i32, i32) -> i32>,
    video_dit_3d_rope_attn_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32, f32, f32, f32, i32) -> i32>,
    audio_snake_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32) -> i32>,
    audio_conv1d_causal_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32, i32, i32) -> i32>,
    audio_conv_transpose1d_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32) -> i32>,
    sparse_3d_dit_attn_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const i32, *const i32, *mut f32, i32, i32, i32, f32, i32) -> i32>,
    sdf_flexicubes_eval_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32) -> i32>,
    decision_bidir_pool_logits_dev: Option<unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, *const i32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32, i32) -> i32>,
}

#[cfg(unix)]
unsafe impl Send for NativeModalityOps {}
#[cfg(unix)]
unsafe impl Sync for NativeModalityOps {}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
    fn dlsym(handle: *mut std::ffi::c_void, symbol: *const std::ffi::c_char) -> *mut std::ffi::c_void;
}

#[cfg(unix)]
static NATIVE_MODALITY_OPS: OnceLock<Option<NativeModalityOps>> = OnceLock::new();

#[cfg(unix)]
fn load_native_modality_ops() -> Option<&'static NativeModalityOps> {
    NATIVE_MODALITY_OPS
        .get_or_init(|| {
            let mut candidates: Vec<String> = Vec::new();
            if let Ok(p) = std::env::var("RAD_TT_OPS_LIB") {
                if !p.trim().is_empty() {
                    candidates.push(p);
                }
            }
            candidates.push("kernels/tenstorrent/librad_tt_ops.so".to_string());
            candidates.push("./librad_tt_ops.so".to_string());
            candidates.push("librad_tt_ops.so".to_string());
            for path in candidates {
                let Ok(cpath) = std::ffi::CString::new(path) else {
                    continue;
                };
                let handle = unsafe { dlopen(cpath.as_ptr(), 2) };
                if handle.is_null() {
                    continue;
                }
                let sym = |name: &[u8]| -> Option<*mut std::ffi::c_void> {
                    let cs = std::ffi::CStr::from_bytes_with_nul(name).ok()?;
                    let ptr = unsafe { dlsym(handle, cs.as_ptr()) };
                    if ptr.is_null() { None } else { Some(ptr) }
                };
                return unsafe {
                    Some(NativeModalityOps {
                        dit_adaln_mrope_dev: sym(b"rad_tt_dit_adaln_mrope_dev\0").map(|p| std::mem::transmute(p)),
                        mm_dit_attn_dev: sym(b"rad_tt_mm_dit_attn_dev\0").map(|p| std::mem::transmute(p)),
                        tp2_ring_attn_dev: sym(b"rad_tt_tp2_ring_attn_dev\0").map(|p| std::mem::transmute(p)),
                        vae_gn_silu_conv2d_dev: sym(b"rad_tt_vae_groupnorm_silu_conv2d_dev\0").map(|p| std::mem::transmute(p)),
                        vae_upsample2d_dev: sym(b"rad_tt_vae_upsample2d_dev\0").map(|p| std::mem::transmute(p)),
                        vae_conv3d_causal_dev: sym(b"rad_tt_vae_conv3d_causal_dev\0").map(|p| std::mem::transmute(p)),
                        vae_upsample3d_dev: sym(b"rad_tt_vae_upsample3d_dev\0").map(|p| std::mem::transmute(p)),
                        video_dit_3d_rope_attn_dev: sym(b"rad_tt_video_dit_3d_rope_attn_dev\0").map(|p| std::mem::transmute(p)),
                        audio_snake_dev: sym(b"rad_tt_audio_snake_dev\0").map(|p| std::mem::transmute(p)),
                        audio_conv1d_causal_dev: sym(b"rad_tt_audio_conv1d_causal_dev\0").map(|p| std::mem::transmute(p)),
                        audio_conv_transpose1d_dev: sym(b"rad_tt_audio_conv_transpose1d_dev\0").map(|p| std::mem::transmute(p)),
                        sparse_3d_dit_attn_dev: sym(b"rad_tt_3d_sparse_dit_attn_dev\0").map(|p| std::mem::transmute(p)),
                        sdf_flexicubes_eval_dev: sym(b"rad_tt_3d_sdf_flexicubes_eval_dev\0").map(|p| std::mem::transmute(p)),
                        decision_bidir_pool_logits_dev: sym(b"rad_tt_decision_bidir_pool_logits_dev\0").map(|p| std::mem::transmute(p)),
                    })
                };
            }
            None
        })
        .as_ref()
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn full_attn_two_segments(
    q: &[f32],
    k_a: &[f32],
    v_a: &[f32],
    seq_a: usize,
    k_b: &[f32],
    v_b: &[f32],
    seq_b: usize,
    seq_q: usize,
    n_head: usize,
    dh: usize,
) -> Vec<f32> {
    let scale = 1.0 / (dh as f32).sqrt();
    let mut out = vec![0.0f32; seq_q * n_head * dh];
    let mut acc = vec![0.0f32; dh];
    for qi in 0..seq_q {
        for h in 0..n_head {
            let qh = &q[(qi * n_head + h) * dh..(qi * n_head + h + 1) * dh];
            acc.fill(0.0);
            let mut m = -1e30f32;
            let mut l = 0.0f32;
            for kj in 0..seq_a {
                let kh = &k_a[(kj * n_head + h) * dh..(kj * n_head + h + 1) * dh];
                let vh = &v_a[(kj * n_head + h) * dh..(kj * n_head + h + 1) * dh];
                let mut dot = 0.0f32;
                for d in 0..dh {
                    dot += qh[d] * kh[d];
                }
                dot *= scale;
                let nm = m.max(dot);
                let a = if m > -1e29 { (m - nm).exp() } else { 0.0 };
                let b = (dot - nm).exp();
                l = l * a + b;
                m = nm;
                for d in 0..dh {
                    acc[d] = acc[d] * a + b * vh[d];
                }
            }
            for kj in 0..seq_b {
                let kh = &k_b[(kj * n_head + h) * dh..(kj * n_head + h + 1) * dh];
                let vh = &v_b[(kj * n_head + h) * dh..(kj * n_head + h + 1) * dh];
                let mut dot = 0.0f32;
                for d in 0..dh {
                    dot += qh[d] * kh[d];
                }
                dot *= scale;
                let nm = m.max(dot);
                let a = if m > -1e29 { (m - nm).exp() } else { 0.0 };
                let b = (dot - nm).exp();
                l = l * a + b;
                m = nm;
                for d in 0..dh {
                    acc[d] = acc[d] * a + b * vh[d];
                }
            }
            let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
            let oh = &mut out[(qi * n_head + h) * dh..(qi * n_head + h + 1) * dh];
            for d in 0..dh {
                oh[d] = acc[d] * inv;
            }
        }
    }
    out
}

pub fn apply_3d_rope_inplace(
    vec: &mut [f32],
    pos_t: f32,
    pos_h: f32,
    pos_w: f32,
    theta_t: f32,
    theta_h: f32,
    theta_w: f32,
) {
    let dh = vec.len();
    let pairs = dh / 2;
    let pt = pairs / 3;
    let ph = pairs / 3;
    let pw = pairs - pt - ph;
    let mut rot = |pair_start: usize, count: usize, pos: f32, theta: f32| {
        let denom = (count * 2).max(2) as f32;
        for i in 0..count {
            let freq = 1.0 / theta.powf((2.0 * i as f32) / denom);
            let ang = pos * freq;
            let (sn, cs) = ang.sin_cos();
            let idx0 = (pair_start + i) * 2;
            let a = vec[idx0];
            let b = vec[idx0 + 1];
            vec[idx0] = a * cs - b * sn;
            vec[idx0 + 1] = b * cs + a * sn;
        }
    };
    rot(0, pt, pos_t, theta_t);
    rot(pt, ph, pos_h, theta_h);
    rot(pt + ph, pw, pos_w, theta_w);
}

impl BlackholeEngine {
    pub fn dit_adaln_mrope(
        &self,
        x: &[f32],
        shift: Option<&[f32]>,
        scale: Option<&[f32]>,
        gate: Option<&[f32]>,
        residual: Option<&[f32]>,
        cos_tab: Option<&[f32]>,
        sin_tab: Option<&[f32]>,
        seq: usize,
        dim: usize,
        head_dim: usize,
        norm_kind: DitNormKind,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; seq * dim];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.dit_adaln_mrope_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        x.as_ptr(),
                        shift.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        scale.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        gate.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        residual.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        cos_tab.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        sin_tab.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        out.as_mut_ptr(),
                        seq as i32,
                        dim as i32,
                        head_dim as i32,
                        norm_kind as i32,
                        eps,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let n_heads = dim / head_dim;
        let half = head_dim / 2;
        for s in 0..seq {
            let xr = &x[s * dim..(s + 1) * dim];
            let orow = &mut out[s * dim..(s + 1) * dim];
            let mean = if norm_kind == DitNormKind::LayerNorm {
                xr.iter().sum::<f32>() / dim as f32
            } else {
                0.0
            };
            let var = xr.iter().map(|&v| { let d = v - mean; d * d }).sum::<f32>() / dim as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for i in 0..dim {
                let mut v = (xr[i] - mean) * inv;
                let sc = scale.map(|a| 1.0 + a[i]).unwrap_or(1.0);
                let sh = shift.map(|a| a[i]).unwrap_or(0.0);
                v = v * sc + sh;
                if let (Some(g), Some(r)) = (gate, residual) {
                    v = r[s * dim + i] + g[i] * v;
                }
                orow[i] = v;
            }
            if let (Some(ct), Some(st)) = (cos_tab, sin_tab) {
                let cs = &ct[s * half..(s + 1) * half];
                let sn = &st[s * half..(s + 1) * half];
                for h in 0..n_heads {
                    let hr = &mut orow[h * head_dim..(h + 1) * head_dim];
                    for i in 0..half {
                        let a = hr[i];
                        let b = hr[i + half];
                        hr[i] = a * cs[i] - b * sn[i];
                        hr[i + half] = b * cs[i] + a * sn[i];
                    }
                }
            }
        }
        out
    }

    pub fn mm_dit_attn(
        &self,
        q_txt: &[f32],
        k_txt: &[f32],
        v_txt: &[f32],
        q_img: &[f32],
        k_img: &[f32],
        v_img: &[f32],
        seq_txt: usize,
        seq_img: usize,
        n_head: usize,
        dh: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.mm_dit_attn_dev {
                let mut out_txt = vec![0.0f32; seq_txt * n_head * dh];
                let mut out_img = vec![0.0f32; seq_img * n_head * dh];
                let rc = unsafe {
                    f(
                        self.dev_id,
                        q_txt.as_ptr(),
                        k_txt.as_ptr(),
                        v_txt.as_ptr(),
                        q_img.as_ptr(),
                        k_img.as_ptr(),
                        v_img.as_ptr(),
                        out_txt.as_mut_ptr(),
                        out_img.as_mut_ptr(),
                        seq_txt as i32,
                        seq_img as i32,
                        n_head as i32,
                        dh as i32,
                    )
                };
                if rc == 0 {
                    return (out_txt, out_img);
                }
            }
        }
        let out_txt = full_attn_two_segments(q_txt, k_txt, v_txt, seq_txt, k_img, v_img, seq_img, seq_txt, n_head, dh);
        let out_img = full_attn_two_segments(q_img, k_txt, v_txt, seq_txt, k_img, v_img, seq_img, seq_img, n_head, dh);
        (out_txt, out_img)
    }

    pub fn vae_groupnorm_silu_conv2d(
        &self,
        x: &[f32],
        gn_w: Option<&[f32]>,
        gn_b: Option<&[f32]>,
        conv_w: &[f32],
        conv_b: Option<&[f32]>,
        c_in: usize,
        h: usize,
        w: usize,
        groups: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        pad: usize,
        eps: f32,
        fuse_silu: bool,
    ) -> Vec<f32> {
        let oh = (h + 2 * pad - kh) / stride + 1;
        let ow = (w + 2 * pad - kw) / stride + 1;
        let mut out = vec![0.0f32; c_out * oh * ow];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.vae_gn_silu_conv2d_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        x.as_ptr(),
                        gn_w.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        gn_b.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        conv_w.as_ptr(),
                        conv_b.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        out.as_mut_ptr(),
                        c_in as i32,
                        h as i32,
                        w as i32,
                        groups as i32,
                        c_out as i32,
                        kh as i32,
                        kw as i32,
                        stride as i32,
                        pad as i32,
                        eps,
                        if fuse_silu { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let hw = h * w;
        let mut act = vec![0.0f32; c_in * hw];
        let cpg = (c_in / groups).max(1);
        for g in 0..groups {
            let c0 = g * cpg;
            let c1 = (c0 + cpg).min(c_in);
            let cnt = ((c1 - c0) * hw).max(1) as f32;
            let mut mean = 0.0f32;
            for c in c0..c1 {
                for p in 0..hw {
                    mean += x[c * hw + p];
                }
            }
            mean /= cnt;
            let mut var = 0.0f32;
            for c in c0..c1 {
                for p in 0..hw {
                    let d = x[c * hw + p] - mean;
                    var += d * d;
                }
            }
            let inv = 1.0 / (var / cnt + eps).sqrt();
            for c in c0..c1 {
                let gw = gn_w.map(|a| a[c]).unwrap_or(1.0);
                let gb = gn_b.map(|a| a[c]).unwrap_or(0.0);
                for p in 0..hw {
                    let v = (x[c * hw + p] - mean) * inv * gw + gb;
                    act[c * hw + p] = if fuse_silu { silu(v) } else { v };
                }
            }
        }
        for oc in 0..c_out {
            let bv = conv_b.map(|b| b[oc]).unwrap_or(0.0);
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut acc = bv;
                    for ic in 0..c_in {
                        let ac = &act[ic * hw..(ic + 1) * hw];
                        let wc = &conv_w[((oc * c_in + ic) * kh * kw)..((oc * c_in + ic + 1) * kh * kw)];
                        for ky in 0..kh {
                            let iy = (oy * stride + ky) as isize - pad as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            for kx in 0..kw {
                                let ix = (ox * stride + kx) as isize - pad as isize;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                acc += ac[iy as usize * w + ix as usize] * wc[ky * kw + kx];
                            }
                        }
                    }
                    out[(oc * oh + oy) * ow + ox] = acc;
                }
            }
        }
        out
    }

    pub fn vae_upsample2d(&self, x: &[f32], c: usize, h: usize, w: usize, bilinear: bool) -> Vec<f32> {
        let oh = h * 2;
        let ow = w * 2;
        let mut out = vec![0.0f32; c * oh * ow];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.vae_upsample2d_dev {
                let rc = unsafe { f(self.dev_id, x.as_ptr(), out.as_mut_ptr(), c as i32, h as i32, w as i32, if bilinear { 1 } else { 0 }) };
                if rc == 0 {
                    return out;
                }
            }
        }
        for ch in 0..c {
            let src = &x[ch * h * w..(ch + 1) * h * w];
            let dst = &mut out[ch * oh * ow..(ch + 1) * oh * ow];
            for oy in 0..oh {
                for ox in 0..ow {
                    if !bilinear {
                        dst[oy * ow + ox] = src[(oy / 2) * w + (ox / 2)];
                    } else {
                        let fy = (oy as f32 + 0.5) * 0.5 - 0.5;
                        let fx = (ox as f32 + 0.5) * 0.5 - 0.5;
                        let y0 = (fy.floor() as isize).max(0) as usize;
                        let x0 = (fx.floor() as isize).max(0) as usize;
                        let y1 = (y0 + 1).min(h - 1);
                        let x1 = (x0 + 1).min(w - 1);
                        let wy = (fy - y0 as f32).clamp(0.0, 1.0);
                        let wx = (fx - x0 as f32).clamp(0.0, 1.0);
                        let v00 = src[y0 * w + x0];
                        let v01 = src[y0 * w + x1];
                        let v10 = src[y1 * w + x0];
                        let v11 = src[y1 * w + x1];
                        dst[oy * ow + ox] =
                            (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
                    }
                }
            }
        }
        out
    }

    pub fn vae_conv3d_causal(
        &self,
        x: &[f32],
        gn_w: Option<&[f32]>,
        gn_b: Option<&[f32]>,
        conv_w: &[f32],
        conv_b: Option<&[f32]>,
        c_in: usize,
        t_len: usize,
        h: usize,
        w: usize,
        groups: usize,
        c_out: usize,
        kt: usize,
        kh: usize,
        kw: usize,
        pad_h: usize,
        pad_w: usize,
        eps: f32,
        fuse_silu: bool,
    ) -> Vec<f32> {
        let oh = h + 2 * pad_h - kh + 1;
        let ow = w + 2 * pad_w - kw + 1;
        let mut out = vec![0.0f32; c_out * t_len * oh * ow];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.vae_conv3d_causal_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        x.as_ptr(),
                        gn_w.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        gn_b.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        conv_w.as_ptr(),
                        conv_b.map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                        out.as_mut_ptr(),
                        c_in as i32,
                        t_len as i32,
                        h as i32,
                        w as i32,
                        groups as i32,
                        c_out as i32,
                        kt as i32,
                        kh as i32,
                        kw as i32,
                        pad_h as i32,
                        pad_w as i32,
                        eps,
                        if fuse_silu { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let thw = t_len * h * w;
        let mut act = vec![0.0f32; c_in * thw];
        let cpg = (c_in / groups).max(1);
        for g in 0..groups {
            let c0 = g * cpg;
            let c1 = (c0 + cpg).min(c_in);
            let cnt = ((c1 - c0) * thw).max(1) as f32;
            let mut mean = 0.0f32;
            for c in c0..c1 {
                for p in 0..thw {
                    mean += x[c * thw + p];
                }
            }
            mean /= cnt;
            let mut var = 0.0f32;
            for c in c0..c1 {
                for p in 0..thw {
                    let d = x[c * thw + p] - mean;
                    var += d * d;
                }
            }
            let inv = 1.0 / (var / cnt + eps).sqrt();
            for c in c0..c1 {
                let gw = gn_w.map(|a| a[c]).unwrap_or(1.0);
                let gb = gn_b.map(|a| a[c]).unwrap_or(0.0);
                for p in 0..thw {
                    let v = (x[c * thw + p] - mean) * inv * gw + gb;
                    act[c * thw + p] = if fuse_silu { silu(v) } else { v };
                }
            }
        }
        let pad_t_left = (kt - 1) as isize;
        for oc in 0..c_out {
            let bv = conv_b.map(|b| b[oc]).unwrap_or(0.0);
            for ot in 0..t_len {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut acc = bv;
                        for ic in 0..c_in {
                            let ac = &act[ic * thw..(ic + 1) * thw];
                            let wc = &conv_w[((oc * c_in + ic) * kt * kh * kw)..((oc * c_in + ic + 1) * kt * kh * kw)];
                            for dt in 0..kt {
                                let it = ot as isize + dt as isize - pad_t_left;
                                if it < 0 || it >= t_len as isize {
                                    continue;
                                }
                                for dy in 0..kh {
                                    let iy = oy as isize + dy as isize - pad_h as isize;
                                    if iy < 0 || iy >= h as isize {
                                        continue;
                                    }
                                    for dx in 0..kw {
                                        let ix = ox as isize + dx as isize - pad_w as isize;
                                        if ix < 0 || ix >= w as isize {
                                            continue;
                                        }
                                        acc += ac[(it as usize * h + iy as usize) * w + ix as usize]
                                            * wc[(dt * kh + dy) * kw + dx];
                                    }
                                }
                            }
                        }
                        out[((oc * t_len + ot) * oh + oy) * ow + ox] = acc;
                    }
                }
            }
        }
        out
    }

    pub fn vae_upsample3d(
        &self,
        x: &[f32],
        c: usize,
        t_len: usize,
        h: usize,
        w: usize,
        scale_t: usize,
        scale_hw: usize,
    ) -> Vec<f32> {
        let ot_len = t_len * scale_t;
        let oh = h * scale_hw;
        let ow = w * scale_hw;
        let mut out = vec![0.0f32; c * ot_len * oh * ow];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.vae_upsample3d_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        x.as_ptr(),
                        out.as_mut_ptr(),
                        c as i32,
                        t_len as i32,
                        h as i32,
                        w as i32,
                        scale_t as i32,
                        scale_hw as i32,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        for ch in 0..c {
            let src = &x[ch * t_len * h * w..(ch + 1) * t_len * h * w];
            let dst = &mut out[ch * ot_len * oh * ow..(ch + 1) * ot_len * oh * ow];
            for ot in 0..ot_len {
                let it = ot / scale_t;
                for oy in 0..oh {
                    let iy = oy / scale_hw;
                    for ox in 0..ow {
                        let ix = ox / scale_hw;
                        dst[(ot * oh + oy) * ow + ox] = src[(it * h + iy) * w + ix];
                    }
                }
            }
        }
        out
    }

    pub fn video_dit_3d_rope_attn(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        t_len: usize,
        h_len: usize,
        w_len: usize,
        n_head: usize,
        dh: usize,
        theta_t: f32,
        theta_h: f32,
        theta_w: f32,
        factorized: bool,
    ) -> Vec<f32> {
        let seq = t_len * h_len * w_len;
        let mut out = vec![0.0f32; seq * n_head * dh];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.video_dit_3d_rope_attn_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        q.as_ptr(),
                        k.as_ptr(),
                        v.as_ptr(),
                        out.as_mut_ptr(),
                        t_len as i32,
                        h_len as i32,
                        w_len as i32,
                        n_head as i32,
                        dh as i32,
                        theta_t,
                        theta_h,
                        theta_w,
                        if factorized { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let mut q_rot = q.to_vec();
        let mut k_rot = k.to_vec();
        for tt in 0..t_len {
            for yy in 0..h_len {
                for xx in 0..w_len {
                    let tok = (tt * h_len + yy) * w_len + xx;
                    for h in 0..n_head {
                        let off = (tok * n_head + h) * dh;
                        apply_3d_rope_inplace(&mut q_rot[off..off + dh], tt as f32, yy as f32, xx as f32, theta_t, theta_h, theta_w);
                        apply_3d_rope_inplace(&mut k_rot[off..off + dh], tt as f32, yy as f32, xx as f32, theta_t, theta_h, theta_w);
                    }
                }
            }
        }
        if !factorized {
            return full_attn_two_segments(&q_rot, &k_rot, v, seq, &[], &[], 0, seq, n_head, dh);
        }
        let hw = h_len * w_len;
        let mut spatial_out = vec![0.0f32; seq * n_head * dh];
        for tt in 0..t_len {
            let base = tt * hw * n_head * dh;
            let len = hw * n_head * dh;
            let sub = full_attn_two_segments(
                &q_rot[base..base + len],
                &k_rot[base..base + len],
                &v[base..base + len],
                hw,
                &[],
                &[],
                0,
                hw,
                n_head,
                dh,
            );
            spatial_out[base..base + len].copy_from_slice(&sub);
        }
        let scale = 1.0 / (dh as f32).sqrt();
        let mut acc = vec![0.0f32; dh];
        for sp in 0..hw {
            for h in 0..n_head {
                for qt in 0..t_len {
                    let qh = &q_rot[((qt * hw + sp) * n_head + h) * dh..((qt * hw + sp) * n_head + h + 1) * dh];
                    acc.fill(0.0);
                    let mut m = -1e30f32;
                    let mut l = 0.0f32;
                    for kt in 0..t_len {
                        let kh = &k_rot[((kt * hw + sp) * n_head + h) * dh..((kt * hw + sp) * n_head + h + 1) * dh];
                        let vh = &spatial_out[((kt * hw + sp) * n_head + h) * dh..((kt * hw + sp) * n_head + h + 1) * dh];
                        let mut dot = 0.0f32;
                        for d in 0..dh {
                            dot += qh[d] * kh[d];
                        }
                        dot *= scale;
                        let nm = m.max(dot);
                        let a = if m > -1e29 { (m - nm).exp() } else { 0.0 };
                        let b = (dot - nm).exp();
                        l = l * a + b;
                        m = nm;
                        for d in 0..dh {
                            acc[d] = acc[d] * a + b * vh[d];
                        }
                    }
                    let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                    let oh = &mut out[((qt * hw + sp) * n_head + h) * dh..((qt * hw + sp) * n_head + h + 1) * dh];
                    for d in 0..dh {
                        oh[d] = acc[d] * inv;
                    }
                }
            }
        }
        out
    }

    pub fn audio_snake(
        &self,
        x: &[f32],
        alpha: &[f32],
        beta: Option<&[f32]>,
        channels: usize,
        length: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; channels * length];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.audio_snake_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        x.as_ptr(),
                        alpha.as_ptr(),
                        beta.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
                        out.as_mut_ptr(),
                        channels as i32,
                        length as i32,
                        if beta.is_some() { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        for c in 0..channels {
            let a = alpha[c];
            let b = beta.map(|bs| bs[c]).unwrap_or(a);
            let inv_b = if b.abs() > 1e-9 { 1.0 / b } else { 0.0 };
            for t in 0..length {
                let xv = x[c * length + t];
                let s = (a * xv).sin();
                out[c * length + t] = xv + inv_b * s * s;
            }
        }
        out
    }

    pub fn audio_conv1d_causal(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        mut state: Option<&mut [f32]>,
        c_in: usize,
        c_out: usize,
        length: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; c_out * length];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.audio_conv1d_causal_dev {
                let has_st = state.is_some();
                let st_ptr = state.as_deref_mut().map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
                let rc = unsafe {
                    f(
                        self.dev_id,
                        x.as_ptr(),
                        weight.as_ptr(),
                        bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
                        st_ptr,
                        out.as_mut_ptr(),
                        c_in as i32,
                        c_out as i32,
                        length as i32,
                        kernel_size as i32,
                        dilation as i32,
                        if has_st { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let hist = (kernel_size - 1) * dilation;
        let stride_in = hist + length;
        let mut buf = vec![0.0f32; c_in * stride_in];
        for ic in 0..c_in {
            let dst = &mut buf[ic * stride_in..(ic + 1) * stride_in];
            if let Some(ref mut st) = state {
                if hist > 0 {
                    dst[..hist].copy_from_slice(&st[ic * hist..(ic + 1) * hist]);
                }
            }
            dst[hist..].copy_from_slice(&x[ic * length..(ic + 1) * length]);
            if let Some(ref mut st) = state {
                if hist > 0 {
                    st[ic * hist..(ic + 1) * hist].copy_from_slice(&dst[length..length + hist]);
                }
            }
        }
        for oc in 0..c_out {
            let bv = bias.map(|b| b[oc]).unwrap_or(0.0);
            for t in 0..length {
                let mut acc = bv;
                for ic in 0..c_in {
                    let src = &buf[ic * stride_in..(ic + 1) * stride_in];
                    let wc = &weight[(oc * c_in + ic) * kernel_size..(oc * c_in + ic + 1) * kernel_size];
                    for k in 0..kernel_size {
                        acc += src[t + k * dilation] * wc[k];
                    }
                }
                out[oc * length + t] = acc;
            }
        }
        out
    }

    pub fn audio_conv_transpose1d(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        c_in: usize,
        c_out: usize,
        length: usize,
        kernel_size: usize,
        stride: usize,
    ) -> Vec<f32> {
        let out_len = (length - 1) * stride + kernel_size;
        let mut out = vec![0.0f32; c_out * out_len];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.audio_conv_transpose1d_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        x.as_ptr(),
                        weight.as_ptr(),
                        bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
                        out.as_mut_ptr(),
                        c_in as i32,
                        c_out as i32,
                        length as i32,
                        kernel_size as i32,
                        stride as i32,
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        for oc in 0..c_out {
            let bv = bias.map(|b| b[oc]).unwrap_or(0.0);
            let orow = &mut out[oc * out_len..(oc + 1) * out_len];
            orow.fill(bv);
            for ic in 0..c_in {
                let src = &x[ic * length..(ic + 1) * length];
                let wc = &weight[(ic * c_out + oc) * kernel_size..(ic * c_out + oc + 1) * kernel_size];
                for t in 0..length {
                    let xv = src[t];
                    let base = t * stride;
                    for k in 0..kernel_size {
                        orow[base + k] += xv * wc[k];
                    }
                }
            }
        }
        out
    }

    pub fn sparse_3d_dit_attn(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        coords_xyz: &[i32],
        neighbor_mask: Option<&[i32]>,
        n_active: usize,
        n_head: usize,
        dh: usize,
        rope_theta: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; n_active * n_head * dh];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.sparse_3d_dit_attn_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        q.as_ptr(),
                        k.as_ptr(),
                        v.as_ptr(),
                        coords_xyz.as_ptr(),
                        neighbor_mask.map(|m| m.as_ptr()).unwrap_or(std::ptr::null()),
                        out.as_mut_ptr(),
                        n_active as i32,
                        n_head as i32,
                        dh as i32,
                        rope_theta,
                        if neighbor_mask.is_some() { 1 } else { 0 },
                    )
                };
                if rc == 0 {
                    return out;
                }
            }
        }
        let mut q_rot = q.to_vec();
        let mut k_rot = k.to_vec();
        for i in 0..n_active {
            let cx = coords_xyz[i * 3] as f32;
            let cy = coords_xyz[i * 3 + 1] as f32;
            let cz = coords_xyz[i * 3 + 2] as f32;
            for h in 0..n_head {
                let off = (i * n_head + h) * dh;
                apply_3d_rope_inplace(&mut q_rot[off..off + dh], cx, cy, cz, rope_theta, rope_theta, rope_theta);
                apply_3d_rope_inplace(&mut k_rot[off..off + dh], cx, cy, cz, rope_theta, rope_theta, rope_theta);
            }
        }
        let scale = 1.0 / (dh as f32).sqrt();
        let mut acc = vec![0.0f32; dh];
        for qi in 0..n_active {
            for h in 0..n_head {
                let qh = &q_rot[(qi * n_head + h) * dh..(qi * n_head + h + 1) * dh];
                acc.fill(0.0);
                let mut m = -1e30f32;
                let mut l = 0.0f32;
                for kj in 0..n_active {
                    if let Some(mask) = neighbor_mask {
                        if mask[qi * n_active + kj] == 0 {
                            continue;
                        }
                    }
                    let kh = &k_rot[(kj * n_head + h) * dh..(kj * n_head + h + 1) * dh];
                    let vh = &v[(kj * n_head + h) * dh..(kj * n_head + h + 1) * dh];
                    let mut dot = 0.0f32;
                    for d in 0..dh {
                        dot += qh[d] * kh[d];
                    }
                    dot *= scale;
                    let nm = m.max(dot);
                    let a = if m > -1e29 { (m - nm).exp() } else { 0.0 };
                    let b = (dot - nm).exp();
                    l = l * a + b;
                    m = nm;
                    for d in 0..dh {
                        acc[d] = acc[d] * a + b * vh[d];
                    }
                }
                let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                let oh = &mut out[(qi * n_head + h) * dh..(qi * n_head + h + 1) * dh];
                for d in 0..dh {
                    oh[d] = acc[d] * inv;
                }
            }
        }
        out
    }

    pub fn sdf_flexicubes_eval(
        &self,
        sdf_grid: &[f32],
        query_pts: &[f32],
        gx: usize,
        gy: usize,
        gz: usize,
        n_pts: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut out_sdf = vec![0.0f32; n_pts];
        let mut out_grad = vec![0.0f32; n_pts * 3];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.sdf_flexicubes_eval_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        sdf_grid.as_ptr(),
                        query_pts.as_ptr(),
                        out_sdf.as_mut_ptr(),
                        out_grad.as_mut_ptr(),
                        gx as i32,
                        gy as i32,
                        gz as i32,
                        n_pts as i32,
                    )
                };
                if rc == 0 {
                    return (out_sdf, out_grad);
                }
            }
        }
        let at = |x: usize, y: usize, z: usize| -> f32 { sdf_grid[(z * gy + y) * gx + x] };
        for i in 0..n_pts {
            let px = query_pts[i * 3].clamp(0.0, (gx - 1) as f32);
            let py = query_pts[i * 3 + 1].clamp(0.0, (gy - 1) as f32);
            let pz = query_pts[i * 3 + 2].clamp(0.0, (gz - 1) as f32);
            let x0 = (px.floor() as usize).min(gx - 2);
            let y0 = (py.floor() as usize).min(gy - 2);
            let z0 = (pz.floor() as usize).min(gz - 2);
            let tx = px - x0 as f32;
            let ty = py - y0 as f32;
            let tz = pz - z0 as f32;
            let c000 = at(x0, y0, z0);
            let c100 = at(x0 + 1, y0, z0);
            let c010 = at(x0, y0 + 1, z0);
            let c110 = at(x0 + 1, y0 + 1, z0);
            let c001 = at(x0, y0, z0 + 1);
            let c101 = at(x0 + 1, y0, z0 + 1);
            let c011 = at(x0, y0 + 1, z0 + 1);
            let c111 = at(x0 + 1, y0 + 1, z0 + 1);
            let c00 = c000 * (1.0 - tx) + c100 * tx;
            let c10 = c010 * (1.0 - tx) + c110 * tx;
            let c01 = c001 * (1.0 - tx) + c101 * tx;
            let c11 = c011 * (1.0 - tx) + c111 * tx;
            let c0 = c00 * (1.0 - ty) + c10 * ty;
            let c1 = c01 * (1.0 - ty) + c11 * ty;
            out_sdf[i] = c0 * (1.0 - tz) + c1 * tz;
            let dx0 = (c100 - c000) * (1.0 - ty) + (c110 - c010) * ty;
            let dx1 = (c101 - c001) * (1.0 - ty) + (c111 - c011) * ty;
            let dy0 = (c010 - c000) * (1.0 - tx) + (c110 - c100) * tx;
            let dy1 = (c011 - c001) * (1.0 - tx) + (c111 - c101) * tx;
            out_grad[i * 3] = dx0 * (1.0 - tz) + dx1 * tz;
            out_grad[i * 3 + 1] = dy0 * (1.0 - tz) + dy1 * tz;
            out_grad[i * 3 + 2] = c1 - c0;
        }
        (out_sdf, out_grad)
    }

    pub fn decision_bidir_pool_logits(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        attn_mask: Option<&[i32]>,
        pool_query: Option<&[f32]>,
        cls_w: &[f32],
        cls_b: Option<&[f32]>,
        seq: usize,
        n_head: usize,
        dh: usize,
        pool_mode: DecisionPoolMode,
        n_classes: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let dim = n_head * dh;
        let mut out_pooled = vec![0.0f32; dim];
        let mut out_logits = vec![0.0f32; n_classes];
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.decision_bidir_pool_logits_dev {
                let rc = unsafe {
                    f(
                        self.dev_id,
                        q.as_ptr(),
                        k.as_ptr(),
                        v.as_ptr(),
                        attn_mask.map(|m| m.as_ptr()).unwrap_or(std::ptr::null()),
                        pool_query.map(|p| p.as_ptr()).unwrap_or(std::ptr::null()),
                        cls_w.as_ptr(),
                        cls_b.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
                        out_pooled.as_mut_ptr(),
                        out_logits.as_mut_ptr(),
                        seq as i32,
                        n_head as i32,
                        dh as i32,
                        pool_mode as i32,
                        n_classes as i32,
                    )
                };
                if rc == 0 {
                    return (out_pooled, out_logits);
                }
            }
        }
        let scale = 1.0 / (dh as f32).sqrt();
        let mut ctx = vec![0.0f32; seq * dim];
        let mut acc = vec![0.0f32; dh];
        for qi in 0..seq {
            if attn_mask.map(|m| m[qi] == 0).unwrap_or(false) {
                continue;
            }
            for h in 0..n_head {
                let qh = &q[(qi * n_head + h) * dh..(qi * n_head + h + 1) * dh];
                acc.fill(0.0);
                let mut m = -1e30f32;
                let mut l = 0.0f32;
                for kj in 0..seq {
                    if attn_mask.map(|am| am[kj] == 0).unwrap_or(false) {
                        continue;
                    }
                    let kh = &k[(kj * n_head + h) * dh..(kj * n_head + h + 1) * dh];
                    let vh = &v[(kj * n_head + h) * dh..(kj * n_head + h + 1) * dh];
                    let mut dot = 0.0f32;
                    for d in 0..dh {
                        dot += qh[d] * kh[d];
                    }
                    dot *= scale;
                    let nm = m.max(dot);
                    let a = if m > -1e29 { (m - nm).exp() } else { 0.0 };
                    let b = (dot - nm).exp();
                    l = l * a + b;
                    m = nm;
                    for d in 0..dh {
                        acc[d] = acc[d] * a + b * vh[d];
                    }
                }
                let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                let oh = &mut ctx[(qi * n_head + h) * dh..(qi * n_head + h + 1) * dh];
                for d in 0..dh {
                    oh[d] = acc[d] * inv;
                }
            }
        }
        match pool_mode {
            DecisionPoolMode::Cls => {
                out_pooled.copy_from_slice(&ctx[..dim]);
            }
            DecisionPoolMode::AttentionPool => {
                if let Some(pq) = pool_query {
                    let mut wts = vec![0.0f32; seq];
                    let mut mx = -1e30f32;
                    let pscale = 1.0 / (dim as f32).sqrt();
                    for t in 0..seq {
                        if attn_mask.map(|am| am[t] == 0).unwrap_or(false) {
                            continue;
                        }
                        let mut dot = 0.0f32;
                        let ct = &ctx[t * dim..(t + 1) * dim];
                        for d in 0..dim {
                            dot += ct[d] * pq[d];
                        }
                        wts[t] = dot * pscale;
                        if wts[t] > mx {
                            mx = wts[t];
                        }
                    }
                    let mut sum = 0.0f32;
                    for t in 0..seq {
                        if attn_mask.map(|am| am[t] == 0).unwrap_or(false) {
                            wts[t] = 0.0;
                        } else {
                            wts[t] = (wts[t] - mx).exp();
                            sum += wts[t];
                        }
                    }
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    for t in 0..seq {
                        let wt = wts[t] * inv;
                        let ct = &ctx[t * dim..(t + 1) * dim];
                        for d in 0..dim {
                            out_pooled[d] += wt * ct[d];
                        }
                    }
                }
            }
            DecisionPoolMode::Mean => {
                let mut valid = 0usize;
                for t in 0..seq {
                    if attn_mask.map(|am| am[t] == 0).unwrap_or(false) {
                        continue;
                    }
                    valid += 1;
                    let ct = &ctx[t * dim..(t + 1) * dim];
                    for d in 0..dim {
                        out_pooled[d] += ct[d];
                    }
                }
                let inv = if valid > 0 { 1.0 / valid as f32 } else { 0.0 };
                for v in &mut out_pooled {
                    *v *= inv;
                }
            }
        }
        for c in 0..n_classes {
            let mut acc_c = cls_b.map(|b| b[c]).unwrap_or(0.0);
            let wr = &cls_w[c * dim..(c + 1) * dim];
            for d in 0..dim {
                acc_c += out_pooled[d] * wr[d];
            }
            out_logits[c] = acc_c;
        }
        (out_pooled, out_logits)
    }
}

impl DualBlackholeMesh {
    pub fn tp2_ring_attn(
        &self,
        q0: &[f32],
        k0: &[f32],
        v0: &[f32],
        q1: &[f32],
        k1: &[f32],
        v1: &[f32],
        seq0: usize,
        seq1: usize,
        n_head: usize,
        dh: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        #[cfg(unix)]
        if let Some(ops) = load_native_modality_ops() {
            if let Some(f) = ops.tp2_ring_attn_dev {
                let mut out0 = vec![0.0f32; seq0 * n_head * dh];
                let mut out1 = vec![0.0f32; seq1 * n_head * dh];
                let rc = unsafe {
                    f(
                        self.chip0.dev_id,
                        self.chip1.dev_id,
                        q0.as_ptr(),
                        k0.as_ptr(),
                        v0.as_ptr(),
                        q1.as_ptr(),
                        k1.as_ptr(),
                        v1.as_ptr(),
                        out0.as_mut_ptr(),
                        out1.as_mut_ptr(),
                        seq0 as i32,
                        seq1 as i32,
                        n_head as i32,
                        dh as i32,
                    )
                };
                if rc == 0 {
                    return (out0, out1);
                }
            }
        }
        std::thread::scope(|sc| {
            let h0 = sc.spawn(|| full_attn_two_segments(q0, k0, v0, seq0, k1, v1, seq1, seq0, n_head, dh));
            let h1 = sc.spawn(|| full_attn_two_segments(q1, k0, v0, seq0, k1, v1, seq1, seq1, n_head, dh));
            (h0.join().unwrap(), h1.join().unwrap())
        })
    }

    pub fn tp2_video_ring_attn(
        &self,
        q0: &[f32],
        k0: &[f32],
        v0: &[f32],
        q1: &[f32],
        k1: &[f32],
        v1: &[f32],
        t0: usize,
        t1: usize,
        hw: usize,
        n_head: usize,
        dh: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        self.tp2_ring_attn(q0, k0, v0, q1, k1, v1, t0 * hw, t1 * hw, n_head, dh)
    }
}
