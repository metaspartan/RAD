use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use std::path::{Path, PathBuf};
use crate::arch::config::LlmConfig;
use crate::arch::ops_ext;
use crate::arch::q4hc::{self, HcState, StackedMoeFfn, StackedMoeScratch};
use crate::arch::qsa::QsaState;
use crate::arch::standard::{DenseMlp, StandardLlm};
use crate::mtp_policy::{AdaptiveMtpPolicy, MtpDraftVocab};
use crate::ops;
use crate::weights::{dev_alloc, dev_copy_from, GpuLinear, LinearFormat, WeightSource};

#[cfg(target_os = "macos")]
extern "C" {
    fn rad_llm_mtp_anchor_residual(
        stream: HipStream,
        last_target: *const f32,
        target_mix: *const f32,
        head_mix: *const f32,
        out_res: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        strength: f32,
    ) -> i32;
    fn rad_llm_mtp_fuse_fc_hc(
        stream: HipStream,
        emb_f32: *const f32,
        hid_f32: *const f32,
        norm_emb_w: *const f32,
        norm_hid_w: *const f32,
        w_fe: *const u8,
        w_fh: *const u8,
        xq_emb: *mut core::ffi::c_void,
        xq_hid: *mut core::ffi::c_void,
        streams_out: *mut f32,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
        w_fmt: i32,
        grouped_hnorm: i32,
        eps: f32,
        norm_offset: f32,
    ) -> i32;
}

#[cfg(not(target_os = "macos"))]
type MtpAnchorFn = unsafe extern "C" fn(
    HipStream,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    f32,
) -> i32;

#[cfg(target_os = "linux")]
unsafe fn lookup_mtp_anchor_sym() -> Option<MtpAnchorFn> {
    extern "C" {
        fn dlsym(handle: *mut core::ffi::c_void, symbol: *const i8) -> *mut core::ffi::c_void;
    }
    let p = dlsym(core::ptr::null_mut(), b"rad_llm_mtp_anchor_residual\0".as_ptr() as *const i8);
    if p.is_null() { None } else { Some(core::mem::transmute::<*mut core::ffi::c_void, MtpAnchorFn>(p)) }
}

#[cfg(target_os = "windows")]
unsafe fn lookup_mtp_anchor_sym() -> Option<MtpAnchorFn> {
    extern "system" {
        fn GetModuleHandleA(name: *const u8) -> *mut core::ffi::c_void;
        fn GetProcAddress(module: *mut core::ffi::c_void, name: *const u8) -> *const core::ffi::c_void;
    }
    let h = GetModuleHandleA(b"rad_ops.dll\0".as_ptr());
    if h.is_null() {
        return None;
    }
    let p = GetProcAddress(h, b"rad_llm_mtp_anchor_residual\0".as_ptr());
    if p.is_null() { None } else { Some(core::mem::transmute::<*const core::ffi::c_void, MtpAnchorFn>(p)) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn call_mtp_anchor_residual(
    stream: HipStream,
    last_target: *const f32,
    target_mix: *const f32,
    head_mix: *const f32,
    out_res: *mut f32,
    n_embd: i32,
    hc_mult: i32,
    strength: f32,
) -> i32 {
    #[cfg(target_os = "macos")]
    {
        rad_llm_mtp_anchor_residual(stream, last_target, target_mix, head_mix, out_res, n_embd, hc_mult, strength)
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        static FN_PTR: std::sync::OnceLock<Option<MtpAnchorFn>> = std::sync::OnceLock::new();
        if let Some(f) = *FN_PTR.get_or_init(|| lookup_mtp_anchor_sym()) {
            f(stream, last_target, target_mix, head_mix, out_res, n_embd, hc_mult, strength)
        } else {
            1
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = (stream, last_target, target_mix, head_mix, out_res, n_embd, hc_mult, strength);
        1
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn call_mtp_fuse_fc_hc(
    stream: HipStream,
    emb_f32: *const f32,
    hid_f32: *const f32,
    norm_emb_w: *const f32,
    norm_hid_w: *const f32,
    w_fe: *const u8,
    w_fh: *const u8,
    xq_emb: *mut core::ffi::c_void,
    xq_hid: *mut core::ffi::c_void,
    streams_out: *mut f32,
    n_embd: i32,
    hc_mult: i32,
    b: i32,
    w_fmt: i32,
    grouped_hnorm: i32,
    eps: f32,
    norm_offset: f32,
) -> i32 {
    #[cfg(target_os = "macos")]
    {
        rad_llm_mtp_fuse_fc_hc(
            stream,
            emb_f32,
            hid_f32,
            norm_emb_w,
            norm_hid_w,
            w_fe,
            w_fh,
            xq_emb,
            xq_hid,
            streams_out,
            n_embd,
            hc_mult,
            b,
            w_fmt,
            grouped_hnorm,
            eps,
            norm_offset,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            stream, emb_f32, hid_f32, norm_emb_w, norm_hid_w, w_fe, w_fh, xq_emb, xq_hid,
            streams_out, n_embd, hc_mult, b, w_fmt, grouped_hnorm, eps, norm_offset,
        );
        1
    }
}

fn mtp_wide_copy_enabled() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("RAD_MTP_WIDE_COPY").map(|v| v != "0").unwrap_or(true))
}

fn mtp_fuse_inputs_enabled() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("RAD_MTP_FUSE_INPUTS").map(|v| v != "0").unwrap_or(true))
}

fn mtp_next_state_strength() -> f32 {
    static VAL: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        match std::env::var("RAD_MTP_NEXT_STATE") {
            Ok(raw) => {
                let t = raw.trim().to_ascii_lowercase();
                if t.is_empty() {
                    0.5
                } else if matches!(t.as_str(), "0" | "false" | "no" | "off") {
                    0.0
                } else {
                    match t.parse::<f32>() {
                        Ok(v) if v.is_finite() && v > 0.0 => v,
                        _ => 0.5,
                    }
                }
            }
            Err(_) => 0.5,
        }
    })
}

fn mtp_grouped_hnorm() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("RAD_MTP_GROUPED_HNORM").map(|v| v == "1").unwrap_or(false))
}

fn mtp_no_suffix() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("RAD_MTP_NO_SUFFIX").map(|v| v == "1").unwrap_or(false))
}

fn mtp_short_direct() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("RAD_MTP_SHORT_DIRECT").map(|v| v == "1").unwrap_or(false))
}

enum MtpMlp {
    Dense {
        w_gate: GpuLinear,
        w_up: GpuLinear,
        w_down: GpuLinear,
    },
    Moe {
        ffn: StackedMoeFfn,
        scratch: StackedMoeScratch,
        router_logits: DevBuf,
        moe_accum: DevBuf,
        moe_cfg: LlmConfig,
    },
}

pub use crate::suffix_spec::SuffixIndex;

#[derive(Clone)]
pub struct MtpPrefixSnap {
    pub mtp_pos: usize,
    pub k_bytes: Vec<u8>,
    pub v_bytes: Vec<u8>,
    pub qsa_k_raw: Vec<u8>,
    pub qsa_k_pool: Vec<u8>,
    pub qsa_k_pool_s: Vec<u8>,
}

pub struct QwenMtpDrafter {
    pub n_embd: usize,
    pub hid_dim: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub dh: usize,
    pub n_ff: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rope_neox: i32,
    pub eps: f32,
    pub norm_offset: f32,
    pub q_has_gate: bool,
    pub kv_tq_bits: i32,
    pub max_ctx: usize,
    pub max_batch: usize,
    pub default_depth: usize,
    pub mtp_pos: usize,
    fr_vocab_limit: usize,
    active_draft_vocab: usize,
    fr_oor_count: usize,
    pre_fc_norm_emb: DevBuf,
    pre_fc_norm_hid: DevBuf,
    fc: Option<GpuLinear>,
    fc_emb: Option<GpuLinear>,
    fc_hid: Option<GpuLinear>,
    hc: Option<HcState>,
    qsa: Option<QsaState>,
    input_norm: Option<DevBuf>,
    post_attn_norm: Option<DevBuf>,
    q_norm: Option<DevBuf>,
    k_norm: Option<DevBuf>,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    mlp: MtpMlp,
    out_norm: Option<DevBuf>,
    draft_lm_q4: Option<GpuLinear>,
    k_cache: DevBuf,
    v_cache: DevBuf,
    d_toks: DevBuf,
    d_pos: DevBuf,
    emb_buf: DevBuf,
    concat_buf: DevBuf,
    h_buf: DevBuf,
    norm_buf: DevBuf,
    q_full_buf: DevBuf,
    q_buf: DevBuf,
    gate_q_buf: DevBuf,
    k_buf: DevBuf,
    v_buf: DevBuf,
    attn_out: DevBuf,
    proj_out: DevBuf,
    gate_buf: DevBuf,
    up_buf: DevBuf,
    act_buf: DevBuf,
    xq_buf: DevBuf,
    h_chain: DevBuf,
    d_confs: DevBuf,
    last_target_res: DevBuf,
    target_mix_buf: DevBuf,
    anchored_h_buf: DevBuf,
    has_target_anchor: bool,
    target_mix_ready: bool,
    kv_only_deferred: bool,
    deferred_last_tok: i32,
    deferred_last_pos: usize,
    last_used_short_copy: bool,
    draft_vocab: Option<MtpDraftVocab>,
    draft_vocab_tier: u8,
    copy_window_stage: usize,
    last_copy_draft_len: std::cell::Cell<usize>,
    policy: AdaptiveMtpPolicy,
    suffix: SuffixIndex,
    stream: HipStream,
    step_b1_graph: Option<rad_hip::CapturedGraph>,
    step_b1_warmed: bool,
    step_b1_failed: bool,
    sync_graphs: Vec<(usize, usize, rad_hip::CapturedGraph)>,
    sync_warmed: Vec<(usize, usize)>,
    sync_failed: Vec<(usize, usize)>,
}

unsafe impl Send for QwenMtpDrafter {}

fn resolve_mtp_path(path: &Path) -> PathBuf {
    if path.is_file() {
        return path.to_path_buf();
    }
    let cand = path.join("model_mtp.safetensors");
    if cand.is_file() {
        return cand;
    }
    path.to_path_buf()
}

impl QwenMtpDrafter {
    pub fn load(path: &Path, target: &StandardLlm, prefer_q4: bool) -> Result<Self> {
        let resolved = resolve_mtp_path(path);
        let src = WeightSource::open_filtered(&resolved, Some("mtp."))?;
        let is_gguf = src.is_gguf();
        let lin_fmt = if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let norm_offset = target.cfg.norm_weight_offset;
        let gguf_blk = target.cfg.n_layer;
        let p_gguf = format!("blk.{gguf_blk}");
        let is_gguf_nextn = is_gguf && src.has_tensor(&format!("{p_gguf}.nextn.eh_proj.weight"));
        let n_embd = target.cfg.n_embd;
        let n_head = target.cfg.n_head;
        let n_head_kv = target.cfg.n_head_kv;
        let dh = target.cfg.head_dim;
        let q_dim = n_head * dh;
        let kv_dim = n_head_kv * dh;
        let max_ctx = target.max_ctx;
        let max_batch = target.max_batch.min(512).max(128);
        let hc = HcState::try_load_mtp(&src, &target.cfg, lin_fmt, max_batch)?;
        let qsa_prefix = if is_gguf_nextn { p_gguf.clone() } else { "mtp.layers.0".to_string() };
        let qsa = QsaState::try_new_single(&src, &target.cfg, is_gguf_nextn, &qsa_prefix, max_ctx, max_batch)?;
        let hid_dim = hc.as_ref().map(|h| h.hc_dim).unwrap_or(n_embd);

        let (pre_fc_norm_emb, pre_fc_norm_hid, fc, fc_emb, fc_hid, input_norm, post_attn_norm, q_norm, k_norm, wq, wk, wv, wo, out_norm) = if is_gguf_nextn {
            let pre_fc_norm_emb = src.load_f32_dev(&format!("{p_gguf}.nextn.enorm.weight"))?;
            let pre_fc_norm_hid = src.load_f32_dev(&format!("{p_gguf}.nextn.hnorm.weight"))?;
            let (fc, fc_emb, fc_hid) = if hc.is_some() {
                let eh_name = format!("{p_gguf}.nextn.eh_proj.weight");
                let fe = src.load_linear_gpu_sliced(&eh_name, None, lin_fmt, None, Some(0..n_embd), false)?;
                let fh = src.load_linear_gpu_sliced(&eh_name, None, lin_fmt, None, Some(n_embd..2 * n_embd), false)?;
                (None, Some(fe), Some(fh))
            } else {
                (Some(src.load_linear_gpu(&format!("{p_gguf}.nextn.eh_proj.weight"), None, lin_fmt)?), None, None)
            };
            let input_norm = if hc.is_some() {
                None
            } else {
                Some(src.load_f32_dev(&format!("{p_gguf}.attn_norm.weight"))?)
            };
            let post_attn_norm = if hc.is_some() {
                None
            } else {
                Some(src.load_f32_dev_first(&[
                    &format!("{p_gguf}.post_attention_norm.weight"),
                    &format!("{p_gguf}.ffn_norm.weight"),
                ])?)
            };
            let q_norm = src.load_f32_dev(&format!("{p_gguf}.attn_q_norm.weight")).ok();
            let k_norm = src.load_f32_dev(&format!("{p_gguf}.attn_k_norm.weight")).ok();
            let wq = src.load_linear_gpu(&format!("{p_gguf}.attn_q.weight"), Some(&format!("{p_gguf}.attn_q.bias")), lin_fmt)?;
            let wk = src.load_linear_gpu(&format!("{p_gguf}.attn_k.weight"), Some(&format!("{p_gguf}.attn_k.bias")), lin_fmt)?;
            let wv = src.load_linear_gpu(&format!("{p_gguf}.attn_v.weight"), Some(&format!("{p_gguf}.attn_v.bias")), lin_fmt)?;
            let wo = src.load_linear_gpu(&format!("{p_gguf}.attn_output.weight"), Some(&format!("{p_gguf}.attn_output.bias")), lin_fmt)?;
            let out_norm = if hc.is_some() {
                None
            } else {
                Some(src.load_f32_dev_first(&[
                    &format!("{p_gguf}.nextn.shared_head_norm.weight"),
                    "output_norm.weight",
                ])?)
            };
            (pre_fc_norm_emb, pre_fc_norm_hid, fc, fc_emb, fc_hid, input_norm, post_attn_norm, q_norm, k_norm, wq, wk, wv, wo, out_norm)
        } else {
            let is_qwen4_zero_offset = norm_offset == 0.0
                && matches!(target.cfg.arch, crate::arch::ArchKind::Qwen4 | crate::arch::ArchKind::Qwen4Moe);
            let en_name = src
                .first_existing(&["mtp.pre_fc_norm_embedding.weight", "pre_fc_norm_embedding.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing mtp.pre_fc_norm_embedding.weight"))?;
            let pre_fc_norm_emb = if is_qwen4_zero_offset {
                let mut v = src.load_f32(en_name)?;
                let mean = if v.is_empty() { 0.0f32 } else { v.iter().copied().sum::<f32>() / (v.len() as f32) };
                if mean < 0.0 {
                    for x in &mut v {
                        *x += 1.0f32;
                    }
                }
                crate::weights::upload_f32(&v)?
            } else {
                src.load_f32_dev(en_name)?
            };
            let pre_fc_norm_hid = if hc.is_some() {
                let hn_name = src
                    .first_existing(&["mtp.pre_fc_norm_hidden.weight", "pre_fc_norm_hidden.weight"])
                    .ok_or_else(|| anyhow::anyhow!("missing mtp.pre_fc_norm_hidden.weight"))?;
                let mut v = src.load_f32(hn_name)?;
                let add = if norm_offset != 0.0 {
                    norm_offset
                } else if is_qwen4_zero_offset {
                    let mean = if v.is_empty() { 0.0f32 } else { v.iter().copied().sum::<f32>() / (v.len() as f32) };
                    if mean < 0.0 { 1.0f32 } else { 0.0f32 }
                } else {
                    0.0f32
                };
                if add != 0.0 {
                    for x in &mut v {
                        *x += add;
                    }
                }
                crate::weights::upload_f32(&v)?
            } else {
                src.load_f32_dev_first(&[
                    "mtp.pre_fc_norm_hidden.weight",
                    "pre_fc_norm_hidden.weight",
                ])?
            };
            let (fc, fc_emb, fc_hid) = if hc.is_some() {
                let fe_n = src
                    .first_existing(&["mtp.fc_embedding.weight", "fc_embedding.weight"])
                    .ok_or_else(|| anyhow::anyhow!("missing mtp.fc_embedding.weight"))?;
                let fh_n = src
                    .first_existing(&["mtp.fc_hidden.weight", "fc_hidden.weight"])
                    .ok_or_else(|| anyhow::anyhow!("missing mtp.fc_hidden.weight"))?;
                (
                    None,
                    Some(src.load_linear_gpu(fe_n, None, lin_fmt)?),
                    Some(src.load_linear_gpu(fh_n, None, lin_fmt)?),
                )
            } else {
                let fc_name = src
                    .first_existing(&["mtp.fc.weight", "fc.weight"])
                    .ok_or_else(|| anyhow::anyhow!("missing mtp.fc.weight in {}", resolved.display()))?;
                (Some(src.load_linear_gpu(fc_name, None, lin_fmt)?), None, None)
            };
            let input_norm = if hc.is_some() {
                None
            } else {
                Some(src.load_f32_dev_first(&[
                    "mtp.layers.0.input_layernorm.weight",
                    "layers.0.input_layernorm.weight",
                ])?)
            };
            let post_attn_norm = if hc.is_some() {
                None
            } else {
                Some(src.load_f32_dev_first(&[
                    "mtp.layers.0.post_attention_layernorm.weight",
                    "layers.0.post_attention_layernorm.weight",
                ])?)
            };
            let q_norm = src
                .load_f32_dev_first(&[
                    "mtp.layers.0.self_attn.q_norm.weight",
                    "layers.0.self_attn.q_norm.weight",
                ])
                .ok();
            let k_norm = src
                .load_f32_dev_first(&[
                    "mtp.layers.0.self_attn.k_norm.weight",
                    "layers.0.self_attn.k_norm.weight",
                ])
                .ok();
            let wq_name = src
                .first_existing(&["mtp.layers.0.self_attn.q_proj.weight", "layers.0.self_attn.q_proj.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing mtp q_proj"))?;
            let wk_name = src
                .first_existing(&["mtp.layers.0.self_attn.k_proj.weight", "layers.0.self_attn.k_proj.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing mtp k_proj"))?;
            let wv_name = src
                .first_existing(&["mtp.layers.0.self_attn.v_proj.weight", "layers.0.self_attn.v_proj.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing mtp v_proj"))?;
            let wo_name = src
                .first_existing(&["mtp.layers.0.self_attn.o_proj.weight", "layers.0.self_attn.o_proj.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing mtp o_proj"))?;
            let wq = src.load_linear_gpu(wq_name, None, lin_fmt)?;
            let wk = src.load_linear_gpu(wk_name, None, lin_fmt)?;
            let wv = src.load_linear_gpu(wv_name, None, lin_fmt)?;
            let wo = src.load_linear_gpu(wo_name, None, lin_fmt)?;
            let out_norm = if hc.is_some() {
                None
            } else {
                Some(src.load_f32_dev_first(&["mtp.norm.weight", "norm.weight"])?)
            };
            (pre_fc_norm_emb, pre_fc_norm_hid, fc, fc_emb, fc_hid, input_norm, post_attn_norm, q_norm, k_norm, wq, wk, wv, wo, out_norm)
        };

        let q_has_gate = wq.n_out == q_dim * 2;

        let (mlp, n_ff) = if is_gguf_nextn && src.has_tensor(&format!("{p_gguf}.ffn_gate_exps.weight")) {
            let ffn = q4hc::load_stacked_moe_gguf_resident(&src, gguf_blk, lin_fmt)?;
            let n_expert = ffn.n_expert;
            let n_ff_exp = ffn.n_ff_exp;
            let sh_ff = ffn.shared.as_ref().map(|m| m.w_gate.n_out).unwrap_or(n_ff_exp);
            let mut moe_cfg = target.cfg.clone();
            moe_cfg.n_expert = n_expert;
            moe_cfg.n_expert_used = target.cfg.n_expert_used.max(8).min(n_expert);
            moe_cfg.n_ff_exp = n_ff_exp;
            let scratch = StackedMoeScratch::new(max_batch, moe_cfg.n_expert_used, n_ff_exp)?;
            let router_logits = dev_alloc(max_batch * n_expert * 4)?;
            let moe_accum = dev_alloc(max_batch * n_embd * 4)?;
            (
                MtpMlp::Moe { ffn, scratch, router_logits, moe_accum, moe_cfg },
                n_ff_exp.max(sh_ff),
            )
        } else if is_gguf_nextn {
            let w_gate = src.load_linear_gpu(&format!("{p_gguf}.ffn_gate.weight"), None, lin_fmt)?;
            let w_up = src.load_linear_gpu(&format!("{p_gguf}.ffn_up.weight"), None, lin_fmt)?;
            let w_down = src.load_linear_gpu(&format!("{p_gguf}.ffn_down.weight"), None, lin_fmt)?;
            let ff = w_gate.n_out;
            (MtpMlp::Dense { w_gate, w_up, w_down }, ff)
        } else if let Some(gu_name) = src.first_existing(&[
            "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
            "layers.0.mlp.switch_mlp.gate_proj.weight",
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "layers.0.mlp.experts.gate_up_proj",
            "mtp.layers.0.mlp.experts.0.gate_proj.weight",
            "layers.0.mlp.experts.0.gate_proj.weight",
        ]) {
            let r_name = src
                .first_existing(&["mtp.layers.0.mlp.gate.weight", "layers.0.mlp.gate.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing mtp mlp.gate.weight"))?;
            let router = src.load_linear_gpu(r_name, None, LinearFormat::F32)?;
            let (w_gate_exps, w_up_exps, w_down_exps, n_expert, n_ff_exp, _) = if gu_name.contains("switch_mlp") {
                let sw_base = gu_name.strip_suffix(".gate_proj.weight").unwrap();
                src.load_safetensors_mlx_switch_moe_q4(
                    &format!("{sw_base}.gate_proj"),
                    &format!("{sw_base}.up_proj"),
                    &format!("{sw_base}.down_proj"),
                )?
            } else if gu_name.ends_with(".0.gate_proj.weight") {
                let exp_base = gu_name.strip_suffix(".0.gate_proj.weight").unwrap();
                let n_exp = if target.cfg.n_expert > 0 { target.cfg.n_expert } else { router.n_out };
                src.load_safetensors_experts_unfused_q4(exp_base, n_exp)?
            } else {
                let dn_name = src
                    .first_existing(&["mtp.layers.0.mlp.experts.down_proj", "layers.0.mlp.experts.down_proj"])
                    .ok_or_else(|| anyhow::anyhow!("missing mtp experts.down_proj"))?;
                src.load_safetensors_experts_stacked_q4(gu_name, dn_name)?
            };
            let shared = if let (Some(sg), Some(su), Some(sd)) = (
                src.first_existing(&["mtp.layers.0.mlp.shared_expert.gate_proj.weight", "layers.0.mlp.shared_expert.gate_proj.weight"]),
                src.first_existing(&["mtp.layers.0.mlp.shared_expert.up_proj.weight", "layers.0.mlp.shared_expert.up_proj.weight"]),
                src.first_existing(&["mtp.layers.0.mlp.shared_expert.down_proj.weight", "layers.0.mlp.shared_expert.down_proj.weight"]),
            ) {
                Some(DenseMlp {
                    w_gate: src.load_linear_gpu(sg, None, lin_fmt)?,
                    w_up: src.load_linear_gpu(su, None, lin_fmt)?,
                    w_down: src.load_linear_gpu(sd, None, lin_fmt)?,
                    rot_in: false,
                    rot_down: false,
                })
            } else {
                None
            };
            let shared_gate = src
                .load_f32_dev_first(&[
                    "mtp.layers.0.mlp.shared_expert_gate.weight",
                    "layers.0.mlp.shared_expert_gate.weight",
                ])
                .ok();
            let sh_ff = shared.as_ref().map(|m| m.w_gate.n_out).unwrap_or(n_ff_exp);
            let mut moe_cfg = target.cfg.clone();
            moe_cfg.n_expert = n_expert;
            moe_cfg.n_expert_used = target.cfg.n_expert_used.max(8).min(n_expert);
            moe_cfg.n_ff_exp = n_ff_exp;
            let scratch = StackedMoeScratch::new(max_batch, moe_cfg.n_expert_used, n_ff_exp)?;
            let router_logits = dev_alloc(max_batch * n_expert * 4)?;
            let moe_accum = dev_alloc(max_batch * n_embd * 4)?;
            let ffn = StackedMoeFfn {
                router,
                router_bias: None,
                w_gate_exps,
                w_up_exps,
                w_down_exps,
                w_gate_s2: None,
                w_up_s2: None,
                w_down_s2: None,
                gguf_iq_types: None,
                exl3_i8_bits: None,
                ssd_stream: None,
                tt_moe_handle: None,
                n_expert,
                exp_start: 0,
                exp_count: n_expert,
                n_ff_exp,
                shared,
                shared_gate,
            };
            (
                MtpMlp::Moe { ffn, scratch, router_logits, moe_accum, moe_cfg },
                n_ff_exp.max(sh_ff),
            )
        } else {
            let wg_name = src
                .first_existing(&["mtp.layers.0.mlp.gate_proj.weight", "layers.0.mlp.gate_proj.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing mtp mlp.gate_proj"))?;
            let wu_name = src
                .first_existing(&["mtp.layers.0.mlp.up_proj.weight", "layers.0.mlp.up_proj.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing mtp mlp.up_proj"))?;
            let wd_name = src
                .first_existing(&["mtp.layers.0.mlp.down_proj.weight", "layers.0.mlp.down_proj.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing mtp mlp.down_proj"))?;
            let w_gate = src.load_linear_gpu(wg_name, None, lin_fmt)?;
            let w_up = src.load_linear_gpu(wu_name, None, lin_fmt)?;
            let w_down = src.load_linear_gpu(wd_name, None, lin_fmt)?;
            let ff = w_gate.n_out;
            (MtpMlp::Dense { w_gate, w_up, w_down }, ff)
        };
        let kv_tq_bits = target.kv_tq_bits;
        let (k_bytes, v_bytes) = StandardLlm::kv_layer_bytes(max_ctx, n_head_kv, dh, kv_tq_bits);
        let mut k_cache = dev_alloc(k_bytes)?;
        let mut v_cache = dev_alloc(v_bytes)?;
        let _ = k_cache.zero();
        let _ = v_cache.zero();

        let max_k = (2 * n_embd).max(n_ff).max(q_dim).max(hid_dim);
        let xq_bytes = max_batch * (max_k / 32 + 1) * 40;
        let default_depth = std::env::var("RAD_MTP_DEPTH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if hc.is_some() { 3 } else { 4 })
            .clamp(1, 12);
        let use_q4_lm = prefer_q4
            && !target.can_screen_lm_head(1)
            && std::env::var("RAD_MTP_LM_Q8").map(|v| v != "1").unwrap_or(true);
        let draft_lm_q4 = if use_q4_lm {
            target.build_q4_draft_lm_head().ok().flatten()
        } else {
            None
        };
        let default_fr = if target.cfg.vocab_size >= 131072 {
            if hc.is_some() { 32768usize } else { 49152usize }
        } else {
            0usize
        };
        let fr_vocab_limit = std::env::var("RAD_MTP_FR_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_fr);
        let fr_vocab_limit = if fr_vocab_limit > 0 && fr_vocab_limit < target.cfg.vocab_size {
            fr_vocab_limit & !31usize
        } else {
            0
        };
        let env_prefix_set = std::env::var("RAD_MTP_DRAFT_PREFIX").is_ok();
        let (draft_vocab, draft_vocab_tier) = if !env_prefix_set
            && hc.is_some()
            && target.cfg.vocab_size >= 131072
            && std::env::var("RAD_MTP_DRAFT_SUBSET").map(|v| v != "0").unwrap_or(true)
        {
            (MtpDraftVocab::try_new_with_prefix(target, 32_768)?, 0u8)
        } else {
            (MtpDraftVocab::try_new(target)?, 2u8)
        };
        let policy = AdaptiveMtpPolicy::new(hc.is_some(), target.can_screen_lm_head(1));

        Ok(Self {
            n_embd,
            hid_dim,
            n_head,
            n_head_kv,
            dh,
            n_ff,
            rope_dim: target.cfg.rope_dim,
            rope_theta: target.cfg.rope_theta,
            rope_neox: if target.cfg.rope_neox { 1 } else { 0 },
            eps: target.cfg.rms_eps,
            norm_offset,
            q_has_gate,
            kv_tq_bits,
            max_ctx,
            max_batch,
            default_depth,
            mtp_pos: 0,
            fr_vocab_limit,
            active_draft_vocab: fr_vocab_limit,
            fr_oor_count: 0,
            pre_fc_norm_emb,
            pre_fc_norm_hid,
            fc,
            fc_emb,
            fc_hid,
            hc,
            qsa,
            input_norm,
            post_attn_norm,
            q_norm,
            k_norm,
            wq,
            wk,
            wv,
            wo,
            mlp,
            out_norm,
            draft_lm_q4,
            k_cache,
            v_cache,
            d_toks: dev_alloc(max_batch * 4)?,
            d_pos: dev_alloc(max_batch * 4)?,
            emb_buf: dev_alloc(max_batch * n_embd * 4)?,
            concat_buf: dev_alloc(max_batch * 2 * n_embd * 4)?,
            h_buf: dev_alloc(max_batch * hid_dim * 4)?,
            norm_buf: dev_alloc(max_batch * n_embd * 4)?,
            q_full_buf: dev_alloc(max_batch * q_dim * 2 * 4)?,
            q_buf: dev_alloc(max_batch * q_dim * 4)?,
            gate_q_buf: dev_alloc(max_batch * q_dim * 4)?,
            k_buf: dev_alloc(max_batch * kv_dim * 4)?,
            v_buf: dev_alloc(max_batch * kv_dim * 4)?,
            attn_out: dev_alloc(max_batch * q_dim * 4)?,
            proj_out: dev_alloc(max_batch * n_embd * 4)?,
            gate_buf: dev_alloc(max_batch * n_ff * 4)?,
            up_buf: dev_alloc(max_batch * n_ff * 4)?,
            act_buf: dev_alloc(max_batch * n_ff * 4)?,
            xq_buf: dev_alloc(xq_bytes)?,
            h_chain: dev_alloc(hid_dim * 4)?,
            d_confs: dev_alloc(max_batch * 4)?,
            last_target_res: dev_alloc(hid_dim * 4)?,
            target_mix_buf: dev_alloc(n_embd * 4)?,
            anchored_h_buf: dev_alloc(hid_dim * 4)?,
            has_target_anchor: false,
            target_mix_ready: false,
            kv_only_deferred: false,
            deferred_last_tok: 0,
            deferred_last_pos: 0,
            last_used_short_copy: false,
            draft_vocab,
            draft_vocab_tier,
            copy_window_stage: 0,
            last_copy_draft_len: std::cell::Cell::new(0),
            policy,
            suffix: SuffixIndex::new(),
            stream: target.stream_handle(),
            step_b1_graph: None,
            step_b1_warmed: false,
            step_b1_failed: false,
            sync_graphs: Vec::new(),
            sync_warmed: Vec::new(),
            sync_failed: Vec::new(),
        })
    }

    pub fn reset(&mut self) {
        self.mtp_pos = 0;
        self.active_draft_vocab = self.fr_vocab_limit;
        self.fr_oor_count = 0;
        self.has_target_anchor = false;
        self.target_mix_ready = false;
        self.kv_only_deferred = false;
        self.deferred_last_tok = 0;
        self.deferred_last_pos = 0;
        self.last_used_short_copy = false;
        self.copy_window_stage = 0;
        self.last_copy_draft_len.set(0);
        if let Some(ref mut dv) = self.draft_vocab {
            dv.reset_dynamic();
        }
        self.policy.reset();
        self.suffix.reset();
    }

    fn note_vocab_tokens(&mut self, toks: &[i32]) {
        if let Some(ref mut dv) = self.draft_vocab {
            let before = dv.packed_len();
            dv.observe(toks);
            if self.draft_vocab_tier == 0 {
                for &t in toks {
                    if t >= 32_768 && (t as usize) < 248_000 {
                        self.fr_oor_count += 1;
                    }
                }
                let _ = before;
            }
            return;
        }
        let lim = self.active_draft_vocab;
        if lim == 0 {
            return;
        }
        let non_ascii_floor = lim.max(98304);
        for &t in toks {
            if t >= 0 {
                let tu = t as usize;
                if tu >= non_ascii_floor && tu < 248000 {
                    self.fr_oor_count += 1;
                    if self.fr_oor_count >= 2 {
                        self.active_draft_vocab = 0;
                        return;
                    }
                }
            }
        }
    }

    pub fn observe_tokens(&mut self, toks: &[i32]) {
        self.note_vocab_tokens(toks);
        self.suffix.extend(toks);
    }

    fn wide_copy_draft_cap(&self, max_len: usize) -> usize {
        if !mtp_wide_copy_enabled() {
            return max_len.min(12);
        }
        const WINDOWS: [usize; 4] = [23, 63, 103, 127];
        WINDOWS[self.copy_window_stage.min(3)].min(max_len)
    }

    pub fn propose_suffix(&self, max_len: usize) -> Option<Vec<i32>> {
        if mtp_no_suffix() {
            return None;
        }
        let cap = if self.hc.is_some() {
            self.wide_copy_draft_cap(max_len)
        } else {
            max_len.min(127)
        };
        if self.hc.is_some() && !mtp_short_direct() && !self.suffix.has_long_copy_streak(12) {
            return None;
        }
        let toks = self.suffix.propose(cap)?;
        self.last_copy_draft_len.set(toks.len());
        Some(toks)
    }

    pub fn propose_suffix_adaptive(
        &mut self,
        corpus: Option<&crate::suffix_spec::SuffixCorpus>,
        stats: &crate::suffix_spec::AdaptiveSuffixStats,
        max_len: usize,
    ) -> Option<Vec<i32>> {
        if mtp_no_suffix() {
            return None;
        }
        let cap = if self.hc.is_some() {
            self.wide_copy_draft_cap(max_len)
        } else {
            max_len.min(127)
        };
        let min_match = if self.hc.is_some() && !mtp_short_direct() { 12 } else { 3 };
        let draft = self.suffix.propose_adaptive(corpus, stats, cap, min_match, 0.18, 1.8)?;
        self.last_copy_draft_len.set(draft.tokens.len());
        Some(draft.tokens)
    }

    pub fn observe_suffix_verdict(
        &mut self,
        stats: &mut crate::suffix_spec::AdaptiveSuffixStats,
        num_accepted: usize,
    ) {
        self.suffix.observe_verdict(stats, num_accepted);
    }

    fn forward_batch_dev(
        &mut self,
        target: &StandardLlm,
        toks: &[i32],
        hid_ptr: *const f32,
        pos0: usize,
        tail_mode: u8,
        copy_hc_to_hbuf: bool,
    ) -> Result<()> {
        let b = toks.len();
        if b == 0 || b > self.max_batch || pos0 + b > self.max_ctx {
            anyhow::bail!("mtp forward_batch_dev out of bounds b={b} pos0={pos0}");
        }
        let s = self.stream;
        let pos_ids: Vec<i32> = (0..b).map(|i| (pos0 + i) as i32).collect();
        let tb = unsafe { std::slice::from_raw_parts(toks.as_ptr() as *const u8, b * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_toks, tb, Some(s))?;
        dev_copy_from(&mut self.d_pos, pb, Some(s))?;
        self.forward_dev_inner(
            s,
            target,
            self.d_toks.ptr as *const i32,
            self.d_pos.ptr as *const i32,
            self.d_pos.ptr as *const i32,
            hid_ptr,
            pos0,
            b,
            tail_mode,
            copy_hc_to_hbuf,
        )
    }

    fn forward_dev_inner(
        &self,
        s: HipStream,
        target: &StandardLlm,
        d_tok_ptr: *const i32,
        d_pos_ptr: *const i32,
        d_kv_pos_ptr: *const i32,
        hid_ptr: *const f32,
        pos0: usize,
        b: usize,
        tail_mode: u8,
        copy_hc_to_hbuf: bool,
    ) -> Result<()> {
        let n_embd_i = self.n_embd as i32;
        target.embed_tokens_into_dev_on(s, d_tok_ptr, self.emb_buf.ptr as *mut f32, b)?;
        let can_fuse_q8 = (!cfg!(target_os = "macos") || b == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0;
        if let Some(ref hc) = self.hc {
            let fe = self.fc_emb.as_ref().ok_or_else(|| anyhow::anyhow!("missing mtp fc_emb"))?;
            let fh = self.fc_hid.as_ref().ok_or_else(|| anyhow::anyhow!("missing mtp fc_hid"))?;
            let w_fmt = match (fe.fmt, fh.fmt) {
                (LinearFormat::Q4_0, LinearFormat::Q4_0) => 2i32,
                (LinearFormat::Q8_0, LinearFormat::Q8_0) => 8i32,
                _ => 0i32,
            };
            let nblk = self.n_embd >> 5;
            let fused_ok = w_fmt != 0
                && mtp_fuse_inputs_enabled()
                && b <= 16
                && hc.hc_mult == 4
                && (self.n_embd & 31) == 0
                && fe.bias.is_none()
                && fh.bias.is_none()
                && self.concat_buf.len >= b * hc.hc_mult * nblk * 40
                && unsafe {
                    call_mtp_fuse_fc_hc(
                        s,
                        self.emb_buf.ptr as *const f32,
                        hid_ptr,
                        self.pre_fc_norm_emb.ptr as *const f32,
                        self.pre_fc_norm_hid.ptr as *const f32,
                        fe.w.ptr as *const u8,
                        fh.w.ptr as *const u8,
                        self.xq_buf.ptr,
                        self.concat_buf.ptr,
                        hc.streams.ptr as *mut f32,
                        n_embd_i,
                        hc.hc_mult as i32,
                        b as i32,
                        w_fmt,
                        if mtp_grouped_hnorm() { 1 } else { 0 },
                        self.eps,
                        self.norm_offset,
                    ) == 0
                };
            if !fused_ok {
                unsafe {
                    ops_ext::rad_llm_rmsnorm(
                        s,
                        self.emb_buf.ptr as *const f32,
                        self.pre_fc_norm_emb.ptr as *const f32,
                        self.norm_buf.ptr as *mut f32,
                        n_embd_i,
                        b as i32,
                        self.eps,
                        self.norm_offset,
                    );
                }
                fe.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                unsafe {
                    if mtp_grouped_hnorm() {
                        ops_ext::rad_llm_hc_group_rmsnorm(
                            s,
                            hid_ptr,
                            self.pre_fc_norm_hid.ptr as *const f32,
                            hc.norm_buf.ptr as *mut f32,
                            n_embd_i,
                            hc.hc_mult as i32,
                            b as i32,
                            self.eps,
                        );
                    } else {
                        ops_ext::rad_llm_rmsnorm(
                            s,
                            hid_ptr,
                            self.pre_fc_norm_hid.ptr as *const f32,
                            hc.norm_buf.ptr as *mut f32,
                            self.hid_dim as i32,
                            b as i32,
                            self.eps,
                            0.0,
                        );
                    }
                }
                fh.matmul(s, hc.norm_buf.ptr as *const f32, self.xq_buf.ptr, hc.streams.ptr as *mut f32, b * hc.hc_mult)?;
                unsafe {
                    ops_ext::rad_llm_hc_inject(
                        s,
                        hc.streams.ptr as *mut f32,
                        hc.norm_buf.ptr as *const f32,
                        self.proj_out.ptr as *const f32,
                        std::ptr::null(),
                        n_embd_i,
                        hc.hc_mult as i32,
                        b as i32,
                    );
                }
            }
            let attn_q8 = hc.pre_sublayer(s, 0, false, &self.norm_buf, self.xq_buf.ptr, b, self.eps, 0.0, true)?;
            if !attn_q8 {
                unsafe {
                    ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
                }
            }
        } else {
            let fc = self.fc.as_ref().ok_or_else(|| anyhow::anyhow!("missing mtp fc"))?;
            let in_norm = self.input_norm.as_ref().ok_or_else(|| anyhow::anyhow!("missing mtp input_norm"))?;
            unsafe {
                ops_ext::rad_llm_mtp_pre_fc(
                    s,
                    self.emb_buf.ptr as *const f32,
                    hid_ptr,
                    self.pre_fc_norm_emb.ptr as *const f32,
                    self.pre_fc_norm_hid.ptr as *const f32,
                    self.concat_buf.ptr as *mut f32,
                    n_embd_i,
                    b as i32,
                    self.eps,
                    self.norm_offset,
                );
            }
            fc.matmul(s, self.concat_buf.ptr as *const f32, self.xq_buf.ptr, self.h_buf.ptr as *mut f32, b)?;
            let fuse_q8 = if can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s,
                    self.h_buf.ptr as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    in_norm.ptr as *const f32,
                    self.norm_buf.ptr as *mut f32,
                    self.xq_buf.ptr,
                    n_embd_i,
                    b as i32,
                    self.eps,
                    self.norm_offset,
                    fuse_q8,
                );
                if fuse_q8 == 0 {
                    ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
                }
            }
        }
        let q_dst = if self.q_has_gate { self.q_full_buf.ptr as *mut f32 } else { self.q_buf.ptr as *mut f32 };
        let qn_ptr = self.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
        let kn_ptr = self.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
        let use_tq = self.kv_tq_bits > 0;
        let split_tail = (tail_mode == 1) || (tail_mode == 2 && b > 1);
        let eff_b = if split_tail { 1 } else { b };
        let eff_pos0 = if split_tail { pos0 + b - 1 } else { pos0 };
        if split_tail {
            let max_pair_b = if cfg!(target_os = "macos") { 16 } else { 8 };
            let mut kv_pair_done = false;
            if b >= 1
                && b <= max_pair_b
                && self.wk.bias.is_none()
                && self.wv.bias.is_none()
                && matches!(self.wk.fmt, LinearFormat::Q4_0)
                && matches!(self.wv.fmt, LinearFormat::Q4_0)
            {
                kv_pair_done = unsafe {
                    ops_ext::rad_llm_pair_q4_b14(
                        s,
                        self.wk.w.ptr as *const u8,
                        self.wv.w.ptr as *const u8,
                        self.xq_buf.ptr,
                        self.k_buf.ptr as *mut f32,
                        self.v_buf.ptr as *mut f32,
                        self.wk.n_out as i32,
                        self.wv.n_out as i32,
                        self.wk.n_in as i32,
                        b as i32,
                    ) == 0
                };
            }
            if !kv_pair_done {
                self.wk.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.k_buf.ptr as *mut f32, b)?;
                self.wv.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.v_buf.ptr as *mut f32, b)?;
            }
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    self.q_buf.ptr as *mut f32,
                    self.k_buf.ptr as *mut f32,
                    self.v_buf.ptr as *const f32,
                    qn_ptr,
                    kn_ptr,
                    self.k_cache.ptr as *mut u16,
                    self.v_cache.ptr as *mut u16,
                    d_pos_ptr,
                    d_kv_pos_ptr,
                    b as i32,
                    0,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.rope_dim as i32,
                    self.max_ctx as i32,
                    self.rope_theta,
                    self.eps,
                    self.rope_neox,
                    self.norm_offset,
                    if use_tq { 0 } else { 1 },
                );
                if use_tq {
                    ops_ext::rad_llm_tq_store_kv(
                        s,
                        self.k_buf.ptr as *const f32,
                        self.v_buf.ptr as *const f32,
                        self.k_cache.ptr as *mut u32,
                        self.v_cache.ptr as *mut u32,
                        d_kv_pos_ptr,
                        b as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.kv_tq_bits,
                    );
                }
            }
            if let Some(ref qsa) = self.qsa {
                qsa.run_prep_k_only(s, 0, 0, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, d_pos_ptr, d_kv_pos_ptr, b, self.rope_dim as i32, self.rope_theta, self.eps, self.rope_neox, self.norm_offset)?;
            }
            if tail_mode == 1 {
                return Ok(());
            }
            let last = b - 1;
            unsafe {
                rad_hip::hipMemcpyAsync(
                    self.norm_buf.ptr,
                    (self.norm_buf.ptr as *const f32).add(last * self.n_embd) as *const core::ffi::c_void,
                    self.n_embd * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    s,
                );
                if let Some(ref hc) = self.hc {
                    rad_hip::hipMemcpyAsync(
                        hc.streams.ptr,
                        (hc.streams.ptr as *const f32).add(last * self.hid_dim) as *const core::ffi::c_void,
                        self.hid_dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                    rad_hip::hipMemcpyAsync(
                        hc.inject_g_buf.ptr,
                        (hc.inject_g_buf.ptr as *const f32).add(last * hc.hc_mult) as *const core::ffi::c_void,
                        hc.hc_mult * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                } else {
                    rad_hip::hipMemcpyAsync(
                        self.h_buf.ptr,
                        (self.h_buf.ptr as *const f32).add(last * self.n_embd) as *const core::ffi::c_void,
                        self.n_embd * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                }
            }
            self.wq.matmul(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, q_dst, 1)?;
            if self.q_has_gate {
                unsafe {
                    ops_ext::rad_llm_q_gate_split(
                        s,
                        self.q_full_buf.ptr as *const f32,
                        self.q_buf.ptr as *mut f32,
                        self.gate_q_buf.ptr as *mut f32,
                        self.n_head as i32,
                        self.dh as i32,
                        1,
                    );
                }
            }
            let qsa_tail_ready = if let Some(ref qsa) = self.qsa {
                if eff_pos0 + 1 <= qsa.top_k_blocks * qsa.kpool {
                    false
                } else {
                    unsafe {
                        let dp_last = d_pos_ptr.add(last);
                        let dk_last = d_kv_pos_ptr.add(last);
                        let d_p0 = if !cfg!(target_os = "macos") { dk_last } else { std::ptr::null() };
                        qsa.run_prep_and_select(s, 0, 0, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, dp_last, dk_last, d_p0, eff_pos0 as i32, 1, self.rope_dim as i32, self.rope_theta, self.eps, self.rope_neox, self.norm_offset, false)?
                    }
                }
            } else { false };
            unsafe {
                let dp_last = d_pos_ptr.add(last);
                let dk_last = d_kv_pos_ptr.add(last);
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    self.q_buf.ptr as *mut f32,
                    self.k_buf.ptr as *mut f32,
                    self.v_buf.ptr as *const f32,
                    qn_ptr,
                    kn_ptr,
                    self.k_cache.ptr as *mut u16,
                    self.v_cache.ptr as *mut u16,
                    dp_last,
                    dk_last,
                    1,
                    self.n_head as i32,
                    0,
                    self.dh as i32,
                    self.rope_dim as i32,
                    self.max_ctx as i32,
                    self.rope_theta,
                    self.eps,
                    self.rope_neox,
                    self.norm_offset,
                    0,
                );
                let d_p0_t = if !cfg!(target_os = "macos") { dk_last } else { std::ptr::null() };
                if use_tq {
                    let mut qsa_ok = false;
                    if qsa_tail_ready {
                        if let Some(ref qsa) = self.qsa {
                            qsa_ok = qsa.run_sparse_tq(s, self.q_buf.ptr as *const f32, self.k_cache.ptr as *const u32, self.v_cache.ptr as *const u32, std::ptr::null(), self.attn_out.ptr as *mut f32, d_p0_t, eff_pos0 as i32, 1, self.n_head as i32, self.n_head_kv as i32, self.dh as i32, 0.0, self.kv_tq_bits, false);
                        }
                    }
                    let mut dpos_ok = qsa_ok;
                    if !dpos_ok && !cfg!(target_os = "macos") {
                        dpos_ok = ops_ext::rad_llm_gqa_batch_tq_dpos(
                            s,
                            self.q_buf.ptr as *const f32,
                            self.k_cache.ptr as *const u32,
                            self.v_cache.ptr as *const u32,
                            std::ptr::null(),
                            self.attn_out.ptr as *mut f32,
                            dk_last,
                            1,
                            self.n_head as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            0,
                            0.0,
                            self.kv_tq_bits,
                            0,
                        ) == 0;
                    }
                    if !dpos_ok {
                        ops_ext::rad_llm_gqa_decode_tq(
                            s,
                            self.q_buf.ptr as *const f32,
                            self.k_cache.ptr as *const u32,
                            self.v_cache.ptr as *const u32,
                            self.attn_out.ptr as *mut f32,
                            (eff_pos0 + 1) as i32,
                            self.n_head as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            0,
                            0.0,
                            self.kv_tq_bits,
                        );
                    }
                } else if qsa_tail_ready && self.qsa.as_ref().map(|qsa| qsa.run_sparse_f16(s, self.q_buf.ptr as *const f32, self.k_cache.ptr as *const u16, self.v_cache.ptr as *const u16, std::ptr::null(), self.attn_out.ptr as *mut f32, d_p0_t, eff_pos0 as i32, 1, self.n_head as i32, self.n_head_kv as i32, self.dh as i32, 0.0, false)).unwrap_or(false) {
                } else if !cfg!(target_os = "macos") {
                    ops_ext::rad_llm_gqa_decode_dpos(
                        s,
                        self.q_buf.ptr as *const f32,
                        self.k_cache.ptr as *const u16,
                        self.v_cache.ptr as *const u16,
                        self.attn_out.ptr as *mut f32,
                        dk_last,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.max_ctx as i32,
                        0,
                        0.0,
                    );
                } else {
                    ops_ext::rad_llm_gqa_decode(
                        s,
                        self.q_buf.ptr as *const f32,
                        self.k_cache.ptr as *const u16,
                        self.v_cache.ptr as *const u16,
                        self.attn_out.ptr as *mut f32,
                        (eff_pos0 + 1) as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.max_ctx as i32,
                        0,
                        0.0,
                    );
                }
                if self.q_has_gate {
                    ops_ext::rad_llm_elem_gate_mul(
                        s,
                        self.attn_out.ptr as *mut f32,
                        self.gate_q_buf.ptr as *const f32,
                        (self.n_head * self.dh) as i32,
                        1,
                    );
                }
            }
        } else {
            let mut qkv_done = false;
            if self.wq.bias.is_none()
                && self.wk.bias.is_none()
                && self.wv.bias.is_none()
                && matches!(self.wq.fmt, LinearFormat::Q4_0)
                && matches!(self.wk.fmt, LinearFormat::Q4_0)
                && matches!(self.wv.fmt, LinearFormat::Q4_0)
            {
                if b == 1 {
                    qkv_done = unsafe {
                        ops_ext::rad_llm_qkv_b1(
                            s,
                            self.wq.w.ptr as *const u8,
                            self.wk.w.ptr as *const u8,
                            self.wv.w.ptr as *const u8,
                            self.xq_buf.ptr,
                            q_dst,
                            self.k_buf.ptr as *mut f32,
                            self.v_buf.ptr as *mut f32,
                            self.wq.n_out as i32,
                            self.wk.n_out as i32,
                            self.wq.n_in as i32,
                        ) == 0
                    };
                } else if b <= 4 {
                    qkv_done = unsafe {
                        ops_ext::rad_llm_qkv_q4_b4(
                            s,
                            self.wq.w.ptr as *const u8,
                            self.wk.w.ptr as *const u8,
                            self.wv.w.ptr as *const u8,
                            self.xq_buf.ptr,
                            q_dst,
                            self.k_buf.ptr as *mut f32,
                            self.v_buf.ptr as *mut f32,
                            self.wq.n_out as i32,
                            self.wk.n_out as i32,
                            self.wq.n_in as i32,
                            b as i32,
                        ) == 0
                    };
                }
            }
            if !qkv_done {
                self.wq.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, q_dst, b)?;
                self.wk.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.k_buf.ptr as *mut f32, b)?;
                self.wv.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.v_buf.ptr as *mut f32, b)?;
            }
            if self.q_has_gate {
                unsafe {
                    ops_ext::rad_llm_q_gate_split(
                        s,
                        self.q_full_buf.ptr as *const f32,
                        self.q_buf.ptr as *mut f32,
                        self.gate_q_buf.ptr as *mut f32,
                        self.n_head as i32,
                        self.dh as i32,
                        b as i32,
                    );
                }
            }
            let qsa_step_ready = if let Some(ref qsa) = self.qsa {
                if pos0 + b <= qsa.top_k_blocks * qsa.kpool {
                    qsa.run_prep_k_only(s, 0, 0, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, d_pos_ptr, d_kv_pos_ptr, b, self.rope_dim as i32, self.rope_theta, self.eps, self.rope_neox, self.norm_offset)?;
                    false
                } else {
                    let d_p0 = if b == 1 && !cfg!(target_os = "macos") && !d_kv_pos_ptr.is_null() { d_kv_pos_ptr } else { std::ptr::null() };
                    qsa.run_prep_and_select(s, 0, 0, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, d_pos_ptr, d_kv_pos_ptr, d_p0, pos0 as i32, b, self.rope_dim as i32, self.rope_theta, self.eps, self.rope_neox, self.norm_offset, false)?
                }
            } else { false };
            let d_p0_step = if b == 1 && !cfg!(target_os = "macos") && !d_kv_pos_ptr.is_null() { d_kv_pos_ptr } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    self.q_buf.ptr as *mut f32,
                    self.k_buf.ptr as *mut f32,
                    self.v_buf.ptr as *const f32,
                    qn_ptr,
                    kn_ptr,
                    self.k_cache.ptr as *mut u16,
                    self.v_cache.ptr as *mut u16,
                    d_pos_ptr,
                    d_kv_pos_ptr,
                    b as i32,
                    self.n_head as i32,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.rope_dim as i32,
                    self.max_ctx as i32,
                    self.rope_theta,
                    self.eps,
                    self.rope_neox,
                    self.norm_offset,
                    if use_tq { 0 } else { 1 },
                );
                if use_tq {
                    ops_ext::rad_llm_tq_store_kv(
                        s,
                        self.k_buf.ptr as *const f32,
                        self.v_buf.ptr as *const f32,
                        self.k_cache.ptr as *mut u32,
                        self.v_cache.ptr as *mut u32,
                        d_kv_pos_ptr,
                        b as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.kv_tq_bits,
                    );
                    if qsa_step_ready && self.qsa.as_ref().map(|qsa| qsa.run_sparse_tq(s, self.q_buf.ptr as *const f32, self.k_cache.ptr as *const u32, self.v_cache.ptr as *const u32, std::ptr::null(), self.attn_out.ptr as *mut f32, d_p0_step, pos0 as i32, b, self.n_head as i32, self.n_head_kv as i32, self.dh as i32, 0.0, self.kv_tq_bits, false)).unwrap_or(false) {
                    } else if b == 1 {
                        let mut dpos_ok = false;
                        if !cfg!(target_os = "macos") {
                            dpos_ok = ops_ext::rad_llm_gqa_batch_tq_dpos(
                                s,
                                self.q_buf.ptr as *const f32,
                                self.k_cache.ptr as *const u32,
                                self.v_cache.ptr as *const u32,
                                std::ptr::null(),
                                self.attn_out.ptr as *mut f32,
                                d_kv_pos_ptr,
                                1,
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.dh as i32,
                                0,
                                0.0,
                                self.kv_tq_bits,
                                0,
                            ) == 0;
                        }
                        if !dpos_ok {
                            ops_ext::rad_llm_gqa_decode_tq(
                                s,
                                self.q_buf.ptr as *const f32,
                                self.k_cache.ptr as *const u32,
                                self.v_cache.ptr as *const u32,
                                self.attn_out.ptr as *mut f32,
                                (pos0 + 1) as i32,
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.dh as i32,
                                0,
                                0.0,
                                self.kv_tq_bits,
                            );
                        }
                    } else {
                        ops_ext::rad_llm_gqa_batch_tq(
                            s,
                            self.q_buf.ptr as *const f32,
                            self.k_cache.ptr as *const u32,
                            self.v_cache.ptr as *const u32,
                            std::ptr::null(),
                            self.attn_out.ptr as *mut f32,
                            pos0 as i32,
                            b as i32,
                            self.n_head as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            0,
                            0.0,
                            self.kv_tq_bits,
                            0,
                        );
                    }
                } else if qsa_step_ready && self.qsa.as_ref().map(|qsa| qsa.run_sparse_f16(s, self.q_buf.ptr as *const f32, self.k_cache.ptr as *const u16, self.v_cache.ptr as *const u16, std::ptr::null(), self.attn_out.ptr as *mut f32, d_p0_step, pos0 as i32, b, self.n_head as i32, self.n_head_kv as i32, self.dh as i32, 0.0, false)).unwrap_or(false) {
                } else if b == 1 {
                    if !cfg!(target_os = "macos") && !d_kv_pos_ptr.is_null() {
                        ops_ext::rad_llm_gqa_decode_dpos(
                            s,
                            self.q_buf.ptr as *const f32,
                            self.k_cache.ptr as *const u16,
                            self.v_cache.ptr as *const u16,
                            self.attn_out.ptr as *mut f32,
                            d_kv_pos_ptr,
                            self.n_head as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            self.max_ctx as i32,
                            0,
                            0.0,
                        );
                    } else {
                        ops_ext::rad_llm_gqa_decode(
                            s,
                            self.q_buf.ptr as *const f32,
                            self.k_cache.ptr as *const u16,
                            self.v_cache.ptr as *const u16,
                            self.attn_out.ptr as *mut f32,
                            (pos0 + 1) as i32,
                            self.n_head as i32,
                            self.n_head_kv as i32,
                            self.dh as i32,
                            self.max_ctx as i32,
                            0,
                            0.0,
                        );
                    }
                } else {
                    ops_ext::rad_llm_gqa_prefill(
                        s,
                        self.q_buf.ptr as *const f32,
                        self.k_cache.ptr as *const u16,
                        self.v_cache.ptr as *const u16,
                        std::ptr::null(),
                        self.attn_out.ptr as *mut f32,
                        pos0 as i32,
                        b as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.max_ctx as i32,
                        0,
                        0.0,
                        0,
                    );
                }
                if self.q_has_gate {
                    ops_ext::rad_llm_elem_gate_mul(
                        s,
                        self.attn_out.ptr as *mut f32,
                        self.gate_q_buf.ptr as *const f32,
                        (self.n_head * self.dh) as i32,
                        b as i32,
                    );
                }
            }
        }
        let b = eff_b;
        let can_fuse_q8 = (!cfg!(target_os = "macos") || b == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0;
        self.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
        let mlp_is_dense = matches!(self.mlp, MtpMlp::Dense { .. });
        let mut hc_ffn_q8_ready = false;
        if let Some(ref hc) = self.hc {
            hc_ffn_q8_ready = hc.post_attn_pre_ffn(s, 0, &self.proj_out, &self.norm_buf, self.xq_buf.ptr, b, self.eps, 0.0, true)?;
            if mlp_is_dense && !hc_ffn_q8_ready {
                unsafe {
                    ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
                }
            }
        } else {
            let pan = self.post_attn_norm.as_ref().ok_or_else(|| anyhow::anyhow!("missing mtp post_attn_norm"))?;
            let ffn_fuse_q8 = if mlp_is_dense && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s,
                    self.h_buf.ptr as *mut f32,
                    self.proj_out.ptr as *const f32,
                    std::ptr::null(),
                    pan.ptr as *const f32,
                    self.norm_buf.ptr as *mut f32,
                    self.xq_buf.ptr,
                    n_embd_i,
                    b as i32,
                    self.eps,
                    self.norm_offset,
                    ffn_fuse_q8,
                );
                if mlp_is_dense && ffn_fuse_q8 == 0 {
                    ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
                }
            }
        }
        let mut hc_post_done = false;
        match &self.mlp {
            MtpMlp::Dense { w_gate, w_up, w_down } => {
                w_gate.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.gate_buf.ptr as *mut f32, b)?;
                w_up.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.up_buf.ptr as *mut f32, b)?;
                let dn_q8 = if matches!(w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) { 1 } else { 0 };
                unsafe {
                    ops_ext::rad_llm_act_mul_q8(
                        s,
                        self.gate_buf.ptr as *const f32,
                        self.up_buf.ptr as *const f32,
                        self.act_buf.ptr as *mut f32,
                        self.xq_buf.ptr,
                        self.n_ff as i32,
                        b as i32,
                        0,
                        dn_q8,
                    );
                }
                if dn_q8 != 0 {
                    w_down.matmul_prequant(s, self.xq_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                } else {
                    w_down.matmul(s, self.act_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                }
            }
            MtpMlp::Moe { ffn, scratch, router_logits, moe_accum, moe_cfg } => {
                let dst_routed = if ffn.shared.is_some() { moe_accum } else { &self.proj_out };
                q4hc::run_stacked_moe_routed(
                    s, ffn, scratch, moe_cfg, &self.norm_buf, &self.xq_buf, router_logits, dst_routed, b, 0, hc_ffn_q8_ready,
                )?;
                if let Some(ref sh) = ffn.shared {
                    let sh_ff = sh.w_gate.n_out as i32;
                    let dn_q8 = if matches!(sh.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) { 1 } else { 0 };
                    let mut sh_gu_fused = false;
                    if dn_q8 != 0
                        && sh.w_gate.bias.is_none()
                        && sh.w_up.bias.is_none()
                        && matches!(sh.w_gate.fmt, LinearFormat::Q4_0)
                        && matches!(sh.w_up.fmt, LinearFormat::Q4_0)
                    {
                        if b == 1 {
                            sh_gu_fused = unsafe {
                                ops_ext::rad_llm_gu_act_q8_b1(
                                    s,
                                    sh.w_gate.w.ptr as *const u8,
                                    sh.w_up.w.ptr as *const u8,
                                    self.xq_buf.ptr,
                                    self.act_buf.ptr as *mut core::ffi::c_void,
                                    sh_ff,
                                    sh.w_gate.n_in as i32,
                                    0,
                                ) == 0
                            };
                        } else if b <= 4 {
                            sh_gu_fused = unsafe {
                                ops_ext::rad_llm_gu_act_q4_b4(
                                    s,
                                    sh.w_gate.w.ptr as *const u8,
                                    sh.w_up.w.ptr as *const u8,
                                    self.xq_buf.ptr,
                                    self.act_buf.ptr as *mut core::ffi::c_void,
                                    sh_ff,
                                    sh.w_gate.n_in as i32,
                                    b as i32,
                                    0,
                                ) == 0
                            };
                        }
                    }
                    if sh_gu_fused {
                        sh.w_down.matmul_prequant(s, self.act_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                    } else {
                        sh.w_gate.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.gate_buf.ptr as *mut f32, b)?;
                        sh.w_up.matmul_prequant(s, self.xq_buf.ptr, self.norm_buf.ptr as *const f32, self.up_buf.ptr as *mut f32, b)?;
                        unsafe {
                            ops_ext::rad_llm_act_mul_q8(
                                s,
                                self.gate_buf.ptr as *const f32,
                                self.up_buf.ptr as *const f32,
                                self.act_buf.ptr as *mut f32,
                                self.xq_buf.ptr,
                                sh_ff,
                                b as i32,
                                0,
                                dn_q8,
                            );
                        }
                        if dn_q8 != 0 {
                            sh.w_down.matmul_prequant(s, self.xq_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                        } else {
                            sh.w_down.matmul(s, self.act_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                        }
                    }
                    if let Some(ref sg) = ffn.shared_gate {
                        if let Some(ref hc) = self.hc {
                            if hc.try_post_ffn_shared_moe(s, 0, &self.norm_buf, sg, &self.proj_out, moe_accum, b) {
                                hc_post_done = true;
                            }
                        }
                        if !hc_post_done {
                            q4hc::apply_shared_expert_gate_dev(s, &self.norm_buf, sg, &self.proj_out, self.n_embd, b)?;
                            unsafe {
                                ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, moe_accum.ptr as *const f32, n_embd_i, b as i32);
                            }
                        }
                    } else {
                        unsafe {
                            ops_ext::rad_llm_res_add_batch(s, self.proj_out.ptr as *mut f32, moe_accum.ptr as *const f32, n_embd_i, b as i32);
                        }
                    }
                }
            }
        }
        if let Some(ref hc) = self.hc {
            if !hc_post_done {
                hc.post_sublayer(s, 0, true, &self.proj_out, b)?;
            }
            if copy_hc_to_hbuf {
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        self.h_buf.ptr,
                        hc.streams.ptr,
                        b * self.hid_dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                }
            }
        } else {
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, self.h_buf.ptr as *mut f32, self.proj_out.ptr as *const f32, n_embd_i, b as i32);
            }
        }
        Ok(())
    }

    pub fn prefill_from_target(
        &mut self,
        target: &mut StandardLlm,
        prompt: &[i32],
        first_tok: i32,
        d_hiddens: &DevBuf,
    ) -> Result<()> {
        self.reset();
        self.note_vocab_tokens(prompt);
        self.note_vocab_tokens(&[first_tok]);
        self.suffix.index_prompt(prompt);
        self.suffix.push(first_tok);
        let p = prompt.len();
        if p == 0 {
            return Ok(());
        }
        let mut shifted = Vec::with_capacity(p);
        shifted.extend_from_slice(&prompt[1..]);
        shifted.push(first_tok);
        let mut off = 0usize;
        while off < p {
            let chunk = (p - off).min(self.max_batch);
            let h_ptr = unsafe { (d_hiddens.ptr as *const f32).add(off * self.hid_dim) };
            let tm = if off + chunk >= p { 2 } else { 1 };
            self.forward_batch_dev(target, &shifted[off..off + chunk], h_ptr, off, tm, false)?;
            off += chunk;
        }
        let h_src = self.hc.as_ref().map(|h| h.streams.ptr).unwrap_or(self.h_buf.ptr);
        let last_target_ptr = unsafe { (d_hiddens.ptr as *const f32).add((p - 1) * self.hid_dim) };
        unsafe {
            rad_hip::hipMemcpyAsync(self.h_chain.ptr, h_src, self.hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
            if self.hc.is_some() {
                rad_hip::hipMemcpyAsync(self.last_target_res.ptr, last_target_ptr as *const core::ffi::c_void, self.hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
            }
        }
        self.has_target_anchor = self.hc.is_some();
        self.target_mix_ready = false;
        self.kv_only_deferred = false;
        self.mtp_pos = p;
        Ok(())
    }

    pub fn index_suffix_prompt(&mut self, prompt: &[i32], first_tok: i32) {
        self.note_vocab_tokens(prompt);
        self.note_vocab_tokens(&[first_tok]);
        self.suffix.reset();
        self.suffix.index_prompt(prompt);
        self.suffix.push(first_tok);
    }

    pub fn prefill_chunk_from_target(
        &mut self,
        target: &StandardLlm,
        shifted: &[i32],
        hid_ptr: *const f32,
        pos0: usize,
        update_chain: bool,
    ) -> Result<()> {
        let mut off = 0usize;
        let total = shifted.len();
        while off < total {
            let chunk = (total - off).min(self.max_batch);
            let hp = unsafe { hid_ptr.add(off * self.hid_dim) };
            let tm = if update_chain && off + chunk >= total { 2 } else { 1 };
            self.forward_batch_dev(target, &shifted[off..off + chunk], hp, pos0 + off, tm, false)?;
            off += chunk;
        }
        if update_chain && total > 0 {
            let h_src = self.hc.as_ref().map(|h| h.streams.ptr).unwrap_or(self.h_buf.ptr);
            let last_target_ptr = unsafe { hid_ptr.add((total - 1) * self.hid_dim) };
            unsafe {
                rad_hip::hipMemcpyAsync(self.h_chain.ptr, h_src, self.hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
                if self.hc.is_some() {
                    rad_hip::hipMemcpyAsync(self.last_target_res.ptr, last_target_ptr as *const core::ffi::c_void, self.hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
                }
            }
            self.has_target_anchor = self.hc.is_some();
            self.target_mix_ready = false;
            self.kv_only_deferred = false;
        }
        self.mtp_pos = pos0 + total;
        Ok(())
    }

    pub fn save_prefix_snapshot(&self, prefix_len: usize) -> Result<MtpPrefixSnap> {
        let n = prefix_len.min(self.mtp_pos);
        let (kb, vb) = StandardLlm::kv_layer_bytes(n, self.n_head_kv, self.dh, self.kv_tq_bits);
        let mut k_bytes = vec![0u8; kb];
        let mut v_bytes = vec![0u8; vb];
        if kb > 0 {
            unsafe {
                rad_hip::hipStreamSynchronize(self.stream);
                rad_hip::hipMemcpy(k_bytes.as_mut_ptr() as *mut core::ffi::c_void, self.k_cache.ptr, kb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                rad_hip::hipMemcpy(v_bytes.as_mut_ptr() as *mut core::ffi::c_void, self.v_cache.ptr, vb, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
            }
        }
        let mut qsa_k_raw = Vec::new();
        let mut qsa_k_pool = Vec::new();
        let mut qsa_k_pool_s = Vec::new();
        if let Some(ref qsa) = self.qsa {
            if let Some(Some(ref kvl)) = qsa.kv.first() {
                let n_pools = n / qsa.kpool;
                let tail_start = n_pools * qsa.kpool;
                let tail_n = n - tail_start;
                let tok_b = qsa.idx_dim * 2;
                let pool_q_b = n_pools * qsa.idx_dim;
                let pool_s_b = n_pools * 4;
                let s_off = qsa.pool_cap * qsa.idx_dim;
                qsa_k_raw = vec![0u8; tail_n * tok_b];
                qsa_k_pool = vec![0u8; pool_q_b];
                qsa_k_pool_s = vec![0u8; pool_s_b];
                unsafe {
                    for ti in 0..tail_n {
                        let rpos = (tail_start + ti) & (crate::arch::qsa::QSA_RAW_RING - 1);
                        rad_hip::hipMemcpy(
                            qsa_k_raw.as_mut_ptr().add(ti * tok_b) as *mut core::ffi::c_void,
                            (kvl.k_raw.ptr as *const u8).add(rpos * tok_b) as *const core::ffi::c_void,
                            tok_b,
                            rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                        );
                    }
                    if pool_q_b > 0 {
                        rad_hip::hipMemcpy(qsa_k_pool.as_mut_ptr() as *mut core::ffi::c_void, kvl.k_pool.ptr, pool_q_b, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                        rad_hip::hipMemcpy(
                            qsa_k_pool_s.as_mut_ptr() as *mut core::ffi::c_void,
                            (kvl.k_pool.ptr as *const u8).add(s_off) as *const core::ffi::c_void,
                            pool_s_b,
                            rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                        );
                    }
                }
            }
        }
        Ok(MtpPrefixSnap { mtp_pos: n, k_bytes, v_bytes, qsa_k_raw, qsa_k_pool, qsa_k_pool_s })
    }

    pub fn restore_prefix_snapshot(&mut self, snap: &MtpPrefixSnap) -> Result<()> {
        if !snap.k_bytes.is_empty() {
            unsafe {
                crate::arch::ops_ext::rad_llm_qsa_kmx_invalidate(self.k_cache.ptr);
                rad_hip::hipMemcpyAsync(
                    self.k_cache.ptr,
                    snap.k_bytes.as_ptr() as *const core::ffi::c_void,
                    snap.k_bytes.len(),
                    rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                    self.stream,
                );
                rad_hip::hipMemcpyAsync(
                    self.v_cache.ptr,
                    snap.v_bytes.as_ptr() as *const core::ffi::c_void,
                    snap.v_bytes.len(),
                    rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                    self.stream,
                );
            }
        }
        if let Some(ref qsa) = self.qsa {
            if let Some(Some(ref kvl)) = qsa.kv.first() {
                let tail_start = (snap.mtp_pos / qsa.kpool) * qsa.kpool;
                let tok_b = qsa.idx_dim * 2;
                let s_off = qsa.pool_cap * qsa.idx_dim;
                unsafe {
                    let tail_n = snap.qsa_k_raw.len() / tok_b.max(1);
                    for ti in 0..tail_n {
                        let rpos = (tail_start + ti) & (crate::arch::qsa::QSA_RAW_RING - 1);
                        rad_hip::hipMemcpyAsync(
                            (kvl.k_raw.ptr as *mut u8).add(rpos * tok_b) as *mut core::ffi::c_void,
                            snap.qsa_k_raw.as_ptr().add(ti * tok_b) as *const core::ffi::c_void,
                            tok_b,
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            self.stream,
                        );
                    }
                    if !snap.qsa_k_pool.is_empty() {
                        rad_hip::hipMemcpyAsync(kvl.k_pool.ptr, snap.qsa_k_pool.as_ptr() as *const core::ffi::c_void, snap.qsa_k_pool.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, self.stream);
                    }
                    if !snap.qsa_k_pool_s.is_empty() {
                        rad_hip::hipMemcpyAsync(
                            (kvl.k_pool.ptr as *mut u8).add(s_off) as *mut core::ffi::c_void,
                            snap.qsa_k_pool_s.as_ptr() as *const core::ffi::c_void,
                            snap.qsa_k_pool_s.len(),
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            self.stream,
                        );
                    }
                }
            }
        }
        self.mtp_pos = snap.mtp_pos;
        Ok(())
    }

    fn sample_draft_step(
        &self,
        target: &mut StandardLlm,
        d: usize,
        fresh_hc: bool,
        h_in: *mut f32,
        d_tok_dst: *mut i32,
        d_conf_dst: *mut f32,
        step_cfg: Option<(f32, i32, f32, f32, u64)>,
        use_subset: i32,
        n_sub: usize,
        vlim: Option<usize>,
        fuse_q8: i32,
    ) -> Result<()> {
        let s = self.stream;
        let hid_dim = self.hid_dim;
        let n_embd_i = self.n_embd as i32;
        let prequant = if let Some(ref hc) = self.hc {
            if d == 0 && !fresh_hc {
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        hc.streams.ptr,
                        h_in as *const core::ffi::c_void,
                        hid_dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                }
            }
            let q8_ok = hc.collapse_to_out(s, &self.norm_buf, self.xq_buf.ptr, 1, self.eps, 0.0, true)?;
            if !q8_ok {
                unsafe {
                    ops::rad_quantize_q8_1(s, self.norm_buf.ptr as *const f32, self.xq_buf.ptr, n_embd_i, 1);
                }
            }
            Some(self.xq_buf.ptr as *const std::ffi::c_void)
        } else {
            let on = self.out_norm.as_ref().ok_or_else(|| anyhow::anyhow!("missing mtp out_norm"))?;
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s,
                    h_in,
                    std::ptr::null(),
                    std::ptr::null(),
                    on.ptr as *const f32,
                    self.norm_buf.ptr as *mut f32,
                    self.xq_buf.ptr,
                    n_embd_i,
                    1,
                    self.eps,
                    self.norm_offset,
                    fuse_q8,
                );
            }
            if fuse_q8 != 0 { Some(self.xq_buf.ptr as *const std::ffi::c_void) } else { None }
        };
        if self.draft_lm_q4.is_none()
            && target.lm_head_screen_draft_into_dev(
                self.norm_buf.ptr as *const f32,
                prequant,
                d_tok_dst,
                d_conf_dst,
                step_cfg,
                use_subset,
                n_sub,
            )
        {
            return Ok(());
        }
        target.lm_head_sample_into_dev(
            self.draft_lm_q4.as_ref(),
            self.norm_buf.ptr as *const f32,
            prequant,
            d_tok_dst,
            step_cfg,
            vlim,
        )
    }

    pub fn sync_and_draft_chain(
        &mut self,
        target: &mut StandardLlm,
        accepted_next_toks: &[i32],
        d_accepted_hiddens: *const f32,
        pos_start: usize,
        depth: usize,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
    ) -> Result<Vec<i32>> {
        let s = self.stream;
        let hid_dim = self.hid_dim;
        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        let can_graph = !cfg!(target_os = "macos") && !no_graph;
        let can_sync_graph = can_graph && (self.kv_tq_bits > 0 || accepted_next_toks.len() == 1);
        let mut fresh_hc = false;
        if !accepted_next_toks.is_empty() {
            let acc_drafts = accepted_next_toks.len().saturating_sub(1);
            let prev_copy_len = self.last_copy_draft_len.replace(0);
            if prev_copy_len > 0 {
                if acc_drafts * 10 >= prev_copy_len * 6 && acc_drafts >= 12 {
                    self.copy_window_stage = (self.copy_window_stage + 1).min(3);
                } else if acc_drafts < 8 {
                    self.copy_window_stage = 0;
                } else {
                    self.copy_window_stage = self.copy_window_stage.saturating_sub(1);
                }
            }
            if self.last_used_short_copy {
                self.suffix.observe_short_verdict(acc_drafts);
                self.last_used_short_copy = false;
            } else {
                self.suffix.note_round_without_short_copy();
            }
            self.policy.observe_outcome(accepted_next_toks.len());
            self.note_vocab_tokens(accepted_next_toks);
            if self.draft_vocab_tier == 0 && self.fr_oor_count >= 256 {
                if let Ok(Some(mut dv_new)) = MtpDraftVocab::try_new_with_prefix(target, 49_152) {
                    dv_new.observe(self.suffix.tokens());
                    self.draft_vocab = Some(dv_new);
                    self.draft_vocab_tier = 1;
                    self.fr_oor_count = 0;
                }
            }
            let b = accepted_next_toks.len();
            let last_target_ptr = unsafe { d_accepted_hiddens.add((b - 1) * hid_dim) };
            if self.hc.is_some() && !d_accepted_hiddens.is_null() {
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        self.last_target_res.ptr,
                        last_target_ptr as *const core::ffi::c_void,
                        hid_dim * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                }
                self.has_target_anchor = true;
                self.target_mix_ready = false;
            }
            let copy_streak_kv_only = depth == 0
                && self.hc.is_some()
                && !mtp_no_suffix()
                && self.suffix.has_long_copy_streak(12);
            if copy_streak_kv_only {
                self.forward_batch_dev(target, accepted_next_toks, d_accepted_hiddens, pos_start, 1, false)?;
                self.kv_only_deferred = true;
                self.deferred_last_tok = accepted_next_toks[b - 1];
                self.deferred_last_pos = pos_start + b - 1;
                self.mtp_pos = pos_start + b;
                return Ok(Vec::new());
            }
            self.kv_only_deferred = false;
            let h_src = self.hc.as_ref().map(|h| h.streams.ptr).unwrap_or(self.h_buf.ptr);
            let mut ran_sync_graph = false;
            if can_sync_graph && b <= 4 && pos_start + b <= self.max_ctx {
                let pos_ids: Vec<i32> = (0..b).map(|i| (pos_start + i) as i32).collect();
                let tb = unsafe { std::slice::from_raw_parts(accepted_next_toks.as_ptr() as *const u8, b * 4) };
                let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
                dev_copy_from(&mut self.d_toks, tb, Some(s))?;
                dev_copy_from(&mut self.d_pos, pb, Some(s))?;
                let key = (b, d_accepted_hiddens as usize);
                let have_g = self.sync_graphs.iter().any(|(kb, kp, _)| *kb == key.0 && *kp == key.1);
                let failed_g = self.sync_failed.contains(&key);
                let warmed_g = self.sync_warmed.contains(&key);
                if !have_g && !failed_g {
                    if !warmed_g {
                        self.sync_warmed.push(key);
                        self.forward_dev_inner(
                            s, target, self.d_toks.ptr as *const i32, self.d_pos.ptr as *const i32,
                            self.d_pos.ptr as *const i32, d_accepted_hiddens, pos_start, b, 2, false,
                        )?;
                        unsafe {
                            rad_hip::hipMemcpyAsync(self.h_chain.ptr, h_src, hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                        }
                        ran_sync_graph = true;
                    } else {
                        unsafe { rad_hip::hipStreamSynchronize(s) };
                        let mut ok_cap = false;
                        let cap = unsafe {
                            rad_hip::CapturedGraph::capture(|gs| {
                                if self.forward_dev_inner(
                                    gs, target, self.d_toks.ptr as *const i32, self.d_pos.ptr as *const i32,
                                    self.d_pos.ptr as *const i32, d_accepted_hiddens, pos_start, b, 2, false,
                                ).is_ok() {
                                    rad_hip::hipMemcpyAsync(self.h_chain.ptr, h_src, hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, gs);
                                    ok_cap = true;
                                }
                            })
                        };
                        if ok_cap {
                            if let Ok(g) = cap {
                                if self.sync_graphs.len() >= 8 {
                                    self.sync_graphs.remove(0);
                                }
                                self.sync_graphs.push((key.0, key.1, g));
                            } else {
                                self.sync_failed.push(key);
                            }
                        } else {
                            self.sync_failed.push(key);
                        }
                    }
                }
                if !ran_sync_graph {
                    if let Some((_, _, ref g)) = self.sync_graphs.iter().find(|(kb, kp, _)| *kb == key.0 && *kp == key.1) {
                        g.launch_on(s).map_err(rad_hip::HipFail)?;
                        ran_sync_graph = true;
                    } else {
                        self.forward_dev_inner(
                            s, target, self.d_toks.ptr as *const i32, self.d_pos.ptr as *const i32,
                            self.d_pos.ptr as *const i32, d_accepted_hiddens, pos_start, b, 2, false,
                        )?;
                        unsafe {
                            rad_hip::hipMemcpyAsync(self.h_chain.ptr, h_src, hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                        }
                        ran_sync_graph = true;
                    }
                }
            }
            if !ran_sync_graph {
                self.forward_batch_dev(target, accepted_next_toks, d_accepted_hiddens, pos_start, 2, false)?;
                unsafe {
                    rad_hip::hipMemcpyAsync(self.h_chain.ptr, h_src, hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
            }
            fresh_hc = self.hc.is_some();
            self.mtp_pos = pos_start + accepted_next_toks.len();
        }
        if depth == 0 || self.mtp_pos >= self.max_ctx {
            return Ok(Vec::new());
        }
        if self.kv_only_deferred && self.has_target_anchor {
            let d_tok = self.deferred_last_tok;
            let d_pos = self.deferred_last_pos;
            let last_res_ptr = self.last_target_res.ptr as *const f32;
            self.forward_batch_dev(target, &[d_tok], last_res_ptr, d_pos, 0, false)?;
            let h_src = self.hc.as_ref().map(|h| h.streams.ptr).unwrap_or(self.h_buf.ptr);
            unsafe {
                rad_hip::hipMemcpyAsync(self.h_chain.ptr, h_src, hid_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            fresh_hc = self.hc.is_some();
            self.kv_only_deferred = false;
        }
        let anchor_strength = mtp_next_state_strength();
        let want_anchor = self.hc.is_some() && self.has_target_anchor && anchor_strength > 0.0;
        let (use_subset, n_sub) = if let Some(ref mut dv) = self.draft_vocab {
            let n = dv.sync_to_gpu(target, s)?;
            (2i32, n)
        } else if self.active_draft_vocab > 0 {
            (1i32, self.active_draft_vocab)
        } else {
            (0i32, 0usize)
        };
        let use_adaptive = self.policy.enabled
            && depth == self.default_depth
            && self.draft_lm_q4.is_none()
            && target.can_screen_lm_head(1);
        let max_total = if use_adaptive {
            self.policy.max_k.max(depth)
        } else {
            depth
        }
        .min(self.max_ctx - self.mtp_pos)
        .min(self.max_batch)
        .min(15);
        let k0 = depth.min(max_total);
        let max_extra = max_total.saturating_sub(k0);
        let mut can_anchor = false;
        if want_anchor && (k0 > 1 || (use_adaptive && max_extra > 0)) {
            if !self.target_mix_ready {
                if let Some(ref hc) = self.hc {
                    self.target_mix_ready = q4hc::target_mix_residual(
                        target,
                        s,
                        self.last_target_res.ptr as *const f32,
                        &self.target_mix_buf,
                        self.xq_buf.ptr,
                        hc,
                        self.eps,
                    )?;
                }
            }
            can_anchor = self.target_mix_ready;
        }
        let step_pos0 = self.mtp_pos;
        let step_pos_ids: Vec<i32> = (0..max_total).map(|i| (step_pos0 + i) as i32).collect();
        let pb = unsafe { std::slice::from_raw_parts(step_pos_ids.as_ptr() as *const u8, max_total * 4) };
        dev_copy_from(&mut self.d_pos, pb, Some(s))?;
        let can_fuse_q8 = self.n_embd <= 8192 && (self.n_embd & 31) == 0;
        let fuse_q8 = if can_fuse_q8 { 1 } else { 0 };
        let d_toks_base = self.d_toks.ptr as *mut i32;
        let d_confs_base = self.d_confs.ptr as *mut f32;
        let d_pos_base = self.d_pos.ptr as *const i32;
        let vlim = if self.active_draft_vocab > 0 { Some(self.active_draft_vocab) } else { None };
        for d in 0..k0 {
            let h_in = if d == 0 { self.h_chain.ptr as *mut f32 } else { self.h_buf.ptr as *mut f32 };
            let step_cfg = sample_cfg.map(|(t, k, p, mp, sd)| (t, k, p, mp, sd ^ ((d as u64).wrapping_mul(0x9e3779b97f4a7c15u64))));
            let d_tok_dst = unsafe { d_toks_base.add(d) };
            let d_conf_dst = if use_adaptive { unsafe { d_confs_base.add(d) } } else { std::ptr::null_mut() };
            self.sample_draft_step(target, d, fresh_hc, h_in, d_tok_dst, d_conf_dst, step_cfg, use_subset, n_sub, vlim, fuse_q8)?;
            if d + 1 < k0 {
                let d_pos_p = unsafe { d_pos_base.add(d) };
                let need_hbuf = (d + 2 < k0) || (use_adaptive && max_extra > 0);
                let mut next_h_ptr = h_in as *const f32;
                let mut used_anchor = false;
                if can_anchor {
                    if let Some(ref hc) = self.hc {
                        let rc = unsafe {
                            call_mtp_anchor_residual(
                                s,
                                self.last_target_res.ptr as *const f32,
                                self.target_mix_buf.ptr as *const f32,
                                self.norm_buf.ptr as *const f32,
                                self.anchored_h_buf.ptr as *mut f32,
                                self.n_embd as i32,
                                hc.hc_mult as i32,
                                anchor_strength,
                            )
                        };
                        if rc == 0 {
                            next_h_ptr = self.anchored_h_buf.ptr as *const f32;
                            used_anchor = true;
                        }
                    }
                }
                if d == 0 && can_graph && !used_anchor {
                    let mut ran_step = false;
                    if self.step_b1_graph.is_none() && !self.step_b1_failed {
                        if !self.step_b1_warmed {
                            self.step_b1_warmed = true;
                            self.forward_dev_inner(
                                s, target, d_tok_dst as *const i32, d_pos_p, d_pos_p,
                                next_h_ptr, step_pos0, 1, 0, true,
                            )?;
                            ran_step = true;
                        } else {
                            unsafe { rad_hip::hipStreamSynchronize(s) };
                            let mut ok_cap = false;
                            let cap = unsafe {
                                rad_hip::CapturedGraph::capture(|gs| {
                                    if self.forward_dev_inner(
                                        gs, target, d_toks_base as *const i32, d_pos_base, d_pos_base,
                                        self.h_chain.ptr as *const f32, step_pos0, 1, 0, true,
                                    ).is_ok() {
                                        ok_cap = true;
                                    }
                                })
                            };
                            if ok_cap {
                                if let Ok(g) = cap {
                                    self.step_b1_graph = Some(g);
                                } else {
                                    self.step_b1_failed = true;
                                }
                            } else {
                                self.step_b1_failed = true;
                            }
                        }
                    }
                    if !ran_step {
                        if let Some(ref g) = self.step_b1_graph {
                            g.launch_on(s).map_err(rad_hip::HipFail)?;
                        } else {
                            self.forward_dev_inner(
                                s, target, d_tok_dst as *const i32, d_pos_p, d_pos_p,
                                next_h_ptr, step_pos0, 1, 0, need_hbuf,
                            )?;
                        }
                    }
                } else {
                    self.forward_dev_inner(
                        s, target, d_tok_dst as *const i32, d_pos_p, d_pos_p,
                        next_h_ptr, step_pos0 + d, 1, 0, need_hbuf,
                    )?;
                }
            }
        }
        let mut drafts = vec![0i32; k0];
        let mut confs = if use_adaptive && max_extra > 0 { vec![0.0f32; k0] } else { Vec::new() };
        unsafe {
            rad_hip::hipMemcpyAsync(
                drafts.as_mut_ptr() as *mut core::ffi::c_void,
                self.d_toks.ptr,
                k0 * 4,
                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                s,
            );
            if !confs.is_empty() {
                rad_hip::hipMemcpyAsync(
                    confs.as_mut_ptr() as *mut core::ffi::c_void,
                    self.d_confs.ptr,
                    k0 * 4,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                    s,
                );
            }
            rad_hip::hipStreamSynchronize(s);
        }
        if let Some(eos_i) = drafts.iter().position(|&t| target.is_eos(t)) {
            drafts.truncate(eos_i + 1);
            return Ok(drafts);
        }
        if !mtp_no_suffix() && !drafts.is_empty() {
            let rem_ctx = self.max_ctx - self.mtp_pos;
            let realign_cap = self.wide_copy_draft_cap(rem_ctx).min(self.max_batch);
            let short_cap = rem_ctx.min(23).min(self.max_batch);
            if realign_cap > drafts.len() {
                if let Some(realigned) = self.suffix.propose_realigned(drafts[0], realign_cap) {
                    if realigned.len() > drafts.len() {
                        self.last_copy_draft_len.set(realigned.len());
                        return Ok(realigned);
                    }
                }
            }
            if short_cap > drafts.len() && self.hc.is_some() && !mtp_short_direct() {
                if let Some((_mlen, short_toks)) = self.suffix.propose_short_with_head(drafts[0], short_cap) {
                    if short_toks.len() > drafts.len() {
                        self.last_used_short_copy = true;
                        self.last_copy_draft_len.set(short_toks.len());
                        return Ok(short_toks);
                    }
                }
            }
        }
        if use_adaptive && max_extra > 0 {
            let extra = self.policy.extra_depth(&confs, k0, max_extra);
            if extra > 0 {
                let prev_d = k0 - 1;
                let mut prev_h = if prev_d == 0 { self.h_chain.ptr as *const f32 } else { self.h_buf.ptr as *const f32 };
                if can_anchor {
                    if let Some(ref hc) = self.hc {
                        let rc = unsafe {
                            call_mtp_anchor_residual(
                                s,
                                self.last_target_res.ptr as *const f32,
                                self.target_mix_buf.ptr as *const f32,
                                self.norm_buf.ptr as *const f32,
                                self.anchored_h_buf.ptr as *mut f32,
                                self.n_embd as i32,
                                hc.hc_mult as i32,
                                anchor_strength,
                            )
                        };
                        if rc == 0 {
                            prev_h = self.anchored_h_buf.ptr as *const f32;
                        }
                    }
                }
                let prev_tok_p = unsafe { d_toks_base.add(prev_d) as *const i32 };
                let prev_pos_p = unsafe { d_pos_base.add(prev_d) };
                self.forward_dev_inner(s, target, prev_tok_p, prev_pos_p, prev_pos_p, prev_h, step_pos0 + prev_d, 1, 0, true)?;
                let total = k0 + extra;
                for d in k0..total {
                    let h_in = self.h_buf.ptr as *mut f32;
                    let step_cfg = sample_cfg.map(|(t, k, p, mp, sd)| (t, k, p, mp, sd ^ ((d as u64).wrapping_mul(0x9e3779b97f4a7c15u64))));
                    let d_tok_dst = unsafe { d_toks_base.add(d) };
                    let d_conf_dst = unsafe { d_confs_base.add(d) };
                    self.sample_draft_step(target, d, false, h_in, d_tok_dst, d_conf_dst, step_cfg, use_subset, n_sub, vlim, fuse_q8)?;
                    if d + 1 < total {
                        let d_pos_p = unsafe { d_pos_base.add(d) };
                        let mut next_h_ptr = h_in as *const f32;
                        if can_anchor {
                            if let Some(ref hc) = self.hc {
                                let rc = unsafe {
                                    call_mtp_anchor_residual(
                                        s,
                                        self.last_target_res.ptr as *const f32,
                                        self.target_mix_buf.ptr as *const f32,
                                        self.norm_buf.ptr as *const f32,
                                        self.anchored_h_buf.ptr as *mut f32,
                                        self.n_embd as i32,
                                        hc.hc_mult as i32,
                                        anchor_strength,
                                    )
                                };
                                if rc == 0 {
                                    next_h_ptr = self.anchored_h_buf.ptr as *const f32;
                                }
                            }
                        }
                        self.forward_dev_inner(
                            s, target, d_tok_dst as *const i32, d_pos_p, d_pos_p,
                            next_h_ptr, step_pos0 + d, 1, 0, true,
                        )?;
                    }
                }
                let mut all_drafts = vec![0i32; total];
                let mut all_confs = vec![0.0f32; total];
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        all_drafts.as_mut_ptr() as *mut core::ffi::c_void,
                        self.d_toks.ptr,
                        total * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                        s,
                    );
                    rad_hip::hipMemcpyAsync(
                        all_confs.as_mut_ptr() as *mut core::ffi::c_void,
                        self.d_confs.ptr,
                        total * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                        s,
                    );
                    rad_hip::hipStreamSynchronize(s);
                }
                drafts = all_drafts;
                confs = all_confs;
            }
            self.policy.record_draft_confs(&confs);
        }
        if let Some(eos_i) = drafts.iter().position(|&t| target.is_eos(t)) {
            drafts.truncate(eos_i + 1);
        }
        Ok(drafts)
    }
}
