use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use crate::arch::config::LlmConfig;
use crate::arch::ops_ext;
use crate::arch::standard::{DenseMlp, StandardLlm};
use crate::ops;
use crate::weights::{dev_alloc, GpuLinear, LinearFormat, WeightSource};

#[cfg(target_os = "macos")]
extern "C" {
    pub(crate) fn rad_mtl_concurrent_enter(stream: HipStream);
    pub(crate) fn rad_mtl_concurrent_leave(stream: HipStream);
    pub(crate) fn rad_mtl_next_no_barrier(stream: HipStream);
    pub(crate) fn rad_mtl_qwen4_l0_pack_f16(
        stream: HipStream,
        qkv: *const f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ig: *const f32,
        table: *mut core::ffi::c_void,
        n_qkv: i32,
        n_z: i32,
        n_a: i32,
        n_b: i32,
        hc_mult: i32,
        row_off: i32,
        b: i32,
    ) -> i32;
    pub(crate) fn rad_mtl_qwen4_l0_gather_f16(
        stream: HipStream,
        table: *const core::ffi::c_void,
        d_toks: *const i32,
        qkv: *mut f32,
        z: *mut f32,
        alpha: *mut f32,
        beta: *mut f32,
        ig: *mut f32,
        n_qkv: i32,
        n_z: i32,
        n_a: i32,
        n_b: i32,
        hc_mult: i32,
        b: i32,
    ) -> i32;
    pub(crate) fn rad_mtl_gdn_in4_q4_f16(
        stream: HipStream,
        wqkv: *const u8,
        wz: *const u8,
        walpha: *const f32,
        wbeta: *const f32,
        xq: *const core::ffi::c_void,
        x_f32: *const f32,
        yqkv: *mut f32,
        yz: *mut f32,
        yalpha: *mut f32,
        ybeta: *mut f32,
        n_qkv: i32,
        n_z: i32,
        n_alpha: i32,
        n_beta: i32,
        k: i32,
        b: i32,
    ) -> i32;
    pub fn rad_mtl_gdn_conv_recur_norm_gate_q8_b1(
        stream: HipStream,
        qkv_raw: *const f32,
        conv_w: *const f32,
        conv_state: *mut f32,
        z: *const f32,
        alpha: *const f32,
        beta: *const f32,
        ssm_a: *const f32,
        ssm_dt: *const f32,
        ssm_norm: *const f32,
        ssm_state: *mut f32,
        out: *mut f32,
        q8_out: *mut core::ffi::c_void,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> i32;
    fn rad_mtl_shared_mlp_i8(
        stream: HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        w_down: *const u8,
        xq: *const core::ffi::c_void,
        sh_out: *mut f32,
        n_embd: i32,
        n_ff: i32,
        b: i32,
    ) -> i32;
    fn rad_mtl_hc_ring_prefill(
        stream: HipStream,
        mode: i32,
        norm_in: *const f32,
        gate_w: *const f32,
        delta_or_sh: *const f32,
        moe_accum: *const f32,
        streams: *mut f32,
        inject_g: *mut f32,
        w_norm: *const f32,
        w_down: *const u8,
        down_is_q8: i32,
        down_n_out: i32,
        low_rank: i32,
        w_up: *const u8,
        up_is_q8: i32,
        norm_buf: *mut f32,
        mix_buf: *mut core::ffi::c_void,
        dst: *mut f32,
        q8_out: *mut core::ffi::c_void,
        n_embd: i32,
        hc_mult: i32,
        b: i32,
        eps: f32,
        skip_f32_dst: i32,
    ) -> i32;
    fn rad_mtl_hc_fold_post_attn_q4_b14(
        stream: HipStream,
        streams: *mut f32,
        delta: *const f32,
        inject_g: *mut f32,
        norm_w: *const f32,
        w_down: *const u8,
        w_up: *const u8,
        norm_buf: *mut f32,
        low_q: *mut core::ffi::c_void,
        out: *mut f32,
        xq_out: *mut core::ffi::c_void,
        n_embd: i32,
        low_rank: i32,
        down_n_out: i32,
        hc_mult: i32,
        b: i32,
        eps: f32,
        write_q8: i32,
    ) -> i32;
    fn rad_mtl_hc_fold_shared_moe_next_q4_b14(
        stream: HipStream,
        x_norm: *const f32,
        gate_w: *const f32,
        sh_out: *const f32,
        moe_accum: *const f32,
        streams: *mut f32,
        inject_g: *mut f32,
        norm_w: *const f32,
        w_down: *const u8,
        w_up: *const u8,
        norm_buf: *mut f32,
        low_q: *mut core::ffi::c_void,
        out: *mut f32,
        xq_out: *mut core::ffi::c_void,
        n_embd: i32,
        low_rank: i32,
        down_n_out: i32,
        hc_mult: i32,
        b: i32,
        eps: f32,
        write_q8: i32,
    ) -> i32;
    fn rad_mtl_moe_gu_act_grouped_sh_q4_0(
        stream: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        xq: *const core::ffi::c_void,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        act_q8: *mut core::ffi::c_void,
        n_ff: i32,
        n_embd: i32,
        topk: i32,
        n_expert: i32,
        total_pairs: i32,
        act_kind: i32,
        sh_w_gate: *const u8,
        sh_w_up: *const u8,
        sh_act_q8: *mut core::ffi::c_void,
        b: i32,
    ) -> i32;
    fn rad_mtl_moe_dn_grouped_sh_q4_0(
        stream: HipStream,
        w_down_exps: *const u8,
        act_q8: *const core::ffi::c_void,
        d_wtop: *const f32,
        d_act_exps: *const i32,
        d_exp_offsets: *const i32,
        d_exp_pairs: *const i32,
        d_n_act: *const i32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        n_expert: i32,
        total_pairs: i32,
        sh_w_down: *const u8,
        sh_act_q8: *const core::ffi::c_void,
        sh_out_f32: *mut f32,
        b: i32,
    ) -> i32;
    fn rad_mtl_moe_gu_act_b1_sh_q4_0(
        stream: HipStream,
        w_gate_exps: *const u8,
        w_up_exps: *const u8,
        xq: *const core::ffi::c_void,
        d_itop: *const i32,
        act_q8: *mut core::ffi::c_void,
        n_ff: i32,
        n_embd: i32,
        topk: i32,
        act_kind: i32,
        sh_w_gate: *const u8,
        sh_w_up: *const u8,
        sh_act_q8: *mut core::ffi::c_void,
    ) -> i32;
    fn rad_mtl_moe_dn_b1_sh_q4_0(
        stream: HipStream,
        w_down_exps: *const u8,
        act_q8: *const core::ffi::c_void,
        d_itop: *const i32,
        d_wtop: *const f32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        topk: i32,
        sh_w_down: *const u8,
        sh_act_q8: *const core::ffi::c_void,
        sh_out_f32: *mut f32,
    ) -> i32;
}

#[cfg(not(target_os = "macos"))]
type MoeB1ShGuFn = unsafe extern "C" fn(
    HipStream,
    *const u8,
    *const u8,
    *const core::ffi::c_void,
    *const i32,
    *mut core::ffi::c_void,
    i32,
    i32,
    i32,
    i32,
    *const u8,
    *const u8,
    *mut core::ffi::c_void,
) -> i32;

#[cfg(not(target_os = "macos"))]
type MoeB1ShDnFn = unsafe extern "C" fn(
    HipStream,
    *const u8,
    *const core::ffi::c_void,
    *const i32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    *const u8,
    *const core::ffi::c_void,
    *mut f32,
) -> i32;

#[cfg(target_os = "linux")]
unsafe fn lookup_dyn_sym(name: &[u8]) -> *const core::ffi::c_void {
    extern "C" {
        fn dlsym(handle: *mut core::ffi::c_void, symbol: *const i8) -> *mut core::ffi::c_void;
    }
    dlsym(core::ptr::null_mut(), name.as_ptr() as *const i8) as *const core::ffi::c_void
}

#[cfg(target_os = "windows")]
unsafe fn lookup_dyn_sym(name: &[u8]) -> *const core::ffi::c_void {
    extern "system" {
        fn GetModuleHandleA(name: *const u8) -> *mut core::ffi::c_void;
        fn GetProcAddress(module: *mut core::ffi::c_void, name: *const u8) -> *const core::ffi::c_void;
    }
    let h = GetModuleHandleA(b"rad_ops.dll\0".as_ptr());
    if h.is_null() {
        core::ptr::null()
    } else {
        GetProcAddress(h, name.as_ptr())
    }
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
unsafe fn call_rocm_moe_gu_act_b1_sh_q4_0(
    stream: HipStream,
    w_gate_exps: *const u8,
    w_up_exps: *const u8,
    xq: *const core::ffi::c_void,
    d_itop: *const i32,
    act_q8: *mut core::ffi::c_void,
    n_ff: i32,
    n_embd: i32,
    topk: i32,
    act_kind: i32,
    sh_w_gate: *const u8,
    sh_w_up: *const u8,
    sh_act_q8: *mut core::ffi::c_void,
) -> i32 {
    static FN_PTR: std::sync::OnceLock<Option<MoeB1ShGuFn>> = std::sync::OnceLock::new();
    let f = *FN_PTR.get_or_init(|| {
        let p = lookup_dyn_sym(b"rad_rocm_moe_gu_act_b1_sh_q4_0\0");
        if p.is_null() { None } else { Some(core::mem::transmute::<*const core::ffi::c_void, MoeB1ShGuFn>(p)) }
    });
    if let Some(func) = f {
        func(stream, w_gate_exps, w_up_exps, xq, d_itop, act_q8, n_ff, n_embd, topk, act_kind, sh_w_gate, sh_w_up, sh_act_q8)
    } else {
        1
    }
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
unsafe fn call_rocm_moe_dn_b1_sh_q4_0(
    stream: HipStream,
    w_down_exps: *const u8,
    act_q8: *const core::ffi::c_void,
    d_itop: *const i32,
    d_wtop: *const f32,
    out_f32: *mut f32,
    n_embd: i32,
    n_ff: i32,
    topk: i32,
    sh_w_down: *const u8,
    sh_act_q8: *const core::ffi::c_void,
    sh_out_f32: *mut f32,
) -> i32 {
    static FN_PTR: std::sync::OnceLock<Option<MoeB1ShDnFn>> = std::sync::OnceLock::new();
    let f = *FN_PTR.get_or_init(|| {
        let p = lookup_dyn_sym(b"rad_rocm_moe_dn_b1_sh_q4_0\0");
        if p.is_null() { None } else { Some(core::mem::transmute::<*const core::ffi::c_void, MoeB1ShDnFn>(p)) }
    });
    if let Some(func) = f {
        func(stream, w_down_exps, act_q8, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, sh_w_down, sh_act_q8, sh_out_f32)
    } else {
        1
    }
}

#[cfg(target_os = "macos")]
fn mtl_hc_fold_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| std::env::var("RAD_NO_HC_FOLD").map(|v| v != "1").unwrap_or(true))
}

#[cfg(target_os = "macos")]
fn mtl_moe_sh_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| std::env::var("RAD_NO_MTL_MOE_SH").map(|v| v != "1").unwrap_or(true))
}

pub struct HcSubLayer {
    pub norm: DevBuf,
    pub down: GpuLinear,
    pub up: GpuLinear,
    pub inject: Option<DevBuf>,
    pub low_rank: usize,
    pub fused_inject: bool,
}

pub struct HcLayerPair {
    pub attn: HcSubLayer,
    pub ffn: HcSubLayer,
}

pub struct HcState {
    pub hc_mult: usize,
    pub n_embd: usize,
    pub hc_dim: usize,
    pub low_rank: usize,
    pub layers: Vec<HcLayerPair>,
    pub out_norm: Option<DevBuf>,
    pub out_down: Option<GpuLinear>,
    pub out_up: Option<GpuLinear>,
    pub streams: DevBuf,
    pub norm_buf: DevBuf,
    pub low_buf: DevBuf,
    pub low_act_buf: DevBuf,
    pub inject_g_buf: DevBuf,
    pub mix_buf: DevBuf,
    #[cfg(target_os = "macos")]
    pub l0_table: Option<(DevBuf, usize)>,
}

impl HcState {
    pub fn try_load(
        src: &WeightSource,
        cfg: &LlmConfig,
        lin_fmt: LinearFormat,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        Self::try_load_range(src, cfg, lin_fmt, max_batch, 0, cfg.n_layer, true)
    }

    pub fn try_load_range(
        src: &WeightSource,
        cfg: &LlmConfig,
        lin_fmt: LinearFormat,
        max_batch: usize,
        l_start: usize,
        l_end: usize,
        load_out_hc: bool,
    ) -> Result<Option<Self>> {
        let lp = &cfg.layer_prefix;
        let wp = &cfg.weight_prefix;
        let is_gguf_hc = src.has_tensor("blk.0.hc_attn_norm.weight");
        let is_hf_hc = !is_gguf_hc && src.has_tensor(&format!("{lp}0.attn_hyper_connection.hc_norm.weight"));
        if cfg.hc_mult <= 1 || (!is_gguf_hc && !is_hf_hc) {
            return Ok(None);
        }
        let hc_mult = cfg.hc_mult;
        let lin_fmt = if std::env::var("RAD_HC_Q8").map(|v| v == "1").unwrap_or(false) {
            LinearFormat::Q8_0
        } else {
            lin_fmt
        };
        let n_embd = cfg.n_embd;
        let hc_dim = hc_mult * n_embd;
        let actual_low_rank = if cfg.hc_low_rank > 0 { cfg.hc_low_rank } else { 256 };
        let low_rank = actual_low_rank.max(320);
        let load_norm_plus = |name: &str, add_one: bool| -> Result<DevBuf> {
            if add_one {
                let mut v = src.load_f32(name)?;
                for x in &mut v {
                    *x += 1.0f32;
                }
                crate::weights::upload_f32(&v)
            } else {
                src.load_f32_dev(name)
            }
        };
        let mut layers = Vec::with_capacity(l_end.saturating_sub(l_start));
        for i in l_start..l_end {
            if is_gguf_hc {
                let p = format!("blk.{i}");
                let load_sub = |kind: &str| -> Result<HcSubLayer> {
                    let norm = src.load_f32_dev(&format!("{p}.hc_{kind}_norm.weight"))?;
                    let up = src.load_linear_gpu(&format!("{p}.hc_{kind}_up.weight"), None, lin_fmt)?;
                    let merged = format!("{p}.hc_{kind}_down_inject.weight");
                    let (down, inject, lr, fused) = if src.has_tensor(&merged) {
                        let sh = src.tensor_shape(&merged)?;
                        let n_lo = sh[0].saturating_sub(hc_mult);
                        let d = src.load_linear_gpu_concat_padded(&[&merged], lin_fmt, 32)?;
                        (d, None, n_lo, true)
                    } else {
                        let dn_n = format!("{p}.hc_{kind}_down.weight");
                        let inj_n = format!("{p}.hc_{kind}_inject.weight");
                        if src.has_tensor(&inj_n) {
                            let n_lo = src.tensor_shape(&dn_n)?[0];
                            let d = src.load_linear_gpu_concat_padded(&[&dn_n, &inj_n], lin_fmt, 32)?;
                            (d, None, n_lo, true)
                        } else {
                            let d = src.load_linear_gpu(&dn_n, None, lin_fmt)?;
                            let n_lo = d.n_out;
                            (d, None, n_lo, false)
                        }
                    };
                    Ok(HcSubLayer { norm, down, up, inject, low_rank: lr, fused_inject: fused })
                };
                layers.push(HcLayerPair {
                    attn: load_sub("attn")?,
                    ffn: load_sub("ffn")?,
                });
            } else {
                let p = format!("{lp}{i}");
                let add_one = cfg.norm_weight_offset != 0.0;
                let load_hf_sub = |kind: &str| -> Result<HcSubLayer> {
                    let hp = format!("{p}.{kind}_hyper_connection");
                    let norm = load_norm_plus(&format!("{hp}.hc_norm.weight"), add_one)?;
                    let up = src.load_linear_gpu(&format!("{hp}.input_mix_weight_up.weight"), None, lin_fmt)?;
                    let dn_n = format!("{hp}.input_mix_weight_down.weight");
                    let inj_n = format!("{hp}.block_inject_weight.weight");
                    let (down, inject, lr, fused) = if src.has_tensor(&inj_n) {
                        let n_lo = src.tensor_shape(&dn_n)?[0];
                        let d = src.load_linear_gpu_concat_padded(&[&dn_n, &inj_n], lin_fmt, 32)?;
                        (d, None, n_lo, true)
                    } else {
                        let d = src.load_linear_gpu(&dn_n, None, lin_fmt)?;
                        let n_lo = d.n_out;
                        (d, None, n_lo, false)
                    };
                    Ok(HcSubLayer { norm, down, up, inject, low_rank: lr, fused_inject: fused })
                };
                layers.push(HcLayerPair {
                    attn: load_hf_sub("attn")?,
                    ffn: load_hf_sub("mlp")?,
                });
            }
        }
        let (out_norm, out_down, out_up) = if load_out_hc && is_gguf_hc {
            (
                if src.has_tensor("output_hc_norm.weight") { Some(src.load_f32_dev("output_hc_norm.weight")?) } else { None },
                if src.has_tensor("output_hc_down.weight") { Some(src.load_linear_gpu("output_hc_down.weight", None, lin_fmt)?) } else { None },
                if src.has_tensor("output_hc_up.weight") { Some(src.load_linear_gpu("output_hc_up.weight", None, lin_fmt)?) } else { None },
            )
        } else if load_out_hc && is_hf_hc {
            let add_one = cfg.norm_weight_offset != 0.0;
            let mp = format!("{wp}hyper_connection_mixer");
            let mp_alt = "model.hyper_connection_mixer".to_string();
            let base = if src.has_tensor(&format!("{mp}.hc_norm.weight")) { mp } else { mp_alt };
            (
                if src.has_tensor(&format!("{base}.hc_norm.weight")) { Some(load_norm_plus(&format!("{base}.hc_norm.weight"), add_one)?) } else { None },
                if src.has_tensor(&format!("{base}.input_mix_weight_down.weight")) { Some(src.load_linear_gpu(&format!("{base}.input_mix_weight_down.weight"), None, lin_fmt)?) } else { None },
                if src.has_tensor(&format!("{base}.input_mix_weight_up.weight")) { Some(src.load_linear_gpu(&format!("{base}.input_mix_weight_up.weight"), None, lin_fmt)?) } else { None },
            )
        } else {
            (None, None, None)
        };
        Ok(Some(Self {
            hc_mult,
            n_embd,
            hc_dim,
            low_rank,
            layers,
            out_norm,
            out_down,
            out_up,
            streams: dev_alloc(max_batch * hc_dim * 4)?,
            norm_buf: dev_alloc(max_batch * hc_dim * 4)?,
            low_buf: dev_alloc(max_batch * low_rank * 4)?,
            low_act_buf: dev_alloc(max_batch * low_rank * 4)?,
            inject_g_buf: dev_alloc(max_batch * hc_mult * 4)?,
            mix_buf: dev_alloc(max_batch * hc_dim * 4)?,
            #[cfg(target_os = "macos")]
            l0_table: None,
        }))
    }

    pub fn try_load_mtp(
        src: &WeightSource,
        cfg: &LlmConfig,
        lin_fmt: LinearFormat,
        max_batch: usize,
    ) -> Result<Option<Self>> {
        if cfg.hc_mult <= 1 {
            return Ok(None);
        }
        let hc_mult = cfg.hc_mult;
        let lin_fmt = if std::env::var("RAD_HC_Q8").map(|v| v == "1").unwrap_or(false) {
            LinearFormat::Q8_0
        } else {
            lin_fmt
        };
        let n_embd = cfg.n_embd;
        let hc_dim = hc_mult * n_embd;
        let actual_low_rank = if cfg.hc_low_rank > 0 { cfg.hc_low_rank } else { 256 };
        let low_rank = actual_low_rank.max(320);
        let p_gguf = format!("blk.{}", cfg.n_layer);
        let is_gguf_hc = src.has_tensor(&format!("{p_gguf}.hc_attn_norm.weight"));
        let is_hf_hc = !is_gguf_hc
            && (src.has_tensor("mtp.layers.0.attn_hyper_connection.hc_norm.weight")
                || src.has_tensor("layers.0.attn_hyper_connection.hc_norm.weight"));
        if !is_gguf_hc && !is_hf_hc {
            return Ok(None);
        }
        let load_norm_plus = |name: &str, add_one: bool| -> Result<DevBuf> {
            if add_one {
                let mut v = src.load_f32(name)?;
                for x in &mut v {
                    *x += 1.0f32;
                }
                crate::weights::upload_f32(&v)
            } else {
                src.load_f32_dev(name)
            }
        };
        let (layer_pair, out_norm, out_down, out_up) = if is_gguf_hc {
            let load_sub = |kind: &str| -> Result<HcSubLayer> {
                let norm = src.load_f32_dev(&format!("{p_gguf}.hc_{kind}_norm.weight"))?;
                let up = src.load_linear_gpu(&format!("{p_gguf}.hc_{kind}_up.weight"), None, lin_fmt)?;
                let merged = format!("{p_gguf}.hc_{kind}_down_inject.weight");
                let (down, inject, lr, fused) = if src.has_tensor(&merged) {
                    let sh = src.tensor_shape(&merged)?;
                    let n_lo = sh[0].saturating_sub(hc_mult);
                    let d = src.load_linear_gpu_concat_padded(&[&merged], lin_fmt, 32)?;
                    (d, None, n_lo, true)
                } else {
                    let dn_n = format!("{p_gguf}.hc_{kind}_down.weight");
                    let inj_n = format!("{p_gguf}.hc_{kind}_inject.weight");
                    if src.has_tensor(&inj_n) {
                        let n_lo = src.tensor_shape(&dn_n)?[0];
                        let d = src.load_linear_gpu_concat_padded(&[&dn_n, &inj_n], lin_fmt, 32)?;
                        (d, None, n_lo, true)
                    } else {
                        let d = src.load_linear_gpu(&dn_n, None, lin_fmt)?;
                        let n_lo = d.n_out;
                        (d, None, n_lo, false)
                    }
                };
                Ok(HcSubLayer { norm, down, up, inject, low_rank: lr, fused_inject: fused })
            };
            let lp = HcLayerPair {
                attn: load_sub("attn")?,
                ffn: load_sub("ffn")?,
            };
            let on = if src.has_tensor(&format!("{p_gguf}.nextn.hc_head_norm.weight")) {
                Some(src.load_f32_dev(&format!("{p_gguf}.nextn.hc_head_norm.weight"))?)
            } else {
                None
            };
            let od = if src.has_tensor(&format!("{p_gguf}.nextn.hc_head_down.weight")) {
                Some(src.load_linear_gpu(&format!("{p_gguf}.nextn.hc_head_down.weight"), None, lin_fmt)?)
            } else {
                None
            };
            let ou = if src.has_tensor(&format!("{p_gguf}.nextn.hc_head_up.weight")) {
                Some(src.load_linear_gpu(&format!("{p_gguf}.nextn.hc_head_up.weight"), None, lin_fmt)?)
            } else {
                None
            };
            (lp, on, od, ou)
        } else {
            let add_one = cfg.norm_weight_offset != 0.0;
            let pref = if src.has_tensor("mtp.layers.0.attn_hyper_connection.hc_norm.weight") {
                "mtp."
            } else {
                ""
            };
            let load_hf_sub = |kind: &str| -> Result<HcSubLayer> {
                let hp = format!("{pref}layers.0.{kind}_hyper_connection");
                let norm = load_norm_plus(&format!("{hp}.hc_norm.weight"), add_one)?;
                let up = src.load_linear_gpu(&format!("{hp}.input_mix_weight_up.weight"), None, lin_fmt)?;
                let dn_n = format!("{hp}.input_mix_weight_down.weight");
                let inj_n = format!("{hp}.block_inject_weight.weight");
                let (down, inject, lr, fused) = if src.has_tensor(&inj_n) {
                    let n_lo = src.tensor_shape(&dn_n)?[0];
                    let d = src.load_linear_gpu_concat_padded(&[&dn_n, &inj_n], lin_fmt, 32)?;
                    (d, None, n_lo, true)
                } else {
                    let d = src.load_linear_gpu(&dn_n, None, lin_fmt)?;
                    let n_lo = d.n_out;
                    (d, None, n_lo, false)
                };
                Ok(HcSubLayer { norm, down, up, inject, low_rank: lr, fused_inject: fused })
            };
            let lp = HcLayerPair {
                attn: load_hf_sub("attn")?,
                ffn: load_hf_sub("mlp")?,
            };
            let mp = format!("{pref}hyper_connection_mixer");
            let on = if src.has_tensor(&format!("{mp}.hc_norm.weight")) {
                Some(load_norm_plus(&format!("{mp}.hc_norm.weight"), add_one)?)
            } else {
                None
            };
            let od = if src.has_tensor(&format!("{mp}.input_mix_weight_down.weight")) {
                Some(src.load_linear_gpu(&format!("{mp}.input_mix_weight_down.weight"), None, lin_fmt)?)
            } else {
                None
            };
            let ou = if src.has_tensor(&format!("{mp}.input_mix_weight_up.weight")) {
                Some(src.load_linear_gpu(&format!("{mp}.input_mix_weight_up.weight"), None, lin_fmt)?)
            } else {
                None
            };
            (lp, on, od, ou)
        };
        Ok(Some(Self {
            hc_mult,
            n_embd,
            hc_dim,
            low_rank,
            layers: vec![layer_pair],
            out_norm,
            out_down,
            out_up,
            streams: dev_alloc(max_batch * hc_dim * 4)?,
            norm_buf: dev_alloc(max_batch * hc_dim * 4)?,
            low_buf: dev_alloc(max_batch * low_rank * 4)?,
            low_act_buf: dev_alloc(max_batch * low_rank * 4)?,
            inject_g_buf: dev_alloc(max_batch * hc_mult * 4)?,
            mix_buf: dev_alloc(max_batch * hc_dim * 4)?,
            #[cfg(target_os = "macos")]
            l0_table: None,
        }))
    }

    pub fn mean_collapse_to(&self, s: HipStream, dst: *mut f32, b: usize) {
        unsafe {
            ops_ext::rad_llm_hc_mean_collapse(
                s,
                self.streams.ptr as *const f32,
                std::ptr::null(),
                dst,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
            );
        }
    }

    pub fn init_from_embd(&self, s: HipStream, cur: &DevBuf, b: usize) -> Result<()> {
        unsafe {
            ops_ext::rad_llm_hc_init(
                s,
                cur.ptr as *const f32,
                self.streams.ptr as *mut f32,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
            );
        }
        Ok(())
    }

    fn pre_sublayer_tail(
        &self,
        s: HipStream,
        sub: &HcSubLayer,
        norm_out: &DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        dn_q: bool,
        up_q: bool,
        out_q: bool,
        skip_f32_dst: bool,
    ) -> Result<bool> {
        let low_q_ptr = self.mix_buf.ptr;
        let hc_b_ok = if cfg!(target_os = "macos") { b >= 1 && b <= 16384 } else { b >= 1 && b <= 128 };
        let mut dn_fused_done = false;
        if dn_q && up_q && hc_b_ok && self.hc_mult <= 4 && matches!(sub.down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && matches!(sub.up.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && sub.down.bias.is_none() && sub.up.bias.is_none() {
            let inj_g_ptr = if sub.fused_inject { self.inject_g_buf.ptr as *mut f32 } else { std::ptr::null_mut() };
            let hm_arg = if sub.down.fmt == LinearFormat::Q8_0 { -(self.hc_mult as i32) } else { self.hc_mult as i32 };
            dn_fused_done = unsafe {
                ops_ext::rad_llm_hc_down_silu_inject_q4(
                    s,
                    sub.down.w.ptr as *const u8,
                    xq_ptr,
                    low_q_ptr,
                    inj_g_ptr,
                    sub.down.n_out as i32,
                    sub.low_rank as i32,
                    sub.down.n_in as i32,
                    hm_arg,
                    b as i32,
                    if sub.fused_inject { 1 } else { 0 },
                ) == 0
            };
        }
        let mut up_in_q_ptr = xq_ptr;
        if dn_fused_done {
            up_in_q_ptr = low_q_ptr;
        } else {
            if dn_q {
                sub.down.matmul_prequant(s, xq_ptr, self.norm_buf.ptr as *const f32, self.low_buf.ptr as *mut f32, b)?;
            } else {
                sub.down.matmul(s, self.norm_buf.ptr as *const f32, xq_ptr, self.low_buf.ptr as *mut f32, b)?;
            }
            let inj_g_ptr = if sub.fused_inject { self.inject_g_buf.ptr as *mut f32 } else { std::ptr::null_mut() };
            let use_sep_q = up_q && self.hc_mult <= 4 && sub.up.bias.is_none()
                && ((hc_b_ok && matches!(sub.up.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0))
                    || (!hc_b_ok && b > 32 && self.hc_mult == 4 && matches!(sub.up.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.n_embd & 63) == 0 && (sub.low_rank & 63) == 0));
            if use_sep_q {
                up_in_q_ptr = low_q_ptr;
            }
            unsafe {
                ops_ext::rad_llm_hc_scale_silu_inject_q8(
                    s,
                    self.low_buf.ptr as *const f32,
                    self.low_act_buf.ptr as *mut f32,
                    inj_g_ptr,
                    up_in_q_ptr,
                    sub.down.n_out as i32,
                    sub.low_rank as i32,
                    self.hc_mult as i32,
                    b as i32,
                    if up_q { 1 } else { 0 },
                );
            }
        }
        let mut up_col_done = false;
        let can_up_col = up_q && self.hc_mult <= 4 && sub.up.bias.is_none()
            && ((hc_b_ok && matches!(sub.up.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0))
                || (!hc_b_ok && b > 32 && self.hc_mult == 4 && matches!(sub.up.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.n_embd & 63) == 0 && (sub.low_rank & 63) == 0));
        if can_up_col {
            let hm_arg = if sub.up.fmt == LinearFormat::Q8_0 { -(self.hc_mult as i32) } else { self.hc_mult as i32 };
            up_col_done = unsafe {
                ops_ext::rad_llm_hc_up_collapse_q4(
                    s,
                    sub.up.w.ptr as *const u8,
                    up_in_q_ptr,
                    self.norm_buf.ptr as *const f32,
                    norm_out.ptr as *mut f32,
                    xq_ptr,
                    self.n_embd as i32,
                    sub.low_rank as i32,
                    hm_arg,
                    b as i32,
                    if out_q { if skip_f32_dst { 2 } else { 1 } } else { 0 },
                ) == 0
            };
        }
        if !up_col_done {
            if can_prequant_up_into_mix(up_q, up_in_q_ptr, self.mix_buf.ptr) {
                sub.up.matmul_prequant(s, up_in_q_ptr, self.low_act_buf.ptr as *const f32, self.mix_buf.ptr as *mut f32, b)?;
            } else {
                sub.up.matmul(s, self.low_act_buf.ptr as *const f32, xq_ptr, self.mix_buf.ptr as *mut f32, b)?;
            }
            unsafe {
                ops_ext::rad_llm_hc_mean_collapse_q8(
                    s,
                    self.norm_buf.ptr as *const f32,
                    self.mix_buf.ptr as *const f32,
                    norm_out.ptr as *mut f32,
                    xq_ptr,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    if out_q { 1 } else { 0 },
                );
            }
        }
        Ok(out_q)
    }

    pub fn sync_prefill_bf16(&self, s: HipStream, b: usize, li: usize, n_layers: usize, allow: bool, active: &mut bool) {
        let min_b = if cfg!(target_os = "macos") { 17 } else { 64 };
        let want = allow && b >= min_b && self.hc_mult == 4 && n_layers > 2 && li >= 1 && li + 1 < n_layers;
        if want && !*active {
            if unsafe { ops_ext::rad_llm_hc_streams_bf16(s, self.streams.ptr as *mut f32, (b * self.hc_mult * self.n_embd) as i32, 1) } == 0 {
                *active = true;
            }
        } else if !want && *active {
            unsafe { ops_ext::rad_llm_hc_streams_bf16(s, self.streams.ptr as *mut f32, (b * self.hc_mult * self.n_embd) as i32, 0); }
            *active = false;
        }
    }

    pub fn clear_prefill_bf16(&self, s: HipStream) {
        unsafe { ops_ext::rad_llm_hc_streams_bf16(s, std::ptr::null_mut(), 0, 0); }
    }

    pub fn pre_sublayer(
        &self,
        s: HipStream,
        li: usize,
        is_ffn: bool,
        norm_out: &DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
        _norm_offset: f32,
        write_q8_out: bool,
    ) -> Result<bool> {
        let sub = if is_ffn { &self.layers[li].ffn } else { &self.layers[li].attn };
        let dn_q = matches!(sub.down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.n_embd & 31) == 0;
        let up_q = matches!(sub.up.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (sub.low_rank & 31) == 0;
        let out_q = write_q8_out && (self.n_embd & 31) == 0;
        unsafe {
            ops_ext::rad_llm_hc_group_rmsnorm_q8(
                s,
                self.streams.ptr as *const f32,
                sub.norm.ptr as *const f32,
                self.norm_buf.ptr as *mut f32,
                xq_ptr,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
                rms_eps,
                if dn_q { 1 } else { 0 },
            );
        }
        self.pre_sublayer_tail(s, sub, norm_out, xq_ptr, b, dn_q, up_q, out_q, false)
    }

    pub fn pre_sublayer_from_normed(
        &self,
        s: HipStream,
        li: usize,
        is_ffn: bool,
        norm_out: &DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        write_q8_out: bool,
    ) -> Result<bool> {
        let sub = if is_ffn { &self.layers[li].ffn } else { &self.layers[li].attn };
        let dn_q = matches!(sub.down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.n_embd & 31) == 0;
        let up_q = matches!(sub.up.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (sub.low_rank & 31) == 0;
        let out_q = write_q8_out && (self.n_embd & 31) == 0;
        self.pre_sublayer_tail(s, sub, norm_out, xq_ptr, b, dn_q, up_q, out_q, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_attn_pre_ffn_opt(
        &self,
        s: HipStream,
        li: usize,
        delta: &DevBuf,
        norm_out: &DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
        norm_offset: f32,
        write_q8_out: bool,
        skip_f32_dst: bool,
    ) -> Result<bool> {
        if self.layers[li].attn.fused_inject {
            let sub = &self.layers[li].ffn;
            let dn_q = matches!(sub.down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.n_embd & 31) == 0;
            let up_q = matches!(sub.up.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (sub.low_rank & 31) == 0;
            let out_q = write_q8_out && (self.n_embd & 31) == 0;
            let min_ring_b = if cfg!(target_os = "macos") { 17 } else { 32 };
            if b >= min_ring_b
                && sub.fused_inject
                && dn_q
                && up_q
                && out_q
                && self.hc_mult == 4
                && self.n_embd == 2048
                && sub.down.bias.is_none()
                && sub.up.bias.is_none()
            {
                let rc = unsafe {
                    #[cfg(target_os = "macos")]
                    {
                        rad_mtl_hc_ring_prefill(
                            s,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            delta.ptr as *const f32,
                            std::ptr::null(),
                            self.streams.ptr as *mut f32,
                            self.inject_g_buf.ptr as *mut f32,
                            sub.norm.ptr as *const f32,
                            sub.down.w.ptr as *const u8,
                            if sub.down.fmt == LinearFormat::Q8_0 { 1 } else { 0 },
                            sub.down.n_out as i32,
                            sub.low_rank as i32,
                            sub.up.w.ptr as *const u8,
                            if sub.up.fmt == LinearFormat::Q8_0 { 1 } else { 0 },
                            self.norm_buf.ptr as *mut f32,
                            self.mix_buf.ptr,
                            norm_out.ptr as *mut f32,
                            xq_ptr,
                            self.n_embd as i32,
                            self.hc_mult as i32,
                            b as i32,
                            rms_eps,
                            if skip_f32_dst { 1 } else { 0 },
                        )
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        ops_ext::rad_llm_hc_ring_prefill(
                            s,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            delta.ptr as *const f32,
                            std::ptr::null(),
                            self.streams.ptr as *mut f32,
                            self.inject_g_buf.ptr as *mut f32,
                            sub.norm.ptr as *const f32,
                            sub.down.w.ptr as *const u8,
                            if sub.down.fmt == LinearFormat::Q8_0 { 1 } else { 0 },
                            sub.down.n_out as i32,
                            sub.low_rank as i32,
                            sub.up.w.ptr as *const u8,
                            if sub.up.fmt == LinearFormat::Q8_0 { 1 } else { 0 },
                            norm_out.ptr as *mut f32,
                            xq_ptr,
                            self.n_embd as i32,
                            self.hc_mult as i32,
                            b as i32,
                            rms_eps,
                            if skip_f32_dst { 1 } else { 0 },
                        )
                    }
                };
                if rc == 0 {
                    return Ok(true);
                }
            }
            #[cfg(target_os = "macos")]
            if mtl_hc_fold_enabled()
                && b >= 1
                && b <= 4
                && sub.fused_inject
                && dn_q
                && up_q
                && self.hc_mult == 4
                && self.n_embd == 2048
                && sub.down.fmt == LinearFormat::Q4_0
                && sub.up.fmt == LinearFormat::Q4_0
                && sub.down.bias.is_none()
                && sub.up.bias.is_none()
            {
                let wq = if out_q { if skip_f32_dst { 2 } else { 1 } } else { 0 };
                let rc = unsafe {
                    rad_mtl_hc_fold_post_attn_q4_b14(
                        s,
                        self.streams.ptr as *mut f32,
                        delta.ptr as *const f32,
                        self.inject_g_buf.ptr as *mut f32,
                        sub.norm.ptr as *const f32,
                        sub.down.w.ptr as *const u8,
                        sub.up.w.ptr as *const u8,
                        self.norm_buf.ptr as *mut f32,
                        self.mix_buf.ptr,
                        norm_out.ptr as *mut f32,
                        xq_ptr,
                        self.n_embd as i32,
                        sub.low_rank as i32,
                        sub.down.n_out as i32,
                        self.hc_mult as i32,
                        b as i32,
                        rms_eps,
                        wq,
                    )
                };
                if rc == 0 {
                    return Ok(out_q);
                }
            }
            unsafe {
                ops_ext::rad_llm_hc_inject_group_rmsnorm_q8(
                    s,
                    self.streams.ptr as *mut f32,
                    delta.ptr as *const f32,
                    self.inject_g_buf.ptr as *const f32,
                    sub.norm.ptr as *const f32,
                    self.norm_buf.ptr as *mut f32,
                    xq_ptr,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    rms_eps,
                    if dn_q { 1 } else { 0 },
                );
            }
            return self.pre_sublayer_tail(s, sub, norm_out, xq_ptr, b, dn_q, up_q, out_q, skip_f32_dst);
        }
        self.post_sublayer(s, li, false, delta, b)?;
        self.pre_sublayer(s, li, true, norm_out, xq_ptr, b, rms_eps, norm_offset, write_q8_out)
    }

    pub fn post_attn_pre_ffn(
        &self,
        s: HipStream,
        li: usize,
        delta: &DevBuf,
        norm_out: &DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
        norm_offset: f32,
        write_q8_out: bool,
    ) -> Result<bool> {
        self.post_attn_pre_ffn_opt(s, li, delta, norm_out, xq_ptr, b, rms_eps, norm_offset, write_q8_out, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_post_ffn_shared_moe_next_pre_attn_ring(
        &self,
        s: HipStream,
        li: usize,
        norm_buf: &DevBuf,
        gate_w: &DevBuf,
        sh_out: &DevBuf,
        moe_accum: &DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
        write_q8_out: bool,
        skip_f32_dst: bool,
    ) -> bool {
        if li + 1 >= self.layers.len() || !self.layers[li].ffn.fused_inject || self.hc_mult != 4 || self.n_embd != 2048 || !write_q8_out {
            return false;
        }
        let next_sub = &self.layers[li + 1].attn;
        let dn_q = matches!(next_sub.down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        let up_q = matches!(next_sub.up.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if !next_sub.fused_inject || !dn_q || !up_q || next_sub.down.bias.is_some() || next_sub.up.bias.is_some() {
            return false;
        }
        #[cfg(target_os = "macos")]
        if b >= 1
            && b <= 4
            && mtl_hc_fold_enabled()
            && next_sub.down.fmt == LinearFormat::Q4_0
            && next_sub.up.fmt == LinearFormat::Q4_0
        {
            let wq = if skip_f32_dst { 2 } else { 1 };
            let rc = unsafe {
                rad_mtl_hc_fold_shared_moe_next_q4_b14(
                    s,
                    norm_buf.ptr as *const f32,
                    gate_w.ptr as *const f32,
                    sh_out.ptr as *const f32,
                    moe_accum.ptr as *const f32,
                    self.streams.ptr as *mut f32,
                    self.inject_g_buf.ptr as *mut f32,
                    next_sub.norm.ptr as *const f32,
                    next_sub.down.w.ptr as *const u8,
                    next_sub.up.w.ptr as *const u8,
                    self.norm_buf.ptr as *mut f32,
                    self.mix_buf.ptr,
                    norm_buf.ptr as *mut f32,
                    xq_ptr,
                    self.n_embd as i32,
                    next_sub.low_rank as i32,
                    next_sub.down.n_out as i32,
                    self.hc_mult as i32,
                    b as i32,
                    rms_eps,
                    wq,
                )
            };
            if rc == 0 {
                return true;
            }
        }
        let min_ring_b = if cfg!(target_os = "macos") { 17 } else { 32 };
        if b < min_ring_b {
            return false;
        }
        unsafe {
            #[cfg(target_os = "macos")]
            {
                rad_mtl_hc_ring_prefill(
                    s,
                    1,
                    norm_buf.ptr as *const f32,
                    gate_w.ptr as *const f32,
                    sh_out.ptr as *const f32,
                    moe_accum.ptr as *const f32,
                    self.streams.ptr as *mut f32,
                    self.inject_g_buf.ptr as *mut f32,
                    next_sub.norm.ptr as *const f32,
                    next_sub.down.w.ptr as *const u8,
                    if next_sub.down.fmt == LinearFormat::Q8_0 { 1 } else { 0 },
                    next_sub.down.n_out as i32,
                    next_sub.low_rank as i32,
                    next_sub.up.w.ptr as *const u8,
                    if next_sub.up.fmt == LinearFormat::Q8_0 { 1 } else { 0 },
                    self.norm_buf.ptr as *mut f32,
                    self.mix_buf.ptr,
                    norm_buf.ptr as *mut f32,
                    xq_ptr,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    rms_eps,
                    if skip_f32_dst { 1 } else { 0 },
                ) == 0
            }
            #[cfg(not(target_os = "macos"))]
            {
                ops_ext::rad_llm_hc_ring_prefill(
                    s,
                    1,
                    norm_buf.ptr as *const f32,
                    gate_w.ptr as *const f32,
                    sh_out.ptr as *const f32,
                    moe_accum.ptr as *const f32,
                    self.streams.ptr as *mut f32,
                    self.inject_g_buf.ptr as *mut f32,
                    next_sub.norm.ptr as *const f32,
                    next_sub.down.w.ptr as *const u8,
                    if next_sub.down.fmt == LinearFormat::Q8_0 { 1 } else { 0 },
                    next_sub.down.n_out as i32,
                    next_sub.low_rank as i32,
                    next_sub.up.w.ptr as *const u8,
                    if next_sub.up.fmt == LinearFormat::Q8_0 { 1 } else { 0 },
                    norm_buf.ptr as *mut f32,
                    xq_ptr,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    rms_eps,
                    if skip_f32_dst { 1 } else { 0 },
                ) == 0
            }
        }
    }

    pub fn try_post_ffn_shared_moe_next_norm(
        &self,
        s: HipStream,
        li: usize,
        norm_buf: &DevBuf,
        gate_w: &DevBuf,
        sh_out: &DevBuf,
        moe_accum: &DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
    ) -> bool {
        if li + 1 < self.layers.len() && self.layers[li].ffn.fused_inject && self.hc_mult <= 4 && (self.n_embd & 3) == 0 {
            let next_sub = &self.layers[li + 1].attn;
            let dn_q = matches!(next_sub.down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.n_embd & 31) == 0;
            return unsafe {
                ops_ext::rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8(
                    s,
                    norm_buf.ptr as *const f32,
                    gate_w.ptr as *const f32,
                    sh_out.ptr as *const f32,
                    moe_accum.ptr as *const f32,
                    self.streams.ptr as *mut f32,
                    self.inject_g_buf.ptr as *const f32,
                    next_sub.norm.ptr as *const f32,
                    self.norm_buf.ptr as *mut f32,
                    xq_ptr,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    rms_eps,
                    if dn_q { 1 } else { 0 },
                ) == 0
            };
        }
        false
    }

    pub fn try_post_ffn_shared_moe(
        &self,
        s: HipStream,
        li: usize,
        norm_buf: &DevBuf,
        gate_w: &DevBuf,
        sh_out: &DevBuf,
        moe_accum: &DevBuf,
        b: usize,
    ) -> bool {
        if self.layers[li].ffn.fused_inject && self.hc_mult <= 4 && (self.n_embd & 3) == 0 {
            return unsafe {
                ops_ext::rad_llm_shared_gate_res_hc_inject(
                    s,
                    norm_buf.ptr as *const f32,
                    gate_w.ptr as *const f32,
                    sh_out.ptr as *const f32,
                    moe_accum.ptr as *const f32,
                    self.streams.ptr as *mut f32,
                    self.inject_g_buf.ptr as *const f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                ) == 0
            };
        }
        false
    }

    pub fn post_sublayer(
        &self,
        s: HipStream,
        li: usize,
        is_ffn: bool,
        delta: &DevBuf,
        b: usize,
    ) -> Result<()> {
        let sub = if is_ffn { &self.layers[li].ffn } else { &self.layers[li].attn };
        if sub.fused_inject {
            unsafe {
                ops_ext::rad_llm_hc_inject_scalars(
                    s,
                    self.streams.ptr as *mut f32,
                    delta.ptr as *const f32,
                    self.inject_g_buf.ptr as *const f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                );
            }
            return Ok(());
        }
        let inj_ptr = sub.inject.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
        unsafe {
            ops_ext::rad_llm_hc_inject(
                s,
                self.streams.ptr as *mut f32,
                self.norm_buf.ptr as *const f32,
                delta.ptr as *const f32,
                inj_ptr,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
            );
        }
        Ok(())
    }

    pub fn collapse_to_out(
        &self,
        s: HipStream,
        cur_out: &DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
        _norm_offset: f32,
        write_q8_out: bool,
    ) -> Result<bool> {
        let out_q = write_q8_out && (self.n_embd & 31) == 0;
        if let (Some(on), Some(od), Some(ou)) = (&self.out_norm, &self.out_down, &self.out_up) {
            let dn_q = matches!(od.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.n_embd & 31) == 0;
            let up_q = matches!(ou.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (od.n_out & 31) == 0;
            unsafe {
                ops_ext::rad_llm_hc_group_rmsnorm_q8(
                    s,
                    self.streams.ptr as *const f32,
                    on.ptr as *const f32,
                    self.norm_buf.ptr as *mut f32,
                    xq_ptr,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    rms_eps,
                    if dn_q { 1 } else { 0 },
                );
            }
            let low_q_ptr = self.mix_buf.ptr;
            let max_hc_b = if cfg!(target_os = "macos") { 16384 } else { 128 };
            let mut dn_fused = false;
            if dn_q && up_q && b >= 1 && b <= max_hc_b && self.hc_mult <= 4 && matches!(od.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && matches!(ou.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && od.bias.is_none() && ou.bias.is_none() {
                let hm_arg = if od.fmt == LinearFormat::Q8_0 { -(self.hc_mult as i32) } else { self.hc_mult as i32 };
                dn_fused = unsafe {
                    ops_ext::rad_llm_hc_down_silu_inject_q4(
                        s,
                        od.w.ptr as *const u8,
                        xq_ptr,
                        low_q_ptr,
                        std::ptr::null_mut(),
                        od.n_out as i32,
                        od.n_out as i32,
                        od.n_in as i32,
                        hm_arg,
                        b as i32,
                        0,
                    ) == 0
                };
            }
            let mut up_in_q = xq_ptr;
            if dn_fused {
                up_in_q = low_q_ptr;
            } else {
                if dn_q {
                    od.matmul_prequant(s, xq_ptr, self.norm_buf.ptr as *const f32, self.low_buf.ptr as *mut f32, b)?;
                } else {
                    od.matmul(s, self.norm_buf.ptr as *const f32, xq_ptr, self.low_buf.ptr as *mut f32, b)?;
                }
                if up_q && b >= 1 && b <= max_hc_b && self.hc_mult <= 4 && matches!(ou.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && ou.bias.is_none() {
                    up_in_q = low_q_ptr;
                }
                unsafe {
                    ops_ext::rad_llm_hc_scale_silu_inject_q8(
                        s,
                        self.low_buf.ptr as *const f32,
                        self.low_act_buf.ptr as *mut f32,
                        std::ptr::null_mut(),
                        up_in_q,
                        od.n_out as i32,
                        od.n_out as i32,
                        self.hc_mult as i32,
                        b as i32,
                        if up_q { 1 } else { 0 },
                    );
                }
            }
            let mut up_fused = false;
            if up_q && b >= 1 && b <= max_hc_b && self.hc_mult <= 4 && matches!(ou.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && ou.bias.is_none() {
                let hm_arg = if ou.fmt == LinearFormat::Q8_0 { -(self.hc_mult as i32) } else { self.hc_mult as i32 };
                up_fused = unsafe {
                    ops_ext::rad_llm_hc_up_collapse_q4(
                        s,
                        ou.w.ptr as *const u8,
                        up_in_q,
                        self.norm_buf.ptr as *const f32,
                        cur_out.ptr as *mut f32,
                        xq_ptr,
                        self.n_embd as i32,
                        od.n_out as i32,
                        hm_arg,
                        b as i32,
                        if out_q { 1 } else { 0 },
                    ) == 0
                };
            }
            if !up_fused {
                if can_prequant_up_into_mix(up_q, up_in_q, self.mix_buf.ptr) {
                    ou.matmul_prequant(s, up_in_q, self.low_act_buf.ptr as *const f32, self.mix_buf.ptr as *mut f32, b)?;
                } else {
                    ou.matmul(s, self.low_act_buf.ptr as *const f32, xq_ptr, self.mix_buf.ptr as *mut f32, b)?;
                }
                unsafe {
                    ops_ext::rad_llm_hc_mean_collapse_q8(
                        s,
                        self.norm_buf.ptr as *const f32,
                        self.mix_buf.ptr as *const f32,
                        cur_out.ptr as *mut f32,
                        xq_ptr,
                        self.n_embd as i32,
                        self.hc_mult as i32,
                        b as i32,
                        if out_q { 1 } else { 0 },
                    );
                }
            }
        } else {
            unsafe {
                ops_ext::rad_llm_hc_mean_collapse_q8(
                    s,
                    self.streams.ptr as *const f32,
                    std::ptr::null(),
                    cur_out.ptr as *mut f32,
                    xq_ptr,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    if out_q { 1 } else { 0 },
                );
            }
        }
        Ok(out_q)
    }
}

pub(crate) fn target_mix_residual(
    target: &StandardLlm,
    s: HipStream,
    src_res: *const f32,
    dst_mix: &DevBuf,
    xq_ptr: *mut std::ffi::c_void,
    scratch_hc: &HcState,
    rms_eps: f32,
) -> Result<bool> {
    let Some(ref thc) = target.hc else {
        return Ok(false);
    };
    if thc.n_embd != scratch_hc.n_embd || thc.hc_mult != scratch_hc.hc_mult {
        return Ok(false);
    }
    if let (Some(on), Some(od), Some(ou)) = (&thc.out_norm, &thc.out_down, &thc.out_up) {
        if od.n_out * 4 > scratch_hc.low_buf.len || thc.hc_dim * 4 > scratch_hc.mix_buf.len {
            return Ok(false);
        }
        let dn_q = matches!(od.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (thc.n_embd & 31) == 0;
        let up_q = matches!(ou.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (od.n_out & 31) == 0;
        unsafe {
            ops_ext::rad_llm_hc_group_rmsnorm_q8(
                s,
                src_res,
                on.ptr as *const f32,
                scratch_hc.norm_buf.ptr as *mut f32,
                xq_ptr,
                thc.n_embd as i32,
                thc.hc_mult as i32,
                1,
                rms_eps,
                if dn_q { 1 } else { 0 },
            );
        }
        let low_q_ptr = scratch_hc.mix_buf.ptr;
        let mut dn_fused = false;
        if dn_q
            && up_q
            && thc.hc_mult <= 4
            && matches!(od.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(ou.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && od.bias.is_none()
            && ou.bias.is_none()
        {
            let hm_arg = if od.fmt == LinearFormat::Q8_0 { -(thc.hc_mult as i32) } else { thc.hc_mult as i32 };
            dn_fused = unsafe {
                ops_ext::rad_llm_hc_down_silu_inject_q4(
                    s,
                    od.w.ptr as *const u8,
                    xq_ptr,
                    low_q_ptr,
                    std::ptr::null_mut(),
                    od.n_out as i32,
                    od.n_out as i32,
                    od.n_in as i32,
                    hm_arg,
                    1,
                    0,
                ) == 0
            };
        }
        let mut up_in_q = xq_ptr;
        if dn_fused {
            up_in_q = low_q_ptr;
        } else {
            if dn_q {
                od.matmul_prequant(s, xq_ptr, scratch_hc.norm_buf.ptr as *const f32, scratch_hc.low_buf.ptr as *mut f32, 1)?;
            } else {
                od.matmul(s, scratch_hc.norm_buf.ptr as *const f32, xq_ptr, scratch_hc.low_buf.ptr as *mut f32, 1)?;
            }
            if up_q && thc.hc_mult <= 4 && matches!(ou.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && ou.bias.is_none() {
                up_in_q = low_q_ptr;
            }
            unsafe {
                ops_ext::rad_llm_hc_scale_silu_inject_q8(
                    s,
                    scratch_hc.low_buf.ptr as *const f32,
                    scratch_hc.low_act_buf.ptr as *mut f32,
                    std::ptr::null_mut(),
                    up_in_q,
                    od.n_out as i32,
                    od.n_out as i32,
                    thc.hc_mult as i32,
                    1,
                    if up_q { 1 } else { 0 },
                );
            }
        }
        let mut up_fused = false;
        if up_q && thc.hc_mult <= 4 && matches!(ou.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && ou.bias.is_none() {
            let hm_arg = if ou.fmt == LinearFormat::Q8_0 { -(thc.hc_mult as i32) } else { thc.hc_mult as i32 };
            up_fused = unsafe {
                ops_ext::rad_llm_hc_up_collapse_q4(
                    s,
                    ou.w.ptr as *const u8,
                    up_in_q,
                    scratch_hc.norm_buf.ptr as *const f32,
                    dst_mix.ptr as *mut f32,
                    xq_ptr,
                    thc.n_embd as i32,
                    od.n_out as i32,
                    hm_arg,
                    1,
                    0,
                ) == 0
            };
        }
        if !up_fused {
            if can_prequant_up_into_mix(up_q, up_in_q, scratch_hc.mix_buf.ptr) {
                ou.matmul_prequant(s, up_in_q, scratch_hc.low_act_buf.ptr as *const f32, scratch_hc.mix_buf.ptr as *mut f32, 1)?;
            } else {
                ou.matmul(s, scratch_hc.low_act_buf.ptr as *const f32, xq_ptr, scratch_hc.mix_buf.ptr as *mut f32, 1)?;
            }
            unsafe {
                ops_ext::rad_llm_hc_mean_collapse_q8(
                    s,
                    scratch_hc.norm_buf.ptr as *const f32,
                    scratch_hc.mix_buf.ptr as *const f32,
                    dst_mix.ptr as *mut f32,
                    xq_ptr,
                    thc.n_embd as i32,
                    thc.hc_mult as i32,
                    1,
                    0,
                );
            }
        }
    } else {
        unsafe {
            ops_ext::rad_llm_hc_mean_collapse_q8(
                s,
                src_res,
                std::ptr::null(),
                dst_mix.ptr as *mut f32,
                xq_ptr,
                thc.n_embd as i32,
                thc.hc_mult as i32,
                1,
                0,
            );
        }
    }
    Ok(true)
}

pub struct StackedMoeFfn {
    pub router: GpuLinear,
    pub router_bias: Option<DevBuf>,
    pub w_gate_exps: DevBuf,
    pub w_up_exps: DevBuf,
    pub w_down_exps: DevBuf,
    pub w_gate_s2: Option<DevBuf>,
    pub w_up_s2: Option<DevBuf>,
    pub w_down_s2: Option<DevBuf>,
    pub gguf_iq_types: Option<(u32, u32, u32)>,
    pub exl3_i8_bits: Option<(i32, i32, i32)>,
    pub ssd_stream: Option<crate::weights::ssd_stream::SsdMoeLayer>,
    pub tt_moe_handle: Option<i64>,
    pub n_expert: usize,
    pub exp_start: usize,
    pub exp_count: usize,
    pub n_ff_exp: usize,
    pub shared: Option<DenseMlp>,
    pub shared_gate: Option<DevBuf>,
}

pub struct StackedMoeScratch {
    pub d_itop: DevBuf,
    pub d_wtop: DevBuf,
    pub d_act_q8: DevBuf,
    pub d_act_exps: DevBuf,
    pub d_exp_offsets: DevBuf,
    pub d_exp_pairs: DevBuf,
    pub d_n_act: DevBuf,
}

impl StackedMoeScratch {
    pub fn new(max_batch: usize, topk: usize, n_ff_exp: usize) -> Result<Self> {
        let pairs = max_batch.max(1) * topk.max(1);
        let nblk = (n_ff_exp / 32).max(1);
        let act_bytes = (pairs * nblk * 40).max(pairs * n_ff_exp.max(32) * 2);
        Ok(Self {
            d_itop: dev_alloc(pairs * 4)?,
            d_wtop: dev_alloc(pairs * 4)?,
            d_act_q8: dev_alloc(act_bytes)?,
            d_act_exps: dev_alloc(1024 * 4)?,
            d_exp_offsets: dev_alloc(1025 * 4)?,
            d_exp_pairs: dev_alloc(pairs * 4)?,
            d_n_act: dev_alloc(4)?,
        })
    }
}

pub fn can_use_stacked_moe(cfg: &LlmConfig, is_gguf: bool, lin_fmt: LinearFormat) -> bool {
    is_gguf
        && lin_fmt == LinearFormat::Q4_0
        && cfg.n_expert > 0
        && cfg.n_expert <= 1024
        && cfg.n_expert_used > 0
        && cfg.n_expert_used <= 32
        && (cfg.n_embd & 31) == 0
        && (cfg.n_ff_exp & 31) == 0
}

fn ensure_gpu_iq_tables() -> bool {
    static INIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *INIT.get_or_init(|| {
        if unsafe { ops_ext::rad_llm_moe_iq_supported() } == 0 {
            return false;
        }
        let rc = unsafe {
            ops_ext::rad_llm_moe_iq_init_tables(
                crate::weights::iq_grids::IQ2XXS_GRID.as_ptr(),
                crate::weights::iq_grids::IQ2XS_GRID.as_ptr(),
                crate::weights::iq_grids::IQ2S_GRID.as_ptr(),
                crate::weights::iq_grids::IQ3XXS_GRID.as_ptr(),
                crate::weights::iq_grids::IQ3S_GRID.as_ptr(),
                crate::weights::iq1_grid::IQ1S_GRID_U16.as_ptr(),
                crate::weights::iq_grids::KSIGNS_IQ2XS.as_ptr(),
                crate::weights::dequant::KVALUES_IQ4NL.as_ptr(),
            )
        };
        rc == 0
    })
}

pub fn load_stacked_moe_gguf(
    src: &WeightSource,
    li: usize,
    lin_fmt: LinearFormat,
) -> Result<StackedMoeFfn> {
    load_stacked_moe_gguf_impl(src, li, lin_fmt, false, false)
}

pub fn load_stacked_moe_gguf_resident(
    src: &WeightSource,
    li: usize,
    lin_fmt: LinearFormat,
) -> Result<StackedMoeFfn> {
    load_stacked_moe_gguf_impl(src, li, lin_fmt, false, true)
}

pub fn load_stacked_moe_gguf_ext(
    src: &WeightSource,
    li: usize,
    lin_fmt: LinearFormat,
    auto_ssd: bool,
) -> Result<StackedMoeFfn> {
    load_stacked_moe_gguf_impl(src, li, lin_fmt, auto_ssd, false)
}

fn load_stacked_moe_gguf_impl(
    src: &WeightSource,
    li: usize,
    lin_fmt: LinearFormat,
    auto_ssd: bool,
    force_resident: bool,
) -> Result<StackedMoeFfn> {
    let p = format!("blk.{li}");
    let router = src.load_linear_gpu(&format!("{p}.ffn_gate_inp.weight"), None, LinearFormat::F32)?;
    let router_bias = if src.has_tensor(&format!("{p}.exp_probs_b.bias")) {
        Some(src.load_f32_dev(&format!("{p}.exp_probs_b.bias"))?)
    } else {
        None
    };
    let use_tt = rad_tenstorrent::resident::tt_resident_active()
        && !rad_tenstorrent::resident::tt_suppress_legacy_upload();
    let use_ssd = !use_tt
        && !force_resident
        && !crate::weights::ssd_stream::ssd_stream_disabled()
        && (auto_ssd
            || crate::weights::ssd_stream::ssd_stream_enabled()
            || crate::weights::ssd_stream::ssd_cache_mb_env().is_some());
    let gpu_iq_ok = !use_tt
        && std::env::var("RAD_NO_IQ_MOE").map(|v| v != "1").unwrap_or(true)
        && ensure_gpu_iq_tables();
    let allow_iq = !use_ssd && gpu_iq_ok;
    let (w_gate_exps, w_up_exps, w_down_exps, gguf_iq_types, ssd_stream, tt_moe_handle, n_expert, n_ff_exp) = if use_tt {
        if let WeightSource::Gguf(g, _, _) = src {
            let gn = format!("{p}.ffn_gate_exps.weight");
            let un = format!("{p}.ffn_up_exps.weight");
            let dn = format!("{p}.ffn_down_exps.weight");
            let tg = g.tensors.get(&gn).ok_or_else(|| anyhow::anyhow!("missing gguf tensor {gn}"))?;
            let tu = g.tensors.get(&un).ok_or_else(|| anyhow::anyhow!("missing gguf tensor {un}"))?;
            let td = g.tensors.get(&dn).ok_or_else(|| anyhow::anyhow!("missing gguf tensor {dn}"))?;
            let bg = g.tensor_bytes(&gn).ok_or_else(|| anyhow::anyhow!("missing gguf bytes {gn}"))?;
            let bu = g.tensor_bytes(&un).ok_or_else(|| anyhow::anyhow!("missing gguf bytes {un}"))?;
            let bd = g.tensor_bytes(&dn).ok_or_else(|| anyhow::anyhow!("missing gguf bytes {dn}"))?;
            let n_embd = tg.dims[0] as usize;
            let n_ff = tg.dims[1] as usize;
            let n_exp = tg.dims[2] as usize;
            let builder = rad_tenstorrent::resident::moe_begin(n_exp, n_ff, n_embd, true)
                .ok_or_else(|| anyhow::anyhow!("rad-tt: failed to begin Blackhole MoE layer {li}"))?;
            let (ge_b, gb_b) = rad_gguf::ggml_type_block(tg.ggml_type);
            let (ue_b, ub_b) = rad_gguf::ggml_type_block(tu.ggml_type);
            let (de_b, db_b) = rad_gguf::ggml_type_block(td.ggml_type);
            let g_exp_src = (n_embd * n_ff / ge_b as usize) * gb_b as usize;
            let u_exp_src = (n_embd * n_ff / ue_b as usize) * ub_b as usize;
            let d_exp_src = (n_ff * n_embd / de_b as usize) * db_b as usize;
            let g_exp_q8 = n_ff * (n_embd / 32) * 34;
            let d_exp_q8 = n_embd * (n_ff / 32) * 34;
            let chunk_exp = 32usize.min(n_exp.max(1));
            let mut g_q8 = vec![0u8; chunk_exp * g_exp_q8];
            let mut u_q8 = vec![0u8; chunk_exp * g_exp_q8];
            let mut d_q8 = vec![0u8; chunk_exp * d_exp_q8];
            let mut e0 = 0usize;
            while e0 < n_exp {
                let cnt = (n_exp - e0).min(chunk_exp);
                let g_slice = &mut g_q8[..cnt * g_exp_q8];
                let u_slice = &mut u_q8[..cnt * g_exp_q8];
                let d_slice = &mut d_q8[..cnt * d_exp_q8];
                let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).min(cnt);
                let per = (cnt + n_thr - 1) / n_thr;
                std::thread::scope(|sc| {
                    for ((ti, gc), (uc, dc)) in g_slice
                        .chunks_mut(per * g_exp_q8)
                        .enumerate()
                        .zip(u_slice.chunks_mut(per * g_exp_q8).zip(d_slice.chunks_mut(per * d_exp_q8)))
                    {
                        let lcnt = gc.len() / g_exp_q8;
                        let base_e = e0 + ti * per;
                        let gty = tg.ggml_type;
                        let uty = tu.ggml_type;
                        let dty = td.ggml_type;
                        sc.spawn(move || {
                            for k in 0..lcnt {
                                let e = base_e + k;
                                let gq = crate::weights::dequant::convert_gguf_to_q8_0(gty, &bg[e * g_exp_src..(e + 1) * g_exp_src]);
                                let uq = crate::weights::dequant::convert_gguf_to_q8_0(uty, &bu[e * u_exp_src..(e + 1) * u_exp_src]);
                                let dq = crate::weights::dequant::convert_gguf_to_q8_0(dty, &bd[e * d_exp_src..(e + 1) * d_exp_src]);
                                gc[k * g_exp_q8..(k + 1) * g_exp_q8].copy_from_slice(&gq);
                                uc[k * g_exp_q8..(k + 1) * g_exp_q8].copy_from_slice(&uq);
                                dc[k * d_exp_q8..(k + 1) * d_exp_q8].copy_from_slice(&dq);
                            }
                        });
                    }
                });
                if !rad_tenstorrent::resident::moe_push_experts_q8(builder, e0, cnt, g_slice, u_slice, d_slice) {
                    anyhow::bail!("rad-tt: failed packing Blackhole MoE experts layer {li} e0={e0}");
                }
                e0 += cnt;
            }
            let h = rad_tenstorrent::resident::moe_finish(builder)
                .ok_or_else(|| anyhow::anyhow!("rad-tt: failed uploading Blackhole MoE layer {li} to GDDR6"))?;
            if li == 0 || (li + 1) % 10 == 0 {
                let gb = rad_tenstorrent::resident::dram_bytes_allocated() as f64 / (1024.0 * 1024.0 * 1024.0);
                eprintln!("rad-tt: uploaded MoE layer {li} ({n_exp} experts BFP4) -> p150a GDDR6 used: {gb:.2} GiB");
            }
            (dev_alloc(16)?, dev_alloc(16)?, dev_alloc(16)?, None, None, Some(h), n_exp, n_ff)
        } else {
            let (wg, n_exp, n_ff, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_gate_exps.weight"))?;
            let (wu, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_up_exps.weight"))?;
            let (wd, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_down_exps.weight"))?;
            (wg, wu, wd, None, None, None, n_exp, n_ff)
        }
    } else if use_ssd {
        if let WeightSource::Gguf(g, _, _) = src {
            let (gd, n_exp, n_ff, _n_embd) = crate::weights::ssd_stream::build_ssd_gguf_desc(g, &format!("{p}.ffn_gate_exps.weight"))?;
            let (ud, _, _, _) = crate::weights::ssd_stream::build_ssd_gguf_desc(g, &format!("{p}.ffn_up_exps.weight"))?;
            let (dd, _, _, _) = crate::weights::ssd_stream::build_ssd_gguf_desc(g, &format!("{p}.ffn_down_exps.weight"))?;
            (
                dev_alloc(16)?,
                dev_alloc(16)?,
                dev_alloc(16)?,
                None,
                Some(crate::weights::ssd_stream::SsdMoeLayer {
                    layer_idx: li,
                    pool_cell: std::sync::Arc::new(std::sync::OnceLock::new()),
                    gate: gd,
                    up: ud,
                    down: dd,
                    prefer_raw_iq: gpu_iq_ok,
                }),
                None,
                n_exp,
                n_ff,
            )
        } else {
            let (wg, n_exp, n_ff, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_gate_exps.weight"))?;
            let (wu, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_up_exps.weight"))?;
            let (wd, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_down_exps.weight"))?;
            (wg, wu, wd, None, None, None, n_exp, n_ff)
        }
    } else if allow_iq {
        let g_raw = src.try_load_gguf_experts_raw(&format!("{p}.ffn_gate_exps.weight"))?;
        let u_raw = if g_raw.is_some() { src.try_load_gguf_experts_raw(&format!("{p}.ffn_up_exps.weight"))? } else { None };
        let d_raw = if u_raw.is_some() { src.try_load_gguf_experts_raw(&format!("{p}.ffn_down_exps.weight"))? } else { None };
        if let (Some((wg, n_exp, n_ff, _, gt)), Some((wu, _, _, _, ut)), Some((wd, _, _, _, dt))) = (g_raw, u_raw, d_raw) {
            if li == 0 {
                eprintln!("rad: native GPU GGUF IQ/K MoE enabled (zero requantization, types={gt}/{ut}/{dt})");
            }
            (wg, wu, wd, Some((gt, ut, dt)), None, None, n_exp, n_ff)
        } else {
            let (wg, n_exp, n_ff, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_gate_exps.weight"))?;
            let (wu, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_up_exps.weight"))?;
            let (wd, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_down_exps.weight"))?;
            (wg, wu, wd, None, None, None, n_exp, n_ff)
        }
    } else {
        let (wg, n_exp, n_ff, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_gate_exps.weight"))?;
        let (wu, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_up_exps.weight"))?;
        let (wd, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_down_exps.weight"))?;
        (wg, wu, wd, None, None, None, n_exp, n_ff)
    };
    let shared = if src.has_tensor(&format!("{p}.ffn_gate_shexp.weight")) {
        Some(DenseMlp {
            w_gate: src.load_linear_gpu(&format!("{p}.ffn_gate_shexp.weight"), None, lin_fmt)?,
            w_up: src.load_linear_gpu(&format!("{p}.ffn_up_shexp.weight"), None, lin_fmt)?,
            w_down: src.load_linear_gpu(&format!("{p}.ffn_down_shexp.weight"), None, lin_fmt)?,
            rot_in: false,
            rot_down: false,
        })
    } else {
        None
    };
    let shared_gate = if src.has_tensor(&format!("{p}.ffn_gate_inp_shexp.weight")) {
        Some(src.load_f32_dev(&format!("{p}.ffn_gate_inp_shexp.weight"))?)
    } else {
        None
    };
    Ok(StackedMoeFfn {
        router,
        router_bias,
        w_gate_exps,
        w_up_exps,
        w_down_exps,
        w_gate_s2: None,
        w_up_s2: None,
        w_down_s2: None,
        gguf_iq_types,
        exl3_i8_bits: None,
        ssd_stream,
        tt_moe_handle,
        n_expert,
        exp_start: 0,
        exp_count: n_expert,
        n_ff_exp,
        shared,
        shared_gate,
    })
}

fn find_switch_mlp_prefix(src: &WeightSource, p: &str, li: usize) -> Option<String> {
    for base in [
        format!("{p}.mlp.switch_mlp"),
        format!("model.layers.{li}.mlp.switch_mlp"),
        format!("language_model.layers.{li}.mlp.switch_mlp"),
    ] {
        if src.has_tensor(&format!("{base}.gate_proj.jt_packed"))
            || src.has_tensor(&format!("{base}.gate_proj.tq2_packed"))
            || src.has_tensor(&format!("{base}.gate_proj.weight"))
        {
            return Some(base);
        }
    }
    None
}

pub fn has_stacked_moe_hf(src: &WeightSource, cfg: &LlmConfig, p: &str, li: usize) -> bool {
    if src.tfq_index().map(|t| t.has_layer(li)).unwrap_or(false) {
        return true;
    }
    if src.has_tensor(&format!("{p}.mlp.experts.gate_up_proj")) {
        return true;
    }
    if find_switch_mlp_prefix(src, p, li).is_some() {
        return true;
    }
    cfg.n_expert > 0
        && cfg.n_expert <= 1024
        && (cfg.n_embd & 31) == 0
        && (cfg.n_ff_exp & 31) == 0
        && src.has_tensor(&format!("{p}.mlp.experts.0.gate_proj.weight"))
}

pub fn load_stacked_moe_hf(
    src: &WeightSource,
    cfg: &LlmConfig,
    p: &str,
    li: usize,
    lin_fmt: LinearFormat,
) -> Result<StackedMoeFfn> {
    let router = src.load_linear_first_of(
        &[&format!("{p}.mlp.gate.weight"), &format!("{p}.mlp.router.weight")],
        &[&format!("{p}.mlp.gate.bias")],
        LinearFormat::F32,
    )?;
    let router_bias = src
        .first_existing(&[
            &format!("{p}.mlp.gate.e_score_correction_bias"),
            &format!("{p}.mlp.router.e_score_correction_bias"),
        ])
        .and_then(|n| src.load_f32_dev(n).ok());
    let mut tfq_shared: Option<DenseMlp> = None;
    let mut nvfp4_s2: Option<(DevBuf, DevBuf, DevBuf)> = None;
    let mut exl3_i8_bits: Option<(i32, i32, i32)> = None;
    let (w_gate_exps, w_up_exps, w_down_exps, n_expert, n_ff_exp, _) =
        if let Some(tfq) = src.tfq_index().filter(|t| t.has_layer(li)) {
            let n_exp = if cfg.n_expert > 0 { cfg.n_expert } else { router.n_out };
            let (wg, wu, wd, ne, nff, nemb, sh) = tfq.load_layer_moe_q4(li, n_exp, lin_fmt)?;
            if let Some((w_gate, w_up, w_down)) = sh {
                tfq_shared = Some(DenseMlp { w_gate, w_up, w_down, rot_in: false, rot_down: false });
            }
            (wg, wu, wd, ne, nff, nemb)
        } else if let Some(sw) = find_switch_mlp_prefix(src, p, li) {
            let gp = format!("{sw}.gate_proj");
            let up = format!("{sw}.up_proj");
            let dp = format!("{sw}.down_proj");
            if src.has_tensor(&format!("{gp}.jt_packed"))
                || src.has_tensor(&format!("{gp}.tq2_packed"))
                || src.has_tensor(&format!("{dp}.jt_packed"))
                || src.has_tensor(&format!("{dp}.tq2_packed"))
            {
                crate::weights::jang::load_janght_switch_moe_q4(src, &gp, &up, &dp)?
            } else {
                src.load_safetensors_mlx_switch_moe_q4(&gp, &up, &dp)?
            }
        } else if src.has_tensor(&format!("{p}.mlp.experts.gate_up_proj")) {
            src.load_safetensors_experts_stacked_q4(
                &format!("{p}.mlp.experts.gate_up_proj"),
                &format!("{p}.mlp.experts.down_proj"),
            )?
        } else {
            let n_exp = if cfg.n_expert > 0 { cfg.n_expert } else { router.n_out };
            let exp_pref = format!("{p}.mlp.experts");
            let is_nv = unsafe { ops_ext::rad_llm_moe_nvfp4_supported() != 0 }
                && src.has_tensor(&format!("{exp_pref}.0.gate_proj.weight_scale"))
                && src.has_tensor(&format!("{exp_pref}.0.gate_proj.weight_scale_2"));
            let is_exl3_i8 = !is_nv
                && unsafe { ops_ext::rad_llm_exl3_i8_supported() != 0 }
                && src.is_native_exl3_i8_weight(&format!("{exp_pref}.0.gate_proj.weight"))
                && src.is_native_exl3_i8_weight(&format!("{exp_pref}.0.up_proj.weight"))
                && src.is_native_exl3_i8_weight(&format!("{exp_pref}.0.down_proj.weight"));
            if is_nv {
                let (wg, wu, wd, sg, su, sd, ne, nff, nemb) = src.load_safetensors_experts_unfused_nvfp4(&exp_pref, n_exp)?;
                nvfp4_s2 = Some((sg, su, sd));
                (wg, wu, wd, ne, nff, nemb)
            } else if is_exl3_i8 {
                let (wg, wu, wd, bits3, ne, nff, nemb) = src.load_safetensors_experts_unfused_exl3_i8(&exp_pref, n_exp)?;
                exl3_i8_bits = Some(bits3);
                if li == 0 {
                    eprintln!("rad: native GPU EXL3-INT8 MoE enabled (zero requantization, bits={}/{}/{})", bits3.0, bits3.1, bits3.2);
                }
                (wg, wu, wd, ne, nff, nemb)
            } else {
                src.load_safetensors_experts_unfused_q4(&exp_pref, n_exp)?
            }
        };
    let (w_gate_s2, w_up_s2, w_down_s2) = match nvfp4_s2 {
        Some((sg, su, sd)) => (Some(sg), Some(su), Some(sd)),
        None => (None, None, None),
    };
    let shared = if let Some(sh) = tfq_shared {
        Some(sh)
    } else if src.has_tensor(&format!("{p}.mlp.shared_expert.gate_proj.weight")) {
        Some(DenseMlp {
            w_gate: src.load_linear_gpu(&format!("{p}.mlp.shared_expert.gate_proj.weight"), None, lin_fmt)?,
            w_up: src.load_linear_gpu(&format!("{p}.mlp.shared_expert.up_proj.weight"), None, lin_fmt)?,
            w_down: src.load_linear_gpu(&format!("{p}.mlp.shared_expert.down_proj.weight"), None, lin_fmt)?,
            rot_in: false,
            rot_down: false,
        })
    } else {
        None
    };
    let shared_gate = src
        .first_existing(&[
            &format!("{p}.mlp.shared_expert_gate.weight"),
            &format!("{p}.mlp.shared_experts_gate.weight"),
        ])
        .and_then(|n| src.load_f32_dev(n).ok());
    Ok(StackedMoeFfn {
        router,
        router_bias,
        w_gate_exps,
        w_up_exps,
        w_down_exps,
        w_gate_s2,
        w_up_s2,
        w_down_s2,
        gguf_iq_types: None,
        exl3_i8_bits,
        ssd_stream: None,
        tt_moe_handle: None,
        n_expert,
        exp_start: 0,
        exp_count: n_expert,
        n_ff_exp,
        shared,
        shared_gate,
    })
}

pub fn load_stacked_moe_hf_sharded(
    src: &WeightSource,
    cfg: &LlmConfig,
    p: &str,
    _li: usize,
    lin_fmt: LinearFormat,
    rank: usize,
    world_size: usize,
) -> Result<StackedMoeFfn> {
    let router = src.load_linear_first_of(
        &[&format!("{p}.mlp.gate.weight"), &format!("{p}.mlp.router.weight")],
        &[&format!("{p}.mlp.gate.bias")],
        LinearFormat::F32,
    )?;
    let router_bias = src
        .first_existing(&[
            &format!("{p}.mlp.gate.e_score_correction_bias"),
            &format!("{p}.mlp.router.e_score_correction_bias"),
        ])
        .and_then(|n| src.load_f32_dev(n).ok());
    let n_expert = if cfg.n_expert > 0 { cfg.n_expert } else { router.n_out };
    let per_e = n_expert / world_size;
    let exp_start = rank * per_e;
    let exp_count = if rank + 1 == world_size { n_expert - exp_start } else { per_e };
    let exp_pref = format!("{p}.mlp.experts");
    let is_nv = unsafe { ops_ext::rad_llm_moe_nvfp4_supported() != 0 }
        && src.has_tensor(&format!("{exp_pref}.0.gate_proj.weight_scale"))
        && src.has_tensor(&format!("{exp_pref}.0.gate_proj.weight_scale_2"));
    if !is_nv {
        anyhow::bail!("TP/EP sharded HF MoE currently requires NVFP4 experts");
    }
    let (w_gate_exps, w_up_exps, w_down_exps, sg, su, sd, _, n_ff_exp, _) =
        src.load_safetensors_experts_unfused_nvfp4_range(&exp_pref, exp_start, exp_count)?;
    let shared = if src.has_tensor(&format!("{p}.mlp.shared_expert.gate_proj.weight")) {
        let gn = format!("{p}.mlp.shared_expert.gate_proj.weight");
        let un = format!("{p}.mlp.shared_expert.up_proj.weight");
        let dn = format!("{p}.mlp.shared_expert.down_proj.weight");
        let sh_ff = src.tensor_shape(&gn)?[0];
        let per_ff = sh_ff / world_size;
        let f0 = rank * per_ff;
        let f1 = if rank + 1 == world_size { sh_ff } else { f0 + per_ff };
        Some(DenseMlp {
            w_gate: src.load_linear_gpu_sliced(&gn, None, lin_fmt, Some(&[f0..f1]), None, true)?,
            w_up: src.load_linear_gpu_sliced(&un, None, lin_fmt, Some(&[f0..f1]), None, true)?,
            w_down: src.load_linear_gpu_sliced(&dn, None, lin_fmt, None, Some(f0..f1), rank == 0)?,
            rot_in: false,
            rot_down: false,
        })
    } else {
        None
    };
    let shared_gate = src
        .first_existing(&[
            &format!("{p}.mlp.shared_expert_gate.weight"),
            &format!("{p}.mlp.shared_experts_gate.weight"),
        ])
        .and_then(|n| src.load_f32_dev(n).ok());
    Ok(StackedMoeFfn {
        router,
        router_bias,
        w_gate_exps,
        w_up_exps,
        w_down_exps,
        w_gate_s2: Some(sg),
        w_up_s2: Some(su),
        w_down_s2: Some(sd),
        gguf_iq_types: None,
        exl3_i8_bits: None,
        ssd_stream: None,
        tt_moe_handle: None,
        n_expert,
        exp_start,
        exp_count,
        n_ff_exp,
        shared,
        shared_gate,
    })
}

pub fn run_stacked_moe_routed(
    s: HipStream,
    moe: &StackedMoeFfn,
    sc: &StackedMoeScratch,
    cfg: &LlmConfig,
    norm_buf: &DevBuf,
    xq_buf: &DevBuf,
    router_logits: &DevBuf,
    out_buf: &DevBuf,
    b: usize,
    act_i: i32,
    xq_ready: bool,
) -> Result<()> {
    let _ = run_stacked_moe_routed_ex(s, moe, sc, cfg, norm_buf, xq_buf, router_logits, out_buf, b, act_i, xq_ready, None, None)?;
    Ok(())
}

pub fn run_stacked_moe_routed_with_shared(
    s: HipStream,
    moe: &StackedMoeFfn,
    sc: &StackedMoeScratch,
    cfg: &LlmConfig,
    norm_buf: &DevBuf,
    xq_buf: &DevBuf,
    router_logits: &DevBuf,
    out_buf: &DevBuf,
    sh_act_buf: &DevBuf,
    sh_out_buf: &DevBuf,
    b: usize,
    act_i: i32,
    xq_ready: bool,
    topk_override: Option<usize>,
) -> Result<bool> {
    run_stacked_moe_routed_ex(s, moe, sc, cfg, norm_buf, xq_buf, router_logits, out_buf, b, act_i, xq_ready, topk_override, Some((sh_act_buf, sh_out_buf)))
}

pub fn run_stacked_moe_routed_topk(
    s: HipStream,
    moe: &StackedMoeFfn,
    sc: &StackedMoeScratch,
    cfg: &LlmConfig,
    norm_buf: &DevBuf,
    xq_buf: &DevBuf,
    router_logits: &DevBuf,
    out_buf: &DevBuf,
    b: usize,
    act_i: i32,
    xq_ready: bool,
    topk_override: Option<usize>,
) -> Result<()> {
    let _ = run_stacked_moe_routed_ex(s, moe, sc, cfg, norm_buf, xq_buf, router_logits, out_buf, b, act_i, xq_ready, topk_override, None)?;
    Ok(())
}

fn run_stacked_moe_routed_ex(
    s: HipStream,
    moe: &StackedMoeFfn,
    sc: &StackedMoeScratch,
    cfg: &LlmConfig,
    norm_buf: &DevBuf,
    xq_buf: &DevBuf,
    router_logits: &DevBuf,
    out_buf: &DevBuf,
    b: usize,
    act_i: i32,
    xq_ready: bool,
    topk_override: Option<usize>,
    fused_sh_bufs: Option<(&DevBuf, &DevBuf)>,
) -> Result<bool> {
    let n_embd = cfg.n_embd as i32;
    let topk = topk_override.unwrap_or(cfg.n_expert_used).min(moe.n_expert).max(1) as i32;
    let router_clobbers_xq = matches!(moe.router.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
    moe.router.matmul(
        s,
        norm_buf.ptr as *const f32,
        xq_buf.ptr,
        router_logits.ptr as *mut f32,
        b,
    )?;
    let bias_ptr = moe.router_bias.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
    static GROUP_MIN_B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let group_min_b = *GROUP_MIN_B.get_or_init(|| {
        std::env::var("RAD_MOE_GROUP_MIN_B")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
    });
    let can_fuse_rg = can_fuse_moe_route_and_group(
        moe.w_gate_s2.is_none(),
        moe.gguf_iq_types.is_none(),
        moe.ssd_stream.is_none(),
        b,
        group_min_b,
        moe.n_expert,
        topk,
        cfg.moe_sigmoid_router,
        cfg.moe_norm_topk,
        bias_ptr.is_null(),
    );
    let mut fused_rg = false;
    unsafe {
        if can_fuse_rg {
            fused_rg = ops_ext::rad_llm_moe_route_and_group(
                s,
                router_logits.ptr as *const f32,
                sc.d_itop.ptr as *mut i32,
                sc.d_wtop.ptr as *mut f32,
                sc.d_act_exps.ptr as *mut i32,
                sc.d_exp_offsets.ptr as *mut i32,
                sc.d_exp_pairs.ptr as *mut i32,
                sc.d_n_act.ptr as *mut i32,
                moe.n_expert as i32,
                topk,
                b as i32,
                cfg.moe_router_scale,
            ) == 0;
        }
        if !fused_rg {
            let norm_flag = if !cfg.moe_norm_topk {
                0
            } else if topk > cfg.n_expert_used as i32 && cfg.n_expert_used > 1 {
                cfg.n_expert_used as i32
            } else {
                1
            };
            ops_ext::rad_llm_moe_route_topk(
                s,
                router_logits.ptr as *const f32,
                bias_ptr,
                sc.d_itop.ptr as *mut i32,
                sc.d_wtop.ptr as *mut f32,
                moe.n_expert as i32,
                topk,
                b as i32,
                cfg.moe_router_mode as i32,
                norm_flag,
                cfg.moe_router_scale,
            );
        }
        if let Some(tt_h) = moe.tt_moe_handle {
            if !rad_tenstorrent::resident::moe_resident(
                tt_h,
                norm_buf.ptr as *const f32,
                sc.d_itop.ptr as *const i32,
                sc.d_wtop.ptr as *const f32,
                out_buf.ptr as *mut f32,
                b,
                topk as usize,
                act_i,
            ) {
                anyhow::bail!("rad-tt: Blackhole resident MoE execution failed");
            }
            return Ok(false);
        }
        if let (Some(sg), Some(su), Some(sd)) = (&moe.w_gate_s2, &moe.w_up_s2, &moe.w_down_s2) {
            let is_ep = moe.exp_count < moe.n_expert;
            let local_n_exp = moe.exp_count as i32;
            let total_pairs = (b as i32) * topk;
            if is_ep {
                ops_ext::rad_llm_moe_ep_mask(
                    s,
                    sc.d_itop.ptr as *mut i32,
                    sc.d_wtop.ptr as *mut f32,
                    total_pairs,
                    moe.exp_start as i32,
                    local_n_exp,
                );
            }
            if b >= group_min_b && local_n_exp <= 1024 {
                ops_ext::rad_llm_moe_group_experts(
                    s,
                    sc.d_itop.ptr as *const i32,
                    sc.d_act_exps.ptr as *mut i32,
                    sc.d_exp_offsets.ptr as *mut i32,
                    sc.d_exp_pairs.ptr as *mut i32,
                    sc.d_n_act.ptr as *mut i32,
                    local_n_exp,
                    total_pairs,
                );
                ops_ext::rad_llm_moe_gu_act_grouped_nvfp4(
                    s,
                    moe.w_gate_exps.ptr as *const u8,
                    moe.w_up_exps.ptr as *const u8,
                    sg.ptr as *const f32,
                    su.ptr as *const f32,
                    norm_buf.ptr as *const f32,
                    sc.d_act_exps.ptr as *const i32,
                    sc.d_exp_offsets.ptr as *const i32,
                    sc.d_exp_pairs.ptr as *const i32,
                    sc.d_n_act.ptr as *const i32,
                    sc.d_act_q8.ptr,
                    moe.n_ff_exp as i32,
                    n_embd,
                    topk,
                    local_n_exp,
                    total_pairs,
                    act_i,
                );
                ops_ext::rad_llm_moe_dn_grouped_nvfp4(
                    s,
                    moe.w_down_exps.ptr as *const u8,
                    sd.ptr as *const f32,
                    sc.d_act_q8.ptr,
                    sc.d_wtop.ptr as *const f32,
                    sc.d_act_exps.ptr as *const i32,
                    sc.d_exp_offsets.ptr as *const i32,
                    sc.d_exp_pairs.ptr as *const i32,
                    sc.d_n_act.ptr as *const i32,
                    out_buf.ptr as *mut f32,
                    n_embd,
                    moe.n_ff_exp as i32,
                    topk,
                    if is_ep { -local_n_exp } else { local_n_exp },
                    total_pairs,
                );
            } else {
                ops_ext::rad_llm_moe_gu_act_nvfp4(
                    s,
                    moe.w_gate_exps.ptr as *const u8,
                    moe.w_up_exps.ptr as *const u8,
                    sg.ptr as *const f32,
                    su.ptr as *const f32,
                    norm_buf.ptr as *const f32,
                    sc.d_itop.ptr as *const i32,
                    sc.d_act_q8.ptr,
                    moe.n_ff_exp as i32,
                    n_embd,
                    topk,
                    b as i32,
                    act_i,
                );
                ops_ext::rad_llm_moe_dn_nvfp4(
                    s,
                    moe.w_down_exps.ptr as *const u8,
                    sd.ptr as *const f32,
                    sc.d_act_q8.ptr,
                    sc.d_itop.ptr as *const i32,
                    sc.d_wtop.ptr as *const f32,
                    out_buf.ptr as *mut f32,
                    n_embd,
                    moe.n_ff_exp as i32,
                    topk,
                    b as i32,
                );
            }
            return Ok(false);
        }
        if let Some((bg, bu, bd)) = moe.exl3_i8_bits {
            let total_pairs = (b as i32) * topk;
            if !fused_rg {
                ops_ext::rad_llm_moe_group_experts(
                    s,
                    sc.d_itop.ptr as *const i32,
                    sc.d_act_exps.ptr as *mut i32,
                    sc.d_exp_offsets.ptr as *mut i32,
                    sc.d_exp_pairs.ptr as *mut i32,
                    sc.d_n_act.ptr as *mut i32,
                    moe.n_expert as i32,
                    total_pairs,
                );
            }
            if ops_ext::rad_llm_moe_exl3_i8_fused_grouped(
                s,
                moe.w_gate_exps.ptr as *const u8,
                moe.w_up_exps.ptr as *const u8,
                moe.w_down_exps.ptr as *const u8,
                norm_buf.ptr as *const f32,
                sc.d_wtop.ptr as *const f32,
                sc.d_act_exps.ptr as *const i32,
                sc.d_exp_offsets.ptr as *const i32,
                sc.d_exp_pairs.ptr as *const i32,
                sc.d_n_act.ptr as *const i32,
                out_buf.ptr as *mut f32,
                n_embd,
                moe.n_ff_exp as i32,
                topk,
                moe.n_expert as i32,
                total_pairs,
                bg,
                bu,
                bd,
                act_i,
            ) == 0 {
                return Ok(false);
            }
            ops_ext::rad_llm_moe_exl3_i8_gu_act_grouped(
                s,
                moe.w_gate_exps.ptr as *const u8,
                moe.w_up_exps.ptr as *const u8,
                norm_buf.ptr as *const f32,
                sc.d_act_exps.ptr as *const i32,
                sc.d_exp_offsets.ptr as *const i32,
                sc.d_exp_pairs.ptr as *const i32,
                sc.d_n_act.ptr as *const i32,
                sc.d_act_q8.ptr,
                moe.n_ff_exp as i32,
                n_embd,
                topk,
                moe.n_expert as i32,
                total_pairs,
                bg,
                bu,
                act_i,
            );
            ops_ext::rad_llm_moe_exl3_i8_dn_grouped(
                s,
                moe.w_down_exps.ptr as *const u8,
                sc.d_act_q8.ptr,
                sc.d_wtop.ptr as *const f32,
                sc.d_act_exps.ptr as *const i32,
                sc.d_exp_offsets.ptr as *const i32,
                sc.d_exp_pairs.ptr as *const i32,
                sc.d_n_act.ptr as *const i32,
                out_buf.ptr as *mut f32,
                n_embd,
                moe.n_ff_exp as i32,
                topk,
                moe.n_expert as i32,
                total_pairs,
                bd,
            );
            return Ok(false);
        }
        if let Some((gt, ut, dt)) = moe.gguf_iq_types {
            if b >= group_min_b && moe.n_expert <= 1024 && n_embd <= 3072 {
                let total_pairs = (b as i32) * topk;
                ops_ext::rad_llm_moe_group_experts(
                    s,
                    sc.d_itop.ptr as *const i32,
                    sc.d_act_exps.ptr as *mut i32,
                    sc.d_exp_offsets.ptr as *mut i32,
                    sc.d_exp_pairs.ptr as *mut i32,
                    sc.d_n_act.ptr as *mut i32,
                    moe.n_expert as i32,
                    total_pairs,
                );
                ops_ext::rad_llm_moe_gu_act_grouped_iq(
                    s,
                    moe.w_gate_exps.ptr as *const u8,
                    moe.w_up_exps.ptr as *const u8,
                    norm_buf.ptr as *const f32,
                    sc.d_act_exps.ptr as *const i32,
                    sc.d_exp_offsets.ptr as *const i32,
                    sc.d_exp_pairs.ptr as *const i32,
                    sc.d_n_act.ptr as *const i32,
                    sc.d_act_q8.ptr,
                    moe.n_ff_exp as i32,
                    n_embd,
                    topk,
                    moe.n_expert as i32,
                    total_pairs,
                    gt as i32,
                    ut as i32,
                    act_i,
                );
                ops_ext::rad_llm_moe_dn_grouped_iq(
                    s,
                    moe.w_down_exps.ptr as *const u8,
                    sc.d_act_q8.ptr,
                    sc.d_wtop.ptr as *const f32,
                    sc.d_act_exps.ptr as *const i32,
                    sc.d_exp_offsets.ptr as *const i32,
                    sc.d_exp_pairs.ptr as *const i32,
                    sc.d_n_act.ptr as *const i32,
                    out_buf.ptr as *mut f32,
                    n_embd,
                    moe.n_ff_exp as i32,
                    topk,
                    moe.n_expert as i32,
                    total_pairs,
                    dt as i32,
                );
            } else {
                ops_ext::rad_llm_moe_gu_act_iq(
                    s,
                    moe.w_gate_exps.ptr as *const u8,
                    moe.w_up_exps.ptr as *const u8,
                    norm_buf.ptr as *const f32,
                    sc.d_itop.ptr as *const i32,
                    sc.d_act_q8.ptr,
                    moe.n_ff_exp as i32,
                    n_embd,
                    topk,
                    b as i32,
                    gt as i32,
                    ut as i32,
                    act_i,
                );
                ops_ext::rad_llm_moe_dn_iq(
                    s,
                    moe.w_down_exps.ptr as *const u8,
                    sc.d_act_q8.ptr,
                    sc.d_itop.ptr as *const i32,
                    sc.d_wtop.ptr as *const f32,
                    out_buf.ptr as *mut f32,
                    n_embd,
                    moe.n_ff_exp as i32,
                    topk,
                    b as i32,
                    dt as i32,
                );
            }
            return Ok(false);
        }
        if !xq_ready || router_clobbers_xq {
            ops::rad_quantize_q8_1(s, norm_buf.ptr as *const f32, xq_buf.ptr, n_embd, b as i32);
        }
        if let Some(ref ssd) = moe.ssd_stream {
            let pool = ssd.pool()?;
            let tk = topk as usize;
            let total_pairs = b * tk;
            let mut h_itop = vec![0i32; total_pairs];
            let rc_s = rad_hip::hipStreamSynchronize(s);
            if rc_s != rad_hip::HIP_SUCCESS {
                anyhow::bail!("SSD MoE route sync failed rc={rc_s}");
            }
            let rc_d2h = rad_hip::hipMemcpy(
                h_itop.as_mut_ptr() as *mut core::ffi::c_void,
                sc.d_itop.ptr,
                total_pairs * 4,
                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
            );
            if rc_d2h != rad_hip::HIP_SUCCESS {
                anyhow::bail!("SSD MoE route d2h failed rc={rc_d2h}");
            }
            let max_chunk_b = (pool.n_slots / tk.max(1)).max(1);
            let xq_row_bytes = ((n_embd as usize) / 32) * 40;
            let mut t0 = 0usize;
            while t0 < b {
                if t0 > 0 {
                    let rc_w = rad_hip::hipStreamSynchronize(s);
                    if rc_w != rad_hip::HIP_SUCCESS {
                        anyhow::bail!("SSD MoE chunk sync failed rc={rc_w}");
                    }
                }
                let tb = (b - t0).min(max_chunk_b);
                let p0 = t0 * tk;
                let p1 = (t0 + tb) * tk;
                let mut h_slots = vec![0i32; tb * tk];
                pool.ensure_batch(s, ssd.layer_idx, &ssd.gate, &ssd.up, &ssd.down, &h_itop[p0..p1], &mut h_slots)?;
                let rc_h2d = rad_hip::hipMemcpy(
                    (sc.d_itop.ptr as *mut i32).add(p0) as *mut core::ffi::c_void,
                    h_slots.as_ptr() as *const core::ffi::c_void,
                    h_slots.len() * 4,
                    rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                );
                if rc_h2d != rad_hip::HIP_SUCCESS {
                    anyhow::bail!("SSD MoE slot h2d failed rc={rc_h2d}");
                }
                let itop_ptr = (sc.d_itop.ptr as *const i32).add(p0);
                let wtop_ptr = (sc.d_wtop.ptr as *const f32).add(p0);
                let out_ptr = (out_buf.ptr as *mut f32).add(t0 * (n_embd as usize));
                if let Some((gt, ut, dt)) = pool.raw_iq_types {
                    let norm_ptr = (norm_buf.ptr as *const f32).add(t0 * (n_embd as usize));
                    ops_ext::rad_llm_moe_gu_act_iq(
                        s,
                        pool.pool_gate.ptr as *const u8,
                        pool.pool_up.ptr as *const u8,
                        norm_ptr,
                        itop_ptr,
                        sc.d_act_q8.ptr,
                        moe.n_ff_exp as i32,
                        n_embd,
                        topk,
                        tb as i32,
                        gt as i32,
                        ut as i32,
                        act_i,
                    );
                    ops_ext::rad_llm_moe_dn_iq(
                        s,
                        pool.pool_down.ptr as *const u8,
                        sc.d_act_q8.ptr,
                        itop_ptr,
                        wtop_ptr,
                        out_ptr,
                        n_embd,
                        moe.n_ff_exp as i32,
                        topk,
                        tb as i32,
                        dt as i32,
                    );
                } else {
                    let xq_ptr = (xq_buf.ptr as *mut u8).add(t0 * xq_row_bytes) as *mut core::ffi::c_void;
                    if t0 > 0 {
                        let norm_ptr = (norm_buf.ptr as *const f32).add(t0 * (n_embd as usize));
                        ops::rad_quantize_q8_1(s, norm_ptr, xq_ptr, n_embd, tb as i32);
                    }
                    ops_ext::rad_llm_moe_gu_act_q4_0(
                        s,
                        pool.pool_gate.ptr as *const u8,
                        pool.pool_up.ptr as *const u8,
                        xq_ptr as *const core::ffi::c_void,
                        itop_ptr,
                        sc.d_act_q8.ptr,
                        moe.n_ff_exp as i32,
                        n_embd,
                        topk,
                        tb as i32,
                        act_i,
                    );
                    ops_ext::rad_llm_moe_dn_q4_0(
                        s,
                        pool.pool_down.ptr as *const u8,
                        sc.d_act_q8.ptr,
                        itop_ptr,
                        wtop_ptr,
                        out_ptr,
                        n_embd,
                        moe.n_ff_exp as i32,
                        topk,
                        tb as i32,
                    );
                }
                t0 += tb;
            }
            return Ok(false);
        }
        let mut sh_fused_done = false;
        if b >= group_min_b && moe.n_expert <= 1024 {
            let total_pairs = (b as i32) * topk;
            if !fused_rg {
                ops_ext::rad_llm_moe_group_experts(
                    s,
                    sc.d_itop.ptr as *const i32,
                    sc.d_act_exps.ptr as *mut i32,
                    sc.d_exp_offsets.ptr as *mut i32,
                    sc.d_exp_pairs.ptr as *mut i32,
                    sc.d_n_act.ptr as *mut i32,
                    moe.n_expert as i32,
                    total_pairs,
                );
            }
            let try_sh = fused_sh_bufs.and_then(|(sh_act, sh_out)| {
                let sh = moe.shared.as_ref()?;
                let max_sh_b = if cfg!(target_os = "macos") { 16 } else { 191 };
                #[cfg(target_os = "macos")]
                if !mtl_moe_sh_enabled() || std::env::var("RAD_MTL_MOE_GRP_SH").map(|v| v != "1").unwrap_or(true) {
                    return None;
                }
                if b >= 2
                    && b <= max_sh_b
                    && act_i != 4
                    && !sh.rot_down
                    && sh.w_gate.fmt == LinearFormat::Q4_0
                    && sh.w_up.fmt == LinearFormat::Q4_0
                    && sh.w_down.fmt == LinearFormat::Q4_0
                    && sh.w_gate.bias.is_none()
                    && sh.w_up.bias.is_none()
                    && sh.w_down.bias.is_none()
                    && sh.w_gate.n_out == moe.n_ff_exp
                    && sh.w_up.n_out == moe.n_ff_exp
                    && sh.w_down.n_out == cfg.n_embd
                    && sh.w_down.n_in == moe.n_ff_exp
                    && (moe.n_ff_exp >> 5) <= 16
                    && sh_act.len >= b * (moe.n_ff_exp / 32) * 40
                    && sh_out.len >= b * cfg.n_embd * 4
                {
                    Some((sh, sh_act, sh_out))
                } else {
                    None
                }
            });
            let mut gu_done = false;
            let mut dn_done = false;
            if let Some((sh, sh_act, sh_out)) = try_sh {
                #[cfg(target_os = "macos")]
                let gu_rc = rad_mtl_moe_gu_act_grouped_sh_q4_0(
                    s,
                    moe.w_gate_exps.ptr as *const u8,
                    moe.w_up_exps.ptr as *const u8,
                    xq_buf.ptr,
                    sc.d_act_exps.ptr as *const i32,
                    sc.d_exp_offsets.ptr as *const i32,
                    sc.d_exp_pairs.ptr as *const i32,
                    sc.d_n_act.ptr as *const i32,
                    sc.d_act_q8.ptr,
                    moe.n_ff_exp as i32,
                    n_embd,
                    topk,
                    moe.n_expert as i32,
                    total_pairs,
                    act_i,
                    sh.w_gate.w.ptr as *const u8,
                    sh.w_up.w.ptr as *const u8,
                    sh_act.ptr,
                    b as i32,
                );
                #[cfg(not(target_os = "macos"))]
                let gu_rc = ops_ext::rad_llm_moe_gu_act_grouped_sh_q4_0(
                    s,
                    moe.w_gate_exps.ptr as *const u8,
                    moe.w_up_exps.ptr as *const u8,
                    xq_buf.ptr,
                    sc.d_act_exps.ptr as *const i32,
                    sc.d_exp_offsets.ptr as *const i32,
                    sc.d_exp_pairs.ptr as *const i32,
                    sc.d_n_act.ptr as *const i32,
                    sc.d_act_q8.ptr,
                    moe.n_ff_exp as i32,
                    n_embd,
                    topk,
                    moe.n_expert as i32,
                    total_pairs,
                    act_i,
                    sh.w_gate.w.ptr as *const u8,
                    sh.w_up.w.ptr as *const u8,
                    sh_act.ptr,
                    b as i32,
                );
                if gu_rc == 0 {
                    gu_done = true;
                    #[cfg(target_os = "macos")]
                    let dn_rc = rad_mtl_moe_dn_grouped_sh_q4_0(
                        s,
                        moe.w_down_exps.ptr as *const u8,
                        sc.d_act_q8.ptr,
                        sc.d_wtop.ptr as *const f32,
                        sc.d_act_exps.ptr as *const i32,
                        sc.d_exp_offsets.ptr as *const i32,
                        sc.d_exp_pairs.ptr as *const i32,
                        sc.d_n_act.ptr as *const i32,
                        out_buf.ptr as *mut f32,
                        n_embd,
                        moe.n_ff_exp as i32,
                        topk,
                        moe.n_expert as i32,
                        total_pairs,
                        sh.w_down.w.ptr as *const u8,
                        sh_act.ptr,
                        sh_out.ptr as *mut f32,
                        b as i32,
                    );
                    #[cfg(not(target_os = "macos"))]
                    let dn_rc = ops_ext::rad_llm_moe_dn_grouped_sh_q4_0(
                        s,
                        moe.w_down_exps.ptr as *const u8,
                        sc.d_act_q8.ptr,
                        sc.d_wtop.ptr as *const f32,
                        sc.d_act_exps.ptr as *const i32,
                        sc.d_exp_offsets.ptr as *const i32,
                        sc.d_exp_pairs.ptr as *const i32,
                        sc.d_n_act.ptr as *const i32,
                        out_buf.ptr as *mut f32,
                        n_embd,
                        moe.n_ff_exp as i32,
                        topk,
                        moe.n_expert as i32,
                        total_pairs,
                        sh.w_down.w.ptr as *const u8,
                        sh_act.ptr,
                        sh_out.ptr as *mut f32,
                        b as i32,
                    );
                    if dn_rc == 0 {
                        dn_done = true;
                        sh_fused_done = true;
                    }
                }
            }
            if !gu_done {
                ops_ext::rad_llm_moe_gu_act_grouped_q4_0(
                    s,
                    moe.w_gate_exps.ptr as *const u8,
                    moe.w_up_exps.ptr as *const u8,
                    xq_buf.ptr,
                    sc.d_act_exps.ptr as *const i32,
                    sc.d_exp_offsets.ptr as *const i32,
                    sc.d_exp_pairs.ptr as *const i32,
                    sc.d_n_act.ptr as *const i32,
                    sc.d_act_q8.ptr,
                    moe.n_ff_exp as i32,
                    n_embd,
                    topk,
                    moe.n_expert as i32,
                    total_pairs,
                    act_i,
                );
            }
            if !dn_done {
                ops_ext::rad_llm_moe_dn_grouped_q4_0(
                    s,
                    moe.w_down_exps.ptr as *const u8,
                    sc.d_act_q8.ptr,
                    sc.d_wtop.ptr as *const f32,
                    sc.d_act_exps.ptr as *const i32,
                    sc.d_exp_offsets.ptr as *const i32,
                    sc.d_exp_pairs.ptr as *const i32,
                    sc.d_n_act.ptr as *const i32,
                    out_buf.ptr as *mut f32,
                    n_embd,
                    moe.n_ff_exp as i32,
                    topk,
                    moe.n_expert as i32,
                    total_pairs,
                );
            }
        } else {
            let mut b1_gu_done = false;
            let mut b1_dn_done = false;
            if b == 1 {
                let try_b1_sh = fused_sh_bufs.and_then(|(sh_act, sh_out)| {
                    let sh = moe.shared.as_ref()?;
                    #[cfg(target_os = "macos")]
                    if !mtl_moe_sh_enabled() {
                        return None;
                    }
                    if act_i != 4
                        && !sh.rot_down
                        && sh.w_gate.fmt == LinearFormat::Q4_0
                        && sh.w_up.fmt == LinearFormat::Q4_0
                        && sh.w_down.fmt == LinearFormat::Q4_0
                        && sh.w_gate.bias.is_none()
                        && sh.w_up.bias.is_none()
                        && sh.w_down.bias.is_none()
                        && sh.w_gate.n_out == moe.n_ff_exp
                        && sh.w_up.n_out == moe.n_ff_exp
                        && sh.w_down.n_out == cfg.n_embd
                        && sh.w_down.n_in == moe.n_ff_exp
                        && sh_act.len >= (moe.n_ff_exp / 32) * 40
                        && sh_out.len >= cfg.n_embd * 4
                    {
                        Some((sh, sh_act, sh_out))
                    } else {
                        None
                    }
                });
                if let Some((sh, sh_act, sh_out)) = try_b1_sh {
                    #[cfg(target_os = "macos")]
                    let gu_rc = rad_mtl_moe_gu_act_b1_sh_q4_0(
                        s,
                        moe.w_gate_exps.ptr as *const u8,
                        moe.w_up_exps.ptr as *const u8,
                        xq_buf.ptr,
                        sc.d_itop.ptr as *const i32,
                        sc.d_act_q8.ptr,
                        moe.n_ff_exp as i32,
                        n_embd,
                        topk,
                        act_i,
                        sh.w_gate.w.ptr as *const u8,
                        sh.w_up.w.ptr as *const u8,
                        sh_act.ptr,
                    );
                    #[cfg(not(target_os = "macos"))]
                    let gu_rc = call_rocm_moe_gu_act_b1_sh_q4_0(
                        s,
                        moe.w_gate_exps.ptr as *const u8,
                        moe.w_up_exps.ptr as *const u8,
                        xq_buf.ptr,
                        sc.d_itop.ptr as *const i32,
                        sc.d_act_q8.ptr,
                        moe.n_ff_exp as i32,
                        n_embd,
                        topk,
                        act_i,
                        sh.w_gate.w.ptr as *const u8,
                        sh.w_up.w.ptr as *const u8,
                        sh_act.ptr,
                    );
                    if gu_rc == 0 {
                        b1_gu_done = true;
                        #[cfg(target_os = "macos")]
                        let dn_rc = rad_mtl_moe_dn_b1_sh_q4_0(
                            s,
                            moe.w_down_exps.ptr as *const u8,
                            sc.d_act_q8.ptr,
                            sc.d_itop.ptr as *const i32,
                            sc.d_wtop.ptr as *const f32,
                            out_buf.ptr as *mut f32,
                            n_embd,
                            moe.n_ff_exp as i32,
                            topk,
                            sh.w_down.w.ptr as *const u8,
                            sh_act.ptr,
                            sh_out.ptr as *mut f32,
                        );
                        #[cfg(not(target_os = "macos"))]
                        let dn_rc = call_rocm_moe_dn_b1_sh_q4_0(
                            s,
                            moe.w_down_exps.ptr as *const u8,
                            sc.d_act_q8.ptr,
                            sc.d_itop.ptr as *const i32,
                            sc.d_wtop.ptr as *const f32,
                            out_buf.ptr as *mut f32,
                            n_embd,
                            moe.n_ff_exp as i32,
                            topk,
                            sh.w_down.w.ptr as *const u8,
                            sh_act.ptr,
                            sh_out.ptr as *mut f32,
                        );
                        if dn_rc == 0 {
                            b1_dn_done = true;
                            sh_fused_done = true;
                        }
                    }
                }
            }
            if !b1_gu_done {
                ops_ext::rad_llm_moe_gu_act_q4_0(
                    s,
                    moe.w_gate_exps.ptr as *const u8,
                    moe.w_up_exps.ptr as *const u8,
                    xq_buf.ptr,
                    sc.d_itop.ptr as *const i32,
                    sc.d_act_q8.ptr,
                    moe.n_ff_exp as i32,
                    n_embd,
                    topk,
                    b as i32,
                    act_i,
                );
            }
            if !b1_dn_done {
                ops_ext::rad_llm_moe_dn_q4_0(
                    s,
                    moe.w_down_exps.ptr as *const u8,
                    sc.d_act_q8.ptr,
                    sc.d_itop.ptr as *const i32,
                    sc.d_wtop.ptr as *const f32,
                    out_buf.ptr as *mut f32,
                    n_embd,
                    moe.n_ff_exp as i32,
                    topk,
                    b as i32,
                );
            }
        }
        return Ok(sh_fused_done);
    }
}

pub fn apply_shared_expert_gate_dev(
    s: HipStream,
    x_norm: &DevBuf,
    gate_w: &DevBuf,
    sh_out: &DevBuf,
    n_embd: usize,
    b: usize,
) -> Result<()> {
    unsafe {
        ops_ext::rad_llm_shared_gate(
            s,
            x_norm.ptr as *const f32,
            gate_w.ptr as *const f32,
            sh_out.ptr as *mut f32,
            n_embd as i32,
            b as i32,
        );
    }
    Ok(())
}

pub fn apply_shared_expert_gate(
    s: HipStream,
    x_norm: &DevBuf,
    gate_w: &[f32],
    sh_out: &DevBuf,
    n_embd: usize,
    b: usize,
) -> Result<()> {
    let gw = crate::weights::upload_f32(gate_w)?;
    apply_shared_expert_gate_dev(s, x_norm, &gw, sh_out, n_embd, b)?;
    unsafe { rad_hip::hipStreamSynchronize(s) };
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn try_ane_moe_shared_overlap(
    s: HipStream,
    moe: &StackedMoeFfn,
    sc: &StackedMoeScratch,
    cfg: &LlmConfig,
    norm_buf: &DevBuf,
    xq_buf: &DevBuf,
    router_logits: &DevBuf,
    moe_accum: &DevBuf,
    proj_out: &DevBuf,
    b: usize,
    act_i: i32,
    xq_ready: bool,
    has_hadamard: bool,
) -> Result<(bool, bool)> {
    static ANE_MOE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let compact_nax = unsafe { ops_ext::rad_mtl_is_compact_nax() != 0 };
    let en = *ANE_MOE.get_or_init(|| {
        std::env::var("RAD_ANE_MOE")
            .map(|v| v != "0")
            .unwrap_or(compact_nax)
    });
    let min_b = if compact_nax { 128 } else { 256 };
    if !en {
        static FUSED_SH_I8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sh_en = *FUSED_SH_I8.get_or_init(|| {
            std::env::var("RAD_FUSED_SH_I8").map(|v| v != "0").unwrap_or(true)
        });
        if sh_en && xq_ready && b >= 256 && !has_hadamard && act_i == 0 {
            if let Some(ref sh) = moe.shared {
                if sh.w_gate.bias.is_none()
                    && sh.w_up.bias.is_none()
                    && sh.w_down.bias.is_none()
                    && sh.w_gate.fmt == LinearFormat::Q4_0
                    && sh.w_up.fmt == LinearFormat::Q4_0
                    && sh.w_down.fmt == LinearFormat::Q4_0
                    && sh.w_gate.n_out == 512
                    && sh.w_up.n_out == 512
                    && sh.w_down.n_in == 512
                    && sh.w_down.n_out == cfg.n_embd
                {
                    let rc = unsafe {
                        rad_mtl_shared_mlp_i8(
                            s,
                            sh.w_gate.w.ptr as *const u8,
                            sh.w_up.w.ptr as *const u8,
                            sh.w_down.w.ptr as *const u8,
                            xq_buf.ptr,
                            proj_out.ptr as *mut f32,
                            cfg.n_embd as i32,
                            512,
                            b as i32,
                        )
                    };
                    if rc == 0 {
                        return Ok((false, true));
                    }
                }
            }
        }
        return Ok((false, false));
    }
    if b < min_b || has_hadamard || act_i != 0 {
        return Ok((false, false));
    }
    let Some(ref sh) = moe.shared else {
        return Ok((false, false));
    };
    if sh.w_gate.bias.is_some()
        || sh.w_up.bias.is_some()
        || sh.w_down.bias.is_some()
        || sh.w_gate.fmt != sh.w_up.fmt
        || sh.w_gate.fmt != sh.w_down.fmt
    {
        return Ok((false, false));
    }
    let fc = match sh.w_gate.fmt {
        LinearFormat::Q4_0 => 0,
        LinearFormat::Q8_0 => 1,
        LinearFormat::Q2_0 => 2,
        LinearFormat::Bf16 => 3,
        LinearFormat::F32 => 4,
        _ => return Ok((false, false)),
    };
    let n_embd = cfg.n_embd as i32;
    let n_ff_sh = sh.w_gate.n_out as i32;
    let b_ane = unsafe { ops_ext::rad_ane_llm_ffn_split(n_embd, n_ff_sh, b as i32, fc, act_i) };
    if b_ane <= 0 {
        return Ok((false, false));
    }
    unsafe { rad_hip::hipStreamSynchronize(s) };
    run_stacked_moe_routed(s, moe, sc, cfg, norm_buf, xq_buf, router_logits, moe_accum, b, act_i, xq_ready)?;
    unsafe { ops_ext::rad_mtl_flush_async(s) };
    let ok = unsafe {
        ops_ext::rad_ane_llm_swiglu_ffn(
            s,
            sh.w_gate.w.ptr as *const u8,
            sh.w_up.w.ptr as *const u8,
            sh.w_down.w.ptr as *const u8,
            fc,
            norm_buf.ptr as *const f32,
            proj_out.ptr as *mut f32,
            n_embd,
            n_ff_sh,
            b as i32,
            act_i,
            0,
        ) != 0
    };
    Ok((true, ok))
}

#[inline]
pub(crate) fn can_prequant_up_into_mix(
    up_q: bool,
    up_in_q_ptr: *const std::ffi::c_void,
    mix_ptr: *const std::ffi::c_void,
) -> bool {
    up_q && !up_in_q_ptr.is_null() && up_in_q_ptr != mix_ptr
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn can_fuse_moe_route_and_group(
    no_nvfp4: bool,
    no_iq: bool,
    no_ssd: bool,
    b: usize,
    group_min_b: usize,
    n_expert: usize,
    topk: i32,
    sigmoid_router: bool,
    norm_topk: bool,
    no_bias: bool,
) -> bool {
    no_nvfp4
        && no_iq
        && no_ssd
        && b >= group_min_b
        && b <= 128
        && n_expert > 0
        && n_expert <= 256
        && topk > 0
        && topk <= 8
        && !sigmoid_router
        && norm_topk
        && no_bias
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn try_ane_moe_shared_overlap(
    _s: HipStream,
    _moe: &StackedMoeFfn,
    _sc: &StackedMoeScratch,
    _cfg: &LlmConfig,
    _norm_buf: &DevBuf,
    _xq_buf: &DevBuf,
    _router_logits: &DevBuf,
    _moe_accum: &DevBuf,
    _proj_out: &DevBuf,
    _b: usize,
    _act_i: i32,
    _xq_ready: bool,
    _has_hadamard: bool,
) -> Result<(bool, bool)> {
    Ok((false, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_up_fallback_rejects_aliased_mix_buf() {
        let mut buf_a = 0u8;
        let mut buf_b = 0u8;
        let pa = (&mut buf_a as *mut u8) as *const std::ffi::c_void;
        let pb = (&mut buf_b as *mut u8) as *const std::ffi::c_void;
        assert!(!can_prequant_up_into_mix(true, pa, pa));
        assert!(!can_prequant_up_into_mix(false, pa, pb));
        assert!(!can_prequant_up_into_mix(true, std::ptr::null(), pb));
        assert!(can_prequant_up_into_mix(true, pa, pb));
    }

    #[test]
    fn moe_route_and_group_guard_bounds() {
        assert!(can_fuse_moe_route_and_group(true, true, true, 8, 2, 256, 8, false, true, true));
        assert!(can_fuse_moe_route_and_group(true, true, true, 2, 2, 128, 4, false, true, true));
        assert!(!can_fuse_moe_route_and_group(true, true, true, 1, 2, 256, 8, false, true, true));
        assert!(!can_fuse_moe_route_and_group(true, true, true, 129, 2, 256, 8, false, true, true));
        assert!(!can_fuse_moe_route_and_group(true, true, true, 8, 2, 512, 8, false, true, true));
        assert!(!can_fuse_moe_route_and_group(true, true, true, 8, 2, 256, 8, true, true, true));
        assert!(!can_fuse_moe_route_and_group(true, true, true, 8, 2, 256, 8, false, true, false));
        assert!(!can_fuse_moe_route_and_group(false, true, true, 8, 2, 256, 8, false, true, true));
    }
}
