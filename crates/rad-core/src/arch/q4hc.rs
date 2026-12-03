use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use crate::arch::config::LlmConfig;
use crate::arch::ops_ext;
use crate::arch::standard::DenseMlp;
use crate::ops;
use crate::weights::{dev_alloc, GpuLinear, LinearFormat, WeightSource};

pub struct HcSubLayer {
    pub norm: DevBuf,
    pub down: GpuLinear,
    pub up: GpuLinear,
    pub inject: Option<DevBuf>,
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
    pub mix_buf: DevBuf,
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
        if cfg.hc_mult <= 1 || !src.has_tensor("blk.0.hc_attn_norm.weight") {
            return Ok(None);
        }
        let hc_mult = cfg.hc_mult;
        let n_embd = cfg.n_embd;
        let hc_dim = hc_mult * n_embd;
        let low_rank = cfg.hc_low_rank.max(320);
        let mut layers = Vec::with_capacity(l_end.saturating_sub(l_start));
        for i in l_start..l_end {
            let p = format!("blk.{i}");
            let attn = HcSubLayer {
                norm: src.load_f32_dev(&format!("{p}.hc_attn_norm.weight"))?,
                down: src.load_linear_gpu(&format!("{p}.hc_attn_down.weight"), None, lin_fmt)?,
                up: src.load_linear_gpu(&format!("{p}.hc_attn_up.weight"), None, lin_fmt)?,
                inject: if src.has_tensor(&format!("{p}.hc_attn_inject.weight")) {
                    Some(src.load_f32_dev(&format!("{p}.hc_attn_inject.weight"))?)
                } else {
                    None
                },
            };
            let ffn = HcSubLayer {
                norm: src.load_f32_dev(&format!("{p}.hc_ffn_norm.weight"))?,
                down: src.load_linear_gpu(&format!("{p}.hc_ffn_down.weight"), None, lin_fmt)?,
                up: src.load_linear_gpu(&format!("{p}.hc_ffn_up.weight"), None, lin_fmt)?,
                inject: if src.has_tensor(&format!("{p}.hc_ffn_inject.weight")) {
                    Some(src.load_f32_dev(&format!("{p}.hc_ffn_inject.weight"))?)
                } else {
                    None
                },
            };
            layers.push(HcLayerPair { attn, ffn });
        }
        let out_norm = if load_out_hc && src.has_tensor("output_hc_norm.weight") {
            Some(src.load_f32_dev("output_hc_norm.weight")?)
        } else {
            None
        };
        let out_down = if load_out_hc && src.has_tensor("output_hc_down.weight") {
            Some(src.load_linear_gpu("output_hc_down.weight", None, lin_fmt)?)
        } else {
            None
        };
        let out_up = if load_out_hc && src.has_tensor("output_hc_up.weight") {
            Some(src.load_linear_gpu("output_hc_up.weight", None, lin_fmt)?)
        } else {
            None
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
            mix_buf: dev_alloc(max_batch * hc_dim * 4)?,
        }))
    }

    pub fn init_from_embd(&mut self, s: HipStream, cur: &DevBuf, b: usize) -> Result<()> {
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

    pub fn pre_sublayer(
        &self,
        s: HipStream,
        li: usize,
        is_ffn: bool,
        norm_out: &mut DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
        _norm_offset: f32,
    ) -> Result<()> {
        let sub = if is_ffn { &self.layers[li].ffn } else { &self.layers[li].attn };
        unsafe {
            ops_ext::rad_llm_hc_group_rmsnorm(
                s,
                self.streams.ptr as *const f32,
                sub.norm.ptr as *const f32,
                self.norm_buf.ptr as *mut f32,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
                rms_eps,
            );
        }
        sub.down.matmul(s, self.norm_buf.ptr as *const f32, xq_ptr, self.low_buf.ptr as *mut f32, b)?;
        let inv_hc = 1.0f32 / (self.hc_mult as f32);
        unsafe {
            ops_ext::rad_llm_hc_scale_silu(
                s,
                self.low_buf.ptr as *mut f32,
                inv_hc,
                (b * sub.down.n_out) as i32,
            );
        }
        sub.up.matmul(s, self.low_buf.ptr as *const f32, xq_ptr, self.mix_buf.ptr as *mut f32, b)?;
        unsafe {
            ops_ext::rad_llm_hc_mean_collapse(
                s,
                self.norm_buf.ptr as *const f32,
                self.mix_buf.ptr as *const f32,
                norm_out.ptr as *mut f32,
                self.n_embd as i32,
                self.hc_mult as i32,
                b as i32,
            );
        }
        Ok(())
    }

    pub fn post_sublayer(
        &mut self,
        s: HipStream,
        li: usize,
        is_ffn: bool,
        delta: &DevBuf,
        b: usize,
    ) -> Result<()> {
        let sub = if is_ffn { &self.layers[li].ffn } else { &self.layers[li].attn };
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
        cur_out: &mut DevBuf,
        xq_ptr: *mut std::ffi::c_void,
        b: usize,
        rms_eps: f32,
        _norm_offset: f32,
    ) -> Result<()> {
        if let (Some(on), Some(od), Some(ou)) = (&self.out_norm, &self.out_down, &self.out_up) {
            unsafe {
                ops_ext::rad_llm_hc_group_rmsnorm(
                    s,
                    self.streams.ptr as *const f32,
                    on.ptr as *const f32,
                    self.norm_buf.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                    rms_eps,
                );
            }
            od.matmul(s, self.norm_buf.ptr as *const f32, xq_ptr, self.low_buf.ptr as *mut f32, b)?;
            let inv_hc = 1.0f32 / (self.hc_mult as f32);
            unsafe {
                ops_ext::rad_llm_hc_scale_silu(
                    s,
                    self.low_buf.ptr as *mut f32,
                    inv_hc,
                    (b * od.n_out) as i32,
                );
            }
            ou.matmul(s, self.low_buf.ptr as *const f32, xq_ptr, self.mix_buf.ptr as *mut f32, b)?;
            unsafe {
                ops_ext::rad_llm_hc_mean_collapse(
                    s,
                    self.norm_buf.ptr as *const f32,
                    self.mix_buf.ptr as *const f32,
                    cur_out.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                );
            }
        } else {
            unsafe {
                ops_ext::rad_llm_hc_mean_collapse(
                    s,
                    self.streams.ptr as *const f32,
                    std::ptr::null(),
                    cur_out.ptr as *mut f32,
                    self.n_embd as i32,
                    self.hc_mult as i32,
                    b as i32,
                );
            }
        }
        Ok(())
    }
}

pub struct StackedMoeFfn {
    pub router: GpuLinear,
    pub router_bias: Option<DevBuf>,
    pub w_gate_exps: DevBuf,
    pub w_up_exps: DevBuf,
    pub w_down_exps: DevBuf,
    pub n_expert: usize,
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
        Ok(Self {
            d_itop: dev_alloc(pairs * 4)?,
            d_wtop: dev_alloc(pairs * 4)?,
            d_act_q8: dev_alloc(pairs * nblk * 40)?,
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

pub fn load_stacked_moe_gguf(
    src: &WeightSource,
    li: usize,
    lin_fmt: LinearFormat,
) -> Result<StackedMoeFfn> {
    let p = format!("blk.{li}");
    let router = src.load_linear_gpu(&format!("{p}.ffn_gate_inp.weight"), None, LinearFormat::F32)?;
    let router_bias = if src.has_tensor(&format!("{p}.exp_probs_b.bias")) {
        Some(src.load_f32_dev(&format!("{p}.exp_probs_b.bias"))?)
    } else {
        None
    };
    let (w_gate_exps, n_expert, n_ff_exp, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_gate_exps.weight"))?;
    let (w_up_exps, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_up_exps.weight"))?;
    let (w_down_exps, _, _, _) = src.load_gguf_experts_stacked(&format!("{p}.ffn_down_exps.weight"))?;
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
        n_expert,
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
) -> Result<()> {
    let n_embd = cfg.n_embd as i32;
    let topk = cfg.n_expert_used.min(moe.n_expert).max(1) as i32;
    moe.router.matmul(
        s,
        norm_buf.ptr as *const f32,
        xq_buf.ptr,
        router_logits.ptr as *mut f32,
        b,
    )?;
    let bias_ptr = moe.router_bias.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
    unsafe {
        ops_ext::rad_llm_moe_route_topk(
            s,
            router_logits.ptr as *const f32,
            bias_ptr,
            sc.d_itop.ptr as *mut i32,
            sc.d_wtop.ptr as *mut f32,
            moe.n_expert as i32,
            topk,
            b as i32,
            if cfg.moe_sigmoid_router { 1 } else { 0 },
            if cfg.moe_norm_topk { 1 } else { 0 },
            cfg.moe_router_scale,
        );
        ops::rad_quantize_q8_1(s, norm_buf.ptr as *const f32, xq_buf.ptr, n_embd, b as i32);
        if b >= 8 && moe.n_expert <= 1024 {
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
            ops::rad_zero_f32(s, out_buf.ptr as *mut f32, (b as i32) * n_embd);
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
        } else {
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
    Ok(())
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
    sh_out: &mut DevBuf,
    n_embd: usize,
    b: usize,
) -> Result<()> {
    let gw = crate::weights::upload_f32(gate_w)?;
    apply_shared_expert_gate_dev(s, x_norm, &gw, sh_out, n_embd, b)?;
    unsafe { rad_hip::hipStreamSynchronize(s) };
    Ok(())
}
