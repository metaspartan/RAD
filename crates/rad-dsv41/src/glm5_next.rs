use anyhow::{anyhow, Result};
use core::ffi::c_void;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaBuf, CudaFail, CudaStream};
use serde::Deserialize;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;
use crate::cuda_ops;
use crate::safetensors::SafetensorsIndex;
use crate::weights::{load_raw_buf_replicated, Exl3Linear};

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct Glm5NextTextConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default)]
    pub n_routed_experts: usize,
    #[serde(default = "def_k")]
    pub num_experts_per_tok: usize,
    #[serde(default = "def_sh")]
    pub n_shared_experts: usize,
    #[serde(default = "def_scale")]
    pub routed_scaling_factor: f32,
    #[serde(default = "def_lim")]
    pub swiglu_limit: f32,
    #[serde(default = "def_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "def_hc")]
    pub hc_mult: usize,
    #[serde(default = "def_sink")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "def_eps")]
    pub hc_eps: f32,
    #[serde(default)]
    pub q_lora_rank: usize,
    #[serde(default)]
    pub kv_lora_rank: usize,
    #[serde(default = "def_nope")]
    pub qk_nope_head_dim: usize,
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    #[serde(default = "def_nope")]
    pub v_head_dim: usize,
    #[serde(default = "def_kda_h")]
    pub linear_num_heads: usize,
    #[serde(default = "def_kda_d")]
    pub linear_head_dim: usize,
    #[serde(default = "def_conv")]
    pub short_conv_kernel_size: usize,
    #[serde(default = "def_glb")]
    pub gate_lower_bound: f32,
    #[serde(default)]
    pub layer_types: Vec<String>,
}

fn def_k() -> usize { 8 }
fn def_sh() -> usize { 1 }
fn def_scale() -> f32 { 2.5 }
fn def_lim() -> f32 { 10.0 }
fn def_eps() -> f32 { 1e-6 }
fn def_hc() -> usize { 4 }
fn def_sink() -> usize { 20 }
fn def_nope() -> usize { 256 }
fn def_kda_h() -> usize { 64 }
fn def_kda_d() -> usize { 128 }
fn def_conv() -> usize { 4 }
fn def_glb() -> f32 { -5.0 }

#[derive(Debug, Clone, Deserialize)]
pub struct Glm5NextRootConfig {
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    pub text_config: Glm5NextTextConfig,
}

pub fn is_glm5_next_model(model_dir: &Path) -> bool {
    let p = model_dir.join("config.json");
    let Ok(txt) = std::fs::read_to_string(p) else { return false };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else { return false };
    let mt = v
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .or_else(|| v.get("model_type"))
        .and_then(|s| s.as_str())
        .unwrap_or("");
    matches!(mt, "glm5_next_text" | "glm5_next" | "glm5-next")
}

struct F16Weight {
    buf: CudaBuf,
    k: usize,
    n: usize,
}

enum AnyLinear {
    Exl3(Exl3Linear),
    F16(F16Weight),
}

fn load_bf16_as_f16(idx: Option<&mut SafetensorsIndex>, name: &str, comm: &mut Tp2Comm) -> Result<F16Weight> {
    let world = comm.world_size();
    let (k, n, bytes) = if world > 1 && comm.rank != 0 {
        let meta = comm.recv_u64_slice()?;
        let raw = comm.recv_bytes()?;
        (meta[0] as usize, meta[1] as usize, raw)
    } else {
        let idx = idx.ok_or_else(|| anyhow!("rank 0 missing safetensors index"))?;
        let (t, raw) = idx.get_tensor(name)?;
        let n = t.shape[0];
        let k = if t.shape.len() > 1 { t.shape[1] } else { 1 };
        let vec = raw.to_vec();
        if world > 1 {
            comm.send_u64_slice(&[k as u64, n as u64])?;
            comm.send_bytes(&vec)?;
        }
        (k, n, vec)
    };
    let mut tmp = CudaBuf::new(bytes.len().max(4)).map_err(CudaFail)?;
    tmp.copy_from(&bytes, None).map_err(CudaFail)?;
    let dst = CudaBuf::new((k * n * 2).max(4)).map_err(CudaFail)?;
    unsafe {
        cuda_ops::rad_cuda_bf16_to_f16(tmp.ptr, dst.ptr, k * n, std::ptr::null_mut());
    }
    rad_cuda::sync_device().map_err(CudaFail)?;
    Ok(F16Weight { buf: dst, k, n })
}

fn load_any_linear(mut idx: Option<&mut SafetensorsIndex>, prefix: &str, comm: &mut Tp2Comm) -> Result<AnyLinear> {
    let world = comm.world_size();
    let is_exl3 = if world > 1 && comm.rank != 0 {
        let mut f = 0u32;
        comm.broadcast_u32(&mut f)?;
        f != 0
    } else {
        let has = idx.as_ref().map(|i| i.contains(&format!("{prefix}.trellis"))).unwrap_or(false);
        if world > 1 {
            let mut f = if has { 1u32 } else { 0u32 };
            comm.broadcast_u32(&mut f)?;
        }
        has
    };
    if is_exl3 {
        Ok(AnyLinear::Exl3(Exl3Linear::load_replicated(idx.as_deref_mut(), prefix, comm)?))
    } else {
        Ok(AnyLinear::F16(load_bf16_as_f16(idx.as_deref_mut(), &format!("{prefix}.weight"), comm)?))
    }
}

enum Glm5Attn {
    Kda {
        q_proj: AnyLinear,
        k_proj: AnyLinear,
        v_proj: AnyLinear,
        q_conv: CudaBuf,
        k_conv: CudaBuf,
        v_conv: CudaBuf,
        f_a: AnyLinear,
        f_b: AnyLinear,
        g_a: AnyLinear,
        g_b: AnyLinear,
        b_proj: AnyLinear,
        a_log: CudaBuf,
        dt_bias: CudaBuf,
        o_norm: CudaBuf,
        o_proj: AnyLinear,
        q_state: CudaBuf,
        k_state: CudaBuf,
        v_state: CudaBuf,
        ssm_state: CudaBuf,
    },
    DsaNope {
        q_a: AnyLinear,
        q_a_norm: CudaBuf,
        q_b: AnyLinear,
        kv_a: AnyLinear,
        kv_a_norm: CudaBuf,
        kv_b: AnyLinear,
        o_proj: AnyLinear,
        k_cache: CudaBuf,
        v_cache: CudaBuf,
    },
}

enum Glm5Ffn {
    Dense {
        w_gate: AnyLinear,
        w_up: AnyLinear,
        w_down: AnyLinear,
    },
    Moe {
        gate_w: CudaBuf,
        gate_bias: CudaBuf,
        shared_gate: AnyLinear,
        shared_up: AnyLinear,
        shared_down: AnyLinear,
        exp_start: usize,
        n_local: usize,
        _exps: Vec<(Exl3Linear, Exl3Linear, Exl3Linear)>,
        d_w1_trel: CudaBuf,
        d_w1_suh: CudaBuf,
        d_w1_svh: CudaBuf,
        d_w3_trel: CudaBuf,
        d_w3_suh: CudaBuf,
        d_w3_svh: CudaBuf,
        d_w2_trel: CudaBuf,
        d_w2_suh: CudaBuf,
        d_w2_svh: CudaBuf,
    },
}

struct Glm5Layer {
    attn_norm: CudaBuf,
    ffn_norm: CudaBuf,
    attn: Glm5Attn,
    ffn: Glm5Ffn,
}

fn upload_ptrs(ptrs: &[*const c_void]) -> Result<CudaBuf> {
    let mut b = CudaBuf::new((ptrs.len() * 8).max(8)).map_err(CudaFail)?;
    let raw = unsafe { std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * 8) };
    b.copy_from(raw, None).map_err(CudaFail)?;
    Ok(b)
}

pub struct Glm5NextEngine {
    cfg: Glm5NextTextConfig,
    eos_ids: Vec<i32>,
    rank: usize,
    world: usize,
    max_ctx: usize,
    pos: usize,
    embed: CudaBuf,
    final_norm: CudaBuf,
    lm_head: AnyLinear,
    layers: Vec<Glm5Layer>,
    d_tok: CudaBuf,
    d_x: CudaBuf,
    d_norm: CudaBuf,
    d_xrot: CudaBuf,
    d_z: CudaBuf,
    d_q: CudaBuf,
    d_k: CudaBuf,
    d_v: CudaBuf,
    d_q_c: CudaBuf,
    d_k_c: CudaBuf,
    d_v_c: CudaBuf,
    d_fa: CudaBuf,
    d_f: CudaBuf,
    d_ga: CudaBuf,
    d_g: CudaBuf,
    d_b: CudaBuf,
    d_kda_tmp: CudaBuf,
    d_attn_out: CudaBuf,
    d_branch: CudaBuf,
    d_gate_raw: CudaBuf,
    d_topk_ids: CudaBuf,
    d_topk_w: CudaBuf,
    d_moe_g: CudaBuf,
    d_moe_a: CudaBuf,
    d_moe_o: CudaBuf,
    d_sh_g: CudaBuf,
    d_sh_u: CudaBuf,
    d_sh_o: CudaBuf,
    d_logits: CudaBuf,
    h_ar: Vec<u16>,
    wht_scale: f32,
}

impl Glm5NextEngine {
    pub fn load(model_dir: &Path, max_ctx: usize, comm: &mut Tp2Comm, max_layers: Option<usize>) -> Result<Self> {
        let rank = comm.rank;
        let world = comm.world_size();
        comm.set_nodelay(false);
        let root: Glm5NextRootConfig = if world > 1 && rank != 0 {
            let bytes = comm.recv_bytes()?;
            serde_json::from_slice(&bytes)?
        } else {
            let text = std::fs::read_to_string(model_dir.join("config.json"))?;
            if world > 1 {
                comm.send_bytes(text.as_bytes())?;
            }
            serde_json::from_str(&text)?
        };
        let tc = root.text_config.clone();
        let mut eos_ids = Vec::new();
        if let Some(ev) = root.eos_token_id {
            if let Some(id) = ev.as_i64() {
                eos_ids.push(id as i32);
            } else if let Some(arr) = ev.as_array() {
                for x in arr {
                    if let Some(id) = x.as_i64() {
                        eos_ids.push(id as i32);
                    }
                }
            }
        }
        let mut idx_opt = if world > 1 && rank != 0 {
            None
        } else {
            Some(SafetensorsIndex::open(model_dir)?)
        };
        let base = if rank == 0 {
            let has_lm = idx_opt.as_ref().map(|i| i.contains("model.language_model.embed_tokens.weight")).unwrap_or(false);
            if world > 1 {
                let mut f = if has_lm { 1u32 } else { 0u32 };
                comm.broadcast_u32(&mut f)?;
            }
            if has_lm { "model.language_model" } else { "model" }
        } else {
            let mut f = 0u32;
            comm.broadcast_u32(&mut f)?;
            if f != 0 { "model.language_model" } else { "model" }
        };
        let embed = load_raw_buf_replicated(idx_opt.as_mut(), &format!("{base}.embed_tokens.weight"), comm)?;
        let final_norm = load_raw_buf_replicated(idx_opt.as_mut(), &format!("{base}.norm.weight"), comm)?;
        let lm_head = load_any_linear(idx_opt.as_mut(), "lm_head", comm)?;

        let n_layers = max_layers.unwrap_or(tc.num_hidden_layers).min(tc.num_hidden_layers);
        let kda_h = tc.linear_num_heads.max(64);
        let kda_d = tc.linear_head_dim.max(128);
        let kda_dim = kda_h * kda_d;
        let conv_hist = tc.short_conv_kernel_size.saturating_sub(1).max(3);
        let dsa_h = tc.num_attention_heads;
        let dsa_d = tc.qk_nope_head_dim.max(256);

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let lp = format!("{base}.layers.{l}");
            let attn_norm = load_raw_buf_replicated(idx_opt.as_mut(), &format!("{lp}.input_layernorm.weight"), comm)?;
            let ffn_norm = load_raw_buf_replicated(idx_opt.as_mut(), &format!("{lp}.post_attention_layernorm.weight"), comm)?;
            let is_linear = tc.layer_types.get(l).map(|s| s.contains("linear")).unwrap_or((l + 1) % 4 != 0);
            let attn = if is_linear {
                let ap = format!("{lp}.self_attn");
                Glm5Attn::Kda {
                    q_proj: load_any_linear(idx_opt.as_mut(), &format!("{ap}.q_proj"), comm)?,
                    k_proj: load_any_linear(idx_opt.as_mut(), &format!("{ap}.k_proj"), comm)?,
                    v_proj: load_any_linear(idx_opt.as_mut(), &format!("{ap}.v_proj"), comm)?,
                    q_conv: load_raw_buf_replicated(idx_opt.as_mut(), &format!("{ap}.q_conv1d.weight"), comm)?,
                    k_conv: load_raw_buf_replicated(idx_opt.as_mut(), &format!("{ap}.k_conv1d.weight"), comm)?,
                    v_conv: load_raw_buf_replicated(idx_opt.as_mut(), &format!("{ap}.v_conv1d.weight"), comm)?,
                    f_a: load_any_linear(idx_opt.as_mut(), &format!("{ap}.f_a_proj"), comm)?,
                    f_b: load_any_linear(idx_opt.as_mut(), &format!("{ap}.f_b_proj"), comm)?,
                    g_a: load_any_linear(idx_opt.as_mut(), &format!("{ap}.g_a_proj"), comm)?,
                    g_b: load_any_linear(idx_opt.as_mut(), &format!("{ap}.g_b_proj"), comm)?,
                    b_proj: load_any_linear(idx_opt.as_mut(), &format!("{ap}.b_proj"), comm)?,
                    a_log: load_raw_buf_replicated(idx_opt.as_mut(), &format!("{ap}.A_log"), comm)?,
                    dt_bias: load_raw_buf_replicated(idx_opt.as_mut(), &format!("{ap}.dt_bias"), comm)?,
                    o_norm: load_raw_buf_replicated(idx_opt.as_mut(), &format!("{ap}.o_norm.weight"), comm)?,
                    o_proj: load_any_linear(idx_opt.as_mut(), &format!("{ap}.o_proj"), comm)?,
                    q_state: CudaBuf::new(conv_hist * kda_dim * 4).map_err(CudaFail)?,
                    k_state: CudaBuf::new(conv_hist * kda_dim * 4).map_err(CudaFail)?,
                    v_state: CudaBuf::new(conv_hist * kda_dim * 4).map_err(CudaFail)?,
                    ssm_state: CudaBuf::new(kda_h * kda_d * kda_d * 4).map_err(CudaFail)?,
                }
            } else {
                let ap = format!("{lp}.self_attn");
                Glm5Attn::DsaNope {
                    q_a: load_any_linear(idx_opt.as_mut(), &format!("{ap}.q_a_proj"), comm)?,
                    q_a_norm: load_raw_buf_replicated(idx_opt.as_mut(), &format!("{ap}.q_a_layernorm.weight"), comm)?,
                    q_b: load_any_linear(idx_opt.as_mut(), &format!("{ap}.q_b_proj"), comm)?,
                    kv_a: load_any_linear(idx_opt.as_mut(), &format!("{ap}.kv_a_proj_with_mqa"), comm)?,
                    kv_a_norm: load_raw_buf_replicated(idx_opt.as_mut(), &format!("{ap}.kv_a_layernorm.weight"), comm)?,
                    kv_b: load_any_linear(idx_opt.as_mut(), &format!("{ap}.kv_b_proj"), comm)?,
                    o_proj: load_any_linear(idx_opt.as_mut(), &format!("{ap}.o_proj"), comm)?,
                    k_cache: CudaBuf::new(max_ctx * dsa_h * dsa_d * 2).map_err(CudaFail)?,
                    v_cache: CudaBuf::new(max_ctx * dsa_h * dsa_d * 2).map_err(CudaFail)?,
                }
            };
            let ffn = if l < tc.first_k_dense_replace || tc.n_routed_experts == 0 {
                let mp = format!("{lp}.mlp");
                Glm5Ffn::Dense {
                    w_gate: load_any_linear(idx_opt.as_mut(), &format!("{mp}.gate_proj"), comm)?,
                    w_up: load_any_linear(idx_opt.as_mut(), &format!("{mp}.up_proj"), comm)?,
                    w_down: load_any_linear(idx_opt.as_mut(), &format!("{mp}.down_proj"), comm)?,
                }
            } else {
                let mp = format!("{lp}.mlp");
                let gate_w = load_raw_buf_replicated(idx_opt.as_mut(), &format!("{mp}.gate.weight"), comm)?;
                let gate_bias = load_raw_buf_replicated(idx_opt.as_mut(), &format!("{mp}.gate.e_score_correction_bias"), comm)?;
                let shared_gate = load_any_linear(idx_opt.as_mut(), &format!("{mp}.shared_experts.gate_proj"), comm)?;
                let shared_up = load_any_linear(idx_opt.as_mut(), &format!("{mp}.shared_experts.up_proj"), comm)?;
                let shared_down = load_any_linear(idx_opt.as_mut(), &format!("{mp}.shared_experts.down_proj"), comm)?;
                let n_local = tc.n_routed_experts / world;
                let exp_start = rank * n_local;
                let mut exps = Vec::with_capacity(n_local);
                let mut w1t = Vec::with_capacity(n_local);
                let mut w1u = Vec::with_capacity(n_local);
                let mut w1v = Vec::with_capacity(n_local);
                let mut w3t = Vec::with_capacity(n_local);
                let mut w3u = Vec::with_capacity(n_local);
                let mut w3v = Vec::with_capacity(n_local);
                let mut w2t = Vec::with_capacity(n_local);
                let mut w2u = Vec::with_capacity(n_local);
                let mut w2v = Vec::with_capacity(n_local);
                for le in 0..n_local {
                    let e0 = le;
                    let e1 = n_local + le;
                    let g = Exl3Linear::load_rank_only(
                        idx_opt.as_mut(),
                        &format!("{mp}.experts.{e0}.gate_proj"),
                        &format!("{mp}.experts.{e1}.gate_proj"),
                        comm,
                    )?;
                    let u = Exl3Linear::load_rank_only(
                        idx_opt.as_mut(),
                        &format!("{mp}.experts.{e0}.up_proj"),
                        &format!("{mp}.experts.{e1}.up_proj"),
                        comm,
                    )?;
                    let d = Exl3Linear::load_rank_only(
                        idx_opt.as_mut(),
                        &format!("{mp}.experts.{e0}.down_proj"),
                        &format!("{mp}.experts.{e1}.down_proj"),
                        comm,
                    )?;
                    w1t.push(g.trellis.ptr as *const c_void);
                    w1u.push(g.suh.ptr as *const c_void);
                    w1v.push(g.svh.ptr as *const c_void);
                    w3t.push(u.trellis.ptr as *const c_void);
                    w3u.push(u.suh.ptr as *const c_void);
                    w3v.push(u.svh.ptr as *const c_void);
                    w2t.push(d.trellis.ptr as *const c_void);
                    w2u.push(d.suh.ptr as *const c_void);
                    w2v.push(d.svh.ptr as *const c_void);
                    exps.push((g, u, d));
                }
                Glm5Ffn::Moe {
                    gate_w,
                    gate_bias,
                    shared_gate,
                    shared_up,
                    shared_down,
                    exp_start,
                    n_local,
                    _exps: exps,
                    d_w1_trel: upload_ptrs(&w1t)?,
                    d_w1_suh: upload_ptrs(&w1u)?,
                    d_w1_svh: upload_ptrs(&w1v)?,
                    d_w3_trel: upload_ptrs(&w3t)?,
                    d_w3_suh: upload_ptrs(&w3u)?,
                    d_w3_svh: upload_ptrs(&w3v)?,
                    d_w2_trel: upload_ptrs(&w2t)?,
                    d_w2_suh: upload_ptrs(&w2u)?,
                    d_w2_svh: upload_ptrs(&w2v)?,
                }
            };
            layers.push(Glm5Layer { attn_norm, ffn_norm, attn, ffn });
            if rank == 0 && (l == 0 || (l + 1) % 5 == 0 || l + 1 == n_layers) {
                println!("[glm5-next] loaded layer {}/{n_layers} (world={world})", l + 1);
                let _ = std::io::stdout().flush();
            }
        }
        comm.set_nodelay(true);
        let d = tc.hidden_size;
        let max_b = 64usize;
        let max_inter = tc.intermediate_size.max(tc.moe_intermediate_size).max(dsa_h * dsa_d * 2).max(kda_dim);
        let topk = tc.num_experts_per_tok.max(1);
        Ok(Self {
            cfg: tc.clone(),
            eos_ids,
            rank,
            world,
            max_ctx,
            pos: 0,
            embed,
            final_norm,
            lm_head,
            layers,
            d_tok: CudaBuf::new(max_b * 4).map_err(CudaFail)?,
            d_x: CudaBuf::new(max_b * d * 2).map_err(CudaFail)?,
            d_norm: CudaBuf::new(max_b * d * 2).map_err(CudaFail)?,
            d_xrot: CudaBuf::new(max_b * max_inter * 2).map_err(CudaFail)?,
            d_z: CudaBuf::new(1048576 * 4).map_err(CudaFail)?,
            d_q: CudaBuf::new(max_b * max_inter * 2).map_err(CudaFail)?,
            d_k: CudaBuf::new(max_b * max_inter * 2).map_err(CudaFail)?,
            d_v: CudaBuf::new(max_b * max_inter * 2).map_err(CudaFail)?,
            d_q_c: CudaBuf::new(max_b * kda_dim * 2).map_err(CudaFail)?,
            d_k_c: CudaBuf::new(max_b * kda_dim * 2).map_err(CudaFail)?,
            d_v_c: CudaBuf::new(max_b * kda_dim * 2).map_err(CudaFail)?,
            d_fa: CudaBuf::new(max_b * 2048 * 2).map_err(CudaFail)?,
            d_f: CudaBuf::new(max_b * kda_dim * 2).map_err(CudaFail)?,
            d_ga: CudaBuf::new(max_b * 2048 * 2).map_err(CudaFail)?,
            d_g: CudaBuf::new(max_b * kda_dim * 2).map_err(CudaFail)?,
            d_b: CudaBuf::new(max_b * kda_h * 2).map_err(CudaFail)?,
            d_kda_tmp: CudaBuf::new(max_b * kda_dim * 4).map_err(CudaFail)?,
            d_attn_out: CudaBuf::new(max_b * max_inter * 2).map_err(CudaFail)?,
            d_branch: CudaBuf::new(max_b * d * 2).map_err(CudaFail)?,
            d_gate_raw: CudaBuf::new(max_b * tc.n_routed_experts.max(1) * 4).map_err(CudaFail)?,
            d_topk_ids: CudaBuf::new(max_b * topk * 4).map_err(CudaFail)?,
            d_topk_w: CudaBuf::new(max_b * topk * 4).map_err(CudaFail)?,
            d_moe_g: CudaBuf::new(max_b * topk * tc.moe_intermediate_size.max(64) * 2).map_err(CudaFail)?,
            d_moe_a: CudaBuf::new(max_b * topk * tc.moe_intermediate_size.max(64) * 2).map_err(CudaFail)?,
            d_moe_o: CudaBuf::new(max_b * topk * d * 2).map_err(CudaFail)?,
            d_sh_g: CudaBuf::new(max_b * max_inter * 2).map_err(CudaFail)?,
            d_sh_u: CudaBuf::new(max_b * max_inter * 2).map_err(CudaFail)?,
            d_sh_o: CudaBuf::new(max_b * d * 2).map_err(CudaFail)?,
            d_logits: CudaBuf::new(tc.vocab_size * 2).map_err(CudaFail)?,
            h_ar: vec![0u16; max_b * d],
            wht_scale: 1.0f32 / 128.0f32.sqrt(),
        })
    }

    fn apply_linear(&self, lin: &AnyLinear, x: *const c_void, y: *mut c_void, m: i32, add_to_y: i32, s: CudaStream) {
        match lin {
            AnyLinear::F16(w) => unsafe {
                cuda_ops::rad_cuda_f16_gemm(x, w.buf.ptr, y, m, w.k as i32, w.n as i32, add_to_y, s);
            },
            AnyLinear::Exl3(w) => unsafe {
                cuda_ops::rad_cuda_wht128_pre_mul_f16(x, w.suh.ptr, self.d_xrot.ptr, m, w.k as i32, self.wht_scale, s);
                cuda_ops::rad_cuda_exl3_mma_f16(
                    self.d_xrot.ptr,
                    w.trellis.ptr,
                    w.svh.ptr,
                    self.d_z.ptr,
                    y,
                    m,
                    w.k as i32,
                    w.n as i32,
                    w.bits as i32,
                    self.wht_scale,
                    add_to_y,
                    s,
                );
            },
        }
    }

    fn allreduce_branch(&mut self, m: usize, comm: &mut Tp2Comm) -> Result<()> {
        if self.world <= 1 {
            return Ok(());
        }
        let elems = m * self.cfg.hidden_size;
        rad_cuda::sync_device().map_err(CudaFail)?;
        let raw_out = unsafe { std::slice::from_raw_parts_mut(self.h_ar.as_mut_ptr() as *mut u8, elems * 2) };
        self.d_branch.copy_to_host(raw_out).map_err(CudaFail)?;
        comm.all_reduce_sum_f16(&mut self.h_ar[..elems])?;
        let raw_in = unsafe { std::slice::from_raw_parts(self.h_ar.as_ptr() as *const u8, elems * 2) };
        self.d_branch.copy_from(raw_in, None).map_err(CudaFail)?;
        Ok(())
    }

    pub fn forward_tokens(&mut self, toks: &[i32], comm: &mut Tp2Comm) -> Result<i32> {
        let m = toks.len();
        let mi = m as i32;
        let d = self.cfg.hidden_size;
        let di = d as i32;
        let s: CudaStream = std::ptr::null_mut();
        let raw_t = unsafe { std::slice::from_raw_parts(toks.as_ptr() as *const u8, m * 4) };
        self.d_tok.copy_from(raw_t, Some(s)).map_err(CudaFail)?;
        unsafe {
            cuda_ops::rad_cuda_embed_bf16_to_f16(self.embed.ptr, self.d_tok.ptr as *const i32, self.d_x.ptr, mi, di, s);
        }
        let kda_h = self.cfg.linear_num_heads.max(64) as i32;
        let kda_d = self.cfg.linear_head_dim.max(128) as i32;
        let d_conv = self.cfg.short_conv_kernel_size.max(4) as i32;
        let dsa_h = self.cfg.num_attention_heads as i32;
        let dsa_d = self.cfg.qk_nope_head_dim.max(256) as i32;
        let topk = self.cfg.num_experts_per_tok as i32;

        for li in 0..self.layers.len() {
            unsafe {
                cuda_ops::rad_cuda_rms_norm_bf16w_f16(
                    self.d_x.ptr,
                    self.layers[li].attn_norm.ptr,
                    self.d_norm.ptr,
                    mi,
                    di,
                    self.cfg.rms_norm_eps,
                    s,
                );
            }
            match &self.layers[li].attn {
                Glm5Attn::Kda {
                    q_proj, k_proj, v_proj, q_conv, k_conv, v_conv,
                    f_a, f_b, g_a, g_b, b_proj, a_log, dt_bias, o_norm, o_proj,
                    q_state, k_state, v_state, ssm_state,
                } => {
                    self.apply_linear(q_proj, self.d_norm.ptr, self.d_q.ptr, mi, 0, s);
                    self.apply_linear(k_proj, self.d_norm.ptr, self.d_k.ptr, mi, 0, s);
                    self.apply_linear(v_proj, self.d_norm.ptr, self.d_v.ptr, mi, 0, s);
                    self.apply_linear(f_a, self.d_norm.ptr, self.d_fa.ptr, mi, 0, s);
                    self.apply_linear(f_b, self.d_fa.ptr, self.d_f.ptr, mi, 0, s);
                    self.apply_linear(g_a, self.d_norm.ptr, self.d_ga.ptr, mi, 0, s);
                    self.apply_linear(g_b, self.d_ga.ptr, self.d_g.ptr, mi, 0, s);
                    self.apply_linear(b_proj, self.d_norm.ptr, self.d_b.ptr, mi, 0, s);
                    unsafe {
                        cuda_ops::rad_cuda_kda_conv_silu_f16(self.d_q.ptr, q_conv.ptr, q_state.ptr, self.d_q_c.ptr, kda_h * kda_d, d_conv, mi, s);
                        cuda_ops::rad_cuda_kda_conv_silu_f16(self.d_k.ptr, k_conv.ptr, k_state.ptr, self.d_k_c.ptr, kda_h * kda_d, d_conv, mi, s);
                        cuda_ops::rad_cuda_kda_conv_silu_f16(self.d_v.ptr, v_conv.ptr, v_state.ptr, self.d_v_c.ptr, kda_h * kda_d, d_conv, mi, s);
                        cuda_ops::rad_cuda_kda_recur_norm_gate_f16(
                            self.d_q_c.ptr, self.d_k_c.ptr, self.d_v_c.ptr,
                            self.d_f.ptr, self.d_b.ptr, self.d_g.ptr,
                            a_log.ptr, dt_bias.ptr, o_norm.ptr,
                            ssm_state.ptr, self.d_kda_tmp.ptr, self.d_attn_out.ptr,
                            kda_h, kda_d, mi, self.cfg.gate_lower_bound, self.cfg.rms_norm_eps, s,
                        );
                    }
                    self.apply_linear(o_proj, self.d_attn_out.ptr, self.d_branch.ptr, mi, 0, s);
                }
                Glm5Attn::DsaNope {
                    q_a, q_a_norm, q_b, kv_a, kv_a_norm, kv_b, o_proj, k_cache, v_cache,
                } => {
                    self.apply_linear(q_a, self.d_norm.ptr, self.d_fa.ptr, mi, 0, s);
                    unsafe {
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_fa.ptr, q_a_norm.ptr, self.d_ga.ptr, mi, self.cfg.q_lora_rank as i32, self.cfg.rms_norm_eps, s);
                    }
                    self.apply_linear(q_b, self.d_ga.ptr, self.d_q.ptr, mi, 0, s);
                    self.apply_linear(kv_a, self.d_norm.ptr, self.d_fa.ptr, mi, 0, s);
                    unsafe {
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_fa.ptr, kv_a_norm.ptr, self.d_ga.ptr, mi, self.cfg.kv_lora_rank as i32, self.cfg.rms_norm_eps, s);
                    }
                    let kv_off = self.pos * (dsa_h as usize) * (dsa_d as usize) * 2;
                    let k_dst = unsafe { (k_cache.ptr as *mut u8).add(kv_off) as *mut c_void };
                    let v_dst = unsafe { (v_cache.ptr as *mut u8).add(kv_off) as *mut c_void };
                    self.apply_linear(kv_b, self.d_ga.ptr, k_dst, mi, 0, s);
                    self.apply_linear(kv_b, self.d_ga.ptr, v_dst, mi, 0, s);
                    unsafe {
                        cuda_ops::rad_cuda_mla_nope_attn_f16(
                            self.d_q.ptr,
                            k_cache.ptr,
                            v_cache.ptr,
                            self.d_attn_out.ptr,
                            dsa_h,
                            dsa_d,
                            (self.pos + m).min(self.max_ctx) as i32,
                            mi,
                            self.pos as i32,
                            s,
                        );
                    }
                    self.apply_linear(o_proj, self.d_attn_out.ptr, self.d_branch.ptr, mi, 0, s);
                }
            }
            unsafe {
                cuda_ops::rad_cuda_glm5_add_f16(self.d_x.ptr, self.d_branch.ptr, self.d_x.ptr, mi * di, s);
                cuda_ops::rad_cuda_rms_norm_bf16w_f16(
                    self.d_x.ptr,
                    self.layers[li].ffn_norm.ptr,
                    self.d_norm.ptr,
                    mi,
                    di,
                    self.cfg.rms_norm_eps,
                    s,
                );
            }
            let need_ar = match &self.layers[li].ffn {
                Glm5Ffn::Dense { w_gate, w_up, w_down } => {
                    self.apply_linear(w_gate, self.d_norm.ptr, self.d_sh_g.ptr, mi, 0, s);
                    self.apply_linear(w_up, self.d_norm.ptr, self.d_sh_u.ptr, mi, 0, s);
                    unsafe {
                        cuda_ops::rad_cuda_clamped_swiglu_f16(
                            self.d_sh_g.ptr,
                            self.d_sh_u.ptr,
                            self.d_sh_u.ptr,
                            mi * (self.cfg.intermediate_size as i32),
                            self.cfg.swiglu_limit,
                            s,
                        );
                    }
                    self.apply_linear(w_down, self.d_sh_u.ptr, self.d_branch.ptr, mi, 0, s);
                    false
                }
                Glm5Ffn::Moe {
                    gate_w, gate_bias, shared_gate, shared_up, shared_down,
                    exp_start, n_local, d_w1_trel, d_w1_suh, d_w1_svh,
                    d_w3_trel, d_w3_suh, d_w3_svh, d_w2_trel, d_w2_suh, d_w2_svh, ..
                } => {
                    unsafe {
                        cuda_ops::rad_cuda_moe_gate_route_f16(
                            self.d_norm.ptr,
                            gate_w.ptr,
                            gate_bias.ptr,
                            self.d_gate_raw.ptr as *mut f32,
                            self.d_topk_ids.ptr as *mut i32,
                            self.d_topk_w.ptr as *mut f32,
                            mi,
                            di,
                            self.cfg.n_routed_experts as i32,
                            topk,
                            self.cfg.routed_scaling_factor,
                            s,
                        );
                        let inter = self.cfg.moe_intermediate_size as i32;
                        cuda_ops::rad_cuda_exl3_moe_mma_f16(
                            self.d_norm.ptr,
                            d_w1_trel.ptr as *const *const c_void,
                            d_w1_suh.ptr as *const *const c_void,
                            d_w1_svh.ptr as *const *const c_void,
                            std::ptr::null(),
                            self.d_topk_ids.ptr as *const i32,
                            self.d_z.ptr,
                            std::ptr::null(),
                            self.d_moe_g.ptr,
                            self.d_moe_o.ptr,
                            topk, mi, di, inter, 4, self.wht_scale, self.cfg.swiglu_limit,
                            0, *exp_start as i32, *n_local as i32, 0, s,
                        );
                        cuda_ops::rad_cuda_exl3_moe_mma_f16(
                            self.d_norm.ptr,
                            d_w3_trel.ptr as *const *const c_void,
                            d_w3_suh.ptr as *const *const c_void,
                            d_w3_svh.ptr as *const *const c_void,
                            d_w2_suh.ptr as *const *const c_void,
                            self.d_topk_ids.ptr as *const i32,
                            self.d_z.ptr,
                            self.d_moe_g.ptr,
                            self.d_moe_a.ptr,
                            self.d_moe_o.ptr,
                            topk, mi, di, inter, 4, self.wht_scale, self.cfg.swiglu_limit,
                            0, *exp_start as i32, *n_local as i32, 1, s,
                        );
                        cuda_ops::rad_cuda_exl3_moe_mma_f16(
                            self.d_moe_a.ptr,
                            d_w2_trel.ptr as *const *const c_void,
                            std::ptr::null(),
                            d_w2_svh.ptr as *const *const c_void,
                            std::ptr::null(),
                            self.d_topk_ids.ptr as *const i32,
                            self.d_z.ptr,
                            std::ptr::null(),
                            self.d_moe_o.ptr,
                            self.d_xrot.ptr,
                            topk, mi, inter, di, 4, self.wht_scale, 0.0,
                            1, *exp_start as i32, *n_local as i32, 1, s,
                        );
                    }
                    if self.rank == 0 {
                        self.apply_linear(shared_gate, self.d_norm.ptr, self.d_sh_g.ptr, mi, 0, s);
                        self.apply_linear(shared_up, self.d_norm.ptr, self.d_sh_u.ptr, mi, 0, s);
                        unsafe {
                            cuda_ops::rad_cuda_clamped_swiglu_f16(
                                self.d_sh_g.ptr, self.d_sh_u.ptr, self.d_sh_u.ptr,
                                mi * (self.cfg.moe_intermediate_size as i32), self.cfg.swiglu_limit, s,
                            );
                        }
                        self.apply_linear(shared_down, self.d_sh_u.ptr, self.d_sh_o.ptr, mi, 0, s);
                    }
                    let sh_ptr = if self.rank == 0 { self.d_sh_o.ptr } else { std::ptr::null() };
                    unsafe {
                        cuda_ops::rad_cuda_moe_weighted_sum_f16(
                            self.d_moe_o.ptr,
                            self.d_topk_w.ptr as *const f32,
                            self.d_topk_ids.ptr as *const i32,
                            sh_ptr,
                            self.d_branch.ptr,
                            mi, topk, di, *exp_start as i32, *n_local as i32, s,
                        );
                    }
                    true
                }
            };
            if need_ar {
                self.allreduce_branch(m, comm)?;
            }
            unsafe {
                cuda_ops::rad_cuda_glm5_add_f16(self.d_x.ptr, self.d_branch.ptr, self.d_x.ptr, mi * di, s);
            }
        }
        self.pos += m;
        let last_ptr = unsafe { (self.d_x.ptr as *const u8).add((m - 1) * d * 2) as *const c_void };
        unsafe {
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(last_ptr, self.final_norm.ptr, self.d_norm.ptr, 1, di, self.cfg.rms_norm_eps, s);
        }
        self.apply_linear(&self.lm_head, self.d_norm.ptr, self.d_logits.ptr, 1, 0, s);
        rad_cuda::sync_device().map_err(CudaFail)?;
        let mut h_log = vec![0u16; self.cfg.vocab_size];
        let raw = unsafe { std::slice::from_raw_parts_mut(h_log.as_mut_ptr() as *mut u8, h_log.len() * 2) };
        self.d_logits.copy_to_host(raw).map_err(CudaFail)?;
        let mut best_i = 0i32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &bits) in h_log.iter().enumerate() {
            let v = f16_to_f32(bits);
            if v > best_v {
                best_v = v;
                best_i = i as i32;
            }
        }
        Ok(best_i)
    }

    pub fn is_eos(&self, tok: i32) -> bool {
        self.eos_ids.contains(&tok)
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

pub fn run_glm5_next_prompt(
    model_dir: &Path,
    prompt: &str,
    gen_tokens: usize,
    max_ctx: usize,
    max_layers: Option<usize>,
    comm: &mut Tp2Comm,
) -> Result<()> {
    let mut eng = Glm5NextEngine::load(model_dir, max_ctx, comm, max_layers)?;
    if comm.rank != 0 {
        let mut toks = Vec::new();
        loop {
            let mut cmd = 0u32;
            if comm.broadcast_u32(&mut cmd).is_err() || cmd == 99 {
                break;
            }
            comm.broadcast_i32_vec(&mut toks)?;
            let _ = eng.forward_tokens(&toks, comm)?;
        }
        return Ok(());
    }
    let tok = Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow!("tokenizer load failed: {e}"))?;
    let enc = tok.encode(prompt, true).map_err(|e| anyhow!("encode failed: {e}"))?;
    let ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
    let t_pp = Instant::now();
    let mut cmd = 1u32;
    if comm.world_size() > 1 {
        comm.broadcast_u32(&mut cmd)?;
        let mut v = ids.clone();
        comm.broadcast_i32_vec(&mut v)?;
    }
    let mut cur = eng.forward_tokens(&ids, comm)?;
    let pp_ms = t_pp.elapsed().as_secs_f64() * 1000.0;
    let mut out_ids = vec![cur];
    let t_gen = Instant::now();
    for _ in 1..gen_tokens {
        if eng.is_eos(cur) {
            break;
        }
        if comm.world_size() > 1 {
            comm.broadcast_u32(&mut cmd)?;
            let mut v = vec![cur];
            comm.broadcast_i32_vec(&mut v)?;
        }
        cur = eng.forward_tokens(&[cur], comm)?;
        out_ids.push(cur);
    }
    if comm.world_size() > 1 {
        let mut quit = 99u32;
        let _ = comm.broadcast_u32(&mut quit);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    let u_ids: Vec<u32> = out_ids.iter().map(|&x| x as u32).collect();
    let text = tok.decode(&u_ids, true).unwrap_or_default();
    println!(
        "[glm5-next] pp={} tok in {:.1} ms ({:.1} tok/s), gen={} tok ({:.1} tok/s)\n{}",
        ids.len(),
        pp_ms,
        ids.len() as f64 / (pp_ms / 1000.0).max(1e-6),
        out_ids.len(),
        out_ids.len() as f64 / gen_s.max(1e-6),
        text
    );
    Ok(())
}
