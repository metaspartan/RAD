use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::dequant::quantize_f32_rows_to_q;
use rad_core::weights::{
    dev_alloc, dev_copy_from, dev_copy_to_host, upload_bytes, upload_f32, GpuLinear, LinearFormat,
    WeightSource,
};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

pub const DIT_WINDOW_FRAMES: usize = 768;
pub const DIT_HOP_FRAMES: usize = 512;
pub const DIT_CONTEXT_FRAMES: usize = 256;
pub const DIT_DEFAULT_REDO: usize = 16;

fn gpu_linear_from_f32(vals: &[f32], bias: Option<&[f32]>, n_out: usize, n_in: usize, fmt: LinearFormat) -> Result<GpuLinear> {
    let (w, actual_fmt) = match fmt {
        LinearFormat::Q8_0 if (n_in & 31) == 0 => {
            let q = quantize_f32_rows_to_q(vals, false);
            (upload_bytes(&q)?, LinearFormat::Q8_0)
        }
        LinearFormat::Q4_0 if (n_in & 31) == 0 => {
            let q = quantize_f32_rows_to_q(vals, true);
            (upload_bytes(&q)?, LinearFormat::Q4_0)
        }
        _ => (upload_f32(vals)?, LinearFormat::F32),
    };
    let b = match bias {
        Some(bv) => Some(upload_f32(bv)?),
        None => None,
    };
    Ok(GpuLinear { w, bias: b, fmt: actual_fmt, n_out, n_in, lora: Vec::new() })
}

struct Qwen35GqaLayer {
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    o_proj: GpuLinear,
    q_norm: DevBuf,
    k_norm: DevBuf,
}

struct Qwen35GdnLayer {
    in_proj_qkv: GpuLinear,
    in_proj_z: GpuLinear,
    in_proj_a: GpuLinear,
    in_proj_b: GpuLinear,
    conv_w: DevBuf,
    ssm_a: DevBuf,
    ssm_dt: DevBuf,
    ssm_norm: DevBuf,
    out_proj: GpuLinear,
}

enum Qwen35Mixer {
    Gqa(Qwen35GqaLayer),
    Gdn(Qwen35GdnLayer),
}

struct RefinerBuf {
    d_key: DevBuf,
    d_value: DevBuf,
    n_keys: usize,
    scale: f32,
}

struct Qwen35Block {
    input_norm: DevBuf,
    post_norm: DevBuf,
    mixer: Qwen35Mixer,
    gate_proj: GpuLinear,
    up_proj: GpuLinear,
    down_proj: GpuLinear,
    refiner: Option<RefinerBuf>,
}

struct Qwen35TowerCfg {
    hidden_size: usize,
    intermediate_size: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gdn_k_heads: usize,
    gdn_v_heads: usize,
    gdn_head_dim: usize,
    gdn_conv_k: usize,
    rope_dim: usize,
    rope_theta: f32,
    rms_eps: f32,
}

fn load_qwen35_blocks(
    src: &WeightSource,
    prefix: &str,
    cfg: &Qwen35TowerCfg,
    lin_fmt: LinearFormat,
    load_refiner: bool,
) -> Result<Vec<Qwen35Block>> {
    let mut blocks = Vec::with_capacity(cfg.num_layers);
    for li in 0..cfg.num_layers {
        let lp = format!("{prefix}.layers.{li}");
        let input_norm = src.load_f32_dev(&format!("{lp}.input_layernorm.weight"))?;
        let post_norm = src.load_f32_dev(&format!("{lp}.post_attention_layernorm.weight"))?;
        let is_gdn = src.has_tensor(&format!("{lp}.linear_attn.in_proj_qkv.weight"));
        let mixer = if is_gdn {
            let ap = format!("{lp}.linear_attn");
            let a_log = src.load_f32(&format!("{ap}.A_log"))?;
            let neg_exp_a: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
            Qwen35Mixer::Gdn(Qwen35GdnLayer {
                in_proj_qkv: src.load_linear_gpu(&format!("{ap}.in_proj_qkv.weight"), None, lin_fmt)?,
                in_proj_z: src.load_linear_gpu(&format!("{ap}.in_proj_z.weight"), None, lin_fmt)?,
                in_proj_a: src.load_linear_gpu(&format!("{ap}.in_proj_a.weight"), None, LinearFormat::F32)?,
                in_proj_b: src.load_linear_gpu(&format!("{ap}.in_proj_b.weight"), None, LinearFormat::F32)?,
                conv_w: src.load_f32_dev(&format!("{ap}.conv1d.weight"))?,
                ssm_a: upload_f32(&neg_exp_a)?,
                ssm_dt: src.load_f32_dev(&format!("{ap}.dt_bias"))?,
                ssm_norm: src.load_f32_dev(&format!("{ap}.norm.weight"))?,
                out_proj: src.load_linear_gpu(&format!("{ap}.out_proj.weight"), None, lin_fmt)?,
            })
        } else {
            let ap = format!("{lp}.self_attn");
            Qwen35Mixer::Gqa(Qwen35GqaLayer {
                q_proj: src.load_linear_gpu(&format!("{ap}.q_proj.weight"), None, lin_fmt)?,
                k_proj: src.load_linear_gpu(&format!("{ap}.k_proj.weight"), None, lin_fmt)?,
                v_proj: src.load_linear_gpu(&format!("{ap}.v_proj.weight"), None, lin_fmt)?,
                o_proj: src.load_linear_gpu(&format!("{ap}.o_proj.weight"), None, lin_fmt)?,
                q_norm: src.load_f32_dev(&format!("{ap}.q_norm.weight"))?,
                k_norm: src.load_f32_dev(&format!("{ap}.k_norm.weight"))?,
            })
        };
        let gate_proj = src.load_linear_gpu(&format!("{lp}.mlp.gate_proj.weight"), None, lin_fmt)?;
        let up_proj = src.load_linear_gpu(&format!("{lp}.mlp.up_proj.weight"), None, lin_fmt)?;
        let down_proj = src.load_linear_gpu(&format!("{lp}.mlp.down_proj.weight"), None, lin_fmt)?;
        let refiner = if load_refiner && src.has_tensor(&format!("{lp}.refiner_key")) {
            let key = src.load_f32(&format!("{lp}.refiner_key"))?;
            let value = src.load_f32(&format!("{lp}.refiner_value"))?;
            let scale_v = src.load_f32(&format!("{lp}.refiner_scale"))?;
            let n_keys = key.len() / cfg.hidden_size.max(1);
            Some(RefinerBuf {
                d_key: upload_f32(&key)?,
                d_value: upload_f32(&value)?,
                n_keys,
                scale: scale_v.first().copied().unwrap_or(0.0),
            })
        } else {
            None
        };
        blocks.push(Qwen35Block { input_norm, post_norm, mixer, gate_proj, up_proj, down_proj, refiner });
    }
    Ok(blocks)
}

struct TowerScratch {
    d_x: DevBuf,
    d_norm: DevBuf,
    d_rev: DevBuf,
    d_xq: DevBuf,
    d_q_full: DevBuf,
    d_q: DevBuf,
    d_gate: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_ke: DevBuf,
    d_ve: DevBuf,
    d_kc: DevBuf,
    d_vc: DevBuf,
    d_attn_out: DevBuf,
    d_proj: DevBuf,
    d_qkv: DevBuf,
    d_qkv_conv: DevBuf,
    d_z: DevBuf,
    d_alpha: DevBuf,
    d_beta: DevBuf,
    d_conv_state: DevBuf,
    d_ssm_state: DevBuf,
    d_ff_gate: DevBuf,
    d_ff_up: DevBuf,
    d_ff_act: DevBuf,
    d_pos: DevBuf,
    d_zero_conv: DevBuf,
    d_zero_ssm: DevBuf,
    conv_bytes: usize,
    ssm_bytes: usize,
}

impl TowerScratch {
    fn new(stream: HipStream, cfg: &Qwen35TowerCfg, seq: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let conv_dim = cfg.gdn_k_heads * cfg.gdn_head_dim * 2 + cfg.gdn_v_heads * cfg.gdn_head_dim;
        let v_dim = cfg.gdn_v_heads * cfg.gdn_head_dim;
        let max_k = h.max(ff).max(q_dim).max(conv_dim).max(v_dim);
        let pos_vec: Vec<i32> = (0..seq as i32).collect();
        let mut d_pos = dev_alloc(seq * 4)?;
        let pos_raw = unsafe { std::slice::from_raw_parts(pos_vec.as_ptr() as *const u8, seq * 4) };
        dev_copy_from(&mut d_pos, pos_raw, Some(stream))?;
        let conv_bytes = (cfg.gdn_conv_k - 1) * conv_dim * 4;
        let ssm_bytes = cfg.gdn_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim * 4;
        let zc = vec![0u8; conv_bytes];
        let zs = vec![0u8; ssm_bytes];
        let mut d_zero_conv = dev_alloc(conv_bytes)?;
        let mut d_zero_ssm = dev_alloc(ssm_bytes)?;
        dev_copy_from(&mut d_zero_conv, &zc, Some(stream))?;
        dev_copy_from(&mut d_zero_ssm, &zs, Some(stream))?;
        Ok(Self {
            d_x: dev_alloc(seq * h * 4)?,
            d_norm: dev_alloc(seq * h * 4)?,
            d_rev: dev_alloc(seq * h * 4)?,
            d_xq: dev_alloc(seq * (max_k / 32).max(1) * 40)?,
            d_q_full: dev_alloc(seq * q_dim * 2 * 4)?,
            d_q: dev_alloc(seq * q_dim * 4)?,
            d_gate: dev_alloc(seq * q_dim * 4)?,
            d_k: dev_alloc(seq * kv_dim * 4)?,
            d_v: dev_alloc(seq * kv_dim * 4)?,
            d_ke: dev_alloc(seq * q_dim * 4)?,
            d_ve: dev_alloc(seq * q_dim * 4)?,
            d_kc: dev_alloc(seq * kv_dim * 2)?,
            d_vc: dev_alloc(seq * kv_dim * 2)?,
            d_attn_out: dev_alloc(seq * q_dim.max(v_dim) * 4)?,
            d_proj: dev_alloc(seq * h * 4)?,
            d_qkv: dev_alloc(seq * conv_dim * 4)?,
            d_qkv_conv: dev_alloc(seq * conv_dim * 4)?,
            d_z: dev_alloc(seq * v_dim * 4)?,
            d_alpha: dev_alloc(seq * cfg.gdn_v_heads * 4)?,
            d_beta: dev_alloc(seq * cfg.gdn_v_heads * 4)?,
            d_conv_state: dev_alloc(conv_bytes)?,
            d_ssm_state: dev_alloc(ssm_bytes)?,
            d_ff_gate: dev_alloc(seq * ff * 4)?,
            d_ff_up: dev_alloc(seq * ff * 4)?,
            d_ff_act: dev_alloc(seq * ff * 4)?,
            d_pos,
            d_zero_conv,
            d_zero_ssm,
            conv_bytes,
            ssm_bytes,
        })
    }
}

fn run_qwen35_tower(
    stream: HipStream,
    cfg: &Qwen35TowerCfg,
    blocks: &[Qwen35Block],
    final_norm: &DevBuf,
    input_host: &[f32],
    seq: usize,
    bidirectional: bool,
    audio_start: usize,
    audio_len: usize,
) -> Result<Vec<f32>> {
    let mut sc = TowerScratch::new(stream, cfg, seq)?;
    run_qwen35_tower_with_scratch(
        stream,
        cfg,
        blocks,
        final_norm,
        input_host,
        seq,
        bidirectional,
        audio_start,
        audio_len,
        &mut sc,
    )
}

fn run_qwen35_tower_with_scratch(
    stream: HipStream,
    cfg: &Qwen35TowerCfg,
    blocks: &[Qwen35Block],
    final_norm: &DevBuf,
    input_host: &[f32],
    seq: usize,
    bidirectional: bool,
    audio_start: usize,
    audio_len: usize,
    sc: &mut TowerScratch,
) -> Result<Vec<f32>> {
    let h = cfg.hidden_size;
    let in_raw = unsafe { std::slice::from_raw_parts(input_host.as_ptr() as *const u8, seq * h * 4) };
    dev_copy_from(&mut sc.d_x, in_raw, Some(stream))?;
    run_qwen35_tower_gpu(stream, cfg, blocks, final_norm, seq, bidirectional, audio_start, audio_len, sc)?;
    unsafe { rad_hip::hipStreamSynchronize(stream); }
    let mut out = vec![0.0f32; seq * h];
    let out_raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
    dev_copy_to_host(&sc.d_norm, out_raw)?;
    Ok(out)
}

fn run_qwen35_tower_gpu(
    stream: HipStream,
    cfg: &Qwen35TowerCfg,
    blocks: &[Qwen35Block],
    final_norm: &DevBuf,
    seq: usize,
    bidirectional: bool,
    audio_start: usize,
    audio_len: usize,
    sc: &mut TowerScratch,
) -> Result<()> {
    let h = cfg.hidden_size;
    let ff = cfg.intermediate_size;
    let q_dim = cfg.num_heads * cfg.head_dim;
    let conv_dim = cfg.gdn_k_heads * cfg.gdn_head_dim * 2 + cfg.gdn_v_heads * cfg.gdn_head_dim;

    let mut pending_res = false;
    for (li, blk) in blocks.iter().enumerate() {
        let reverse_gdn = matches!(&blk.mixer, Qwen35Mixer::Gdn(_)) && bidirectional && (li % 2 == 1);
        let delta_ptr = if pending_res { sc.d_proj.ptr as *const f32 } else { std::ptr::null() };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                stream,
                sc.d_x.ptr as *mut f32,
                delta_ptr,
                std::ptr::null(),
                blk.input_norm.ptr as *const f32,
                sc.d_norm.ptr as *mut f32,
                sc.d_xq.ptr,
                h as i32,
                seq as i32,
                cfg.rms_eps,
                1.0,
                if reverse_gdn { 0 } else { 1 },
            );
        }
        match &blk.mixer {
            Qwen35Mixer::Gqa(gqa) => {
                gqa.q_proj.matmul_prequant(stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_q_full.ptr as *mut f32, seq)?;
                gqa.k_proj.matmul_prequant(stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_k.ptr as *mut f32, seq)?;
                gqa.v_proj.matmul_prequant(stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_v.ptr as *mut f32, seq)?;
                unsafe {
                    ops_ext::rad_llm_q_gate_split(
                        stream,
                        sc.d_q_full.ptr as *const f32,
                        sc.d_q.ptr as *mut f32,
                        sc.d_gate.ptr as *mut f32,
                        cfg.num_heads as i32,
                        cfg.head_dim as i32,
                        seq as i32,
                    );
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        stream,
                        sc.d_q.ptr as *mut f32,
                        sc.d_k.ptr as *mut f32,
                        sc.d_v.ptr as *const f32,
                        gqa.q_norm.ptr as *const f32,
                        gqa.k_norm.ptr as *const f32,
                        sc.d_kc.ptr as *mut u16,
                        sc.d_vc.ptr as *mut u16,
                        sc.d_pos.ptr as *const i32,
                        sc.d_pos.ptr as *const i32,
                        seq as i32,
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        cfg.rope_dim as i32,
                        seq as i32,
                        cfg.rope_theta,
                        cfg.rms_eps,
                        1,
                        1.0,
                        1,
                    );
                }
                if bidirectional {
                    unsafe {
                        ops_ext::rad_ace_kv_repeat(
                            stream,
                            sc.d_k.ptr as *const f32,
                            sc.d_ke.ptr as *mut f32,
                            seq as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                        );
                        ops_ext::rad_ace_kv_repeat(
                            stream,
                            sc.d_v.ptr as *const f32,
                            sc.d_ve.ptr as *mut f32,
                            seq as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                        );
                        ops_ext::rad_flux_bidir_attn(
                            stream,
                            sc.d_q.ptr as *const f32,
                            sc.d_ke.ptr as *const f32,
                            sc.d_ve.ptr as *const f32,
                            sc.d_attn_out.ptr as *mut f32,
                            seq as i32,
                            cfg.num_heads as i32,
                            cfg.head_dim as i32,
                        );
                        ops_ext::rad_llm_elem_gate_mul(
                            stream,
                            sc.d_attn_out.ptr as *mut f32,
                            sc.d_gate.ptr as *const f32,
                            q_dim as i32,
                            seq as i32,
                        );
                    }
                    gqa.o_proj.matmul(stream, sc.d_attn_out.ptr as *const f32, sc.d_xq.ptr, sc.d_proj.ptr as *mut f32, seq)?;
                    if let Some(ref rf) = blk.refiner {
                        unsafe {
                            ops_ext::rad_ace_refiner_sdpa_add(
                                stream,
                                sc.d_proj.ptr as *mut f32,
                                sc.d_q.ptr as *const f32,
                                rf.d_key.ptr as *const f32,
                                rf.d_value.ptr as *const f32,
                                audio_start as i32,
                                audio_len as i32,
                                seq as i32,
                                q_dim as i32,
                                cfg.num_heads as i32,
                                cfg.head_dim as i32,
                                rf.n_keys as i32,
                                rf.scale,
                                0,
                            );
                        }
                    }
                } else {
                    unsafe {
                        ops_ext::rad_llm_gqa_prefill(
                            stream,
                            sc.d_q.ptr as *const f32,
                            sc.d_kc.ptr as *const u16,
                            sc.d_vc.ptr as *const u16,
                            std::ptr::null(),
                            sc.d_attn_out.ptr as *mut f32,
                            0,
                            seq as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            seq as i32,
                            0,
                            0.0,
                            0,
                        );
                        ops_ext::rad_llm_elem_gate_mul(
                            stream,
                            sc.d_attn_out.ptr as *mut f32,
                            sc.d_gate.ptr as *const f32,
                            q_dim as i32,
                            seq as i32,
                        );
                    }
                    gqa.o_proj.matmul(stream, sc.d_attn_out.ptr as *const f32, sc.d_xq.ptr, sc.d_proj.ptr as *mut f32, seq)?;
                }
            }
            Qwen35Mixer::Gdn(gdn) => {
                let reverse = reverse_gdn;
                let gdn_in_ptr = if reverse {
                    unsafe {
                        ops_ext::rad_ace_reverse_rows(
                            stream,
                            sc.d_norm.ptr as *const f32,
                            sc.d_rev.ptr as *mut f32,
                            seq as i32,
                            h as i32,
                        );
                        ops::rad_quantize_q8_1(stream, sc.d_rev.ptr as *const f32, sc.d_xq.ptr, h as i32, seq as i32);
                    }
                    sc.d_rev.ptr as *const f32
                } else {
                    sc.d_norm.ptr as *const f32
                };
                gdn.in_proj_qkv.matmul_prequant(stream, sc.d_xq.ptr, gdn_in_ptr, sc.d_qkv.ptr as *mut f32, seq)?;
                gdn.in_proj_z.matmul_prequant(stream, sc.d_xq.ptr, gdn_in_ptr, sc.d_z.ptr as *mut f32, seq)?;
                gdn.in_proj_a.matmul_prequant(stream, sc.d_xq.ptr, gdn_in_ptr, sc.d_alpha.ptr as *mut f32, seq)?;
                gdn.in_proj_b.matmul_prequant(stream, sc.d_xq.ptr, gdn_in_ptr, sc.d_beta.ptr as *mut f32, seq)?;
                unsafe {
                    rad_hip::hipMemcpyAsync(sc.d_conv_state.ptr, sc.d_zero_conv.ptr, sc.conv_bytes, 3, stream);
                    rad_hip::hipMemcpyAsync(sc.d_ssm_state.ptr, sc.d_zero_ssm.ptr, sc.ssm_bytes, 3, stream);
                }
                unsafe {
                    ops_ext::rad_llm_gdn_conv_silu(
                        stream,
                        sc.d_qkv.ptr as *const f32,
                        gdn.conv_w.ptr as *const f32,
                        sc.d_conv_state.ptr as *mut f32,
                        sc.d_qkv_conv.ptr as *mut f32,
                        conv_dim as i32,
                        cfg.gdn_conv_k as i32,
                        seq as i32,
                    );
                    ops_ext::rad_llm_gdn_recur_norm_gate(
                        stream,
                        sc.d_qkv_conv.ptr as *const f32,
                        sc.d_z.ptr as *const f32,
                        sc.d_alpha.ptr as *const f32,
                        sc.d_beta.ptr as *const f32,
                        gdn.ssm_a.ptr as *const f32,
                        gdn.ssm_dt.ptr as *const f32,
                        gdn.ssm_norm.ptr as *const f32,
                        sc.d_ssm_state.ptr as *mut f32,
                        sc.d_attn_out.ptr as *mut f32,
                        -(cfg.gdn_k_heads as i32),
                        cfg.gdn_v_heads as i32,
                        cfg.gdn_head_dim as i32,
                        seq as i32,
                        cfg.rms_eps,
                    );
                }
                if reverse {
                    gdn.out_proj.matmul(stream, sc.d_attn_out.ptr as *const f32, sc.d_xq.ptr, sc.d_rev.ptr as *mut f32, seq)?;
                    unsafe {
                        ops_ext::rad_ace_reverse_rows(
                            stream,
                            sc.d_rev.ptr as *const f32,
                            sc.d_proj.ptr as *mut f32,
                            seq as i32,
                            h as i32,
                        );
                    }
                } else {
                    gdn.out_proj.matmul(stream, sc.d_attn_out.ptr as *const f32, sc.d_xq.ptr, sc.d_proj.ptr as *mut f32, seq)?;
                }
                if let Some(ref rf) = blk.refiner {
                    unsafe {
                        ops_ext::rad_ace_refiner_sdpa_add(
                            stream,
                            sc.d_proj.ptr as *mut f32,
                            sc.d_qkv_conv.ptr as *const f32,
                            rf.d_key.ptr as *const f32,
                            rf.d_value.ptr as *const f32,
                            audio_start as i32,
                            audio_len as i32,
                            seq as i32,
                            conv_dim as i32,
                            cfg.gdn_k_heads as i32,
                            cfg.gdn_head_dim as i32,
                            rf.n_keys as i32,
                            rf.scale,
                            if reverse { 1 } else { 0 },
                        );
                    }
                }
            }
        }
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                stream,
                sc.d_x.ptr as *mut f32,
                sc.d_proj.ptr as *const f32,
                std::ptr::null(),
                blk.post_norm.ptr as *const f32,
                sc.d_norm.ptr as *mut f32,
                sc.d_xq.ptr,
                h as i32,
                seq as i32,
                cfg.rms_eps,
                1.0,
                1,
            );
        }
        blk.gate_proj.matmul_prequant(stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_ff_gate.ptr as *mut f32, seq)?;
        blk.up_proj.matmul_prequant(stream, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_ff_up.ptr as *mut f32, seq)?;
        unsafe {
            ops_ext::rad_llm_act_mul_q8(
                stream,
                sc.d_ff_gate.ptr as *const f32,
                sc.d_ff_up.ptr as *const f32,
                sc.d_ff_act.ptr as *mut f32,
                sc.d_xq.ptr,
                ff as i32,
                seq as i32,
                0,
                1,
            );
        }
        blk.down_proj.matmul_prequant(stream, sc.d_xq.ptr, sc.d_ff_act.ptr as *const f32, sc.d_proj.ptr as *mut f32, seq)?;
        pending_res = true;
    }

    let final_delta = if pending_res { sc.d_proj.ptr as *const f32 } else { std::ptr::null() };
    unsafe {
        ops_ext::rad_llm_post_res_rmsnorm_q8(
            stream,
            sc.d_x.ptr as *mut f32,
            final_delta,
            std::ptr::null(),
            final_norm.ptr as *const f32,
            sc.d_norm.ptr as *mut f32,
            std::ptr::null_mut(),
            h as i32,
            seq as i32,
            cfg.rms_eps,
            1.0,
            0,
        );
    }
    Ok(())
}

fn threefry_2x32_20(k0: u32, k1: u32, c0: u32, c1: u32) -> (u32, u32) {
    let ks0 = k0;
    let ks1 = k1;
    let ks2 = k0 ^ k1 ^ 0x1BD1_1BDA;
    let mut x0 = c0.wrapping_add(ks0);
    let mut x1 = c1.wrapping_add(ks1);
    let rots: [u32; 8] = [13, 15, 26, 6, 17, 29, 16, 24];
    for r in 0..20usize {
        x0 = x0.wrapping_add(x1);
        x1 = x1.rotate_left(rots[r & 7]) ^ x0;
        if (r & 3) == 3 {
            let inj = ((r + 1) / 4) as u32;
            let s0 = match inj % 3 { 0 => ks0, 1 => ks1, _ => ks2 };
            let s1 = match (inj + 1) % 3 { 0 => ks0, 1 => ks1, _ => ks2 };
            x0 = x0.wrapping_add(s0);
            x1 = x1.wrapping_add(s1).wrapping_add(inj);
        }
    }
    (x0, x1)
}

fn erfinv_f64(x: f64) -> f64 {
    let a = 0.147f64;
    let x_c = x.clamp(-0.999_999_94, 0.999_999_94);
    let sgn = if x_c < 0.0 { -1.0 } else { 1.0 };
    let ln1 = (1.0 - x_c * x_c).ln();
    let t = 2.0 / (std::f64::consts::PI * a) + 0.5 * ln1;
    let mut y = sgn * ((t * t - ln1 / a).sqrt() - t).sqrt();
    let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
    for _ in 0..2 {
        let err = erf_f64(y) - x_c;
        let deriv = two_over_sqrt_pi * (-y * y).exp();
        y -= err / deriv;
    }
    y
}

fn erf_f64(x: f64) -> f64 {
    let sgn = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sgn * (1.0 - poly * (-ax * ax).exp())
}

pub fn ace_seeded_noise(rows: usize, seed: u64) -> Vec<f32> {
    let n = rows * 128;
    let k0 = (seed & 0xFFFF_FFFF) as u32;
    let k1 = (seed >> 32) as u32;
    let half_n = (n + 1) / 2;
    let mut out = vec![0.0f32; n];
    let hi_bound = f32::from_bits(1.0f32.to_bits() - 1) as f64;
    for i in 0..half_n {
        let (u0, u1) = threefry_2x32_20(k0, k1, 0, i as u32);
        let f0 = ((u0 >> 8) as f64) * (1.0 / 16777216.0);
        let g0 = erfinv_f64(f0 * 2.0 - hi_bound) * std::f64::consts::SQRT_2;
        out[2 * i] = g0 as f32;
        if 2 * i + 1 < n {
            let f1 = ((u1 >> 8) as f64) * (1.0 / 16777216.0);
            let g1 = erfinv_f64(f1 * 2.0 - hi_bound) * std::f64::consts::SQRT_2;
            out[2 * i + 1] = g1 as f32;
        }
    }
    out
}

pub fn euler_times(steps: usize, shift: f32) -> Vec<f32> {
    let n = steps.max(1);
    (0..=n)
        .map(|i| {
            let u = 1.0f32 - (i as f32) / (n as f32);
            (shift * u) / (1.0 + (shift - 1.0) * u)
        })
        .collect()
}

pub fn adams_bashforth_weights(nodes: &[f64], start: f64, end: f64) -> Vec<f64> {
    let mid = 0.5 * (start + end);
    let half = 0.5 * (start - end);
    let pts = [mid - half / 3.0f64.sqrt(), mid + half / 3.0f64.sqrt()];
    let mut w = Vec::with_capacity(nodes.len());
    for i in 0..nodes.len() {
        let mut s = 0.0f64;
        for &x in &pts {
            let mut val = 1.0f64;
            for (j, &nj) in nodes.iter().enumerate() {
                if j != i {
                    val *= (x - nj) / (nodes[i] - nj);
                }
            }
            s += val;
        }
        w.push(0.5 * s);
    }
    w
}

pub fn timestep_sinusoid(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_max = 10000.0f64.ln();
    for k in 0..half {
        let freq = (-log_max * (k as f64) / (half as f64)).exp();
        let ang = (t as f64) * freq;
        out[k] = ang.cos() as f32;
        out[half + k] = ang.sin() as f32;
    }
    out
}

pub struct AceMusicDit {
    pub shift: f32,
    tokenizer: Tokenizer,
    txt_cfg: Qwen35TowerCfg,
    dit_cfg: Qwen35TowerCfg,
    prompt_embed: Vec<f32>,
    prompt_blocks: Vec<Qwen35Block>,
    prompt_norm: DevBuf,
    lyrics_embed: Vec<f32>,
    lyrics_blocks: Vec<Qwen35Block>,
    lyrics_norm: DevBuf,
    silence_latents: Vec<f32>,
    silence_rows: usize,
    target_proj: GpuLinear,
    src_proj: GpuLinear,
    proj_in_dyn: GpuLinear,
    proj_in_static: GpuLinear,
    proj_out: GpuLinear,
    prompt_proj: GpuLinear,
    lyric_proj: GpuLinear,
    flow_head: GpuLinear,
    t_mlp0: GpuLinear,
    t_mlp2: GpuLinear,
    mask_embed: Vec<f32>,
    time_embed: Vec<f32>,
    time_embed_rows: usize,
    music_tok_embed: Vec<f32>,
    music_tok_dim: usize,
    music_tok_proj: GpuLinear,
    null_token: Vec<f32>,
    dit_blocks: Vec<Qwen35Block>,
    dit_final_norm: DevBuf,
    stream: HipStream,
}

unsafe impl Send for AceMusicDit {}
unsafe impl Sync for AceMusicDit {}

impl AceMusicDit {
    pub fn load(dir: &Path, stream: HipStream) -> Result<Self> {
        let cfg_txt = std::fs::read_to_string(dir.join("config.json"))?;
        let cfg_json: serde_json::Value = serde_json::from_str(&cfg_txt)?;
        let shift = cfg_json
            .pointer("/sampler/shift")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;

        let tok_path = dir.join("tokenizer").join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("load dit tokenizer {}: {e}", tok_path.display()))?;

        let txt_cfg = Qwen35TowerCfg {
            hidden_size: cfg_json.pointer("/text_tower/hidden_size").and_then(|v| v.as_u64()).unwrap_or(1024) as usize,
            intermediate_size: cfg_json.pointer("/text_tower/intermediate_size").and_then(|v| v.as_u64()).unwrap_or(3584) as usize,
            num_layers: cfg_json.pointer("/text_tower/num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(24) as usize,
            num_heads: cfg_json.pointer("/text_tower/num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(8) as usize,
            num_kv_heads: cfg_json.pointer("/text_tower/num_key_value_heads").and_then(|v| v.as_u64()).unwrap_or(2) as usize,
            head_dim: cfg_json.pointer("/text_tower/head_dim").and_then(|v| v.as_u64()).unwrap_or(256) as usize,
            gdn_k_heads: cfg_json.pointer("/text_tower/linear_num_key_heads").and_then(|v| v.as_u64()).unwrap_or(16) as usize,
            gdn_v_heads: cfg_json.pointer("/text_tower/linear_num_value_heads").and_then(|v| v.as_u64()).unwrap_or(16) as usize,
            gdn_head_dim: cfg_json.pointer("/text_tower/linear_key_head_dim").and_then(|v| v.as_u64()).unwrap_or(128) as usize,
            gdn_conv_k: cfg_json.pointer("/text_tower/linear_conv_kernel_dim").and_then(|v| v.as_u64()).unwrap_or(4) as usize,
            rope_dim: 64,
            rope_theta: cfg_json.pointer("/text_tower/rope_parameters/rope_theta").and_then(|v| v.as_f64()).unwrap_or(10_000_000.0) as f32,
            rms_eps: cfg_json.pointer("/text_tower/rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
        };
        let dit_cfg = Qwen35TowerCfg {
            hidden_size: cfg_json.pointer("/tower/hidden_size").and_then(|v| v.as_u64()).unwrap_or(2048) as usize,
            intermediate_size: cfg_json.pointer("/tower/intermediate_size").and_then(|v| v.as_u64()).unwrap_or(6144) as usize,
            num_layers: cfg_json.pointer("/tower/num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(24) as usize,
            num_heads: cfg_json.pointer("/tower/num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(8) as usize,
            num_kv_heads: cfg_json.pointer("/tower/num_key_value_heads").and_then(|v| v.as_u64()).unwrap_or(2) as usize,
            head_dim: cfg_json.pointer("/tower/head_dim").and_then(|v| v.as_u64()).unwrap_or(256) as usize,
            gdn_k_heads: cfg_json.pointer("/tower/linear_num_key_heads").and_then(|v| v.as_u64()).unwrap_or(16) as usize,
            gdn_v_heads: cfg_json.pointer("/tower/linear_num_value_heads").and_then(|v| v.as_u64()).unwrap_or(16) as usize,
            gdn_head_dim: cfg_json.pointer("/tower/linear_key_head_dim").and_then(|v| v.as_u64()).unwrap_or(128) as usize,
            gdn_conv_k: cfg_json.pointer("/tower/linear_conv_kernel_dim").and_then(|v| v.as_u64()).unwrap_or(4) as usize,
            rope_dim: 64,
            rope_theta: cfg_json.pointer("/tower/rope_parameters/rope_theta").and_then(|v| v.as_f64()).unwrap_or(10_000_000.0) as f32,
            rms_eps: cfg_json.pointer("/tower/rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
        };

        let use_bf16 = std::env::var("RAD_ACE_BF16").map(|v| v == "1").unwrap_or(false);
        let force_q4 = std::env::var("RAD_ACE_Q4").map(|v| v == "1").unwrap_or(false)
            || std::env::var("RAD_ACE_Q8").map(|v| v == "0").unwrap_or(false);
        let lin_fmt = if use_bf16 {
            LinearFormat::Bf16
        } else if force_q4 {
            LinearFormat::Q4_0
        } else {
            LinearFormat::Q8_0
        };
        let src = WeightSource::open(&dir.join("weights.safetensors"))?;

        let prompt_embed = src.load_f32("prompt_encoder.embed_tokens.weight")?;
        let prompt_blocks = load_qwen35_blocks(&src, "prompt_encoder.transformer", &txt_cfg, lin_fmt, false)?;
        let prompt_norm = src.load_f32_dev("prompt_encoder.norm.weight")?;

        let lyrics_embed = src.load_f32("lyrics_encoder.embed_tokens.weight")?;
        let lyrics_blocks = load_qwen35_blocks(&src, "lyrics_encoder.transformer", &txt_cfg, lin_fmt, false)?;
        let lyrics_norm = src.load_f32_dev("lyrics_encoder.norm.weight")?;

        let sil_sh = src.tensor_shape("silence_latents")?;
        let silence_latents = src.load_f32("silence_latents")?;
        let silence_rows = if sil_sh.len() == 3 { sil_sh[1] } else { sil_sh[0] };

        let target_proj = src.load_linear_gpu("model.target_proj.weight", Some("model.target_proj.bias"), LinearFormat::F32)?;
        let src_proj = src.load_linear_gpu("model.src_proj.weight", Some("model.src_proj.bias"), LinearFormat::F32)?;

        let pi_w = src.load_f32("model.proj_in.weight")?;
        let pi_b = src.load_f32("model.proj_in.bias")?;
        let h = dit_cfg.hidden_size;
        let mut pi_dyn = vec![0.0f32; h * h];
        let mut pi_stat = vec![0.0f32; h * 3 * h];
        for r in 0..h {
            pi_dyn[r * h..(r + 1) * h].copy_from_slice(&pi_w[r * 4 * h..r * 4 * h + h]);
            pi_stat[r * 3 * h..(r + 1) * 3 * h].copy_from_slice(&pi_w[r * 4 * h + h..r * 4 * h + 4 * h]);
        }
        let proj_in_dyn = gpu_linear_from_f32(&pi_dyn, None, h, h, LinearFormat::F32)?;
        let proj_in_static = gpu_linear_from_f32(&pi_stat, Some(&pi_b), h, 3 * h, LinearFormat::F32)?;

        let po_w_raw = src.load_f32("model.proj_out.weight")?;
        let po_b = src.load_f32("model.proj_out.bias")?;
        let mut po_w_t = vec![0.0f32; h * h];
        for r in 0..h {
            for c in 0..h {
                po_w_t[r * h + c] = po_w_raw[c * h + r];
            }
        }
        let proj_out = gpu_linear_from_f32(&po_w_t, Some(&po_b), h, h, LinearFormat::F32)?;

        let prompt_proj = src.load_linear_gpu("model.prompt_proj.weight", Some("model.prompt_proj.bias"), LinearFormat::F32)?;
        let lyric_proj = src.load_linear_gpu("model.lyric_proj.weight", Some("model.lyric_proj.bias"), LinearFormat::F32)?;
        let flow_head = src.load_linear_gpu("model.flow_head.weight", Some("model.flow_head.bias"), LinearFormat::F32)?;
        let t_mlp0 = src.load_linear_gpu("model.t_embed.mlp.0.weight", Some("model.t_embed.mlp.0.bias"), LinearFormat::F32)?;
        let t_mlp2 = src.load_linear_gpu("model.t_embed.mlp.2.weight", Some("model.t_embed.mlp.2.bias"), LinearFormat::F32)?;

        let mask_embed = src.load_f32("model.embeddings.mask_embed.weight")?;
        let te_sh = src.tensor_shape("model.embeddings.time_embed.weight")?;
        let time_embed = src.load_f32("model.embeddings.time_embed.weight")?;
        let time_embed_rows = te_sh[0];
        let mte_sh = src.tensor_shape("model.embeddings.ace_music_token_embed.weight")?;
        let music_tok_embed = src.load_f32("model.embeddings.ace_music_token_embed.weight")?;
        let music_tok_dim = mte_sh[1];
        let music_tok_proj = src.load_linear_gpu("model.embeddings.ace_music_token_proj.weight", None, LinearFormat::F32)?;
        let null_token = src.load_f32("model.vocal_ref_encoder.null_token")?;

        let dit_blocks = load_qwen35_blocks(&src, "model.transformer", &dit_cfg, lin_fmt, true)?;
        let dit_final_norm = src.load_f32_dev("model.final_norm.weight")?;

        Ok(Self {
            shift,
            tokenizer,
            txt_cfg,
            dit_cfg,
            prompt_embed,
            prompt_blocks,
            prompt_norm,
            lyrics_embed,
            lyrics_blocks,
            lyrics_norm,
            silence_latents,
            silence_rows,
            target_proj,
            src_proj,
            proj_in_dyn,
            proj_in_static,
            proj_out,
            prompt_proj,
            lyric_proj,
            flow_head,
            t_mlp0,
            t_mlp2,
            mask_embed,
            time_embed,
            time_embed_rows,
            music_tok_embed,
            music_tok_dim,
            music_tok_proj,
            null_token,
            dit_blocks,
            dit_final_norm,
            stream,
        })
    }

    fn run_linear_host(&self, lin: &GpuLinear, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let mut d_in = dev_alloc(rows * lin.n_in * 4)?;
        let raw_in = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, rows * lin.n_in * 4) };
        dev_copy_from(&mut d_in, raw_in, Some(self.stream))?;
        let d_out = dev_alloc(rows * lin.n_out * 4)?;
        let d_xq = dev_alloc(rows * (lin.n_in / 32).max(1) * 40)?;
        lin.matmul(self.stream, d_in.ptr as *const f32, d_xq.ptr, d_out.ptr as *mut f32, rows)?;
        unsafe { rad_hip::hipStreamSynchronize(self.stream); }
        let mut out = vec![0.0f32; rows * lin.n_out];
        let raw_out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        dev_copy_to_host(&d_out, raw_out)?;
        Ok(out)
    }

    pub fn encode_conditions(&self, prompt_text: &str, lyrics_text: &str) -> Result<(Vec<f32>, usize, Vec<f32>, usize)> {
        let p_enc = self.tokenizer.encode(prompt_text, false).map_err(|e| anyhow!("dit prompt tok: {e}"))?;
        let mut p_ids: Vec<usize> = p_enc.get_ids().iter().map(|&x| x as usize).collect();
        if p_ids.len() > 512 { p_ids.truncate(512); }
        if p_ids.is_empty() { p_ids.push(0); }
        let ht = self.txt_cfg.hidden_size;
        let p_vocab = self.prompt_embed.len() / ht;
        let mut p_in = vec![0.0f32; p_ids.len() * ht];
        for (i, &id) in p_ids.iter().enumerate() {
            let cid = id.min(p_vocab - 1);
            p_in[i * ht..(i + 1) * ht].copy_from_slice(&self.prompt_embed[cid * ht..(cid + 1) * ht]);
        }
        let p_hidden = run_qwen35_tower(self.stream, &self.txt_cfg, &self.prompt_blocks, &self.prompt_norm, &p_in, p_ids.len(), false, 0, 0)?;
        let p_proj = self.run_linear_host(&self.prompt_proj, &p_hidden, p_ids.len())?;

        let l_enc = self.tokenizer.encode(lyrics_text, false).map_err(|e| anyhow!("dit lyrics tok: {e}"))?;
        let mut l_ids: Vec<usize> = l_enc.get_ids().iter().map(|&x| x as usize).collect();
        if l_ids.len() > 2048 { l_ids.truncate(2048); }
        if l_ids.is_empty() { l_ids.push(0); }
        let l_vocab = self.lyrics_embed.len() / ht;
        let mut l_in = vec![0.0f32; l_ids.len() * ht];
        for (i, &id) in l_ids.iter().enumerate() {
            let cid = id.min(l_vocab - 1);
            l_in[i * ht..(i + 1) * ht].copy_from_slice(&self.lyrics_embed[cid * ht..(cid + 1) * ht]);
        }
        let l_hidden = run_qwen35_tower(self.stream, &self.txt_cfg, &self.lyrics_blocks, &self.lyrics_norm, &l_in, l_ids.len(), false, 0, 0)?;
        let l_proj = self.run_linear_host(&self.lyric_proj, &l_hidden, l_ids.len())?;

        Ok((p_proj, p_ids.len(), l_proj, l_ids.len()))
    }

    fn embed_timestep(&self, t: f32) -> Result<Vec<f32>> {
        let sin_v = timestep_sinusoid(t, 256);
        let mut h1 = self.run_linear_host(&self.t_mlp0, &sin_v, 1)?;
        for v in &mut h1 {
            *v = *v / (1.0 + (-*v).exp());
        }
        self.run_linear_host(&self.t_mlp2, &h1, 1)
    }

    pub fn generate_window(
        &self,
        music_codes: &[usize],
        prompt_proj: &[f32],
        prompt_len: usize,
        lyric_proj: &[f32],
        lyric_len: usize,
        reference: &[f32],
        ref_frames: usize,
        redo: usize,
        steps: usize,
        seed: u64,
        full_context: bool,
    ) -> Result<Vec<f32>> {
        let frames = music_codes.len();
        let padded = frames + if full_context { frames % 2 } else { 0 };
        let h = self.dit_cfg.hidden_size;

        let mut source = vec![0.0f32; padded * 128];
        for i in 0..padded {
            let sr = i % self.silence_rows;
            source[i * 128..(i + 1) * 128].copy_from_slice(&self.silence_latents[sr * 128..(sr + 1) * 128]);
        }

        let mut codes_pad = Vec::with_capacity(padded);
        codes_pad.extend_from_slice(music_codes);
        while codes_pad.len() < padded {
            codes_pad.push(*music_codes.last().unwrap_or(&0));
        }

        let noise_rows = if full_context { frames } else { DIT_WINDOW_FRAMES.max(frames) };
        let noise_all = ace_seeded_noise(noise_rows, seed);
        let noise = &noise_all[..frames * 128];

        let mut initial = vec![0.0f32; padded * 128];
        initial[..frames * 128].copy_from_slice(noise);
        if padded > frames {
            initial[frames * 128..padded * 128].copy_from_slice(&source[frames * 128..padded * 128]);
        }

        let src_h = self.run_linear_host(&self.src_proj, &source, padded)?;
        let mut static_3h = vec![0.0f32; padded * 3 * h];
        for i in 0..padded {
            let dst = &mut static_3h[i * 3 * h..(i + 1) * 3 * h];
            dst[..h].copy_from_slice(&src_h[i * h..(i + 1) * h]);
            let m_idx = if i < frames { 1 } else { 0 };
            dst[h..2 * h].copy_from_slice(&self.mask_embed[m_idx * h..(m_idx + 1) * h]);
            let mark = if i % 5 == 0 { (i / 5 + 1).min(self.time_embed_rows - 1) } else { 0 };
            dst[2 * h..3 * h].copy_from_slice(&self.time_embed[mark * h..(mark + 1) * h]);
        }
        let mut static_audio = self.run_linear_host(&self.proj_in_static, &static_3h, padded)?;
        drop(static_3h);

        let max_code = self.music_tok_embed.len() / self.music_tok_dim;
        let mut tok_raw = vec![0.0f32; padded * self.music_tok_dim];
        for (i, &c) in codes_pad.iter().enumerate() {
            let cc = c.min(max_code - 1);
            tok_raw[i * self.music_tok_dim..(i + 1) * self.music_tok_dim]
                .copy_from_slice(&self.music_tok_embed[cc * self.music_tok_dim..(cc + 1) * self.music_tok_dim]);
        }
        let tok_h = self.run_linear_host(&self.music_tok_proj, &tok_raw, padded)?;
        for i in 0..static_audio.len() {
            static_audio[i] += tok_h[i];
        }

        let audio_start = prompt_len + lyric_len + 2;
        let total_seq = audio_start + padded;
        let mut prefix_packed = Vec::with_capacity(audio_start * h);
        prefix_packed.extend_from_slice(prompt_proj);
        prefix_packed.extend_from_slice(lyric_proj);
        prefix_packed.extend_from_slice(&self.null_token[..h]);
        prefix_packed.resize(audio_start * h, 0.0);

        let locked = ref_frames.saturating_sub(redo);
        let mut dit_scratch = TowerScratch::new(self.stream, &self.dit_cfg, total_seq)?;
        let d_prefix = upload_f32(&prefix_packed[..(audio_start - 1) * h])?;
        let d_static_audio = upload_f32(&static_audio)?;
        let mut d_val = dev_alloc(padded * 128 * 4)?;
        let d_tgt = dev_alloc(padded * h * 4)?;
        let mut d_t_h = dev_alloc(h * 4)?;
        let d_depatched = dev_alloc(padded * h * 4)?;
        let d_vel = dev_alloc(padded * 128 * 4)?;
        let mut predict = |x0: &[f32], eps: &[f32], raw_t: f32| -> Result<Vec<f32>> {
            let omt = 1.0 - raw_t;
            let mut val = vec![0.0f32; padded * 128];
            for i in 0..padded {
                if i < frames {
                    if i < locked {
                        for d in 0..128 {
                            let idx = i * 128 + d;
                            val[idx] = omt * reference[idx] + raw_t * noise[idx];
                        }
                    } else {
                        for d in 0..128 {
                            let idx = i * 128 + d;
                            val[idx] = omt * x0[idx] + raw_t * eps[idx];
                        }
                    }
                } else {
                    val[i * 128..(i + 1) * 128].copy_from_slice(&source[i * 128..(i + 1) * 128]);
                }
            }
            let t_h = self.embed_timestep(raw_t)?;
            let val_raw = unsafe { std::slice::from_raw_parts(val.as_ptr() as *const u8, padded * 128 * 4) };
            dev_copy_from(&mut d_val, val_raw, Some(self.stream))?;
            let th_raw = unsafe { std::slice::from_raw_parts(t_h.as_ptr() as *const u8, h * 4) };
            dev_copy_from(&mut d_t_h, th_raw, Some(self.stream))?;

            self.target_proj.matmul(self.stream, d_val.ptr as *const f32, dit_scratch.d_xq.ptr, d_tgt.ptr as *mut f32, padded)?;
            let audio_dst = unsafe { (dit_scratch.d_x.ptr as *mut f32).add(audio_start * h) };
            self.proj_in_dyn.matmul(self.stream, d_tgt.ptr as *const f32, dit_scratch.d_xq.ptr, audio_dst, padded)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(self.stream, audio_dst, d_static_audio.ptr as *const f32, h as i32, padded as i32);
                rad_hip::hipMemcpyAsync(dit_scratch.d_x.ptr, d_prefix.ptr, (audio_start - 1) * h * 4, 3, self.stream);
                let t_dst = (dit_scratch.d_x.ptr as *mut f32).add((audio_start - 1) * h) as *mut std::ffi::c_void;
                rad_hip::hipMemcpyAsync(t_dst, d_t_h.ptr, h * 4, 3, self.stream);
            }

            run_qwen35_tower_gpu(
                self.stream,
                &self.dit_cfg,
                &self.dit_blocks,
                &self.dit_final_norm,
                total_seq,
                true,
                audio_start,
                padded,
                &mut dit_scratch,
            )?;
            let audio_out_ptr = unsafe { (dit_scratch.d_norm.ptr as *const f32).add(audio_start * h) };
            self.proj_out.matmul(self.stream, audio_out_ptr, dit_scratch.d_xq.ptr, d_depatched.ptr as *mut f32, padded)?;
            self.flow_head.matmul(self.stream, d_depatched.ptr as *const f32, dit_scratch.d_xq.ptr, d_vel.ptr as *mut f32, padded)?;
            unsafe { rad_hip::hipStreamSynchronize(self.stream); }
            let mut vel = vec![0.0f32; padded * 128];
            let v_raw = unsafe { std::slice::from_raw_parts_mut(vel.as_mut_ptr() as *mut u8, padded * 128 * 4) };
            dev_copy_to_host(&d_vel, v_raw)?;
            Ok(vel)
        };

        let n_intervals = steps.max(2);
        let times = euler_times(n_intervals, self.shift);
        let n_el = padded * 128;
        let mut x0 = vec![0.0f32; n_el];
        let mut eps = initial;
        let mut history: Vec<(f64, Vec<f32>)> = Vec::with_capacity(3);

        for idx in 0..n_intervals {
            let t = times[idx];
            let t_next = times[idx + 1];
            let dt = t - t_next;
            let mut state = vec![0.0f32; n_el];
            let omt = 1.0 - t;
            for i in 0..n_el {
                state[i] = omt * x0[i] + t * eps[i];
            }
            let vel = predict(&x0, &eps, t)?;
            history.insert(0, (t as f64, vel));
            if history.len() > 3 {
                history.truncate(3);
            }
            let inc = if idx == 0 {
                let mut hx0 = vec![0.0f32; n_el];
                let mut heps = vec![0.0f32; n_el];
                for i in 0..n_el {
                    hx0[i] = state[i] - t * history[0].1[i];
                    heps[i] = state[i] + (1.0 - t) * history[0].1[i];
                }
                predict(&hx0, &heps, t - 0.5 * dt)?
            } else {
                let nodes: Vec<f64> = history.iter().map(|(tn, _)| *tn).collect();
                let weights = adams_bashforth_weights(&nodes, t as f64, t_next as f64);
                let mut acc = vec![0.0f32; n_el];
                for (w, (_, hv)) in weights.iter().zip(history.iter()) {
                    let wf = *w as f32;
                    for i in 0..n_el {
                        acc[i] += wf * hv[i];
                    }
                }
                acc
            };
            for i in 0..n_el {
                x0[i] = state[i] - t * inc[i];
                eps[i] = state[i] + (1.0 - t) * inc[i];
            }
        }

        let mut res = x0[..frames * 128].to_vec();
        if locked > 0 {
            res[..locked * 128].copy_from_slice(&reference[..locked * 128]);
        }
        if redo > 0 && ref_frames >= locked + redo {
            for r in 0..redo {
                let alpha = if redo > 1 { (r as f32) / ((redo - 1) as f32) } else { 1.0 };
                let row = (locked + r) * 128;
                for d in 0..128 {
                    let rf_v = reference[row + d];
                    let nw_v = res[row + d];
                    res[row + d] = rf_v + alpha * (nw_v - rf_v);
                }
            }
        }
        Ok(res)
    }

    pub fn generate_latents(
        &self,
        music_codes: &[usize],
        prompt_text: &str,
        lyrics_text: &str,
        steps: usize,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        let (p_proj, p_len, l_proj, l_len) = self.encode_conditions(prompt_text, lyrics_text)?;
        let t_enc = t0.elapsed().as_secs_f64();
        let t_ode0 = Instant::now();
        let total = music_codes.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let whole_song = std::env::var("RAD_ACE_WHOLE_SONG")
            .map(|v| v == "1")
            .unwrap_or(total <= 2048);
        if whole_song {
            let out = self.generate_window(
                music_codes,
                &p_proj,
                p_len,
                &l_proj,
                l_len,
                &[],
                0,
                0,
                steps,
                seed,
                true,
            )?;
            eprintln!("ace-music-v1-flash DiT: enc={:.2}s, ode={:.2}s (1 win, {} frames)", t_enc, t_ode0.elapsed().as_secs_f64(), total);
            return Ok(out);
        }
        let mut all_lat = Vec::with_capacity(total * 128);
        let mut start = 0usize;
        let mut win_idx = 0u64;
        while start < total {
            let ctx_start = start;
            let (ref_slice, ref_frames, redo) = if win_idx == 0 {
                (&[][..], 0usize, 0usize)
            } else {
                let ov = DIT_CONTEXT_FRAMES.min(all_lat.len() / 128);
                let ref_off = all_lat.len() - ov * 128;
                (&all_lat[ref_off..], ov, DIT_DEFAULT_REDO.min(ov))
            };
            let w_start = ctx_start.saturating_sub(ref_frames);
            let w_end = (w_start + DIT_WINDOW_FRAMES).min(total);
            let win_codes = &music_codes[w_start..w_end];
            let win_lat = self.generate_window(
                win_codes,
                &p_proj,
                p_len,
                &l_proj,
                l_len,
                ref_slice,
                ref_frames,
                redo,
                steps,
                seed.wrapping_add(win_idx.wrapping_mul(1_000_003)),
                false,
            )?;
            if win_idx == 0 {
                all_lat.extend_from_slice(&win_lat);
                start = w_end;
            } else {
                let locked = ref_frames.saturating_sub(redo);
                if redo > 0 {
                    let base_off = all_lat.len() - redo * 128;
                    all_lat[base_off..].copy_from_slice(&win_lat[locked * 128..ref_frames * 128]);
                }
                all_lat.extend_from_slice(&win_lat[ref_frames * 128..]);
                start = w_end;
            }
            win_idx += 1;
        }
        eprintln!("ace-music-v1-flash DiT: enc={:.2}s, ode={:.2}s ({} wins, {} frames)", t_enc, t_ode0.elapsed().as_secs_f64(), win_idx, total);
        Ok(all_lat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ab3_weights_match_classic_coefficients() {
        let w1 = adams_bashforth_weights(&[1.0], 1.0, 0.0);
        assert!((w1[0] - 1.0).abs() < 1e-6);

        let w2 = adams_bashforth_weights(&[0.5, 1.0], 0.5, 0.0);
        assert!((w2[0] - 1.5).abs() < 1e-6);
        assert!((w2[1] + 0.5).abs() < 1e-6);

        let w3 = adams_bashforth_weights(&[1.0, 2.0, 3.0], 1.0, 0.0);
        assert!((w3[0] - 23.0 / 12.0).abs() < 1e-6);
        assert!((w3[1] + 16.0 / 12.0).abs() < 1e-6);
        assert!((w3[2] - 5.0 / 12.0).abs() < 1e-6);
    }

    #[test]
    fn euler_times_and_sinusoid_and_noise_sanity() {
        let t = euler_times(4, 3.0);
        assert_eq!(t.len(), 5);
        assert!((t[0] - 1.0).abs() < 1e-6);
        assert!(t[4].abs() < 1e-6);
        assert!(t[1] > t[2] && t[2] > t[3]);

        let s = timestep_sinusoid(0.5, 256);
        assert_eq!(s.len(), 256);
        assert!((s[0] - 0.5f32.cos()).abs() < 1e-5);
        assert!((s[128] - 0.5f32.sin()).abs() < 1e-5);

        let n = ace_seeded_noise(8, 42);
        assert_eq!(n.len(), 1024);
        let mean: f32 = n.iter().sum::<f32>() / (n.len() as f32);
        let var: f32 = n.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (n.len() as f32);
        assert!(mean.abs() < 0.2);
        assert!(var > 0.7 && var < 1.3);
    }
}
