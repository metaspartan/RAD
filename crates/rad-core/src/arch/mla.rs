use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use crate::arch::config::LlmConfig;
use crate::arch::ops_ext;
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};

pub struct MlaAttn {
    pub wq_a: Option<GpuLinear>,
    pub q_a_norm: Option<DevBuf>,
    pub wq_b: GpuLinear,
    pub wkv_a_mqa: GpuLinear,
    pub kv_a_norm: DevBuf,
    pub wkv_b: Option<GpuLinear>,
    pub wk_b: Option<GpuLinear>,
    pub wv_b: Option<GpuLinear>,
    pub wo: GpuLinear,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_dim: usize,
    pub qk_rope_dim: usize,
    pub v_head_dim: usize,
}

pub fn has_mla_tensors(src: &WeightSource, cfg: &LlmConfig, li: usize, is_gguf: bool) -> bool {
    if is_gguf {
        src.has_tensor(&format!("blk.{li}.attn_kv_a_mqa.weight"))
    } else {
        let p = format!("{}{li}.self_attn", cfg.layer_prefix);
        src.has_tensor(&format!("{p}.kv_a_proj_with_mqa.weight"))
    }
}

pub fn load_mla_attn(
    src: &WeightSource,
    cfg: &LlmConfig,
    li: usize,
    is_gguf: bool,
    lin_fmt: LinearFormat,
) -> Result<MlaAttn> {
    if is_gguf {
        let p = format!("blk.{li}");
        let wq_a = if src.has_tensor(&format!("{p}.attn_q_a.weight")) {
            Some(src.load_linear_gpu(&format!("{p}.attn_q_a.weight"), None, lin_fmt)?)
        } else {
            None
        };
        let q_a_norm = if src.has_tensor(&format!("{p}.attn_q_a_norm.weight")) {
            Some(src.load_f32_dev(&format!("{p}.attn_q_a_norm.weight"))?)
        } else {
            None
        };
        let wq_b = src.load_linear_first_of(
            &[&format!("{p}.attn_q_b.weight"), &format!("{p}.attn_q.weight")],
            &[],
            lin_fmt,
        )?;
        let wkv_a_mqa = src.load_linear_gpu(&format!("{p}.attn_kv_a_mqa.weight"), None, lin_fmt)?;
        let kv_a_norm = src.load_f32_dev(&format!("{p}.attn_kv_a_norm.weight"))?;
        let wkv_b = if src.has_tensor(&format!("{p}.attn_kv_b.weight")) {
            Some(src.load_linear_gpu(&format!("{p}.attn_kv_b.weight"), None, lin_fmt)?)
        } else {
            None
        };
        let wk_b = if wkv_b.is_none() && src.has_tensor(&format!("{p}.attn_k_b.weight")) {
            Some(src.load_linear_gpu(&format!("{p}.attn_k_b.weight"), None, lin_fmt)?)
        } else {
            None
        };
        let wv_b = if wkv_b.is_none() && src.has_tensor(&format!("{p}.attn_v_b.weight")) {
            Some(src.load_linear_gpu(&format!("{p}.attn_v_b.weight"), None, lin_fmt)?)
        } else {
            None
        };
        let wo = src.load_linear_gpu(&format!("{p}.attn_output.weight"), None, lin_fmt)?;
        Ok(MlaAttn {
            wq_a,
            q_a_norm,
            wq_b,
            wkv_a_mqa,
            kv_a_norm,
            wkv_b,
            wk_b,
            wv_b,
            wo,
            q_lora_rank: cfg.q_lora_rank,
            kv_lora_rank: cfg.kv_lora_rank,
            qk_nope_dim: cfg.qk_nope_head_dim,
            qk_rope_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
        })
    } else {
        let p = format!("{}{li}.self_attn", cfg.layer_prefix);
        let wq_a = if src.has_tensor(&format!("{p}.q_a_proj.weight")) {
            Some(src.load_linear_gpu(&format!("{p}.q_a_proj.weight"), None, lin_fmt)?)
        } else {
            None
        };
        let q_a_norm = if src.has_tensor(&format!("{p}.q_a_layernorm.weight")) {
            Some(src.load_f32_dev(&format!("{p}.q_a_layernorm.weight"))?)
        } else {
            None
        };
        let wq_b = src.load_linear_first_of(
            &[&format!("{p}.q_b_proj.weight"), &format!("{p}.q_proj.weight")],
            &[],
            lin_fmt,
        )?;
        let wkv_a_mqa = src.load_linear_gpu(&format!("{p}.kv_a_proj_with_mqa.weight"), None, lin_fmt)?;
        let kv_a_norm = src.load_f32_dev(&format!("{p}.kv_a_layernorm.weight"))?;
        let wkv_b = Some(src.load_linear_gpu(&format!("{p}.kv_b_proj.weight"), None, lin_fmt)?);
        let wo = src.load_linear_gpu(&format!("{p}.o_proj.weight"), None, lin_fmt)?;
        Ok(MlaAttn {
            wq_a,
            q_a_norm,
            wq_b,
            wkv_a_mqa,
            kv_a_norm,
            wkv_b,
            wk_b: None,
            wv_b: None,
            wo,
            q_lora_rank: cfg.q_lora_rank,
            kv_lora_rank: cfg.kv_lora_rank,
            qk_nope_dim: cfg.qk_nope_head_dim,
            qk_rope_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
        })
    }
}

pub fn mla_project_qkv(
    s: HipStream,
    mla: &MlaAttn,
    norm_f32: *const f32,
    xq_scratch: *mut core::ffi::c_void,
    q_out: *mut f32,
    k_out: *mut f32,
    v_out: *mut f32,
    b: usize,
    n_head: usize,
    rms_eps: f32,
) -> Result<()> {
    let qk_dim = mla.qk_nope_dim + mla.qk_rope_dim;
    if let Some(ref wqa) = mla.wq_a {
        let qa_buf = dev_alloc(b * wqa.n_out * 4)?;
        wqa.matmul(s, norm_f32, xq_scratch, qa_buf.ptr as *mut f32, b)?;
        if let Some(ref qn) = mla.q_a_norm {
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    s,
                    qa_buf.ptr as *const f32,
                    qn.ptr as *const f32,
                    qa_buf.ptr as *mut f32,
                    wqa.n_out as i32,
                    b as i32,
                    rms_eps,
                    0.0,
                );
            }
        }
        mla.wq_b.matmul(s, qa_buf.ptr as *const f32, xq_scratch, q_out, b)?;
    } else {
        mla.wq_b.matmul(s, norm_f32, xq_scratch, q_out, b)?;
    }

    let kva_dim = mla.wkv_a_mqa.n_out;
    let kva_buf = dev_alloc(b * kva_dim * 4)?;
    mla.wkv_a_mqa.matmul(s, norm_f32, xq_scratch, kva_buf.ptr as *mut f32, b)?;
    unsafe { rad_hip::hipStreamSynchronize(s) };
    let mut h_kva = vec![0.0f32; b * kva_dim];
    let raw = unsafe { std::slice::from_raw_parts_mut(h_kva.as_mut_ptr() as *mut u8, h_kva.len() * 4) };
    dev_copy_to_host(&kva_buf, raw)?;

    let mut h_ckv = vec![0.0f32; b * mla.kv_lora_rank];
    let mut h_krope = vec![0.0f32; b * mla.qk_rope_dim];
    for t in 0..b {
        let src_row = &h_kva[t * kva_dim..(t + 1) * kva_dim];
        h_ckv[t * mla.kv_lora_rank..(t + 1) * mla.kv_lora_rank]
            .copy_from_slice(&src_row[..mla.kv_lora_rank]);
        h_krope[t * mla.qk_rope_dim..(t + 1) * mla.qk_rope_dim]
            .copy_from_slice(&src_row[mla.kv_lora_rank..mla.kv_lora_rank + mla.qk_rope_dim]);
    }
    let mut d_ckv = dev_alloc(h_ckv.len() * 4)?;
    let ckv_bytes = unsafe { std::slice::from_raw_parts(h_ckv.as_ptr() as *const u8, h_ckv.len() * 4) };
    dev_copy_from(&mut d_ckv, ckv_bytes, Some(s))?;
    unsafe {
        ops_ext::rad_llm_rmsnorm(
            s,
            d_ckv.ptr as *const f32,
            mla.kv_a_norm.ptr as *const f32,
            d_ckv.ptr as *mut f32,
            mla.kv_lora_rank as i32,
            b as i32,
            rms_eps,
            0.0,
        );
    }
    if let Some(ref wkvb) = mla.wkv_b {
        let kvb_dim = wkvb.n_out;
        let kvb_buf = dev_alloc(b * kvb_dim * 4)?;
        wkvb.matmul(s, d_ckv.ptr as *const f32, xq_scratch, kvb_buf.ptr as *mut f32, b)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };
        let mut h_kvb = vec![0.0f32; b * kvb_dim];
        let kb_raw = unsafe { std::slice::from_raw_parts_mut(h_kvb.as_mut_ptr() as *mut u8, h_kvb.len() * 4) };
        dev_copy_to_host(&kvb_buf, kb_raw)?;
        let per_h = mla.qk_nope_dim + mla.v_head_dim;
        let mut h_k = vec![0.0f32; b * n_head * qk_dim];
        let mut h_v = vec![0.0f32; b * n_head * mla.v_head_dim];
        for t in 0..b {
            let kr = &h_krope[t * mla.qk_rope_dim..(t + 1) * mla.qk_rope_dim];
            for h in 0..n_head {
                let s0 = t * kvb_dim + h * per_h;
                let kdst = t * n_head * qk_dim + h * qk_dim;
                h_k[kdst..kdst + mla.qk_nope_dim].copy_from_slice(&h_kvb[s0..s0 + mla.qk_nope_dim]);
                h_k[kdst + mla.qk_nope_dim..kdst + qk_dim].copy_from_slice(kr);
                let vdst = t * n_head * mla.v_head_dim + h * mla.v_head_dim;
                h_v[vdst..vdst + mla.v_head_dim]
                    .copy_from_slice(&h_kvb[s0 + mla.qk_nope_dim..s0 + per_h]);
            }
        }
        unsafe {
            rad_hip::hipMemcpyAsync(
                k_out as *mut core::ffi::c_void,
                h_k.as_ptr() as *const core::ffi::c_void,
                h_k.len() * 4,
                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                s,
            );
            rad_hip::hipMemcpyAsync(
                v_out as *mut core::ffi::c_void,
                h_v.as_ptr() as *const core::ffi::c_void,
                h_v.len() * 4,
                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                s,
            );
            rad_hip::hipStreamSynchronize(s);
        }
    }
    Ok(())
}
