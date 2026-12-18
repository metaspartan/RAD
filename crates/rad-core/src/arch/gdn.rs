use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use std::collections::{HashMap, HashSet};
use crate::arch::config::LlmConfig;
use crate::arch::ops_ext;
use crate::weights::{upload_f32, GpuLinear, LinearFormat, WeightSource};

pub struct HadamardCtx {
    pub block_size: usize,
    pub signs_by_width: HashMap<usize, DevBuf>,
    pub gdn_v_grouped: bool,
    pub signs_after: bool,
}

impl HadamardCtx {
    pub fn fwd_mode(&self) -> i32 {
        if self.signs_after { 2 } else { 0 }
    }

    pub fn inv_mode(&self) -> i32 {
        if self.signs_after { 0 } else { 1 }
    }

    pub fn signs_ptr(&self, width: usize) -> *const f32 {
        self.signs_by_width
            .get(&width)
            .map(|b| b.ptr as *const f32)
            .unwrap_or(std::ptr::null())
    }

    pub fn apply(
        &self,
        s: HipStream,
        x: *const f32,
        y: *mut f32,
        dim: usize,
        b: usize,
        inverse: bool,
        perm_hd: usize,
        perm_nk: usize,
        perm_rep: usize,
    ) {
        unsafe {
            ops_ext::rad_llm_fwht(
                s,
                x,
                self.signs_ptr(dim),
                y,
                dim as i32,
                b as i32,
                self.block_size as i32,
                if inverse { self.inv_mode() } else { self.fwd_mode() },
                perm_hd as i32,
                perm_nk as i32,
                perm_rep as i32,
            );
        }
    }
}

pub struct GdnAttn {
    pub wqkv: GpuLinear,
    pub wgate: GpuLinear,
    pub walpha: GpuLinear,
    pub wbeta: GpuLinear,
    pub conv_w: DevBuf,
    pub ssm_a: DevBuf,
    pub ssm_dt: DevBuf,
    pub ssm_norm: DevBuf,
    pub wo: GpuLinear,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub head_dim: usize,
    pub d_conv: usize,
    pub rot_in: bool,
    pub rot_o: bool,
    pub v_grouped: bool,
}

pub fn load_hadamard(
    src: &WeightSource,
    cfg: &LlmConfig,
) -> Result<(Option<HadamardCtx>, HashSet<String>, HashSet<String>)> {
    let mut hdmd_weights: HashSet<String> = HashSet::new();
    let mut hdmd_inv_weights: HashSet<String> = HashSet::new();
    let hadamard = if let WeightSource::Gguf(g, _, _) = src {
        let bs = cfg.hadamard_block_size;
        if bs > 0 {
            if let Some(wn) = g.kv_str_arr("prism.hadamard.weight_names") {
                for w in wn {
                    hdmd_weights.insert(w);
                }
            }
            if let Some(inw) = g.kv_str_arr("prism.hadamard.inverse_weight_names") {
                for w in inw {
                    hdmd_inv_weights.insert(w);
                }
            }
            if g.kv_bool("prism.hadamard.tied_output").unwrap_or(false)
                && hdmd_inv_weights.contains("token_embd.weight")
            {
                hdmd_weights.insert("token_embd.weight".to_string());
            }
            let mut signs_by_width = HashMap::new();
            if let (Some(widths), Some(vals)) = (
                g.kv_u32_arr("prism.hadamard.sign_widths"),
                g.kv_i32_arr("prism.hadamard.sign_values"),
            ) {
                let mut off = 0usize;
                for &w in &widths {
                    let wu = w as usize;
                    if off + wu <= vals.len() {
                        let f: Vec<f32> = vals[off..off + wu]
                            .iter()
                            .map(|&v| if v < 0 { -1.0f32 } else { 1.0f32 })
                            .collect();
                        signs_by_width.insert(wu, upload_f32(&f)?);
                    }
                    off += wu;
                }
            }
            let signs_after = g
                .kv_str("prism.hadamard.sign_mode")
                .map(|s| s.trim() == "explicit-post")
                .unwrap_or(false);
            Some(HadamardCtx {
                block_size: bs,
                signs_by_width,
                gdn_v_grouped: cfg.gdn_v_grouped,
                signs_after,
            })
        } else {
            None
        }
    } else {
        None
    };
    Ok((hadamard, hdmd_weights, hdmd_inv_weights))
}

pub fn load_gdn_gguf(
    src: &WeightSource,
    cfg: &LlmConfig,
    p: &str,
    lin_fmt: LinearFormat,
    has_hdmd: bool,
    hdmd_weights: &HashSet<String>,
) -> Result<GdnAttn> {
    let n_k_heads = cfg.ssm_n_group.max(1);
    let n_v_heads = cfg.ssm_dt_rank.max(1);
    let head_dim = cfg.ssm_state_size.max(128);
    let d_conv = cfg.ssm_d_conv.max(4);
    let conv_dim = n_k_heads * head_dim * 2 + n_v_heads * head_dim;
    let v_dim = n_v_heads * head_dim;
    let qkv_gate_n = format!("{p}.attn_qkv_gate.weight");
    let qkv_n = format!("{p}.attn_qkv.weight");
    let gate_n = format!("{p}.attn_gate.weight");
    let out_n = format!("{p}.ssm_out.weight");
    let (wqkv, wgate, rot_in) = if src.has_tensor(&qkv_gate_n) {
        let wqkv = src.load_linear_gpu_sliced(&qkv_gate_n, None, lin_fmt, Some(&[0..conv_dim]), None, false)?;
        let wgate = src.load_linear_gpu_sliced(&qkv_gate_n, None, lin_fmt, Some(&[conv_dim..conv_dim + v_dim]), None, false)?;
        (wqkv, wgate, has_hdmd && hdmd_weights.contains(&qkv_gate_n))
    } else {
        (
            src.load_linear_gpu(&qkv_n, None, lin_fmt)?,
            src.load_linear_gpu(&gate_n, None, lin_fmt)?,
            has_hdmd && hdmd_weights.contains(&qkv_n),
        )
    };
    let ba_n = format!("{p}.ssm_beta_alpha.weight");
    let (walpha, wbeta) = if src.has_tensor(&ba_n) {
        let wbeta = src.load_linear_gpu_sliced(&ba_n, None, LinearFormat::F32, Some(&[0..n_v_heads]), None, false)?;
        let walpha = src.load_linear_gpu_sliced(&ba_n, None, LinearFormat::F32, Some(&[n_v_heads..2 * n_v_heads]), None, false)?;
        (walpha, wbeta)
    } else {
        (
            src.load_linear_gpu(&format!("{p}.ssm_alpha.weight"), None, LinearFormat::F32)?,
            src.load_linear_gpu(&format!("{p}.ssm_beta.weight"), None, LinearFormat::F32)?,
        )
    };
    Ok(GdnAttn {
        wqkv,
        wgate,
        walpha,
        wbeta,
        conv_w: src.load_f32_dev(&format!("{p}.ssm_conv1d.weight"))?,
        ssm_a: src.load_f32_dev(&format!("{p}.ssm_a"))?,
        ssm_dt: src.load_f32_dev(&format!("{p}.ssm_dt.bias"))?,
        ssm_norm: src.load_f32_dev(&format!("{p}.ssm_norm.weight"))?,
        wo: src.load_linear_gpu(&out_n, None, lin_fmt)?,
        n_k_heads,
        n_v_heads,
        head_dim,
        d_conv,
        rot_in,
        rot_o: has_hdmd && hdmd_weights.contains(&out_n),
        v_grouped: false,
    })
}

pub fn load_gdn_hf(
    src: &WeightSource,
    cfg: &LlmConfig,
    p: &str,
    lin_fmt: LinearFormat,
    wo_fmt: LinearFormat,
) -> Result<GdnAttn> {
    let lp = format!("{p}.linear_attn");
    let a_log = src.load_f32(&format!("{lp}.A_log"))?;
    let neg_exp_a: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
    let ssm_a = upload_f32(&neg_exp_a)?;
    Ok(GdnAttn {
        wqkv: src.load_linear_gpu(&format!("{lp}.in_proj_qkv.weight"), None, lin_fmt)?,
        wgate: src.load_linear_gpu(&format!("{lp}.in_proj_z.weight"), None, lin_fmt)?,
        walpha: src.load_linear_gpu(&format!("{lp}.in_proj_a.weight"), None, LinearFormat::F32)?,
        wbeta: src.load_linear_gpu(&format!("{lp}.in_proj_b.weight"), None, LinearFormat::F32)?,
        conv_w: src.load_f32_dev(&format!("{lp}.conv1d.weight"))?,
        ssm_a,
        ssm_dt: src.load_f32_dev(&format!("{lp}.dt_bias"))?,
        ssm_norm: src.load_f32_dev(&format!("{lp}.norm.weight"))?,
        wo: src.load_linear_gpu(&format!("{lp}.out_proj.weight"), None, wo_fmt)?,
        n_k_heads: cfg.ssm_n_group.max(1),
        n_v_heads: cfg.ssm_dt_rank.max(1),
        head_dim: cfg.ssm_state_size.max(128),
        d_conv: cfg.ssm_d_conv.max(4),
        rot_in: false,
        rot_o: false,
        v_grouped: true,
    })
}

pub fn load_gdn_hf_sharded(
    src: &WeightSource,
    cfg: &LlmConfig,
    p: &str,
    lin_fmt: LinearFormat,
    wo_fmt: LinearFormat,
    rank: usize,
    world_size: usize,
) -> Result<GdnAttn> {
    let n_k_full = cfg.ssm_n_group.max(1);
    let n_v_full = cfg.ssm_dt_rank.max(1);
    let head_dim = cfg.ssm_state_size.max(128);
    let d_conv = cfg.ssm_d_conv.max(4);
    if n_k_full % world_size != 0 || n_v_full % world_size != 0 {
        anyhow::bail!("GDN heads ({n_k_full}/{n_v_full}) not divisible by world_size={world_size}");
    }
    let nk_per = n_k_full / world_size;
    let nv_per = n_v_full / world_size;
    let k0 = rank * nk_per;
    let k1 = k0 + nk_per;
    let v0 = rank * nv_per;
    let v1 = v0 + nv_per;
    let q_dim = n_k_full * head_dim;
    let q_r = (k0 * head_dim)..(k1 * head_dim);
    let k_r = (q_dim + k0 * head_dim)..(q_dim + k1 * head_dim);
    let v_r = (2 * q_dim + v0 * head_dim)..(2 * q_dim + v1 * head_dim);
    let v_local_r = (v0 * head_dim)..(v1 * head_dim);
    let lp = format!("{p}.linear_attn");
    let a_log = src.load_f32(&format!("{lp}.A_log"))?;
    let neg_exp_a: Vec<f32> = a_log[v0..v1].iter().map(|&v| -v.exp()).collect();
    let ssm_a = upload_f32(&neg_exp_a)?;
    let conv_full = src.load_f32(&format!("{lp}.conv1d.weight"))?;
    let mut conv_sub = Vec::with_capacity((nk_per * 2 + nv_per) * head_dim * d_conv);
    conv_sub.extend_from_slice(&conv_full[(q_r.start * d_conv)..(q_r.end * d_conv)]);
    conv_sub.extend_from_slice(&conv_full[(k_r.start * d_conv)..(k_r.end * d_conv)]);
    conv_sub.extend_from_slice(&conv_full[(v_r.start * d_conv)..(v_r.end * d_conv)]);
    let conv_w = upload_f32(&conv_sub)?;
    let qkv_slices = [q_r, k_r, v_r];
    Ok(GdnAttn {
        wqkv: src.load_linear_gpu_sliced(&format!("{lp}.in_proj_qkv.weight"), None, lin_fmt, Some(&qkv_slices), None, true)?,
        wgate: src.load_linear_gpu_sliced(&format!("{lp}.in_proj_z.weight"), None, lin_fmt, Some(&[v_local_r.clone()]), None, true)?,
        walpha: src.load_linear_gpu_sliced(&format!("{lp}.in_proj_a.weight"), None, LinearFormat::F32, Some(&[v0..v1]), None, true)?,
        wbeta: src.load_linear_gpu_sliced(&format!("{lp}.in_proj_b.weight"), None, LinearFormat::F32, Some(&[v0..v1]), None, true)?,
        conv_w,
        ssm_a,
        ssm_dt: src.load_f32_dev_slice(&format!("{lp}.dt_bias"), v0..v1)?,
        ssm_norm: src.load_f32_dev(&format!("{lp}.norm.weight"))?,
        wo: src.load_linear_gpu_sliced(&format!("{lp}.out_proj.weight"), None, wo_fmt, None, Some(v_local_r), rank == 0)?,
        n_k_heads: nk_per,
        n_v_heads: nv_per,
        head_dim,
        d_conv,
        rot_in: false,
        rot_o: false,
        v_grouped: true,
    })
}
