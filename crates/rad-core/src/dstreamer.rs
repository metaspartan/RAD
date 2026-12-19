use anyhow::{anyhow, bail, Result};
use rad_hip::{CapturedGraph, DevBuf, HipStream};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use crate::arch::ops_ext;
use crate::arch::standard::StandardLlm;
use crate::ops;
use crate::pt_loader::{f32_to_bf16_scalar, PtArchive};
use crate::safetensors::SafetensorsFile;
use crate::suffix_spec::{AdaptiveSuffixStats, SuffixCorpus, SuffixIndex};
use crate::ubtree::UBTreeProposal;
use crate::weights::{
    convert_bf16_host_to_gpu_q4, dev_alloc, dev_copy_from, dev_copy_to_host, upload_bytes,
    upload_f32, GpuLinear, LinearFormat,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GruFeedbackMode {
    Token,
    Feature,
}

impl Default for GruFeedbackMode {
    fn default() -> Self {
        GruFeedbackMode::Token
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DStreamerConfig {
    pub model: Option<String>,
    pub n_adapter_layers: usize,
    pub adapter_q_heads: usize,
    pub adapter_mlp_rank: usize,
    pub adapter_depth_map: Vec<usize>,
    pub window_size: usize,
    pub n_mask: usize,
    pub attn_window: usize,
    pub mask_id: i32,
    pub gru_hidden: Option<usize>,
    pub feedback: GruFeedbackMode,
    pub step: Option<u64>,
    #[serde(default)]
    pub tap_layers: Vec<usize>,
}

pub fn default_depth_map_for_layers(n_adapter_layers: usize, kv_layers: &[usize]) -> Vec<usize> {
    if n_adapter_layers == 0 || kv_layers.is_empty() {
        return Vec::new();
    }
    let n_kv = kv_layers.len();
    let stride = (n_kv / n_adapter_layers).max(1);
    (0..n_adapter_layers)
        .map(|i| kv_layers[(i * stride).min(n_kv - 1)])
        .collect()
}

pub fn verify_accept_chain_greedy(draft_tokens: &[i32], target_preds: &[i32]) -> (usize, i32) {
    let k = draft_tokens.len().min(target_preds.len());
    if k == 0 {
        return (0, 0);
    }
    let mut n_emit = 1usize;
    for j in 0..(k - 1) {
        if target_preds[j] == draft_tokens[j + 1] {
            n_emit += 1;
        } else {
            return (n_emit, target_preds[j]);
        }
    }
    (n_emit, target_preds[k - 1])
}

pub struct DStreamerVerifyResult {
    pub accepted_tokens: Vec<i32>,
    pub next_pending: i32,
    pub drafted: usize,
}

enum WeightSourceKind {
    Pt(PtArchive),
    Safetensors(SafetensorsFile),
}

impl WeightSourceKind {
    fn open(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "safetensors" {
            Ok(WeightSourceKind::Safetensors(SafetensorsFile::open(path)?))
        } else {
            Ok(WeightSourceKind::Pt(PtArchive::open(path)?))
        }
    }

    fn tensor_names(&self) -> Vec<String> {
        match self {
            WeightSourceKind::Pt(pt) => pt.tensors.keys().cloned().collect(),
            WeightSourceKind::Safetensors(st) => st.tensors.keys().cloned().collect(),
        }
    }

    fn find_key(&self, candidates: &[&str]) -> Option<String> {
        for &c in candidates {
            match self {
                WeightSourceKind::Pt(pt) => {
                    if pt.get(c).is_some() {
                        return Some(c.to_string());
                    }
                }
                WeightSourceKind::Safetensors(st) => {
                    if st.tensors.contains_key(c) {
                        return Some(c.to_string());
                    }
                }
            }
        }
        None
    }

    fn load_f32(&self, candidates: &[&str]) -> Result<(Vec<usize>, Vec<f32>)> {
        let key = self
            .find_key(candidates)
            .ok_or_else(|| anyhow!("missing dStreamer tensor (tried {:?})", candidates))?;
        match self {
            WeightSourceKind::Pt(pt) => pt.load_f32(&key),
            WeightSourceKind::Safetensors(st) => {
                let (info, bytes) = st.tensor_bytes(&key)?;
                let n: usize = info.shape.iter().product();
                let mut out = vec![0.0f32; n];
                match info.dtype.as_str() {
                    "F32" => {
                        for i in 0..n {
                            let o = i * 4;
                            out[i] = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
                        }
                    }
                    "BF16" => {
                        for i in 0..n {
                            let o = i * 2;
                            let bits = (u16::from_le_bytes([bytes[o], bytes[o + 1]]) as u32) << 16;
                            out[i] = f32::from_bits(bits);
                        }
                    }
                    "F16" => {
                        for i in 0..n {
                            let o = i * 2;
                            let h = u16::from_le_bytes([bytes[o], bytes[o + 1]]);
                            out[i] = crate::pt_loader::f16_to_f32_scalar(h);
                        }
                    }
                    other => bail!("unsupported safetensors dtype {other} for {key}"),
                }
                Ok((info.shape.clone(), out))
            }
        }
    }

    fn load_bf16(&self, candidates: &[&str]) -> Result<(Vec<usize>, Vec<u16>)> {
        let key = self
            .find_key(candidates)
            .ok_or_else(|| anyhow!("missing dStreamer tensor (tried {:?})", candidates))?;
        match self {
            WeightSourceKind::Pt(pt) => pt.load_bf16(&key),
            WeightSourceKind::Safetensors(st) => {
                let (info, bytes) = st.tensor_bytes(&key)?;
                if info.dtype == "BF16" {
                    let n: usize = info.shape.iter().product();
                    let mut out = vec![0u16; n];
                    for i in 0..n {
                        out[i] = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    }
                    return Ok((info.shape.clone(), out));
                }
                let (shape, f32s) = self.load_f32(&[&key])?;
                let out: Vec<u16> = f32s.into_iter().map(f32_to_bf16_scalar).collect();
                Ok((shape, out))
            }
        }
    }

    fn pt_metadata(&self) -> Option<&serde_json::Value> {
        match self {
            WeightSourceKind::Pt(pt) => Some(&pt.metadata),
            WeightSourceKind::Safetensors(_) => None,
        }
    }
}

fn load_linear_from_src(
    src: &WeightSourceKind,
    w_cands: &[&str],
    b_cands: &[&str],
    use_q4: bool,
) -> Result<GpuLinear> {
    let (shape, bf16) = src.load_bf16(w_cands)?;
    if shape.len() != 2 {
        bail!("expected 2D weight for {:?}, got {:?}", w_cands, shape);
    }
    let n_out = shape[0];
    let n_in = shape[1];
    let bf16_bytes = unsafe { std::slice::from_raw_parts(bf16.as_ptr() as *const u8, bf16.len() * 2) };
    let (w, fmt) = if use_q4 && (n_in & 31) == 0 {
        (convert_bf16_host_to_gpu_q4(bf16_bytes, n_out, n_in)?, LinearFormat::Q4_0)
    } else {
        (upload_bytes(bf16_bytes)?, LinearFormat::Bf16)
    };
    let bias = if !b_cands.is_empty() && src.find_key(b_cands).is_some() {
        let (_, bv) = src.load_f32(b_cands)?;
        Some(upload_f32(&bv)?)
    } else {
        None
    };
    Ok(GpuLinear {
        w,
        bias,
        fmt,
        n_out,
        n_in,
        lora: Vec::new(),
    })
}

fn load_linear_split_cols(
    src: &WeightSourceKind,
    w_cands: &[&str],
    use_q4: bool,
    split_col: usize,
) -> Result<(GpuLinear, GpuLinear)> {
    let (shape, bf16) = src.load_bf16(w_cands)?;
    if shape.len() != 2 {
        bail!("expected 2D weight for {:?}, got {:?}", w_cands, shape);
    }
    let n_out = shape[0];
    let n_in = shape[1];
    if n_in != 2 * split_col {
        bail!("expected width {} for {:?}, got {}", 2 * split_col, w_cands, n_in);
    }
    let mut left = Vec::with_capacity(n_out * split_col);
    let mut right = Vec::with_capacity(n_out * split_col);
    for r in 0..n_out {
        let row = &bf16[r * n_in..(r + 1) * n_in];
        left.extend_from_slice(&row[..split_col]);
        right.extend_from_slice(&row[split_col..]);
    }
    let mk = |buf: &[u16]| -> Result<GpuLinear> {
        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 2) };
        let (w, fmt) = if use_q4 && (split_col & 31) == 0 {
            (convert_bf16_host_to_gpu_q4(bytes, n_out, split_col)?, LinearFormat::Q4_0)
        } else {
            (upload_bytes(bytes)?, LinearFormat::Bf16)
        };
        Ok(GpuLinear {
            w,
            bias: None,
            fmt,
            n_out,
            n_in: split_col,
            lora: Vec::new(),
        })
    };
    Ok((mk(&left)?, mk(&right)?))
}

struct DStreamerAdapterLayer {
    target_layer_idx: usize,
    input_layernorm: DevBuf,
    post_attn_layernorm: DevBuf,
    q_norm: Option<DevBuf>,
    k_norm: Option<DevBuf>,
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    o_proj: GpuLinear,
    gate_up_proj: GpuLinear,
    down_proj: GpuLinear,
}

struct DStreamerGruHead {
    gru_hidden: usize,
    feedback: GruFeedbackMode,
    shortlist_m: usize,
    w_ih_slot: GpuLinear,
    w_ih_emb: GpuLinear,
    w_hh: GpuLinear,
    b_ih: DevBuf,
    b_hh: DevBuf,
    to_logit: GpuLinear,
    g_a: DevBuf,
    g_b: DevBuf,
    g_saved: DevBuf,
    ih_slot_all: DevBuf,
    gru_ih: DevBuf,
    gru_hh: DevBuf,
    prev_emb: DevBuf,
    resid: DevBuf,
    feat_stack: DevBuf,
    d_prev_tok: DevBuf,
    d_draft_toks: DevBuf,
    d_shortlist_ids: DevBuf,
    d_top2_ids: DevBuf,
    d_top2_vals: DevBuf,
    d_branch_tok: DevBuf,
    d_branch_top2_ids: DevBuf,
    d_branch_top2_vals: DevBuf,
}

pub struct DStreamerDrafter {
    pub cfg: DStreamerConfig,
    pub n_embd: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub mlp_rank: usize,
    pub rms_eps: f32,
    layers: Vec<DStreamerAdapterLayer>,
    adapter_norm: DevBuf,
    anchor_norm: Option<DevBuf>,
    anchor_proj: Option<GpuLinear>,
    tap_fc: Option<GpuLinear>,
    tap_norm: Option<DevBuf>,
    slot_embed: Option<DevBuf>,
    gru: Option<DStreamerGruHead>,
    q4_draft_head: Option<GpuLinear>,
    d_mask_ids: DevBuf,
    d_pos_ids: DevBuf,
    d_kv_len: DevBuf,
    x: DevBuf,
    x_norm: DevBuf,
    xq: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    attn_out: DevBuf,
    proj_out: DevBuf,
    gate_up: DevBuf,
    mlp_act: DevBuf,
    h_out: DevBuf,
    d_par_top2_ids: DevBuf,
    d_par_top2_vals: DevBuf,
    suffix: SuffixIndex,
    use_suffix: bool,
    copy_mode_active: bool,
    adapter_graphs: HashMap<(usize, usize), CapturedGraph>,
    adapter_graph_warmed: HashMap<(usize, usize), bool>,
    adapter_graph_failed: HashMap<(usize, usize), bool>,
    multi_cap: usize,
    m_mask_ids: Option<DevBuf>,
    m_pos_ids: Option<DevBuf>,
    m_x: Option<DevBuf>,
    m_x_norm: Option<DevBuf>,
    m_xq: Option<DevBuf>,
    m_q: Option<DevBuf>,
    m_k: Option<DevBuf>,
    m_v: Option<DevBuf>,
    m_attn_out: Option<DevBuf>,
    m_proj_out: Option<DevBuf>,
    m_gate_up: Option<DevBuf>,
    m_mlp_act: Option<DevBuf>,
    m_h_out: Option<DevBuf>,
    m_gru_slots: Option<DevBuf>,
    m_gru_ih_slot: Option<DevBuf>,
    m_gru_sl_ids: Option<DevBuf>,
    m_gru_cur_tok: Option<DevBuf>,
    m_gru_prev_emb: Option<DevBuf>,
    m_gru_ih: Option<DevBuf>,
    m_gru_hh: Option<DevBuf>,
    m_gru_ga: Option<DevBuf>,
    m_gru_gb: Option<DevBuf>,
    m_gru_resid: Option<DevBuf>,
    m_gru_top2_ids: Option<DevBuf>,
    m_gru_top2_vals: Option<DevBuf>,
}

unsafe impl Send for DStreamerDrafter {}

fn resolve_dstreamer_files(path: &Path) -> Result<(PathBuf, Option<PathBuf>, Option<PathBuf>)> {
    if path.is_file() {
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let cfg = ["config.json", "mlx_config.json", "adapter_config.json"]
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists());
        let head = ["head.pt", "head.safetensors"]
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists());
        return Ok((path.to_path_buf(), head, cfg));
    }
    if !path.is_dir() {
        bail!("dStreamer path does not exist: {}", path.display());
    }
    let adapter = ["adapter.pt", "adapter.safetensors"]
        .iter()
        .map(|f| path.join(f))
        .find(|p| p.exists())
        .or_else(|| {
            std::fs::read_dir(path)
                .ok()?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| {
                    let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                    n.contains("adapter") && (n.ends_with(".pt") || n.ends_with(".safetensors"))
                })
        })
        .ok_or_else(|| anyhow!("no adapter.pt or adapter.safetensors found in {}", path.display()))?;
    let head = ["head.pt", "head.safetensors"]
        .iter()
        .map(|f| path.join(f))
        .find(|p| p.exists())
        .or_else(|| {
            std::fs::read_dir(path)
                .ok()?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| {
                    let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                    n.contains("head") && (n.ends_with(".pt") || n.ends_with(".safetensors"))
                })
        });
    let cfg = ["config.json", "mlx_config.json", "adapter_config.json"]
        .iter()
        .map(|f| path.join(f))
        .find(|p| p.exists());
    Ok((adapter, head, cfg))
}

fn infer_n_adapter_layers(names: &[String]) -> Option<usize> {
    let mut max_idx: Option<usize> = None;
    for name in names {
        for marker in ["adapter_layers.", "layers."] {
            if let Some(pos) = name.find(marker) {
                let rest = &name[pos + marker.len()..];
                if let Some(dot) = rest.find('.') {
                    if let Ok(idx) = rest[..dot].parse::<usize>() {
                        max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
                    }
                }
            }
        }
    }
    max_idx.map(|m| m + 1)
}

impl DStreamerDrafter {
    pub fn load(path: &Path, target: &StandardLlm, prefer_q4: bool) -> Result<Self> {
        let (adapter_path, head_path, cfg_path) = resolve_dstreamer_files(path)?;
        let adapter_src = WeightSourceKind::open(&adapter_path)?;

        let file_cfg: serde_json::Value = if let Some(ref cp) = cfg_path {
            serde_json::from_str(&std::fs::read_to_string(cp)?)?
        } else {
            serde_json::json!({})
        };
        let pt_cfg = adapter_src
            .pt_metadata()
            .and_then(|m| m.get("config"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));

        let get_u64 = |keys: &[&str]| -> Option<u64> {
            for &k in keys {
                if let Some(v) = file_cfg.get(k).and_then(|x| x.as_u64()) {
                    return Some(v);
                }
                if let Some(v) = pt_cfg.get(k).and_then(|x| x.as_u64()) {
                    return Some(v);
                }
            }
            None
        };
        let get_str = |keys: &[&str]| -> Option<String> {
            for &k in keys {
                if let Some(v) = file_cfg.get(k).and_then(|x| x.as_str()) {
                    return Some(v.to_string());
                }
                if let Some(v) = pt_cfg.get(k).and_then(|x| x.as_str()) {
                    return Some(v.to_string());
                }
            }
            None
        };

        let names = adapter_src.tensor_names();
        let n_adapter_layers = get_u64(&["n_adapter_layers", "n_layers"])
            .map(|v| v as usize)
            .or_else(|| infer_n_adapter_layers(&names))
            .ok_or_else(|| anyhow!("cannot determine n_adapter_layers from {}", adapter_path.display()))?;

        let n_embd = target.cfg.n_embd;
        let n_kv_heads = target.cfg.n_head_kv;
        let head_dim = target.cfg.head_dim;
        let rms_eps = target.cfg.rms_eps;

        let (q0_shape, _) = adapter_src.load_bf16(&[
            "model.adapter_layers.0.q_proj.weight",
            "adapter_layers.0.q_proj.weight",
            "layers.0.q_proj.weight",
        ])?;
        let inferred_q_heads = q0_shape[0] / head_dim;
        let adapter_q_heads = get_u64(&["adapter_q_heads", "q_heads"])
            .map(|v| v as usize)
            .unwrap_or(inferred_q_heads);
        if adapter_q_heads == 0 || adapter_q_heads % n_kv_heads != 0 {
            bail!(
                "dStreamer adapter_q_heads ({adapter_q_heads}) must be a positive multiple of target kv heads ({n_kv_heads})"
            );
        }

        let (dn0_shape, _) = adapter_src.load_bf16(&[
            "model.adapter_layers.0.down_proj.weight",
            "adapter_layers.0.down_proj.weight",
            "layers.0.down_proj.weight",
        ])?;
        let adapter_mlp_rank = get_u64(&["adapter_mlp_rank", "mlp_rank"])
            .map(|v| v as usize)
            .unwrap_or(dn0_shape[1]);

        let kv_layers = target.kv_layer_indices();
        if kv_layers.is_empty() {
            bail!("target model has no GQA KV layers for dStreamer shared-KV drafting");
        }
        let raw_depth_map: Option<Vec<usize>> = file_cfg
            .get("adapter_depth_map")
            .or_else(|| file_cfg.get("depth_map"))
            .or_else(|| pt_cfg.get("adapter_depth_map"))
            .or_else(|| pt_cfg.get("depth_map"))
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect());
        let adapter_depth_map = match raw_depth_map {
            Some(dm) if dm.len() == n_adapter_layers => {
                for &li in &dm {
                    if !kv_layers.contains(&li) {
                        bail!("dStreamer depth_map references target layer {li}, which has no GQA KV cache");
                    }
                }
                dm
            }
            _ => default_depth_map_for_layers(n_adapter_layers, &kv_layers),
        };

        let env_k = std::env::var("RAD_DSTREAMER_K").ok().and_then(|s| s.parse::<usize>().ok());
        let cfg_window = get_u64(&["window_size"]).map(|v| v as usize).unwrap_or(4);
        let cfg_n_mask = get_u64(&["n_mask"]).map(|v| v as usize).unwrap_or(cfg_window);
        let n_mask = cfg_n_mask.max(2);
        let window_size = env_k.unwrap_or(cfg_window).clamp(2, n_mask);
        let attn_window = get_u64(&["attn_window"]).map(|v| v as usize).unwrap_or(0);
        let mask_id = get_u64(&["mask_id", "mask_token_id"])
            .map(|v| v as i32)
            .unwrap_or((target.cfg.vocab_size as i32) - 1);

        let use_q4 = match std::env::var("RAD_DSTREAMER_Q4").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => prefer_q4,
        };

        let mut layers = Vec::with_capacity(n_adapter_layers);
        for (i, &target_li) in adapter_depth_map.iter().enumerate() {
            let p1 = format!("model.adapter_layers.{i}");
            let p2 = format!("adapter_layers.{i}");
            let p3 = format!("layers.{i}");
            let cands = |suffix: &str| -> Vec<String> {
                vec![format!("{p1}.{suffix}"), format!("{p2}.{suffix}"), format!("{p3}.{suffix}")]
            };

            let in_c = cands("input_layernorm.weight");
            let in_refs: Vec<&str> = in_c.iter().map(|s| s.as_str()).collect();
            let (_, in_v) = adapter_src.load_f32(&in_refs)?;

            let pa_c = cands("post_attention_layernorm.weight");
            let pa_refs: Vec<&str> = pa_c.iter().map(|s| s.as_str()).collect();
            let (_, pa_v) = adapter_src.load_f32(&pa_refs)?;

            let qn_c = cands("q_norm.weight");
            let qn_refs: Vec<&str> = qn_c.iter().map(|s| s.as_str()).collect();
            let q_norm = if adapter_src.find_key(&qn_refs).is_some() {
                Some(upload_f32(&adapter_src.load_f32(&qn_refs)?.1)?)
            } else {
                None
            };

            let kn_c = cands("k_norm.weight");
            let kn_refs: Vec<&str> = kn_c.iter().map(|s| s.as_str()).collect();
            let k_norm = if adapter_src.find_key(&kn_refs).is_some() {
                Some(upload_f32(&adapter_src.load_f32(&kn_refs)?.1)?)
            } else {
                None
            };

            let load_l = |name: &str| -> Result<GpuLinear> {
                let wc = cands(&format!("{name}.weight"));
                let bc = cands(&format!("{name}.bias"));
                let wr: Vec<&str> = wc.iter().map(|s| s.as_str()).collect();
                let br: Vec<&str> = bc.iter().map(|s| s.as_str()).collect();
                load_linear_from_src(&adapter_src, &wr, &br, use_q4)
            };

            layers.push(DStreamerAdapterLayer {
                target_layer_idx: target_li,
                input_layernorm: upload_f32(&in_v)?,
                post_attn_layernorm: upload_f32(&pa_v)?,
                q_norm,
                k_norm,
                q_proj: load_l("q_proj")?,
                k_proj: load_l("k_proj")?,
                v_proj: load_l("v_proj")?,
                o_proj: load_l("o_proj")?,
                gate_up_proj: load_l("gate_up_proj")?,
                down_proj: load_l("down_proj")?,
            });
        }

        let (_, an_v) = adapter_src.load_f32(&[
            "model.adapter_norm.weight",
            "adapter_norm.weight",
            "norm.weight",
        ])?;
        let adapter_norm = upload_f32(&an_v)?;

        let anc_n_keys = ["model.anchor_norm.weight", "anchor_norm.weight"];
        let anc_p_keys = ["model.anchor_proj.weight", "anchor_proj.weight"];
        let (anchor_norm, anchor_proj) = if adapter_src.find_key(&anc_n_keys).is_some()
            && adapter_src.find_key(&anc_p_keys).is_some()
        {
            let (_, v) = adapter_src.load_f32(&anc_n_keys)?;
            let lin = load_linear_from_src(&adapter_src, &anc_p_keys, &[], use_q4)?;
            (Some(upload_f32(&v)?), Some(lin))
        } else {
            (None, None)
        };
        let tap_layers: Vec<usize> = file_cfg
            .get("tap_layers")
            .or_else(|| pt_cfg.get("tap_layers"))
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_default();
        let tap_fc_keys = ["model.tap_fc.weight", "tap_fc.weight"];
        let tap_n_keys = ["model.tap_norm.weight", "tap_norm.weight"];
        let (tap_fc, tap_norm) = if !tap_layers.is_empty()
            && adapter_src.find_key(&tap_fc_keys).is_some()
            && adapter_src.find_key(&tap_n_keys).is_some()
        {
            let lin = load_linear_from_src(&adapter_src, &tap_fc_keys, &[], use_q4)?;
            let (_, v) = adapter_src.load_f32(&tap_n_keys)?;
            (Some(lin), Some(upload_f32(&v)?))
        } else {
            (None, None)
        };
        let slot_keys = ["model.slot_embed.weight", "slot_embed.weight"];
        let slot_embed = if adapter_src.find_key(&slot_keys).is_some() {
            let (sh, v) = adapter_src.load_f32(&slot_keys)?;
            if sh.len() == 2 && sh[0] >= n_mask && sh[1] == n_embd {
                Some(upload_f32(&v[..n_mask * n_embd])?)
            } else {
                None
            }
        } else {
            None
        };

        let mut gru_hidden_cfg = get_u64(&["gru_hidden"]).map(|v| v as usize);
        let feedback = match get_str(&["feedback"]).as_deref() {
            Some("feature") => GruFeedbackMode::Feature,
            _ => GruFeedbackMode::Token,
        };

        let shortlist_m = std::env::var("RAD_DSTREAMER_SHORTLIST")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2048)
            .min(2048);

        let gru = if let Some(ref hp) = head_path {
            let head_src = WeightSourceKind::open(hp)?;
            let (w_ih_slot, w_ih_emb) = load_linear_split_cols(
                &head_src,
                &["cell.weight_ih", "cell.w_ih.weight", "weight_ih"],
                use_q4,
                n_embd,
            )?;
            let w_hh = load_linear_from_src(
                &head_src,
                &["cell.weight_hh", "cell.w_hh.weight", "weight_hh"],
                &[],
                use_q4,
            )?;
            let (_, b_ih_v) = head_src.load_f32(&["cell.bias_ih", "cell.b_ih", "bias_ih"])?;
            let (_, b_hh_v) = head_src.load_f32(&["cell.bias_hh", "cell.b_hh", "bias_hh"])?;
            let to_logit = load_linear_from_src(
                &head_src,
                &["to_logit.weight"],
                &["to_logit.bias"],
                use_q4,
            )?;
            let gh = w_hh.n_in;
            if w_ih_slot.n_out != 3 * gh || w_hh.n_out != 3 * gh || w_ih_slot.n_in != n_embd {
                bail!(
                    "dStreamer GRU head shape mismatch: w_ih=({},{}) w_hh=({},{}) hidden={n_embd}",
                    w_ih_slot.n_out,
                    w_ih_slot.n_in * 2,
                    w_hh.n_out,
                    w_hh.n_in
                );
            }
            if to_logit.n_out != n_embd || to_logit.n_in != gh {
                bail!(
                    "dStreamer GRU to_logit shape mismatch: ({},{}) expected ({n_embd},{gh})",
                    to_logit.n_out,
                    to_logit.n_in
                );
            }
            gru_hidden_cfg = Some(gh);
            let sl_alloc = shortlist_m.max(256);
            Some(DStreamerGruHead {
                gru_hidden: gh,
                feedback,
                shortlist_m,
                w_ih_slot,
                w_ih_emb,
                w_hh,
                b_ih: upload_f32(&b_ih_v)?,
                b_hh: upload_f32(&b_hh_v)?,
                to_logit,
                g_a: dev_alloc(gh * 4)?,
                g_b: dev_alloc(gh * 4)?,
                g_saved: dev_alloc(n_mask * gh * 4)?,
                ih_slot_all: dev_alloc(n_mask * 3 * gh * 4)?,
                gru_ih: dev_alloc(3 * gh * 4)?,
                gru_hh: dev_alloc(3 * gh * 4)?,
                prev_emb: dev_alloc(n_embd * 4)?,
                resid: dev_alloc(n_embd * 4)?,
                feat_stack: dev_alloc(n_mask * n_embd * 4)?,
                d_prev_tok: dev_alloc(4)?,
                d_draft_toks: dev_alloc(n_mask * 4)?,
                d_shortlist_ids: dev_alloc(n_mask * sl_alloc * 4)?,
                d_top2_ids: dev_alloc(n_mask * 2 * 4)?,
                d_top2_vals: dev_alloc(n_mask * 2 * 4)?,
                d_branch_tok: dev_alloc(4)?,
                d_branch_top2_ids: dev_alloc(n_mask * 2 * 4)?,
                d_branch_top2_vals: dev_alloc(n_mask * 2 * 4)?,
            })
        } else {
            None
        };

        let want_q4_head = prefer_q4
            && std::env::var("RAD_DSTREAMER_FP_HEAD").map(|v| v != "1").unwrap_or(true);
        let q4_draft_head = if want_q4_head {
            target.build_q4_draft_lm_head().ok().flatten()
        } else {
            None
        };

        let q_dim = adapter_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let tap_in_dim = tap_fc.as_ref().map(|l| l.n_in).unwrap_or(0);
        let max_k_dim = n_embd
            .max(q_dim)
            .max(adapter_mlp_rank)
            .max(2 * n_embd)
            .max(tap_in_dim)
            .max(gru_hidden_cfg.unwrap_or(0));
        let xq_row_bytes = ((max_k_dim + 31) / 32) * 40;

        let cfg = DStreamerConfig {
            model: get_str(&["model"]),
            n_adapter_layers,
            adapter_q_heads,
            adapter_mlp_rank,
            adapter_depth_map,
            window_size,
            n_mask,
            attn_window,
            mask_id,
            gru_hidden: gru_hidden_cfg,
            feedback,
            step: get_u64(&["step"]),
            tap_layers,
        };

        eprintln!(
            "rad dStreamer loaded: layers={} q_heads={} kv_heads={} mlp_rank={} K={} n_mask={} gru={:?} depth_map={:?} q4_head={} draft_kv_bytes=0",
            cfg.n_adapter_layers,
            cfg.adapter_q_heads,
            n_kv_heads,
            cfg.adapter_mlp_rank,
            cfg.window_size,
            cfg.n_mask,
            cfg.gru_hidden,
            cfg.adapter_depth_map,
            q4_draft_head.is_some(),
        );

        let use_suffix = std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true);

        Ok(Self {
            cfg,
            n_embd,
            n_q_heads: adapter_q_heads,
            n_kv_heads,
            head_dim,
            mlp_rank: adapter_mlp_rank,
            rms_eps,
            layers,
            adapter_norm,
            anchor_norm,
            anchor_proj,
            tap_fc,
            tap_norm,
            slot_embed,
            gru,
            q4_draft_head,
            d_mask_ids: dev_alloc(n_mask * 4)?,
            d_pos_ids: dev_alloc(n_mask * 4)?,
            d_kv_len: dev_alloc(4)?,
            x: dev_alloc(n_mask * n_embd * 4)?,
            x_norm: dev_alloc(n_mask * n_embd * 4)?,
            xq: dev_alloc(n_mask * xq_row_bytes.max(64))?,
            q: dev_alloc(n_mask * q_dim * 4)?,
            k: dev_alloc(n_mask * kv_dim * 4)?,
            v: dev_alloc(n_mask * kv_dim * 4)?,
            attn_out: dev_alloc(n_mask * q_dim * 4)?,
            proj_out: dev_alloc(n_mask * n_embd * 4)?,
            gate_up: dev_alloc(n_mask * 2 * adapter_mlp_rank * 4)?,
            mlp_act: dev_alloc(n_mask * adapter_mlp_rank * 4)?,
            h_out: dev_alloc(n_mask * n_embd * 4)?,
            d_par_top2_ids: dev_alloc(n_mask * 2 * 4)?,
            d_par_top2_vals: dev_alloc(n_mask * 2 * 4)?,
            suffix: SuffixIndex::new(),
            use_suffix,
            copy_mode_active: false,
            adapter_graphs: HashMap::new(),
            adapter_graph_warmed: HashMap::new(),
            adapter_graph_failed: HashMap::new(),
            multi_cap: 0,
            m_mask_ids: None,
            m_pos_ids: None,
            m_x: None,
            m_x_norm: None,
            m_xq: None,
            m_q: None,
            m_k: None,
            m_v: None,
            m_attn_out: None,
            m_proj_out: None,
            m_gate_up: None,
            m_mlp_act: None,
            m_h_out: None,
            m_gru_slots: None,
            m_gru_ih_slot: None,
            m_gru_sl_ids: None,
            m_gru_cur_tok: None,
            m_gru_prev_emb: None,
            m_gru_ih: None,
            m_gru_hh: None,
            m_gru_ga: None,
            m_gru_gb: None,
            m_gru_resid: None,
            m_gru_top2_ids: None,
            m_gru_top2_vals: None,
        })
    }

    pub fn has_gru_head(&self) -> bool {
        self.gru.is_some()
    }

    pub fn mode_label(&self) -> &'static str {
        if self.gru.is_some() {
            "dstreamer-gru"
        } else {
            "dstreamer"
        }
    }

    pub fn window_size(&self) -> usize {
        self.cfg.window_size
    }

    pub fn extra_kv_bytes(&self) -> usize {
        0
    }

    pub fn reset_suffix(&mut self) {
        self.suffix.reset();
        self.copy_mode_active = false;
    }

    pub fn configure_target(&self, target: &mut StandardLlm) -> Result<()> {
        if !self.cfg.tap_layers.is_empty() && self.tap_fc.is_some() {
            target.set_anchor_tap_layers(&self.cfg.tap_layers)?;
        }
        Ok(())
    }

    pub fn index_prompt(&mut self, prompt: &[i32], first_tok: i32) {
        self.suffix.reset();
        self.copy_mode_active = false;
        self.suffix.index_prompt(prompt);
        self.suffix.push(first_tok);
    }

    pub fn observe_tokens(&mut self, toks: &[i32]) {
        if toks.len() >= 8 {
            self.copy_mode_active = true;
        }
        self.suffix.extend(toks);
    }

    pub fn propose_suffix(&self, anchor_tok: i32, max_len: usize, min_suf: usize) -> Option<UBTreeProposal> {
        if !self.use_suffix {
            return None;
        }
        let cap = max_len.clamp(1, 159);
        let (mlen, mut suf) = self.suffix.match_local(cap)?;
        let min_m = if self.copy_mode_active { 2 } else { 4 };
        if mlen < min_m || suf.len() < min_suf.max(2) {
            return None;
        }
        let lim = if mlen == 2 {
            24
        } else if mlen == 3 {
            31
        } else {
            cap
        };
        if suf.len() > lim {
            suf.truncate(lim);
        }
        let n = 1 + suf.len();
        let mut tokens = Vec::with_capacity(n);
        tokens.push(anchor_tok);
        tokens.extend_from_slice(&suf);
        let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
        let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
        let anc: Vec<u64> = (0..n).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
        Some(UBTreeProposal { tokens, parents, depths, anc })
    }

    pub fn propose_suffix_adaptive(
        &mut self,
        anchor_tok: i32,
        corpus: Option<&SuffixCorpus>,
        stats: &AdaptiveSuffixStats,
        max_len: usize,
    ) -> Option<UBTreeProposal> {
        if !self.use_suffix {
            return None;
        }
        let cap = max_len.clamp(1, 159);
        let prompt_long = self.suffix.prompt_len() >= 64;
        if prompt_long || self.copy_mode_active {
            let allow_p2 = self.copy_mode_active || (prompt_long && self.suffix.prompt_len() <= 1024);
            let max_hits = if self.copy_mode_active { 12 } else { 2 };
            if let Some((mlen, is_fwd, mut suf)) = self.suffix.match_local_prompt(cap, allow_p2, max_hits) {
                if suf.len() >= 2 && (mlen >= 3 || allow_p2) {
                    let lim = if !is_fwd && mlen <= 3 {
                        3.min(cap)
                    } else if mlen == 2 {
                        if self.copy_mode_active { 47.min(cap) } else { 7.min(cap) }
                    } else if mlen == 3 {
                        if self.copy_mode_active { cap } else { 47.min(cap) }
                    } else {
                        cap
                    };
                    if suf.len() > lim {
                        suf.truncate(lim);
                    }
                    let n = 1 + suf.len();
                    let mut tokens = Vec::with_capacity(n);
                    tokens.push(anchor_tok);
                    tokens.extend_from_slice(&suf);
                    let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
                    let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
                    let anc: Vec<u64> = (0..n).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
                    return Some(UBTreeProposal { tokens, parents, depths, anc });
                }
            }
        }
        if let Some((mlen, mut suf)) = self.suffix.match_local(cap) {
            if mlen >= 4 && suf.len() >= 2 {
                let lim = if mlen == 4 { 24.min(cap) } else { cap };
                if suf.len() > lim {
                    suf.truncate(lim);
                }
                let n = 1 + suf.len();
                let mut tokens = Vec::with_capacity(n);
                tokens.push(anchor_tok);
                tokens.extend_from_slice(&suf);
                let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
                let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
                let anc: Vec<u64> = (0..n).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
                return Some(UBTreeProposal { tokens, parents, depths, anc });
            }
        }
        let draft = self.suffix.propose_adaptive(corpus, stats, cap, 4, 0.20, 2.2)?;
        let n = 1 + draft.tokens.len();
        let mut tokens = Vec::with_capacity(n);
        tokens.push(anchor_tok);
        tokens.extend_from_slice(&draft.tokens);
        let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
        let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
        let anc: Vec<u64> = (0..n).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
        Some(UBTreeProposal { tokens, parents, depths, anc })
    }

    pub fn try_graft_suffix(
        &self,
        prop: &mut UBTreeProposal,
        corpus: Option<&SuffixCorpus>,
        stats: &AdaptiveSuffixStats,
        avail_ctx: usize,
        max_total: usize,
    ) {
        if !self.use_suffix {
            return;
        }
        let cur_n = prop.tokens.len();
        if cur_n < 2 || cur_n >= max_total || avail_ctx <= cur_n + 2 {
            return;
        }
        let is_linear = prop.parents.iter().enumerate().all(|(i, &p)| p == i as i32 - 1);
        if !is_linear {
            return;
        }
        let max_add = max_total.saturating_sub(cur_n).min(avail_ctx.saturating_sub(cur_n + 1));
        if max_add < 2 {
            return;
        }
        let prompt_long = self.suffix.prompt_len() >= 64;
        if prompt_long || self.copy_mode_active {
            let mut best_graft: Option<(usize, usize, Vec<i32>)> = None;
            let draft_n = cur_n - 1;
            for j in 1..=draft_n {
                let keep_n = 1 + j;
                let max_add_j = max_total.saturating_sub(keep_n).min(avail_ctx.saturating_sub(keep_n + 1));
                if max_add_j < 2 {
                    continue;
                }
                if let Some((mlen, ext)) = self.suffix.match_after_tail_prompt(&prop.tokens[1..=j], max_add_j, false, 2) {
                    if mlen >= 4 && ext.len() >= 2 {
                        let better = match &best_graft {
                            None => true,
                            Some((_, prev_m, _)) => mlen > *prev_m,
                        };
                        if better {
                            best_graft = Some((keep_n, mlen, ext));
                        }
                    }
                }
            }
            if let Some((keep_n, _mlen, mut ext)) = best_graft {
                let max_add_j = max_total.saturating_sub(keep_n).min(avail_ctx.saturating_sub(keep_n + 1));
                if ext.len() > max_add_j {
                    ext.truncate(max_add_j);
                }
                prop.tokens.truncate(keep_n);
                prop.parents.truncate(keep_n);
                prop.depths.truncate(keep_n);
                prop.anc.truncate(keep_n);
                for tok in ext {
                    let idx = prop.tokens.len();
                    prop.tokens.push(tok);
                    prop.parents.push(idx as i32 - 1);
                    prop.depths.push(idx as i32);
                    prop.anc.push(if idx >= 63 { u64::MAX } else { (1u64 << (idx + 1)) - 1 });
                }
                return;
            }
        }
        if let Some(ext) = self.suffix.propose_graft(&prop.tokens[1..], corpus, stats, max_add, 4, 0.25, 2.2) {
            for tok in ext {
                let idx = prop.tokens.len();
                prop.tokens.push(tok);
                prop.parents.push(idx as i32 - 1);
                prop.depths.push(idx as i32);
                prop.anc.push(if idx >= 63 { u64::MAX } else { (1u64 << (idx + 1)) - 1 });
            }
        }
    }

    pub fn observe_suffix_verdict(&mut self, stats: &mut AdaptiveSuffixStats, num_accepted: usize) {
        if num_accepted >= 3 {
            self.copy_mode_active = true;
        }
        self.suffix.observe_prompt_verdict(num_accepted);
        self.suffix.observe_verdict(stats, num_accepted);
    }

    fn copy_small_h2d(buf: &mut DevBuf, bytes: &[u8], s: HipStream) -> Result<()> {
        #[cfg(target_os = "macos")]
        if unsafe { ops::rad_mtl_stream_idle(s) != 0 } {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.ptr as *mut u8, bytes.len());
            }
            return Ok(());
        }
        dev_copy_from(buf, bytes, Some(s))
    }

    fn enqueue_adapter_body(&self, s: HipStream, seq: usize, target: &StandardLlm, use_dpos: bool) -> Result<()> {
        let n_mask = self.cfg.n_mask;
        let h_i = self.n_embd as i32;
        let nm_i = n_mask as i32;
        let nqh_i = self.n_q_heads as i32;
        let nkvh_i = self.n_kv_heads as i32;
        let dh_i = self.head_dim as i32;
        let rank_i = self.mlp_rank as i32;
        let can_fuse_q8 = (!cfg!(target_os = "macos") || n_mask == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0;
        let max_qkv_b = if cfg!(target_os = "macos") { 16 } else { 8 };

        target.embed_tokens_into_dev_on(s, self.d_mask_ids.ptr as *const i32, self.x.ptr as *mut f32, n_mask)?;
        if let Some(ref se) = self.slot_embed {
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, self.x.ptr as *mut f32, se.ptr as *const f32, h_i, nm_i);
            }
        }
        if let (Some(ref an), Some(ref ap)) = (&self.anchor_norm, &self.anchor_proj) {
            let h_anc = target.seq_anchor_hidden_ptr(seq)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, h_anc, an.ptr as *const f32, self.x_norm.ptr as *mut f32, h_i, 1, self.rms_eps, 0.0);
            }
            ap.matmul(s, self.x_norm.ptr as *const f32, self.xq.ptr, self.proj_out.ptr as *mut f32, 1)?;
            unsafe {
                for m in 0..n_mask {
                    let dst = (self.h_out.ptr as *mut f32).add(m * self.n_embd) as *mut core::ffi::c_void;
                    rad_hip::hipMemcpyAsync(dst, self.proj_out.ptr, self.n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
                ops_ext::rad_llm_res_add_batch(s, self.x.ptr as *mut f32, self.h_out.ptr as *const f32, h_i, nm_i);
            }
        }
        if let (Some(ref tfc), Some(ref tn)) = (&self.tap_fc, &self.tap_norm) {
            let h_taps = target.seq_anchor_taps_ptr(seq)?;
            tfc.matmul(s, h_taps, self.xq.ptr, self.x_norm.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.x_norm.ptr as *const f32, tn.ptr as *const f32, self.proj_out.ptr as *mut f32, h_i, 1, self.rms_eps, 0.0);
                for m in 0..n_mask {
                    let dst = (self.h_out.ptr as *mut f32).add(m * self.n_embd) as *mut core::ffi::c_void;
                    rad_hip::hipMemcpyAsync(dst, self.proj_out.ptr, self.n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
                ops_ext::rad_llm_res_add_batch(s, self.x.ptr as *mut f32, self.h_out.ptr as *const f32, h_i, nm_i);
            }
        }
        let mut pending_delta = false;

        for l in &self.layers {
            let kv = target.target_kv_view(seq, l.target_layer_idx)?;
            let eff_win = match (self.cfg.attn_window, kv.swa_window) {
                (aw, sw) if aw > 0 && sw > 0 => (aw as i32).min(sw),
                (aw, _) if aw > 0 => aw as i32,
                (_, sw) => sw,
            };

            let attn_q8 = matches!(l.q_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let attn_fuse = if attn_q8 && can_fuse_q8 { 1 } else { 0 };
            let delta_in = if pending_delta { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s,
                    self.x.ptr as *mut f32,
                    delta_in,
                    std::ptr::null(),
                    l.input_layernorm.ptr as *const f32,
                    self.x_norm.ptr as *mut f32,
                    self.xq.ptr,
                    h_i,
                    nm_i,
                    self.rms_eps,
                    0.0,
                    attn_fuse,
                );
                if attn_q8 && attn_fuse == 0 {
                    ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq.ptr, h_i, nm_i);
                }
            }
            let mut qkv_done = false;
            if n_mask >= 2
                && n_mask <= max_qkv_b
                && matches!(l.q_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && l.q_proj.fmt == l.k_proj.fmt
                && l.q_proj.fmt == l.v_proj.fmt
                && l.q_proj.bias.is_none()
                && l.k_proj.bias.is_none()
                && l.v_proj.bias.is_none()
            {
                let k_arg = if l.q_proj.fmt == LinearFormat::Q8_0 { -(l.q_proj.n_in as i32) } else { l.q_proj.n_in as i32 };
                qkv_done = unsafe {
                    ops_ext::rad_llm_qkv_q4_b4(
                        s,
                        l.q_proj.w.ptr as *const u8,
                        l.k_proj.w.ptr as *const u8,
                        l.v_proj.w.ptr as *const u8,
                        self.xq.ptr,
                        self.q.ptr as *mut f32,
                        self.k.ptr as *mut f32,
                        self.v.ptr as *mut f32,
                        l.q_proj.n_out as i32,
                        l.k_proj.n_out as i32,
                        k_arg,
                        nm_i,
                    ) == 0
                };
            }
            if !qkv_done {
                l.q_proj.matmul_prequant(s, self.xq.ptr, self.x_norm.ptr as *const f32, self.q.ptr as *mut f32, n_mask)?;
                l.k_proj.matmul_prequant(s, self.xq.ptr, self.x_norm.ptr as *const f32, self.k.ptr as *mut f32, n_mask)?;
                l.v_proj.matmul_prequant(s, self.xq.ptr, self.x_norm.ptr as *const f32, self.v.ptr as *mut f32, n_mask)?;
            }

            let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    self.q.ptr as *mut f32,
                    self.k.ptr as *mut f32,
                    self.v.ptr as *const f32,
                    qn_ptr,
                    kn_ptr,
                    self.k.ptr as *mut u16,
                    self.v.ptr as *mut u16,
                    self.d_pos_ids.ptr as *const i32,
                    self.d_pos_ids.ptr as *const i32,
                    nm_i,
                    nqh_i,
                    nkvh_i,
                    dh_i,
                    kv.rope_dim,
                    kv.max_ctx as i32,
                    kv.rope_theta,
                    self.rms_eps,
                    kv.rope_neox,
                    0.0,
                    0,
                );
                let attn_rc = if kv.kv_tq_bits > 0 {
                    ops_ext::rad_dstreamer_attn_tq(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        kv.k_ptr as *const u32,
                        kv.v_ptr as *const u32,
                        self.attn_out.ptr as *mut f32,
                        kv.kv_len as i32,
                        nm_i,
                        nqh_i,
                        nkvh_i,
                        dh_i,
                        kv.max_ctx as i32,
                        eff_win,
                        kv.kv_tq_bits,
                    )
                } else if use_dpos {
                    ops_ext::rad_dstreamer_attn_f16_dpos(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        kv.k_ptr as *const u16,
                        kv.v_ptr as *const u16,
                        self.attn_out.ptr as *mut f32,
                        self.d_kv_len.ptr as *const i32,
                        nm_i,
                        nqh_i,
                        nkvh_i,
                        dh_i,
                        kv.max_ctx as i32,
                        eff_win,
                    )
                } else {
                    ops_ext::rad_dstreamer_attn_f16(
                        s,
                        self.q.ptr as *const f32,
                        self.k.ptr as *const f32,
                        self.v.ptr as *const f32,
                        kv.k_ptr as *const u16,
                        kv.v_ptr as *const u16,
                        self.attn_out.ptr as *mut f32,
                        kv.kv_len as i32,
                        nm_i,
                        nqh_i,
                        nkvh_i,
                        dh_i,
                        kv.max_ctx as i32,
                        eff_win,
                    )
                };
                if attn_rc != 0 {
                    bail!("dStreamer shared-KV attention kernel failed rc={attn_rc}");
                }
            }

            l.o_proj.matmul(s, self.attn_out.ptr as *const f32, self.xq.ptr, self.proj_out.ptr as *mut f32, n_mask)?;
            let mlp_q8 = matches!(l.gate_up_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let mlp_fuse = if mlp_q8 && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s,
                    self.x.ptr as *mut f32,
                    self.proj_out.ptr as *const f32,
                    std::ptr::null(),
                    l.post_attn_layernorm.ptr as *const f32,
                    self.x_norm.ptr as *mut f32,
                    self.xq.ptr,
                    h_i,
                    nm_i,
                    self.rms_eps,
                    0.0,
                    mlp_fuse,
                );
                if mlp_q8 && mlp_fuse == 0 {
                    ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq.ptr, h_i, nm_i);
                }
            }
            l.gate_up_proj.matmul_prequant(s, self.xq.ptr, self.x_norm.ptr as *const f32, self.gate_up.ptr as *mut f32, n_mask)?;
            let down_q8 = !cfg!(target_os = "macos") && matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            if down_q8 && (self.mlp_rank & 31) == 0 {
                unsafe {
                    ops_ext::rad_dstreamer_swiglu_q8(
                        s,
                        self.gate_up.ptr as *const f32,
                        std::ptr::null_mut(),
                        self.xq.ptr,
                        nm_i,
                        rank_i,
                    );
                }
                l.down_proj.matmul_prequant(s, self.xq.ptr, self.mlp_act.ptr as *const f32, self.proj_out.ptr as *mut f32, n_mask)?;
            } else {
                unsafe {
                    ops_ext::rad_dstreamer_swiglu_split(s, self.gate_up.ptr as *const f32, self.mlp_act.ptr as *mut f32, nm_i, rank_i);
                }
                l.down_proj.matmul(s, self.mlp_act.ptr as *const f32, self.xq.ptr, self.proj_out.ptr as *mut f32, n_mask)?;
            }
            pending_delta = true;
        }

        let final_delta = if pending_delta { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                s,
                self.x.ptr as *mut f32,
                final_delta,
                std::ptr::null(),
                self.adapter_norm.ptr as *const f32,
                self.h_out.ptr as *mut f32,
                std::ptr::null_mut(),
                h_i,
                nm_i,
                self.rms_eps,
                0.0,
                0,
            );
        }
        Ok(())
    }

    fn run_adapter_on_seq(&mut self, seq: usize, pending_tok: i32, target: &StandardLlm) -> Result<()> {
        let s = target.stream_handle();
        let n_mask = self.cfg.n_mask;
        let kv_len = target.seq_pos(seq);

        let mut mask_ids = vec![self.cfg.mask_id; n_mask];
        mask_ids[0] = pending_tok;
        let pos_ids: Vec<i32> = (0..n_mask).map(|i| (kv_len + i) as i32).collect();
        let kv_len_i32 = kv_len as i32;

        let mb = unsafe { std::slice::from_raw_parts(mask_ids.as_ptr() as *const u8, n_mask * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, n_mask * 4) };
        Self::copy_small_h2d(&mut self.d_mask_ids, mb, s)?;
        Self::copy_small_h2d(&mut self.d_pos_ids, pb, s)?;
        Self::copy_small_h2d(&mut self.d_kv_len, &kv_len_i32.to_le_bytes(), s)?;

        let all_f16 = self.layers.iter().all(|l| {
            target.target_kv_view(seq, l.target_layer_idx).map(|kv| kv.kv_tq_bits == 0).unwrap_or(false)
        });
        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        let key = (seq, n_mask);

        if !cfg!(target_os = "macos") && !no_graph && all_f16 {
            if let Some(g) = self.adapter_graphs.get(&key) {
                if g.launch_on(s).is_ok() {
                    return Ok(());
                }
            } else if !self.adapter_graph_failed.get(&key).copied().unwrap_or(false) {
                if self.adapter_graph_warmed.get(&key).copied().unwrap_or(false) {
                    unsafe { rad_hip::hipStreamSynchronize(s); }
                    let mut cap_err = false;
                    match unsafe {
                        CapturedGraph::capture(|gs| {
                            if self.enqueue_adapter_body(gs, seq, target, true).is_err() {
                                cap_err = true;
                            }
                        })
                    } {
                        Ok(g) if !cap_err => {
                            if g.launch_on(s).is_ok() {
                                self.adapter_graphs.insert(key, g);
                                return Ok(());
                            }
                            self.adapter_graph_failed.insert(key, true);
                        }
                        _ => {
                            self.adapter_graph_failed.insert(key, true);
                        }
                    }
                } else {
                    self.adapter_graph_warmed.insert(key, true);
                }
            }
        }

        self.enqueue_adapter_body(s, seq, target, all_f16)
    }

    pub fn run_adapter_features_host(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &StandardLlm,
    ) -> Result<Vec<f32>> {
        self.run_adapter_on_seq(seq, pending_tok, target)?;
        target.sync_stream();
        let mut out = vec![0.0f32; self.cfg.n_mask * self.n_embd];
        let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        dev_copy_to_host(&self.h_out, raw)?;
        Ok(out)
    }

    fn run_gru_token_shortlist(
        &mut self,
        pending_tok: i32,
        target: &mut StandardLlm,
        n_spec: usize,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let s = target.stream_handle();
        let h_dim = self.n_embd;
        let vocab = target.cfg.vocab_size as i32;
        let (w_q4, w_bf16, is_q4, softcap) = target
            .shortlist_lm_head_params(self.q4_draft_head.as_ref())
            .ok_or_else(|| anyhow!("shortlist lm_head unsupported"))?;
        let slot_feats = unsafe { (self.h_out.ptr as *const f32).add(h_dim) };
        let logits_ptr = target.lm_head_logits_into_tree_buf(self.q4_draft_head.as_ref(), slot_feats, n_spec)?;

        let gru = self.gru.as_mut().unwrap();
        let gh = gru.gru_hidden;
        let sl_m = gru.shortlist_m;
        unsafe {
            ops_ext::rad_dstreamer_shortlist_extract(
                s,
                logits_ptr,
                gru.d_shortlist_ids.ptr as *mut i32,
                vocab,
                n_spec as i32,
                sl_m as i32,
            );
        }
        gru.w_ih_slot.matmul(s, slot_feats, self.xq.ptr, gru.ih_slot_all.ptr as *mut f32, n_spec)?;
        Self::copy_small_h2d(&mut gru.d_prev_tok, &pending_tok.to_le_bytes(), s)?;

        for i in 0..n_spec {
            let prev_tok_ptr = if i == 0 {
                gru.d_prev_tok.ptr as *const i32
            } else {
                unsafe { (gru.d_top2_ids.ptr as *const i32).add((i - 1) * 2) }
            };
            target.embed_tokens_into_dev_on(s, prev_tok_ptr, gru.prev_emb.ptr as *mut f32, 1)?;
            gru.w_ih_emb.matmul(s, gru.prev_emb.ptr as *const f32, self.xq.ptr, gru.gru_ih.ptr as *mut f32, 1)?;
            let g_in_ptr = if i == 0 {
                std::ptr::null()
            } else {
                let ptr = unsafe { (gru.g_saved.ptr as *const f32).add((i - 1) * gh) };
                gru.w_hh.matmul(s, ptr, self.xq.ptr, gru.gru_hh.ptr as *mut f32, 1)?;
                ptr
            };
            let g_out_ptr = unsafe { (gru.g_saved.ptr as *mut f32).add(i * gh) };
            let ih_slot_i = unsafe { (gru.ih_slot_all.ptr as *const f32).add(i * 3 * gh) };
            unsafe {
                ops_ext::rad_dstreamer_gru_step_split(
                    s,
                    ih_slot_i,
                    gru.gru_ih.ptr as *const f32,
                    gru.gru_hh.ptr as *const f32,
                    gru.b_ih.ptr as *const f32,
                    gru.b_hh.ptr as *const f32,
                    g_in_ptr,
                    g_out_ptr,
                    1,
                    gh as i32,
                    if i > 0 { 1 } else { 0 },
                );
            }
            let slot_i = unsafe { (self.h_out.ptr as *const f32).add((1 + i) * h_dim) };
            gru.to_logit.matmul(s, g_out_ptr as *const f32, self.xq.ptr, gru.resid.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, gru.resid.ptr as *mut f32, slot_i, h_dim as i32, 1);
                if !cfg!(target_os = "macos") && is_q4 != 0 {
                    ops::rad_quantize_q8_1(s, gru.resid.ptr as *const f32, self.xq.ptr, h_dim as i32, 1);
                }
                let cids_i = (gru.d_shortlist_ids.ptr as *const i32).add(i * sl_m);
                let out_ids_i = (gru.d_top2_ids.ptr as *mut i32).add(i * 2);
                let out_vals_i = (gru.d_top2_vals.ptr as *mut f32).add(i * 2);
                ops_ext::rad_dstreamer_shortlist_lm_head(
                    s,
                    w_q4,
                    w_bf16,
                    is_q4,
                    gru.resid.ptr as *const f32,
                    self.xq.ptr,
                    cids_i,
                    out_ids_i,
                    out_vals_i,
                    1,
                    sl_m as i32,
                    h_dim as i32,
                    softcap,
                );
            }
        }
        target.sync_stream();
        let mut top2_ids = vec![0i32; n_spec * 2];
        let mut top2_vals = vec![0.0f32; n_spec * 2];
        let iraw = unsafe { std::slice::from_raw_parts_mut(top2_ids.as_mut_ptr() as *mut u8, top2_ids.len() * 4) };
        let vraw = unsafe { std::slice::from_raw_parts_mut(top2_vals.as_mut_ptr() as *mut u8, top2_vals.len() * 4) };
        dev_copy_to_host(&gru.d_top2_ids, iraw)?;
        dev_copy_to_host(&gru.d_top2_vals, vraw)?;
        Ok((top2_ids, top2_vals))
    }

    fn extend_gru_branch_shortlist(
        &mut self,
        start_slot: usize,
        branch_tok: i32,
        ext_len: usize,
        target: &mut StandardLlm,
    ) -> Result<Vec<i32>> {
        if ext_len == 0 {
            return Ok(Vec::new());
        }
        let s = target.stream_handle();
        let h_dim = self.n_embd;
        let (w_q4, w_bf16, is_q4, softcap) = target
            .shortlist_lm_head_params(self.q4_draft_head.as_ref())
            .ok_or_else(|| anyhow!("shortlist lm_head unsupported"))?;
        let gru = self.gru.as_mut().unwrap();
        let gh = gru.gru_hidden;
        let sl_m = gru.shortlist_m;
        Self::copy_small_h2d(&mut gru.d_branch_tok, &branch_tok.to_le_bytes(), s)?;

        let mut cur_is_a = true;
        for step in 0..ext_len {
            let slot_idx = start_slot + 1 + step;
            let prev_tok_ptr = if step == 0 {
                gru.d_branch_tok.ptr as *const i32
            } else {
                unsafe { (gru.d_branch_top2_ids.ptr as *const i32).add((step - 1) * 2) }
            };
            target.embed_tokens_into_dev_on(s, prev_tok_ptr, gru.prev_emb.ptr as *mut f32, 1)?;
            gru.w_ih_emb.matmul(s, gru.prev_emb.ptr as *const f32, self.xq.ptr, gru.gru_ih.ptr as *mut f32, 1)?;
            let (g_in_ptr, g_out_ptr) = if step == 0 {
                (unsafe { (gru.g_saved.ptr as *const f32).add(start_slot * gh) }, gru.g_a.ptr as *mut f32)
            } else if cur_is_a {
                (gru.g_a.ptr as *const f32, gru.g_b.ptr as *mut f32)
            } else {
                (gru.g_b.ptr as *const f32, gru.g_a.ptr as *mut f32)
            };
            gru.w_hh.matmul(s, g_in_ptr, self.xq.ptr, gru.gru_hh.ptr as *mut f32, 1)?;
            let ih_slot_i = unsafe { (gru.ih_slot_all.ptr as *const f32).add(slot_idx * 3 * gh) };
            unsafe {
                ops_ext::rad_dstreamer_gru_step_split(
                    s,
                    ih_slot_i,
                    gru.gru_ih.ptr as *const f32,
                    gru.gru_hh.ptr as *const f32,
                    gru.b_ih.ptr as *const f32,
                    gru.b_hh.ptr as *const f32,
                    g_in_ptr,
                    g_out_ptr,
                    1,
                    gh as i32,
                    1,
                );
            }
            if step > 0 {
                cur_is_a = !cur_is_a;
            }
            let slot_i = unsafe { (self.h_out.ptr as *const f32).add((1 + slot_idx) * h_dim) };
            gru.to_logit.matmul(s, g_out_ptr as *const f32, self.xq.ptr, gru.resid.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, gru.resid.ptr as *mut f32, slot_i, h_dim as i32, 1);
                if !cfg!(target_os = "macos") && is_q4 != 0 {
                    ops::rad_quantize_q8_1(s, gru.resid.ptr as *const f32, self.xq.ptr, h_dim as i32, 1);
                }
                let cids_i = (gru.d_shortlist_ids.ptr as *const i32).add(slot_idx * sl_m);
                let out_ids_i = (gru.d_branch_top2_ids.ptr as *mut i32).add(step * 2);
                let out_vals_i = (gru.d_branch_top2_vals.ptr as *mut f32).add(step * 2);
                ops_ext::rad_dstreamer_shortlist_lm_head(
                    s,
                    w_q4,
                    w_bf16,
                    is_q4,
                    gru.resid.ptr as *const f32,
                    self.xq.ptr,
                    cids_i,
                    out_ids_i,
                    out_vals_i,
                    1,
                    sl_m as i32,
                    h_dim as i32,
                    softcap,
                );
            }
        }
        target.sync_stream();
        let mut out_ids = vec![0i32; ext_len * 2];
        let iraw = unsafe { std::slice::from_raw_parts_mut(out_ids.as_mut_ptr() as *mut u8, out_ids.len() * 4) };
        dev_copy_to_host(&gru.d_branch_top2_ids, iraw)?;
        Ok((0..ext_len).map(|i| out_ids[i * 2]).collect())
    }

    pub fn draft_chain_seq(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &mut StandardLlm,
        max_k: Option<usize>,
    ) -> Result<Vec<i32>> {
        let eff_k = max_k.unwrap_or(self.cfg.window_size).clamp(1, self.cfg.n_mask);
        if eff_k <= 1 {
            return Ok(vec![pending_tok]);
        }
        let n_spec = eff_k - 1;
        self.run_adapter_on_seq(seq, pending_tok, target)?;
        let s = target.stream_handle();
        let h_dim = self.n_embd;

        if self.gru.is_none() {
            let slot_ptr = unsafe { (self.h_out.ptr as *const f32).add(h_dim) };
            let tail = if let Some(ref q4h) = self.q4_draft_head {
                target.lm_head_sample_with_q4(q4h, slot_ptr, n_spec, None)?
            } else {
                target.lm_head_sample_dev(slot_ptr, n_spec, None)?
            };
            let mut chain = Vec::with_capacity(eff_k);
            chain.push(pending_tok);
            chain.extend_from_slice(&tail);
            return Ok(chain);
        }

        let use_shortlist = self.gru.as_ref().map(|g| g.feedback == GruFeedbackMode::Token && g.shortlist_m > 0).unwrap_or(false)
            && target.shortlist_lm_head_params(self.q4_draft_head.as_ref()).is_some();
        if use_shortlist {
            let (top2_ids, _) = self.run_gru_token_shortlist(pending_tok, target, n_spec)?;
            let mut chain = Vec::with_capacity(eff_k);
            chain.push(pending_tok);
            for i in 0..n_spec {
                chain.push(top2_ids[i * 2]);
            }
            return Ok(chain);
        }

        let gru = self.gru.as_mut().unwrap();
        let gh = gru.gru_hidden;
        let slot_feats = unsafe { (self.h_out.ptr as *const f32).add(h_dim) };
        gru.w_ih_slot.matmul(s, slot_feats, self.xq.ptr, gru.ih_slot_all.ptr as *mut f32, n_spec)?;
        Self::copy_small_h2d(&mut gru.d_prev_tok, &pending_tok.to_le_bytes(), s)?;

        match gru.feedback {
            GruFeedbackMode::Token => {
                Self::copy_small_h2d(&mut gru.d_draft_toks, &pending_tok.to_le_bytes(), s)?;
                for i in 0..n_spec {
                    let prev_tok_ptr = unsafe { (gru.d_draft_toks.ptr as *const i32).add(i) };
                    target.embed_tokens_into_dev_on(s, prev_tok_ptr, gru.prev_emb.ptr as *mut f32, 1)?;
                    gru.w_ih_emb.matmul(s, gru.prev_emb.ptr as *const f32, self.xq.ptr, gru.gru_ih.ptr as *mut f32, 1)?;
                    let g_in_ptr = if i == 0 {
                        std::ptr::null()
                    } else {
                        let ptr = unsafe { (gru.g_saved.ptr as *const f32).add((i - 1) * gh) };
                        gru.w_hh.matmul(s, ptr, self.xq.ptr, gru.gru_hh.ptr as *mut f32, 1)?;
                        ptr
                    };
                    let g_out_ptr = unsafe { (gru.g_saved.ptr as *mut f32).add(i * gh) };
                    let ih_slot_i = unsafe { (gru.ih_slot_all.ptr as *const f32).add(i * 3 * gh) };
                    unsafe {
                        ops_ext::rad_dstreamer_gru_step_split(
                            s,
                            ih_slot_i,
                            gru.gru_ih.ptr as *const f32,
                            gru.gru_hh.ptr as *const f32,
                            gru.b_ih.ptr as *const f32,
                            gru.b_hh.ptr as *const f32,
                            g_in_ptr,
                            g_out_ptr,
                            1,
                            gh as i32,
                            if i > 0 { 1 } else { 0 },
                        );
                    }
                    let slot_i = unsafe { (self.h_out.ptr as *const f32).add((1 + i) * h_dim) };
                    gru.to_logit.matmul(s, g_out_ptr as *const f32, self.xq.ptr, gru.resid.ptr as *mut f32, 1)?;
                    unsafe {
                        ops_ext::rad_llm_res_add_batch(s, gru.resid.ptr as *mut f32, slot_i, h_dim as i32, 1);
                    }
                    let dst_tok = unsafe { (gru.d_draft_toks.ptr as *mut i32).add(1 + i) };
                    target.lm_head_sample_into_dev(
                        self.q4_draft_head.as_ref(),
                        gru.resid.ptr as *const f32,
                        None,
                        dst_tok,
                        None,
                        None,
                    )?;
                }
                target.sync_stream();
                let mut chain = vec![0i32; eff_k];
                let raw = unsafe { std::slice::from_raw_parts_mut(chain.as_mut_ptr() as *mut u8, eff_k * 4) };
                dev_copy_to_host(&gru.d_draft_toks, raw)?;
                Ok(chain)
            }
            GruFeedbackMode::Feature => {
                target.embed_tokens_into_dev_on(s, gru.d_prev_tok.ptr as *const i32, gru.prev_emb.ptr as *mut f32, 1)?;
                for i in 0..n_spec {
                    let prev_ptr = if i == 0 {
                        gru.prev_emb.ptr as *const f32
                    } else {
                        unsafe { (gru.feat_stack.ptr as *const f32).add((i - 1) * h_dim) }
                    };
                    gru.w_ih_emb.matmul(s, prev_ptr, self.xq.ptr, gru.gru_ih.ptr as *mut f32, 1)?;
                    let g_in_ptr = if i == 0 {
                        std::ptr::null()
                    } else {
                        let ptr = unsafe { (gru.g_saved.ptr as *const f32).add((i - 1) * gh) };
                        gru.w_hh.matmul(s, ptr, self.xq.ptr, gru.gru_hh.ptr as *mut f32, 1)?;
                        ptr
                    };
                    let g_out_ptr = unsafe { (gru.g_saved.ptr as *mut f32).add(i * gh) };
                    let ih_slot_i = unsafe { (gru.ih_slot_all.ptr as *const f32).add(i * 3 * gh) };
                    unsafe {
                        ops_ext::rad_dstreamer_gru_step_split(
                            s,
                            ih_slot_i,
                            gru.gru_ih.ptr as *const f32,
                            gru.gru_hh.ptr as *const f32,
                            gru.b_ih.ptr as *const f32,
                            gru.b_hh.ptr as *const f32,
                            g_in_ptr,
                            g_out_ptr,
                            1,
                            gh as i32,
                            if i > 0 { 1 } else { 0 },
                        );
                    }
                    let slot_i = unsafe { (self.h_out.ptr as *const f32).add((1 + i) * h_dim) };
                    let feat_i = unsafe { (gru.feat_stack.ptr as *mut f32).add(i * h_dim) };
                    gru.to_logit.matmul(s, g_out_ptr as *const f32, self.xq.ptr, feat_i, 1)?;
                    unsafe {
                        ops_ext::rad_llm_res_add_batch(s, feat_i, slot_i, h_dim as i32, 1);
                    }
                }
                let tail = if let Some(ref q4h) = self.q4_draft_head {
                    target.lm_head_sample_with_q4(q4h, gru.feat_stack.ptr as *const f32, n_spec, None)?
                } else {
                    target.lm_head_sample_dev(gru.feat_stack.ptr as *const f32, n_spec, None)?
                };
                let mut chain = Vec::with_capacity(eff_k);
                chain.push(pending_tok);
                chain.extend_from_slice(&tail);
                Ok(chain)
            }
        }
    }

    pub fn draft_tree_seq(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &mut StandardLlm,
        max_k: Option<usize>,
    ) -> Result<UBTreeProposal> {
        let tree_budget = max_k.unwrap_or(self.cfg.window_size).clamp(1, 63);
        let avail = target.slot_max_ctx(seq).saturating_sub(target.seq_pos(seq) + 1).max(1);
        let max_nodes = tree_budget.min(avail).min(63);
        if seq == 0 {
            let max_lin = if target.has_gdn() && cfg!(target_os = "macos") { 64 } else { 160 };
            let suf_cap = max_lin.min(avail).saturating_sub(1);
            if suf_cap >= 2 {
                if let Some(sp) = self.propose_suffix(pending_tok, suf_cap, 2) {
                    return Ok(sp);
                }
            }
        }
        let use_tree = std::env::var("RAD_DSTREAMER_TREE").map(|v| v != "0").unwrap_or(true);
        let use_par_tree = match std::env::var("RAD_DSTREAMER_PAR_TREE").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => target.cfg.n_expert == 0 && self.cfg.window_size <= 4,
        };
        let has_gru = self.gru.is_some();
        let has_shortlist = target.shortlist_lm_head_params(self.q4_draft_head.as_ref()).is_some();

        if use_tree && has_gru && has_shortlist && max_nodes >= 6 && self.gru.as_ref().map(|g| g.feedback == GruFeedbackMode::Token && g.shortlist_m > 0).unwrap_or(false) {
            let primary_k = if max_nodes >= 12 {
                (max_nodes - 5).min(self.cfg.n_mask)
            } else if max_nodes >= 8 {
                (max_nodes - 2).min(self.cfg.n_mask)
            } else {
                max_nodes.min(self.cfg.n_mask)
            };
            let n_spec = primary_k.saturating_sub(1);
            if n_spec >= 1 {
                self.run_adapter_on_seq(seq, pending_tok, target)?;
                let (top2_ids, top2_vals) = self.run_gru_token_shortlist(pending_tok, target, n_spec)?;
                let mut tokens = Vec::with_capacity(max_nodes);
                let mut parents = Vec::with_capacity(max_nodes);
                let mut depths = Vec::with_capacity(max_nodes);
                let mut anc = Vec::with_capacity(max_nodes);
                tokens.push(pending_tok);
                parents.push(-1);
                depths.push(0);
                anc.push(1u64);
                for i in 0..n_spec {
                    let idx = tokens.len();
                    let p = i as i32;
                    tokens.push(top2_ids[i * 2]);
                    parents.push(p);
                    depths.push((i + 1) as i32);
                    anc.push(anc[i] | (1u64 << idx));
                }
                let mut gaps: Vec<(f32, usize)> = (0..n_spec.min(4))
                    .map(|i| ((top2_vals[i * 2] - top2_vals[i * 2 + 1]).max(0.0), i))
                    .collect();
                gaps.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let mut branched_slots = Vec::new();
                if let Some(&(best_gap, best_slot)) = gaps.first() {
                    let alt_tok = top2_ids[best_slot * 2 + 1];
                    let spare = max_nodes.saturating_sub(tokens.len());
                    if best_gap < 3.5 && alt_tok != top2_ids[best_slot * 2] && spare >= 1 {
                        let b_root = tokens.len();
                        let p_idx = best_slot;
                        tokens.push(alt_tok);
                        parents.push(p_idx as i32);
                        depths.push((best_slot + 1) as i32);
                        anc.push(anc[p_idx] | (1u64 << b_root));
                        branched_slots.push(best_slot);
                        let max_ext = (n_spec.saturating_sub(best_slot + 1))
                            .min(spare.saturating_sub(1))
                            .min(3);
                        if max_ext > 0 {
                            if let Ok(ext_toks) = self.extend_gru_branch_shortlist(best_slot, alt_tok, max_ext, target) {
                                let mut prev_node = b_root;
                                for (k, &tk) in ext_toks.iter().enumerate() {
                                    if tokens.len() >= max_nodes {
                                        break;
                                    }
                                    let idx = tokens.len();
                                    tokens.push(tk);
                                    parents.push(prev_node as i32);
                                    depths.push((best_slot + 2 + k) as i32);
                                    anc.push(anc[prev_node] | (1u64 << idx));
                                    prev_node = idx;
                                }
                            }
                        }
                    }
                }
                for &(gap, slot_i) in &gaps {
                    if tokens.len() >= max_nodes {
                        break;
                    }
                    if branched_slots.contains(&slot_i) || gap >= 4.0 {
                        continue;
                    }
                    let alt_tok = top2_ids[slot_i * 2 + 1];
                    if alt_tok == top2_ids[slot_i * 2] {
                        continue;
                    }
                    let idx = tokens.len();
                    tokens.push(alt_tok);
                    parents.push(slot_i as i32);
                    depths.push((slot_i + 1) as i32);
                    anc.push(anc[slot_i] | (1u64 << idx));
                }
                return Ok(UBTreeProposal { tokens, parents, depths, anc });
            }
        }

        if use_par_tree && !has_gru && self.cfg.n_mask >= 3 && max_nodes >= 3 {
            let eff_k = self.cfg.window_size.min(self.cfg.n_mask).min(max_nodes);
            let n_spec = eff_k.saturating_sub(1);
            if n_spec >= 2 {
                self.run_adapter_on_seq(seq, pending_tok, target)?;
                let s = target.stream_handle();
                let h_dim = self.n_embd;
                let vocab = target.cfg.vocab_size as i32;
                let slot_feats = unsafe { (self.h_out.ptr as *const f32).add(h_dim) };
                let logits_ptr = target.lm_head_logits_into_tree_buf(self.q4_draft_head.as_ref(), slot_feats, n_spec)?;
                unsafe {
                    ops_ext::rad_dstreamer_shortlist_lm_head(
                        s,
                        std::ptr::null(),
                        std::ptr::null(),
                        3,
                        logits_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        self.d_par_top2_ids.ptr as *mut i32,
                        self.d_par_top2_vals.ptr as *mut f32,
                        n_spec as i32,
                        0,
                        vocab,
                        0.0,
                    );
                }
                target.sync_stream();
                let mut top2_ids = vec![0i32; n_spec * 2];
                let mut top2_vals = vec![0.0f32; n_spec * 2];
                let iraw = unsafe { std::slice::from_raw_parts_mut(top2_ids.as_mut_ptr() as *mut u8, top2_ids.len() * 4) };
                let vraw = unsafe { std::slice::from_raw_parts_mut(top2_vals.as_mut_ptr() as *mut u8, top2_vals.len() * 4) };
                dev_copy_to_host(&self.d_par_top2_ids, iraw)?;
                dev_copy_to_host(&self.d_par_top2_vals, vraw)?;
                let mut tokens = Vec::with_capacity(eff_k + 2);
                let mut parents = Vec::with_capacity(eff_k + 2);
                let mut depths = Vec::with_capacity(eff_k + 2);
                let mut anc = Vec::with_capacity(eff_k + 2);
                tokens.push(pending_tok);
                parents.push(-1);
                depths.push(0);
                anc.push(1u64);
                for i in 0..n_spec {
                    let idx = tokens.len();
                    tokens.push(top2_ids[i * 2]);
                    parents.push(i as i32);
                    depths.push((i + 1) as i32);
                    anc.push(anc[i] | (1u64 << idx));
                }
                let extra = if eff_k >= 6 { 3 } else { 2 };
                let max_par_nodes = (eff_k + extra).min(avail).min(63);
                let mut cand_slots: Vec<(f32, usize)> = (0..n_spec.min(4))
                    .map(|i| ((top2_vals[i * 2] - top2_vals[i * 2 + 1]).max(0.0), i))
                    .collect();
                cand_slots.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                for &(gap, i) in &cand_slots {
                    if tokens.len() >= max_par_nodes {
                        break;
                    }
                    let alt = top2_ids[i * 2 + 1];
                    if gap < 3.0 && alt != top2_ids[i * 2] {
                        let idx = tokens.len();
                        tokens.push(alt);
                        parents.push(i as i32);
                        depths.push((i + 1) as i32);
                        anc.push(anc[i] | (1u64 << idx));
                    }
                }
                return Ok(UBTreeProposal { tokens, parents, depths, anc });
            }
        }

        let chain = self.draft_chain_seq(seq, pending_tok, target, Some(max_nodes))?;
        let k = chain.len();
        let parents: Vec<i32> = (0..k).map(|i| i as i32 - 1).collect();
        let depths: Vec<i32> = (0..k).map(|i| i as i32).collect();
        let anc: Vec<u64> = (0..k).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
        Ok(UBTreeProposal { tokens: chain, parents, depths, anc })
    }

    fn ensure_multi_bufs(&mut self, n_users: usize) -> Result<()> {
        if n_users <= self.multi_cap {
            return Ok(());
        }
        let cap = n_users.next_power_of_two().max(4);
        let tot = cap * self.cfg.n_mask;
        let q_dim = self.n_q_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let gh_max = self.gru.as_ref().map(|g| g.gru_hidden).unwrap_or(0);
        let tap_in = self.tap_fc.as_ref().map(|l| l.n_in).unwrap_or(0);
        let max_k = self.n_embd.max(q_dim).max(self.mlp_rank).max(gh_max).max(tap_in);
        let xq_row = ((max_k + 31) / 32) * 40;
        self.m_mask_ids = Some(dev_alloc(tot * 4)?);
        self.m_pos_ids = Some(dev_alloc(tot * 4)?);
        self.m_x = Some(dev_alloc(tot * self.n_embd * 4)?);
        self.m_x_norm = Some(dev_alloc(tot * self.n_embd * 4)?);
        self.m_xq = Some(dev_alloc(tot * xq_row.max(64))?);
        self.m_q = Some(dev_alloc(tot * q_dim * 4)?);
        self.m_k = Some(dev_alloc(tot * kv_dim * 4)?);
        self.m_v = Some(dev_alloc(tot * kv_dim * 4)?);
        self.m_attn_out = Some(dev_alloc(tot * q_dim * 4)?);
        self.m_proj_out = Some(dev_alloc(tot * self.n_embd * 4)?);
        self.m_gate_up = Some(dev_alloc(tot * 2 * self.mlp_rank * 4)?);
        self.m_mlp_act = Some(dev_alloc(tot * self.mlp_rank * 4)?);
        self.m_h_out = Some(dev_alloc(tot * self.n_embd * 4)?);
        if let Some(ref g) = self.gru {
            let n_spec = self.cfg.n_mask.saturating_sub(1).max(1);
            let gh = g.gru_hidden;
            let sl_m = g.shortlist_m.max(256);
            self.m_gru_slots = Some(dev_alloc(cap * n_spec * self.n_embd * 4)?);
            self.m_gru_ih_slot = Some(dev_alloc(cap * n_spec * 3 * gh * 4)?);
            self.m_gru_sl_ids = Some(dev_alloc(cap * n_spec * sl_m * 4)?);
            self.m_gru_cur_tok = Some(dev_alloc(cap * 4)?);
            self.m_gru_prev_emb = Some(dev_alloc(cap * self.n_embd * 4)?);
            self.m_gru_ih = Some(dev_alloc(cap * 3 * gh * 4)?);
            self.m_gru_hh = Some(dev_alloc(cap * 3 * gh * 4)?);
            self.m_gru_ga = Some(dev_alloc(cap * gh * 4)?);
            self.m_gru_gb = Some(dev_alloc(cap * gh * 4)?);
            self.m_gru_resid = Some(dev_alloc(cap * self.n_embd * 4)?);
            self.m_gru_top2_ids = Some(dev_alloc(cap * n_spec * 2 * 4)?);
            self.m_gru_top2_vals = Some(dev_alloc(cap * n_spec * 2 * 4)?);
        }
        self.multi_cap = cap;
        Ok(())
    }

    pub fn draft_multi(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        target: &mut StandardLlm,
        max_k: usize,
    ) -> Result<Vec<Vec<i32>>> {
        if seqs.len() != anchor_toks.len() {
            bail!("dStreamer draft_multi length mismatch");
        }
        let n_u = seqs.len();
        if n_u == 0 {
            return Ok(Vec::new());
        }
        let use_multi_gru_shortlist = n_u >= 2
            && self.gru.as_ref().map(|g| g.feedback == GruFeedbackMode::Token && g.shortlist_m > 0).unwrap_or(false)
            && target.shortlist_lm_head_params(self.q4_draft_head.as_ref()).is_some();
        if n_u == 1 || (self.gru.is_some() && !use_multi_gru_shortlist) {
            let mut chains = Vec::with_capacity(n_u);
            for (&sq, &tok) in seqs.iter().zip(anchor_toks.iter()) {
                let avail = target.slot_max_ctx(sq).saturating_sub(target.seq_pos(sq) + 2).max(1);
                let k = max_k.min(self.cfg.n_mask).min(avail).max(1);
                chains.push(self.draft_chain_seq(sq, tok, target, Some(k))?);
            }
            return Ok(chains);
        }

        self.ensure_multi_bufs(n_u)?;
        let s = target.stream_handle();
        let n_mask = self.cfg.n_mask;
        let tot = n_u * n_mask;
        let mut mask_ids = vec![self.cfg.mask_id; tot];
        let mut pos_ids = vec![0i32; tot];
        for (u, (&sq, &tok)) in seqs.iter().zip(anchor_toks.iter()).enumerate() {
            let kv_len = target.seq_pos(sq);
            mask_ids[u * n_mask] = tok;
            for i in 0..n_mask {
                pos_ids[u * n_mask + i] = (kv_len + i) as i32;
            }
        }
        let mb = unsafe { std::slice::from_raw_parts(mask_ids.as_ptr() as *const u8, tot * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, tot * 4) };
        Self::copy_small_h2d(self.m_mask_ids.as_mut().unwrap(), mb, s)?;
        Self::copy_small_h2d(self.m_pos_ids.as_mut().unwrap(), pb, s)?;

        let d_mask_p = self.m_mask_ids.as_ref().unwrap().ptr as *const i32;
        let d_pos_p = self.m_pos_ids.as_ref().unwrap().ptr as *const i32;
        let x_p = self.m_x.as_ref().unwrap().ptr as *mut f32;
        let x_norm_p = self.m_x_norm.as_ref().unwrap().ptr as *mut f32;
        let xq_p = self.m_xq.as_ref().unwrap().ptr;
        let q_p = self.m_q.as_ref().unwrap().ptr as *mut f32;
        let k_p = self.m_k.as_ref().unwrap().ptr as *mut f32;
        let v_p = self.m_v.as_ref().unwrap().ptr as *mut f32;
        let attn_p = self.m_attn_out.as_ref().unwrap().ptr as *mut f32;
        let proj_p = self.m_proj_out.as_ref().unwrap().ptr as *mut f32;
        let gu_p = self.m_gate_up.as_ref().unwrap().ptr as *mut f32;
        let act_p = self.m_mlp_act.as_ref().unwrap().ptr as *mut f32;
        let hout_p = self.m_h_out.as_ref().unwrap().ptr as *mut f32;

        target.embed_tokens_into_dev_on(s, d_mask_p, x_p, tot)?;

        let h_i = self.n_embd as i32;
        let tot_i = tot as i32;
        let nm_i = n_mask as i32;
        if let Some(ref se) = self.slot_embed {
            unsafe {
                for u in 0..n_u {
                    ops_ext::rad_llm_res_add_batch(s, x_p.add(u * n_mask * self.n_embd), se.ptr as *const f32, h_i, nm_i);
                }
            }
        }
        if let (Some(ref an), Some(ref ap)) = (&self.anchor_norm, &self.anchor_proj) {
            for (u, &sq) in seqs.iter().enumerate() {
                let h_anc = target.seq_anchor_hidden_ptr(sq)?;
                unsafe {
                    rad_hip::hipMemcpyAsync(
                        hout_p.add(u * self.n_embd) as *mut core::ffi::c_void,
                        h_anc as *const core::ffi::c_void,
                        self.n_embd * 4,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        s,
                    );
                }
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, hout_p as *const f32, an.ptr as *const f32, x_norm_p, h_i, n_u as i32, self.rms_eps, 0.0);
            }
            ap.matmul(s, x_norm_p as *const f32, xq_p, proj_p, n_u)?;
            unsafe {
                for u in 0..n_u {
                    let src = proj_p.add(u * self.n_embd) as *const core::ffi::c_void;
                    for m in 0..n_mask {
                        let dst = hout_p.add((u * n_mask + m) * self.n_embd) as *mut core::ffi::c_void;
                        rad_hip::hipMemcpyAsync(dst, src, self.n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                }
                ops_ext::rad_llm_res_add_batch(s, x_p, hout_p as *const f32, h_i, tot_i);
            }
        }
        if let (Some(ref tfc), Some(ref tn)) = (&self.tap_fc, &self.tap_norm) {
            for (u, &sq) in seqs.iter().enumerate() {
                let h_taps = target.seq_anchor_taps_ptr(sq)?;
                tfc.matmul(s, h_taps, xq_p, unsafe { x_norm_p.add(u * self.n_embd) }, 1)?;
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, x_norm_p as *const f32, tn.ptr as *const f32, proj_p, h_i, n_u as i32, self.rms_eps, 0.0);
                for u in 0..n_u {
                    let src = proj_p.add(u * self.n_embd) as *const core::ffi::c_void;
                    for m in 0..n_mask {
                        let dst = hout_p.add((u * n_mask + m) * self.n_embd) as *mut core::ffi::c_void;
                        rad_hip::hipMemcpyAsync(dst, src, self.n_embd * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                }
                ops_ext::rad_llm_res_add_batch(s, x_p, hout_p as *const f32, h_i, tot_i);
            }
        }
        let nqh_i = self.n_q_heads as i32;
        let nkvh_i = self.n_kv_heads as i32;
        let dh_i = self.head_dim as i32;
        let rank_i = self.mlp_rank as i32;
        let q_dim = self.n_q_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let can_fuse_q8 = !cfg!(target_os = "macos") && self.n_embd <= 8192 && (self.n_embd & 31) == 0;
        let max_qkv_b = if cfg!(target_os = "macos") { 256 } else { 8 };
        let mut pending_delta = false;

        for l in &self.layers {
            let attn_q8 = matches!(l.q_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let attn_fuse = if attn_q8 && can_fuse_q8 { 1 } else { 0 };
            let delta_in = if pending_delta { proj_p as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, delta_in, std::ptr::null(), l.input_layernorm.ptr as *const f32,
                    x_norm_p, xq_p, h_i, tot_i, self.rms_eps, 0.0, attn_fuse,
                );
                if attn_q8 && attn_fuse == 0 {
                    ops::rad_quantize_q8_1(s, x_norm_p as *const f32, xq_p, h_i, tot_i);
                }
            }
            let mut qkv_done = false;
            if tot >= 2
                && tot <= max_qkv_b
                && matches!(l.q_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && l.q_proj.fmt == l.k_proj.fmt
                && l.q_proj.fmt == l.v_proj.fmt
                && l.q_proj.bias.is_none()
                && l.k_proj.bias.is_none()
                && l.v_proj.bias.is_none()
            {
                let k_arg = if l.q_proj.fmt == LinearFormat::Q8_0 { -(l.q_proj.n_in as i32) } else { l.q_proj.n_in as i32 };
                qkv_done = unsafe {
                    ops_ext::rad_llm_qkv_q4_b4(
                        s,
                        l.q_proj.w.ptr as *const u8,
                        l.k_proj.w.ptr as *const u8,
                        l.v_proj.w.ptr as *const u8,
                        xq_p,
                        q_p,
                        k_p,
                        v_p,
                        l.q_proj.n_out as i32,
                        l.k_proj.n_out as i32,
                        k_arg,
                        tot_i,
                    ) == 0
                };
            }
            if !qkv_done {
                l.q_proj.matmul_prequant(s, xq_p, x_norm_p as *const f32, q_p, tot)?;
                l.k_proj.matmul_prequant(s, xq_p, x_norm_p as *const f32, k_p, tot)?;
                l.v_proj.matmul_prequant(s, xq_p, x_norm_p as *const f32, v_p, tot)?;
            }

            let kv0 = target.target_kv_view(seqs[0], l.target_layer_idx)?;
            let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s, q_p, k_p, v_p as *const f32, qn_ptr, kn_ptr, k_p as *mut u16, v_p as *mut u16,
                    d_pos_p, d_pos_p, tot_i, nqh_i, nkvh_i, dh_i, kv0.rope_dim, kv0.max_ctx as i32,
                    kv0.rope_theta, self.rms_eps, kv0.rope_neox, 0.0, 0,
                );
            }
            for (u, &sq) in seqs.iter().enumerate() {
                let kv = target.target_kv_view(sq, l.target_layer_idx)?;
                let eff_win = match (self.cfg.attn_window, kv.swa_window) {
                    (aw, sw) if aw > 0 && sw > 0 => (aw as i32).min(sw),
                    (aw, _) if aw > 0 => aw as i32,
                    (_, sw) => sw,
                };
                unsafe {
                    let qu = q_p.add(u * n_mask * q_dim) as *const f32;
                    let ku = k_p.add(u * n_mask * kv_dim) as *const f32;
                    let vu = v_p.add(u * n_mask * kv_dim) as *const f32;
                    let ou = attn_p.add(u * n_mask * q_dim);
                    let rc = if kv.kv_tq_bits > 0 {
                        ops_ext::rad_dstreamer_attn_tq(
                            s, qu, ku, vu, kv.k_ptr as *const u32, kv.v_ptr as *const u32,
                            ou, kv.kv_len as i32, nm_i, nqh_i, nkvh_i, dh_i, kv.max_ctx as i32, eff_win, kv.kv_tq_bits,
                        )
                    } else {
                        ops_ext::rad_dstreamer_attn_f16(
                            s, qu, ku, vu, kv.k_ptr as *const u16, kv.v_ptr as *const u16,
                            ou, kv.kv_len as i32, nm_i, nqh_i, nkvh_i, dh_i, kv.max_ctx as i32, eff_win,
                        )
                    };
                    if rc != 0 {
                        bail!("dStreamer multi shared-KV attention kernel failed rc={rc}");
                    }
                }
            }

            l.o_proj.matmul(s, attn_p as *const f32, xq_p, proj_p, tot)?;
            let mlp_q8 = matches!(l.gate_up_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let mlp_fuse = if mlp_q8 && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, proj_p as *const f32, std::ptr::null(), l.post_attn_layernorm.ptr as *const f32,
                    x_norm_p, xq_p, h_i, tot_i, self.rms_eps, 0.0, mlp_fuse,
                );
                if mlp_q8 && mlp_fuse == 0 {
                    ops::rad_quantize_q8_1(s, x_norm_p as *const f32, xq_p, h_i, tot_i);
                }
            }
            l.gate_up_proj.matmul_prequant(s, xq_p, x_norm_p as *const f32, gu_p, tot)?;
            let down_q8 = !cfg!(target_os = "macos") && matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            if down_q8 && (self.mlp_rank & 31) == 0 {
                unsafe {
                    ops_ext::rad_dstreamer_swiglu_q8(s, gu_p as *const f32, std::ptr::null_mut(), xq_p, tot_i, rank_i);
                }
                l.down_proj.matmul_prequant(s, xq_p, act_p as *const f32, proj_p, tot)?;
            } else {
                unsafe {
                    ops_ext::rad_dstreamer_swiglu_split(s, gu_p as *const f32, act_p, tot_i, rank_i);
                }
                l.down_proj.matmul(s, act_p as *const f32, xq_p, proj_p, tot)?;
            }
            pending_delta = true;
        }

        let final_delta = if pending_delta { proj_p as *const f32 } else { std::ptr::null() };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                s, x_p, final_delta, std::ptr::null(), self.adapter_norm.ptr as *const f32,
                hout_p, std::ptr::null_mut(), h_i, tot_i, self.rms_eps, 0.0, 0,
            );
        }

        if use_multi_gru_shortlist {
            let eff_k = max_k.min(n_mask).max(1);
            let n_spec = eff_k.saturating_sub(1);
            if n_spec == 0 {
                return Ok(anchor_toks.iter().map(|&t| vec![t]).collect());
            }
            let h_dim = self.n_embd;
            let vocab = target.cfg.vocab_size as i32;
            let (w_q4, w_bf16, is_q4, softcap) = target
                .shortlist_lm_head_params(self.q4_draft_head.as_ref())
                .ok_or_else(|| anyhow!("shortlist lm_head unsupported"))?;
            let slots_p = self.m_gru_slots.as_ref().unwrap().ptr as *mut f32;
            let ih_slot_p = self.m_gru_ih_slot.as_ref().unwrap().ptr as *mut f32;
            let sl_ids_p = self.m_gru_sl_ids.as_ref().unwrap().ptr as *mut i32;
            let cur_tok_p = self.m_gru_cur_tok.as_ref().unwrap().ptr as *mut i32;
            let prev_emb_p = self.m_gru_prev_emb.as_ref().unwrap().ptr as *mut f32;
            let gru_ih_p = self.m_gru_ih.as_ref().unwrap().ptr as *mut f32;
            let gru_hh_p = self.m_gru_hh.as_ref().unwrap().ptr as *mut f32;
            let ga_p = self.m_gru_ga.as_ref().unwrap().ptr as *mut f32;
            let gb_p = self.m_gru_gb.as_ref().unwrap().ptr as *mut f32;
            let resid_p = self.m_gru_resid.as_ref().unwrap().ptr as *mut f32;
            let top2_ids_p = self.m_gru_top2_ids.as_ref().unwrap().ptr as *mut i32;
            let top2_vals_p = self.m_gru_top2_vals.as_ref().unwrap().ptr as *mut f32;

            unsafe {
                for i in 0..n_spec {
                    for u in 0..n_u {
                        let src = hout_p.add((u * n_mask + 1 + i) * h_dim) as *const core::ffi::c_void;
                        let dst = slots_p.add((i * n_u + u) * h_dim) as *mut core::ffi::c_void;
                        rad_hip::hipMemcpyAsync(dst, src, h_dim * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                }
            }
            let total_spec = n_spec * n_u;
            let logits_ptr = target.lm_head_logits_into_tree_buf(self.q4_draft_head.as_ref(), slots_p as *const f32, total_spec)?;
            let gru = self.gru.as_ref().unwrap();
            let gh = gru.gru_hidden;
            let sl_m = gru.shortlist_m;
            unsafe {
                ops_ext::rad_dstreamer_shortlist_extract(
                    s,
                    logits_ptr,
                    sl_ids_p,
                    vocab,
                    total_spec as i32,
                    sl_m as i32,
                );
            }
            gru.w_ih_slot.matmul(s, slots_p as *const f32, xq_p, ih_slot_p, total_spec)?;
            let ab = unsafe { std::slice::from_raw_parts(anchor_toks.as_ptr() as *const u8, n_u * 4) };
            Self::copy_small_h2d(self.m_gru_cur_tok.as_mut().unwrap(), ab, s)?;

            let gru = self.gru.as_ref().unwrap();
            let mut cur_a = true;
            for i in 0..n_spec {
                if i > 0 {
                    unsafe {
                        let prev_top2 = top2_ids_p.add((i - 1) * n_u * 2);
                        for u in 0..n_u {
                            rad_hip::hipMemcpyAsync(
                                cur_tok_p.add(u) as *mut core::ffi::c_void,
                                prev_top2.add(u * 2) as *const core::ffi::c_void,
                                4,
                                rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE,
                                s,
                            );
                        }
                    }
                }
                target.embed_tokens_into_dev_on(s, cur_tok_p as *const i32, prev_emb_p, n_u)?;
                gru.w_ih_emb.matmul(s, prev_emb_p as *const f32, xq_p, gru_ih_p, n_u)?;
                let (g_in_ptr, g_out_ptr) = if i == 0 {
                    (std::ptr::null(), ga_p)
                } else if cur_a {
                    (ga_p as *const f32, gb_p)
                } else {
                    (gb_p as *const f32, ga_p)
                };
                if i > 0 {
                    gru.w_hh.matmul(s, g_in_ptr, xq_p, gru_hh_p, n_u)?;
                    cur_a = !cur_a;
                }
                let ih_slot_i = unsafe { ih_slot_p.add(i * n_u * 3 * gh) as *const f32 };
                unsafe {
                    ops_ext::rad_dstreamer_gru_step_split(
                        s,
                        ih_slot_i,
                        gru_ih_p as *const f32,
                        gru_hh_p as *const f32,
                        gru.b_ih.ptr as *const f32,
                        gru.b_hh.ptr as *const f32,
                        g_in_ptr,
                        g_out_ptr,
                        n_u as i32,
                        gh as i32,
                        if i > 0 { 1 } else { 0 },
                    );
                }
                let slot_i = unsafe { slots_p.add(i * n_u * h_dim) as *const f32 };
                gru.to_logit.matmul(s, g_out_ptr as *const f32, xq_p, resid_p, n_u)?;
                unsafe {
                    ops_ext::rad_llm_res_add_batch(s, resid_p, slot_i, h_dim as i32, n_u as i32);
                    if !cfg!(target_os = "macos") && is_q4 != 0 {
                        ops::rad_quantize_q8_1(s, resid_p as *const f32, xq_p, h_dim as i32, n_u as i32);
                    }
                    let cids_i = sl_ids_p.add(i * n_u * sl_m) as *const i32;
                    let out_ids_i = top2_ids_p.add(i * n_u * 2);
                    let out_vals_i = top2_vals_p.add(i * n_u * 2);
                    ops_ext::rad_dstreamer_shortlist_lm_head(
                        s,
                        w_q4,
                        w_bf16,
                        is_q4,
                        resid_p as *const f32,
                        xq_p,
                        cids_i,
                        out_ids_i,
                        out_vals_i,
                        n_u as i32,
                        sl_m as i32,
                        h_dim as i32,
                        softcap,
                    );
                }
            }
            target.sync_stream();
            let mut host_top2 = vec![0i32; total_spec * 2];
            let hraw = unsafe { std::slice::from_raw_parts_mut(host_top2.as_mut_ptr() as *mut u8, host_top2.len() * 4) };
            dev_copy_to_host(self.m_gru_top2_ids.as_ref().unwrap(), hraw)?;
            let mut chains = Vec::with_capacity(n_u);
            for (u, (&sq, &anchor)) in seqs.iter().zip(anchor_toks.iter()).enumerate() {
                let avail = target.slot_max_ctx(sq).saturating_sub(target.seq_pos(sq) + 2).max(1);
                let k = eff_k.min(avail).max(1);
                let mut ch = Vec::with_capacity(k);
                ch.push(anchor);
                for i in 0..(k - 1) {
                    ch.push(host_top2[(i * n_u + u) * 2]);
                }
                chains.push(ch);
            }
            return Ok(chains);
        }

        let all_toks = if let Some(ref q4h) = self.q4_draft_head {
            target.lm_head_sample_with_q4(q4h, hout_p as *const f32, tot, None)?
        } else {
            target.lm_head_sample_dev(hout_p as *const f32, tot, None)?
        };
        let mut chains = Vec::with_capacity(n_u);
        for (u, (&sq, &anchor)) in seqs.iter().zip(anchor_toks.iter()).enumerate() {
            let avail = target.slot_max_ctx(sq).saturating_sub(target.seq_pos(sq) + 2).max(1);
            let k = max_k.min(n_mask).min(avail).max(1);
            let mut ch = Vec::with_capacity(k);
            ch.push(anchor);
            for j in 1..k {
                ch.push(all_toks[u * n_mask + j]);
            }
            chains.push(ch);
        }
        Ok(chains)
    }

    pub fn verify_and_commit_single(
        &mut self,
        target: &mut StandardLlm,
        pending_tok: i32,
        sample_cfg: Option<(f32, i32, f32, f32, u64)>,
        max_k: Option<usize>,
    ) -> Result<DStreamerVerifyResult> {
        let avail = target.max_ctx.saturating_sub(target.pos + 1);
        let eff_k = max_k.unwrap_or(self.cfg.window_size).min(self.cfg.n_mask).min(avail).max(1);
        let prop = self.draft_tree_seq(0, pending_tok, target, Some(eff_k))?;
        let preds = target.verify_ubtree_sampled(&prop.tokens, &prop.parents, &prop.depths, &prop.anc, &[], sample_cfg)?;
        let mut path: Vec<i32> = Vec::with_capacity(prop.tokens.len());
        let mut accepted: Vec<i32> = Vec::with_capacity(prop.tokens.len());
        let mut cur = 0usize;
        path.push(0);
        let next_pending;
        loop {
            accepted.push(prop.tokens[cur]);
            let pred = preds[cur];
            if let Some(ch) = (1..prop.tokens.len()).find(|&c| prop.parents[c] == cur as i32 && prop.tokens[c] == pred) {
                path.push(ch as i32);
                cur = ch;
            } else {
                next_pending = pred;
                break;
            }
        }
        target.commit_ubtree_async(&path)?;
        self.observe_tokens(&accepted[1..]);
        self.observe_tokens(&[next_pending]);
        Ok(DStreamerVerifyResult {
            accepted_tokens: accepted,
            next_pending,
            drafted: prop.tokens.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pt_loader::{f32_to_bf16_scalar, write_safetensors_bf16, PtArchive};
    use crate::safetensors::SafetensorsFile;

    #[test]
    fn test_default_depth_map_pure_and_hybrid() {
        let qwen3_layers: Vec<usize> = (0..36).collect();
        assert_eq!(default_depth_map_for_layers(8, &qwen3_layers), vec![0, 4, 8, 12, 16, 20, 24, 28]);
        assert_eq!(default_depth_map_for_layers(4, &qwen3_layers), vec![0, 9, 18, 27]);
        let hybrid_kv = vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
        assert_eq!(default_depth_map_for_layers(4, &hybrid_kv), vec![3, 11, 19, 27]);
    }

    #[test]
    fn test_verify_accept_chain_lossless() {
        assert_eq!(verify_accept_chain_greedy(&[10, 20, 30, 40], &[20, 30, 40, 50]), (4, 50));
        assert_eq!(verify_accept_chain_greedy(&[10, 20, 30, 40], &[20, 99, 40, 50]), (2, 99));
        assert_eq!(verify_accept_chain_greedy(&[10, 20, 30, 40], &[77, 30, 40, 50]), (1, 77));
        assert_eq!(verify_accept_chain_greedy(&[10], &[42]), (1, 42));
    }

    #[test]
    fn test_safetensors_bf16_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("rad_ds_st_{}.safetensors", std::process::id()));
        let vals = vec![1.0f32, -2.5, 0.25, 3.75, 0.0, -0.125];
        write_safetensors_bf16(&tmp, &[("w", &[2, 3], &vals)]).unwrap();
        let st = SafetensorsFile::open(&tmp).unwrap();
        let (info, bytes) = st.tensor_bytes("w").unwrap();
        assert_eq!(info.dtype, "BF16");
        assert_eq!(info.shape, vec![2, 3]);
        assert_eq!(bytes.len(), 12);
        for (i, &v) in vals.iter().enumerate() {
            let bits = (u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) as u32) << 16;
            let got = f32::from_bits(bits);
            assert!((got - v).abs() < 1e-2, "idx {i}: got {got} expected {v}");
        }
        let _ = std::fs::remove_file(&tmp);
    }

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in entries {
            let local_off = out.len() as u32;
            let nb = name.as_bytes();
            let sz = data.len() as u32;
            out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(data);

            cd.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_off = out.len() as u32;
        let cd_sz = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn test_pt_archive_pickle_v2_loader() {
        let mut pkl: Vec<u8> = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.push(b'X');
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        pkl.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
        push_str(&mut pkl, "model.adapter_norm.weight");
        pkl.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n");
        pkl.push(b'(');
        pkl.push(b'(');
        push_str(&mut pkl, "storage");
        pkl.extend_from_slice(b"ctorch\nBFloat16Storage\n");
        push_str(&mut pkl, "0");
        push_str(&mut pkl, "cpu");
        pkl.extend_from_slice(&[b'K', 4, b't', b'Q']);
        pkl.extend_from_slice(&[b'K', 0]);
        pkl.extend_from_slice(&[b'K', 4, 0x85]);
        pkl.extend_from_slice(&[b'K', 1, 0x85]);
        pkl.push(0x89);
        pkl.extend_from_slice(b"ccollections\nOrderedDict\n)R");
        pkl.extend_from_slice(&[b't', b'R', b'u', b'.']);

        let vals = [1.5f32, -0.5, 2.0, 0.25];
        let mut raw = Vec::new();
        for &v in &vals {
            raw.extend_from_slice(&f32_to_bf16_scalar(v).to_le_bytes());
        }
        let zip_bytes = build_stored_zip(&[
            ("adapter/data.pkl", &pkl),
            ("adapter/data/0", &raw),
        ]);
        let tmp = std::env::temp_dir().join(format!("rad_ds_pt_{}.pt", std::process::id()));
        std::fs::write(&tmp, &zip_bytes).unwrap();
        let arch = PtArchive::open(&tmp).unwrap();
        let (shape, got) = arch.load_f32("model.adapter_norm.weight").unwrap();
        assert_eq!(shape, vec![4]);
        for (a, b) in vals.iter().zip(got.iter()) {
            assert!((a - b).abs() < 1e-3, "got {b} expected {a}");
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_gru_swiglu_concat_and_shared_kv_attn_kernels() {
        let g = 4usize;
        let ih = vec![0.1f32, -0.2, 0.3, 0.4, 0.5, -0.1, 0.2, -0.3, 0.2, 0.1, -0.4, 0.6];
        let hh = vec![-0.1f32, 0.3, -0.2, 0.1, -0.2, 0.4, -0.1, 0.2, 0.3, -0.2, 0.1, -0.5];
        let b_ih = vec![0.05f32; 3 * g];
        let b_hh = vec![-0.02f32; 3 * g];
        let g_in = vec![0.25f32, -0.5, 0.75, -0.1];

        let d_ih = upload_f32(&ih).unwrap();
        let d_hh = upload_f32(&hh).unwrap();
        let d_bih = upload_f32(&b_ih).unwrap();
        let d_bhh = upload_f32(&b_hh).unwrap();
        let d_gin = upload_f32(&g_in).unwrap();
        let d_gout = dev_alloc(g * 4).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_gru_step(
                    std::ptr::null_mut(),
                    d_ih.ptr as *const f32,
                    d_hh.ptr as *const f32,
                    d_bih.ptr as *const f32,
                    d_bhh.ptr as *const f32,
                    d_gin.ptr as *const f32,
                    d_gout.ptr as *mut f32,
                    1,
                    g as i32,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut gout = vec![0.0f32; g];
        let raw = unsafe { std::slice::from_raw_parts_mut(gout.as_mut_ptr() as *mut u8, g * 4) };
        dev_copy_to_host(&d_gout, raw).unwrap();
        for j in 0..g {
            let r = 1.0 / (1.0 + (-(ih[j] + b_ih[j] + hh[j] + b_hh[j])).exp());
            let z = 1.0 / (1.0 + (-(ih[g + j] + b_ih[g + j] + hh[g + j] + b_hh[g + j])).exp());
            let n = (ih[2 * g + j] + b_ih[2 * g + j] + r * (hh[2 * g + j] + b_hh[2 * g + j])).tanh();
            let expected = (1.0 - z) * n + z * g_in[j];
            assert!((gout[j] - expected).abs() < 1e-4, "gru[{j}]: got {} exp {}", gout[j], expected);
        }

        let gu = vec![1.0f32, -1.0, 2.0, 3.0, 0.5, -2.0];
        let d_gu = upload_f32(&gu).unwrap();
        let d_sw = dev_alloc(3 * 4).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_swiglu_split(
                    std::ptr::null_mut(),
                    d_gu.ptr as *const f32,
                    d_sw.ptr as *mut f32,
                    1,
                    3,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut sw = vec![0.0f32; 3];
        let sw_raw = unsafe { std::slice::from_raw_parts_mut(sw.as_mut_ptr() as *mut u8, 3 * 4) };
        dev_copy_to_host(&d_sw, sw_raw).unwrap();
        for j in 0..3 {
            let gv = gu[j];
            let exp = (gv / (1.0 + (-gv).exp())) * gu[3 + j];
            assert!((sw[j] - exp).abs() < 1e-4);
        }

        let a = vec![1.0f32, 2.0];
        let b = vec![3.0f32, 4.0, 5.0];
        let d_a = upload_f32(&a).unwrap();
        let d_b = upload_f32(&b).unwrap();
        let d_c = dev_alloc(5 * 4).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_concat_f32(
                    std::ptr::null_mut(),
                    d_a.ptr as *const f32,
                    d_b.ptr as *const f32,
                    d_c.ptr as *mut f32,
                    1,
                    2,
                    3,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut cat = vec![0.0f32; 5];
        let c_raw = unsafe { std::slice::from_raw_parts_mut(cat.as_mut_ptr() as *mut u8, 5 * 4) };
        dev_copy_to_host(&d_c, c_raw).unwrap();
        assert_eq!(cat, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
        let frac = (b >> 13) & 0x03FF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | (frac as u16)
        }
    }

    #[test]
    fn test_shared_kv_bidirectional_attn_f16() {
        let kv_len = 5usize;
        let blk_len = 3usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let dh = 8usize;
        let max_ctx = 8usize;
        let group = n_head / n_head_kv;
        let scale = 1.0f32 / (dh as f32).sqrt();

        let mut q = vec![0.0f32; blk_len * n_head * dh];
        let mut k_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        let mut v_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        let mut k_cache_f16 = vec![0u16; n_head_kv * max_ctx * dh];
        let mut v_cache_f16 = vec![0u16; n_head_kv * max_ctx * dh];

        for i in 0..q.len() {
            q[i] = ((i as f32 * 0.13).sin()) * 0.5;
        }
        for i in 0..k_blk.len() {
            k_blk[i] = ((i as f32 * 0.17).cos()) * 0.5;
            v_blk[i] = ((i as f32 * 0.23).sin()) * 0.7;
        }
        for pos in 0..kv_len {
            for kh in 0..n_head_kv {
                for d in 0..dh {
                    let idx = (pos * n_head_kv + kh) * dh + d;
                    k_cache_f16[idx] = f32_to_f16_bits(((idx as f32 * 0.19).sin()) * 0.6);
                    v_cache_f16[idx] = f32_to_f16_bits(((idx as f32 * 0.29).cos()) * 0.8);
                }
            }
        }

        let d_q = upload_f32(&q).unwrap();
        let d_kb = upload_f32(&k_blk).unwrap();
        let d_vb = upload_f32(&v_blk).unwrap();
        let kc_bytes = unsafe { std::slice::from_raw_parts(k_cache_f16.as_ptr() as *const u8, k_cache_f16.len() * 2) };
        let vc_bytes = unsafe { std::slice::from_raw_parts(v_cache_f16.as_ptr() as *const u8, v_cache_f16.len() * 2) };
        let d_kc = upload_bytes(kc_bytes).unwrap();
        let d_vc = upload_bytes(vc_bytes).unwrap();
        let d_out = dev_alloc(q.len() * 4).unwrap();

        for attn_window in [0i32, 3i32] {
            unsafe {
                assert_eq!(
                    ops_ext::rad_dstreamer_attn_f16(
                        std::ptr::null_mut(),
                        d_q.ptr as *const f32,
                        d_kb.ptr as *const f32,
                        d_vb.ptr as *const f32,
                        d_kc.ptr as *const u16,
                        d_vc.ptr as *const u16,
                        d_out.ptr as *mut f32,
                        kv_len as i32,
                        blk_len as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        dh as i32,
                        max_ctx as i32,
                        attn_window,
                    ),
                    0
                );
                rad_hip::hipStreamSynchronize(std::ptr::null_mut());
            }
            let mut got = vec![0.0f32; q.len()];
            let raw = unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) };
            dev_copy_to_host(&d_out, raw).unwrap();

            let lo = if attn_window > 0 && kv_len > attn_window as usize {
                kv_len - attn_window as usize
            } else {
                0
            };
            for t in 0..blk_len {
                for h in 0..n_head {
                    let kh = h / group;
                    let qh = &q[((t * n_head + h) * dh)..((t * n_head + h + 1) * dh)];
                    let mut scores = Vec::new();
                    let mut vs: Vec<Vec<f32>> = Vec::new();
                    for pos in lo..kv_len {
                        let base = (pos * n_head_kv + kh) * dh;
                        let mut dot = 0.0f32;
                        let mut vv = vec![0.0f32; dh];
                        for d in 0..dh {
                            let kv = crate::pt_loader::f16_to_f32_scalar(k_cache_f16[base + d]);
                            dot += qh[d] * kv;
                            vv[d] = crate::pt_loader::f16_to_f32_scalar(v_cache_f16[base + d]);
                        }
                        scores.push(dot * scale);
                        vs.push(vv);
                    }
                    for j in 0..blk_len {
                        let base = (j * n_head_kv + kh) * dh;
                        let mut dot = 0.0f32;
                        for d in 0..dh {
                            dot += qh[d] * k_blk[base + d];
                        }
                        scores.push(dot * scale);
                        vs.push(v_blk[base..base + dh].to_vec());
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..dh {
                        let mut exp_v = 0.0f32;
                        for (w, vv) in exps.iter().zip(vs.iter()) {
                            exp_v += (w / sum) * vv[d];
                        }
                        let got_v = got[(t * n_head + h) * dh + d];
                        assert!(
                            (got_v - exp_v).abs() < 2e-3,
                            "win={attn_window} t={t} h={h} d={d}: got {got_v} exp {exp_v}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_dstreamer_fused_kernels_and_shortlist() {
        let gh = 16usize;
        let ih_slot: Vec<f32> = (0..3 * gh).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
        let ih_emb: Vec<f32> = (0..3 * gh).map(|i| ((i as f32) * 0.17).cos() * 0.3).collect();
        let hh: Vec<f32> = (0..3 * gh).map(|i| ((i as f32) * 0.23).sin() * 0.25).collect();
        let b_ih: Vec<f32> = (0..3 * gh).map(|i| ((i as f32) * 0.05).cos() * 0.1).collect();
        let b_hh: Vec<f32> = (0..3 * gh).map(|i| ((i as f32) * 0.07).sin() * 0.1).collect();
        let g_in: Vec<f32> = (0..gh).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();

        let d_is = upload_f32(&ih_slot).unwrap();
        let d_ie = upload_f32(&ih_emb).unwrap();
        let d_hh = upload_f32(&hh).unwrap();
        let d_bih = upload_f32(&b_ih).unwrap();
        let d_bhh = upload_f32(&b_hh).unwrap();
        let d_gin = upload_f32(&g_in).unwrap();
        let d_gout = dev_alloc(gh * 4).unwrap();

        for has_hh in [0i32, 1i32] {
            unsafe {
                assert_eq!(
                    ops_ext::rad_dstreamer_gru_step_split(
                        std::ptr::null_mut(),
                        d_is.ptr as *const f32,
                        d_ie.ptr as *const f32,
                        d_hh.ptr as *const f32,
                        d_bih.ptr as *const f32,
                        d_bhh.ptr as *const f32,
                        d_gin.ptr as *const f32,
                        d_gout.ptr as *mut f32,
                        1,
                        gh as i32,
                        has_hh,
                    ),
                    0
                );
                rad_hip::hipStreamSynchronize(std::ptr::null_mut());
            }
            let mut got = vec![0.0f32; gh];
            let raw = unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) };
            dev_copy_to_host(&d_gout, raw).unwrap();
            for j in 0..gh {
                let ir = ih_slot[j] + ih_emb[j] + b_ih[j];
                let iz = ih_slot[gh + j] + ih_emb[gh + j] + b_ih[gh + j];
                let in_v = ih_slot[2 * gh + j] + ih_emb[2 * gh + j] + b_ih[2 * gh + j];
                let hr = b_hh[j] + if has_hh != 0 { hh[j] } else { 0.0 };
                let hz = b_hh[gh + j] + if has_hh != 0 { hh[gh + j] } else { 0.0 };
                let hn = b_hh[2 * gh + j] + if has_hh != 0 { hh[2 * gh + j] } else { 0.0 };
                let gi = if has_hh != 0 { g_in[j] } else { 0.0 };
                let r = 1.0f32 / (1.0f32 + (-(ir + hr)).exp());
                let z = 1.0f32 / (1.0f32 + (-(iz + hz)).exp());
                let n = (in_v + r * hn).tanh();
                let exp = (1.0f32 - z) * n + z * gi;
                assert!((got[j] - exp).abs() < 1e-4, "has_hh={has_hh} j={j}: got {} exp {exp}", got[j]);
            }
        }

        let rank = 64usize;
        let gate_up: Vec<f32> = (0..2 * rank).map(|i| ((i as f32) * 0.13).sin() * 1.2).collect();
        let d_gu = upload_f32(&gate_up).unwrap();
        let d_sw_f32 = dev_alloc(rank * 4).unwrap();
        let d_sw_q8 = dev_alloc((rank / 32) * 40).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_swiglu_q8(
                    std::ptr::null_mut(),
                    d_gu.ptr as *const f32,
                    d_sw_f32.ptr as *mut f32,
                    d_sw_q8.ptr,
                    1,
                    rank as i32,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut sw_got = vec![0.0f32; rank];
        let raw = unsafe { std::slice::from_raw_parts_mut(sw_got.as_mut_ptr() as *mut u8, sw_got.len() * 4) };
        dev_copy_to_host(&d_sw_f32, raw).unwrap();
        for j in 0..rank {
            let g = gate_up[j];
            let u = gate_up[rank + j];
            let exp = (g / (1.0f32 + (-g).exp())) * u;
            assert!((sw_got[j] - exp).abs() < 1e-4, "swiglu_q8 j={j}: got {} exp {exp}", sw_got[j]);
        }

        let vocab = 1024usize;
        let mut logits = vec![-1.0f32; vocab * 2];
        logits[37] = 9.5;
        logits[711] = 6.25;
        logits[vocab + 512] = 11.2;
        logits[vocab + 19] = 8.4;
        let d_logits = upload_f32(&logits).unwrap();
        let d_top2_ids = dev_alloc(4 * 4).unwrap();
        let d_top2_vals = dev_alloc(4 * 4).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_shortlist_lm_head(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    3,
                    d_logits.ptr as *const f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_top2_ids.ptr as *mut i32,
                    d_top2_vals.ptr as *mut f32,
                    2,
                    0,
                    vocab as i32,
                    0.0,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut t2i = vec![0i32; 4];
        let mut t2v = vec![0.0f32; 4];
        let iraw = unsafe { std::slice::from_raw_parts_mut(t2i.as_mut_ptr() as *mut u8, 16) };
        let vraw = unsafe { std::slice::from_raw_parts_mut(t2v.as_mut_ptr() as *mut u8, 16) };
        dev_copy_to_host(&d_top2_ids, iraw).unwrap();
        dev_copy_to_host(&d_top2_vals, vraw).unwrap();
        assert_eq!(t2i, vec![37, 711, 512, 19]);
        assert!((t2v[0] - 9.5).abs() < 1e-4);
        assert!((t2v[1] - 6.25).abs() < 1e-4);
        assert!((t2v[2] - 11.2).abs() < 1e-4);
        assert!((t2v[3] - 8.4).abs() < 1e-4);

        let n_cand = 64usize;
        let d_sl = dev_alloc(2 * n_cand * 4).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_shortlist_extract(
                    std::ptr::null_mut(),
                    d_logits.ptr as *const f32,
                    d_sl.ptr as *mut i32,
                    vocab as i32,
                    2,
                    n_cand as i32,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut sl_ids = vec![0i32; 2 * n_cand];
        let sraw = unsafe { std::slice::from_raw_parts_mut(sl_ids.as_mut_ptr() as *mut u8, sl_ids.len() * 4) };
        dev_copy_to_host(&d_sl, sraw).unwrap();
        assert!(sl_ids[..n_cand].contains(&37));
        assert!(sl_ids[..n_cand].contains(&711));
        assert!(sl_ids[n_cand..].contains(&512));
        assert!(sl_ids[n_cand..].contains(&19));

        let k_dim = 64usize;
        let mut w_bf16 = vec![0u16; vocab * k_dim];
        let x_f32: Vec<f32> = (0..k_dim).map(|d| if d % 2 == 0 { 1.0 } else { -0.5 }).collect();
        let set_row = |buf: &mut [u16], row: usize, val: f32| {
            let bits = (val.to_bits() >> 16) as u16;
            for d in 0..k_dim {
                buf[row * k_dim + d] = if d % 2 == 0 { bits } else { 0u16 };
            }
        };
        set_row(&mut w_bf16, 37, 2.0);
        set_row(&mut w_bf16, 711, 1.5);
        let wb_bytes = unsafe { std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2) };
        let d_wbf16 = upload_bytes(wb_bytes).unwrap();
        let d_xf = upload_f32(&x_f32).unwrap();
        let d_bf_ids = dev_alloc(8).unwrap();
        let d_bf_vals = dev_alloc(8).unwrap();
        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_shortlist_lm_head(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    d_wbf16.ptr as *const u16,
                    0,
                    d_xf.ptr as *const f32,
                    std::ptr::null(),
                    d_sl.ptr as *const i32,
                    d_bf_ids.ptr as *mut i32,
                    d_bf_vals.ptr as *mut f32,
                    1,
                    n_cand as i32,
                    k_dim as i32,
                    0.0,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut bfi = vec![0i32; 2];
        let mut bfv = vec![0.0f32; 2];
        let biraw = unsafe { std::slice::from_raw_parts_mut(bfi.as_mut_ptr() as *mut u8, 8) };
        let bvraw = unsafe { std::slice::from_raw_parts_mut(bfv.as_mut_ptr() as *mut u8, 8) };
        dev_copy_to_host(&d_bf_ids, biraw).unwrap();
        dev_copy_to_host(&d_bf_vals, bvraw).unwrap();
        assert_eq!(bfi, vec![37, 711]);
        assert!((bfv[0] - 64.0).abs() < 1e-2);
        assert!((bfv[1] - 48.0).abs() < 1e-2);
    }

    #[test]
    fn test_shared_kv_bidirectional_attn_f16_d256() {
        let kv_len = 12usize;
        let blk_len = 8usize;
        let n_head = 8usize;
        let n_head_kv = 2usize;
        let dh = 256usize;
        let max_ctx = 32usize;
        let group = n_head / n_head_kv;
        let scale = 1.0f32 / (dh as f32).sqrt();

        let mut q = vec![0.0f32; blk_len * n_head * dh];
        let mut k_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        let mut v_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        let mut k_cache_f16 = vec![0u16; max_ctx * n_head_kv * dh];
        let mut v_cache_f16 = vec![0u16; max_ctx * n_head_kv * dh];

        for i in 0..q.len() {
            q[i] = ((i as f32 * 0.07).sin()) * 0.4;
        }
        for i in 0..k_blk.len() {
            k_blk[i] = ((i as f32 * 0.11).cos()) * 0.4;
            v_blk[i] = ((i as f32 * 0.13).sin()) * 0.6;
        }
        for pos in 0..kv_len {
            for kh in 0..n_head_kv {
                for d in 0..dh {
                    let idx = (pos * n_head_kv + kh) * dh + d;
                    k_cache_f16[idx] = f32_to_f16_bits(((idx as f32 * 0.09).sin()) * 0.5);
                    v_cache_f16[idx] = f32_to_f16_bits(((idx as f32 * 0.17).cos()) * 0.7);
                }
            }
        }

        let d_q = upload_f32(&q).unwrap();
        let d_kb = upload_f32(&k_blk).unwrap();
        let d_vb = upload_f32(&v_blk).unwrap();
        let kc_bytes = unsafe { std::slice::from_raw_parts(k_cache_f16.as_ptr() as *const u8, k_cache_f16.len() * 2) };
        let vc_bytes = unsafe { std::slice::from_raw_parts(v_cache_f16.as_ptr() as *const u8, v_cache_f16.len() * 2) };
        let d_kc = upload_bytes(kc_bytes).unwrap();
        let d_vc = upload_bytes(vc_bytes).unwrap();
        let d_out = dev_alloc(q.len() * 4).unwrap();
        let d_kv_len = upload_bytes(&(kv_len as i32).to_le_bytes()).unwrap();

        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_attn_f16_dpos(
                    std::ptr::null_mut(),
                    d_q.ptr as *const f32,
                    d_kb.ptr as *const f32,
                    d_vb.ptr as *const f32,
                    d_kc.ptr as *const u16,
                    d_vc.ptr as *const u16,
                    d_out.ptr as *mut f32,
                    d_kv_len.ptr as *const i32,
                    blk_len as i32,
                    n_head as i32,
                    n_head_kv as i32,
                    dh as i32,
                    max_ctx as i32,
                    0,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut got = vec![0.0f32; q.len()];
        let raw = unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) };
        dev_copy_to_host(&d_out, raw).unwrap();

        for t in 0..blk_len {
            for h in 0..n_head {
                let kh = h / group;
                let qh = &q[((t * n_head + h) * dh)..((t * n_head + h + 1) * dh)];
                let mut scores = Vec::with_capacity(kv_len + blk_len);
                let mut vs: Vec<Vec<f32>> = Vec::with_capacity(kv_len + blk_len);
                for pos in 0..kv_len {
                    let base = (pos * n_head_kv + kh) * dh;
                    let mut dot = 0.0f32;
                    let mut vv = vec![0.0f32; dh];
                    for d in 0..dh {
                        dot += qh[d] * crate::pt_loader::f16_to_f32_scalar(k_cache_f16[base + d]);
                        vv[d] = crate::pt_loader::f16_to_f32_scalar(v_cache_f16[base + d]);
                    }
                    scores.push(dot * scale);
                    vs.push(vv);
                }
                for j in 0..blk_len {
                    let base = (j * n_head_kv + kh) * dh;
                    let mut dot = 0.0f32;
                    for d in 0..dh {
                        dot += qh[d] * k_blk[base + d];
                    }
                    scores.push(dot * scale);
                    vs.push(v_blk[base..base + dh].to_vec());
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..dh {
                    let mut exp_v = 0.0f32;
                    for (w, vv) in exps.iter().zip(vs.iter()) {
                        exp_v += (w / sum) * vv[d];
                    }
                    let got_v = got[(t * n_head + h) * dh + d];
                    assert!((got_v - exp_v).abs() < 2e-3, "d256 t={t} h={h} d={d}: got {got_v} exp {exp_v}");
                }
            }
        }
    }
}
