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
use crate::hybrid_drafter::{HybridArchProfile, HybridDrafter, HYBRID_MAX_DRAFT};
use crate::suffix_spec::{AdaptiveSuffixStats, SuffixCorpus, SuffixIndex};
use crate::ubtree::UBTreeProposal;
use crate::weights::{
    convert_bf16_host_to_gpu_q4, dev_alloc, dev_copy_from, dev_copy_to_host, upload_bytes,
    upload_f32, GpuLinear, LinearFormat, WeightSource,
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
    #[serde(default)]
    pub tap_ring_window: usize,
    #[serde(default)]
    pub head_dim: usize,
    #[serde(default)]
    pub kv_heads: usize,
    #[serde(default)]
    pub rope_theta: f32,
    #[serde(default)]
    pub conv_group_size: usize,
    #[serde(default)]
    pub causal_block: bool,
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

fn load_linear_q8_from_src(
    src: &WeightSourceKind,
    w_cands: &[&str],
    b_cands: &[&str],
) -> Result<GpuLinear> {
    let (shape, vals) = src.load_f32(w_cands)?;
    if shape.len() != 2 {
        bail!("expected 2D weight for {:?}, got {:?}", w_cands, shape);
    }
    let n_out = shape[0];
    let n_in = shape[1];
    let (w, fmt) = if (n_in & 31) == 0 {
        let q8 = crate::weights::dequant::quantize_f32_rows_to_q(&vals, false);
        (upload_bytes(&q8)?, LinearFormat::Q8_0)
    } else {
        let bf: Vec<u16> = vals.iter().map(|&v| f32_to_bf16_scalar(v)).collect();
        let bf16_bytes = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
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

fn load_linear_split_rows(
    src: &WeightSourceKind,
    w_cands: &[&str],
    b_cands: &[&str],
    use_q4: bool,
    split_row: usize,
) -> Result<(GpuLinear, GpuLinear)> {
    let (shape, bf16) = src.load_bf16(w_cands)?;
    if shape.len() != 2 || shape[0] != 2 * split_row {
        bail!("expected ({}, K) weight for {:?}, got {:?}", 2 * split_row, w_cands, shape);
    }
    let n_in = shape[1];
    let half_elems = split_row * n_in;
    let mk = |slice: &[u16]| -> Result<GpuLinear> {
        let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 2) };
        let (w, fmt) = if use_q4 && (n_in & 31) == 0 {
            (convert_bf16_host_to_gpu_q4(bytes, split_row, n_in)?, LinearFormat::Q4_0)
        } else {
            (upload_bytes(bytes)?, LinearFormat::Bf16)
        };
        Ok(GpuLinear {
            w,
            bias: None,
            fmt,
            n_out: split_row,
            n_in,
            lora: Vec::new(),
        })
    };
    if !b_cands.is_empty() && src.find_key(b_cands).is_some() {
        bail!("split_rows does not support bias");
    }
    Ok((mk(&bf16[..half_elems])?, mk(&bf16[half_elems..])?))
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
    gate_up_proj: Option<GpuLinear>,
    gate_proj: Option<GpuLinear>,
    up_proj: Option<GpuLinear>,
    down_proj: GpuLinear,
    attn_conv_proj: Option<GpuLinear>,
    attn_conv_base: Option<DevBuf>,
    mlp_conv_proj: Option<GpuLinear>,
    mlp_conv_base: Option<DevBuf>,
}

struct TapRingSlot {
    k_ring: Vec<DevBuf>,
    v_ring: Vec<DevBuf>,
    ring_len: usize,
}

struct TapRingScratch {
    cap_toks: usize,
    feats: DevBuf,
    proj: DevBuf,
    norm: DevBuf,
    xq: DevBuf,
    k: DevBuf,
    v: DevBuf,
    q_dummy: DevBuf,
    d_pos: DevBuf,
    d_kv_pos: DevBuf,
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

pub struct DStreamerRingSnap {
    pub ring_len: usize,
    pub k_layers: Vec<Vec<u8>>,
    pub v_layers: Vec<Vec<u8>>,
}

struct DsGammaDownshift {
    tier: u8,
    frames: u32,
    low_streak: u32,
    ema: f32,
    has_ema: bool,
    last_drafted: usize,
    enabled: bool,
}

impl DsGammaDownshift {
    fn new() -> Self {
        let enabled = std::env::var("RAD_GAMMA_DS").map(|v| v != "0").unwrap_or(true);
        Self {
            tier: 0,
            frames: 0,
            low_streak: 0,
            ema: 0.0,
            has_ema: false,
            last_drafted: 0,
            enabled,
        }
    }

    fn reset(&mut self) {
        self.tier = 0;
        self.frames = 0;
        self.low_streak = 0;
        self.ema = 0.0;
        self.has_ema = false;
        self.last_drafted = 0;
    }

    fn apply_flat(&mut self, proposed: usize, block_size: usize) -> usize {
        if !self.enabled {
            self.last_drafted = 0;
            return proposed;
        }
        let mid = if block_size <= 8 { 4 } else { 7 };
        let deep = if block_size <= 8 { 4 } else { 5 };
        let w = if proposed <= mid {
            proposed
        } else {
            match self.tier {
                1 => mid,
                2 => deep.min(mid),
                _ => proposed,
            }
        };
        self.last_drafted = w;
        w
    }

    fn observe(&mut self, accepted: usize, block_size: usize) {
        let drafted = self.last_drafted;
        self.last_drafted = 0;
        if !self.enabled || drafted == 0 {
            return;
        }
        let acc = accepted.min(drafted) as f32;
        self.frames = self.frames.saturating_add(1);
        let ema = if self.has_ema {
            self.ema + 0.3 * (acc - self.ema)
        } else {
            self.has_ema = true;
            acc
        };
        self.ema = ema;
        let snap_back = if block_size <= 8 { 2.45 } else { 2.60 };
        if accepted >= drafted || ema >= snap_back {
            self.tier = 0;
            self.low_streak = 0;
            return;
        }
        self.low_streak = if ema < 2.15 {
            self.low_streak.saturating_add(1)
        } else {
            0
        };
        self.tier = match self.tier {
            0 if self.frames >= 4 && self.low_streak >= 4 => if ema < 1.75 { 2 } else { 1 },
            1 if ema < 1.75 => 2,
            2 if ema >= 2.15 => 1,
            t => t,
        };
    }
}

struct DStreamerDf2Selector {
    hidden_proj: GpuLinear,
    pred_cb: DevBuf,
    succ_cb: DevBuf,
    h_proj: DevBuf,
    d_cand_ids: DevBuf,
    d_cand_vals: DevBuf,
    d_tree_pack: DevBuf,
    rank: usize,
    softcap: f32,
    evict_alpha: f32,
    tree_b: usize,
}

impl DStreamerDf2Selector {
    #[inline]
    fn best_b_ptr(&self) -> *mut i32 {
        self.d_tree_pack.ptr as *mut i32
    }
    #[inline]
    fn draft_toks_ptr(&self) -> *mut i32 {
        unsafe { (self.d_tree_pack.ptr as *mut u8).add(16) as *mut i32 }
    }
    #[inline]
    fn tree_parent_ptr(&self) -> *mut i32 {
        unsafe { (self.d_tree_pack.ptr as *mut u8).add(144) as *mut i32 }
    }
    #[inline]
    fn tree_depth_ptr(&self) -> *mut i32 {
        unsafe { (self.d_tree_pack.ptr as *mut u8).add(272) as *mut i32 }
    }
    #[inline]
    fn tree_anc32_ptr(&self) -> *mut u32 {
        unsafe { (self.d_tree_pack.ptr as *mut u8).add(400) as *mut u32 }
    }
}

fn load_bf16_vec_ds(src: &WeightSource, name: &str) -> Result<Vec<u16>> {
    if let WeightSource::Gguf(g, _, _) = src {
        if let Some(t) = g.tensors.get(name) {
            if t.ggml_type == 30 {
                if let Some(bytes) = g.tensor_bytes(name) {
                    let n = bytes.len() / 2;
                    let mut out = vec![0u16; n];
                    for i in 0..n {
                        out[i] = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    }
                    return Ok(out);
                }
            }
        }
    }
    let vals = src.load_f32(name)?;
    Ok(vals.into_iter().map(f32_to_bf16_scalar).collect())
}

fn load_bf16_dev_ds(src: &WeightSource, name: &str) -> Result<DevBuf> {
    if let WeightSource::Gguf(g, _, _) = src {
        if let Some(t) = g.tensors.get(name) {
            if t.ggml_type == 30 {
                if let Some(bytes) = g.tensor_bytes(name) {
                    return upload_bytes(bytes);
                }
            }
        }
    }
    let vals = src.load_f32(name)?;
    let bf: Vec<u16> = vals.iter().map(|&v| f32_to_bf16_scalar(v)).collect();
    let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
    upload_bytes(raw)
}

pub struct DStreamerDrafter {
    pub cfg: DStreamerConfig,
    pub n_embd: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub mlp_rank: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    layers: Vec<DStreamerAdapterLayer>,
    adapter_norm: DevBuf,
    anchor_norm: Option<DevBuf>,
    anchor_proj: Option<GpuLinear>,
    tap_fc: Option<GpuLinear>,
    tap_norm: Option<DevBuf>,
    slot_embed: Option<DevBuf>,
    gru: Option<DStreamerGruHead>,
    df2_selector: Option<DStreamerDf2Selector>,
    draft_vocab: Option<crate::mtp_policy::MtpDraftVocab>,
    draft_vocab_init: bool,
    ds_gamma: DsGammaDownshift,
    h_pin: Option<rad_hip::PinnedBuf>,
    df2_graphs: HashMap<(usize, usize, usize, usize), (usize, CapturedGraph)>,
    df2_graph_warmed: HashMap<(usize, usize, usize, usize), bool>,
    df2_graph_failed: HashMap<(usize, usize, usize, usize), bool>,
    inj_graphs: Vec<Option<CapturedGraph>>,
    inj_graph_warmed: Vec<bool>,
    inj_graph_failed: Vec<bool>,
    q4_draft_head: Option<GpuLinear>,
    ring_slots: Vec<TapRingSlot>,
    ring_inj: Option<TapRingScratch>,
    dyn_buf: Option<DevBuf>,
    x_conv: Option<DevBuf>,
    m_dyn_buf: Option<DevBuf>,
    m_x_conv: Option<DevBuf>,
    d_mask_ids: DevBuf,
    d_pos_ids: DevBuf,
    d_ring_kv_pos: DevBuf,
    d_causal_anc: DevBuf,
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
    d_scr_ids: DevBuf,
    d_scr_vals: DevBuf,
    suffix: SuffixIndex,
    hybrid: HybridDrafter,
    use_suffix: bool,
    copy_mode_active: bool,
    suffix_ramp_stage: usize,
    last_suffix_draft_len: usize,
    adapter_graphs: HashMap<(usize, usize), CapturedGraph>,
    adapter_graph_warmed: HashMap<(usize, usize), bool>,
    adapter_graph_failed: HashMap<(usize, usize), bool>,
    multi_cap: usize,
    m_mask_ids: Option<DevBuf>,
    m_pos_ids: Option<DevBuf>,
    m_ring_kv_pos: Option<DevBuf>,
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
    m_df2_h_pred: Option<DevBuf>,
    m_df2_xq_pred: Option<DevBuf>,
    m_df2_h_proj: Option<DevBuf>,
    m_df2_cand_ids: Option<DevBuf>,
    m_df2_cand_vals: Option<DevBuf>,
    m_df2_draft_toks: Option<DevBuf>,
    m_pk_meta: Option<DevBuf>,
    m_multi_ptrs: Option<DevBuf>,
    m_multi_ptrs_seqs: Vec<usize>,
    m_packed_graphs: Vec<(usize, usize, usize, CapturedGraph)>,
    m_packed_warmed: Vec<(usize, usize, usize)>,
    m_packed_failed: Vec<(usize, usize, usize)>,
    m_inj_meta: Option<DevBuf>,
    m_inj_graphs: Vec<(usize, usize, CapturedGraph)>,
    m_inj_warmed: Vec<(usize, usize)>,
    m_inj_failed: Vec<(usize, usize)>,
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
    fn is_dflash_gguf_or_hf(path: &Path) -> bool {
        if path.is_file() {
            if crate::weights::radfile::is_rad_file(path) {
                return true;
            }
            return path
                .extension()
                .and_then(|s| s.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
        }
        if !path.is_dir() {
            return false;
        }
        if path.join("adapter.pt").exists() || path.join("adapter.safetensors").exists() {
            return false;
        }
        let cfg_p = path.join("config.json");
        if !cfg_p.exists() {
            return false;
        }
        if let Ok(raw) = std::fs::read_to_string(&cfg_p) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if v.get("dflash_config").is_some()
                    || v.get("target_layer_ids").is_some()
                    || v.get("ubtree_config").is_some()
                {
                    return true;
                }
            }
        }
        false
    }

    fn load_from_dflash_weight_source(
        path: &Path,
        target: &StandardLlm,
        prefer_q4: bool,
    ) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let is_rad = src.is_rad();
        let is_gguf = src.is_gguf();
        let (
            model_name,
            n_adapter_layers,
            n_embd,
            adapter_q_heads,
            n_kv_heads,
            head_dim,
            adapter_mlp_rank,
            cfg_window,
            mask_id,
            tap_layers,
            causal_block,
            conv_group_size,
            rope_theta,
            rms_eps,
        ) = if let WeightSource::Rad(ref rad, _, _) = src {
            let dm = rad
                .draft_meta()
                .ok_or_else(|| anyhow!("no embedded DFlash drafter metadata in {}", path.display()))?;
            let conv_gs = rad
                .kv_int("draft.dflash_config.conv_group_size")
                .or_else(|| rad.kv_int("draft.conv_group_size"))
                .unwrap_or(16) as usize;
            let is_causal = rad.kv_bool("draft.is_causal").unwrap_or(false);
            let rope_theta = rad
                .kv_f64("draft.rope_theta")
                .or_else(|| rad.kv_f64("draft.rope_parameters.rope_theta"))
                .map(|v| v as f32)
                .filter(|&v| v > 0.0)
                .unwrap_or(target.cfg.rope_theta);
            let eps = rad
                .kv_f64("draft.rms_norm_eps")
                .map(|v| v as f32)
                .filter(|&v| v > 0.0)
                .unwrap_or(target.cfg.rms_eps);
            (
                Some(dm.arch),
                dm.n_layers,
                dm.n_embd,
                dm.n_head,
                dm.n_head_kv,
                dm.head_dim,
                dm.n_ff,
                dm.block_size,
                dm.mask_token_id,
                dm.target_layer_ids,
                is_causal,
                conv_gs,
                rope_theta,
                eps,
            )
        } else if let WeightSource::Gguf(ref g, _, _) = src {
            let p = g.kv_str("general.architecture").unwrap_or("dflash");
            let n_layers = g.kv_u64(&format!("{p}.block_count")).unwrap_or(5) as usize;
            let n_embd = g
                .kv_u64(&format!("{p}.embedding_length"))
                .map(|v| v as usize)
                .unwrap_or(target.cfg.n_embd);
            let n_head = g.kv_u64(&format!("{p}.attention.head_count")).unwrap_or(32) as usize;
            let n_head_kv = g.kv_u64(&format!("{p}.attention.head_count_kv")).unwrap_or(8) as usize;
            let dh = g
                .kv_u64(&format!("{p}.attention.key_length"))
                .map(|v| v as usize)
                .unwrap_or(n_embd / n_head.max(1));
            let n_ff = g
                .kv_u64(&format!("{p}.feed_forward_length"))
                .unwrap_or(n_embd as u64 * 3) as usize;
            let block_size = g.kv_u64(&format!("{p}.block_size")).unwrap_or(16) as usize;
            let mask_id = g
                .kv_u64("tokenizer.ggml.mask_token_id")
                .or_else(|| g.kv_u64(&format!("{p}.mask_token_id")))
                .map(|v| v as i32)
                .unwrap_or_else(|| {
                    if target.cfg.vocab_size == 202048 {
                        201818
                    } else {
                        (target.cfg.vocab_size as i32) - 1
                    }
                });
            let target_layer_ids: Vec<usize> = g
                .kv_u32_arr(&format!("{p}.target_layers"))
                .map(|a| a.into_iter().map(|v| (v as usize).saturating_sub(1)).collect())
                .unwrap_or_else(|| vec![1, 13, 25, 37, 49]);
            let is_causal = g.kv_bool(&format!("{p}.attention.causal")).unwrap_or(false);
            let conv_gs = g.kv_u64(&format!("{p}.conv_group_size")).unwrap_or(16) as usize;
            let rope_theta = g
                .kv_f32(&format!("{p}.rope.freq_base"))
                .filter(|&v| v > 0.0)
                .unwrap_or(target.cfg.rope_theta);
            let eps = g
                .kv_f32(&format!("{p}.attention.layer_norm_rms_epsilon"))
                .filter(|&v| v > 0.0)
                .unwrap_or(target.cfg.rms_eps);
            let name = g.kv_str("general.name").map(|s| s.to_string());
            (
                name,
                n_layers,
                n_embd,
                n_head,
                n_head_kv,
                dh,
                n_ff,
                block_size,
                mask_id,
                target_layer_ids,
                is_causal,
                conv_gs,
                rope_theta,
                eps,
            )
        } else {
            let cfg_path = if path.is_dir() {
                path.join("config.json")
            } else {
                path.parent().unwrap_or(Path::new(".")).join("config.json")
            };
            let cfg_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
            let df = &cfg_val["dflash_config"];
            let ubt = &cfg_val["ubtree_config"];
            let n_layers = cfg_val["num_hidden_layers"].as_u64().unwrap_or(5) as usize;
            let n_embd = cfg_val["hidden_size"]
                .as_u64()
                .map(|v| v as usize)
                .unwrap_or(target.cfg.n_embd);
            let n_head = cfg_val["num_attention_heads"].as_u64().unwrap_or(16) as usize;
            let n_head_kv = cfg_val["num_key_value_heads"].as_u64().unwrap_or(2) as usize;
            let dh = cfg_val["head_dim"].as_u64().unwrap_or((n_embd / n_head.max(1)) as u64) as usize;
            let n_ff = cfg_val["intermediate_size"].as_u64().unwrap_or(n_embd as u64 * 3) as usize;
            let block_size = cfg_val["block_size"]
                .as_u64()
                .or_else(|| df["block_size"].as_u64())
                .unwrap_or(8) as usize;
            let mask_id = df["mask_token_id"]
                .as_u64()
                .or_else(|| cfg_val["mask_token_id"].as_u64())
                .map(|v| v as i32)
                .unwrap_or((target.cfg.vocab_size as i32) - 1);
            let target_layer_ids: Vec<usize> = df["target_layer_ids"]
                .as_array()
                .or_else(|| cfg_val["target_layer_ids"].as_array())
                .or_else(|| ubt["target_layer_ids"].as_array())
                .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
                .unwrap_or_default();
            let is_causal = cfg_val["is_causal"].as_bool().unwrap_or(false);
            let conv_gs = df["conv_group_size"].as_u64().unwrap_or(16) as usize;
            let rope_theta = cfg_val["rope_theta"]
                .as_f64()
                .or_else(|| cfg_val["rope_parameters"]["rope_theta"].as_f64())
                .map(|v| v as f32)
                .filter(|&v| v > 0.0)
                .unwrap_or(target.cfg.rope_theta);
            let eps = cfg_val["rms_norm_eps"]
                .as_f64()
                .map(|v| v as f32)
                .filter(|&v| v > 0.0)
                .unwrap_or(target.cfg.rms_eps);
            let name = cfg_val["model_type"].as_str().map(|s| s.to_string());
            (
                name,
                n_layers,
                n_embd,
                n_head,
                n_head_kv,
                dh,
                n_ff,
                block_size,
                mask_id,
                target_layer_ids,
                is_causal,
                conv_gs,
                rope_theta,
                eps,
            )
        };

        if n_embd != target.cfg.n_embd {
            bail!(
                "dStreamer hidden_size ({n_embd}) does not match target model n_embd ({})",
                target.cfg.n_embd
            );
        }
        if adapter_q_heads == 0 || n_kv_heads == 0 || adapter_q_heads % n_kv_heads != 0 {
            bail!(
                "dStreamer q_heads ({adapter_q_heads}) must be a positive multiple of kv_heads ({n_kv_heads})"
            );
        }

        let default_ring_w = 2048usize;
        let tap_ring_window = std::env::var("RAD_DSTREAMER_RING_W")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_ring_w)
            .clamp(32, 4096);
        let env_k = std::env::var("RAD_DSTREAMER_K").ok().and_then(|s| s.parse::<usize>().ok());
        let n_mask = cfg_window.max(2);
        let default_k = if target.cfg.n_expert == 0 && target.cfg.n_embd >= 4096 {
            cfg_window.min(8)
        } else {
            cfg_window
        };
        let window_size = env_k.unwrap_or(default_k).clamp(2, n_mask);
        let use_q4 = match std::env::var("RAD_DSTREAMER_Q4").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => prefer_q4,
        };
        let lin_fmt = if use_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 };
        let aux_fmt = LinearFormat::Q8_0;
        let mut free_ds: usize = 0;
        let mut total_ds: usize = 0;
        let tight_ds_vram = unsafe { rad_hip::hipMemGetInfo(&mut free_ds, &mut total_ds) } == rad_hip::HIP_SUCCESS
            && total_ds > 0
            && total_ds <= (36usize << 30);
        let fc_is_q4_disk = match &src {
            WeightSource::Gguf(g, _, _) => g
                .tensors
                .get("fc.weight")
                .map(|t| matches!(t.ggml_type, 2 | 3 | 12 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23))
                .unwrap_or(false),
            _ => false,
        };
        let fc_fmt = match std::env::var("RAD_DSTREAMER_FC_FMT").ok().as_deref() {
            Some("q4") => LinearFormat::Q4_0,
            Some("q8") => LinearFormat::Q8_0,
            Some("bf16") => LinearFormat::Bf16,
            _ => if use_q4 && tight_ds_vram && (fc_is_q4_disk || n_embd >= 4096) {
                LinearFormat::Q4_0
            } else {
                LinearFormat::Q8_0
            },
        };

        let fc_name = if is_rad && src.has_tensor("dflash.fc.weight") {
            "dflash.fc.weight"
        } else {
            "fc.weight"
        };
        struct TtPreSupGuard(bool);
        impl Drop for TtPreSupGuard {
            fn drop(&mut self) {
                if self.0 {
                    rad_tenstorrent::resident::set_tt_suppress_legacy_upload(false);
                }
            }
        }
        let is_tt_native_pre = target.tt_qwen4.is_some() || target.tt_muse().is_some();
        if is_tt_native_pre {
            rad_tenstorrent::resident::set_tt_suppress_legacy_upload(true);
        }
        let _tt_pre_sup = TtPreSupGuard(is_tt_native_pre);
        let tap_fc = Some(src.load_linear_gpu(fc_name, None, fc_fmt)?);
        let tap_norm = Some(src.load_f32_dev_first(&[
            "dflash.hidden_norm.weight",
            "enc.output_norm.weight",
            "hidden_norm.weight",
        ])?);
        let adapter_norm = src.load_f32_dev_first(&[
            "dflash.norm.weight",
            "output_norm.weight",
            "norm.weight",
        ])?;
        let has_df2_sel = src.has_tensor("dflash.sel_proj.weight")
            || src.has_tensor("selector_hidden.weight")
            || src.has_tensor("candidate_selector.hidden_projection.weight");
        let default_tree_b = if target.has_gdn() && n_mask == 8 {
            8usize
        } else {
            0usize
        };
        let tree_b = std::env::var("RAD_DSTREAMER_TREE_B")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_tree_b);
        let force_df2_sel = std::env::var("RAD_DSTREAMER_SELECTOR").map(|v| v == "1").unwrap_or(false);
        let df2_selector = if has_df2_sel && (tree_b > 0 || force_df2_sel) {
            let (sh_n, sp_n, ss_n) = if src.has_tensor("dflash.sel_proj.weight") {
                ("dflash.sel_proj.weight", "dflash.sel_pred", "dflash.sel_succ")
            } else if src.has_tensor("selector_hidden.weight") {
                ("selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight")
            } else {
                (
                    "candidate_selector.hidden_projection.weight",
                    "candidate_selector.predecessor_codebook",
                    "candidate_selector.successor_codebook",
                )
            };
            let hidden_proj = src.load_linear_gpu(sh_n, None, LinearFormat::Q8_0)?;
            let rank = hidden_proj.n_out;
            let pred_cb = load_bf16_dev_ds(&src, sp_n)?;
            let succ_cb = load_bf16_dev_ds(&src, ss_n)?;
            let softcap = if let WeightSource::Gguf(ref g, _, _) = src {
                let p = g.kv_str("general.architecture").unwrap_or("dflash");
                g.kv_f32(&format!("{p}.final_logit_softcapping")).unwrap_or(0.0)
            } else {
                0.0
            };
            let evict_alpha = std::env::var("RAD_DSTREAMER_EVICT_ALPHA")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or_else(|| {
                    if tree_b > 0 {
                        1.0f32
                    } else if n_mask == 8 {
                        1.20f32
                    } else {
                        0.0f32
                    }
                });
            Some(DStreamerDf2Selector {
                hidden_proj,
                pred_cb,
                succ_cb,
                h_proj: dev_alloc(n_mask * rank * 4)?,
                d_cand_ids: dev_alloc(n_mask * 16 * 4)?,
                d_cand_vals: dev_alloc(n_mask * 16 * 4)?,
                d_tree_pack: dev_alloc(528)?,
                rank,
                softcap,
                evict_alpha,
                tree_b,
            })
        } else {
            None
        };

        struct TtL1Guard(bool);
        impl Drop for TtL1Guard {
            fn drop(&mut self) {
                if self.0 {
                    rad_tenstorrent::resident::set_l1_sram_mode(false);
                }
            }
        }
        struct TtSupGuard(bool);
        impl Drop for TtSupGuard {
            fn drop(&mut self) {
                if self.0 {
                    rad_tenstorrent::resident::set_tt_suppress_legacy_upload(false);
                }
            }
        }
        let use_tt_native = target.tt_qwen4.is_some() || target.tt_muse().is_some();
        if use_tt_native {
            rad_tenstorrent::resident::set_tt_suppress_legacy_upload(true);
        }
        let _tt_sup_guard = TtSupGuard(use_tt_native);
        let tt_l1_en = !use_tt_native
            && target.tt_muse().is_none()
            && target.cfg.n_embd <= 4096
            && rad_tenstorrent::resident::tt_resident_active()
            && std::env::var("RAD_TT_DSTREAMER_L1").map(|v| v != "0").unwrap_or(true);
        let l1_before = if tt_l1_en {
            rad_tenstorrent::resident::set_l1_sram_mode(true);
            rad_tenstorrent::resident::l1_bytes_allocated()
        } else {
            0
        };
        let _tt_l1_guard = TtL1Guard(tt_l1_en);

        let mut layers = Vec::with_capacity(n_adapter_layers);
        for i in 0..n_adapter_layers {
            let target_li = tap_layers.get(i).copied().unwrap_or(i);
            if is_gguf {
                let p = if is_rad && src.has_tensor(&format!("dflash.blk.{i}.attn_norm.weight")) {
                    format!("dflash.blk.{i}")
                } else {
                    format!("blk.{i}")
                };
                let q_norm = src.load_f32_dev(&format!("{p}.attn_q_norm.weight")).ok();
                let k_norm = src.load_f32_dev(&format!("{p}.attn_k_norm.weight")).ok();
                let attn_conv_base = src.load_f32_dev(&format!("{p}.attn_conv_base")).ok();
                let attn_conv_proj = if src.has_tensor(&format!("{p}.attn_conv_proj.weight")) {
                    Some(src.load_linear_gpu(&format!("{p}.attn_conv_proj.weight"), None, aux_fmt)?)
                } else {
                    None
                };
                let mlp_conv_base = src.load_f32_dev(&format!("{p}.ffn_conv_base")).ok();
                let mlp_conv_proj = if src.has_tensor(&format!("{p}.ffn_conv_proj.weight")) {
                    Some(src.load_linear_gpu(&format!("{p}.ffn_conv_proj.weight"), None, aux_fmt)?)
                } else {
                    None
                };
                let (gate_proj, up_proj) = if src.has_tensor(&format!("{p}.ffn_gate.weight")) {
                    (
                        Some(src.load_linear_gpu(&format!("{p}.ffn_gate.weight"), None, lin_fmt)?),
                        Some(src.load_linear_gpu(&format!("{p}.ffn_up.weight"), None, lin_fmt)?),
                    )
                } else {
                    let gu = format!("{p}.ffn_gate_up.weight");
                    let gu_shape = src.tensor_shape(&gu)?;
                    let half = gu_shape.first().copied().unwrap_or(adapter_mlp_rank * 2) / 2;
                    (
                        Some(src.load_linear_gpu_row_range(&gu, 0, half, lin_fmt)?),
                        Some(src.load_linear_gpu_row_range(&gu, half, half, lin_fmt)?),
                    )
                };
                layers.push(DStreamerAdapterLayer {
                    target_layer_idx: target_li,
                    input_layernorm: src.load_f32_dev(&format!("{p}.attn_norm.weight"))?,
                    post_attn_layernorm: src.load_f32_dev(&format!("{p}.ffn_norm.weight"))?,
                    q_norm,
                    k_norm,
                    q_proj: src.load_linear_gpu(&format!("{p}.attn_q.weight"), None, lin_fmt)?,
                    k_proj: src.load_linear_gpu(&format!("{p}.attn_k.weight"), None, lin_fmt)?,
                    v_proj: src.load_linear_gpu(&format!("{p}.attn_v.weight"), None, lin_fmt)?,
                    o_proj: src.load_linear_gpu(&format!("{p}.attn_output.weight"), None, lin_fmt)?,
                    gate_up_proj: None,
                    gate_proj,
                    up_proj,
                    down_proj: src.load_linear_gpu(&format!("{p}.ffn_down.weight"), None, lin_fmt)?,
                    attn_conv_proj,
                    attn_conv_base,
                    mlp_conv_proj,
                    mlp_conv_base,
                });
            } else {
                let p = format!("layers.{i}");
                let q_norm = src.load_f32_dev(&format!("{p}.self_attn.q_norm.weight")).ok();
                let k_norm = src.load_f32_dev(&format!("{p}.self_attn.k_norm.weight")).ok();
                let attn_conv_base = src.load_f32_dev(&format!("{p}.attention_conv.base_kernel")).ok();
                let attn_conv_proj = if src.has_tensor(&format!("{p}.attention_conv.kernel_projection.weight")) {
                    Some(src.load_linear_gpu(&format!("{p}.attention_conv.kernel_projection.weight"), None, aux_fmt)?)
                } else {
                    None
                };
                let mlp_conv_base = src.load_f32_dev(&format!("{p}.mlp_conv.base_kernel")).ok();
                let mlp_conv_proj = if src.has_tensor(&format!("{p}.mlp_conv.kernel_projection.weight")) {
                    Some(src.load_linear_gpu(&format!("{p}.mlp_conv.kernel_projection.weight"), None, aux_fmt)?)
                } else {
                    None
                };
                layers.push(DStreamerAdapterLayer {
                    target_layer_idx: target_li,
                    input_layernorm: src.load_f32_dev(&format!("{p}.input_layernorm.weight"))?,
                    post_attn_layernorm: src.load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))?,
                    q_norm,
                    k_norm,
                    q_proj: src.load_linear_gpu(&format!("{p}.self_attn.q_proj.weight"), None, lin_fmt)?,
                    k_proj: src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), None, lin_fmt)?,
                    v_proj: src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), None, lin_fmt)?,
                    o_proj: src.load_linear_gpu(&format!("{p}.self_attn.o_proj.weight"), None, lin_fmt)?,
                    gate_up_proj: None,
                    gate_proj: Some(src.load_linear_gpu(&format!("{p}.mlp.gate_proj.weight"), None, lin_fmt)?),
                    up_proj: Some(src.load_linear_gpu(&format!("{p}.mlp.up_proj.weight"), None, lin_fmt)?),
                    down_proj: src.load_linear_gpu(&format!("{p}.mlp.down_proj.weight"), None, lin_fmt)?,
                    attn_conv_proj,
                    attn_conv_base,
                    mlp_conv_proj,
                    mlp_conv_base,
                });
            }
        }

        drop(_tt_l1_guard);
        if let Some(ref tt) = target.tt_qwen4 {
            use rad_tenstorrent::qwen4_engine::{BhDenseSlot, BhVecSlot};
            let ds_bfp8 = std::env::var("RAD_TT_DS_BFP8").map(|v| v != "0").unwrap_or(true);
            let ds_mlp_bfp8 = std::env::var("RAD_TT_DS_MLP_BFP8").map(|v| v != "0").unwrap_or(ds_bfp8);
            let ds_down_l1 = !ds_mlp_bfp8;
            let fc_sh = src.tensor_shape(fc_name)?;
            let fc_v = src.load_f32(fc_name)?;
            tt.upload_dense_f32(0, BhDenseSlot::DsFc, &fc_v, fc_sh[0], fc_sh[1], ds_bfp8, false)
                .map_err(|e| anyhow!("{e}"))?;
            let hid_n_name = if src.has_tensor("dflash.hidden_norm.weight") {
                "dflash.hidden_norm.weight"
            } else if src.has_tensor("enc.output_norm.weight") {
                "enc.output_norm.weight"
            } else {
                "hidden_norm.weight"
            };
            let out_n_name = if src.has_tensor("dflash.norm.weight") {
                "dflash.norm.weight"
            } else if src.has_tensor("output_norm.weight") {
                "output_norm.weight"
            } else {
                "norm.weight"
            };
            tt.upload_vec(0, BhVecSlot::DsHidNorm, &src.load_f32(hid_n_name)?)
                .map_err(|e| anyhow!("{e}"))?;
            tt.upload_vec(0, BhVecSlot::DsOutNorm, &src.load_f32(out_n_name)?)
                .map_err(|e| anyhow!("{e}"))?;
            if has_df2_sel {
                let (sh_n, sp_n, ss_n) = if src.has_tensor("dflash.sel_proj.weight") {
                    ("dflash.sel_proj.weight", "dflash.sel_pred", "dflash.sel_succ")
                } else if src.has_tensor("selector_hidden.weight") {
                    ("selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight")
                } else {
                    (
                        "candidate_selector.hidden_projection.weight",
                        "candidate_selector.predecessor_codebook",
                        "candidate_selector.successor_codebook",
                    )
                };
                let sh_dim = src.tensor_shape(sh_n)?;
                let sh_v = src.load_f32(sh_n)?;
                tt.upload_dense_f32(0, BhDenseSlot::DsSelProj, &sh_v, sh_dim[0], sh_dim[1], ds_bfp8, true)
                    .map_err(|e| anyhow!("{e}"))?;
                let pred_bf16 = load_bf16_vec_ds(&src, sp_n)?;
                let succ_bf16 = load_bf16_vec_ds(&src, ss_n)?;
                let rank = sh_dim[0];
                let sel_vocab = pred_bf16.len() / rank.max(1);
                let sel_softcap = if let WeightSource::Gguf(ref g, _, _) = src {
                    let arch = g.kv_str("general.architecture").unwrap_or("dflash");
                    g.kv_f32(&format!("{arch}.final_logit_softcapping")).unwrap_or(0.0)
                } else {
                    0.0
                };
                tt.upload_ds_selector(&pred_bf16, &succ_bf16, sel_vocab, rank, sel_softcap)
                    .map_err(|e| anyhow!("{e}"))?;
            }
            for i in 0..n_adapter_layers {
                let li = i as i32;
                if is_gguf {
                    let p = if is_rad && src.has_tensor(&format!("dflash.blk.{i}.attn_norm.weight")) {
                        format!("dflash.blk.{i}")
                    } else {
                        format!("blk.{i}")
                    };
                    tt.upload_vec(li, BhVecSlot::DsInNorm, &src.load_f32(&format!("{p}.attn_norm.weight"))?)
                        .map_err(|e| anyhow!("{e}"))?;
                    tt.upload_vec(li, BhVecSlot::DsPostNorm, &src.load_f32(&format!("{p}.ffn_norm.weight"))?)
                        .map_err(|e| anyhow!("{e}"))?;
                    if src.has_tensor(&format!("{p}.attn_q_norm.weight")) {
                        tt.upload_vec(li, BhVecSlot::DsQNorm, &src.load_f32(&format!("{p}.attn_q_norm.weight"))?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attn_k_norm.weight")) {
                        tt.upload_vec(li, BhVecSlot::DsKNorm, &src.load_f32(&format!("{p}.attn_k_norm.weight"))?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    for (suffix, slot, use_bfp8, use_l1) in [
                        ("attn_q.weight", BhDenseSlot::DsQ, ds_bfp8, true),
                        ("attn_k.weight", BhDenseSlot::DsK, ds_bfp8, true),
                        ("attn_v.weight", BhDenseSlot::DsV, ds_bfp8, true),
                        ("attn_output.weight", BhDenseSlot::DsO, ds_bfp8, true),
                        ("ffn_down.weight", BhDenseSlot::DsDown, ds_mlp_bfp8, ds_down_l1),
                    ] {
                        let name = format!("{p}.{suffix}");
                        let sh = src.tensor_shape(&name)?;
                        let v = src.load_f32(&name)?;
                        tt.upload_dense_f32(li, slot, &v, sh[0], sh[1], use_bfp8, use_l1)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.ffn_gate.weight")) {
                        for (suffix, slot) in [
                            ("ffn_gate.weight", BhDenseSlot::DsGate),
                            ("ffn_up.weight", BhDenseSlot::DsUp),
                        ] {
                            let name = format!("{p}.{suffix}");
                            let sh = src.tensor_shape(&name)?;
                            let v = src.load_f32(&name)?;
                            tt.upload_dense_f32(li, slot, &v, sh[0], sh[1], ds_mlp_bfp8, false)
                                .map_err(|e| anyhow!("{e}"))?;
                        }
                    } else {
                        let gu_n = format!("{p}.ffn_gate_up.weight");
                        let sh = src.tensor_shape(&gu_n)?;
                        let half = sh[0] / 2;
                        let n_in = sh[1];
                        let all = src.load_f32(&gu_n)?;
                        tt.upload_dense_f32(li, BhDenseSlot::DsGate, &all[..half * n_in], half, n_in, ds_mlp_bfp8, false)
                            .map_err(|e| anyhow!("{e}"))?;
                        tt.upload_dense_f32(li, BhDenseSlot::DsUp, &all[half * n_in..sh[0] * n_in], half, n_in, ds_mlp_bfp8, false)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attn_conv_proj.weight")) {
                        let cn = format!("{p}.attn_conv_proj.weight");
                        let sh = src.tensor_shape(&cn)?;
                        let v = src.load_f32(&cn)?;
                        tt.upload_dense_f32(li, BhDenseSlot::DsConvProj, &v, sh[0], sh[1], ds_bfp8, true)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attn_conv_base")) {
                        let bn = format!("{p}.attn_conv_base");
                        tt.upload_vec(li, BhVecSlot::DsBaseKern, &src.load_f32(&bn)?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.ffn_conv_proj.weight")) {
                        let cn = format!("{p}.ffn_conv_proj.weight");
                        let sh = src.tensor_shape(&cn)?;
                        let v = src.load_f32(&cn)?;
                        tt.upload_dense_f32(li, BhDenseSlot::DsFfnConvProj, &v, sh[0], sh[1], ds_bfp8, true)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.ffn_conv_base")) {
                        let bn = format!("{p}.ffn_conv_base");
                        tt.upload_vec(li, BhVecSlot::DsFfnBaseKern, &src.load_f32(&bn)?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                } else {
                    let p = format!("layers.{i}");
                    tt.upload_vec(li, BhVecSlot::DsInNorm, &src.load_f32(&format!("{p}.input_layernorm.weight"))?)
                        .map_err(|e| anyhow!("{e}"))?;
                    tt.upload_vec(li, BhVecSlot::DsPostNorm, &src.load_f32(&format!("{p}.post_attention_layernorm.weight"))?)
                        .map_err(|e| anyhow!("{e}"))?;
                    if src.has_tensor(&format!("{p}.self_attn.q_norm.weight")) {
                        tt.upload_vec(li, BhVecSlot::DsQNorm, &src.load_f32(&format!("{p}.self_attn.q_norm.weight"))?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.self_attn.k_norm.weight")) {
                        tt.upload_vec(li, BhVecSlot::DsKNorm, &src.load_f32(&format!("{p}.self_attn.k_norm.weight"))?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    for (suffix, slot, use_bfp8, use_l1) in [
                        ("self_attn.q_proj.weight", BhDenseSlot::DsQ, ds_bfp8, true),
                        ("self_attn.k_proj.weight", BhDenseSlot::DsK, ds_bfp8, true),
                        ("self_attn.v_proj.weight", BhDenseSlot::DsV, ds_bfp8, true),
                        ("self_attn.o_proj.weight", BhDenseSlot::DsO, ds_bfp8, true),
                        ("mlp.gate_proj.weight", BhDenseSlot::DsGate, ds_mlp_bfp8, false),
                        ("mlp.up_proj.weight", BhDenseSlot::DsUp, ds_mlp_bfp8, false),
                        ("mlp.down_proj.weight", BhDenseSlot::DsDown, ds_mlp_bfp8, ds_down_l1),
                    ] {
                        let name = format!("{p}.{suffix}");
                        let sh = src.tensor_shape(&name)?;
                        let v = src.load_f32(&name)?;
                        tt.upload_dense_f32(li, slot, &v, sh[0], sh[1], use_bfp8, use_l1)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attention_conv.kernel_projection.weight")) {
                        let cn = format!("{p}.attention_conv.kernel_projection.weight");
                        let sh = src.tensor_shape(&cn)?;
                        let v = src.load_f32(&cn)?;
                        tt.upload_dense_f32(li, BhDenseSlot::DsConvProj, &v, sh[0], sh[1], ds_bfp8, true)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attention_conv.base_kernel")) {
                        let bn = format!("{p}.attention_conv.base_kernel");
                        tt.upload_vec(li, BhVecSlot::DsBaseKern, &src.load_f32(&bn)?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.mlp_conv.kernel_projection.weight")) {
                        let cn = format!("{p}.mlp_conv.kernel_projection.weight");
                        let sh = src.tensor_shape(&cn)?;
                        let v = src.load_f32(&cn)?;
                        tt.upload_dense_f32(li, BhDenseSlot::DsFfnConvProj, &v, sh[0], sh[1], ds_bfp8, true)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.mlp_conv.base_kernel")) {
                        let bn = format!("{p}.mlp_conv.base_kernel");
                        tt.upload_vec(li, BhVecSlot::DsFfnBaseKern, &src.load_f32(&bn)?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                }
            }
            let tap_i32: Vec<i32> = tap_layers.iter().map(|&x| x as i32).collect();
            tt.set_ds_causal(causal_block)
                .map_err(|e| anyhow!("{e}"))?;
            tt.finalize(true, n_adapter_layers, &tap_i32, window_size, conv_group_size, mask_id)
                .map_err(|e| anyhow!("{e}"))?;
            eprintln!(
                "rad-tt-qwen4: uploaded {n_adapter_layers} dStreamer adapter layers to L1 SRAM and finalized (k={window_size} taps={tap_layers:?})"
            );
        }
        if let Some(tt) = target.tt_muse() {
            use rad_tenstorrent::muse_engine::{MuseDenseSlot, MuseVecSlot};
            let ds_bfp8 = std::env::var("RAD_TT_DS_BFP8").map(|v| v == "1").unwrap_or(false);
            let ds_mlp_bfp8 = std::env::var("RAD_TT_DS_MLP_BFP8").map(|v| v == "1").unwrap_or(ds_bfp8);
            let fc_sh = src.tensor_shape(fc_name)?;
            let fc_v = src.load_f32(fc_name)?;
            tt.upload_dense_f32(0, MuseDenseSlot::DsFc, &fc_v, fc_sh[0], fc_sh[1], ds_bfp8, false)
                .map_err(|e| anyhow!("{e}"))?;
            let hid_n_name = if src.has_tensor("dflash.hidden_norm.weight") {
                "dflash.hidden_norm.weight"
            } else if src.has_tensor("enc.output_norm.weight") {
                "enc.output_norm.weight"
            } else {
                "hidden_norm.weight"
            };
            let out_n_name = if src.has_tensor("dflash.norm.weight") {
                "dflash.norm.weight"
            } else if src.has_tensor("output_norm.weight") {
                "output_norm.weight"
            } else {
                "norm.weight"
            };
            tt.upload_vec(0, MuseVecSlot::DsHidNorm, &src.load_f32(hid_n_name)?)
                .map_err(|e| anyhow!("{e}"))?;
            tt.upload_vec(0, MuseVecSlot::DsOutNorm, &src.load_f32(out_n_name)?)
                .map_err(|e| anyhow!("{e}"))?;
            if has_df2_sel {
                let (sh_n, sp_n, ss_n) = if src.has_tensor("dflash.sel_proj.weight") {
                    ("dflash.sel_proj.weight", "dflash.sel_pred", "dflash.sel_succ")
                } else if src.has_tensor("selector_hidden.weight") {
                    ("selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight")
                } else {
                    (
                        "candidate_selector.hidden_projection.weight",
                        "candidate_selector.predecessor_codebook",
                        "candidate_selector.successor_codebook",
                    )
                };
                let sh_dim = src.tensor_shape(sh_n)?;
                let sh_v = src.load_f32(sh_n)?;
                tt.upload_dense_f32(0, MuseDenseSlot::DsSelProj, &sh_v, sh_dim[0], sh_dim[1], true, false)
                    .map_err(|e| anyhow!("{e}"))?;
                let pred_bf16 = load_bf16_vec_ds(&src, sp_n)?;
                let succ_bf16 = load_bf16_vec_ds(&src, ss_n)?;
                let rank = sh_dim[0];
                let sel_vocab = pred_bf16.len() / rank.max(1);
                let sel_softcap = if let WeightSource::Gguf(ref g, _, _) = src {
                    let arch = g.kv_str("general.architecture").unwrap_or("dflash");
                    g.kv_f32(&format!("{arch}.final_logit_softcapping")).unwrap_or(0.0)
                } else {
                    0.0
                };
                tt.upload_ds_selector(&pred_bf16, &succ_bf16, sel_vocab, rank, sel_softcap)
                    .map_err(|e| anyhow!("{e}"))?;
            }
            for i in 0..n_adapter_layers {
                let li = i as i32;
                if is_gguf {
                    let p = if is_rad && src.has_tensor(&format!("dflash.blk.{i}.attn_norm.weight")) {
                        format!("dflash.blk.{i}")
                    } else {
                        format!("blk.{i}")
                    };
                    tt.upload_vec(li, MuseVecSlot::DsInNorm, &src.load_f32(&format!("{p}.attn_norm.weight"))?)
                        .map_err(|e| anyhow!("{e}"))?;
                    tt.upload_vec(li, MuseVecSlot::DsPostNorm, &src.load_f32(&format!("{p}.ffn_norm.weight"))?)
                        .map_err(|e| anyhow!("{e}"))?;
                    if src.has_tensor(&format!("{p}.attn_q_norm.weight")) {
                        tt.upload_vec(li, MuseVecSlot::DsQNorm, &src.load_f32(&format!("{p}.attn_q_norm.weight"))?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attn_k_norm.weight")) {
                        tt.upload_vec(li, MuseVecSlot::DsKNorm, &src.load_f32(&format!("{p}.attn_k_norm.weight"))?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    for (suffix, slot, use_bfp8) in [
                        ("attn_q.weight", MuseDenseSlot::DsQ, ds_bfp8),
                        ("attn_k.weight", MuseDenseSlot::DsK, ds_bfp8),
                        ("attn_v.weight", MuseDenseSlot::DsV, ds_bfp8),
                        ("attn_output.weight", MuseDenseSlot::DsO, ds_bfp8),
                        ("ffn_down.weight", MuseDenseSlot::DsDown, ds_mlp_bfp8),
                    ] {
                        let name = format!("{p}.{suffix}");
                        let sh = src.tensor_shape(&name)?;
                        let v = src.load_f32(&name)?;
                        tt.upload_dense_f32(li, slot, &v, sh[0], sh[1], use_bfp8, false)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.ffn_gate.weight")) {
                        for (suffix, slot) in [
                            ("ffn_gate.weight", MuseDenseSlot::DsGate),
                            ("ffn_up.weight", MuseDenseSlot::DsUp),
                        ] {
                            let name = format!("{p}.{suffix}");
                            let sh = src.tensor_shape(&name)?;
                            let v = src.load_f32(&name)?;
                            tt.upload_dense_f32(li, slot, &v, sh[0], sh[1], ds_mlp_bfp8, false)
                                .map_err(|e| anyhow!("{e}"))?;
                        }
                    } else {
                        let gu_n = format!("{p}.ffn_gate_up.weight");
                        let sh = src.tensor_shape(&gu_n)?;
                        let half = sh[0] / 2;
                        let n_in = sh[1];
                        let all = src.load_f32(&gu_n)?;
                        tt.upload_dense_f32(li, MuseDenseSlot::DsGate, &all[..half * n_in], half, n_in, ds_mlp_bfp8, false)
                            .map_err(|e| anyhow!("{e}"))?;
                        tt.upload_dense_f32(li, MuseDenseSlot::DsUp, &all[half * n_in..sh[0] * n_in], half, n_in, ds_mlp_bfp8, false)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attn_conv_proj.weight")) {
                        let cn = format!("{p}.attn_conv_proj.weight");
                        let sh = src.tensor_shape(&cn)?;
                        let v = src.load_f32(&cn)?;
                        tt.upload_dense_f32(li, MuseDenseSlot::DsConvProj, &v, sh[0], sh[1], true, false)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attn_conv_base")) {
                        let bn = format!("{p}.attn_conv_base");
                        tt.upload_vec(li, MuseVecSlot::DsBaseKern, &src.load_f32(&bn)?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.ffn_conv_proj.weight")) {
                        let cn = format!("{p}.ffn_conv_proj.weight");
                        let sh = src.tensor_shape(&cn)?;
                        let v = src.load_f32(&cn)?;
                        tt.upload_dense_f32(li, MuseDenseSlot::DsFfnConvProj, &v, sh[0], sh[1], true, false)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.ffn_conv_base")) {
                        let bn = format!("{p}.ffn_conv_base");
                        tt.upload_vec(li, MuseVecSlot::DsFfnBaseKern, &src.load_f32(&bn)?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                } else {
                    let p = format!("layers.{i}");
                    tt.upload_vec(li, MuseVecSlot::DsInNorm, &src.load_f32(&format!("{p}.input_layernorm.weight"))?)
                        .map_err(|e| anyhow!("{e}"))?;
                    tt.upload_vec(li, MuseVecSlot::DsPostNorm, &src.load_f32(&format!("{p}.post_attention_layernorm.weight"))?)
                        .map_err(|e| anyhow!("{e}"))?;
                    if src.has_tensor(&format!("{p}.self_attn.q_norm.weight")) {
                        tt.upload_vec(li, MuseVecSlot::DsQNorm, &src.load_f32(&format!("{p}.self_attn.q_norm.weight"))?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.self_attn.k_norm.weight")) {
                        tt.upload_vec(li, MuseVecSlot::DsKNorm, &src.load_f32(&format!("{p}.self_attn.k_norm.weight"))?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    for (suffix, slot, use_bfp8) in [
                        ("self_attn.q_proj.weight", MuseDenseSlot::DsQ, ds_bfp8),
                        ("self_attn.k_proj.weight", MuseDenseSlot::DsK, ds_bfp8),
                        ("self_attn.v_proj.weight", MuseDenseSlot::DsV, ds_bfp8),
                        ("self_attn.o_proj.weight", MuseDenseSlot::DsO, ds_bfp8),
                        ("mlp.gate_proj.weight", MuseDenseSlot::DsGate, ds_mlp_bfp8),
                        ("mlp.up_proj.weight", MuseDenseSlot::DsUp, ds_mlp_bfp8),
                        ("mlp.down_proj.weight", MuseDenseSlot::DsDown, ds_mlp_bfp8),
                    ] {
                        let name = format!("{p}.{suffix}");
                        let sh = src.tensor_shape(&name)?;
                        let v = src.load_f32(&name)?;
                        tt.upload_dense_f32(li, slot, &v, sh[0], sh[1], use_bfp8, false)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attention_conv.kernel_projection.weight")) {
                        let cn = format!("{p}.attention_conv.kernel_projection.weight");
                        let sh = src.tensor_shape(&cn)?;
                        let v = src.load_f32(&cn)?;
                        tt.upload_dense_f32(li, MuseDenseSlot::DsConvProj, &v, sh[0], sh[1], true, false)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.attention_conv.base_kernel")) {
                        let bn = format!("{p}.attention_conv.base_kernel");
                        tt.upload_vec(li, MuseVecSlot::DsBaseKern, &src.load_f32(&bn)?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.mlp_conv.kernel_projection.weight")) {
                        let cn = format!("{p}.mlp_conv.kernel_projection.weight");
                        let sh = src.tensor_shape(&cn)?;
                        let v = src.load_f32(&cn)?;
                        tt.upload_dense_f32(li, MuseDenseSlot::DsFfnConvProj, &v, sh[0], sh[1], true, false)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                    if src.has_tensor(&format!("{p}.mlp_conv.base_kernel")) {
                        let bn = format!("{p}.mlp_conv.base_kernel");
                        tt.upload_vec(li, MuseVecSlot::DsFfnBaseKern, &src.load_f32(&bn)?)
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                }
            }
            let tap_i32: Vec<i32> = tap_layers.iter().map(|&x| x as i32).collect();
            tt.set_ds_causal(causal_block)
                .map_err(|e| anyhow!("{e}"))?;
            tt.finalize(true, n_adapter_layers, &tap_i32, window_size, conv_group_size, mask_id)
                .map_err(|e| anyhow!("{e}"))?;
            eprintln!(
                "rad-tt-muse: uploaded {n_adapter_layers} dFlash-2 adapter layers and finalized (k={window_size} taps={tap_layers:?})"
            );
        }
        drop(_tt_sup_guard);
        drop(_tt_pre_sup);
        if tt_l1_en {
            let l1_after = rad_tenstorrent::resident::l1_bytes_allocated();
            let l1_delta_mb = l1_after.saturating_sub(l1_before) as f64 / (1024.0 * 1024.0);
            let l1_tot_mb = l1_after as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[RAD][dStreamer][TT] L1 SRAM resident weights loaded: +{:.2} MiB (total {:.2} MiB in Blackhole Tensix L1 SRAM, zero GDDR6 reads)",
                l1_delta_mb,
                l1_tot_mb
            );
        }

        let want_q4_head = target.tt_qwen4.is_none()
            && target.tt_muse().is_none()
            && df2_selector.is_none()
            && !target.can_screen_lm_head(1)
            && prefer_q4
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
            .max(tap_in_dim);
        let xq_row_bytes = ((max_k_dim + 31) / 32) * 40;

        let adapter_depth_map = if tap_layers.len() == n_adapter_layers {
            tap_layers.clone()
        } else {
            (0..n_adapter_layers).collect()
        };

        let cfg = DStreamerConfig {
            model: model_name,
            n_adapter_layers,
            adapter_q_heads,
            adapter_mlp_rank,
            adapter_depth_map,
            window_size,
            n_mask,
            attn_window: 0,
            mask_id,
            gru_hidden: None,
            feedback: GruFeedbackMode::Token,
            step: None,
            tap_layers,
            tap_ring_window,
            head_dim,
            kv_heads: n_kv_heads,
            rope_theta,
            conv_group_size,
            causal_block,
        };

        let fixed_ring_bytes = n_adapter_layers * 2 * tap_ring_window * n_kv_heads * head_dim * 2;
        eprintln!(
            "rad dStreamer loaded (O(1) ring): layers={} q_heads={} kv_heads={} dh={} mlp_rank={} K={} n_mask={} causal={} tap_ring={} tap_layers={:?} q4_head={} draft_kv_bytes={}",
            cfg.n_adapter_layers,
            cfg.adapter_q_heads,
            n_kv_heads,
            head_dim,
            cfg.adapter_mlp_rank,
            cfg.window_size,
            cfg.n_mask,
            cfg.causal_block,
            cfg.tap_ring_window,
            cfg.tap_layers,
            q4_draft_head.is_some(),
            fixed_ring_bytes,
        );

        let has_any_conv = layers.iter().any(|l| l.attn_conv_proj.is_some() || l.mlp_conv_proj.is_some());
        let dyn_dim = if has_any_conv && conv_group_size > 0 {
            (n_embd / conv_group_size) * 4
        } else {
            0
        };
        let dyn_buf = if dyn_dim > 0 { Some(dev_alloc(n_mask * dyn_dim * 4)?) } else { None };
        let x_conv = if dyn_dim > 0 { Some(dev_alloc(n_mask * n_embd * 4)?) } else { None };

        let cap_toks = tap_ring_window.clamp(64, 256);
        let n_taps = cfg.tap_layers.len().max(1);
        let inj_xq_k = (n_taps * n_embd).max(n_embd);
        let inj_xq_row = ((inj_xq_k + 31) / 32) * 40;
        let ring_inj = Some(TapRingScratch {
            cap_toks,
            feats: dev_alloc(cap_toks * n_taps * n_embd * 4)?,
            proj: dev_alloc(cap_toks * n_embd * 4)?,
            norm: dev_alloc(cap_toks * n_embd * 4)?,
            xq: dev_alloc(cap_toks * inj_xq_row.max(64))?,
            k: dev_alloc(cap_toks * kv_dim * 4)?,
            v: dev_alloc(cap_toks * kv_dim * 4)?,
            q_dummy: dev_alloc(cap_toks * kv_dim * 4)?,
            d_pos: dev_alloc(cap_toks * 4)?,
            d_kv_pos: dev_alloc(cap_toks * 4)?,
        });

        let use_suffix = std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true);

        let causal_anc: Vec<u64> = (0..n_mask).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
        let d_causal_anc = upload_bytes(unsafe {
            std::slice::from_raw_parts(causal_anc.as_ptr() as *const u8, causal_anc.len() * 8)
        })?;

        let mut drafter = Self {
            cfg,
            n_embd,
            n_q_heads: adapter_q_heads,
            n_kv_heads,
            head_dim,
            mlp_rank: adapter_mlp_rank,
            rms_eps,
            rope_theta,
            layers,
            adapter_norm,
            anchor_norm: None,
            anchor_proj: None,
            tap_fc,
            tap_norm,
            slot_embed: None,
            gru: None,
            df2_selector,
            draft_vocab: None,
            draft_vocab_init: false,
            ds_gamma: DsGammaDownshift::new(),
            h_pin: rad_hip::PinnedBuf::new(12288).ok(),
            df2_graphs: HashMap::new(),
            df2_graph_warmed: HashMap::new(),
            df2_graph_failed: HashMap::new(),
            inj_graphs: (0..16).map(|_| None).collect(),
            inj_graph_warmed: vec![false; 16],
            inj_graph_failed: vec![false; 16],
            q4_draft_head,
            ring_slots: Vec::new(),
            ring_inj,
            dyn_buf,
            x_conv,
            m_dyn_buf: None,
            m_x_conv: None,
            d_mask_ids: dev_alloc(n_mask * 4)?,
            d_pos_ids: dev_alloc(n_mask * 4)?,
            d_ring_kv_pos: dev_alloc(n_mask * 4)?,
            d_causal_anc,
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
            d_scr_ids: dev_alloc(n_mask * 16 * 4)?,
            d_scr_vals: dev_alloc(n_mask * 16 * 4)?,
            suffix: SuffixIndex::new(),
            hybrid: HybridDrafter::new(HybridArchProfile::moe()),
            use_suffix,
            copy_mode_active: false,
            suffix_ramp_stage: 0,
            last_suffix_draft_len: 0,
            adapter_graphs: HashMap::new(),
            adapter_graph_warmed: HashMap::new(),
            adapter_graph_failed: HashMap::new(),
            multi_cap: 0,
            m_mask_ids: None,
            m_pos_ids: None,
            m_ring_kv_pos: None,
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
            m_df2_h_pred: None,
            m_df2_xq_pred: None,
            m_df2_h_proj: None,
            m_df2_cand_ids: None,
            m_df2_cand_vals: None,
            m_df2_draft_toks: None,
            m_pk_meta: None,
            m_multi_ptrs: None,
            m_multi_ptrs_seqs: Vec::new(),
            m_packed_graphs: Vec::new(),
            m_packed_warmed: Vec::new(),
            m_packed_failed: Vec::new(),
            m_inj_meta: None,
            m_inj_graphs: Vec::new(),
            m_inj_warmed: Vec::new(),
            m_inj_failed: Vec::new(),
        };
        drafter.ensure_ring_slot(0)?;
        Ok(drafter)
    }

    pub fn load(path: &Path, target: &StandardLlm, prefer_q4: bool) -> Result<Self> {
        if Self::is_dflash_gguf_or_hf(path) {
            return Self::load_from_dflash_weight_source(path, target, prefer_q4);
        }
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

        let tap_ring_window = get_u64(&["tap_ring_window"]).map(|v| v as usize).unwrap_or(0);
        let n_embd = target.cfg.n_embd;
        let n_kv_heads = if tap_ring_window > 0 {
            get_u64(&["kv_heads", "num_key_value_heads"]).map(|v| v as usize).unwrap_or(target.cfg.n_head_kv)
        } else {
            target.cfg.n_head_kv
        };
        let head_dim = if tap_ring_window > 0 {
            get_u64(&["head_dim"]).map(|v| v as usize).unwrap_or(target.cfg.head_dim)
        } else {
            target.cfg.head_dim
        };
        let rope_theta = file_cfg
            .get("rope_theta")
            .or_else(|| pt_cfg.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .map(|v| v as f32)
            .filter(|&v| v > 0.0)
            .unwrap_or(target.cfg.rope_theta);
        let conv_group_size = get_u64(&["conv_group_size"]).map(|v| v as usize).unwrap_or(0);
        let causal_block = file_cfg
            .get("causal_block")
            .or_else(|| pt_cfg.get("causal_block"))
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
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
        if tap_ring_window == 0 && kv_layers.is_empty() {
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
                if tap_ring_window == 0 {
                    for &li in &dm {
                        if !kv_layers.contains(&li) {
                            bail!("dStreamer depth_map references target layer {li}, which has no GQA KV cache");
                        }
                    }
                }
                dm
            }
            _ => {
                if kv_layers.is_empty() {
                    (0..n_adapter_layers).collect()
                } else {
                    default_depth_map_for_layers(n_adapter_layers, &kv_layers)
                }
            }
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

        struct TtL1Guard(bool);
        impl Drop for TtL1Guard {
            fn drop(&mut self) {
                if self.0 {
                    rad_tenstorrent::resident::set_l1_sram_mode(false);
                }
            }
        }
        struct TtSupGuardPt(bool);
        impl Drop for TtSupGuardPt {
            fn drop(&mut self) {
                if self.0 {
                    rad_tenstorrent::resident::set_tt_suppress_legacy_upload(false);
                }
            }
        }
        let use_tt_native_pt = target.tt_qwen4.is_some() || target.tt_muse().is_some();
        if use_tt_native_pt {
            rad_tenstorrent::resident::set_tt_suppress_legacy_upload(true);
        }
        let _tt_sup_pt = TtSupGuardPt(use_tt_native_pt);
        let tt_l1_en = !use_tt_native_pt
            && target.tt_muse().is_none()
            && target.cfg.n_embd <= 4096
            && rad_tenstorrent::resident::tt_resident_active()
            && std::env::var("RAD_TT_DSTREAMER_L1").map(|v| v != "0").unwrap_or(true);
        let _l1_before = if tt_l1_en {
            rad_tenstorrent::resident::set_l1_sram_mode(true);
            rad_tenstorrent::resident::l1_bytes_allocated()
        } else {
            0
        };
        let _tt_l1_guard = TtL1Guard(tt_l1_en);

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
            let load_opt_l = |name: &str| -> Result<Option<GpuLinear>> {
                let wc = cands(&format!("{name}.weight"));
                let wr: Vec<&str> = wc.iter().map(|s| s.as_str()).collect();
                if adapter_src.find_key(&wr).is_some() {
                    Ok(Some(load_linear_q8_from_src(&adapter_src, &wr, &[])?))
                } else {
                    Ok(None)
                }
            };
            let load_opt_f32 = |name: &str| -> Result<Option<DevBuf>> {
                let c = cands(name);
                let r: Vec<&str> = c.iter().map(|s| s.as_str()).collect();
                if adapter_src.find_key(&r).is_some() {
                    Ok(Some(upload_f32(&adapter_src.load_f32(&r)?.1)?))
                } else {
                    Ok(None)
                }
            };

            let gu_wc = cands("gate_up_proj.weight");
            let gu_bc = cands("gate_up_proj.bias");
            let gu_wr: Vec<&str> = gu_wc.iter().map(|s| s.as_str()).collect();
            let gu_br: Vec<&str> = gu_bc.iter().map(|s| s.as_str()).collect();
            let (gate_up_proj, gate_proj, up_proj) = if use_q4
                && (n_embd & 31) == 0
                && adapter_src.find_key(&gu_br).is_none()
            {
                let (wg, wu) = load_linear_split_rows(&adapter_src, &gu_wr, &gu_br, use_q4, adapter_mlp_rank)?;
                (None, Some(wg), Some(wu))
            } else {
                (Some(load_l("gate_up_proj")?), None, None)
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
                gate_up_proj,
                gate_proj,
                up_proj,
                down_proj: load_l("down_proj")?,
                attn_conv_proj: load_opt_l("attention_conv.kernel_projection")?,
                attn_conv_base: load_opt_f32("attention_conv.base_kernel")?,
                mlp_conv_proj: load_opt_l("mlp_conv.kernel_projection")?,
                mlp_conv_base: load_opt_f32("mlp_conv.base_kernel")?,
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
            let lin = load_linear_q8_from_src(&adapter_src, &tap_fc_keys, &[])?;
            let (_, v) = adapter_src.load_f32(&tap_n_keys)?;
            (Some(lin), Some(upload_f32(&v)?))
        } else {
            (None, None)
        };
        if let Some(ref tt) = target.tt_qwen4 {
            use rad_tenstorrent::qwen4_engine::{BhDenseSlot, BhVecSlot};
            tt.upload_vec(0, BhVecSlot::DsOutNorm, &an_v)
                .map_err(|e| anyhow!("{e}"))?;
            if adapter_src.find_key(&tap_fc_keys).is_some() {
                let (fc_sh, fc_v) = adapter_src.load_f32(&tap_fc_keys)?;
                tt.upload_dense_f32(0, BhDenseSlot::DsFc, &fc_v, fc_sh[0], fc_sh[1], false, false)
                    .map_err(|e| anyhow!("{e}"))?;
            }
            if adapter_src.find_key(&tap_n_keys).is_some() {
                let (_, tn_v) = adapter_src.load_f32(&tap_n_keys)?;
                tt.upload_vec(0, BhVecSlot::DsHidNorm, &tn_v)
                    .map_err(|e| anyhow!("{e}"))?;
            }
            for i in 0..n_adapter_layers {
                let li = i as i32;
                let p1 = format!("model.adapter_layers.{i}");
                let p2 = format!("adapter_layers.{i}");
                let p3 = format!("layers.{i}");
                let cands = |suffix: &str| -> Vec<String> {
                    vec![format!("{p1}.{suffix}"), format!("{p2}.{suffix}"), format!("{p3}.{suffix}")]
                };
                let in_c = cands("input_layernorm.weight");
                let in_r: Vec<&str> = in_c.iter().map(|s| s.as_str()).collect();
                tt.upload_vec(li, BhVecSlot::DsInNorm, &adapter_src.load_f32(&in_r)?.1)
                    .map_err(|e| anyhow!("{e}"))?;
                let pa_c = cands("post_attention_layernorm.weight");
                let pa_r: Vec<&str> = pa_c.iter().map(|s| s.as_str()).collect();
                tt.upload_vec(li, BhVecSlot::DsPostNorm, &adapter_src.load_f32(&pa_r)?.1)
                    .map_err(|e| anyhow!("{e}"))?;
                let qn_c = cands("q_norm.weight");
                let qn_r: Vec<&str> = qn_c.iter().map(|s| s.as_str()).collect();
                if adapter_src.find_key(&qn_r).is_some() {
                    tt.upload_vec(li, BhVecSlot::DsQNorm, &adapter_src.load_f32(&qn_r)?.1)
                        .map_err(|e| anyhow!("{e}"))?;
                }
                let kn_c = cands("k_norm.weight");
                let kn_r: Vec<&str> = kn_c.iter().map(|s| s.as_str()).collect();
                if adapter_src.find_key(&kn_r).is_some() {
                    tt.upload_vec(li, BhVecSlot::DsKNorm, &adapter_src.load_f32(&kn_r)?.1)
                        .map_err(|e| anyhow!("{e}"))?;
                }
                for (name, slot) in [
                    ("q_proj.weight", BhDenseSlot::DsQ),
                    ("k_proj.weight", BhDenseSlot::DsK),
                    ("v_proj.weight", BhDenseSlot::DsV),
                    ("o_proj.weight", BhDenseSlot::DsO),
                    ("down_proj.weight", BhDenseSlot::DsDown),
                ] {
                    let c = cands(name);
                    let r: Vec<&str> = c.iter().map(|s| s.as_str()).collect();
                    let (sh, v) = adapter_src.load_f32(&r)?;
                    tt.upload_dense_f32(li, slot, &v, sh[0], sh[1], false, true)
                        .map_err(|e| anyhow!("{e}"))?;
                }
                let gu_c = cands("gate_up_proj.weight");
                let gu_r: Vec<&str> = gu_c.iter().map(|s| s.as_str()).collect();
                let (sh, all) = adapter_src.load_f32(&gu_r)?;
                let half = sh[0] / 2;
                let n_in = sh[1];
                tt.upload_dense_f32(li, BhDenseSlot::DsGate, &all[..half * n_in], half, n_in, false, true)
                    .map_err(|e| anyhow!("{e}"))?;
                tt.upload_dense_f32(li, BhDenseSlot::DsUp, &all[half * n_in..sh[0] * n_in], half, n_in, false, true)
                    .map_err(|e| anyhow!("{e}"))?;
                let cp_c = cands("attention_conv.kernel_projection.weight");
                let cp_r: Vec<&str> = cp_c.iter().map(|s| s.as_str()).collect();
                if adapter_src.find_key(&cp_r).is_some() {
                    let (csh, cv) = adapter_src.load_f32(&cp_r)?;
                    tt.upload_dense_f32(li, BhDenseSlot::DsConvProj, &cv, csh[0], csh[1], false, true)
                        .map_err(|e| anyhow!("{e}"))?;
                }
                let bk_c = cands("attention_conv.base_kernel");
                let bk_r: Vec<&str> = bk_c.iter().map(|s| s.as_str()).collect();
                if adapter_src.find_key(&bk_r).is_some() {
                    tt.upload_vec(li, BhVecSlot::DsBaseKern, &adapter_src.load_f32(&bk_r)?.1)
                        .map_err(|e| anyhow!("{e}"))?;
                }
                let fcp_c = cands("mlp_conv.kernel_projection.weight");
                let fcp_r: Vec<&str> = fcp_c.iter().map(|s| s.as_str()).collect();
                if adapter_src.find_key(&fcp_r).is_some() {
                    let (csh, cv) = adapter_src.load_f32(&fcp_r)?;
                    tt.upload_dense_f32(li, BhDenseSlot::DsFfnConvProj, &cv, csh[0], csh[1], false, true)
                        .map_err(|e| anyhow!("{e}"))?;
                }
                let fbk_c = cands("mlp_conv.base_kernel");
                let fbk_r: Vec<&str> = fbk_c.iter().map(|s| s.as_str()).collect();
                if adapter_src.find_key(&fbk_r).is_some() {
                    tt.upload_vec(li, BhVecSlot::DsFfnBaseKern, &adapter_src.load_f32(&fbk_r)?.1)
                        .map_err(|e| anyhow!("{e}"))?;
                }
            }
            let tap_i32: Vec<i32> = tap_layers.iter().map(|&x| x as i32).collect();
            tt.set_ds_causal(causal_block)
                .map_err(|e| anyhow!("{e}"))?;
            tt.finalize(true, n_adapter_layers, &tap_i32, window_size, conv_group_size, mask_id)
                .map_err(|e| anyhow!("{e}"))?;
            eprintln!(
                "rad-tt-qwen4: uploaded {n_adapter_layers} dStreamer adapter layers to L1 SRAM and finalized (k={window_size} taps={tap_layers:?})"
            );
        }
        drop(_tt_sup_pt);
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

        let want_q4_head = target.tt_qwen4.is_none()
            && target.tt_muse().is_none()
            && prefer_q4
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
            tap_ring_window,
            head_dim,
            kv_heads: n_kv_heads,
            rope_theta,
            conv_group_size,
            causal_block,
        };

        let fixed_ring_bytes = if tap_ring_window > 0 {
            n_adapter_layers * 2 * tap_ring_window * n_kv_heads * head_dim * 2
        } else {
            0
        };
        eprintln!(
            "rad dStreamer loaded: layers={} q_heads={} kv_heads={} dh={} mlp_rank={} K={} n_mask={} gru={:?} tap_ring={} depth_map={:?} q4_head={} draft_kv_bytes={}",
            cfg.n_adapter_layers,
            cfg.adapter_q_heads,
            n_kv_heads,
            head_dim,
            cfg.adapter_mlp_rank,
            cfg.window_size,
            cfg.n_mask,
            cfg.gru_hidden,
            cfg.tap_ring_window,
            cfg.adapter_depth_map,
            q4_draft_head.is_some(),
            fixed_ring_bytes,
        );

        let has_any_conv = layers.iter().any(|l| l.attn_conv_proj.is_some() || l.mlp_conv_proj.is_some());
        let dyn_dim = if has_any_conv && conv_group_size > 0 {
            (n_embd / conv_group_size) * 4
        } else {
            0
        };
        let dyn_buf = if dyn_dim > 0 { Some(dev_alloc(n_mask * dyn_dim * 4)?) } else { None };
        let x_conv = if dyn_dim > 0 { Some(dev_alloc(n_mask * n_embd * 4)?) } else { None };

        let ring_inj = if tap_ring_window > 0 {
            let cap_toks = tap_ring_window.clamp(64, 256);
            let n_taps = cfg.tap_layers.len().max(1);
            let inj_xq_k = (n_taps * n_embd).max(n_embd);
            let inj_xq_row = ((inj_xq_k + 31) / 32) * 40;
            Some(TapRingScratch {
                cap_toks,
                feats: dev_alloc(cap_toks * n_taps * n_embd * 4)?,
                proj: dev_alloc(cap_toks * n_embd * 4)?,
                norm: dev_alloc(cap_toks * n_embd * 4)?,
                xq: dev_alloc(cap_toks * inj_xq_row.max(64))?,
                k: dev_alloc(cap_toks * kv_dim * 4)?,
                v: dev_alloc(cap_toks * kv_dim * 4)?,
                q_dummy: dev_alloc(cap_toks * q_dim * 4)?,
                d_pos: dev_alloc(cap_toks * 4)?,
                d_kv_pos: dev_alloc(cap_toks * 4)?,
            })
        } else {
            None
        };

        let use_suffix = std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true);

        let causal_anc: Vec<u64> = (0..n_mask).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
        let d_causal_anc = upload_bytes(unsafe {
            std::slice::from_raw_parts(causal_anc.as_ptr() as *const u8, causal_anc.len() * 8)
        })?;

        let mut drafter = Self {
            cfg,
            n_embd,
            n_q_heads: adapter_q_heads,
            n_kv_heads,
            head_dim,
            mlp_rank: adapter_mlp_rank,
            rms_eps,
            rope_theta,
            layers,
            adapter_norm,
            anchor_norm,
            anchor_proj,
            tap_fc,
            tap_norm,
            slot_embed,
            gru,
            df2_selector: None,
            draft_vocab: None,
            draft_vocab_init: false,
            ds_gamma: DsGammaDownshift::new(),
            h_pin: rad_hip::PinnedBuf::new(12288).ok(),
            df2_graphs: HashMap::new(),
            df2_graph_warmed: HashMap::new(),
            df2_graph_failed: HashMap::new(),
            inj_graphs: (0..16).map(|_| None).collect(),
            inj_graph_warmed: vec![false; 16],
            inj_graph_failed: vec![false; 16],
            q4_draft_head,
            ring_slots: Vec::new(),
            ring_inj,
            dyn_buf,
            x_conv,
            m_dyn_buf: None,
            m_x_conv: None,
            d_mask_ids: dev_alloc(n_mask * 4)?,
            d_pos_ids: dev_alloc(n_mask * 4)?,
            d_ring_kv_pos: dev_alloc(n_mask * 4)?,
            d_causal_anc,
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
            d_scr_ids: dev_alloc(n_mask * 16 * 4)?,
            d_scr_vals: dev_alloc(n_mask * 16 * 4)?,
            suffix: SuffixIndex::new(),
            hybrid: HybridDrafter::new(HybridArchProfile::moe()),
            use_suffix,
            copy_mode_active: false,
            suffix_ramp_stage: 0,
            last_suffix_draft_len: 0,
            adapter_graphs: HashMap::new(),
            adapter_graph_warmed: HashMap::new(),
            adapter_graph_failed: HashMap::new(),
            multi_cap: 0,
            m_mask_ids: None,
            m_pos_ids: None,
            m_ring_kv_pos: None,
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
            m_df2_h_pred: None,
            m_df2_xq_pred: None,
            m_df2_h_proj: None,
            m_df2_cand_ids: None,
            m_df2_cand_vals: None,
            m_df2_draft_toks: None,
            m_pk_meta: None,
            m_multi_ptrs: None,
            m_multi_ptrs_seqs: Vec::new(),
            m_packed_graphs: Vec::new(),
            m_packed_warmed: Vec::new(),
            m_packed_failed: Vec::new(),
            m_inj_meta: None,
            m_inj_graphs: Vec::new(),
            m_inj_warmed: Vec::new(),
            m_inj_failed: Vec::new(),
        };
        if tap_ring_window > 0 {
            drafter.ensure_ring_slot(0)?;
        }
        if ops_ext::tt_dispatch::tt_backend_active() {
            let cluster = ops_ext::tt_dispatch::tt_cluster_summary();
            let chips = cluster.card_count.max(1);
            let wfmt = if prefer_q4 {
                rad_tenstorrent::DStreamerWeightFormat::Q4_0
            } else {
                rad_tenstorrent::DStreamerWeightFormat::Bfp8
            };
            let sl_vocab = drafter
                .gru
                .as_ref()
                .map(|g| g.shortlist_m)
                .unwrap_or(8192);
            let plan = drafter.tenstorrent_sram_plan(
                rad_tenstorrent::BlackholeBoard::P150a,
                chips,
                wfmt,
                wfmt,
                sl_vocab,
            );
            eprintln!("[RAD][dStreamer][TT] {}", plan.summary_line());
        }
        Ok(drafter)
    }

    pub fn to_tenstorrent_profile(&self, shortlist_vocab: usize) -> rad_tenstorrent::DStreamerModelProfile {
        rad_tenstorrent::DStreamerModelProfile {
            name: self.cfg.model.clone().unwrap_or_else(|| "dstreamer".to_string()),
            n_adapter_layers: self.layers.len(),
            hidden_dim: self.n_embd,
            adapter_q_heads: self.n_q_heads,
            adapter_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            mlp_rank: self.mlp_rank,
            tap_layers: self.cfg.tap_layers.len(),
            tap_ring_window: self.cfg.tap_ring_window.max(rad_tenstorrent::DSTREAMER_DEFAULT_TAP_RING_WINDOW),
            gru_hidden: self.gru.as_ref().map(|g| g.gru_hidden).unwrap_or(0),
            shortlist_vocab,
            has_anchor_proj: self.anchor_proj.is_some(),
            causal_block: self.cfg.causal_block,
        }
    }

    pub fn tenstorrent_sram_plan(
        &self,
        board: rad_tenstorrent::BlackholeBoard,
        chip_count: usize,
        weight_fmt: rad_tenstorrent::DStreamerWeightFormat,
        head_fmt: rad_tenstorrent::DStreamerWeightFormat,
        shortlist_vocab: usize,
    ) -> rad_tenstorrent::DStreamerSramPlan {
        let prof = self.to_tenstorrent_profile(shortlist_vocab);
        rad_tenstorrent::DStreamerSramPlanner::plan(&prof, board, chip_count, weight_fmt, head_fmt)
    }

    pub fn tt_backend_active() -> bool {
        ops_ext::tt_dispatch::tt_backend_active()
    }

    pub fn tt_dispatch_attn_f16(
        q: &[f32],
        k_blk: &[f32],
        v_blk: &[f32],
        k_cache: Option<&[u16]>,
        v_cache: Option<&[u16]>,
        kv_len: usize,
        blk_len: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        max_ctx: usize,
        attn_window: i32,
        ring_head: usize,
        ring_window: usize,
    ) -> Option<Vec<f32>> {
        ops_ext::tt_dispatch::dispatch_dstreamer_attn_f16(
            q,
            k_blk,
            v_blk,
            k_cache,
            v_cache,
            kv_len,
            blk_len,
            n_head,
            n_head_kv,
            head_dim,
            max_ctx,
            attn_window,
            ring_head,
            ring_window,
        )
    }

    pub fn tt_dispatch_attn_tq(
        q: &[f32],
        k_blk: &[f32],
        v_blk: &[f32],
        k_tq: Option<&[u32]>,
        v_tq: Option<&[u32]>,
        kv_len: usize,
        blk_len: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        max_ctx: usize,
        attn_window: i32,
        tq_bits: usize,
    ) -> Option<Vec<f32>> {
        ops_ext::tt_dispatch::dispatch_dstreamer_attn_tq(
            q,
            k_blk,
            v_blk,
            k_tq,
            v_tq,
            kv_len,
            blk_len,
            n_head,
            n_head_kv,
            head_dim,
            max_ctx,
            attn_window,
            tq_bits,
        )
    }

    pub fn tt_dispatch_gru_step_split(
        ih_slot: &[f32],
        ih_emb: &[f32],
        hh: Option<&[f32]>,
        b_ih: Option<&[f32]>,
        b_hh: Option<&[f32]>,
        g_in: Option<&[f32]>,
        batch: usize,
        gru_hidden: usize,
    ) -> Option<Vec<f32>> {
        ops_ext::tt_dispatch::dispatch_dstreamer_gru_step_split(
            ih_slot,
            ih_emb,
            hh,
            b_ih,
            b_hh,
            g_in,
            batch,
            gru_hidden,
        )
    }

    pub fn tt_dispatch_tp2_draft_sync(
        logits_chip0: &mut [f32],
        logits_chip1: &mut [f32],
        n_spec: usize,
        vocab_or_cand: usize,
    ) -> Option<rad_tenstorrent::Tp2DraftSyncResult> {
        ops_ext::tt_dispatch::dispatch_tp2_dstreamer_draft_sync(
            logits_chip0,
            logits_chip1,
            n_spec,
            vocab_or_cand,
        )
    }

    pub fn has_gru_head(&self) -> bool {
        self.gru.is_some()
    }

    pub fn has_df2_selector(&self) -> bool {
        self.df2_selector.is_some()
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

    pub const RING_SINK_N: usize = 4;

    #[inline]
    pub fn ring_slot_for_pos(pos: usize, w: usize) -> usize {
        if w <= Self::RING_SINK_N || pos < Self::RING_SINK_N {
            pos % w.max(1)
        } else {
            Self::RING_SINK_N + ((pos - Self::RING_SINK_N) % (w - Self::RING_SINK_N))
        }
    }

    pub fn has_tap_ring(&self) -> bool {
        self.cfg.tap_ring_window > 0
    }

    pub fn tap_ring_window(&self) -> usize {
        self.cfg.tap_ring_window
    }

    pub fn extra_kv_bytes(&self) -> usize {
        if self.cfg.tap_ring_window == 0 {
            0
        } else {
            self.layers.len() * 2 * self.cfg.tap_ring_window * self.n_kv_heads * self.head_dim * 2
        }
    }

    #[inline]
    fn ring_cap(&self) -> usize {
        self.cfg.tap_ring_window + 2 * self.cfg.n_mask
    }

    fn ensure_ring_slot(&mut self, seq: usize) -> Result<()> {
        let w = self.cfg.tap_ring_window;
        if w == 0 {
            return Ok(());
        }
        let ring_cap = self.ring_cap();
        while self.ring_slots.len() <= seq {
            let bytes = ring_cap * self.n_kv_heads * self.head_dim * 2;
            let mut k_ring = Vec::with_capacity(self.layers.len());
            let mut v_ring = Vec::with_capacity(self.layers.len());
            for _ in 0..self.layers.len() {
                k_ring.push(dev_alloc(bytes)?);
                v_ring.push(dev_alloc(bytes)?);
            }
            self.ring_slots.push(TapRingSlot {
                k_ring,
                v_ring,
                ring_len: 0,
            });
        }
        Ok(())
    }

    pub fn reset_ring_seq(&mut self, seq: usize) {
        if let Some(slot) = self.ring_slots.get_mut(seq) {
            slot.ring_len = 0;
        }
        if seq == 0 {
            self.ds_gamma.reset();
        }
    }

    pub fn ring_inj_cap_toks(&self) -> usize {
        self.ring_inj.as_ref().map(|r| r.cap_toks).unwrap_or(256)
    }

    pub fn save_ring_snapshot(&self, seq: usize) -> Option<DStreamerRingSnap> {
        let w = self.cfg.tap_ring_window;
        if w == 0 {
            return None;
        }
        let slot = self.ring_slots.get(seq)?;
        let n_rows = slot.ring_len.min(w);
        if n_rows == 0 {
            return None;
        }
        let row_bytes = self.n_kv_heads * self.head_dim * 2;
        let copy_bytes = n_rows * row_bytes;
        let mut k_layers = Vec::with_capacity(slot.k_ring.len());
        let mut v_layers = Vec::with_capacity(slot.v_ring.len());
        for li in 0..slot.k_ring.len() {
            let mut kb = vec![0u8; copy_bytes];
            let mut vb = vec![0u8; copy_bytes];
            dev_copy_to_host(&slot.k_ring[li], &mut kb).ok()?;
            dev_copy_to_host(&slot.v_ring[li], &mut vb).ok()?;
            k_layers.push(kb);
            v_layers.push(vb);
        }
        Some(DStreamerRingSnap {
            ring_len: slot.ring_len,
            k_layers,
            v_layers,
        })
    }

    pub fn restore_ring_snapshot(&mut self, seq: usize, snap: &DStreamerRingSnap, target: &StandardLlm) -> Result<()> {
        let w = self.cfg.tap_ring_window;
        if w == 0 {
            return Ok(());
        }
        self.ensure_ring_slot(seq)?;
        let s = target.stream_handle();
        let slot = &mut self.ring_slots[seq];
        for li in 0..slot.k_ring.len().min(snap.k_layers.len()) {
            if !snap.k_layers[li].is_empty() {
                dev_copy_from(&mut slot.k_ring[li], &snap.k_layers[li], Some(s))?;
                dev_copy_from(&mut slot.v_ring[li], &snap.v_layers[li], Some(s))?;
            }
        }
        slot.ring_len = snap.ring_len;
        if seq == 0 {
            self.ds_gamma.reset();
        }
        Ok(())
    }

    pub fn reset_suffix(&mut self) {
        self.suffix.reset();
        self.hybrid.reset();
        self.copy_mode_active = false;
        self.suffix_ramp_stage = 0;
        self.last_suffix_draft_len = 0;
        self.reset_ring_seq(0);
    }

    pub fn set_hybrid_profile(&mut self, profile: HybridArchProfile) {
        self.hybrid.set_profile(profile);
    }

    pub fn hybrid_drafter_mut(&mut self) -> &mut HybridDrafter {
        &mut self.hybrid
    }

    pub fn inject_ring_taps_dev_seq(
        &mut self,
        seq: usize,
        s: HipStream,
        cap_dev: *const f32,
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        let w = self.cfg.tap_ring_window;
        if w == 0 || n_tok == 0 {
            return Ok(());
        }
        self.ensure_ring_slot(seq)?;
        let n_taps = self.cfg.tap_layers.len();
        let feat_dim = n_taps * self.n_embd;
        let skip = n_tok.saturating_sub(w);
        let start_p = pos0 + skip;
        let use_n = n_tok - skip;
        let n_embd_i = self.n_embd as i32;
        let tfc = self.tap_fc.as_ref().ok_or_else(|| anyhow!("missing tap_fc for tap ring"))?;
        let tn = self.tap_norm.as_ref().ok_or_else(|| anyhow!("missing tap_norm for tap ring"))?;
        let cap_toks = self.ring_inj.as_ref().unwrap().cap_toks;
        let mut off = 0usize;
        while off < use_n {
            let chunk = (use_n - off).min(cap_toks);
            let src_ptr = unsafe { cap_dev.add((skip + off) * feat_dim) };
            let pos_ids: Vec<i32> = (0..chunk).map(|i| (start_p + off + i) as i32).collect();
            let kv_ids: Vec<i32> = (0..chunk).map(|i| Self::ring_slot_for_pos(start_p + off + i, w) as i32).collect();
            let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, chunk * 4) };
            let kb = unsafe { std::slice::from_raw_parts(kv_ids.as_ptr() as *const u8, chunk * 4) };
            let pin_ptr = self.h_pin.as_ref().map(|p| (p.ptr, p.len));
            {
                let inj = self.ring_inj.as_mut().unwrap();
                let mut copied_pin = false;
                if !cfg!(target_os = "macos") {
                    if let Some((hp, hlen)) = pin_ptr {
                        if 6144 + chunk * 8 <= hlen {
                            unsafe {
                                let h0 = (hp as *mut u8).add(6144);
                                let h1 = h0.add(chunk * 4);
                                std::ptr::copy_nonoverlapping(pb.as_ptr(), h0, pb.len());
                                std::ptr::copy_nonoverlapping(kb.as_ptr(), h1, kb.len());
                                let r0 = rad_hip::hipMemcpyAsync(inj.d_pos.ptr, h0 as *const core::ffi::c_void, pb.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                                let r1 = rad_hip::hipMemcpyAsync(inj.d_kv_pos.ptr, h1 as *const core::ffi::c_void, kb.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                                copied_pin = r0 == rad_hip::HIP_SUCCESS && r1 == rad_hip::HIP_SUCCESS;
                            }
                        }
                    }
                }
                if !copied_pin {
                    dev_copy_from(&mut inj.d_pos, pb, Some(s))?;
                    dev_copy_from(&mut inj.d_kv_pos, kb, Some(s))?;
                }
            }
            let inj = self.ring_inj.as_ref().unwrap();
            tfc.matmul(s, src_ptr, inj.xq.ptr, inj.proj.ptr as *mut f32, chunk)?;
            let kv_q8 = matches!(self.layers[0].k_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let kv_fuse = if kv_q8 && (!cfg!(target_os = "macos") || chunk == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s,
                    inj.proj.ptr as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    tn.ptr as *const f32,
                    inj.norm.ptr as *mut f32,
                    inj.xq.ptr,
                    n_embd_i,
                    chunk as i32,
                    self.rms_eps,
                    0.0,
                    kv_fuse,
                );
                if kv_q8 && kv_fuse == 0 {
                    ops::rad_quantize_q8_1(s, inj.norm.ptr as *const f32, inj.xq.ptr, n_embd_i, chunk as i32);
                }
            }
            let slot = &self.ring_slots[seq];
            let max_pair_b = if cfg!(target_os = "macos") { 16 } else { 128 };
            for (li, l) in self.layers.iter().enumerate() {
                let mut kv_pair_done = false;
                if chunk >= 1
                    && chunk <= max_pair_b
                    && matches!(l.k_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && l.k_proj.fmt == l.v_proj.fmt
                    && l.k_proj.bias.is_none()
                    && l.v_proj.bias.is_none()
                {
                    let k_arg = if l.k_proj.fmt == LinearFormat::Q8_0 { -(l.k_proj.n_in as i32) } else { l.k_proj.n_in as i32 };
                    kv_pair_done = unsafe {
                        ops_ext::rad_llm_pair_q4_b14(
                            s,
                            l.k_proj.w.ptr as *const u8,
                            l.v_proj.w.ptr as *const u8,
                            inj.xq.ptr,
                            inj.k.ptr as *mut f32,
                            inj.v.ptr as *mut f32,
                            l.k_proj.n_out as i32,
                            l.v_proj.n_out as i32,
                            k_arg,
                            chunk as i32,
                        ) == 0
                    };
                }
                if !kv_pair_done {
                    l.k_proj.matmul_prequant(s, inj.xq.ptr, inj.norm.ptr as *const f32, inj.k.ptr as *mut f32, chunk)?;
                    l.v_proj.matmul_prequant(s, inj.xq.ptr, inj.norm.ptr as *const f32, inj.v.ptr as *mut f32, chunk)?;
                }
                let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
                let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        s,
                        inj.q_dummy.ptr as *mut f32,
                        inj.k.ptr as *mut f32,
                        inj.v.ptr as *const f32,
                        qn_ptr,
                        kn_ptr,
                        slot.k_ring[li].ptr as *mut u16,
                        slot.v_ring[li].ptr as *mut u16,
                        inj.d_pos.ptr as *const i32,
                        inj.d_kv_pos.ptr as *const i32,
                        chunk as i32,
                        0,
                        self.n_kv_heads as i32,
                        self.head_dim as i32,
                        self.head_dim as i32,
                        self.ring_cap() as i32,
                        self.rope_theta,
                        self.rms_eps,
                        1,
                        0.0,
                        1,
                    );
                }
            }
            off += chunk;
        }
        self.ring_slots[seq].ring_len = pos0 + n_tok;
        Ok(())
    }

    pub fn inject_ring_taps_seq(
        &mut self,
        seq: usize,
        target: &StandardLlm,
        concat_feats: &[f32],
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        let w = self.cfg.tap_ring_window;
        if w == 0 || n_tok == 0 {
            return Ok(());
        }
        self.ensure_ring_slot(seq)?;
        let n_taps = self.cfg.tap_layers.len();
        let feat_dim = n_taps * self.n_embd;
        if concat_feats.len() < n_tok * feat_dim {
            bail!("ring tap features too short: {} < {}", concat_feats.len(), n_tok * feat_dim);
        }
        let s = target.stream_handle();
        let skip = n_tok.saturating_sub(w);
        let start_p = pos0 + skip;
        let use_n = n_tok - skip;
        let n_embd_i = self.n_embd as i32;
        let tfc = self.tap_fc.as_ref().ok_or_else(|| anyhow!("missing tap_fc for tap ring"))?;
        let tn = self.tap_norm.as_ref().ok_or_else(|| anyhow!("missing tap_norm for tap ring"))?;
        let cap_toks = self.ring_inj.as_ref().unwrap().cap_toks;
        let mut off = 0usize;
        while off < use_n {
            let chunk = (use_n - off).min(cap_toks);
            let slice = &concat_feats[(skip + off) * feat_dim..(skip + off + chunk) * feat_dim];
            let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) };
            let pos_ids: Vec<i32> = (0..chunk).map(|i| (start_p + off + i) as i32).collect();
            let kv_ids: Vec<i32> = (0..chunk).map(|i| Self::ring_slot_for_pos(start_p + off + i, w) as i32).collect();
            let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, chunk * 4) };
            let kb = unsafe { std::slice::from_raw_parts(kv_ids.as_ptr() as *const u8, chunk * 4) };
            {
                let inj = self.ring_inj.as_mut().unwrap();
                dev_copy_from(&mut inj.feats, raw, Some(s))?;
                dev_copy_from(&mut inj.d_pos, pb, Some(s))?;
                dev_copy_from(&mut inj.d_kv_pos, kb, Some(s))?;
            }
            let inj = self.ring_inj.as_ref().unwrap();
            tfc.matmul(s, inj.feats.ptr as *const f32, inj.xq.ptr, inj.proj.ptr as *mut f32, chunk)?;
            let kv_q8 = matches!(self.layers[0].k_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let kv_fuse = if kv_q8 && (!cfg!(target_os = "macos") || chunk == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s,
                    inj.proj.ptr as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    tn.ptr as *const f32,
                    inj.norm.ptr as *mut f32,
                    inj.xq.ptr,
                    n_embd_i,
                    chunk as i32,
                    self.rms_eps,
                    0.0,
                    kv_fuse,
                );
                if kv_q8 && kv_fuse == 0 {
                    ops::rad_quantize_q8_1(s, inj.norm.ptr as *const f32, inj.xq.ptr, n_embd_i, chunk as i32);
                }
            }
            let slot = &self.ring_slots[seq];
            for (li, l) in self.layers.iter().enumerate() {
                l.k_proj.matmul_prequant(s, inj.xq.ptr, inj.norm.ptr as *const f32, inj.k.ptr as *mut f32, chunk)?;
                l.v_proj.matmul_prequant(s, inj.xq.ptr, inj.norm.ptr as *const f32, inj.v.ptr as *mut f32, chunk)?;
                let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
                let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        s,
                        inj.q_dummy.ptr as *mut f32,
                        inj.k.ptr as *mut f32,
                        inj.v.ptr as *const f32,
                        qn_ptr,
                        kn_ptr,
                        slot.k_ring[li].ptr as *mut u16,
                        slot.v_ring[li].ptr as *mut u16,
                        inj.d_pos.ptr as *const i32,
                        inj.d_kv_pos.ptr as *const i32,
                        chunk as i32,
                        0,
                        self.n_kv_heads as i32,
                        self.head_dim as i32,
                        self.head_dim as i32,
                        self.ring_cap() as i32,
                        self.rope_theta,
                        self.rms_eps,
                        1,
                        0.0,
                        1,
                    );
                }
            }
            off += chunk;
        }
        self.ring_slots[seq].ring_len = pos0 + n_tok;
        if seq == 0 {
            self.ds_gamma.observe(n_tok.saturating_sub(1), self.cfg.n_mask);
        }
        Ok(())
    }

    pub fn inject_ring_accepted_dev(
        &mut self,
        seq: usize,
        target: &StandardLlm,
        path: &[i32],
        pos0: usize,
    ) -> Result<()> {
        if target.tt_qwen4.is_some() || target.tt_muse().is_some() {
            return Ok(());
        }
        let w = self.cfg.tap_ring_window;
        if w == 0 || path.is_empty() {
            return Ok(());
        }
        self.ensure_ring_slot(seq)?;
        let s = target.stream_handle();
        let n_taps = self.cfg.tap_layers.len();
        let n_tok = path.len();
        let cap_toks = self.ring_inj.as_ref().unwrap().cap_toks;
        if n_tok > cap_toks {
            bail!("ring accepted path {} exceeds scratch cap {}", n_tok, cap_toks);
        }
        let n_embd_i = self.n_embd as i32;
        let pos_ids: Vec<i32> = (0..n_tok).map(|i| (pos0 + i) as i32).collect();
        let kv_ids: Vec<i32> = (0..n_tok).map(|i| Self::ring_slot_for_pos(pos0 + i, w) as i32).collect();
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, n_tok * 4) };
        let kb = unsafe { std::slice::from_raw_parts(kv_ids.as_ptr() as *const u8, n_tok * 4) };
        let pin_ptr = self.h_pin.as_ref().map(|p| (p.ptr, p.len));
        let copy_inj_pin = |dst: &mut DevBuf, bytes: &[u8], off: usize| -> Result<()> {
            if !cfg!(target_os = "macos") {
                if let Some((hp, hlen)) = pin_ptr {
                    if off + bytes.len() <= hlen {
                        unsafe {
                            let hdst = (hp as *mut u8).add(off);
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), hdst, bytes.len());
                            if rad_hip::hipMemcpyAsync(
                                dst.ptr,
                                hdst as *const core::ffi::c_void,
                                bytes.len(),
                                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                                s,
                            ) == rad_hip::HIP_SUCCESS
                            {
                                return Ok(());
                            }
                        }
                    }
                }
            }
            Self::copy_small_h2d(dst, bytes, s)
        };
        {
            let inj = self.ring_inj.as_mut().unwrap();
            target.gather_tree_cap_feats_to_dev(path, inj.feats.ptr as *mut f32, n_taps, s)?;
            copy_inj_pin(&mut inj.d_pos, pb, 1280)?;
            copy_inj_pin(&mut inj.d_kv_pos, kb, 1536)?;
        }
        let run_inj_body = |this: &Self, gs: HipStream| -> Result<()> {
            let tfc = this.tap_fc.as_ref().ok_or_else(|| anyhow!("missing tap_fc for tap ring"))?;
            let tn = this.tap_norm.as_ref().ok_or_else(|| anyhow!("missing tap_norm for tap ring"))?;
            let inj = this.ring_inj.as_ref().unwrap();
            tfc.matmul(gs, inj.feats.ptr as *const f32, inj.xq.ptr, inj.proj.ptr as *mut f32, n_tok)?;
            let kv_q8 = matches!(this.layers[0].k_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let kv_fuse = if kv_q8 && (!cfg!(target_os = "macos") || n_tok == 1) && this.n_embd <= 8192 && (this.n_embd & 31) == 0 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    gs,
                    inj.proj.ptr as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    tn.ptr as *const f32,
                    inj.norm.ptr as *mut f32,
                    inj.xq.ptr,
                    n_embd_i,
                    n_tok as i32,
                    this.rms_eps,
                    0.0,
                    kv_fuse,
                );
                if kv_q8 && kv_fuse == 0 {
                    ops::rad_quantize_q8_1(gs, inj.norm.ptr as *const f32, inj.xq.ptr, n_embd_i, n_tok as i32);
                }
            }
            let slot = &this.ring_slots[seq];
            let max_pair_b = if cfg!(target_os = "macos") { 16 } else { 128 };
            for (li, l) in this.layers.iter().enumerate() {
                let mut kv_pair_done = false;
                if n_tok >= 1
                    && n_tok <= max_pair_b
                    && matches!(l.k_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && l.k_proj.fmt == l.v_proj.fmt
                    && l.k_proj.bias.is_none()
                    && l.v_proj.bias.is_none()
                {
                    let k_arg = if l.k_proj.fmt == LinearFormat::Q8_0 { -(l.k_proj.n_in as i32) } else { l.k_proj.n_in as i32 };
                    kv_pair_done = unsafe {
                        ops_ext::rad_llm_pair_q4_b14(
                            gs,
                            l.k_proj.w.ptr as *const u8,
                            l.v_proj.w.ptr as *const u8,
                            inj.xq.ptr,
                            inj.k.ptr as *mut f32,
                            inj.v.ptr as *mut f32,
                            l.k_proj.n_out as i32,
                            l.v_proj.n_out as i32,
                            k_arg,
                            n_tok as i32,
                        ) == 0
                    };
                }
                if !kv_pair_done {
                    l.k_proj.matmul_prequant(gs, inj.xq.ptr, inj.norm.ptr as *const f32, inj.k.ptr as *mut f32, n_tok)?;
                    l.v_proj.matmul_prequant(gs, inj.xq.ptr, inj.norm.ptr as *const f32, inj.v.ptr as *mut f32, n_tok)?;
                }
                let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
                let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        gs,
                        inj.q_dummy.ptr as *mut f32,
                        inj.k.ptr as *mut f32,
                        inj.v.ptr as *const f32,
                        qn_ptr,
                        kn_ptr,
                        slot.k_ring[li].ptr as *mut u16,
                        slot.v_ring[li].ptr as *mut u16,
                        inj.d_pos.ptr as *const i32,
                        inj.d_kv_pos.ptr as *const i32,
                        n_tok as i32,
                        0,
                        this.n_kv_heads as i32,
                        this.head_dim as i32,
                        this.head_dim as i32,
                        this.ring_cap() as i32,
                        this.rope_theta,
                        this.rms_eps,
                        1,
                        0.0,
                        1,
                    );
                }
            }
            Ok(())
        };
        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        let mut ran_inj_graph = false;
        if !cfg!(target_os = "macos") && !no_graph && seq == 0 && n_tok >= 1 && n_tok <= 16 {
            let gslot = n_tok - 1;
            if let Some(ref g) = self.inj_graphs[gslot] {
                if g.launch_on(s).is_ok() {
                    ran_inj_graph = true;
                }
            } else if !self.inj_graph_failed[gslot] {
                if self.inj_graph_warmed[gslot] {
                    unsafe { rad_hip::hipStreamSynchronize(s); }
                    let mut cap_err = false;
                    match unsafe {
                        CapturedGraph::capture(|gs| {
                            if run_inj_body(self, gs).is_err() {
                                cap_err = true;
                            }
                        })
                    } {
                        Ok(g) if !cap_err => {
                            if g.launch_on(s).is_ok() {
                                self.inj_graphs[gslot] = Some(g);
                                ran_inj_graph = true;
                            } else {
                                self.inj_graph_failed[gslot] = true;
                            }
                        }
                        _ => {
                            self.inj_graph_failed[gslot] = true;
                        }
                    }
                } else {
                    self.inj_graph_warmed[gslot] = true;
                }
            }
        }
        if !ran_inj_graph {
            run_inj_body(self, s)?;
        }
        self.ring_slots[seq].ring_len = pos0 + n_tok;
        if seq == 0 {
            self.ds_gamma.observe(n_tok.saturating_sub(1), self.cfg.n_mask);
        }
        Ok(())
    }

    fn enqueue_ring_inj_multi_body(
        &self,
        s: HipStream,
        n_users: usize,
        b_pad: usize,
        max_ku_cap: usize,
        ring_cap_i: i32,
    ) -> Result<bool> {
        let inj = match self.ring_inj.as_ref() {
            Some(i) => i,
            None => return Ok(false),
        };
        let tfc = match self.tap_fc.as_ref() {
            Some(l) => l,
            None => return Ok(false),
        };
        let tn = match self.tap_norm.as_ref() {
            Some(t) => t,
            None => return Ok(false),
        };
        let d_meta = match self.m_inj_meta.as_ref() {
            Some(m) => m.ptr as *const i32,
            None => return Ok(false),
        };
        let d_mp = match self.m_multi_ptrs.as_ref() {
            Some(p) => p.ptr as *const u64,
            None => return Ok(false),
        };
        let n_embd_i = self.n_embd as i32;
        tfc.matmul(s, inj.feats.ptr as *const f32, inj.xq.ptr, inj.proj.ptr as *mut f32, b_pad)?;
        let kv_q8 = matches!(self.layers[0].k_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        let kv_fuse = if kv_q8 && !cfg!(target_os = "macos") && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                s,
                inj.proj.ptr as *mut f32,
                std::ptr::null(),
                std::ptr::null(),
                tn.ptr as *const f32,
                inj.norm.ptr as *mut f32,
                inj.xq.ptr,
                n_embd_i,
                b_pad as i32,
                self.rms_eps,
                0.0,
                kv_fuse,
            );
            if kv_q8 && kv_fuse == 0 {
                ops::rad_quantize_q8_1(s, inj.norm.ptr as *const f32, inj.xq.ptr, n_embd_i, b_pad as i32);
            }
        }
        let d_pos = d_meta;
        let d_kv_pos = unsafe { d_meta.add(64) };
        let d_off = unsafe { d_meta.add(128) };
        let d_len = unsafe { d_meta.add(144) };
        let caps_i = [ring_cap_i; 16];
        let nu_arg = -(1000 + n_users as i32);
        let max_pair_b = if cfg!(target_os = "macos") { 16 } else { 128 };
        for (li, l) in self.layers.iter().enumerate() {
            let mut kv_pair_done = false;
            if b_pad >= 1
                && b_pad <= max_pair_b
                && matches!(l.k_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && l.k_proj.fmt == l.v_proj.fmt
                && l.k_proj.bias.is_none()
                && l.v_proj.bias.is_none()
            {
                let k_arg = if l.k_proj.fmt == LinearFormat::Q8_0 { -(l.k_proj.n_in as i32) } else { l.k_proj.n_in as i32 };
                kv_pair_done = unsafe {
                    ops_ext::rad_llm_pair_q4_b14(
                        s,
                        l.k_proj.w.ptr as *const u8,
                        l.v_proj.w.ptr as *const u8,
                        inj.xq.ptr,
                        inj.k.ptr as *mut f32,
                        inj.v.ptr as *mut f32,
                        l.k_proj.n_out as i32,
                        l.v_proj.n_out as i32,
                        k_arg,
                        b_pad as i32,
                    ) == 0
                };
            }
            if !kv_pair_done {
                l.k_proj.matmul_prequant(s, inj.xq.ptr, inj.norm.ptr as *const f32, inj.k.ptr as *mut f32, b_pad)?;
                l.v_proj.matmul_prequant(s, inj.xq.ptr, inj.norm.ptr as *const f32, inj.v.ptr as *mut f32, b_pad)?;
            }
            let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let d_kc = unsafe { d_mp.add(li * 32) as *const *mut u16 };
            let d_vc = unsafe { d_mp.add(li * 32 + 16) as *const *mut u16 };
            let rc = unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv_multi(
                    s,
                    inj.q_dummy.ptr as *mut f32,
                    inj.k.ptr as *mut f32,
                    inj.v.ptr as *const f32,
                    qn_ptr,
                    kn_ptr,
                    d_kc,
                    d_vc,
                    d_off,
                    d_len,
                    caps_i.as_ptr(),
                    d_pos,
                    d_kv_pos,
                    nu_arg,
                    max_ku_cap as i32,
                    0,
                    self.n_kv_heads as i32,
                    self.head_dim as i32,
                    self.head_dim as i32,
                    self.rope_theta,
                    self.rms_eps,
                    1,
                    0.0,
                    1,
                )
            };
            if rc != 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn inject_ring_accepted_multi_dev(
        &mut self,
        target: &StandardLlm,
        seqs: &[usize],
        offsets: &[usize],
        acc_lens: &[usize],
        pos0s: &[usize],
    ) -> Result<()> {
        if target.tt_qwen4.is_some() || target.tt_muse().is_some() {
            return Ok(());
        }
        let w = self.cfg.tap_ring_window;
        if w == 0 || seqs.is_empty() {
            return Ok(());
        }
        for &sq in seqs {
            self.ensure_ring_slot(sq)?;
        }
        let s = target.stream_handle();
        let n_taps = self.cfg.tap_layers.len();
        let mut flat_ids: Vec<i32> = Vec::new();
        let mut pos_ids: Vec<i32> = Vec::new();
        let mut kv_ids: Vec<i32> = Vec::new();
        let mut user_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(seqs.len());
        for u in 0..seqs.len() {
            let start = flat_ids.len();
            let a = acc_lens[u];
            for j in 0..a {
                flat_ids.push((offsets[u] + j) as i32);
                pos_ids.push((pos0s[u] + j) as i32);
                kv_ids.push(Self::ring_slot_for_pos(pos0s[u] + j, w) as i32);
            }
            user_spans.push((seqs[u], start, a));
        }
        let tot = flat_ids.len();
        if tot == 0 {
            return Ok(());
        }
        let cap_toks = self.ring_inj.as_ref().unwrap().cap_toks;
        if tot > cap_toks {
            for u in 0..seqs.len() {
                if acc_lens[u] > 0 {
                    let path: Vec<i32> = (0..acc_lens[u]).map(|j| (offsets[u] + j) as i32).collect();
                    self.inject_ring_accepted_dev(seqs[u], target, &path, pos0s[u])?;
                }
            }
            return Ok(());
        }
        let max_acc_u = acc_lens.iter().copied().max().unwrap_or(0);
        let max_ku_cap = self.cfg.n_mask.min(16);
        let b_pad = if tot <= 4 { 4 } else if tot <= 8 { 8 } else if tot <= 16 { 16 } else if tot <= 32 { 32 } else { 64 };
        let can_inj_graph = !cfg!(target_os = "macos")
            && seqs.len() <= 16
            && tot <= 64
            && b_pad <= cap_toks
            && max_acc_u > 0
            && max_acc_u <= max_ku_cap
            && self.head_dim <= 256
            && unsafe { ops_ext::rad_llm_multi_dev_ptrs_supported() != 0 };
        if can_inj_graph {
            self.ensure_multi_bufs(seqs.len())?;
            {
                let inj = self.ring_inj.as_mut().unwrap();
                target.gather_tree_cap_feats_to_dev(&flat_ids, inj.feats.ptr as *mut f32, n_taps, s)?;
            }
            let mut meta = [0i32; 160];
            for j in 0..tot {
                meta[j] = pos_ids[j];
                meta[64 + j] = kv_ids[j];
            }
            for u in 0..seqs.len() {
                meta[128 + u] = user_spans[u].1 as i32;
                meta[144 + u] = user_spans[u].2 as i32;
            }
            let used_pin = if let Some(ref pin) = self.h_pin {
                if pin.len >= 6144 + 160 * 4 {
                    unsafe {
                        let dst_h = (pin.ptr as *mut u8).add(6144);
                        std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, dst_h, 160 * 4);
                        rad_hip::hipMemcpyAsync(
                            self.m_inj_meta.as_ref().unwrap().ptr,
                            dst_h as *const core::ffi::c_void,
                            160 * 4,
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            s,
                        ) == rad_hip::HIP_SUCCESS
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !used_pin {
                let mb = unsafe { std::slice::from_raw_parts(meta.as_ptr() as *const u8, 160 * 4) };
                Self::copy_small_h2d(self.m_inj_meta.as_mut().unwrap(), mb, s)?;
            }
            if self.m_multi_ptrs_seqs.as_slice() != seqs {
                let mut host_ptrs = vec![0u64; (self.layers.len() * 32).max(32)];
                for li in 0..self.layers.len() {
                    let base = li * 32;
                    for (u, &sq) in seqs.iter().enumerate() {
                        let slot = &self.ring_slots[sq];
                        host_ptrs[base + u] = slot.k_ring[li].ptr as u64;
                        host_ptrs[base + 16 + u] = slot.v_ring[li].ptr as u64;
                    }
                }
                let raw = unsafe { std::slice::from_raw_parts(host_ptrs.as_ptr() as *const u8, host_ptrs.len() * 8) };
                dev_copy_from(self.m_multi_ptrs.as_mut().unwrap(), raw, Some(s))?;
                self.m_multi_ptrs_seqs.clear();
                self.m_multi_ptrs_seqs.extend_from_slice(seqs);
            }
            let ring_cap_i = self.ring_cap() as i32;
            let can_graph = std::env::var("RAD_MULTI_GRAPH").map(|v| v != "0").unwrap_or(true)
                && std::env::var("RAD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
            let gkey = (seqs.len(), b_pad);
            let mut ran = false;
            if can_graph {
                let have_g = self.m_inj_graphs.iter().any(|(nu, bt, _)| *nu == gkey.0 && *bt == gkey.1);
                let failed_g = self.m_inj_failed.iter().any(|k| *k == gkey);
                let warmed_g = self.m_inj_warmed.iter().any(|k| *k == gkey);
                if !have_g && !failed_g {
                    if !warmed_g {
                        self.m_inj_warmed.push(gkey);
                        if self.enqueue_ring_inj_multi_body(s, seqs.len(), b_pad, max_ku_cap, ring_cap_i)? {
                            ran = true;
                        }
                    } else {
                        unsafe { rad_hip::hipStreamSynchronize(s); }
                        let mut cap_ok = false;
                        let cap = unsafe {
                            CapturedGraph::capture(|gs| {
                                if let Ok(true) = self.enqueue_ring_inj_multi_body(gs, seqs.len(), b_pad, max_ku_cap, ring_cap_i) {
                                    cap_ok = true;
                                }
                            })
                        };
                        if let (true, Ok(g)) = (cap_ok, cap) {
                            if self.m_inj_graphs.len() >= 32 {
                                self.m_inj_graphs.remove(0);
                            }
                            self.m_inj_graphs.push((gkey.0, gkey.1, g));
                        } else {
                            self.m_inj_failed.push(gkey);
                        }
                    }
                }
                if !ran {
                    if let Some((_, _, ref g)) = self.m_inj_graphs.iter().find(|(nu, bt, _)| *nu == gkey.0 && *bt == gkey.1) {
                        g.launch_on(s).map_err(rad_hip::HipFail)?;
                        ran = true;
                    }
                }
            }
            if !ran {
                if self.enqueue_ring_inj_multi_body(s, seqs.len(), b_pad, max_ku_cap, ring_cap_i)? {
                    ran = true;
                }
            }
            if ran {
                for u in 0..seqs.len() {
                    self.ring_slots[seqs[u]].ring_len = pos0s[u] + acc_lens[u];
                }
                return Ok(());
            }
        }
        let n_embd_i = self.n_embd as i32;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let tfc = self.tap_fc.as_ref().ok_or_else(|| anyhow!("missing tap_fc for tap ring"))?;
        let tn = self.tap_norm.as_ref().ok_or_else(|| anyhow!("missing tap_norm for tap ring"))?;
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, tot * 4) };
        let kb = unsafe { std::slice::from_raw_parts(kv_ids.as_ptr() as *const u8, tot * 4) };
        let pin_ptr = self.h_pin.as_ref().map(|p| (p.ptr, p.len));
        {
            let inj = self.ring_inj.as_mut().unwrap();
            target.gather_tree_cap_feats_to_dev(&flat_ids, inj.feats.ptr as *mut f32, n_taps, s)?;
            let mut copied_pin = false;
            if !cfg!(target_os = "macos") {
                if let Some((hp, hlen)) = pin_ptr {
                    if 6144 + tot * 8 <= hlen {
                        unsafe {
                            let h0 = (hp as *mut u8).add(6144);
                            let h1 = h0.add(tot * 4);
                            std::ptr::copy_nonoverlapping(pb.as_ptr(), h0, pb.len());
                            std::ptr::copy_nonoverlapping(kb.as_ptr(), h1, kb.len());
                            let r0 = rad_hip::hipMemcpyAsync(inj.d_pos.ptr, h0 as *const core::ffi::c_void, pb.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                            let r1 = rad_hip::hipMemcpyAsync(inj.d_kv_pos.ptr, h1 as *const core::ffi::c_void, kb.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                            copied_pin = r0 == rad_hip::HIP_SUCCESS && r1 == rad_hip::HIP_SUCCESS;
                        }
                    }
                }
            }
            if !copied_pin {
                Self::copy_small_h2d(&mut inj.d_pos, pb, s)?;
                Self::copy_small_h2d(&mut inj.d_kv_pos, kb, s)?;
            }
        }
        let inj = self.ring_inj.as_ref().unwrap();
        tfc.matmul(s, inj.feats.ptr as *const f32, inj.xq.ptr, inj.proj.ptr as *mut f32, tot)?;
        let kv_q8 = matches!(self.layers[0].k_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        let kv_fuse = if kv_q8 && !cfg!(target_os = "macos") && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                s,
                inj.proj.ptr as *mut f32,
                std::ptr::null(),
                std::ptr::null(),
                tn.ptr as *const f32,
                inj.norm.ptr as *mut f32,
                inj.xq.ptr,
                n_embd_i,
                tot as i32,
                self.rms_eps,
                0.0,
                kv_fuse,
            );
            if kv_q8 && kv_fuse == 0 {
                ops::rad_quantize_q8_1(s, inj.norm.ptr as *const f32, inj.xq.ptr, n_embd_i, tot as i32);
            }
        }
        let max_pair_b = if cfg!(target_os = "macos") { 16 } else { 128 };
        let ring_cap_i = self.ring_cap() as i32;
        let mut nz_seqs = [0usize; 16];
        let mut nz_offs = [0i32; 16];
        let mut nz_lens = [0i32; 16];
        let nz_caps = [ring_cap_i; 16];
        let mut nz_n = 0usize;
        let mut max_acc_u = 0i32;
        if !cfg!(target_os = "macos") && user_spans.len() <= 16 {
            for &(sq, start, len) in &user_spans {
                if len > 0 {
                    nz_seqs[nz_n] = sq;
                    nz_offs[nz_n] = start as i32;
                    nz_lens[nz_n] = len as i32;
                    if len as i32 > max_acc_u {
                        max_acc_u = len as i32;
                    }
                    nz_n += 1;
                }
            }
        }
        for (li, l) in self.layers.iter().enumerate() {
            let mut kv_pair_done = false;
            if tot >= 1
                && tot <= max_pair_b
                && matches!(l.k_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && l.k_proj.fmt == l.v_proj.fmt
                && l.k_proj.bias.is_none()
                && l.v_proj.bias.is_none()
            {
                let k_arg = if l.k_proj.fmt == LinearFormat::Q8_0 { -(l.k_proj.n_in as i32) } else { l.k_proj.n_in as i32 };
                kv_pair_done = unsafe {
                    ops_ext::rad_llm_pair_q4_b14(
                        s,
                        l.k_proj.w.ptr as *const u8,
                        l.v_proj.w.ptr as *const u8,
                        inj.xq.ptr,
                        inj.k.ptr as *mut f32,
                        inj.v.ptr as *mut f32,
                        l.k_proj.n_out as i32,
                        l.v_proj.n_out as i32,
                        k_arg,
                        tot as i32,
                    ) == 0
                };
            }
            if !kv_pair_done {
                l.k_proj.matmul_prequant(s, inj.xq.ptr, inj.norm.ptr as *const f32, inj.k.ptr as *mut f32, tot)?;
                l.v_proj.matmul_prequant(s, inj.xq.ptr, inj.norm.ptr as *const f32, inj.v.ptr as *mut f32, tot)?;
            }
            let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let mut multi_ok = false;
            if nz_n > 0 && max_acc_u > 0 {
                let mut kc_ptrs = [std::ptr::null_mut::<u16>(); 16];
                let mut vc_ptrs = [std::ptr::null_mut::<u16>(); 16];
                for u in 0..nz_n {
                    let slot = &self.ring_slots[nz_seqs[u]];
                    kc_ptrs[u] = slot.k_ring[li].ptr as *mut u16;
                    vc_ptrs[u] = slot.v_ring[li].ptr as *mut u16;
                }
                multi_ok = unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv_multi(
                        s,
                        inj.q_dummy.ptr as *mut f32,
                        inj.k.ptr as *mut f32,
                        inj.v.ptr as *const f32,
                        qn_ptr,
                        kn_ptr,
                        kc_ptrs.as_ptr(),
                        vc_ptrs.as_ptr(),
                        nz_offs.as_ptr(),
                        nz_lens.as_ptr(),
                        nz_caps.as_ptr(),
                        inj.d_pos.ptr as *const i32,
                        inj.d_kv_pos.ptr as *const i32,
                        nz_n as i32,
                        max_acc_u,
                        0,
                        self.n_kv_heads as i32,
                        self.head_dim as i32,
                        self.head_dim as i32,
                        self.rope_theta,
                        self.rms_eps,
                        1,
                        0.0,
                        1,
                    ) == 0
                };
            }
            if !multi_ok {
                for &(sq, start, len) in &user_spans {
                    if len == 0 {
                        continue;
                    }
                    let slot = &self.ring_slots[sq];
                    unsafe {
                        ops_ext::rad_llm_qk_norm_rope_kv(
                            s,
                            inj.q_dummy.ptr as *mut f32,
                            (inj.k.ptr as *mut f32).add(start * kv_dim),
                            (inj.v.ptr as *const f32).add(start * kv_dim),
                            qn_ptr,
                            kn_ptr,
                            slot.k_ring[li].ptr as *mut u16,
                            slot.v_ring[li].ptr as *mut u16,
                            (inj.d_pos.ptr as *const i32).add(start),
                            (inj.d_kv_pos.ptr as *const i32).add(start),
                            len as i32,
                            0,
                            self.n_kv_heads as i32,
                            self.head_dim as i32,
                            self.head_dim as i32,
                            ring_cap_i,
                            self.rope_theta,
                            self.rms_eps,
                            1,
                            0.0,
                            1,
                        );
                    }
                }
            }
        }
        for u in 0..seqs.len() {
            self.ring_slots[seqs[u]].ring_len = pos0s[u] + acc_lens[u];
        }
        Ok(())
    }

    pub fn configure_target(&self, target: &mut StandardLlm) -> Result<()> {
        if !self.cfg.tap_layers.is_empty() && self.tap_fc.is_some() {
            target.set_anchor_tap_layers(&self.cfg.tap_layers)?;
        }
        Ok(())
    }

    pub fn index_prompt(&mut self, prompt: &[i32], first_tok: i32) {
        self.suffix.reset();
        self.hybrid.index_prompt(prompt);
        self.hybrid.push(first_tok);
        self.copy_mode_active = false;
        self.suffix_ramp_stage = 0;
        self.last_suffix_draft_len = 0;
        self.suffix.index_prompt(prompt);
        self.suffix.push(first_tok);
    }

    pub fn observe_tokens(&mut self, toks: &[i32]) {
        self.suffix.extend(toks);
        self.hybrid.extend(toks);
    }

    fn adaptive_suffix_cap(&self, max_len: usize, tt_min_stage: usize) -> usize {
        const BUCKETS: [usize; 6] = [16, 32, 48, 64, 96, 128];
        let min_stage = (if self.cfg.window_size >= 16 { 1 } else { 0 }).max(tt_min_stage);
        let stage = if self.copy_mode_active {
            self.suffix_ramp_stage.max(min_stage).min(5)
        } else {
            min_stage
        };
        (BUCKETS[stage].saturating_sub(1)).min(max_len)
    }

    fn update_suffix_ramp(&mut self, num_accepted: usize) {
        let proposed = self.last_suffix_draft_len;
        self.last_suffix_draft_len = 0;
        if proposed == 0 {
            return;
        }
        let min_stage = if self.cfg.window_size >= 16 { 1 } else { 0 };
        if num_accepted * 10 >= proposed * 6 && num_accepted >= 10 {
            self.suffix_ramp_stage = (self.suffix_ramp_stage.max(min_stage) + 1).min(5);
        } else if num_accepted == 0 {
            self.suffix_ramp_stage = min_stage;
        } else if num_accepted * 10 < proposed * 4 || num_accepted <= 4 {
            self.suffix_ramp_stage = min_stage;
        } else {
            self.suffix_ramp_stage = self.suffix_ramp_stage.saturating_sub(1).max(min_stage);
        }
    }

    pub fn propose_suffix(&mut self, anchor_tok: i32, max_len: usize, min_suf: usize) -> Option<UBTreeProposal> {
        self.propose_suffix_with_stage(anchor_tok, max_len, min_suf, 0)
    }

    pub fn propose_suffix_with_stage(&mut self, anchor_tok: i32, max_len: usize, min_suf: usize, tt_min_stage: usize) -> Option<UBTreeProposal> {
        if !self.use_suffix {
            return None;
        }
        let cap = self.adaptive_suffix_cap(max_len.clamp(1, 127), tt_min_stage);
        if self.copy_mode_active {
            if let Some((mlen, is_fwd, mut suf)) = self.suffix.match_local_prompt(cap, true, 12) {
                if suf.len() >= min_suf.max(2) && mlen >= 2 {
                    let lim = if !is_fwd && mlen <= 3 {
                        3.min(cap)
                    } else if mlen == 2 {
                        47.min(cap)
                    } else {
                        cap
                    };
                    if suf.len() > lim {
                        suf.truncate(lim);
                    }
                    self.last_suffix_draft_len = suf.len();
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
        let (mlen, mut suf) = self.suffix.match_local(cap)?;
        let strong_neural = self.cfg.tap_ring_window > 0 || self.cfg.window_size >= 8;
        if !self.copy_mode_active && self.cfg.window_size >= 16 && (mlen < 6 || suf.len() < 16) {
            return None;
        }
        let min_m = if self.copy_mode_active { 2 } else if tt_min_stage >= 1 { 3 } else { 4 };
        if mlen < min_m || suf.len() < min_suf.max(2) {
            return None;
        }
        let lim = if self.copy_mode_active {
            if mlen == 2 {
                24.min(cap)
            } else if mlen == 3 {
                31.min(cap)
            } else {
                cap
            }
        } else if strong_neural {
            if mlen <= 5 {
                15.min(cap)
            } else if mlen <= 8 {
                31.min(cap)
            } else {
                cap
            }
        } else {
            cap
        };
        if suf.len() > lim {
            suf.truncate(lim);
        }
        self.last_suffix_draft_len = suf.len();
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
        let mut hbuf = [0i32; HYBRID_MAX_DRAFT];
        if let Some(meta) = self.hybrid.propose_stage0_into(anchor_tok, corpus, stats, cap + 1, &mut hbuf) {
            let take = meta.len.min(cap);
            if take >= 2 && (meta.diff_verified || meta.match_len >= 6 || self.copy_mode_active) {
                self.last_suffix_draft_len = take;
                let n = 1 + take;
                let mut tokens = Vec::with_capacity(n);
                tokens.push(anchor_tok);
                tokens.extend_from_slice(&hbuf[..take]);
                let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
                let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
                let anc: Vec<u64> = (0..n)
                    .map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 })
                    .collect();
                return Some(UBTreeProposal { tokens, parents, depths, anc });
            }
        }
        if self.df2_selector.is_some() {
            if let Some(sp) = self.propose_suffix(anchor_tok, cap.min(127), if self.copy_mode_active { 2 } else { 4 }) {
                return Some(sp);
            }
            let mut draft = self.suffix.propose_adaptive(corpus, stats, cap, 4, 0.20, 2.2)?;
            let lim = if draft.match_len <= 5 {
                15.min(cap)
            } else if draft.match_len <= 8 {
                31.min(cap)
            } else if draft.match_len <= 14 {
                63.min(cap)
            } else {
                cap
            };
            if draft.tokens.len() > lim {
                draft.tokens.truncate(lim);
            }
            let n = 1 + draft.tokens.len();
            let mut tokens = Vec::with_capacity(n);
            tokens.push(anchor_tok);
            tokens.extend_from_slice(&draft.tokens);
            let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
            let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
            let anc: Vec<u64> = (0..n).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
            return Some(UBTreeProposal { tokens, parents, depths, anc });
        }
        let strong_neural = self.cfg.tap_ring_window > 0 || self.cfg.window_size >= 8;
        if strong_neural {
            if let Some(sp) = self.propose_suffix(anchor_tok, cap.min(127), 2) {
                return Some(sp);
            }
            let mut draft = self.suffix.propose_adaptive(corpus, stats, cap, 4, 0.20, 2.2)?;
            let lim = if draft.match_len <= 5 {
                15.min(cap)
            } else if draft.match_len <= 8 {
                31.min(cap)
            } else if draft.match_len <= 14 {
                63.min(cap)
            } else {
                cap
            };
            if draft.tokens.len() > lim {
                draft.tokens.truncate(lim);
            }
            let n = 1 + draft.tokens.len();
            let mut tokens = Vec::with_capacity(n);
            tokens.push(anchor_tok);
            tokens.extend_from_slice(&draft.tokens);
            let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
            let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
            let anc: Vec<u64> = (0..n).map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 }).collect();
            return Some(UBTreeProposal { tokens, parents, depths, anc });
        }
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
        let max_add_raw = max_total.saturating_sub(cur_n).min(avail_ctx.saturating_sub(cur_n + 1));
        let max_add = self.adaptive_suffix_cap(max_add_raw, 0);
        if max_add < 2 {
            return;
        }
        if !is_linear {
            if self.df2_selector.is_none() || cur_n < 4 || cur_n >= 63 {
                return;
            }
            let mut leaf = 0usize;
            for i in 1..cur_n {
                if prop.depths[i] > prop.depths[leaf] {
                    leaf = i;
                }
            }
            if prop.depths[leaf] < 3 {
                return;
            }
            let mut path_rev = Vec::with_capacity(prop.depths[leaf] as usize);
            let mut cur = leaf;
            while cur > 0 {
                path_rev.push(prop.tokens[cur]);
                let p = prop.parents[cur];
                if p < 0 {
                    break;
                }
                cur = p as usize;
            }
            path_rev.reverse();
            let cap_add = max_add.min(63usize.saturating_sub(cur_n));
            if cap_add < 2 {
                return;
            }
            let mut gbuf = [0i32; HYBRID_MAX_DRAFT];
            let g_len = self.hybrid.propose_graft_into(&path_rev, corpus, stats, cap_add, &mut gbuf);
            if g_len >= 2 {
                let mut parent = leaf as i32;
                let mut depth = prop.depths[leaf];
                let mut anc = prop.anc[leaf];
                for &tok in &gbuf[..g_len] {
                    let idx = prop.tokens.len();
                    if idx >= 63 {
                        break;
                    }
                    depth += 1;
                    anc |= 1u64 << (idx as u32);
                    prop.tokens.push(tok);
                    prop.parents.push(parent);
                    prop.depths.push(depth);
                    prop.anc.push(anc);
                    parent = idx as i32;
                }
                return;
            }
            let ext_opt = if self.suffix.prompt_len() >= 64 || self.copy_mode_active {
                let min_m = if self.copy_mode_active { 3 } else { 4 };
                self.suffix
                    .match_after_tail_prompt(&path_rev, cap_add, false, 2)
                    .filter(|(mlen, ext)| *mlen >= min_m && ext.len() >= 2)
                    .map(|(_, ext)| ext)
                    .or_else(|| self.suffix.propose_graft(&path_rev, corpus, stats, cap_add, 4, 0.25, 2.2))
            } else {
                self.suffix.propose_graft(&path_rev, corpus, stats, cap_add, 6, 0.35, 3.0)
            };
            if let Some(ext) = ext_opt {
                let mut parent = leaf as i32;
                let mut depth = prop.depths[leaf];
                let mut anc = prop.anc[leaf];
                for tok in ext {
                    let idx = prop.tokens.len();
                    if idx >= 63 {
                        break;
                    }
                    depth += 1;
                    anc |= 1u64 << (idx as u32);
                    prop.tokens.push(tok);
                    prop.parents.push(parent);
                    prop.depths.push(depth);
                    prop.anc.push(anc);
                    parent = idx as i32;
                }
            }
            return;
        }
        if self.df2_selector.is_some() {
            if cur_n < 4 {
                return;
            }
            if self.suffix.prompt_len() >= 64 || self.copy_mode_active {
                let min_m = if self.copy_mode_active { 3 } else { 4 };
                if let Some((mlen, ext)) = self.suffix.match_after_tail_prompt(&prop.tokens[1..], max_add, false, 2) {
                    if mlen >= min_m && ext.len() >= 2 {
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
            }
            if let Some(ext) = self.suffix.propose_graft(&prop.tokens[1..], corpus, stats, max_add, 4, 0.25, 2.0) {
                for tok in ext {
                    let idx = prop.tokens.len();
                    prop.tokens.push(tok);
                    prop.parents.push(idx as i32 - 1);
                    prop.depths.push(idx as i32);
                    prop.anc.push(if idx >= 63 { u64::MAX } else { (1u64 << (idx + 1)) - 1 });
                }
            }
            return;
        }
        let prompt_long = self.suffix.prompt_len() >= 64;
        if prompt_long || self.copy_mode_active {
            let mut best_graft: Option<(usize, usize, Vec<i32>)> = None;
            let draft_n = cur_n - 1;
            let min_graft_m = if self.copy_mode_active {
                4
            } else if self.cfg.window_size >= 16 {
                8
            } else {
                6
            };
            let j_start = if self.copy_mode_active || self.cfg.tap_ring_window == 0 {
                1
            } else {
                draft_n.saturating_sub(2).max(1)
            };
            for j in j_start..=draft_n {
                let keep_n = 1 + j;
                let max_add_j = max_total.saturating_sub(keep_n).min(avail_ctx.saturating_sub(keep_n + 1));
                if max_add_j < 2 {
                    continue;
                }
                if let Some((mlen, ext)) = self.suffix.match_after_tail_prompt(&prop.tokens[1..=j], max_add_j, false, 2) {
                    if mlen >= min_graft_m && ext.len() >= 2 {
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
        if self.cfg.tap_ring_window > 0 && !self.copy_mode_active {
            return;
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
        if num_accepted >= 6 {
            self.copy_mode_active = true;
        }
        if self.last_suffix_draft_len == 0 && num_accepted >= 12 {
            let min_s = if self.cfg.window_size >= 16 { 2 } else { 1 };
            self.suffix_ramp_stage = self.suffix_ramp_stage.max(min_s);
        }
        self.update_suffix_ramp(num_accepted);
        self.suffix.observe_prompt_verdict(num_accepted);
        self.suffix.observe_verdict(stats, num_accepted);
        self.hybrid.observe_verdict(stats, num_accepted);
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

    fn enqueue_adapter_body(&self, s: HipStream, seq: usize, target: &StandardLlm, use_dpos: bool, run_k: usize) -> Result<()> {
        let n_mask = run_k.clamp(1, self.cfg.n_mask);
        let h_i = self.n_embd as i32;
        let nm_i = n_mask as i32;
        let nqh_i = self.n_q_heads as i32;
        let nkvh_i = self.n_kv_heads as i32;
        let dh_i = self.head_dim as i32;
        let rank_i = self.mlp_rank as i32;
        let can_fuse_q8 = (!cfg!(target_os = "macos") || n_mask == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0;
        let ring_w = self.cfg.tap_ring_window;
        let conv_gs = self.cfg.conv_group_size as i32;

        if ring_w > 0 {
            target.embed_tokens_raw_into_dev_on(s, self.d_mask_ids.ptr as *const i32, self.x.ptr as *mut f32, n_mask)?;
        } else {
            target.embed_tokens_into_dev_on(s, self.d_mask_ids.ptr as *const i32, self.x.ptr as *mut f32, n_mask)?;
        }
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
        if ring_w == 0 {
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
        }
        let mut pending_delta = false;

        for (li, l) in self.layers.iter().enumerate() {
            let has_aconv = conv_gs > 0 && l.attn_conv_proj.is_some() && l.attn_conv_base.is_some() && self.dyn_buf.is_some() && self.x_conv.is_some();
            let attn_q8 = matches!(l.q_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let aconv_q8 = l.attn_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let attn_fuse = if ((has_aconv && aconv_q8) || (!has_aconv && attn_q8)) && can_fuse_q8 { 1 } else { 0 };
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
            }
            let attn_in_ptr = if has_aconv {
                let cp = l.attn_conv_proj.as_ref().unwrap();
                let cb = l.attn_conv_base.as_ref().unwrap();
                let db = self.dyn_buf.as_ref().unwrap();
                let xc = self.x_conv.as_ref().unwrap();
                if attn_fuse != 0 {
                    cp.matmul_prequant(s, self.xq.ptr, self.x_norm.ptr as *const f32, db.ptr as *mut f32, n_mask)?;
                } else {
                    cp.matmul(s, self.x_norm.ptr as *const f32, self.xq.ptr, db.ptr as *mut f32, n_mask)?;
                }
                let conv_q8_ok = attn_q8 && (self.n_embd & 31) == 0 && unsafe {
                    ops::rad_dflash2_conv_q8(s, self.x_norm.ptr as *const f32, db.ptr as *const f32, cb.ptr as *const f32, self.xq.ptr, h_i, nm_i, conv_gs, 0, nm_i) == 0
                };
                if !conv_q8_ok {
                    unsafe {
                        ops::rad_dflash2_conv(s, self.x_norm.ptr as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xc.ptr as *mut f32, h_i, nm_i, conv_gs, 0, nm_i);
                        if attn_q8 {
                            ops::rad_quantize_q8_1(s, xc.ptr as *const f32, self.xq.ptr, h_i, nm_i);
                        }
                    }
                }
                xc.ptr as *const f32
            } else {
                if attn_q8 && attn_fuse == 0 {
                    unsafe {
                        ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq.ptr, h_i, nm_i);
                    }
                }
                self.x_norm.ptr as *const f32
            };
            let max_qkv_b = if cfg!(target_os = "macos") { 16 } else { 128 };
            let min_qkv_b = if l.q_proj.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
            let mut qkv_done = false;
            if n_mask >= min_qkv_b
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
                l.q_proj.matmul_prequant(s, self.xq.ptr, attn_in_ptr, self.q.ptr as *mut f32, n_mask)?;
                l.k_proj.matmul_prequant(s, self.xq.ptr, attn_in_ptr, self.k.ptr as *mut f32, n_mask)?;
                l.v_proj.matmul_prequant(s, self.xq.ptr, attn_in_ptr, self.v.ptr as *mut f32, n_mask)?;
            }

            let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            if ring_w > 0 {
                let slot = self.ring_slots.get(seq).ok_or_else(|| anyhow!("missing tap ring slot {seq}"))?;
                let ring_kv_len = slot.ring_len.min(ring_w) as i32;
                let ring_cap = self.ring_cap() as i32;
                let anc_ptr = if self.cfg.causal_block {
                    self.d_causal_anc.ptr as *const u64
                } else {
                    std::ptr::null()
                };
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        s,
                        self.q.ptr as *mut f32,
                        self.k.ptr as *mut f32,
                        self.v.ptr as *const f32,
                        qn_ptr,
                        kn_ptr,
                        slot.k_ring[li].ptr as *mut u16,
                        slot.v_ring[li].ptr as *mut u16,
                        self.d_pos_ids.ptr as *const i32,
                        self.d_ring_kv_pos.ptr as *const i32,
                        nm_i,
                        nqh_i,
                        nkvh_i,
                        dh_i,
                        dh_i,
                        ring_cap,
                        self.rope_theta,
                        self.rms_eps,
                        1,
                        0.0,
                        1,
                    );
                    let mut gqa_q8_ok = false;
                    let attn_rc = if use_dpos {
                        if !cfg!(target_os = "macos")
                            && self.head_dim == 128
                            && matches!(l.o_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                            && self.n_q_heads * self.head_dim == l.o_proj.n_in
                        {
                            gqa_q8_ok = ops_ext::rad_llm_gqa_tree_dpos(
                                s,
                                self.q.ptr as *const f32,
                                slot.k_ring[li].ptr as *const u16,
                                slot.v_ring[li].ptr as *const u16,
                                anc_ptr,
                                self.xq.ptr as *mut f32,
                                self.d_ring_kv_pos.ptr as *const i32,
                                nm_i,
                                nqh_i,
                                nkvh_i,
                                -dh_i,
                                ring_cap,
                                0,
                                0.0,
                            ) == 0;
                        }
                        if gqa_q8_ok {
                            0
                        } else {
                            ops_ext::rad_llm_gqa_tree_dpos(
                                s,
                                self.q.ptr as *const f32,
                                slot.k_ring[li].ptr as *const u16,
                                slot.v_ring[li].ptr as *const u16,
                                anc_ptr,
                                self.attn_out.ptr as *mut f32,
                                self.d_ring_kv_pos.ptr as *const i32,
                                nm_i,
                                nqh_i,
                                nkvh_i,
                                dh_i,
                                ring_cap,
                                0,
                                0.0,
                            )
                        }
                    } else {
                        ops_ext::rad_llm_gqa_tree(
                            s,
                            self.q.ptr as *const f32,
                            slot.k_ring[li].ptr as *const u16,
                            slot.v_ring[li].ptr as *const u16,
                            anc_ptr,
                            self.attn_out.ptr as *mut f32,
                            ring_kv_len,
                            nm_i,
                            nqh_i,
                            nkvh_i,
                            dh_i,
                            ring_cap,
                            0,
                            0.0,
                        )
                    };
                    if attn_rc != 0 {
                        bail!("dStreamer ring-KV NAX attention kernel failed rc={attn_rc}");
                    }
                    let mut o_conv_fused = false;
                    if gqa_q8_ok
                        && has_aconv
                        && !cfg!(target_os = "macos")
                        && l.o_proj.fmt == LinearFormat::Q4_0
                        && l.o_proj.bias.is_none()
                        && l.o_proj.lora.is_empty()
                        && matches!(n_mask, 4 | 6 | 8)
                        && (l.o_proj.n_in & 31) == 0
                        && conv_gs > 0
                        && (self.n_embd % (conv_gs as usize)) == 0
                    {
                        let cb = l.attn_conv_base.as_ref().unwrap();
                        let db = self.dyn_buf.as_ref().unwrap();
                        o_conv_fused = ops::rad_dflash2_proj_conv_add_q4(
                            s,
                            l.o_proj.w.ptr as *const u8,
                            self.xq.ptr,
                            db.ptr as *const f32,
                            cb.ptr as *const f32,
                            self.x.ptr as *mut f32,
                            h_i,
                            l.o_proj.n_in as i32,
                            conv_gs,
                            1,
                            nm_i,
                        ) == 0;
                    }
                    if !o_conv_fused {
                        if gqa_q8_ok {
                            l.o_proj.matmul_prequant(s, self.xq.ptr, self.attn_out.ptr as *const f32, self.proj_out.ptr as *mut f32, n_mask)?;
                        } else {
                            l.o_proj.matmul(s, self.attn_out.ptr as *const f32, self.xq.ptr, self.proj_out.ptr as *mut f32, n_mask)?;
                        }
                        if has_aconv {
                            let cb = l.attn_conv_base.as_ref().unwrap();
                            let db = self.dyn_buf.as_ref().unwrap();
                            ops::rad_dflash2_conv_add(s, self.proj_out.ptr as *const f32, db.ptr as *const f32, cb.ptr as *const f32, self.x.ptr as *mut f32, h_i, nm_i, conv_gs, 1, nm_i);
                        }
                    }
                }
            } else {
                let kv = target.target_kv_view(seq, l.target_layer_idx)?;
                let eff_win = match (self.cfg.attn_window, kv.swa_window) {
                    (aw, sw) if aw > 0 && sw > 0 => (aw as i32).min(sw),
                    (aw, _) if aw > 0 => aw as i32,
                    (_, sw) => sw,
                };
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
                if has_aconv {
                    let cb = l.attn_conv_base.as_ref().unwrap();
                    let db = self.dyn_buf.as_ref().unwrap();
                    unsafe {
                        ops::rad_dflash2_conv_add(s, self.proj_out.ptr as *const f32, db.ptr as *const f32, cb.ptr as *const f32, self.x.ptr as *mut f32, h_i, nm_i, conv_gs, 1, nm_i);
                    }
                }
            }
            let attn_delta = if has_aconv {
                std::ptr::null()
            } else {
                self.proj_out.ptr as *const f32
            };
            let has_mconv = conv_gs > 0 && l.mlp_conv_proj.is_some() && l.mlp_conv_base.is_some() && self.dyn_buf.is_some() && self.x_conv.is_some();
            let mlp_fmt = l
                .gate_up_proj
                .as_ref()
                .or(l.gate_proj.as_ref())
                .map(|g| g.fmt)
                .unwrap_or(LinearFormat::Bf16);
            let mlp_q8 = matches!(mlp_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let mconv_q8 = l.mlp_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let mlp_fuse = if ((has_mconv && mconv_q8) || (!has_mconv && mlp_q8)) && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s,
                    self.x.ptr as *mut f32,
                    attn_delta,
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
            }
            let mlp_in_ptr = if has_mconv {
                let cp = l.mlp_conv_proj.as_ref().unwrap();
                let cb = l.mlp_conv_base.as_ref().unwrap();
                let db = self.dyn_buf.as_ref().unwrap();
                let xc = self.x_conv.as_ref().unwrap();
                if mlp_fuse != 0 {
                    cp.matmul_prequant(s, self.xq.ptr, self.x_norm.ptr as *const f32, db.ptr as *mut f32, n_mask)?;
                } else {
                    cp.matmul(s, self.x_norm.ptr as *const f32, self.xq.ptr, db.ptr as *mut f32, n_mask)?;
                }
                let conv_q8_ok = mlp_q8 && (self.n_embd & 31) == 0 && unsafe {
                    ops::rad_dflash2_conv_q8(s, self.x_norm.ptr as *const f32, db.ptr as *const f32, cb.ptr as *const f32, self.xq.ptr, h_i, nm_i, conv_gs, 0, nm_i) == 0
                };
                if !conv_q8_ok {
                    unsafe {
                        ops::rad_dflash2_conv(s, self.x_norm.ptr as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xc.ptr as *mut f32, h_i, nm_i, conv_gs, 0, nm_i);
                        if mlp_q8 {
                            ops::rad_quantize_q8_1(s, xc.ptr as *const f32, self.xq.ptr, h_i, nm_i);
                        }
                    }
                }
                xc.ptr as *const f32
            } else {
                if mlp_q8 && mlp_fuse == 0 {
                    unsafe {
                        ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq.ptr, h_i, nm_i);
                    }
                }
                self.x_norm.ptr as *const f32
            };
            let mut m_conv_fused = false;
            let can_fuse_mconv = has_mconv
                && l.down_proj.fmt == LinearFormat::Q4_0
                && l.down_proj.bias.is_none()
                && l.down_proj.lora.is_empty()
                && matches!(n_mask, 4 | 6 | 8)
                && (l.down_proj.n_in & 31) == 0
                && conv_gs > 0
                && (self.n_embd % (conv_gs as usize)) == 0;
            if let Some(ref gu) = l.gate_up_proj {
                gu.matmul_prequant(s, self.xq.ptr, mlp_in_ptr, self.gate_up.ptr as *mut f32, n_mask)?;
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
                    if can_fuse_mconv {
                        let cb = l.mlp_conv_base.as_ref().unwrap();
                        let db = self.dyn_buf.as_ref().unwrap();
                        m_conv_fused = unsafe {
                            ops::rad_dflash2_proj_conv_add_q4(
                                s,
                                l.down_proj.w.ptr as *const u8,
                                self.xq.ptr,
                                db.ptr as *const f32,
                                cb.ptr as *const f32,
                                self.x.ptr as *mut f32,
                                h_i,
                                l.down_proj.n_in as i32,
                                conv_gs,
                                1,
                                nm_i,
                            ) == 0
                        };
                    }
                    if !m_conv_fused {
                        l.down_proj.matmul_prequant(s, self.xq.ptr, self.mlp_act.ptr as *const f32, self.proj_out.ptr as *mut f32, n_mask)?;
                    }
                } else {
                    unsafe {
                        ops_ext::rad_dstreamer_swiglu_split(s, self.gate_up.ptr as *const f32, self.mlp_act.ptr as *mut f32, nm_i, rank_i);
                    }
                    l.down_proj.matmul(s, self.mlp_act.ptr as *const f32, self.xq.ptr, self.proj_out.ptr as *mut f32, n_mask)?;
                }
            } else if let (Some(ref wg), Some(ref wu)) = (&l.gate_proj, &l.up_proj) {
                let max_gu_b = if cfg!(target_os = "macos") { 16 } else { 128 };
                let min_gu_b = if wg.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
                let mut gu_fused = false;
                if n_mask >= min_gu_b
                    && n_mask <= max_gu_b
                    && matches!(wg.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && wg.fmt == wu.fmt
                    && matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && wg.bias.is_none()
                    && wu.bias.is_none()
                {
                    let k_arg = if wg.fmt == LinearFormat::Q8_0 { -(wg.n_in as i32) } else { wg.n_in as i32 };
                    gu_fused = unsafe {
                        ops_ext::rad_llm_gu_act_q4_b4(
                            s,
                            wg.w.ptr as *const u8,
                            wu.w.ptr as *const u8,
                            self.xq.ptr,
                            self.mlp_act.ptr,
                            rank_i,
                            k_arg,
                            nm_i,
                            0,
                        ) == 0
                    };
                }
                if gu_fused {
                    if can_fuse_mconv {
                        let cb = l.mlp_conv_base.as_ref().unwrap();
                        let db = self.dyn_buf.as_ref().unwrap();
                        m_conv_fused = unsafe {
                            ops::rad_dflash2_proj_conv_add_q4(
                                s,
                                l.down_proj.w.ptr as *const u8,
                                self.mlp_act.ptr,
                                db.ptr as *const f32,
                                cb.ptr as *const f32,
                                self.x.ptr as *mut f32,
                                h_i,
                                l.down_proj.n_in as i32,
                                conv_gs,
                                1,
                                nm_i,
                            ) == 0
                        };
                    }
                    if !m_conv_fused {
                        l.down_proj.matmul_prequant(s, self.mlp_act.ptr, self.mlp_act.ptr as *const f32, self.proj_out.ptr as *mut f32, n_mask)?;
                    }
                } else {
                    let g_ptr = self.gate_up.ptr as *mut f32;
                    let u_ptr = unsafe { (self.gate_up.ptr as *mut f32).add(n_mask * self.mlp_rank) };
                    let tt_pair_ok = if let (LinearFormat::TtResident(hg), LinearFormat::TtResident(hu)) = (wg.fmt, wu.fmt) {
                        if wg.bias.is_none() && wu.bias.is_none() && wg.lora.is_empty() && wu.lora.is_empty() {
                            rad_tenstorrent::resident::matmul_pair_resident(
                                mlp_in_ptr,
                                hg,
                                hu,
                                g_ptr,
                                u_ptr,
                                n_mask,
                                wg.n_in,
                                wg.n_out,
                                wu.n_out,
                            )
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !tt_pair_ok {
                        wg.matmul_prequant(s, self.xq.ptr, mlp_in_ptr, g_ptr, n_mask)?;
                        wu.matmul_prequant(s, self.xq.ptr, mlp_in_ptr, u_ptr, n_mask)?;
                    }
                    let wq_mode = if matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.mlp_rank & 31) == 0 { 1 } else { 0 };
                    unsafe {
                        ops_ext::rad_llm_act_mul_q8(
                            s,
                            g_ptr as *const f32,
                            u_ptr as *const f32,
                            self.mlp_act.ptr as *mut f32,
                            self.xq.ptr,
                            rank_i,
                            nm_i,
                            0,
                            wq_mode,
                        );
                    }
                    if wq_mode != 0 {
                        if can_fuse_mconv {
                            let cb = l.mlp_conv_base.as_ref().unwrap();
                            let db = self.dyn_buf.as_ref().unwrap();
                            m_conv_fused = unsafe {
                                ops::rad_dflash2_proj_conv_add_q4(
                                    s,
                                    l.down_proj.w.ptr as *const u8,
                                    self.xq.ptr,
                                    db.ptr as *const f32,
                                    cb.ptr as *const f32,
                                    self.x.ptr as *mut f32,
                                    h_i,
                                    l.down_proj.n_in as i32,
                                    conv_gs,
                                    1,
                                    nm_i,
                                ) == 0
                            };
                        }
                        if !m_conv_fused {
                            l.down_proj.matmul_prequant(s, self.xq.ptr, self.mlp_act.ptr as *const f32, self.proj_out.ptr as *mut f32, n_mask)?;
                        }
                    } else {
                        l.down_proj.matmul(s, self.mlp_act.ptr as *const f32, self.xq.ptr, self.proj_out.ptr as *mut f32, n_mask)?;
                    }
                }
            }
            if has_mconv {
                if !m_conv_fused {
                    let cb = l.mlp_conv_base.as_ref().unwrap();
                    let db = self.dyn_buf.as_ref().unwrap();
                    unsafe {
                        ops::rad_dflash2_conv_add(s, self.proj_out.ptr as *const f32, db.ptr as *const f32, cb.ptr as *const f32, self.x.ptr as *mut f32, h_i, nm_i, conv_gs, 1, nm_i);
                    }
                }
                pending_delta = false;
            } else {
                pending_delta = true;
            }
        }

        let final_delta = if pending_delta { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
        let fuse_out_q8 = if !cfg!(target_os = "macos")
            && self.n_embd <= 8192
            && (self.n_embd & 31) == 0
            && self.df2_selector.is_some()
        {
            1
        } else {
            0
        };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                s,
                self.x.ptr as *mut f32,
                final_delta,
                std::ptr::null(),
                self.adapter_norm.ptr as *const f32,
                self.h_out.ptr as *mut f32,
                if fuse_out_q8 != 0 { self.xq.ptr } else { std::ptr::null_mut() },
                h_i,
                nm_i,
                self.rms_eps,
                0.0,
                fuse_out_q8,
            );
        }
        Ok(())
    }

    fn ensure_draft_vocab(&mut self, target: &StandardLlm) -> (i32, usize) {
        if !self.draft_vocab_init {
            self.draft_vocab_init = true;
            let def_pref = if target.cfg.vocab_size == 248_320 {
                49152
            } else if target.cfg.vocab_size == 202_048 {
                32768
            } else {
                0
            };
            let pref = std::env::var("RAD_DFLASH_HOT_VOCAB")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(def_pref);
            if pref > 0 {
                self.draft_vocab = crate::mtp_policy::MtpDraftVocab::try_new_with_prefix(target, pref).ok().flatten();
                if self.draft_vocab.is_some() {
                    unsafe { rad_hip::hipStreamSynchronize(target.stream_handle()); }
                }
            }
        }
        match self.draft_vocab.as_ref() {
            Some(dv) => (2, dv.packed_len()),
            None => (0, 0),
        }
    }

    fn draft_df2_selector_seq(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &mut StandardLlm,
        tree_nodes: usize,
    ) -> Result<UBTreeProposal> {
        let b = self.cfg.n_mask;
        let n_embd = self.n_embd;
        let s = target.stream_handle();
        let ring_w = self.cfg.tap_ring_window;
        if ring_w > 0 {
            self.ensure_ring_slot(seq)?;
        }
        let kv_len = if ring_w > 0 {
            self.ring_slots[seq].ring_len.min(ring_w)
        } else {
            target.seq_pos(seq)
        };
        let abs_pos = target.seq_pos(seq);

        let mut mask_ids = vec![self.cfg.mask_id; b];
        mask_ids[0] = pending_tok;
        let pos_ids: Vec<i32> = (0..b).map(|i| (abs_pos + i) as i32).collect();
        let ring_kv_pos: Vec<i32> = (0..b).map(|i| (kv_len + i) as i32).collect();
        let kv_len_i32 = kv_len as i32;

        let mb = unsafe { std::slice::from_raw_parts(mask_ids.as_ptr() as *const u8, b * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
        let rb = unsafe { std::slice::from_raw_parts(ring_kv_pos.as_ptr() as *const u8, b * 4) };
        let ab = unsafe { std::slice::from_raw_parts(&pending_tok as *const i32 as *const u8, 4) };
        let (df2_sub_mode, df2_sub_n) = self.ensure_draft_vocab(target);
        let pin_ptr = self.h_pin.as_ref().map(|p| (p.ptr, p.len));
        let copy_pin = |dst: &mut DevBuf, bytes: &[u8], off: usize| -> Result<()> {
            if !cfg!(target_os = "macos") {
                if let Some((hp, hlen)) = pin_ptr {
                    if off + bytes.len() <= hlen {
                        unsafe {
                            let hdst = (hp as *mut u8).add(off);
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), hdst, bytes.len());
                            if rad_hip::hipMemcpyAsync(
                                dst.ptr,
                                hdst as *const core::ffi::c_void,
                                bytes.len(),
                                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                                s,
                            ) == rad_hip::HIP_SUCCESS
                            {
                                return Ok(());
                            }
                        }
                    }
                }
            }
            Self::copy_small_h2d(dst, bytes, s)
        };
        copy_pin(&mut self.d_mask_ids, mb, 0)?;
        copy_pin(&mut self.d_pos_ids, pb, 256)?;
        if ring_w > 0 {
            copy_pin(&mut self.d_ring_kv_pos, rb, 768)?;
        } else {
            copy_pin(&mut self.d_kv_len, &kv_len_i32.to_le_bytes(), 512)?;
        }
        let (df2_graph_mode, sel_k): (usize, usize) = {
            let df2 = self.df2_selector.as_mut().unwrap();
            let dst_tok_ptr = df2.draft_toks_ptr() as *mut core::ffi::c_void;
            if !cfg!(target_os = "macos") {
                if let Some((hp, hlen)) = pin_ptr {
                    if 1024 + 4 <= hlen {
                        unsafe {
                            let hdst = (hp as *mut u8).add(1024);
                            std::ptr::copy_nonoverlapping(ab.as_ptr(), hdst, 4);
                            let rc = rad_hip::hipMemcpyAsync(
                                dst_tok_ptr,
                                hdst as *const core::ffi::c_void,
                                4,
                                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                                s,
                            );
                            if rc != rad_hip::HIP_SUCCESS {
                                rad_hip::hipMemcpy(
                                    dst_tok_ptr,
                                    ab.as_ptr() as *const core::ffi::c_void,
                                    4,
                                    rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                                );
                            }
                        }
                    } else {
                        unsafe {
                            rad_hip::hipMemcpy(
                                dst_tok_ptr,
                                ab.as_ptr() as *const core::ffi::c_void,
                                4,
                                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            );
                        }
                    }
                } else {
                    unsafe {
                        rad_hip::hipMemcpy(
                            dst_tok_ptr,
                            ab.as_ptr() as *const core::ffi::c_void,
                            4,
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                        );
                    }
                }
            } else {
                unsafe {
                    if rad_hip::hipMemcpyAsync(
                        dst_tok_ptr,
                        ab.as_ptr() as *const core::ffi::c_void,
                        4,
                        rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                        s,
                    ) != rad_hip::HIP_SUCCESS
                    {
                        rad_hip::hipMemcpy(
                            dst_tok_ptr,
                            ab.as_ptr() as *const core::ffi::c_void,
                            4,
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                        );
                    }
                }
            }
            let use_tree = (df2.tree_b > 0 && tree_nodes >= 6) || tree_nodes > b;
            let sk = if use_tree {
                if self.cfg.causal_block && tree_nodes < b && df2.tree_b <= b {
                    tree_nodes.clamp(2, b)
                } else {
                    b
                }
            } else if df2.evict_alpha > 0.0 && tree_nodes >= b {
                b
            } else {
                tree_nodes.clamp(2, b)
            };
            let sd = sk - 1;
            let tb_n = if df2.tree_b > b {
                df2.tree_b.max(tree_nodes)
            } else {
                tree_nodes
            }
            .clamp(4, 32);
            let mode = if target.can_screen_lm_head(sd) {
                if use_tree { tb_n } else { 1 }
            } else {
                0
            };
            (mode, sk)
        };
        let sel_depth = sel_k - 1;

        let mut ran_full_df2_graph = false;
        let mut ran_graph = false;
        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        let slim_draft = match std::env::var("RAD_DSTREAMER_SLIM_DRAFT").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => self.cfg.causal_block,
        };
        let run_b = if slim_draft && sel_k < b { sel_k } else { b };
        let gkey = (seq, run_b, df2_graph_mode, sel_k);
        let tkey = target.tok_embd_ptr() ^ (df2_graph_mode << 48) ^ (sel_k << 40);
        if !no_graph && !self.df2_graph_failed.get(&gkey).copied().unwrap_or(false) {
            if self.df2_graphs.get(&gkey).map(|(tk, _)| *tk != tkey).unwrap_or(false) {
                self.df2_graphs.remove(&gkey);
                self.df2_graph_warmed.remove(&gkey);
            }
            let run_body_and_df2 = |this: &Self, gs: HipStream| -> Result<()> {
                this.enqueue_adapter_body(gs, seq, target, true, run_b)?;
                if df2_graph_mode > 0 {
                    let df2 = this.df2_selector.as_ref().unwrap();
                    let hp = unsafe { (this.h_out.ptr as *const f32).add(n_embd) };
                    if !cfg!(target_os = "macos")
                        && n_embd <= 8192
                        && (n_embd & 31) == 0
                        && matches!(df2.hidden_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    {
                        let xq_hp = unsafe { (this.xq.ptr as *mut u8).add((n_embd / 32) * 40) as *mut core::ffi::c_void };
                        df2.hidden_proj.matmul_prequant(gs, xq_hp, hp, df2.h_proj.ptr as *mut f32, sel_depth)?;
                        if !target.try_lm_head_screen_topk16_sub_prequant_on(
                            gs,
                            hp,
                            xq_hp as *const core::ffi::c_void,
                            sel_depth,
                            df2_sub_mode,
                            df2_sub_n,
                            df2.d_cand_ids.ptr as *mut i32,
                            df2.d_cand_vals.ptr as *mut f32,
                        ) {
                            bail!("dstreamer df2 screen failed");
                        }
                    } else {
                        df2.hidden_proj.matmul(gs, hp, this.xq.ptr, df2.h_proj.ptr as *mut f32, sel_depth)?;
                        if !target.try_lm_head_screen_topk16_sub_on(
                            gs,
                            hp,
                            this.xq.ptr,
                            sel_depth,
                            df2_sub_mode,
                            df2_sub_n,
                            df2.d_cand_ids.ptr as *mut i32,
                            df2.d_cand_vals.ptr as *mut f32,
                        ) {
                            bail!("dstreamer df2 screen failed");
                        }
                    }
                    let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
                    if df2_graph_mode > 1 {
                        unsafe {
                            ops::rad_dflash2_select_tree(
                                gs,
                                df2.d_cand_ids.ptr as *const i32,
                                df2.d_cand_vals.ptr as *const f32,
                                df2.h_proj.ptr as *const f32,
                                df2.pred_cb.ptr as *const u16,
                                df2.succ_cb.ptr as *const u16,
                                df2.draft_toks_ptr(),
                                df2.tree_parent_ptr(),
                                df2.tree_depth_ptr(),
                                df2.tree_anc32_ptr(),
                                df2.best_b_ptr(),
                                b as i32,
                                df2_graph_mode as i32,
                                df2.rank as i32,
                                eff_softcap,
                                df2.evict_alpha,
                            );
                        }
                    } else {
                        let eff_evict_alpha = if df2.evict_alpha > 0.0 && target.cfg.n_expert >= 128 {
                            1.0 + df2.evict_alpha
                        } else {
                            df2.evict_alpha
                        };
                        unsafe {
                            ops::rad_dflash2_select_path(
                                gs,
                                df2.d_cand_ids.ptr as *const i32,
                                df2.d_cand_vals.ptr as *const f32,
                                df2.h_proj.ptr as *const f32,
                                df2.pred_cb.ptr as *const u16,
                                df2.succ_cb.ptr as *const u16,
                                df2.draft_toks_ptr(),
                                df2.best_b_ptr(),
                                1,
                                sel_k as i32,
                                df2.rank as i32,
                                eff_softcap,
                                eff_evict_alpha,
                            );
                        }
                    }
                }
                Ok(())
            };
            if !self.df2_graphs.contains_key(&gkey) {
                if !self.df2_graph_warmed.get(&gkey).copied().unwrap_or(false) {
                    self.df2_graph_warmed.insert(gkey, true);
                    if run_body_and_df2(self, s).is_ok() {
                        ran_graph = true;
                        ran_full_df2_graph = df2_graph_mode > 0;
                    }
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s); }
                    let mut cap_ok = false;
                    let cap = unsafe {
                        CapturedGraph::capture(|gs| {
                            if run_body_and_df2(self, gs).is_ok() {
                                cap_ok = true;
                            }
                        })
                    };
                    if let (true, Ok(g)) = (cap_ok, cap) {
                        self.df2_graphs.insert(gkey, (tkey, g));
                    } else {
                        self.df2_graph_failed.insert(gkey, true);
                    }
                }
            }
            if !ran_graph {
                if let Some((_, ref g)) = self.df2_graphs.get(&gkey) {
                    g.launch_on(s).map_err(rad_hip::HipFail)?;
                    ran_graph = true;
                    ran_full_df2_graph = df2_graph_mode > 0;
                }
            }
        }
        if !ran_graph {
            self.enqueue_adapter_body(s, seq, target, !cfg!(target_os = "macos"), b)?;
        }
        let h_pred_ptr = unsafe { (self.h_out.ptr as *const f32).add(n_embd) };
        let df2 = self.df2_selector.as_mut().unwrap();
        let use_tree = (df2.tree_b > 0 && tree_nodes >= 6) || tree_nodes > b;
        if ran_full_df2_graph {
            if !use_tree {
                if let Some(ref pin) = self.h_pin {
                    let bytes = 16 + sel_k * 4;
                    if pin.len >= 2048 + bytes {
                        unsafe {
                            let h_base = (pin.ptr as *mut u8).add(2048);
                            let rc = rad_hip::hipMemcpyAsync(
                                h_base as *mut core::ffi::c_void,
                                df2.d_tree_pack.ptr as *const core::ffi::c_void,
                                bytes,
                                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                                s,
                            );
                            rad_hip::hipStreamSynchronize(s);
                            if rc == rad_hip::HIP_SUCCESS {
                                let best_b_i = *(h_base as *const i32);
                                let n_prop = (best_b_i as usize).clamp(2, sel_k);
                                let n = (1 + self.ds_gamma.apply_flat(n_prop - 1, sel_k)).min(tree_nodes.max(2));
                                let tk_slice = std::slice::from_raw_parts(h_base.add(16) as *const i32, n);
                                let tokens = tk_slice.to_vec();
                                let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
                                let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
                                let anc: Vec<u64> = (0..n).map(|i| (1u64 << (i + 1)) - 1).collect();
                                return Ok(UBTreeProposal { tokens, parents, depths, anc });
                            }
                        }
                    }
                }
            }
            if use_tree {
                let tb_n = (if df2.tree_b > 0 { df2.tree_b.max(tree_nodes) } else { tree_nodes }).clamp(4, 32);
                if let Some(ref pin) = self.h_pin {
                    if pin.len >= 2048 + 528 {
                        unsafe {
                            let h_base = (pin.ptr as *mut u8).add(2048);
                            let rc = rad_hip::hipMemcpyAsync(
                                h_base as *mut core::ffi::c_void,
                                df2.d_tree_pack.ptr as *const core::ffi::c_void,
                                528,
                                rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                                s,
                            );
                            rad_hip::hipStreamSynchronize(s);
                            if rc == rad_hip::HIP_SUCCESS {
                                let best_b_i = *(h_base as *const i32);
                                let n = (best_b_i as usize).clamp(2, tb_n);
                                let tokens = std::slice::from_raw_parts(h_base.add(16) as *const i32, n).to_vec();
                                let parents = std::slice::from_raw_parts(h_base.add(144) as *const i32, n).to_vec();
                                let depths = std::slice::from_raw_parts(h_base.add(272) as *const i32, n).to_vec();
                                let anc: Vec<u64> = std::slice::from_raw_parts(h_base.add(400) as *const u32, n).iter().map(|&m| m as u64).collect();
                                return Ok(UBTreeProposal { tokens, parents, depths, anc });
                            }
                        }
                    }
                }
            }
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let mut pack = [0u8; 528];
            dev_copy_to_host(&df2.d_tree_pack, &mut pack)?;
            if use_tree {
                let tb_n = (if df2.tree_b > 0 { df2.tree_b.max(tree_nodes) } else { tree_nodes }).clamp(4, 32);
                let best_b_i = unsafe { *(pack.as_ptr() as *const i32) };
                let n = (best_b_i as usize).clamp(2, tb_n);
                let tokens = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(16) as *const i32, n).to_vec() };
                let parents = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(144) as *const i32, n).to_vec() };
                let depths = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(272) as *const i32, n).to_vec() };
                let anc: Vec<u64> = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(400) as *const u32, n).iter().map(|&m| m as u64).collect() };
                return Ok(UBTreeProposal { tokens, parents, depths, anc });
            } else {
                let best_b_i = unsafe { *(pack.as_ptr() as *const i32) };
                let n_prop = (best_b_i as usize).clamp(2, sel_k);
                let n = (1 + self.ds_gamma.apply_flat(n_prop - 1, sel_k)).min(tree_nodes.max(2));
                let tokens = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(16) as *const i32, n).to_vec() };
                let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
                let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
                let anc: Vec<u64> = (0..n).map(|i| (1u64 << (i + 1)) - 1).collect();
                return Ok(UBTreeProposal { tokens, parents, depths, anc });
            }
        }
        df2.hidden_proj.matmul(s, h_pred_ptr, self.xq.ptr, df2.h_proj.ptr as *mut f32, sel_depth)?;
        let screened = target.try_lm_head_screen_topk16_on(
            s,
            h_pred_ptr,
            self.xq.ptr,
            sel_depth,
            df2.d_cand_ids.ptr as *mut i32,
            df2.d_cand_vals.ptr as *mut f32,
        );
        if !screened {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let (unary_vals_64, cand_ids_64) = target.lm_head_topk64_dev(h_pred_ptr, sel_depth)?;
            let mut cids16 = vec![0i32; sel_depth * 16];
            let mut cvals16 = vec![0.0f32; sel_depth * 16];
            for d in 0..sel_depth {
                cids16[d * 16..(d + 1) * 16].copy_from_slice(&cand_ids_64[d * 64..d * 64 + 16]);
                cvals16[d * 16..(d + 1) * 16].copy_from_slice(&unary_vals_64[d * 64..d * 64 + 16]);
            }
            dev_copy_from(&mut df2.d_cand_ids, unsafe { std::slice::from_raw_parts(cids16.as_ptr() as *const u8, cids16.len() * 4) }, Some(s))?;
            dev_copy_from(&mut df2.d_cand_vals, unsafe { std::slice::from_raw_parts(cvals16.as_ptr() as *const u8, cvals16.len() * 4) }, Some(s))?;
        }
        let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
        let eff_evict_alpha = if df2.evict_alpha > 0.0 && target.cfg.n_expert >= 128 {
            1.0 + df2.evict_alpha
        } else {
            df2.evict_alpha
        };
        unsafe {
            ops::rad_dflash2_select_path(
                s,
                df2.d_cand_ids.ptr as *const i32,
                df2.d_cand_vals.ptr as *const f32,
                df2.h_proj.ptr as *const f32,
                df2.pred_cb.ptr as *const u16,
                df2.succ_cb.ptr as *const u16,
                df2.draft_toks_ptr(),
                df2.best_b_ptr(),
                1,
                sel_k as i32,
                df2.rank as i32,
                eff_softcap,
                eff_evict_alpha,
            );
            rad_hip::hipStreamSynchronize(s);
        }
        let mut pack = [0u8; 528];
        dev_copy_to_host(&df2.d_tree_pack, &mut pack)?;
        let best_b_i = unsafe { *(pack.as_ptr() as *const i32) };
        let n_prop = (best_b_i as usize).clamp(2, sel_k);
        let n = (1 + self.ds_gamma.apply_flat(n_prop - 1, sel_k)).min(tree_nodes.max(2));
        let tokens = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(16) as *const i32, n).to_vec() };
        let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
        let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
        let anc: Vec<u64> = (0..n).map(|i| (1u64 << (i + 1)) - 1).collect();
        Ok(UBTreeProposal { tokens, parents, depths, anc })
    }

    pub fn draft_tree_enqueue_dev(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &mut StandardLlm,
        tree_nodes: usize,
    ) -> Result<Option<(*const i32, usize, bool)>> {
        if cfg!(target_os = "macos") || target.tt_qwen4.is_some() || target.tt_muse().is_some() || seq != 0 || self.df2_selector.is_none() || tree_nodes < 2 {
            return Ok(None);
        }
        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        if no_graph {
            return Ok(None);
        }
        let b = self.cfg.n_mask;
        let n_embd = self.n_embd;
        let s = target.stream_handle();
        let ring_w = self.cfg.tap_ring_window;
        if ring_w > 0 {
            self.ensure_ring_slot(seq)?;
        }
        let kv_len = if ring_w > 0 {
            self.ring_slots[seq].ring_len.min(ring_w)
        } else {
            target.seq_pos(seq)
        };
        let abs_pos = target.seq_pos(seq);

        let mut mask_ids = [0i32; 32];
        let mut pos_ids = [0i32; 32];
        let mut ring_kv_pos = [0i32; 32];
        if b > 32 {
            return Ok(None);
        }
        for i in 0..b {
            mask_ids[i] = if i == 0 { pending_tok } else { self.cfg.mask_id };
            pos_ids[i] = (abs_pos + i) as i32;
            ring_kv_pos[i] = (kv_len + i) as i32;
        }
        let kv_len_i32 = kv_len as i32;
        let (df2_sub_mode, df2_sub_n) = self.ensure_draft_vocab(target);
        let (df2_graph_mode, sel_k, use_tree, verify_b): (usize, usize, bool, usize) = {
            let df2 = self.df2_selector.as_ref().unwrap();
            let ut = (df2.tree_b > 0 && tree_nodes >= 6) || tree_nodes > b;
            let sk = if ut {
                if self.cfg.causal_block && tree_nodes < b && df2.tree_b <= b {
                    tree_nodes.clamp(2, b)
                } else {
                    b
                }
            } else if df2.evict_alpha > 0.0 && tree_nodes >= b {
                b
            } else {
                tree_nodes.clamp(2, b)
            };
            let sd = sk - 1;
            if !target.can_screen_lm_head(sd) {
                return Ok(None);
            }
            let tb_n = if df2.tree_b > b {
                df2.tree_b.max(tree_nodes)
            } else {
                tree_nodes
            }
            .clamp(4, 32);
            let mode = if ut { tb_n } else { 1 };
            let vb = if ut { tb_n } else { tree_nodes.clamp(2, b) };
            (mode, sk, ut, vb)
        };
        if verify_b > target.max_batch || abs_pos + verify_b > target.max_ctx {
            return Ok(None);
        }
        let slim_draft = match std::env::var("RAD_DSTREAMER_SLIM_DRAFT").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => self.cfg.causal_block,
        };
        let run_b = if slim_draft && ((!use_tree && verify_b < b) || (use_tree && self.cfg.causal_block && sel_k < b)) {
            sel_k
        } else {
            b
        };
        let gkey = (seq, run_b, df2_graph_mode, sel_k);
        if self.df2_graph_failed.get(&gkey).copied().unwrap_or(false) {
            return Ok(None);
        }
        let mb = unsafe { std::slice::from_raw_parts(mask_ids.as_ptr() as *const u8, b * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
        let rb = unsafe { std::slice::from_raw_parts(ring_kv_pos.as_ptr() as *const u8, b * 4) };
        let ab = unsafe { std::slice::from_raw_parts(&pending_tok as *const i32 as *const u8, 4) };
        let pin_ptr = self.h_pin.as_ref().map(|p| (p.ptr, p.len));
        let copy_pin = |dst: &mut DevBuf, bytes: &[u8], off: usize| -> Result<()> {
            if let Some((hp, hlen)) = pin_ptr {
                if off + bytes.len() <= hlen {
                    unsafe {
                        let hdst = (hp as *mut u8).add(off);
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), hdst, bytes.len());
                        if rad_hip::hipMemcpyAsync(
                            dst.ptr,
                            hdst as *const core::ffi::c_void,
                            bytes.len(),
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            s,
                        ) == rad_hip::HIP_SUCCESS
                        {
                            return Ok(());
                        }
                    }
                }
            }
            Self::copy_small_h2d(dst, bytes, s)
        };
        copy_pin(&mut self.d_mask_ids, mb, 0)?;
        copy_pin(&mut self.d_pos_ids, pb, 256)?;
        if ring_w > 0 {
            copy_pin(&mut self.d_ring_kv_pos, rb, 768)?;
        } else {
            copy_pin(&mut self.d_kv_len, &kv_len_i32.to_le_bytes(), 512)?;
        }
        {
            let df2 = self.df2_selector.as_mut().unwrap();
            let dst_tok_ptr = df2.draft_toks_ptr() as *mut core::ffi::c_void;
            let mut copied = false;
            if let Some((hp, hlen)) = pin_ptr {
                if 1024 + 4 <= hlen {
                    unsafe {
                        let hdst = (hp as *mut u8).add(1024);
                        std::ptr::copy_nonoverlapping(ab.as_ptr(), hdst, 4);
                        copied = rad_hip::hipMemcpyAsync(
                            dst_tok_ptr,
                            hdst as *const core::ffi::c_void,
                            4,
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            s,
                        ) == rad_hip::HIP_SUCCESS;
                    }
                }
            }
            if !copied {
                unsafe {
                    rad_hip::hipMemcpy(
                        dst_tok_ptr,
                        ab.as_ptr() as *const core::ffi::c_void,
                        4,
                        rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                    );
                }
            }
        }
        let sel_depth = sel_k - 1;
        let tkey = target.tok_embd_ptr() ^ (df2_graph_mode << 48) ^ (sel_k << 40);
        if self.df2_graphs.get(&gkey).map(|(tk, _)| *tk != tkey).unwrap_or(false) {
            self.df2_graphs.remove(&gkey);
            self.df2_graph_warmed.remove(&gkey);
        }
        let run_body_and_df2 = |this: &Self, gs: HipStream| -> Result<()> {
            this.enqueue_adapter_body(gs, seq, target, true, run_b)?;
            let df2 = this.df2_selector.as_ref().unwrap();
            let hp = unsafe { (this.h_out.ptr as *const f32).add(n_embd) };
            if n_embd <= 8192
                && (n_embd & 31) == 0
                && matches!(df2.hidden_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            {
                let xq_hp = unsafe { (this.xq.ptr as *mut u8).add((n_embd / 32) * 40) as *mut core::ffi::c_void };
                df2.hidden_proj.matmul_prequant(gs, xq_hp, hp, df2.h_proj.ptr as *mut f32, sel_depth)?;
                if !target.try_lm_head_screen_topk16_sub_prequant_on(
                    gs,
                    hp,
                    xq_hp as *const core::ffi::c_void,
                    sel_depth,
                    df2_sub_mode,
                    df2_sub_n,
                    df2.d_cand_ids.ptr as *mut i32,
                    df2.d_cand_vals.ptr as *mut f32,
                ) {
                    bail!("dstreamer df2 screen failed");
                }
            } else {
                df2.hidden_proj.matmul(gs, hp, this.xq.ptr, df2.h_proj.ptr as *mut f32, sel_depth)?;
                if !target.try_lm_head_screen_topk16_sub_on(
                    gs,
                    hp,
                    this.xq.ptr,
                    sel_depth,
                    df2_sub_mode,
                    df2_sub_n,
                    df2.d_cand_ids.ptr as *mut i32,
                    df2.d_cand_vals.ptr as *mut f32,
                ) {
                    bail!("dstreamer df2 screen failed");
                }
            }
            let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
            if df2_graph_mode > 1 {
                unsafe {
                    ops::rad_dflash2_select_tree(
                        gs,
                        df2.d_cand_ids.ptr as *const i32,
                        df2.d_cand_vals.ptr as *const f32,
                        df2.h_proj.ptr as *const f32,
                        df2.pred_cb.ptr as *const u16,
                        df2.succ_cb.ptr as *const u16,
                        df2.draft_toks_ptr(),
                        df2.tree_parent_ptr(),
                        df2.tree_depth_ptr(),
                        df2.tree_anc32_ptr(),
                        df2.best_b_ptr(),
                        b as i32,
                        df2_graph_mode as i32,
                        df2.rank as i32,
                        eff_softcap,
                        df2.evict_alpha,
                    );
                }
            } else {
                let eff_evict_alpha = if df2.evict_alpha > 0.0 && target.cfg.n_expert >= 128 {
                    1.0 + df2.evict_alpha
                } else {
                    df2.evict_alpha
                };
                unsafe {
                    ops::rad_dflash2_select_path(
                        gs,
                        df2.d_cand_ids.ptr as *const i32,
                        df2.d_cand_vals.ptr as *const f32,
                        df2.h_proj.ptr as *const f32,
                        df2.pred_cb.ptr as *const u16,
                        df2.succ_cb.ptr as *const u16,
                        df2.draft_toks_ptr(),
                        df2.best_b_ptr(),
                        1,
                        sel_k as i32,
                        df2.rank as i32,
                        eff_softcap,
                        eff_evict_alpha,
                    );
                }
            }
            Ok(())
        };
        let mut ran = false;
        if !self.df2_graphs.contains_key(&gkey) {
            if !self.df2_graph_warmed.get(&gkey).copied().unwrap_or(false) {
                self.df2_graph_warmed.insert(gkey, true);
                if run_body_and_df2(self, s).is_ok() {
                    ran = true;
                }
            } else {
                unsafe { rad_hip::hipStreamSynchronize(s); }
                let mut cap_ok = false;
                let cap = unsafe {
                    CapturedGraph::capture(|gs| {
                        if run_body_and_df2(self, gs).is_ok() {
                            cap_ok = true;
                        }
                    })
                };
                if let (true, Ok(g)) = (cap_ok, cap) {
                    self.df2_graphs.insert(gkey, (tkey, g));
                } else {
                    self.df2_graph_failed.insert(gkey, true);
                }
            }
        }
        if !ran {
            if let Some((_, ref g)) = self.df2_graphs.get(&gkey) {
                g.launch_on(s).map_err(rad_hip::HipFail)?;
                ran = true;
            }
        }
        if !ran {
            return Ok(None);
        }
        let d_pack = self.df2_selector.as_ref().unwrap().d_tree_pack.ptr as *const i32;
        Ok(Some((d_pack, verify_b, use_tree)))
    }

    pub fn draft_tree_ext_seq(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &mut StandardLlm,
        tree_nodes: usize,
        max_total: usize,
        ext_lp_thresh: f32,
    ) -> Result<(UBTreeProposal, bool)> {
        let b = self.cfg.n_mask;
        let ring_w = self.cfg.tap_ring_window;
        if cfg!(target_os = "macos")
            || seq != 0
            || self.df2_selector.is_none()
            || ring_w == 0
            || b > 16
            || max_total <= tree_nodes + 1
        {
            return Ok((self.draft_tree_seq(seq, pending_tok, target, Some(tree_nodes))?, false));
        }
        let abs_pos = target.seq_pos(seq);
        if abs_pos + max_total > target.max_ctx || max_total > target.max_batch {
            return Ok((self.draft_tree_seq(seq, pending_tok, target, Some(tree_nodes))?, false));
        }
        let Some((d_pack, v_b, is_tree)) = self.draft_tree_enqueue_dev(seq, pending_tok, target, tree_nodes)? else {
            return Ok((self.draft_tree_seq(seq, pending_tok, target, Some(tree_nodes))?, false));
        };
        if !is_tree {
            return Ok((self.draft_tree_seq(seq, pending_tok, target, Some(tree_nodes))?, false));
        }
        let s = target.stream_handle();
        let mut pack = [0u8; 528];
        let used_pin = if let Some(ref pin) = self.h_pin {
            if pin.len >= 2048 + 528 {
                unsafe {
                    let h_base = (pin.ptr as *mut u8).add(2048);
                    let rc = rad_hip::hipMemcpyAsync(
                        h_base as *mut core::ffi::c_void,
                        d_pack as *const core::ffi::c_void,
                        528,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                        s,
                    );
                    rad_hip::hipStreamSynchronize(s);
                    if rc == rad_hip::HIP_SUCCESS {
                        std::ptr::copy_nonoverlapping(h_base, pack.as_mut_ptr(), 528);
                        true
                    } else {
                        false
                    }
                }
            } else {
                false
            }
        } else {
            false
        };
        if !used_pin {
            unsafe {
                rad_hip::hipStreamSynchronize(s);
                rad_hip::hipMemcpy(
                    pack.as_mut_ptr() as *mut core::ffi::c_void,
                    d_pack as *const core::ffi::c_void,
                    528,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
            }
        }
        let hdr = unsafe { std::slice::from_raw_parts(pack.as_ptr() as *const i32, 4) };
        let best_b1 = (hdr[0] as usize).clamp(2, v_b.clamp(2, 32));
        let leaf_idx = hdr[1];
        let leaf_lp = f32::from_bits(hdr[2] as u32);
        let leaf_dep = hdr[3];
        let n_full = v_b.clamp(2, 32);
        let can_ext = leaf_idx > 0
            && (leaf_idx as usize) < n_full
            && leaf_dep == (b as i32 - 1)
            && leaf_lp >= ext_lp_thresh
            && n_full + 2 <= max_total
            && max_total <= 32;
        let n = if can_ext { n_full } else { best_b1 };
        let mut tokens = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(16) as *const i32, n).to_vec() };
        let mut parents = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(144) as *const i32, n).to_vec() };
        let mut depths = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(272) as *const i32, n).to_vec() };
        let mut anc: Vec<u64> = unsafe { std::slice::from_raw_parts(pack.as_ptr().add(400) as *const u32, n) }
            .iter()
            .map(|&m| m as u64)
            .collect();
        if !can_ext {
            return Ok((UBTreeProposal { tokens, parents, depths, anc }, false));
        }
        let leaf_u = leaf_idx as usize;
        let leaf_tok = tokens[leaf_u];
        let kv_len = self.ring_slots[seq].ring_len.min(ring_w);
        let step_off = b - 1;
        let mut mask_ids = [0i32; 32];
        let mut pos_ids = [0i32; 32];
        let mut ring_kv_pos = [0i32; 32];
        for i in 0..b {
            mask_ids[i] = if i == 0 { leaf_tok } else { self.cfg.mask_id };
            pos_ids[i] = (abs_pos + step_off + i) as i32;
            ring_kv_pos[i] = (kv_len + step_off + i) as i32;
        }
        let (df2_sub_mode, df2_sub_n) = self.ensure_draft_vocab(target);
        if !target.can_screen_lm_head(b - 1) {
            return Ok((UBTreeProposal { tokens, parents, depths, anc }, false));
        }
        let gkey2 = (seq, b, 1usize, b);
        if self.df2_graph_failed.get(&gkey2).copied().unwrap_or(false) {
            return Ok((UBTreeProposal { tokens, parents, depths, anc }, false));
        }
        let mb = unsafe { std::slice::from_raw_parts(mask_ids.as_ptr() as *const u8, b * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
        let rb = unsafe { std::slice::from_raw_parts(ring_kv_pos.as_ptr() as *const u8, b * 4) };
        let ab = unsafe { std::slice::from_raw_parts(&leaf_tok as *const i32 as *const u8, 4) };
        let pin_ptr = self.h_pin.as_ref().map(|p| (p.ptr, p.len));
        let copy_pin = |dst: &mut DevBuf, bytes: &[u8], off: usize| -> Result<()> {
            if let Some((hp, hlen)) = pin_ptr {
                if off + bytes.len() <= hlen {
                    unsafe {
                        let hdst = (hp as *mut u8).add(off);
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), hdst, bytes.len());
                        if rad_hip::hipMemcpyAsync(
                            dst.ptr,
                            hdst as *const core::ffi::c_void,
                            bytes.len(),
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            s,
                        ) == rad_hip::HIP_SUCCESS
                        {
                            return Ok(());
                        }
                    }
                }
            }
            Self::copy_small_h2d(dst, bytes, s)
        };
        copy_pin(&mut self.d_mask_ids, mb, 0)?;
        copy_pin(&mut self.d_pos_ids, pb, 256)?;
        copy_pin(&mut self.d_ring_kv_pos, rb, 768)?;
        {
            let df2 = self.df2_selector.as_mut().unwrap();
            let dst_tok_ptr = df2.draft_toks_ptr() as *mut core::ffi::c_void;
            let mut copied = false;
            if let Some((hp, hlen)) = pin_ptr {
                if 1024 + 4 <= hlen {
                    unsafe {
                        let hdst = (hp as *mut u8).add(1024);
                        std::ptr::copy_nonoverlapping(ab.as_ptr(), hdst, 4);
                        copied = rad_hip::hipMemcpyAsync(
                            dst_tok_ptr,
                            hdst as *const core::ffi::c_void,
                            4,
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                            s,
                        ) == rad_hip::HIP_SUCCESS;
                    }
                }
            }
            if !copied {
                unsafe {
                    rad_hip::hipMemcpy(
                        dst_tok_ptr,
                        ab.as_ptr() as *const core::ffi::c_void,
                        4,
                        rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                    );
                }
            }
        }
        let n_embd = self.n_embd;
        let sel_depth = b - 1;
        let tkey2 = target.tok_embd_ptr() ^ (1usize << 48) ^ (b << 40);
        if self.df2_graphs.get(&gkey2).map(|(tk, _)| *tk != tkey2).unwrap_or(false) {
            self.df2_graphs.remove(&gkey2);
            self.df2_graph_warmed.remove(&gkey2);
        }
        let run_p2 = |this: &Self, gs: HipStream| -> Result<()> {
            this.enqueue_adapter_body(gs, seq, target, true, b)?;
            let df2 = this.df2_selector.as_ref().unwrap();
            let hp = unsafe { (this.h_out.ptr as *const f32).add(n_embd) };
            if n_embd <= 8192
                && (n_embd & 31) == 0
                && matches!(df2.hidden_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            {
                let xq_hp = unsafe { (this.xq.ptr as *mut u8).add((n_embd / 32) * 40) as *mut core::ffi::c_void };
                df2.hidden_proj.matmul_prequant(gs, xq_hp, hp, df2.h_proj.ptr as *mut f32, sel_depth)?;
                if !target.try_lm_head_screen_topk16_sub_prequant_on(
                    gs,
                    hp,
                    xq_hp as *const core::ffi::c_void,
                    sel_depth,
                    df2_sub_mode,
                    df2_sub_n,
                    df2.d_cand_ids.ptr as *mut i32,
                    df2.d_cand_vals.ptr as *mut f32,
                ) {
                    bail!("dstreamer pass2 screen failed");
                }
            } else {
                df2.hidden_proj.matmul(gs, hp, this.xq.ptr, df2.h_proj.ptr as *mut f32, sel_depth)?;
                if !target.try_lm_head_screen_topk16_sub_on(
                    gs,
                    hp,
                    this.xq.ptr,
                    sel_depth,
                    df2_sub_mode,
                    df2_sub_n,
                    df2.d_cand_ids.ptr as *mut i32,
                    df2.d_cand_vals.ptr as *mut f32,
                ) {
                    bail!("dstreamer pass2 screen failed");
                }
            }
            let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
            let eff_evict_alpha = if df2.evict_alpha > 0.0 && target.cfg.n_expert >= 128 {
                1.0 + df2.evict_alpha
            } else {
                df2.evict_alpha
            };
            unsafe {
                ops::rad_dflash2_select_path(
                    gs,
                    df2.d_cand_ids.ptr as *const i32,
                    df2.d_cand_vals.ptr as *const f32,
                    df2.h_proj.ptr as *const f32,
                    df2.pred_cb.ptr as *const u16,
                    df2.succ_cb.ptr as *const u16,
                    df2.draft_toks_ptr(),
                    df2.best_b_ptr(),
                    1,
                    b as i32,
                    df2.rank as i32,
                    eff_softcap,
                    eff_evict_alpha,
                );
            }
            Ok(())
        };
        let mut ran2 = false;
        if !self.df2_graphs.contains_key(&gkey2) {
            if !self.df2_graph_warmed.get(&gkey2).copied().unwrap_or(false) {
                self.df2_graph_warmed.insert(gkey2, true);
                if run_p2(self, s).is_ok() {
                    ran2 = true;
                }
            } else {
                unsafe { rad_hip::hipStreamSynchronize(s); }
                let mut cap_ok = false;
                let cap = unsafe {
                    CapturedGraph::capture(|gs| {
                        if run_p2(self, gs).is_ok() {
                            cap_ok = true;
                        }
                    })
                };
                if let (true, Ok(g)) = (cap_ok, cap) {
                    self.df2_graphs.insert(gkey2, (tkey2, g));
                } else {
                    self.df2_graph_failed.insert(gkey2, true);
                }
            }
        }
        if !ran2 {
            if let Some((_, ref g)) = self.df2_graphs.get(&gkey2) {
                g.launch_on(s).map_err(rad_hip::HipFail)?;
                ran2 = true;
            }
        }
        if !ran2 {
            return Ok((UBTreeProposal { tokens, parents, depths, anc }, false));
        }
        let bytes2 = 16 + b * 4;
        let mut pack2 = [0u8; 16 + 16 * 4];
        let used_pin2 = if let Some(ref pin) = self.h_pin {
            if pin.len >= 2048 + bytes2 {
                unsafe {
                    let h_base = (pin.ptr as *mut u8).add(2048);
                    let rc = rad_hip::hipMemcpyAsync(
                        h_base as *mut core::ffi::c_void,
                        d_pack as *const core::ffi::c_void,
                        bytes2,
                        rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                        s,
                    );
                    rad_hip::hipStreamSynchronize(s);
                    if rc == rad_hip::HIP_SUCCESS {
                        std::ptr::copy_nonoverlapping(h_base, pack2.as_mut_ptr(), bytes2);
                        true
                    } else {
                        false
                    }
                }
            } else {
                false
            }
        } else {
            false
        };
        if !used_pin2 {
            unsafe {
                rad_hip::hipStreamSynchronize(s);
                rad_hip::hipMemcpy(
                    pack2.as_mut_ptr() as *mut core::ffi::c_void,
                    d_pack as *const core::ffi::c_void,
                    bytes2,
                    rad_hip::HIP_MEMCPY_DEVICE_TO_HOST,
                );
            }
        }
        let best_b2 = unsafe { *(pack2.as_ptr() as *const i32) } as usize;
        if best_b2 < 4 {
            return Ok((UBTreeProposal { tokens, parents, depths, anc }, false));
        }
        let target_tot = if best_b2 >= 6 && max_total >= 15 { 15 } else { 12.min(max_total) };
        let add_n = target_tot.saturating_sub(n).min(b - 1);
        let ext_toks = unsafe { std::slice::from_raw_parts(pack2.as_ptr().add(16) as *const i32, b) };
        let mut par = leaf_u as i32;
        let mut dep = depths[leaf_u];
        let mut cur_anc = anc[leaf_u];
        for j in 1..=add_n {
            let idx = tokens.len();
            if idx >= 32 {
                break;
            }
            dep += 1;
            cur_anc |= 1u64 << (idx as u32);
            tokens.push(ext_toks[j]);
            parents.push(par);
            depths.push(dep);
            anc.push(cur_anc);
            par = idx as i32;
        }
        Ok((UBTreeProposal { tokens, parents, depths, anc }, true))
    }

    fn run_adapter_on_seq(&mut self, seq: usize, pending_tok: i32, target: &StandardLlm, run_k: usize) -> Result<()> {
        let s = target.stream_handle();
        let n_mask = run_k.clamp(1, self.cfg.n_mask);
        let ring_w = self.cfg.tap_ring_window;
        if ring_w > 0 {
            self.ensure_ring_slot(seq)?;
        }
        let kv_len = if ring_w > 0 {
            self.ring_slots[seq].ring_len.min(ring_w)
        } else {
            target.seq_pos(seq)
        };
        let abs_pos = target.seq_pos(seq);

        let mut mask_ids = vec![self.cfg.mask_id; n_mask];
        mask_ids[0] = pending_tok;
        let pos_ids: Vec<i32> = (0..n_mask).map(|i| (abs_pos + i) as i32).collect();
        let kv_len_i32 = kv_len as i32;

        let mb = unsafe { std::slice::from_raw_parts(mask_ids.as_ptr() as *const u8, n_mask * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, n_mask * 4) };
        Self::copy_small_h2d(&mut self.d_mask_ids, mb, s)?;
        Self::copy_small_h2d(&mut self.d_pos_ids, pb, s)?;
        Self::copy_small_h2d(&mut self.d_kv_len, &kv_len_i32.to_le_bytes(), s)?;
        if ring_w > 0 {
            let ring_kv_pos: Vec<i32> = (0..n_mask).map(|i| (kv_len + i) as i32).collect();
            let rb = unsafe { std::slice::from_raw_parts(ring_kv_pos.as_ptr() as *const u8, n_mask * 4) };
            Self::copy_small_h2d(&mut self.d_ring_kv_pos, rb, s)?;
        }

        let all_f16 = ring_w > 0 || self.layers.iter().all(|l| {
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
                            if self.enqueue_adapter_body(gs, seq, target, true, n_mask).is_err() {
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

        self.enqueue_adapter_body(s, seq, target, !cfg!(target_os = "macos") && all_f16, n_mask)
    }

    pub fn run_adapter_features_host(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &StandardLlm,
    ) -> Result<Vec<f32>> {
        let nm = self.cfg.n_mask;
        self.run_adapter_on_seq(seq, pending_tok, target, nm)?;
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
        let run_k = if self.cfg.tap_ring_window > 0 && self.cfg.causal_block { eff_k } else { self.cfg.n_mask };
        self.run_adapter_on_seq(seq, pending_tok, target, run_k)?;
        let (sub_mode, sub_n) = self.ensure_draft_vocab(target);
        let s = target.stream_handle();
        let h_dim = self.n_embd;

        if self.gru.is_none() {
            let slot_ptr = unsafe { (self.h_out.ptr as *const f32).add(h_dim) };
            let evict_alpha = std::env::var("RAD_DSTREAMER_EVICT_ALPHA")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or_else(|| {
                    if self.cfg.tap_ring_window > 0 && eff_k >= 6 && target.cfg.n_expert >= 128 {
                        1.20f32
                    } else {
                        0.0f32
                    }
                });
            if evict_alpha > 0.0 && n_spec >= 2 && target.try_lm_head_screen_topk16_sub_on(
                s,
                slot_ptr,
                self.xq.ptr,
                n_spec,
                sub_mode,
                sub_n,
                self.d_scr_ids.ptr as *mut i32,
                self.d_scr_vals.ptr as *mut f32,
            ) {
                target.sync_stream();
                let mut ids_host = Vec::new();
                let mut vals_host = Vec::new();
                let (ids, vals): (&[i32], &[f32]) = if cfg!(target_os = "macos") {
                    unsafe {
                        (
                            std::slice::from_raw_parts(self.d_scr_ids.ptr as *const i32, n_spec * 16),
                            std::slice::from_raw_parts(self.d_scr_vals.ptr as *const f32, n_spec * 16),
                        )
                    }
                } else {
                    ids_host.resize(n_spec * 16, 0);
                    vals_host.resize(n_spec * 16, 0.0);
                    let iraw = unsafe { std::slice::from_raw_parts_mut(ids_host.as_mut_ptr() as *mut u8, ids_host.len() * 4) };
                    let vraw = unsafe { std::slice::from_raw_parts_mut(vals_host.as_mut_ptr() as *mut u8, vals_host.len() * 4) };
                    dev_copy_to_host(&self.d_scr_ids, iraw)?;
                    dev_copy_to_host(&self.d_scr_vals, vraw)?;
                    (&ids_host, &vals_host)
                };
                let moe_c = target.cfg.n_expert >= 128;
                let cost_base = std::env::var("RAD_DSTREAMER_COST_BASE")
                    .ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(if moe_c { 6.0f32 } else { 13.0f32 });
                let cost_slope = std::env::var("RAD_DSTREAMER_COST_SLOPE")
                    .ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(6.0f32);
                let softcap = target.cfg.final_logit_softcap;
                let mut chain = Vec::with_capacity(eff_k);
                chain.push(pending_tok);
                let mut p_cum = 1.0f32;
                let mut e_emit = 1.0f32;
                let mut best_b = 2usize;
                let mut best_rate = -1.0f32;
                for i in 0..n_spec {
                    let row_ids = &ids[i * 16..(i + 1) * 16];
                    let row_vals = &vals[i * 16..(i + 1) * 16];
                    let mut best_k = 0usize;
                    let mut mx = if softcap > 0.0 { softcap * (row_vals[0] / softcap).tanh() } else { row_vals[0] };
                    for k in 1..16 {
                        let vk = if softcap > 0.0 { softcap * (row_vals[k] / softcap).tanh() } else { row_vals[k] };
                        if vk > mx {
                            mx = vk;
                            best_k = k;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for &raw_v in row_vals {
                        let vk = if softcap > 0.0 { softcap * (raw_v / softcap).tanh() } else { raw_v };
                        sum_e += (vk - mx).exp();
                    }
                    chain.push(row_ids[best_k]);
                    let p_slot = ((1.0f32 / sum_e.max(1.0)) * evict_alpha).min(1.0);
                    p_cum *= p_slot;
                    e_emit += p_cum;
                    let cur_b = i + 2;
                    let allowed = if cfg!(target_os = "macos") {
                        true
                    } else {
                        matches!(cur_b, 2 | 3 | 4 | 6 | 8) || cur_b == eff_k
                    };
                    if allowed {
                        let rate = e_emit / (cost_base + cost_slope * cur_b as f32);
                        if rate > best_rate {
                            best_rate = rate;
                            best_b = cur_b;
                        }
                    }
                }
                chain.truncate(best_b.clamp(2, eff_k));
                return Ok(chain);
            }
            let tail = if let Some(toks) = target.try_lm_head_screen_sample_rows_sub(slot_ptr, n_spec, sub_mode, sub_n, None)? {
                toks
            } else if let Some(ref q4h) = self.q4_draft_head {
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

    pub fn commit_and_draft_tree_seq(
        &mut self,
        seq: usize,
        path: &[i32],
        pending_tok: i32,
        target: &mut StandardLlm,
        max_k: Option<usize>,
    ) -> Result<UBTreeProposal> {
        let can_tt_fused = target
            .tt_qwen4
            .as_ref()
            .map(|tt| tt.is_finalized() && tt.has_dstreamer() && tt.supports_commit_and_draft_tree())
            .unwrap_or(false)
            || target
                .tt_muse()
                .map(|tt| tt.is_finalized() && tt.has_dstreamer() && tt.supports_commit_and_draft_tree())
                .unwrap_or(false);
        if can_tt_fused && !path.is_empty() {
            let draft_pos0 = target.seq_pos(seq) + path.len();
            let avail = target.slot_max_ctx(seq).saturating_sub(draft_pos0 + 1).max(1);
            if seq == 0 {
                let suf_max = std::env::var("RAD_TT_DS_SUF_CAP")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(16)
                    .min(32);
                let suf_cap = suf_max.min(avail).saturating_sub(1);
                let min_suf = if !self.copy_mode_active { 3 } else { 2 };
                if suf_cap >= min_suf {
                    if let Some(sp) = self.propose_suffix_with_stage(pending_tok, suf_cap, min_suf, 1) {
                        target.commit_ubtree_async(path)?;
                        return Ok(sp);
                    }
                }
            }
            let use_tt_tree = std::env::var("RAD_TT_DS_TREE").map(|v| v != "0").unwrap_or(true);
            if use_tt_tree {
                let tree_b = std::env::var("RAD_TT_DS_TREE_B")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(8)
                    .clamp(2, 32)
                    .min(avail)
                    .max(1);
                let ext_max = std::env::var("RAD_TT_DS_EXT_MAX")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(15)
                    .clamp(2, 32)
                    .min(avail)
                    .max(1);
                let cap_total = ext_max.max(tree_b).min(avail).max(1);
                if let Some((tokens, parents, depths, anc)) =
                    target.tt_commit_and_draft_tree(seq, path, pending_tok, tree_b, cap_total)?
                {
                    return Ok(UBTreeProposal { tokens, parents, depths, anc });
                }
            }
        }
        target.commit_ubtree_async(path)?;
        self.draft_tree_seq(seq, pending_tok, target, max_k)
    }

    pub fn draft_tree_seq(
        &mut self,
        seq: usize,
        pending_tok: i32,
        target: &mut StandardLlm,
        max_k: Option<usize>,
    ) -> Result<UBTreeProposal> {
        if let Some(tt) = target.tt_muse() {
            if tt.is_finalized() && tt.has_dstreamer() {
                let avail = target.slot_max_ctx(seq).saturating_sub(target.seq_pos(seq) + 1).max(1);
                if seq == 0 {
                    let suf_max = std::env::var("RAD_TT_DS_SUF_CAP")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(16)
                        .min(32);
                    let suf_cap = suf_max.min(avail).saturating_sub(1);
                    let min_suf = if !self.copy_mode_active { 3 } else { 2 };
                    if suf_cap >= min_suf {
                        if let Some(sp) = self.propose_suffix_with_stage(pending_tok, suf_cap, min_suf, 1) {
                            return Ok(sp);
                        }
                    }
                }
                let use_tt_tree = std::env::var("RAD_TT_DS_TREE").map(|v| v != "0").unwrap_or(true);
                let pos0 = target.seq_pos(seq);
                if use_tt_tree {
                    let tree_b = std::env::var("RAD_TT_DS_TREE_B")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(8)
                        .clamp(2, 32)
                        .min(avail)
                        .max(1);
                    let ext_max = std::env::var("RAD_TT_DS_EXT_MAX")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(8)
                        .clamp(2, 32)
                        .min(avail)
                        .max(1);
                    let cap_total = ext_max.max(tree_b).min(avail).max(1);
                    if let Some((tokens, parents, depths, anc)) = tt
                        .dstreamer_draft_tree(seq, pending_tok, pos0, tree_b, cap_total)
                        .map_err(|e| anyhow!("{e}"))?
                    {
                        return Ok(UBTreeProposal { tokens, parents, depths, anc });
                    }
                }
                let eff_k = max_k.unwrap_or(self.cfg.window_size).min(tt.ds_k().max(1)).clamp(1, 8).min(avail).max(1);
                let tokens = tt
                    .dstreamer_draft(seq, pending_tok, pos0, eff_k)
                    .map_err(|e| anyhow!("{e}"))?;
                let k = tokens.len();
                let mut parents = Vec::with_capacity(k);
                let mut depths = Vec::with_capacity(k);
                let mut anc = Vec::with_capacity(k);
                for i in 0..k {
                    parents.push(i as i32 - 1);
                    depths.push(i as i32);
                    anc.push(if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 });
                }
                return Ok(UBTreeProposal { tokens, parents, depths, anc });
            }
        }
        if let Some(ref tt) = target.tt_qwen4 {
            if tt.is_finalized() && tt.has_dstreamer() {
                let avail = target.slot_max_ctx(seq).saturating_sub(target.seq_pos(seq) + 1).max(1);
                if seq == 0 {
                    let suf_max = std::env::var("RAD_TT_DS_SUF_CAP")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(16)
                        .min(32);
                    let suf_cap = suf_max.min(avail).saturating_sub(1);
                    let min_suf = if !self.copy_mode_active { 3 } else { 2 };
                    if suf_cap >= min_suf {
                        if let Some(sp) = self.propose_suffix_with_stage(pending_tok, suf_cap, min_suf, 1) {
                            return Ok(sp);
                        }
                    }
                }
                let use_tt_tree = std::env::var("RAD_TT_DS_TREE").map(|v| v != "0").unwrap_or(true);
                let pos0 = target.seq_pos(seq);
                if use_tt_tree {
                    let tree_b = std::env::var("RAD_TT_DS_TREE_B")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(8)
                        .clamp(2, 32)
                        .min(avail)
                        .max(1);
                    let ext_max = std::env::var("RAD_TT_DS_EXT_MAX")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(15)
                        .clamp(2, 32)
                        .min(avail)
                        .max(1);
                    let cap_total = ext_max.max(tree_b).min(avail).max(1);
                    if let Some((tokens, parents, depths, anc)) = tt
                        .dstreamer_draft_tree(seq, pending_tok, pos0, tree_b, cap_total)
                        .map_err(|e| anyhow!("{e}"))?
                    {
                        return Ok(UBTreeProposal { tokens, parents, depths, anc });
                    }
                }
                let chain_en = std::env::var("RAD_TT_DS_CHAIN").map(|v| v == "1").unwrap_or(false);
                let ds_k_env = std::env::var("RAD_TT_DS_K")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&v| v >= 2 && v <= 32);
                let base_k = if let Some(k) = ds_k_env {
                    k
                } else {
                    max_k.unwrap_or(self.cfg.window_size).min(tt.ds_k().max(1)).min(8)
                };
                let eff_k = if ds_k_env.is_some() {
                    base_k.clamp(1, 32).min(avail).max(1)
                } else if chain_en && base_k >= 8 && avail >= 15 {
                    15
                } else {
                    base_k.clamp(1, 8).min(avail).max(1)
                };
                let tokens = tt
                    .dstreamer_draft(seq, pending_tok, pos0, eff_k)
                    .map_err(|e| anyhow!("{e}"))?;
                let k = tokens.len();
                let mut parents = Vec::with_capacity(k);
                let mut depths = Vec::with_capacity(k);
                let mut anc = Vec::with_capacity(k);
                for i in 0..k {
                    parents.push(i as i32 - 1);
                    depths.push(i as i32);
                    anc.push(if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 });
                }
                return Ok(UBTreeProposal { tokens, parents, depths, anc });
            }
        }
        let tree_budget = max_k.unwrap_or(self.cfg.window_size).clamp(1, 63);
        let avail = target.slot_max_ctx(seq).saturating_sub(target.seq_pos(seq) + 1).max(1);
        let max_nodes = tree_budget.min(avail).min(63);
        if seq == 0 {
            let max_lin = if target.has_gdn() && cfg!(target_os = "macos") { 128 } else { 160 };
            let suf_cap = max_lin.min(avail).saturating_sub(1);
            let min_suf = if self.df2_selector.is_some() && !self.copy_mode_active { 6 } else { 2 };
            if suf_cap >= min_suf {
                if let Some(sp) = self.propose_suffix(pending_tok, suf_cap, min_suf) {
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

        if self.df2_selector.is_some() && !has_gru {
            return self.draft_df2_selector_seq(seq, pending_tok, target, max_nodes);
        }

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
                let nm = self.cfg.n_mask;
                self.run_adapter_on_seq(seq, pending_tok, target, nm)?;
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
                let run_k = if self.cfg.tap_ring_window > 0 { eff_k } else { self.cfg.n_mask };
                self.run_adapter_on_seq(seq, pending_tok, target, run_k)?;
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
        if n_users <= self.multi_cap && self.m_pk_meta.is_some() && self.m_multi_ptrs.is_some() && self.m_inj_meta.is_some() {
            return Ok(());
        }
        let min_cap = if cfg!(target_os = "macos") { 4 } else { 8 };
        let cap = n_users.next_power_of_two().max(min_cap);
        let min_tot = if cfg!(target_os = "macos") { 64 } else { 128 };
        let tot = (cap * self.cfg.n_mask).max(min_tot);
        let q_dim = self.n_q_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let gh_max = self.gru.as_ref().map(|g| g.gru_hidden).unwrap_or(0);
        let tap_in = self.tap_fc.as_ref().map(|l| l.n_in).unwrap_or(0);
        let max_k = self.n_embd.max(q_dim).max(self.mlp_rank).max(gh_max).max(tap_in);
        let xq_row = ((max_k + 31) / 32) * 40;
        self.m_mask_ids = Some(dev_alloc(tot * 4)?);
        self.m_pos_ids = Some(dev_alloc(tot * 4)?);
        self.m_ring_kv_pos = Some(dev_alloc(tot * 4)?);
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
        if self.dyn_buf.is_some() && self.cfg.conv_group_size > 0 {
            let dyn_dim = (self.n_embd / self.cfg.conv_group_size) * 4;
            self.m_dyn_buf = Some(dev_alloc(tot * dyn_dim * 4)?);
            self.m_x_conv = Some(dev_alloc(tot * self.n_embd * 4)?);
        }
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
        if let Some(ref df2) = self.df2_selector {
            let n_pred_cap = (cap * self.cfg.n_mask.saturating_sub(1).max(1)).max(min_tot);
            let xq_embd_row = ((self.n_embd + 31) / 32) * 40;
            self.m_df2_h_pred = Some(dev_alloc(n_pred_cap * self.n_embd * 4)?);
            self.m_df2_xq_pred = Some(dev_alloc(n_pred_cap * xq_embd_row.max(64))?);
            self.m_df2_h_proj = Some(dev_alloc(n_pred_cap * df2.rank * 4)?);
            self.m_df2_cand_ids = Some(dev_alloc(n_pred_cap * 16 * 4)?);
            self.m_df2_cand_vals = Some(dev_alloc(n_pred_cap * 16 * 4)?);
            self.m_df2_draft_toks = Some(dev_alloc(tot * 4)?);
        }
        self.m_pk_meta = Some(dev_alloc(688 * 4)?);
        self.m_inj_meta = Some(dev_alloc(160 * 4)?);
        self.m_multi_ptrs = Some(dev_alloc((self.layers.len() * 32).max(32) * 8)?);
        self.m_multi_ptrs_seqs.clear();
        self.m_packed_graphs.clear();
        self.m_packed_warmed.clear();
        self.m_packed_failed.clear();
        self.m_inj_graphs.clear();
        self.m_inj_warmed.clear();
        self.m_inj_failed.clear();
        self.multi_cap = cap;
        Ok(())
    }

    fn enqueue_draft_multi_body_packed(
        &self,
        s: HipStream,
        n_users: usize,
        b_tot: usize,
        n_pred: usize,
        max_ku_cap: usize,
        df2_sub_mode: i32,
        df2_sub_n: usize,
        target: &StandardLlm,
    ) -> Result<bool> {
        let d_mp_base = self.m_multi_ptrs.as_ref().unwrap().ptr as *const u64;
        let d_meta = self.m_pk_meta.as_ref().unwrap().ptr as *const i32;
        let (d_pk_toks, d_pk_pos, d_pk_rkv, d_u_off, d_u_len, d_p_off, d_p_idx, d_anchor) = unsafe {
            (
                d_meta,
                d_meta.add(128),
                d_meta.add(256),
                d_meta.add(384),
                d_meta.add(400),
                d_meta.add(416),
                d_meta.add(432),
                d_meta.add(560),
            )
        };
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

        let h_i = self.n_embd as i32;
        let bt_i = b_tot as i32;
        let nqh_i = self.n_q_heads as i32;
        let nkvh_i = self.n_kv_heads as i32;
        let dh_i = self.head_dim as i32;
        let rank_i = self.mlp_rank as i32;
        let ring_cap = self.ring_cap() as i32;
        let caps_i = [ring_cap; 16];
        let nu_arg = -(1000 + n_users as i32);
        let anc_ptr = if self.cfg.causal_block {
            self.d_causal_anc.ptr as *const u64
        } else {
            std::ptr::null()
        };
        let can_fuse_q8 = !cfg!(target_os = "macos") && self.n_embd <= 8192 && (self.n_embd & 31) == 0;
        let max_qkv_b = if cfg!(target_os = "macos") { 256 } else { 128 };
        let conv_gs = self.cfg.conv_group_size as i32;

        let draft_toks_p = self.m_df2_draft_toks.as_ref().unwrap().ptr as *mut i32;
        unsafe {
            if ops_ext::rad_llm_cap_gather_f32(s, d_pk_toks as *const f32, draft_toks_p as *mut f32, std::ptr::null(), 1, bt_i, -1, 1) != 0 {
                rad_hip::hipMemcpyAsync(draft_toks_p as *mut core::ffi::c_void, d_pk_toks as *const core::ffi::c_void, b_tot * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
        }
        target.embed_tokens_raw_into_dev_on(s, d_pk_toks, x_p, b_tot)?;
        let mut pending_delta = false;

        for (li, l) in self.layers.iter().enumerate() {
            let has_aconv = conv_gs > 0 && l.attn_conv_proj.is_some() && l.attn_conv_base.is_some() && self.m_dyn_buf.is_some() && self.m_x_conv.is_some();
            let attn_q8 = matches!(l.q_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let aconv_q8 = l.attn_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let attn_fuse = if ((has_aconv && aconv_q8) || (!has_aconv && attn_q8)) && can_fuse_q8 { 1 } else { 0 };
            let delta_in = if pending_delta { proj_p as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, delta_in, std::ptr::null(), l.input_layernorm.ptr as *const f32,
                    x_norm_p, xq_p, h_i, bt_i, self.rms_eps, 0.0, attn_fuse,
                );
            }
            let attn_in_ptr = if has_aconv {
                let cp = l.attn_conv_proj.as_ref().unwrap();
                let cb = l.attn_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                let xc = self.m_x_conv.as_ref().unwrap();
                if attn_fuse != 0 {
                    cp.matmul_prequant(s, xq_p, x_norm_p as *const f32, db.ptr as *mut f32, b_tot)?;
                } else {
                    cp.matmul(s, x_norm_p as *const f32, xq_p, db.ptr as *mut f32, b_tot)?;
                }
                if attn_q8 && (self.n_embd & 31) == 0 {
                    unsafe {
                        ops::rad_dflash2_conv_packed_q8(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, d_anchor, xq_p, h_i, conv_gs, 0, bt_i);
                    }
                } else {
                    unsafe {
                        ops::rad_dflash2_conv_packed(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, d_anchor, xc.ptr as *mut f32, h_i, conv_gs, 0, bt_i);
                        if attn_q8 {
                            ops::rad_quantize_q8_1(s, xc.ptr as *const f32, xq_p, h_i, bt_i);
                        }
                    }
                }
                xc.ptr as *const f32
            } else {
                if attn_q8 && attn_fuse == 0 {
                    unsafe {
                        ops::rad_quantize_q8_1(s, x_norm_p as *const f32, xq_p, h_i, bt_i);
                    }
                }
                x_norm_p as *const f32
            };
            let mut qkv_done = false;
            if b_tot >= 2
                && b_tot <= max_qkv_b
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
                        bt_i,
                    ) == 0
                };
            }
            if !qkv_done {
                l.q_proj.matmul_prequant(s, xq_p, attn_in_ptr, q_p, b_tot)?;
                l.k_proj.matmul_prequant(s, xq_p, attn_in_ptr, k_p, b_tot)?;
                l.v_proj.matmul_prequant(s, xq_p, attn_in_ptr, v_p, b_tot)?;
            }
            let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let (kc_arg, vc_arg) = unsafe {
                (
                    d_mp_base.add(li * 32) as *const *mut u16,
                    d_mp_base.add(li * 32 + 16) as *const *mut u16,
                )
            };
            let qk_ok = unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv_multi(
                    s,
                    q_p,
                    k_p,
                    v_p as *const f32,
                    qn_ptr,
                    kn_ptr,
                    kc_arg,
                    vc_arg,
                    d_u_off,
                    d_u_len,
                    caps_i.as_ptr(),
                    d_pk_pos,
                    d_pk_rkv,
                    nu_arg,
                    max_ku_cap as i32,
                    nqh_i,
                    nkvh_i,
                    dh_i,
                    dh_i,
                    self.rope_theta,
                    self.rms_eps,
                    1,
                    0.0,
                    1,
                ) == 0
            };
            if !qk_ok {
                return Ok(false);
            }
            let mut gqa_q8_ok = false;
            if !cfg!(target_os = "macos")
                && self.head_dim == 128
                && matches!(l.o_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                && self.n_q_heads * self.head_dim == l.o_proj.n_in
            {
                gqa_q8_ok = unsafe {
                    ops_ext::rad_llm_gqa_tree_dpos_multi(
                        s,
                        q_p as *const f32,
                        kc_arg as *const *const u16,
                        vc_arg as *const *const u16,
                        d_u_off,
                        d_u_len,
                        std::ptr::null(),
                        anc_ptr,
                        xq_p as *mut f32,
                        d_pk_rkv,
                        nu_arg,
                        max_ku_cap as i32,
                        nqh_i,
                        nkvh_i,
                        -dh_i,
                        0,
                        0.0,
                        1,
                    ) == 0
                };
            }
            if gqa_q8_ok {
                l.o_proj.matmul_prequant(s, xq_p, attn_p as *const f32, proj_p, b_tot)?;
            } else {
                let gqa_ok = unsafe {
                    ops_ext::rad_llm_gqa_tree_dpos_multi(
                        s,
                        q_p as *const f32,
                        kc_arg as *const *const u16,
                        vc_arg as *const *const u16,
                        d_u_off,
                        d_u_len,
                        std::ptr::null(),
                        anc_ptr,
                        attn_p,
                        d_pk_rkv,
                        nu_arg,
                        max_ku_cap as i32,
                        nqh_i,
                        nkvh_i,
                        dh_i,
                        0,
                        0.0,
                        1,
                    ) == 0
                };
                if !gqa_ok {
                    return Ok(false);
                }
                l.o_proj.matmul(s, attn_p as *const f32, xq_p, proj_p, b_tot)?;
            }
            let attn_delta = if has_aconv {
                let cb = l.attn_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                unsafe {
                    ops::rad_dflash2_conv_add_packed(s, proj_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, d_anchor, x_p, h_i, conv_gs, 1, bt_i);
                }
                std::ptr::null()
            } else {
                proj_p as *const f32
            };
            let has_mconv = conv_gs > 0 && l.mlp_conv_proj.is_some() && l.mlp_conv_base.is_some() && self.m_dyn_buf.is_some() && self.m_x_conv.is_some();
            let mlp_fmt = l.gate_up_proj.as_ref().or(l.gate_proj.as_ref()).map(|g| g.fmt).unwrap_or(LinearFormat::Bf16);
            let mlp_q8 = matches!(mlp_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let mconv_q8 = l.mlp_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let mlp_fuse = if ((has_mconv && mconv_q8) || (!has_mconv && mlp_q8)) && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, attn_delta, std::ptr::null(), l.post_attn_layernorm.ptr as *const f32,
                    x_norm_p, xq_p, h_i, bt_i, self.rms_eps, 0.0, mlp_fuse,
                );
            }
            let mlp_in_ptr = if has_mconv {
                let cp = l.mlp_conv_proj.as_ref().unwrap();
                let cb = l.mlp_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                let xc = self.m_x_conv.as_ref().unwrap();
                if mlp_fuse != 0 {
                    cp.matmul_prequant(s, xq_p, x_norm_p as *const f32, db.ptr as *mut f32, b_tot)?;
                } else {
                    cp.matmul(s, x_norm_p as *const f32, xq_p, db.ptr as *mut f32, b_tot)?;
                }
                if mlp_q8 && (self.n_embd & 31) == 0 {
                    unsafe {
                        ops::rad_dflash2_conv_packed_q8(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, d_anchor, xq_p, h_i, conv_gs, 0, bt_i);
                    }
                } else {
                    unsafe {
                        ops::rad_dflash2_conv_packed(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, d_anchor, xc.ptr as *mut f32, h_i, conv_gs, 0, bt_i);
                        if mlp_q8 {
                            ops::rad_quantize_q8_1(s, xc.ptr as *const f32, xq_p, h_i, bt_i);
                        }
                    }
                }
                xc.ptr as *const f32
            } else {
                if mlp_q8 && mlp_fuse == 0 {
                    unsafe {
                        ops::rad_quantize_q8_1(s, x_norm_p as *const f32, xq_p, h_i, bt_i);
                    }
                }
                x_norm_p as *const f32
            };
            if let Some(ref gu) = l.gate_up_proj {
                gu.matmul_prequant(s, xq_p, mlp_in_ptr, gu_p, b_tot)?;
                let down_q8 = !cfg!(target_os = "macos") && matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
                if down_q8 && (self.mlp_rank & 31) == 0 {
                    unsafe {
                        ops_ext::rad_dstreamer_swiglu_q8(s, gu_p as *const f32, std::ptr::null_mut(), xq_p, bt_i, rank_i);
                    }
                    l.down_proj.matmul_prequant(s, xq_p, act_p as *const f32, proj_p, b_tot)?;
                } else {
                    unsafe {
                        ops_ext::rad_dstreamer_swiglu_split(s, gu_p as *const f32, act_p, bt_i, rank_i);
                    }
                    l.down_proj.matmul(s, act_p as *const f32, xq_p, proj_p, b_tot)?;
                }
            } else if let (Some(ref wg), Some(ref wu)) = (&l.gate_proj, &l.up_proj) {
                let max_gu_b = if cfg!(target_os = "macos") { 16 } else { 128 };
                let min_gu_b = if wg.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
                let mut gu_fused = false;
                if b_tot >= min_gu_b
                    && b_tot <= max_gu_b
                    && matches!(wg.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && wg.fmt == wu.fmt
                    && matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && wg.bias.is_none()
                    && wu.bias.is_none()
                {
                    let k_arg = if wg.fmt == LinearFormat::Q8_0 { -(wg.n_in as i32) } else { wg.n_in as i32 };
                    gu_fused = unsafe {
                        ops_ext::rad_llm_gu_act_q4_b4(
                            s, wg.w.ptr as *const u8, wu.w.ptr as *const u8,
                            xq_p, act_p as *mut core::ffi::c_void, rank_i, k_arg, bt_i, 0,
                        ) == 0
                    };
                }
                if gu_fused {
                    l.down_proj.matmul_prequant(s, act_p as *mut core::ffi::c_void, act_p as *const f32, proj_p, b_tot)?;
                } else {
                    let g_ptr = gu_p;
                    let u_ptr = unsafe { gu_p.add(b_tot * self.mlp_rank) };
                    wg.matmul_prequant(s, xq_p, mlp_in_ptr, g_ptr, b_tot)?;
                    wu.matmul_prequant(s, xq_p, mlp_in_ptr, u_ptr, b_tot)?;
                    let wq_mode = if matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.mlp_rank & 31) == 0 { 1 } else { 0 };
                    unsafe {
                        ops_ext::rad_llm_act_mul_q8(s, g_ptr as *const f32, u_ptr as *const f32, act_p, xq_p, rank_i, bt_i, 0, wq_mode);
                    }
                    if wq_mode != 0 {
                        l.down_proj.matmul_prequant(s, xq_p, act_p as *const f32, proj_p, b_tot)?;
                    } else {
                        l.down_proj.matmul(s, act_p as *const f32, xq_p, proj_p, b_tot)?;
                    }
                }
            }
            if has_mconv {
                let cb = l.mlp_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                unsafe {
                    ops::rad_dflash2_conv_add_packed(s, proj_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, d_anchor, x_p, h_i, conv_gs, 1, bt_i);
                }
                pending_delta = false;
            } else {
                pending_delta = true;
            }
        }

        let final_delta = if pending_delta { proj_p as *const f32 } else { std::ptr::null() };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(
                s, x_p, final_delta, std::ptr::null(), self.adapter_norm.ptr as *const f32,
                hout_p, std::ptr::null_mut(), h_i, bt_i, self.rms_eps, 0.0, 0,
            );
        }
        if n_pred == 0 {
            return Ok(true);
        }
        let h_pred_p = self.m_df2_h_pred.as_ref().unwrap().ptr as *mut f32;
        let xq_pred_p = self.m_df2_xq_pred.as_ref().unwrap().ptr;
        let h_proj_p = self.m_df2_h_proj.as_ref().unwrap().ptr as *mut f32;
        let cand_ids_p = self.m_df2_cand_ids.as_ref().unwrap().ptr as *mut i32;
        let cand_vals_p = self.m_df2_cand_vals.as_ref().unwrap().ptr as *mut f32;
        let draft_toks_p = self.m_df2_draft_toks.as_ref().unwrap().ptr as *mut i32;
        if unsafe { ops::rad_dflash2_gather_pred_f32(s, hout_p as *const f32, h_pred_p, d_p_idx, h_i, n_pred as i32) } != 0 {
            return Ok(false);
        }
        let df2 = self.df2_selector.as_ref().unwrap();
        let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
        df2.hidden_proj.matmul(s, h_pred_p as *const f32, xq_pred_p, h_proj_p, n_pred)?;
        let hp_preq = !cfg!(target_os = "macos") && matches!(df2.hidden_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        let screened = if hp_preq {
            target.try_lm_head_screen_topk16_sub_prequant_on(
                s, h_pred_p as *const f32, xq_pred_p as *const core::ffi::c_void,
                n_pred, df2_sub_mode, df2_sub_n, cand_ids_p, cand_vals_p,
            )
        } else {
            target.try_lm_head_screen_topk16_sub_on(
                s, h_pred_p as *const f32, xq_pred_p,
                n_pred, df2_sub_mode, df2_sub_n, cand_ids_p, cand_vals_p,
            )
        };
        if !screened {
            return Ok(false);
        }
        unsafe {
            ops::rad_dflash2_select_path_packed(
                s,
                cand_ids_p as *const i32,
                cand_vals_p as *const f32,
                h_proj_p as *const f32,
                df2.pred_cb.ptr as *const u16,
                df2.succ_cb.ptr as *const u16,
                d_u_off,
                d_u_len,
                d_p_off,
                draft_toks_p,
                n_users as i32,
                df2.rank as i32,
                eff_softcap,
            );
        }
        Ok(true)
    }

    pub fn draft_multi_enqueue_packed(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        k_vec: &[usize],
        target: &mut StandardLlm,
    ) -> Result<Option<*const i32>> {
        if target.tt_qwen4.is_some() || target.tt_muse().is_some() {
            return Ok(None);
        }
        let n_users = seqs.len();
        let ring_w = self.cfg.tap_ring_window;
        if cfg!(target_os = "macos")
            || ring_w == 0
            || n_users == 0
            || n_users > 16
            || n_users != anchor_toks.len()
            || n_users != k_vec.len()
            || self.df2_selector.is_none()
            || self.head_dim > 256
            || (self.n_embd & 3) != 0
            || unsafe { ops_ext::rad_llm_multi_dev_ptrs_supported() == 0 }
        {
            return Ok(None);
        }
        let max_ku_lim = self.cfg.n_mask.min(16);
        let b_tot: usize = k_vec.iter().sum();
        let max_ku_req = k_vec.iter().copied().max().unwrap_or(1);
        if b_tot == 0 || b_tot > 128 || k_vec.iter().any(|&ku| ku == 0 || ku > max_ku_lim) {
            return Ok(None);
        }
        let max_ku_cap = if max_ku_req <= 5 { 5 } else if max_ku_req <= 6 { 6 } else if max_ku_req <= 8 { 8 } else { max_ku_lim }.min(max_ku_lim);
        let n_pred = b_tot - n_users;
        if n_pred > 128 {
            return Ok(None);
        }
        self.ensure_multi_bufs(n_users)?;
        for &sq in seqs {
            self.ensure_ring_slot(sq)?;
        }
        let (df2_sub_mode, df2_sub_n) = self.ensure_draft_vocab(target);
        if !target.can_screen_lm_head(n_pred.max(1)) {
            return Ok(None);
        }

        let mut meta = [0i32; 688];
        for j in 0..b_tot {
            meta[j] = self.cfg.mask_id;
        }
        let mut cur_u = 0usize;
        let mut cur_p = 0usize;
        for u in 0..n_users {
            let ku = k_vec[u];
            let sq = seqs[u];
            let kv_len = target.seq_pos(sq);
            let r_len = self.ring_slots[sq].ring_len.min(ring_w);
            meta[384 + u] = cur_u as i32;
            meta[400 + u] = ku as i32;
            meta[416 + u] = cur_p as i32;
            meta[560 + cur_u] = 1;
            meta[cur_u] = anchor_toks[u];
            for j in 0..ku {
                meta[128 + cur_u + j] = (kv_len + j) as i32;
                meta[256 + cur_u + j] = (r_len + j) as i32;
                if j > 0 {
                    meta[432 + cur_p + j - 1] = (cur_u + j) as i32;
                }
            }
            cur_u += ku;
            cur_p += ku - 1;
        }

        let s = target.stream_handle();
        let meta_len = 560 + b_tot;
        let used_pin = if let Some(ref pin) = self.h_pin {
            if pin.len >= 3072 + meta_len * 4 {
                unsafe {
                    let dst_h = (pin.ptr as *mut u8).add(3072);
                    std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, dst_h, meta_len * 4);
                    let rc = rad_hip::hipMemcpyAsync(
                        self.m_pk_meta.as_ref().unwrap().ptr,
                        dst_h as *const core::ffi::c_void,
                        meta_len * 4,
                        rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                        s,
                    );
                    rc == rad_hip::HIP_SUCCESS
                }
            } else {
                false
            }
        } else {
            false
        };
        if !used_pin {
            let mb = unsafe { std::slice::from_raw_parts(meta.as_ptr() as *const u8, meta_len * 4) };
            Self::copy_small_h2d(self.m_pk_meta.as_mut().unwrap(), mb, s)?;
        }
        if self.m_multi_ptrs_seqs.as_slice() != seqs {
            let mut host_ptrs = vec![0u64; (self.layers.len() * 32).max(32)];
            for li in 0..self.layers.len() {
                let base = li * 32;
                for u in 0..n_users {
                    let slot = &self.ring_slots[seqs[u]];
                    host_ptrs[base + u] = slot.k_ring[li].ptr as u64;
                    host_ptrs[base + 16 + u] = slot.v_ring[li].ptr as u64;
                }
            }
            let raw = unsafe { std::slice::from_raw_parts(host_ptrs.as_ptr() as *const u8, host_ptrs.len() * 8) };
            dev_copy_from(self.m_multi_ptrs.as_mut().unwrap(), raw, Some(s))?;
            self.m_multi_ptrs_seqs.clear();
            self.m_multi_ptrs_seqs.extend_from_slice(seqs);
        }

        let embd_ptr = target.tok_embd_ptr();
        let can_graph = embd_ptr != 0
            && std::env::var("RAD_MULTI_GRAPH").map(|v| v != "0").unwrap_or(true)
            && std::env::var("RAD_NO_GRAPH").map(|v| v != "1").unwrap_or(true);
        let bt_key = b_tot * 32 + max_ku_cap;
        let gkey = (n_users, bt_key, embd_ptr);
        let mut ran = false;
        if can_graph {
            let have_g = self.m_packed_graphs.iter().any(|(nu, bt, gt, _)| *nu == gkey.0 && *bt == gkey.1 && *gt == gkey.2);
            let failed_g = self.m_packed_failed.iter().any(|k| *k == gkey);
            let warmed_g = self.m_packed_warmed.iter().any(|k| *k == gkey);
            if !have_g && !failed_g {
                if !warmed_g {
                    self.m_packed_warmed.push(gkey);
                    if !self.enqueue_draft_multi_body_packed(s, n_users, b_tot, n_pred, max_ku_cap, df2_sub_mode, df2_sub_n, target)? {
                        return Ok(None);
                    }
                    ran = true;
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s); }
                    let mut cap_ok = false;
                    let cap = unsafe {
                        CapturedGraph::capture(|gs| {
                            if let Ok(true) = self.enqueue_draft_multi_body_packed(gs, n_users, b_tot, n_pred, max_ku_cap, df2_sub_mode, df2_sub_n, target) {
                                cap_ok = true;
                            }
                        })
                    };
                    if let (true, Ok(g)) = (cap_ok, cap) {
                        if self.m_packed_graphs.len() >= 32 {
                            self.m_packed_graphs.remove(0);
                        }
                        self.m_packed_graphs.push((gkey.0, gkey.1, gkey.2, g));
                    } else {
                        self.m_packed_failed.push(gkey);
                    }
                }
            }
            if !ran {
                if let Some((_, _, _, ref g)) = self.m_packed_graphs.iter().find(|(nu, bt, gt, _)| *nu == gkey.0 && *bt == gkey.1 && *gt == gkey.2) {
                    g.launch_on(s).map_err(rad_hip::HipFail)?;
                    ran = true;
                }
            }
        }
        if !ran {
            if !self.enqueue_draft_multi_body_packed(s, n_users, b_tot, n_pred, max_ku_cap, df2_sub_mode, df2_sub_n, target)? {
                return Ok(None);
            }
        }
        Ok(Some(self.m_df2_draft_toks.as_ref().unwrap().ptr as *const i32))
    }

    pub fn draft_multi_enqueue(
        &mut self,
        seqs: &[usize],
        anchor_toks: &[i32],
        target: &mut StandardLlm,
        max_k: usize,
    ) -> Result<Option<(*const i32, usize)>> {
        if target.tt_qwen4.is_some() || target.tt_muse().is_some() {
            return Ok(None);
        }
        let n_u = seqs.len();
        if n_u == 0 || seqs.len() != anchor_toks.len() || self.df2_selector.is_none() || max_k < 2 {
            return Ok(None);
        }
        let ring_w = self.cfg.tap_ring_window;
        let n_mask = if ring_w > 0 {
            max_k.clamp(2, self.cfg.n_mask)
        } else {
            self.cfg.n_mask
        };
        if n_mask < 2 {
            return Ok(None);
        }
        if ring_w > 0 && n_u <= 16 && n_u * n_mask <= 128 {
            let k_vec = vec![n_mask; n_u];
            if let Some(d_toks) = self.draft_multi_enqueue_packed(seqs, anchor_toks, &k_vec, target)? {
                return Ok(Some((d_toks, n_mask)));
            }
        }
        if n_u < 2 {
            return Ok(None);
        }
        self.ensure_multi_bufs(n_u)?;
        if ring_w > 0 {
            for &sq in seqs {
                self.ensure_ring_slot(sq)?;
            }
        }
        let s = target.stream_handle();
        let tot = n_u * n_mask;
        let mut mask_ids = vec![self.cfg.mask_id; tot];
        let mut pos_ids = vec![0i32; tot];
        let mut ring_kv_pos = vec![0i32; tot];
        let mut init_toks = vec![0i32; tot];
        for (u, (&sq, &tok)) in seqs.iter().zip(anchor_toks.iter()).enumerate() {
            let kv_len = target.seq_pos(sq);
            let r_len = if ring_w > 0 { self.ring_slots[sq].ring_len.min(ring_w) } else { 0 };
            mask_ids[u * n_mask] = tok;
            init_toks[u * n_mask] = tok;
            for i in 0..n_mask {
                pos_ids[u * n_mask + i] = (kv_len + i) as i32;
                ring_kv_pos[u * n_mask + i] = (r_len + i) as i32;
            }
        }
        let mb = unsafe { std::slice::from_raw_parts(mask_ids.as_ptr() as *const u8, tot * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, tot * 4) };
        let itb = unsafe { std::slice::from_raw_parts(init_toks.as_ptr() as *const u8, tot * 4) };
        Self::copy_small_h2d(self.m_mask_ids.as_mut().unwrap(), mb, s)?;
        Self::copy_small_h2d(self.m_pos_ids.as_mut().unwrap(), pb, s)?;
        Self::copy_small_h2d(self.m_df2_draft_toks.as_mut().unwrap(), itb, s)?;
        if ring_w > 0 {
            let rb = unsafe { std::slice::from_raw_parts(ring_kv_pos.as_ptr() as *const u8, tot * 4) };
            Self::copy_small_h2d(self.m_ring_kv_pos.as_mut().unwrap(), rb, s)?;
        }

        let d_mask_p = self.m_mask_ids.as_ref().unwrap().ptr as *const i32;
        let d_pos_p = self.m_pos_ids.as_ref().unwrap().ptr as *const i32;
        let d_rkv_p = self.m_ring_kv_pos.as_ref().unwrap().ptr as *const i32;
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

        if ring_w > 0 {
            target.embed_tokens_raw_into_dev_on(s, d_mask_p, x_p, tot)?;
        } else {
            target.embed_tokens_into_dev_on(s, d_mask_p, x_p, tot)?;
        }
        let h_i = self.n_embd as i32;
        let nm_i = n_mask as i32;
        let tot_i = tot as i32;
        let nqh_i = self.n_q_heads as i32;
        let nkvh_i = self.n_kv_heads as i32;
        let dh_i = self.head_dim as i32;
        let rank_i = self.mlp_rank as i32;
        let q_dim = self.n_q_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let can_fuse_q8 = !cfg!(target_os = "macos") && self.n_embd <= 8192 && (self.n_embd & 31) == 0;
        let max_qkv_b = if cfg!(target_os = "macos") { 256 } else { 128 };
        let conv_gs = self.cfg.conv_group_size as i32;
        let mut pending_delta = false;

        for (li, l) in self.layers.iter().enumerate() {
            let has_aconv = conv_gs > 0 && l.attn_conv_proj.is_some() && l.attn_conv_base.is_some() && self.m_dyn_buf.is_some() && self.m_x_conv.is_some();
            let attn_q8 = matches!(l.q_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let aconv_q8 = l.attn_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let attn_fuse = if ((has_aconv && aconv_q8) || (!has_aconv && attn_q8)) && can_fuse_q8 { 1 } else { 0 };
            let delta_in = if pending_delta { proj_p as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, delta_in, std::ptr::null(), l.input_layernorm.ptr as *const f32,
                    x_norm_p, xq_p, h_i, tot_i, self.rms_eps, 0.0, attn_fuse,
                );
            }
            let attn_in_ptr = if has_aconv {
                let cp = l.attn_conv_proj.as_ref().unwrap();
                let cb = l.attn_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                let xc = self.m_x_conv.as_ref().unwrap();
                if attn_fuse != 0 {
                    cp.matmul_prequant(s, xq_p, x_norm_p as *const f32, db.ptr as *mut f32, tot)?;
                } else {
                    cp.matmul(s, x_norm_p as *const f32, xq_p, db.ptr as *mut f32, tot)?;
                }
                let conv_q8_ok = attn_q8 && (self.n_embd & 31) == 0 && unsafe {
                    ops::rad_dflash2_conv_q8(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xq_p, h_i, nm_i, conv_gs, 0, tot_i) == 0
                };
                if !conv_q8_ok {
                    unsafe {
                        ops::rad_dflash2_conv(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xc.ptr as *mut f32, h_i, nm_i, conv_gs, 0, tot_i);
                        if attn_q8 {
                            ops::rad_quantize_q8_1(s, xc.ptr as *const f32, xq_p, h_i, tot_i);
                        }
                    }
                }
                xc.ptr as *const f32
            } else {
                if attn_q8 && attn_fuse == 0 {
                    unsafe {
                        ops::rad_quantize_q8_1(s, x_norm_p as *const f32, xq_p, h_i, tot_i);
                    }
                }
                x_norm_p as *const f32
            };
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
                l.q_proj.matmul_prequant(s, xq_p, attn_in_ptr, q_p, tot)?;
                l.k_proj.matmul_prequant(s, xq_p, attn_in_ptr, k_p, tot)?;
                l.v_proj.matmul_prequant(s, xq_p, attn_in_ptr, v_p, tot)?;
            }
            let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            if ring_w > 0 {
                let ring_cap = self.ring_cap() as i32;
                let anc_ptr = if self.cfg.causal_block {
                    self.d_causal_anc.ptr as *const u64
                } else {
                    std::ptr::null()
                };
                for (u, &sq) in seqs.iter().enumerate() {
                    let slot = &self.ring_slots[sq];
                    let r_len = slot.ring_len.min(ring_w) as i32;
                    unsafe {
                        let qu = q_p.add(u * n_mask * q_dim);
                        let ku = k_p.add(u * n_mask * kv_dim);
                        let vu = v_p.add(u * n_mask * kv_dim) as *const f32;
                        let ou = attn_p.add(u * n_mask * q_dim);
                        ops_ext::rad_llm_qk_norm_rope_kv(
                            s, qu, ku, vu, qn_ptr, kn_ptr,
                            slot.k_ring[li].ptr as *mut u16, slot.v_ring[li].ptr as *mut u16,
                            d_pos_p.add(u * n_mask), d_rkv_p.add(u * n_mask),
                            nm_i, nqh_i, nkvh_i, dh_i, dh_i, ring_cap,
                            self.rope_theta, self.rms_eps, 1, 0.0, 1,
                        );
                        let rc = ops_ext::rad_llm_gqa_tree(
                            s, qu as *const f32, slot.k_ring[li].ptr as *const u16, slot.v_ring[li].ptr as *const u16,
                            anc_ptr, ou, r_len, nm_i, nqh_i, nkvh_i, dh_i, ring_cap, 0, 0.0,
                        );
                        if rc != 0 {
                            bail!("dStreamer multi-enqueue ring-KV attention failed rc={rc}");
                        }
                    }
                }
            } else {
                for (u, &sq) in seqs.iter().enumerate() {
                    let kv = target.target_kv_view(sq, l.target_layer_idx)?;
                    let eff_win = match (self.cfg.attn_window, kv.swa_window) {
                        (aw, sw) if aw > 0 && sw > 0 => (aw as i32).min(sw),
                        (aw, _) if aw > 0 => aw as i32,
                        (_, sw) => sw,
                    };
                    unsafe {
                        let qu = q_p.add(u * n_mask * q_dim);
                        let ku = k_p.add(u * n_mask * kv_dim);
                        let vu = v_p.add(u * n_mask * kv_dim) as *const f32;
                        let ou = attn_p.add(u * n_mask * q_dim);
                        ops_ext::rad_llm_qk_norm_rope_kv(
                            s, qu, ku, vu, qn_ptr, kn_ptr, ku as *mut u16, vu as *mut u16,
                            d_pos_p.add(u * n_mask), d_pos_p.add(u * n_mask),
                            nm_i, nqh_i, nkvh_i, dh_i, kv.rope_dim, kv.max_ctx as i32,
                            kv.rope_theta, self.rms_eps, kv.rope_neox, 0.0, 0,
                        );
                        let rc = if kv.kv_tq_bits > 0 {
                            ops_ext::rad_dstreamer_attn_tq(
                                s, qu as *const f32, ku as *const f32, vu,
                                kv.k_ptr as *const u32, kv.v_ptr as *const u32, ou,
                                kv.kv_len as i32, nm_i, nqh_i, nkvh_i, dh_i, kv.max_ctx as i32, eff_win, kv.kv_tq_bits,
                            )
                        } else {
                            ops_ext::rad_dstreamer_attn_f16(
                                s, qu as *const f32, ku as *const f32, vu,
                                kv.k_ptr as *const u16, kv.v_ptr as *const u16, ou,
                                kv.kv_len as i32, nm_i, nqh_i, nkvh_i, dh_i, kv.max_ctx as i32, eff_win,
                            )
                        };
                        if rc != 0 {
                            bail!("dStreamer multi-enqueue attention failed rc={rc}");
                        }
                    }
                }
            }
            l.o_proj.matmul(s, attn_p as *const f32, xq_p, proj_p, tot)?;
            let attn_delta = if has_aconv {
                let cb = l.attn_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                unsafe {
                    ops::rad_dflash2_conv_add(s, proj_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, x_p, h_i, nm_i, conv_gs, 1, tot_i);
                }
                std::ptr::null()
            } else {
                proj_p as *const f32
            };
            let has_mconv = conv_gs > 0 && l.mlp_conv_proj.is_some() && l.mlp_conv_base.is_some() && self.m_dyn_buf.is_some() && self.m_x_conv.is_some();
            let mlp_fmt = l.gate_up_proj.as_ref().or(l.gate_proj.as_ref()).map(|g| g.fmt).unwrap_or(LinearFormat::Bf16);
            let mlp_q8 = matches!(mlp_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let mconv_q8 = l.mlp_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let mlp_fuse = if ((has_mconv && mconv_q8) || (!has_mconv && mlp_q8)) && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, attn_delta, std::ptr::null(), l.post_attn_layernorm.ptr as *const f32,
                    x_norm_p, xq_p, h_i, tot_i, self.rms_eps, 0.0, mlp_fuse,
                );
            }
            let mlp_in_ptr = if has_mconv {
                let cp = l.mlp_conv_proj.as_ref().unwrap();
                let cb = l.mlp_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                let xc = self.m_x_conv.as_ref().unwrap();
                if mlp_fuse != 0 {
                    cp.matmul_prequant(s, xq_p, x_norm_p as *const f32, db.ptr as *mut f32, tot)?;
                } else {
                    cp.matmul(s, x_norm_p as *const f32, xq_p, db.ptr as *mut f32, tot)?;
                }
                let conv_q8_ok = mlp_q8 && (self.n_embd & 31) == 0 && unsafe {
                    ops::rad_dflash2_conv_q8(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xq_p, h_i, nm_i, conv_gs, 0, tot_i) == 0
                };
                if !conv_q8_ok {
                    unsafe {
                        ops::rad_dflash2_conv(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xc.ptr as *mut f32, h_i, nm_i, conv_gs, 0, tot_i);
                        if mlp_q8 {
                            ops::rad_quantize_q8_1(s, xc.ptr as *const f32, xq_p, h_i, tot_i);
                        }
                    }
                }
                xc.ptr as *const f32
            } else {
                if mlp_q8 && mlp_fuse == 0 {
                    unsafe {
                        ops::rad_quantize_q8_1(s, x_norm_p as *const f32, xq_p, h_i, tot_i);
                    }
                }
                x_norm_p as *const f32
            };
            if let Some(ref gu) = l.gate_up_proj {
                gu.matmul_prequant(s, xq_p, mlp_in_ptr, gu_p, tot)?;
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
            } else if let (Some(ref wg), Some(ref wu)) = (&l.gate_proj, &l.up_proj) {
                let max_gu_b = if cfg!(target_os = "macos") { 16 } else { 128 };
                let min_gu_b = if wg.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
                let mut gu_fused = false;
                if tot >= min_gu_b
                    && tot <= max_gu_b
                    && matches!(wg.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && wg.fmt == wu.fmt
                    && matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && wg.bias.is_none()
                    && wu.bias.is_none()
                {
                    let k_arg = if wg.fmt == LinearFormat::Q8_0 { -(wg.n_in as i32) } else { wg.n_in as i32 };
                    gu_fused = unsafe {
                        ops_ext::rad_llm_gu_act_q4_b4(
                            s, wg.w.ptr as *const u8, wu.w.ptr as *const u8,
                            xq_p, act_p as *mut core::ffi::c_void, rank_i, k_arg, tot_i, 0,
                        ) == 0
                    };
                }
                if gu_fused {
                    l.down_proj.matmul_prequant(s, act_p as *mut core::ffi::c_void, act_p as *const f32, proj_p, tot)?;
                } else {
                    let g_ptr = gu_p;
                    let u_ptr = unsafe { gu_p.add(tot * self.mlp_rank) };
                    wg.matmul_prequant(s, xq_p, mlp_in_ptr, g_ptr, tot)?;
                    wu.matmul_prequant(s, xq_p, mlp_in_ptr, u_ptr, tot)?;
                    let wq_mode = if matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.mlp_rank & 31) == 0 { 1 } else { 0 };
                    unsafe {
                        ops_ext::rad_llm_act_mul_q8(s, g_ptr as *const f32, u_ptr as *const f32, act_p, xq_p, rank_i, tot_i, 0, wq_mode);
                    }
                    if wq_mode != 0 {
                        l.down_proj.matmul_prequant(s, xq_p, act_p as *const f32, proj_p, tot)?;
                    } else {
                        l.down_proj.matmul(s, act_p as *const f32, xq_p, proj_p, tot)?;
                    }
                }
            }
            if has_mconv {
                let cb = l.mlp_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                unsafe {
                    ops::rad_dflash2_conv_add(s, proj_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, x_p, h_i, nm_i, conv_gs, 1, tot_i);
                }
                pending_delta = false;
            } else {
                pending_delta = true;
            }
        }

        let (df2_sub_mode, df2_sub_n) = self.ensure_draft_vocab(target);
        let n_pred = n_u * (n_mask - 1);
        let h_dim = self.n_embd;
        let h_pred_p = self.m_df2_h_pred.as_ref().unwrap().ptr as *mut f32;
        let xq_pred_p = self.m_df2_xq_pred.as_ref().unwrap().ptr;
        let h_proj_p = self.m_df2_h_proj.as_ref().unwrap().ptr as *mut f32;
        let cand_ids_p = self.m_df2_cand_ids.as_ref().unwrap().ptr as *mut i32;
        let cand_vals_p = self.m_df2_cand_vals.as_ref().unwrap().ptr as *mut f32;
        let draft_toks_p = self.m_df2_draft_toks.as_ref().unwrap().ptr as *mut i32;
        let mut fused_pred = false;
        if !cfg!(target_os = "macos") && h_dim <= 8192 && (h_dim & 31) == 0 {
            if pending_delta {
                unsafe {
                    ops_ext::rad_llm_res_add_batch(s, x_p, proj_p as *const f32, h_i, tot_i);
                }
                pending_delta = false;
            }
            fused_pred = unsafe {
                ops::rad_dflash2_rmsnorm_q8_pred_multi(
                    s, x_p as *const f32, self.adapter_norm.ptr as *const f32,
                    h_pred_p, xq_pred_p, h_i, n_u as i32, n_mask as i32, self.rms_eps,
                ) == 0
            };
        }
        if !fused_pred {
            let final_delta = if pending_delta { proj_p as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, final_delta, std::ptr::null(), self.adapter_norm.ptr as *const f32,
                    hout_p, std::ptr::null_mut(), h_i, tot_i, self.rms_eps, 0.0, 0,
                );
                let row_bytes = h_dim * 4;
                let pred_per_u = n_mask - 1;
                for u in 0..n_u {
                    let src = hout_p.add((u * n_mask + 1) * h_dim) as *const core::ffi::c_void;
                    let dst = h_pred_p.add(u * pred_per_u * h_dim) as *mut core::ffi::c_void;
                    rad_hip::hipMemcpyAsync(dst, src, pred_per_u * row_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                }
            }
        }
        let df2 = self.df2_selector.as_ref().unwrap();
        let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
        let screened = if fused_pred && matches!(df2.hidden_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
            df2.hidden_proj.matmul_prequant(s, xq_pred_p, h_pred_p as *const f32, h_proj_p, n_pred)?;
            target.try_lm_head_screen_topk16_sub_prequant_on(
                s, h_pred_p as *const f32, xq_pred_p as *const core::ffi::c_void,
                n_pred, df2_sub_mode, df2_sub_n, cand_ids_p, cand_vals_p,
            )
        } else {
            df2.hidden_proj.matmul(s, h_pred_p as *const f32, xq_pred_p, h_proj_p, n_pred)?;
            target.try_lm_head_screen_topk16_sub_on(
                s, h_pred_p as *const f32, xq_pred_p,
                n_pred, df2_sub_mode, df2_sub_n, cand_ids_p, cand_vals_p,
            )
        };
        if !screened {
            return Ok(None);
        }
        unsafe {
            ops::rad_dflash2_select_path(
                s, cand_ids_p as *const i32, cand_vals_p as *const f32,
                h_proj_p as *const f32, df2.pred_cb.ptr as *const u16, df2.succ_cb.ptr as *const u16,
                draft_toks_p, std::ptr::null_mut(), n_u as i32, n_mask as i32, df2.rank as i32, eff_softcap, 0.0,
            );
        }
        Ok(Some((draft_toks_p as *const i32, n_mask)))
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
        if target.tt_qwen4.is_some() || target.tt_muse().is_some() {
            let k_u = max_k.clamp(2, 4);
            let k_lens = vec![k_u; n_u];
            return target.tt_draft_multi_k(seqs, anchor_toks, &k_lens, None);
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
        let ring_w = self.cfg.tap_ring_window;
        if ring_w > 0 {
            for &sq in seqs {
                self.ensure_ring_slot(sq)?;
            }
        }
        let s = target.stream_handle();
        let n_mask = if ring_w > 0 {
            max_k.clamp(2, self.cfg.n_mask)
        } else {
            self.cfg.n_mask
        };
        let tot = n_u * n_mask;
        let mut mask_ids = vec![self.cfg.mask_id; tot];
        let mut pos_ids = vec![0i32; tot];
        let mut ring_kv_pos = vec![0i32; tot];
        for (u, (&sq, &tok)) in seqs.iter().zip(anchor_toks.iter()).enumerate() {
            let kv_len = target.seq_pos(sq);
            let r_len = if ring_w > 0 { self.ring_slots[sq].ring_len.min(ring_w) } else { 0 };
            mask_ids[u * n_mask] = tok;
            for i in 0..n_mask {
                pos_ids[u * n_mask + i] = (kv_len + i) as i32;
                ring_kv_pos[u * n_mask + i] = (r_len + i) as i32;
            }
        }
        let mb = unsafe { std::slice::from_raw_parts(mask_ids.as_ptr() as *const u8, tot * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, tot * 4) };
        Self::copy_small_h2d(self.m_mask_ids.as_mut().unwrap(), mb, s)?;
        Self::copy_small_h2d(self.m_pos_ids.as_mut().unwrap(), pb, s)?;
        if ring_w > 0 {
            let rb = unsafe { std::slice::from_raw_parts(ring_kv_pos.as_ptr() as *const u8, tot * 4) };
            Self::copy_small_h2d(self.m_ring_kv_pos.as_mut().unwrap(), rb, s)?;
        }

        let d_mask_p = self.m_mask_ids.as_ref().unwrap().ptr as *const i32;
        let d_pos_p = self.m_pos_ids.as_ref().unwrap().ptr as *const i32;
        let d_rkv_p = self.m_ring_kv_pos.as_ref().unwrap().ptr as *const i32;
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

        if ring_w > 0 {
            target.embed_tokens_raw_into_dev_on(s, d_mask_p, x_p, tot)?;
        } else {
            target.embed_tokens_into_dev_on(s, d_mask_p, x_p, tot)?;
        }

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
        if ring_w == 0 {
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
        }
        let nqh_i = self.n_q_heads as i32;
        let nkvh_i = self.n_kv_heads as i32;
        let dh_i = self.head_dim as i32;
        let rank_i = self.mlp_rank as i32;
        let q_dim = self.n_q_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let can_fuse_q8 = !cfg!(target_os = "macos") && self.n_embd <= 8192 && (self.n_embd & 31) == 0;
        let max_qkv_b = if cfg!(target_os = "macos") { 256 } else { 128 };
        let conv_gs = self.cfg.conv_group_size as i32;
        let mut pending_delta = false;

        for (li, l) in self.layers.iter().enumerate() {
            let has_aconv = conv_gs > 0 && l.attn_conv_proj.is_some() && l.attn_conv_base.is_some() && self.m_dyn_buf.is_some() && self.m_x_conv.is_some();
            let attn_q8 = matches!(l.q_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let aconv_q8 = l.attn_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let attn_fuse = if ((has_aconv && aconv_q8) || (!has_aconv && attn_q8)) && can_fuse_q8 { 1 } else { 0 };
            let delta_in = if pending_delta { proj_p as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, delta_in, std::ptr::null(), l.input_layernorm.ptr as *const f32,
                    x_norm_p, xq_p, h_i, tot_i, self.rms_eps, 0.0, attn_fuse,
                );
            }
            let attn_in_ptr = if has_aconv {
                let cp = l.attn_conv_proj.as_ref().unwrap();
                let cb = l.attn_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                let xc = self.m_x_conv.as_ref().unwrap();
                if attn_fuse != 0 {
                    cp.matmul_prequant(s, xq_p, x_norm_p as *const f32, db.ptr as *mut f32, tot)?;
                } else {
                    cp.matmul(s, x_norm_p as *const f32, xq_p, db.ptr as *mut f32, tot)?;
                }
                let conv_q8_ok = attn_q8 && (self.n_embd & 31) == 0 && unsafe {
                    ops::rad_dflash2_conv_q8(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xq_p, h_i, nm_i, conv_gs, 0, tot_i) == 0
                };
                if !conv_q8_ok {
                    unsafe {
                        ops::rad_dflash2_conv(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xc.ptr as *mut f32, h_i, nm_i, conv_gs, 0, tot_i);
                        if attn_q8 {
                            ops::rad_quantize_q8_1(s, xc.ptr as *const f32, xq_p, h_i, tot_i);
                        }
                    }
                }
                xc.ptr as *const f32
            } else {
                if attn_q8 && attn_fuse == 0 {
                    unsafe {
                        ops::rad_quantize_q8_1(s, x_norm_p as *const f32, xq_p, h_i, tot_i);
                    }
                }
                x_norm_p as *const f32
            };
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
                l.q_proj.matmul_prequant(s, xq_p, attn_in_ptr, q_p, tot)?;
                l.k_proj.matmul_prequant(s, xq_p, attn_in_ptr, k_p, tot)?;
                l.v_proj.matmul_prequant(s, xq_p, attn_in_ptr, v_p, tot)?;
            }

            let qn_ptr = l.q_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let kn_ptr = l.k_norm.as_ref().map_or(std::ptr::null(), |b| b.ptr as *const f32);
            let mut gqa_q8_done = false;
            if ring_w > 0 {
                let ring_cap = self.ring_cap() as i32;
                let anc_ptr = if self.cfg.causal_block {
                    self.d_causal_anc.ptr as *const u64
                } else {
                    std::ptr::null()
                };
                let mut multi_ok = false;
                if !cfg!(target_os = "macos") && n_u <= 16 {
                    let mut kc_ptrs = [std::ptr::null_mut::<u16>(); 16];
                    let mut vc_ptrs = [std::ptr::null_mut::<u16>(); 16];
                    let mut offs_i = [0i32; 16];
                    let lens_i = [nm_i; 16];
                    let caps_i = [ring_cap; 16];
                    for (u, &sq) in seqs.iter().enumerate() {
                        let slot = &self.ring_slots[sq];
                        kc_ptrs[u] = slot.k_ring[li].ptr as *mut u16;
                        vc_ptrs[u] = slot.v_ring[li].ptr as *mut u16;
                        offs_i[u] = (u * n_mask) as i32;
                    }
                    let qk_ok = unsafe {
                        ops_ext::rad_llm_qk_norm_rope_kv_multi(
                            s, q_p, k_p, v_p as *const f32, qn_ptr, kn_ptr,
                            kc_ptrs.as_ptr(), vc_ptrs.as_ptr(), offs_i.as_ptr(), lens_i.as_ptr(), caps_i.as_ptr(),
                            d_pos_p, d_rkv_p, n_u as i32, nm_i, nqh_i, nkvh_i, dh_i, dh_i,
                            self.rope_theta, self.rms_eps, 1, 0.0, 1,
                        ) == 0
                    };
                    if qk_ok {
                        if self.head_dim == 128 && matches!(l.o_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && q_dim == l.o_proj.n_in {
                            gqa_q8_done = unsafe {
                                ops_ext::rad_llm_gqa_tree_dpos_multi(
                                    s, q_p as *const f32, kc_ptrs.as_ptr() as *const *const u16, vc_ptrs.as_ptr() as *const *const u16,
                                    offs_i.as_ptr(), lens_i.as_ptr(), std::ptr::null(), anc_ptr, xq_p as *mut f32, d_rkv_p,
                                    n_u as i32, nm_i, nqh_i, nkvh_i, -dh_i, 0, 0.0, 1,
                                ) == 0
                            };
                        }
                        if gqa_q8_done {
                            multi_ok = true;
                        } else {
                            multi_ok = unsafe {
                                ops_ext::rad_llm_gqa_tree_dpos_multi(
                                    s, q_p as *const f32, kc_ptrs.as_ptr() as *const *const u16, vc_ptrs.as_ptr() as *const *const u16,
                                    offs_i.as_ptr(), lens_i.as_ptr(), std::ptr::null(), anc_ptr, attn_p, d_rkv_p,
                                    n_u as i32, nm_i, nqh_i, nkvh_i, dh_i, 0, 0.0, 1,
                                ) == 0
                            };
                        }
                    }
                }
                if !multi_ok {
                    for (u, &sq) in seqs.iter().enumerate() {
                        let slot = &self.ring_slots[sq];
                        let r_len = slot.ring_len.min(ring_w) as i32;
                        unsafe {
                            let qu = q_p.add(u * n_mask * q_dim);
                            let ku = k_p.add(u * n_mask * kv_dim);
                            let vu = v_p.add(u * n_mask * kv_dim) as *const f32;
                            let ou = attn_p.add(u * n_mask * q_dim);
                            ops_ext::rad_llm_qk_norm_rope_kv(
                                s, qu, ku, vu, qn_ptr, kn_ptr,
                                slot.k_ring[li].ptr as *mut u16, slot.v_ring[li].ptr as *mut u16,
                                d_pos_p.add(u * n_mask), d_rkv_p.add(u * n_mask),
                                nm_i, nqh_i, nkvh_i, dh_i, dh_i, ring_cap,
                                self.rope_theta, self.rms_eps, 1, 0.0, 1,
                            );
                            let rc = ops_ext::rad_llm_gqa_tree(
                                s, qu as *const f32,
                                slot.k_ring[li].ptr as *const u16, slot.v_ring[li].ptr as *const u16,
                                anc_ptr, ou, r_len, nm_i, nqh_i, nkvh_i, dh_i, ring_cap, 0, 0.0,
                            );
                            if rc != 0 {
                                bail!("dStreamer multi ring-KV NAX attention kernel failed rc={rc}");
                            }
                        }
                    }
                }
            } else {
                let kv0 = target.target_kv_view(seqs[0], l.target_layer_idx)?;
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
            }

            if gqa_q8_done {
                l.o_proj.matmul_prequant(s, xq_p, attn_p as *const f32, proj_p, tot)?;
            } else {
                l.o_proj.matmul(s, attn_p as *const f32, xq_p, proj_p, tot)?;
            }
            let attn_delta = if has_aconv {
                let cb = l.attn_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                unsafe {
                    ops::rad_dflash2_conv_add(s, proj_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, x_p, h_i, nm_i, conv_gs, 1, tot_i);
                }
                std::ptr::null()
            } else {
                proj_p as *const f32
            };
            let has_mconv = conv_gs > 0 && l.mlp_conv_proj.is_some() && l.mlp_conv_base.is_some() && self.m_dyn_buf.is_some() && self.m_x_conv.is_some();
            let mlp_fmt = l
                .gate_up_proj
                .as_ref()
                .or(l.gate_proj.as_ref())
                .map(|g| g.fmt)
                .unwrap_or(LinearFormat::Bf16);
            let mlp_q8 = matches!(mlp_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let mconv_q8 = l.mlp_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let mlp_fuse = if ((has_mconv && mconv_q8) || (!has_mconv && mlp_q8)) && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, attn_delta, std::ptr::null(), l.post_attn_layernorm.ptr as *const f32,
                    x_norm_p, xq_p, h_i, tot_i, self.rms_eps, 0.0, mlp_fuse,
                );
            }
            let mlp_in_ptr = if has_mconv {
                let cp = l.mlp_conv_proj.as_ref().unwrap();
                let cb = l.mlp_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                let xc = self.m_x_conv.as_ref().unwrap();
                if mlp_fuse != 0 {
                    cp.matmul_prequant(s, xq_p, x_norm_p as *const f32, db.ptr as *mut f32, tot)?;
                } else {
                    cp.matmul(s, x_norm_p as *const f32, xq_p, db.ptr as *mut f32, tot)?;
                }
                let conv_q8_ok = mlp_q8 && (self.n_embd & 31) == 0 && unsafe {
                    ops::rad_dflash2_conv_q8(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xq_p, h_i, nm_i, conv_gs, 0, tot_i) == 0
                };
                if !conv_q8_ok {
                    unsafe {
                        ops::rad_dflash2_conv(s, x_norm_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, xc.ptr as *mut f32, h_i, nm_i, conv_gs, 0, tot_i);
                        if mlp_q8 {
                            ops::rad_quantize_q8_1(s, xc.ptr as *const f32, xq_p, h_i, tot_i);
                        }
                    }
                }
                xc.ptr as *const f32
            } else {
                if mlp_q8 && mlp_fuse == 0 {
                    unsafe {
                        ops::rad_quantize_q8_1(s, x_norm_p as *const f32, xq_p, h_i, tot_i);
                    }
                }
                x_norm_p as *const f32
            };
            if let Some(ref gu) = l.gate_up_proj {
                gu.matmul_prequant(s, xq_p, mlp_in_ptr, gu_p, tot)?;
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
            } else if let (Some(ref wg), Some(ref wu)) = (&l.gate_proj, &l.up_proj) {
                let max_gu_b = if cfg!(target_os = "macos") { 16 } else { 128 };
                let min_gu_b = if wg.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
                let mut gu_fused = false;
                if tot >= min_gu_b
                    && tot <= max_gu_b
                    && matches!(wg.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && wg.fmt == wu.fmt
                    && matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && wg.bias.is_none()
                    && wu.bias.is_none()
                {
                    let k_arg = if wg.fmt == LinearFormat::Q8_0 { -(wg.n_in as i32) } else { wg.n_in as i32 };
                    gu_fused = unsafe {
                        ops_ext::rad_llm_gu_act_q4_b4(
                            s,
                            wg.w.ptr as *const u8,
                            wu.w.ptr as *const u8,
                            xq_p,
                            act_p as *mut core::ffi::c_void,
                            rank_i,
                            k_arg,
                            tot_i,
                            0,
                        ) == 0
                    };
                }
                if gu_fused {
                    l.down_proj.matmul_prequant(s, act_p as *mut core::ffi::c_void, act_p as *const f32, proj_p, tot)?;
                } else {
                    let g_ptr = gu_p;
                    let u_ptr = unsafe { gu_p.add(tot * self.mlp_rank) };
                    wg.matmul_prequant(s, xq_p, mlp_in_ptr, g_ptr, tot)?;
                    wu.matmul_prequant(s, xq_p, mlp_in_ptr, u_ptr, tot)?;
                    let wq_mode = if matches!(l.down_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && (self.mlp_rank & 31) == 0 { 1 } else { 0 };
                    unsafe {
                        ops_ext::rad_llm_act_mul_q8(
                            s,
                            g_ptr as *const f32,
                            u_ptr as *const f32,
                            act_p,
                            xq_p,
                            rank_i,
                            tot_i,
                            0,
                            wq_mode,
                        );
                    }
                    if wq_mode != 0 {
                        l.down_proj.matmul_prequant(s, xq_p, act_p as *const f32, proj_p, tot)?;
                    } else {
                        l.down_proj.matmul(s, act_p as *const f32, xq_p, proj_p, tot)?;
                    }
                }
            }
            if has_mconv {
                let cb = l.mlp_conv_base.as_ref().unwrap();
                let db = self.m_dyn_buf.as_ref().unwrap();
                unsafe {
                    ops::rad_dflash2_conv_add(s, proj_p as *const f32, db.ptr as *const f32, cb.ptr as *const f32, x_p, h_i, nm_i, conv_gs, 1, tot_i);
                }
                pending_delta = false;
            } else {
                pending_delta = true;
            }
        }

        let use_multi_df2 = self.df2_selector.is_some() && n_mask >= 2;
        if use_multi_df2 {
            let (df2_sub_mode, df2_sub_n) = self.ensure_draft_vocab(target);
            let n_pred = n_u * (n_mask - 1);
            let h_dim = self.n_embd;
            let h_pred_p = self.m_df2_h_pred.as_ref().unwrap().ptr as *mut f32;
            let xq_pred_p = self.m_df2_xq_pred.as_ref().unwrap().ptr;
            let h_proj_p = self.m_df2_h_proj.as_ref().unwrap().ptr as *mut f32;
            let cand_ids_p = self.m_df2_cand_ids.as_ref().unwrap().ptr as *mut i32;
            let cand_vals_p = self.m_df2_cand_vals.as_ref().unwrap().ptr as *mut f32;
            let draft_toks_p = self.m_df2_draft_toks.as_ref().unwrap().ptr as *mut i32;
            let mut init_toks = vec![0i32; tot];
            for (u, &anchor) in anchor_toks.iter().enumerate() {
                init_toks[u * n_mask] = anchor;
            }
            let itb = unsafe { std::slice::from_raw_parts(init_toks.as_ptr() as *const u8, tot * 4) };
            Self::copy_small_h2d(self.m_df2_draft_toks.as_mut().unwrap(), itb, s)?;
            let mut fused_pred = false;
            if !cfg!(target_os = "macos") && h_dim <= 8192 && (h_dim & 31) == 0 {
                if pending_delta {
                    unsafe {
                        ops_ext::rad_llm_res_add_batch(s, x_p, proj_p as *const f32, h_i, tot_i);
                    }
                    pending_delta = false;
                }
                fused_pred = unsafe {
                    ops::rad_dflash2_rmsnorm_q8_pred_multi(
                        s,
                        x_p as *const f32,
                        self.adapter_norm.ptr as *const f32,
                        h_pred_p,
                        xq_pred_p,
                        h_i,
                        n_u as i32,
                        n_mask as i32,
                        self.rms_eps,
                    ) == 0
                };
            }
            if !fused_pred {
                let final_delta = if pending_delta { proj_p as *const f32 } else { std::ptr::null() };
                unsafe {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(
                        s, x_p, final_delta, std::ptr::null(), self.adapter_norm.ptr as *const f32,
                        hout_p, std::ptr::null_mut(), h_i, tot_i, self.rms_eps, 0.0, 0,
                    );
                    let row_bytes = h_dim * 4;
                    let pred_per_u = n_mask - 1;
                    for u in 0..n_u {
                        let src = hout_p.add((u * n_mask + 1) * h_dim) as *const core::ffi::c_void;
                        let dst = h_pred_p.add(u * pred_per_u * h_dim) as *mut core::ffi::c_void;
                        rad_hip::hipMemcpyAsync(dst, src, pred_per_u * row_bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
                    }
                }
            }
            let df2 = self.df2_selector.as_ref().unwrap();
            let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
            let screened = if fused_pred && matches!(df2.hidden_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                df2.hidden_proj.matmul_prequant(s, xq_pred_p, h_pred_p as *const f32, h_proj_p, n_pred)?;
                target.try_lm_head_screen_topk16_sub_prequant_on(
                    s,
                    h_pred_p as *const f32,
                    xq_pred_p as *const core::ffi::c_void,
                    n_pred,
                    df2_sub_mode,
                    df2_sub_n,
                    cand_ids_p,
                    cand_vals_p,
                )
            } else {
                df2.hidden_proj.matmul(s, h_pred_p as *const f32, xq_pred_p, h_proj_p, n_pred)?;
                target.try_lm_head_screen_topk16_sub_on(
                    s,
                    h_pred_p as *const f32,
                    xq_pred_p,
                    n_pred,
                    df2_sub_mode,
                    df2_sub_n,
                    cand_ids_p,
                    cand_vals_p,
                )
            };
            if screened {
                unsafe {
                    ops::rad_dflash2_select_path(
                        s,
                        cand_ids_p as *const i32,
                        cand_vals_p as *const f32,
                        h_proj_p as *const f32,
                        df2.pred_cb.ptr as *const u16,
                        df2.succ_cb.ptr as *const u16,
                        draft_toks_p,
                        std::ptr::null_mut(),
                        n_u as i32,
                        n_mask as i32,
                        df2.rank as i32,
                        eff_softcap,
                        0.0,
                    );
                    rad_hip::hipStreamSynchronize(s);
                }
                let mut host_toks = vec![0i32; tot];
                let hraw = unsafe { std::slice::from_raw_parts_mut(host_toks.as_mut_ptr() as *mut u8, tot * 4) };
                dev_copy_to_host(self.m_df2_draft_toks.as_ref().unwrap(), hraw)?;
                let mut chains = Vec::with_capacity(n_u);
                for (u, (&sq, &anchor)) in seqs.iter().zip(anchor_toks.iter()).enumerate() {
                    let avail = target.slot_max_ctx(sq).saturating_sub(target.seq_pos(sq) + 2).max(1);
                    let k = max_k.min(n_mask).min(avail).max(1);
                    let mut ch = Vec::with_capacity(k);
                    ch.push(anchor);
                    for j in 1..k {
                        ch.push(host_toks[u * n_mask + j]);
                    }
                    chains.push(ch);
                }
                return Ok(chains);
            }
            if fused_pred {
                unsafe {
                    ops_ext::rad_llm_post_res_rmsnorm_q8(
                        s, x_p, std::ptr::null(), std::ptr::null(), self.adapter_norm.ptr as *const f32,
                        hout_p, std::ptr::null_mut(), h_i, tot_i, self.rms_eps, 0.0, 0,
                    );
                }
            }
        } else {
            let final_delta = if pending_delta { proj_p as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(
                    s, x_p, final_delta, std::ptr::null(), self.adapter_norm.ptr as *const f32,
                    hout_p, std::ptr::null_mut(), h_i, tot_i, self.rms_eps, 0.0, 0,
                );
            }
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

        let (sub_mode, sub_n) = self.ensure_draft_vocab(target);
        let all_toks = if let Some(toks) = target.try_lm_head_screen_sample_rows_sub(hout_p as *const f32, tot, sub_mode, sub_n, None)? {
            toks
        } else if let Some(ref q4h) = self.q4_draft_head {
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
        let pos0 = target.pos;
        let avail = target.max_ctx.saturating_sub(pos0 + 1);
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
        self.inject_ring_accepted_dev(0, target, &path, pos0)?;
        if self.last_suffix_draft_len > 0 {
            let acc_d = path.len().saturating_sub(1);
            if acc_d >= 6 {
                self.copy_mode_active = true;
            }
            self.update_suffix_ramp(acc_d);
            self.suffix.observe_prompt_verdict(acc_d);
        }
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

    #[test]
    fn test_tap_ring_circular_order_invariance() {
        let w = 16usize;
        let total_toks = 23usize;
        let blk_len = 8usize;
        let n_head = 16usize;
        let n_head_kv = 2usize;
        let dh = 128usize;

        let mut q = vec![0.0f32; blk_len * n_head * dh];
        let mut k_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        let mut v_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        for i in 0..q.len() { q[i] = ((i as f32 * 0.05).sin()) * 0.35; }
        for i in 0..k_blk.len() {
            k_blk[i] = ((i as f32 * 0.09).cos()) * 0.35;
            v_blk[i] = ((i as f32 * 0.11).sin()) * 0.5;
        }
        let mut lin_k = vec![0u16; w * n_head_kv * dh];
        let mut lin_v = vec![0u16; w * n_head_kv * dh];
        let mut ring_k = vec![0u16; w * n_head_kv * dh];
        let mut ring_v = vec![0u16; w * n_head_kv * dh];
        let start = total_toks - w;
        for (li, p) in (start..total_toks).enumerate() {
            let ri = p % w;
            for kh in 0..n_head_kv {
                for d in 0..dh {
                    let kv = f32_to_f16_bits((((p * 17 + kh * 31 + d) as f32) * 0.07).sin() * 0.5);
                    let vv = f32_to_f16_bits((((p * 19 + kh * 29 + d) as f32) * 0.13).cos() * 0.6);
                    lin_k[(li * n_head_kv + kh) * dh + d] = kv;
                    lin_v[(li * n_head_kv + kh) * dh + d] = vv;
                    ring_k[(ri * n_head_kv + kh) * dh + d] = kv;
                    ring_v[(ri * n_head_kv + kh) * dh + d] = vv;
                }
            }
        }

        let d_q = upload_f32(&q).unwrap();
        let d_kb = upload_f32(&k_blk).unwrap();
        let d_vb = upload_f32(&v_blk).unwrap();
        let to_bytes = |v: &[u16]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
        let d_lk = upload_bytes(to_bytes(&lin_k)).unwrap();
        let d_lv = upload_bytes(to_bytes(&lin_v)).unwrap();
        let d_rk = upload_bytes(to_bytes(&ring_k)).unwrap();
        let d_rv = upload_bytes(to_bytes(&ring_v)).unwrap();
        let d_out_lin = dev_alloc(q.len() * 4).unwrap();
        let d_out_ring = dev_alloc(q.len() * 4).unwrap();

        unsafe {
            assert_eq!(
                ops_ext::rad_dstreamer_attn_f16(
                    std::ptr::null_mut(),
                    d_q.ptr as *const f32,
                    d_kb.ptr as *const f32,
                    d_vb.ptr as *const f32,
                    d_lk.ptr as *const u16,
                    d_lv.ptr as *const u16,
                    d_out_lin.ptr as *mut f32,
                    w as i32,
                    blk_len as i32,
                    n_head as i32,
                    n_head_kv as i32,
                    dh as i32,
                    w as i32,
                    0,
                ),
                0
            );
            assert_eq!(
                ops_ext::rad_dstreamer_attn_f16(
                    std::ptr::null_mut(),
                    d_q.ptr as *const f32,
                    d_kb.ptr as *const f32,
                    d_vb.ptr as *const f32,
                    d_rk.ptr as *const u16,
                    d_rv.ptr as *const u16,
                    d_out_ring.ptr as *mut f32,
                    w as i32,
                    blk_len as i32,
                    n_head as i32,
                    n_head_kv as i32,
                    dh as i32,
                    w as i32,
                    0,
                ),
                0
            );
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        let mut out_l = vec![0.0f32; q.len()];
        let mut out_r = vec![0.0f32; q.len()];
        let lr = unsafe { std::slice::from_raw_parts_mut(out_l.as_mut_ptr() as *mut u8, out_l.len() * 4) };
        let rr = unsafe { std::slice::from_raw_parts_mut(out_r.as_mut_ptr() as *mut u8, out_r.len() * 4) };
        dev_copy_to_host(&d_out_lin, lr).unwrap();
        dev_copy_to_host(&d_out_ring, rr).unwrap();
        for i in 0..out_l.len() {
            assert!((out_l[i] - out_r[i]).abs() < 1e-4, "ring invariance mismatch at {i}: {} vs {}", out_l[i], out_r[i]);
        }
    }

    #[test]
    fn test_dstreamer_causal_block_attention() {
        let kv_len = 12usize;
        let max_ctx = 16usize;
        let blk_len = 8usize;
        let n_head = 16usize;
        let n_head_kv = 2usize;
        let dh = 128usize;
        let group = n_head / n_head_kv;
        let scale = 1.0f32 / (dh as f32).sqrt();

        let mut q = vec![0.0f32; blk_len * n_head * dh];
        let mut k_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        let mut v_blk = vec![0.0f32; blk_len * n_head_kv * dh];
        let mut k_cache = vec![0u16; max_ctx * n_head_kv * dh];
        let mut v_cache = vec![0u16; max_ctx * n_head_kv * dh];
        for i in 0..q.len() { q[i] = ((i as f32 * 0.041).sin()) * 0.35; }
        for i in 0..k_blk.len() {
            k_blk[i] = ((i as f32 * 0.073).cos()) * 0.35;
            v_blk[i] = ((i as f32 * 0.089).sin()) * 0.5;
        }
        for i in 0..(kv_len * n_head_kv * dh) {
            k_cache[i] = f32_to_f16_bits(((i as f32 * 0.061).cos()) * 0.35);
            v_cache[i] = f32_to_f16_bits(((i as f32 * 0.053).sin()) * 0.5);
        }

        let d_q = upload_f32(&q).unwrap();
        let d_kb = upload_f32(&k_blk).unwrap();
        let d_vb = upload_f32(&v_blk).unwrap();
        let to_bytes = |v: &[u16]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
        let d_kc = upload_bytes(to_bytes(&k_cache)).unwrap();
        let d_vc = upload_bytes(to_bytes(&v_cache)).unwrap();
        let d_out = dev_alloc(q.len() * 4).unwrap();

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
                    -1,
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
                let mut scores = Vec::with_capacity(kv_len + t + 1);
                let mut vs: Vec<Vec<f32>> = Vec::with_capacity(kv_len + t + 1);
                for pos in 0..kv_len {
                    let base = (pos * n_head_kv + kh) * dh;
                    let mut dot = 0.0f32;
                    let mut vv = vec![0.0f32; dh];
                    for d in 0..dh {
                        dot += qh[d] * crate::pt_loader::f16_to_f32_scalar(k_cache[base + d]);
                        vv[d] = crate::pt_loader::f16_to_f32_scalar(v_cache[base + d]);
                    }
                    scores.push(dot * scale);
                    vs.push(vv);
                }
                for j in 0..=t {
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
                    assert!((got_v - exp_v).abs() < 2e-3, "causal blk t={t} h={h} d={d}: got {got_v} exp {exp_v}");
                }
            }
        }
    }

    #[test]
    fn ring_slot_preserves_sinks_and_bijects_tail() {
        for &w in &[32usize, 128, 512, 1024] {
            for pos in 0..w {
                assert_eq!(DStreamerDrafter::ring_slot_for_pos(pos, w), pos);
            }
            for pos in w..w + 20_000 {
                let s = DStreamerDrafter::ring_slot_for_pos(pos, w);
                assert!(s >= DStreamerDrafter::RING_SINK_N && s < w, "pos={pos} w={w} s={s}");
            }
            let tail_n = w - DStreamerDrafter::RING_SINK_N;
            let tail_start = 12_345usize;
            let mut seen = vec![false; w];
            for pos in 0..DStreamerDrafter::RING_SINK_N {
                seen[DStreamerDrafter::ring_slot_for_pos(pos, w)] = true;
            }
            for pos in tail_start..tail_start + tail_n {
                seen[DStreamerDrafter::ring_slot_for_pos(pos, w)] = true;
            }
            assert!(seen.iter().all(|&b| b), "ring not fully covered for w={w}");
        }
    }
}
