use anyhow::Result;
use rad_hip::{DevBuf, HipStream};
use std::collections::HashMap;
use std::path::Path;
use crate::arch::ops_ext;
use crate::arch::standard::StandardLlm;
use crate::ops;
use crate::suffix_spec::{AdaptiveSuffixStats, SuffixCorpus, SuffixIndex};
use crate::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};

#[path = "ubtree_multi.rs"]
mod ubtree_multi;

#[derive(Clone)]
pub struct UbtPrefixSnap {
    pub ctx_len: usize,
    pub kv_in_place: bool,
    pub kv_layers: Vec<(Vec<u8>, Vec<u8>)>,
}

pub struct UBTreeProposal {
    pub tokens: Vec<i32>,
    pub parents: Vec<i32>,
    pub depths: Vec<i32>,
    pub anc: Vec<u64>,
}

struct UBTreeLayer {
    input_norm: DevBuf,
    post_attn_norm: DevBuf,
    q_norm: Option<DevBuf>,
    k_norm: Option<DevBuf>,
    attn_conv_base: Option<DevBuf>,
    attn_conv_proj: Option<GpuLinear>,
    mlp_conv_base: Option<DevBuf>,
    mlp_conv_proj: Option<GpuLinear>,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    w_gate: GpuLinear,
    w_up: GpuLinear,
    w_down: GpuLinear,
    k_cache: DevBuf,
    v_cache: DevBuf,
}

struct DFlash2CodebookSelector {
    hidden_proj: GpuLinear,
    pred_cb: DevBuf,
    succ_cb: DevBuf,
    h_proj: DevBuf,
    d_cand_ids: DevBuf,
    d_cand_vals: DevBuf,
    d_draft_toks: DevBuf,
    d_tree_parent: DevBuf,
    d_tree_depth: DevBuf,
    d_tree_anc32: DevBuf,
    d_best_b: DevBuf,
    softcap: f32,
    evict_alpha: f32,
    tree_b: usize,
}

struct UBTreeSelector {
    sel_hidden_proj: GpuLinear,
    pred_in: GpuLinear,
    pred_out: GpuLinear,
    succ_in: GpuLinear,
    succ_out: GpuLinear,
    alpha_scales: Vec<f32>,
    lam_scales: Vec<f32>,
    h_gate: DevBuf,
    uniq_toks_dev: DevBuf,
    uniq_emb: DevBuf,
    fac_mid: DevBuf,
    fac_mid2: DevBuf,
    pred_f_dev: DevBuf,
    succ_f_dev: DevBuf,
}

struct UbtSeqSlot {
    ctx_len: usize,
    max_ctx: usize,
    kv: Vec<(DevBuf, DevBuf)>,
}

struct GammaDownshift {
    tier: u8,
    frames: u32,
    low_streak: u32,
    ema: f32,
    has_ema: bool,
    last_drafted: usize,
    enabled: bool,
}

impl GammaDownshift {
    fn new() -> Self {
        let enabled = std::env::var("RAD_DFLASH2_ADAPTIVE_GAMMA")
            .ok()
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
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

pub struct UBTreeDrafter {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub dh: usize,
    pub n_ff: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub target_layer_ids: Vec<usize>,
    pub is_pure_dflash: bool,
    pub is_causal: bool,
    pub conv_group_size: usize,
    pub rank: usize,
    pub candidate_k: usize,
    pub supertree_width: usize,
    pub default_tree_nodes: usize,
    pub depth_bonus: f32,
    pub rope_theta: f32,
    pub eps: f32,
    pub max_ctx: usize,
    pub ctx_len: usize,
    inj_chunk: usize,
    swa_windows: Vec<i32>,
    d_causal_anc: DevBuf,
    fc: GpuLinear,
    hidden_norm: DevBuf,
    output_norm: DevBuf,
    selector: Option<UBTreeSelector>,
    df2_selector: Option<DFlash2CodebookSelector>,
    layers: Vec<UBTreeLayer>,
    d_toks: DevBuf,
    d_pos: DevBuf,
    d_kv_pos: DevBuf,
    d_inj_pos: DevBuf,
    d_inj_kv_pos: DevBuf,
    inj_feats: DevBuf,
    inj_proj: DevBuf,
    inj_norm: DevBuf,
    inj_k: DevBuf,
    inj_v: DevBuf,
    inj_q_dummy: DevBuf,
    x: DevBuf,
    x_norm: DevBuf,
    x_conv: DevBuf,
    dyn_buf: DevBuf,
    q_buf: DevBuf,
    k_buf: DevBuf,
    v_buf: DevBuf,
    attn_out: DevBuf,
    proj_out: DevBuf,
    gate_buf: DevBuf,
    up_buf: DevBuf,
    act_buf: DevBuf,
    xq_buf: DevBuf,
    h_out: DevBuf,
    suffix: SuffixIndex,
    stream: HipStream,
    draft_graph: Option<(usize, rad_hip::CapturedGraph)>,
    draft_graph_warmed: bool,
    draft_graph_failed: bool,
    inj_graphs: [Option<rad_hip::CapturedGraph>; 8],
    inj_graph_warmed: [bool; 8],
    inj_graph_failed: [bool; 8],
    extra_slots: Vec<UbtSeqSlot>,
    extra_max_ctx: usize,
    multi_cap_users: usize,
    h_pred_multi: Option<DevBuf>,
    d_multi_ptrs: DevBuf,
    d_multi_ptrs_seqs: Vec<usize>,
    multi_draft_graphs: Vec<(Vec<usize>, usize, usize, rad_hip::CapturedGraph)>,
    multi_draft_warmed: Vec<(Vec<usize>, usize, usize)>,
    multi_draft_failed: Vec<(Vec<usize>, usize, usize)>,
    d_pk_meta: DevBuf,
    multi_packed_graphs: Vec<(usize, usize, usize, rad_hip::CapturedGraph)>,
    multi_packed_warmed: Vec<(usize, usize, usize)>,
    multi_packed_failed: Vec<(usize, usize, usize)>,
    d_inj_meta: DevBuf,
    h_pin_meta: Option<rad_hip::PinnedBuf>,
    multi_inj_graphs: Vec<(usize, usize, rad_hip::CapturedGraph)>,
    multi_inj_warmed: Vec<(usize, usize)>,
    multi_inj_failed: Vec<(usize, usize)>,
    draft_vocab: Option<crate::mtp_policy::MtpDraftVocab>,
    draft_vocab_init: bool,
    gamma_ds: GammaDownshift,
}

unsafe impl Send for UBTreeDrafter {}

fn load_bf16_dev(src: &WeightSource, name: &str) -> Result<DevBuf> {
    if let WeightSource::Gguf(g, _, _) = src {
        if let Some(t) = g.tensors.get(name) {
            if t.ggml_type == 30 {
                if let Some(bytes) = g.tensor_bytes(name) {
                    return crate::weights::upload_bytes(bytes);
                }
            }
        }
    }
    let lin = src.load_linear_gpu(name, None, LinearFormat::Bf16)?;
    if lin.fmt == LinearFormat::Bf16 {
        return Ok(lin.into_weights());
    }
    let vals = src.load_f32(name)?;
    let bf: Vec<u16> = vals.iter().map(|&v| crate::weights::dequant::f32_to_bf16(v)).collect();
    let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
    crate::weights::upload_bytes(raw)
}

impl UBTreeDrafter {
    pub fn load(path: &Path, max_ctx: usize, prefer_q4: bool) -> Result<Self> {
        let src = WeightSource::open(path)?;
        let is_gguf = src.is_gguf();
        let (
            n_layers,
            n_embd,
            n_head,
            n_head_kv,
            dh,
            n_ff,
            vocab_size,
            block_size,
            mask_token_id,
            target_layer_ids,
            rank,
            candidate_k,
            supertree_width,
            default_tree_nodes,
            depth_bonus,
            fac_hidden,
            is_causal,
            conv_group_size,
            final_softcap,
            rope_theta,
            eps,
            swa_windows,
        ) = if let WeightSource::Gguf(ref g, _, _) = src {
            let p = g.kv_str("general.architecture").unwrap_or("dflash");
            let n_layers = g.kv_u64(&format!("{p}.block_count")).unwrap_or(5) as usize;
            let n_embd = g.kv_u64(&format!("{p}.embedding_length")).unwrap_or(6656) as usize;
            let n_head = g.kv_u64(&format!("{p}.attention.head_count")).unwrap_or(32) as usize;
            let n_head_kv = g.kv_u64(&format!("{p}.attention.head_count_kv")).unwrap_or(8) as usize;
            let dh = g.kv_u64(&format!("{p}.attention.key_length")).map(|v| v as usize).unwrap_or(n_embd / n_head.max(1));
            let n_ff = g.kv_u64(&format!("{p}.feed_forward_length")).unwrap_or(n_embd as u64 * 3) as usize;
            let vocab_size = g
                .tensors
                .get("selector_predecessor.weight")
                .map(|t| t.dims[1] as usize)
                .or_else(|| g.kv_u64(&format!("{p}.vocab_size")).map(|v| v as usize))
                .unwrap_or(202048);
            let block_size = g.kv_u64(&format!("{p}.block_size")).unwrap_or(16) as usize;
            let mask_token_id = g
                .kv_u64("tokenizer.ggml.mask_token_id")
                .or_else(|| g.kv_u64(&format!("{p}.mask_token_id")))
                .unwrap_or(201818) as i32;
            let target_layer_ids: Vec<usize> = g
                .kv_u32_arr(&format!("{p}.target_layers"))
                .map(|a| a.into_iter().map(|v| (v as usize).saturating_sub(1)).collect())
                .unwrap_or_else(|| vec![1, 13, 25, 37, 49]);
            let rank = g.kv_u64(&format!("{p}.selector_rank")).unwrap_or(256) as usize;
            let candidate_k = (g.kv_u64(&format!("{p}.selector_top_k")).unwrap_or(16) as usize).min(64);
            let is_causal = g.kv_bool(&format!("{p}.attention.causal")).unwrap_or(false);
            let conv_group_size = g.kv_u64(&format!("{p}.conv_group_size")).unwrap_or(16) as usize;
            let final_softcap = g.kv_f32(&format!("{p}.final_logit_softcapping")).unwrap_or(0.0);
            let rope_theta = g.kv_f32(&format!("{p}.rope.freq_base")).unwrap_or(500_000.0);
            let eps = g.kv_f32(&format!("{p}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-5);
            let sw_val = g.kv_u64(&format!("{p}.attention.sliding_window")).unwrap_or(0) as i32;
            let mut swa_windows = vec![0i32; n_layers];
            if sw_val > 0 {
                if let Some(pat) = g.kv_bool_arr(&format!("{p}.attention.sliding_window_pattern")) {
                    for (i, &v) in pat.iter().enumerate().take(n_layers) {
                        if v {
                            swa_windows[i] = sw_val;
                        }
                    }
                } else {
                    swa_windows.fill(sw_val);
                }
            }
            (
                n_layers,
                n_embd,
                n_head,
                n_head_kv,
                dh,
                n_ff,
                vocab_size,
                block_size,
                mask_token_id,
                target_layer_ids,
                rank,
                candidate_k,
                12usize,
                block_size,
                0.0f32,
                512usize,
                is_causal,
                conv_group_size,
                final_softcap,
                rope_theta,
                eps,
                swa_windows,
            )
        } else {
            let cfg_path = if path.is_dir() {
                path.join("config.json")
            } else {
                path.parent().unwrap_or_else(|| Path::new(".")).join("config.json")
            };
            let cfg_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
            let df = &cfg_val["dflash_config"];
            let ubt = if cfg_val.get("ubtree_config").is_some() {
                &cfg_val["ubtree_config"]
            } else {
                &df["bigram_selector"]
            };
            let n_layers = cfg_val["num_hidden_layers"].as_u64().unwrap_or(5) as usize;
            let n_embd = cfg_val["hidden_size"].as_u64().unwrap_or(5120) as usize;
            let n_head = cfg_val["num_attention_heads"].as_u64().unwrap_or(24) as usize;
            let n_head_kv = cfg_val["num_key_value_heads"].as_u64().unwrap_or(4) as usize;
            let dh = cfg_val["head_dim"].as_u64().unwrap_or((n_embd / n_head) as u64) as usize;
            let n_ff = cfg_val["intermediate_size"].as_u64().unwrap_or(17408) as usize;
            let vocab_size = cfg_val["vocab_size"].as_u64().unwrap_or(248320) as usize;
            let block_size = df["block_size"]
                .as_u64()
                .or_else(|| cfg_val["block_size"].as_u64())
                .unwrap_or(16) as usize;
            let mask_token_id = df["mask_token_id"]
                .as_i64()
                .or_else(|| cfg_val["mask_token_id"].as_i64())
                .unwrap_or(248319) as i32;
            let target_layer_ids: Vec<usize> = df["target_layer_ids"]
                .as_array()
                .or_else(|| cfg_val["target_layer_ids"].as_array())
                .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
                .unwrap_or_else(|| vec![5, 19, 33, 47, 61]);
            let rank = df["selector_rank"]
                .as_u64()
                .or_else(|| ubt["rank"].as_u64())
                .unwrap_or(256) as usize;
            let candidate_k = (df["selector_top_k"]
                .as_u64()
                .or_else(|| ubt["candidate_k"].as_u64())
                .unwrap_or(64) as usize)
                .min(64);
            let supertree_width = ubt["tree_supertree_width"].as_u64().unwrap_or(12) as usize;
            let default_tree_nodes = (ubt["tree_budget"].as_u64().unwrap_or(31) as usize + 1).min(32);
            let depth_bonus = ubt["tree_depth_bonus"].as_f64().unwrap_or(0.0) as f32;
            let fac_hidden = ubt["factorizer_hidden_width"].as_u64().unwrap_or(512) as usize;
            let is_causal = cfg_val["is_causal"].as_bool().unwrap_or(false);
            let conv_group_size = df["conv_group_size"].as_u64().unwrap_or(16) as usize;
            let final_softcap = df["final_logit_softcapping"].as_f64().unwrap_or(0.0) as f32;
            let rope_theta = cfg_val["rope_theta"]
                .as_f64()
                .or_else(|| cfg_val["rope_parameters"]["rope_theta"].as_f64())
                .unwrap_or(10_000_000.0) as f32;
            let eps = cfg_val["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
            let sw_val = cfg_val["sliding_window"].as_u64().unwrap_or(0) as i32;
            let mut swa_windows = vec![0i32; n_layers];
            if sw_val > 0 {
                if let Some(lt) = cfg_val["layer_types"].as_array() {
                    for (i, entry) in lt.iter().enumerate().take(n_layers) {
                        if entry.as_str().map(|s| s.contains("sliding")).unwrap_or(false) {
                            swa_windows[i] = sw_val;
                        }
                    }
                }
            }
            (
                n_layers,
                n_embd,
                n_head,
                n_head_kv,
                dh,
                n_ff,
                vocab_size,
                block_size,
                mask_token_id,
                target_layer_ids,
                rank,
                candidate_k,
                supertree_width,
                default_tree_nodes,
                depth_bonus,
                fac_hidden,
                is_causal,
                conv_group_size,
                final_softcap,
                rope_theta,
                eps,
                swa_windows,
            )
        };

        let lin_fmt = match std::env::var("RAD_UBTREE_FMT").ok().as_deref() {
            Some("bf16") => LinearFormat::Bf16,
            Some("f32") => LinearFormat::F32,
            Some("q8") => LinearFormat::Q8_0,
            Some("q4") => LinearFormat::Q4_0,
            _ => if prefer_q4 { LinearFormat::Q4_0 } else { LinearFormat::Q8_0 },
        };
        let fc_fmt = match std::env::var("RAD_UBTREE_FC_FMT").ok().as_deref() {
            Some("bf16") => LinearFormat::Bf16,
            Some("f32") => LinearFormat::F32,
            Some("q8") => LinearFormat::Q8_0,
            Some("q4") => LinearFormat::Q4_0,
            _ => LinearFormat::Q8_0,
        };
        let fc = src.load_linear_gpu("fc.weight", None, fc_fmt)?;
        let hidden_norm = src.load_f32_dev_first(&["enc.output_norm.weight", "hidden_norm.weight"])?;
        let output_norm = src.load_f32_dev_first(&["output_norm.weight", "norm.weight"])?;

        let has_selector = src.has_tensor("ubtree_selector.hidden_projection.weight")
            || src.has_tensor("bigram_selector.hidden_projection.weight");
        let has_df2_selector = !has_selector
            && (src.has_tensor("candidate_selector.hidden_projection.weight")
                || src.has_tensor("selector_hidden.weight"));
        let is_pure_dflash = !has_selector && !has_df2_selector;
        let df2_tree_b = std::env::var("RAD_TREE_B")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let default_tree_nodes = if has_df2_selector {
            if df2_tree_b > 0 { df2_tree_b.clamp(block_size, 32) } else { block_size }
        } else if is_pure_dflash {
            block_size
        } else {
            default_tree_nodes
        };
        let max_uniq = if has_selector { (block_size * candidate_k + 4).max(1024) } else { 0 };
        let df2_selector = if has_df2_selector {
            let (sh_n, sp_n, ss_n) = if src.has_tensor("selector_hidden.weight") {
                ("selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight")
            } else {
                (
                    "candidate_selector.hidden_projection.weight",
                    "candidate_selector.predecessor_codebook",
                    "candidate_selector.successor_codebook",
                )
            };
            let hidden_proj = src.load_linear_gpu(sh_n, None, LinearFormat::Q8_0)?;
            let pred_cb = load_bf16_dev(&src, sp_n)?;
            let succ_cb = load_bf16_dev(&src, ss_n)?;
            let evict_alpha = std::env::var("RAD_EVICT_ALPHA")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or_else(|| if block_size == 8 { 1.20f32 } else { 0.0f32 });
            Some(DFlash2CodebookSelector {
                hidden_proj,
                pred_cb,
                succ_cb,
                h_proj: dev_alloc(block_size * rank * 4)?,
                d_cand_ids: dev_alloc(block_size * 16 * 4)?,
                d_cand_vals: dev_alloc(block_size * 16 * 4)?,
                d_draft_toks: dev_alloc(64 * 4)?,
                d_tree_parent: dev_alloc(64 * 4)?,
                d_tree_depth: dev_alloc(64 * 4)?,
                d_tree_anc32: dev_alloc(64 * 4)?,
                d_best_b: dev_alloc(16)?,
                softcap: final_softcap,
                evict_alpha,
                tree_b: df2_tree_b,
            })
        } else {
            None
        };
        let selector = if has_selector {
            let sel_pref = if src.has_tensor("ubtree_selector.hidden_projection.weight") {
                "ubtree_selector"
            } else {
                "bigram_selector"
            };
            let sel_hidden_proj = src.load_linear_gpu(&format!("{sel_pref}.hidden_projection.weight"), None, LinearFormat::F32)?;
            let pred_in = src.load_linear_gpu(&format!("{sel_pref}.tied_token_factorizer.predecessor_mlp.input_projection.weight"), None, LinearFormat::F32)?;
            let pred_out = src.load_linear_gpu(&format!("{sel_pref}.tied_token_factorizer.predecessor_mlp.output_projection.weight"), None, LinearFormat::F32)?;
            let succ_in = src.load_linear_gpu(&format!("{sel_pref}.tied_token_factorizer.successor_mlp.input_projection.weight"), None, LinearFormat::F32)?;
            let succ_out = src.load_linear_gpu(&format!("{sel_pref}.tied_token_factorizer.successor_mlp.output_projection.weight"), None, LinearFormat::F32)?;
            let unary_ls = src.load_f32(&format!("{sel_pref}.depth_conditioner.unary_log_scale"))?;
            let corr_ls = src.load_f32(&format!("{sel_pref}.depth_conditioner.correction_log_scale"))?;
            let alpha_scales: Vec<f32> = unary_ls.into_iter().map(|v| v.exp()).collect();
            let lam_scales: Vec<f32> = corr_ls.into_iter().map(|v| v.exp()).collect();
            Some(UBTreeSelector {
                sel_hidden_proj,
                pred_in,
                pred_out,
                succ_in,
                succ_out,
                alpha_scales,
                lam_scales,
                h_gate: dev_alloc(block_size * rank * 4)?,
                uniq_toks_dev: dev_alloc(max_uniq * 4)?,
                uniq_emb: dev_alloc(max_uniq * n_embd * 4)?,
                fac_mid: dev_alloc(max_uniq * fac_hidden * 4)?,
                fac_mid2: dev_alloc(max_uniq * fac_hidden * 4)?,
                pred_f_dev: dev_alloc(max_uniq * rank * 4)?,
                succ_f_dev: dev_alloc(max_uniq * rank * 4)?,
            })
        } else {
            None
        };

        let env_cap = std::env::var("RAD_DFLASH_MAX_CTX").ok().and_then(|s| s.parse::<usize>().ok());
        let per_tok_bytes = (n_layers * n_head_kv * dh * 4).max(1);
        let mut kv_budget = 2684354560usize;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        if unsafe { rad_hip::hipMemGetInfo(&mut free_b, &mut total_b) } == rad_hip::HIP_SUCCESS {
            if total_b <= (18usize << 30) || free_b < 3 * 1024 * 1024 * 1024 {
                kv_budget = free_b.saturating_sub(576 * 1024 * 1024);
            } else if total_b <= (40usize << 30) || free_b < 8 * 1024 * 1024 * 1024 {
                kv_budget = 672 * 1024 * 1024;
            }
        }
        let min_cap = if kv_budget < 128 * 1024 * 1024 { 2048 } else { 8192 };
        let auto_cap = (kv_budget / per_tok_bytes).max(min_cap);
        let eff_ctx = match env_cap {
            Some(c) if c > 0 => max_ctx.min(c),
            _ => max_ctx.min(auto_cap),
        };
        let kv_cap = eff_ctx + block_size + 64;
        let kv_bytes = kv_cap * n_head_kv * dh * 2;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mut k_cache = dev_alloc(kv_bytes)?;
            let mut v_cache = dev_alloc(kv_bytes)?;
            let _ = k_cache.zero();
            let _ = v_cache.zero();
            if is_gguf {
                let p = format!("blk.{i}");
                let q_norm = src.load_f32_dev(&format!("{p}.attn_q_norm.weight")).ok();
                let k_norm = src.load_f32_dev(&format!("{p}.attn_k_norm.weight")).ok();
                let attn_conv_base = src.load_f32_dev(&format!("{p}.attn_conv_base")).ok();
                let attn_conv_proj = if src.has_tensor(&format!("{p}.attn_conv_proj.weight")) {
                    Some(src.load_linear_gpu(&format!("{p}.attn_conv_proj.weight"), None, LinearFormat::Q8_0)?)
                } else {
                    None
                };
                let mlp_conv_base = src.load_f32_dev(&format!("{p}.ffn_conv_base")).ok();
                let mlp_conv_proj = if src.has_tensor(&format!("{p}.ffn_conv_proj.weight")) {
                    Some(src.load_linear_gpu(&format!("{p}.ffn_conv_proj.weight"), None, LinearFormat::Q8_0)?)
                } else {
                    None
                };
                layers.push(UBTreeLayer {
                    input_norm: src.load_f32_dev(&format!("{p}.attn_norm.weight"))?,
                    post_attn_norm: src.load_f32_dev(&format!("{p}.ffn_norm.weight"))?,
                    q_norm,
                    k_norm,
                    attn_conv_base,
                    attn_conv_proj,
                    mlp_conv_base,
                    mlp_conv_proj,
                    wq: src.load_linear_gpu(&format!("{p}.attn_q.weight"), None, lin_fmt)?,
                    wk: src.load_linear_gpu(&format!("{p}.attn_k.weight"), None, lin_fmt)?,
                    wv: src.load_linear_gpu(&format!("{p}.attn_v.weight"), None, lin_fmt)?,
                    wo: src.load_linear_gpu(&format!("{p}.attn_output.weight"), None, lin_fmt)?,
                    w_gate: src.load_linear_gpu(&format!("{p}.ffn_gate.weight"), None, lin_fmt)?,
                    w_up: src.load_linear_gpu(&format!("{p}.ffn_up.weight"), None, lin_fmt)?,
                    w_down: src.load_linear_gpu(&format!("{p}.ffn_down.weight"), None, lin_fmt)?,
                    k_cache,
                    v_cache,
                });
            } else {
                let p = format!("layers.{i}");
                let q_norm = src.load_f32_dev(&format!("{p}.self_attn.q_norm.weight")).ok();
                let k_norm = src.load_f32_dev(&format!("{p}.self_attn.k_norm.weight")).ok();
                let attn_conv_base = src.load_f32_dev(&format!("{p}.attention_conv.base_kernel")).ok();
                let attn_conv_proj = if src.has_tensor(&format!("{p}.attention_conv.kernel_projection.weight")) {
                    Some(src.load_linear_gpu(&format!("{p}.attention_conv.kernel_projection.weight"), None, LinearFormat::Q8_0)?)
                } else {
                    None
                };
                let mlp_conv_base = src.load_f32_dev(&format!("{p}.mlp_conv.base_kernel")).ok();
                let mlp_conv_proj = if src.has_tensor(&format!("{p}.mlp_conv.kernel_projection.weight")) {
                    Some(src.load_linear_gpu(&format!("{p}.mlp_conv.kernel_projection.weight"), None, LinearFormat::Q8_0)?)
                } else {
                    None
                };
                layers.push(UBTreeLayer {
                    input_norm: src.load_f32_dev(&format!("{p}.input_layernorm.weight"))?,
                    post_attn_norm: src.load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))?,
                    q_norm,
                    k_norm,
                    attn_conv_base,
                    attn_conv_proj,
                    mlp_conv_base,
                    mlp_conv_proj,
                    wq: src.load_linear_gpu(&format!("{p}.self_attn.q_proj.weight"), None, lin_fmt)?,
                    wk: src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), None, lin_fmt)?,
                    wv: src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), None, lin_fmt)?,
                    wo: src.load_linear_gpu(&format!("{p}.self_attn.o_proj.weight"), None, lin_fmt)?,
                    w_gate: src.load_linear_gpu(&format!("{p}.mlp.gate_proj.weight"), None, lin_fmt)?,
                    w_up: src.load_linear_gpu(&format!("{p}.mlp.up_proj.weight"), None, lin_fmt)?,
                    w_down: src.load_linear_gpu(&format!("{p}.mlp.down_proj.weight"), None, lin_fmt)?,
                    k_cache,
                    v_cache,
                });
            }
        }

        let inj_chunk = if total_b > (24usize << 30) { 1024usize } else { 256usize };
        let n_cap = target_layer_ids.len().max(1);
        let q_dim = n_head * dh;
        let kv_dim = n_head_kv * dh;
        let max_k = (n_cap * n_embd).max(n_ff).max(q_dim);
        let dyn_dim = 4 * (n_embd / conv_group_size.max(1)).max(1);
        let causal_anc: Vec<u64> = (0..block_size).map(|i| (1u64 << (i + 1)) - 1).collect();
        let mut d_causal_anc = dev_alloc(block_size * 8)?;
        let anc_raw = unsafe { std::slice::from_raw_parts(causal_anc.as_ptr() as *const u8, causal_anc.len() * 8) };
        dev_copy_from(&mut d_causal_anc, anc_raw, None)?;

        extern "C" {
            fn hipStreamCreate(s: *mut HipStream) -> i32;
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe { hipStreamCreate(&mut stream) };

        Ok(Self {
            n_layers,
            n_embd,
            n_head,
            n_head_kv,
            dh,
            n_ff,
            vocab_size,
            block_size,
            mask_token_id,
            target_layer_ids,
            is_pure_dflash,
            is_causal,
            conv_group_size,
            rank,
            candidate_k,
            supertree_width,
            default_tree_nodes,
            depth_bonus,
            rope_theta,
            eps,
            max_ctx: kv_cap,
            ctx_len: 0,
            inj_chunk,
            swa_windows,
            d_causal_anc,
            fc,
            hidden_norm,
            output_norm,
            selector,
            df2_selector,
            layers,
            d_toks: dev_alloc(inj_chunk * 4)?,
            d_pos: dev_alloc(inj_chunk * 4)?,
            d_kv_pos: dev_alloc(inj_chunk * 4)?,
            d_inj_pos: dev_alloc(inj_chunk * 4)?,
            d_inj_kv_pos: dev_alloc(inj_chunk * 4)?,
            inj_feats: dev_alloc(inj_chunk * n_cap * n_embd * 4)?,
            inj_proj: dev_alloc(inj_chunk * n_embd * 4)?,
            inj_norm: dev_alloc(inj_chunk * n_embd * 4)?,
            inj_k: dev_alloc(inj_chunk * kv_dim * 4)?,
            inj_v: dev_alloc(inj_chunk * kv_dim * 4)?,
            inj_q_dummy: dev_alloc(inj_chunk * q_dim * 4)?,
            x: dev_alloc(block_size * n_embd * 4)?,
            x_norm: dev_alloc(block_size * n_embd * 4)?,
            x_conv: dev_alloc(block_size * n_embd * 4)?,
            dyn_buf: dev_alloc(block_size * dyn_dim * 4)?,
            q_buf: dev_alloc(block_size * q_dim * 4)?,
            k_buf: dev_alloc(block_size * kv_dim * 4)?,
            v_buf: dev_alloc(block_size * kv_dim * 4)?,
            attn_out: dev_alloc(block_size * q_dim * 4)?,
            proj_out: dev_alloc(block_size * n_embd * 4)?,
            gate_buf: dev_alloc(block_size * n_ff * 4)?,
            up_buf: dev_alloc(block_size * n_ff * 4)?,
            act_buf: dev_alloc(block_size * n_ff * 4)?,
            xq_buf: dev_alloc(inj_chunk.max(max_uniq) * ((max_k + 31) / 32) * 40)?,
            h_out: dev_alloc(block_size * n_embd * 4)?,
            suffix: SuffixIndex::new(),
            stream,
            draft_graph: None,
            draft_graph_warmed: false,
            draft_graph_failed: false,
            inj_graphs: std::array::from_fn(|_| None),
            inj_graph_warmed: [false; 8],
            inj_graph_failed: [false; 8],
            extra_slots: Vec::new(),
            extra_max_ctx: 0,
            multi_cap_users: 1,
            h_pred_multi: None,
            d_multi_ptrs: dev_alloc((n_layers * 32).max(32) * 8)?,
            d_multi_ptrs_seqs: Vec::new(),
            multi_draft_graphs: Vec::new(),
            multi_draft_warmed: Vec::new(),
            multi_draft_failed: Vec::new(),
            d_pk_meta: dev_alloc(1024 * 4)?,
            multi_packed_graphs: Vec::new(),
            multi_packed_warmed: Vec::new(),
            multi_packed_failed: Vec::new(),
            d_inj_meta: dev_alloc(160 * 4)?,
            h_pin_meta: rad_hip::PinnedBuf::new(1024 * 4).ok(),
            multi_inj_graphs: Vec::new(),
            multi_inj_warmed: Vec::new(),
            multi_inj_failed: Vec::new(),
            draft_vocab: None,
            draft_vocab_init: false,
            gamma_ds: GammaDownshift::new(),
        })
    }

    pub fn share_stream(&mut self, s: HipStream) {
        if !s.is_null() && self.stream != s {
            self.draft_graph = None;
            self.draft_graph_warmed = false;
            self.draft_graph_failed = false;
            for g in self.inj_graphs.iter_mut() { *g = None; }
            self.inj_graph_warmed = [false; 8];
            self.inj_graph_failed = [false; 8];
            self.multi_draft_graphs.clear();
            self.multi_draft_warmed.clear();
            self.multi_draft_failed.clear();
            self.stream = s;
        }
    }

    pub fn enable_multi(&mut self, want_seqs: usize) -> Result<usize> {
        if want_seqs <= 1 || self.df2_selector.is_none() {
            return Ok(1);
        }
        if self.multi_cap_users > 1 {
            return Ok(self.multi_cap_users);
        }
        let mut cap = want_seqs.min(256);
        let full_slot_ctx = self.max_ctx.min(32768 + self.block_size + 64);
        let mut long_slots = 0usize;
        let mut slot_ctx = full_slot_ctx;
        let per_tok_bytes = self.n_layers * self.n_head_kv * self.dh * 2 * 2;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        if unsafe { rad_hip::hipMemGetInfo(&mut free_b, &mut total_b) } == rad_hip::HIP_SUCCESS && free_b > 0 {
            let mut avail_b = free_b;
            let mut reserve_b: usize = 384 * 1024 * 1024;
            if total_b >= 60 * 1024 * 1024 * 1024 {
                if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
                    for line in mi.lines() {
                        if let Some(rest) = line.strip_prefix("MemAvailable:") {
                            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok()) {
                                avail_b = avail_b.max(kb.saturating_mul(1024));
                            }
                            break;
                        }
                    }
                }
                reserve_b = if cfg!(target_os = "macos") { 8 * 1024 * 1024 * 1024 } else { 12 * 1024 * 1024 * 1024 };
            }
            let budget = avail_b.saturating_sub(reserve_b);
            if cap >= 2 && per_tok_bytes > 0 {
                let min_short = if total_b < 20 * 1024 * 1024 * 1024 {
                    1024 + self.block_size + 64
                } else {
                    2048 + self.block_size + 64
                };
                if cap > 16 {
                    let want_long = 7usize.min(cap - 1);
                    let long_bytes = want_long * full_slot_ctx * per_tok_bytes;
                    let rem_extra = (cap - 1).saturating_sub(want_long);
                    if budget > long_bytes + rem_extra * min_short * per_tok_bytes {
                        long_slots = want_long;
                        let rem_budget = budget - long_bytes;
                        let max_ctx_rem = rem_budget / (rem_extra * per_tok_bytes).max(1);
                        if max_ctx_rem < full_slot_ctx {
                            slot_ctx = (max_ctx_rem & !255usize).max(min_short);
                        }
                    } else {
                        let max_ctx_for_cap = budget / ((cap - 1) * per_tok_bytes).max(1);
                        if max_ctx_for_cap < slot_ctx && max_ctx_for_cap >= min_short {
                            slot_ctx = (max_ctx_for_cap & !255usize).max(min_short);
                        }
                    }
                } else {
                    let max_ctx_for_cap = budget / ((cap - 1) * per_tok_bytes).max(1);
                    if max_ctx_for_cap < slot_ctx && max_ctx_for_cap >= min_short {
                        slot_ctx = (max_ctx_for_cap & !255usize).max(min_short);
                    } else if max_ctx_for_cap < min_short {
                        slot_ctx = min_short;
                    }
                }
            }
            let long_bytes = long_slots * full_slot_ctx * per_tok_bytes;
            let rem_budget = budget.saturating_sub(long_bytes);
            let per_slot = slot_ctx * per_tok_bytes;
            let fit = long_slots + rem_budget / per_slot.max(1);
            cap = cap.min(fit + 1);
            eprintln!("rad dflash2 multi: want={want_seqs} cap={cap} slot_ctx={slot_ctx} free_mb={}", free_b >> 20);
        }
        if cap <= 1 {
            return Ok(1);
        }
        let mut slots = Vec::with_capacity(cap - 1);
        for s_idx in 0..(cap - 1) {
            let s_ctx = if s_idx < long_slots { full_slot_ctx } else { slot_ctx };
            let kv_bytes_per_layer = s_ctx * self.n_head_kv * self.dh * 2;
            let mut kv = Vec::with_capacity(self.n_layers);
            for _ in 0..self.n_layers {
                let mut kc = dev_alloc(kv_bytes_per_layer)?;
                let mut vc = dev_alloc(kv_bytes_per_layer)?;
                let _ = kc.zero();
                let _ = vc.zero();
                kv.push((kc, vc));
            }
            slots.push(UbtSeqSlot { ctx_len: 0, max_ctx: s_ctx, kv });
        }
        let max_b = cap * self.block_size;
        let max_pred = cap * (self.block_size.saturating_sub(1).max(1));
        let q_dim = self.n_head * self.dh;
        let kv_dim = self.n_head_kv * self.dh;
        let dyn_dim = 4 * (self.n_embd / self.conv_group_size.max(1)).max(1);
        if max_b > self.inj_chunk {
            let n_cap = self.target_layer_ids.len().max(1);
            let max_k = self.n_embd.max(self.n_ff).max(q_dim).max(n_cap * self.n_embd);
            self.inj_chunk = max_b;
            self.d_inj_pos = dev_alloc(max_b * 4)?;
            self.d_inj_kv_pos = dev_alloc(max_b * 4)?;
            self.inj_feats = dev_alloc(max_b * n_cap * self.n_embd * 4)?;
            self.inj_proj = dev_alloc(max_b * self.n_embd * 4)?;
            self.inj_norm = dev_alloc(max_b * self.n_embd * 4)?;
            self.inj_k = dev_alloc(max_b * kv_dim * 4)?;
            self.inj_v = dev_alloc(max_b * kv_dim * 4)?;
            self.inj_q_dummy = dev_alloc(max_b * q_dim * 4)?;
            self.xq_buf = dev_alloc(max_b * ((max_k + 31) / 32) * 40)?;
        }
        self.d_toks = dev_alloc(max_b.max(self.inj_chunk) * 4)?;
        self.d_pos = dev_alloc(max_b.max(self.inj_chunk) * 4)?;
        self.d_kv_pos = dev_alloc(max_b.max(self.inj_chunk) * 4)?;
        self.x = dev_alloc(max_b * self.n_embd * 4)?;
        self.x_norm = dev_alloc(max_b * self.n_embd * 4)?;
        self.x_conv = dev_alloc(max_b * self.n_embd * 4)?;
        self.dyn_buf = dev_alloc(max_b * dyn_dim * 4)?;
        self.q_buf = dev_alloc(max_b * q_dim * 4)?;
        self.k_buf = dev_alloc(max_b * kv_dim * 4)?;
        self.v_buf = dev_alloc(max_b * kv_dim * 4)?;
        self.attn_out = dev_alloc(max_b * q_dim * 4)?;
        self.proj_out = dev_alloc(max_b * self.n_embd * 4)?;
        self.gate_buf = dev_alloc(max_b * self.n_ff * 4)?;
        self.up_buf = dev_alloc(max_b * self.n_ff * 4)?;
        self.act_buf = dev_alloc(max_b * self.n_ff * 4)?;
        self.h_out = dev_alloc(max_b * self.n_embd * 4)?;
        self.h_pred_multi = Some(dev_alloc(max_pred * self.n_embd * 4)?);
        if let Some(ref mut df2) = self.df2_selector {
            df2.h_proj = dev_alloc(max_pred * self.rank * 4)?;
            df2.d_cand_ids = dev_alloc(max_pred * 16 * 4)?;
            df2.d_cand_vals = dev_alloc(max_pred * 16 * 4)?;
            df2.d_draft_toks = dev_alloc(max_b.max(64) * 4)?;
            df2.d_best_b = dev_alloc(cap.max(16) * 4)?;
        }
        self.extra_slots = slots;
        self.d_multi_ptrs_seqs.clear();
        self.extra_max_ctx = slot_ctx;
        self.multi_cap_users = cap;
        self.draft_graph = None;
        self.draft_graph_warmed = false;
        Ok(cap)
    }

    pub fn multi_max_seqs(&self) -> usize {
        self.multi_cap_users
    }

    pub fn slot_max_ctx(&self, seq: usize) -> usize {
        if seq == 0 {
            self.max_ctx
        } else {
            self.extra_slots.get(seq - 1).map(|s| s.max_ctx).unwrap_or(self.extra_max_ctx)
        }
    }

    pub fn slot_ctx_len(&self, seq: usize) -> usize {
        if seq == 0 {
            self.ctx_len
        } else {
            self.extra_slots.get(seq - 1).map(|s| s.ctx_len).unwrap_or(0)
        }
    }

    pub fn set_ctx_len_seq(&mut self, seq: usize, len: usize) {
        if seq == 0 {
            self.ctx_len = len;
        } else if let Some(slot) = self.extra_slots.get_mut(seq - 1) {
            slot.ctx_len = len;
        }
    }

    pub fn reset_seq(&mut self, seq: usize) {
        if seq == 0 {
            self.reset();
        } else if let Some(slot) = self.extra_slots.get_mut(seq - 1) {
            slot.ctx_len = 0;
        }
    }

    pub fn inj_chunk(&self) -> usize {
        self.inj_chunk
    }

    fn slot_kv_ptrs(&self, seq: usize, li: usize) -> (*mut u16, *mut u16, usize) {
        if seq == 0 {
            (self.layers[li].k_cache.ptr as *mut u16, self.layers[li].v_cache.ptr as *mut u16, self.max_ctx)
        } else {
            let sl = &self.extra_slots[seq - 1];
            let kv = &sl.kv[li];
            (kv.0.ptr as *mut u16, kv.1.ptr as *mut u16, sl.max_ctx)
        }
    }

    pub fn inject_context_dev_seq(
        &mut self,
        seq: usize,
        s: HipStream,
        cap_dev: *const f32,
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let max_c = self.slot_max_ctx(seq);
        if (seq > 0 && seq - 1 >= self.extra_slots.len()) || pos0 + n_tok > max_c {
            anyhow::bail!("ubtree seq {seq} overflow");
        }
        let feat_dim = self.target_layer_ids.len() * self.n_embd;
        let n_embd_i = self.n_embd as i32;
        let inj_q8 = matches!(self.layers[0].wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(self.inj_chunk);
            let src_ptr = unsafe { cap_dev.add(off * feat_dim) };
            let pos_ids: Vec<i32> = (0..chunk).map(|i| (pos0 + off + i) as i32).collect();
            let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, chunk * 4) };
            dev_copy_from(&mut self.d_pos, pb, Some(s))?;
            dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;
            self.fc.matmul(s, src_ptr, self.xq_buf.ptr, self.inj_proj.ptr as *mut f32, chunk)?;
            let inj_fuse_q8 = if inj_q8 && (!cfg!(target_os = "macos") || chunk == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.inj_proj.ptr as *mut f32, std::ptr::null(), std::ptr::null(), self.hidden_norm.ptr as *const f32, self.inj_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, chunk as i32, self.eps, 0.0, inj_fuse_q8);
                if inj_q8 && inj_fuse_q8 == 0 {
                    ops::rad_quantize_q8_1(s, self.inj_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, chunk as i32);
                }
            }
            for (li, l) in self.layers.iter().enumerate() {
                l.wk.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_k.ptr as *mut f32, chunk)?;
                l.wv.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_v.ptr as *mut f32, chunk)?;
                let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                let (kc, vc, cap_ctx) = self.slot_kv_ptrs(seq, li);
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        s,
                        self.inj_q_dummy.ptr as *mut f32,
                        self.inj_k.ptr as *mut f32,
                        self.inj_v.ptr as *mut f32,
                        qn_ptr,
                        kn_ptr,
                        kc,
                        vc,
                        self.d_pos.ptr as *const i32,
                        self.d_kv_pos.ptr as *const i32,
                        chunk as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.dh as i32,
                        cap_ctx as i32,
                        self.rope_theta,
                        self.eps,
                        1,
                        0.0,
                        1,
                    );
                }
            }
            off += chunk;
        }
        self.set_ctx_len_seq(seq, pos0 + n_tok);
        Ok(())
    }

    pub fn inject_context_seq(&mut self, seq: usize, concat_feats: &[f32], pos0: usize, n_tok: usize) -> Result<()> {
        if seq == 0 {
            return self.inject_context(concat_feats, pos0, n_tok);
        }
        if n_tok == 0 {
            return Ok(());
        }
        if seq - 1 >= self.extra_slots.len() || pos0 + n_tok > self.slot_max_ctx(seq) {
            anyhow::bail!("ubtree seq {seq} overflow");
        }
        let s = self.stream;
        let feat_dim = self.target_layer_ids.len() * self.n_embd;
        let n_embd_i = self.n_embd as i32;
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(self.inj_chunk);
            let slice = &concat_feats[off * feat_dim..(off + chunk) * feat_dim];
            let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) };
            dev_copy_from(&mut self.inj_feats, raw, Some(s))?;
            let pos_ids: Vec<i32> = (0..chunk).map(|i| (pos0 + off + i) as i32).collect();
            let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, chunk * 4) };
            dev_copy_from(&mut self.d_pos, pb, Some(s))?;
            dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;
            self.fc.matmul(s, self.inj_feats.ptr as *const f32, self.xq_buf.ptr, self.inj_proj.ptr as *mut f32, chunk)?;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, self.inj_proj.ptr as *const f32, self.hidden_norm.ptr as *const f32, self.inj_norm.ptr as *mut f32, n_embd_i, chunk as i32, self.eps, 0.0);
            }
            for (li, l) in self.layers.iter().enumerate() {
                l.wk.matmul(s, self.inj_norm.ptr as *const f32, self.xq_buf.ptr, self.inj_k.ptr as *mut f32, chunk)?;
                l.wv.matmul(s, self.inj_norm.ptr as *const f32, self.xq_buf.ptr, self.inj_v.ptr as *mut f32, chunk)?;
                let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                let (kc, vc, cap_ctx) = self.slot_kv_ptrs(seq, li);
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        s,
                        self.inj_q_dummy.ptr as *mut f32,
                        self.inj_k.ptr as *mut f32,
                        self.inj_v.ptr as *const f32,
                        qn_ptr,
                        kn_ptr,
                        kc,
                        vc,
                        self.d_pos.ptr as *const i32,
                        self.d_kv_pos.ptr as *const i32,
                        chunk as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.dh as i32,
                        cap_ctx as i32,
                        self.rope_theta,
                        self.eps,
                        1,
                        0.0,
                        1,
                    );
                }
            }
            off += chunk;
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };
        self.set_ctx_len_seq(seq, pos0 + n_tok);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.suffix.reset();
        self.gamma_ds.reset();
    }

    pub fn index_prompt(&mut self, prompt: &[i32], first_tok: i32) {
        self.suffix.index_prompt(prompt);
        self.suffix.push(first_tok);
    }

    pub fn observe_tokens(&mut self, toks: &[i32]) {
        self.suffix.extend(toks);
    }

    pub fn propose_suffix(&self, anchor_tok: i32, max_len: usize) -> Option<UBTreeProposal> {
        let cap = max_len.clamp(1, 63);
        let (mlen, mut suf) = self.suffix.match_local(cap)?;
        let min_m = if self.df2_selector.is_some() { 4 } else { 3 };
        if mlen < min_m || suf.len() < 2 {
            return None;
        }
        if self.df2_selector.is_some() {
            let lim = if mlen <= 5 { 7 } else if mlen <= 8 { 15 } else if mlen <= 14 { 31 } else { cap };
            if suf.len() > lim {
                suf.truncate(lim);
            }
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
        let cap = max_len.clamp(1, 159);
        let mut draft = self.suffix.propose_adaptive(corpus, stats, cap, 4, 0.20, 2.2)?;
        if self.df2_selector.is_some() {
            let lim = if draft.match_len <= 5 { 15 } else if draft.match_len <= 8 { 31 } else if draft.match_len <= 14 { 63 } else { cap };
            if draft.tokens.len() > lim {
                draft.tokens.truncate(lim);
            }
        }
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
        let cur_n = prop.tokens.len();
        if cur_n < 4 || cur_n >= max_total || avail_ctx <= cur_n + 2 {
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
        if let Some(ext) = self.suffix.propose_graft(&prop.tokens[1..], corpus, stats, max_add, 4, 0.25, 2.0) {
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
        self.suffix.observe_verdict(stats, num_accepted);
    }

    pub fn estimate_prefix_snapshot_bytes(&self, n_tok: usize) -> usize {
        let used = n_tok.min(self.max_ctx);
        let per_layer = used.saturating_mul(self.n_head_kv).saturating_mul(self.dh).saturating_mul(4);
        self.layers.len().saturating_mul(per_layer).saturating_add(4096)
    }

    pub fn save_prefix_snapshot(&self, n_tok: usize) -> Result<UbtPrefixSnap> {
        let used = n_tok.min(self.ctx_len);
        let bytes = used * self.n_head_kv * self.dh * 2;
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
        let mut kv_layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let mut kb = vec![0u8; bytes];
            let mut vb = vec![0u8; bytes];
            if bytes > 0 {
                unsafe {
                    rad_hip::hipMemcpy(kb.as_mut_ptr() as *mut core::ffi::c_void, l.k_cache.ptr, bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                    rad_hip::hipMemcpy(vb.as_mut_ptr() as *mut core::ffi::c_void, l.v_cache.ptr, bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                }
            }
            kv_layers.push((kb, vb));
        }
        Ok(UbtPrefixSnap { ctx_len: used, kv_in_place: false, kv_layers })
    }

    pub fn save_prefix_snapshot_in_place(&self, n_tok: usize) -> UbtPrefixSnap {
        UbtPrefixSnap { ctx_len: n_tok.min(self.ctx_len), kv_in_place: true, kv_layers: Vec::new() }
    }

    pub fn materialize_in_place_snapshot(&self, snap: &UbtPrefixSnap) -> Result<UbtPrefixSnap> {
        if !snap.kv_in_place {
            return Ok(UbtPrefixSnap {
                ctx_len: snap.ctx_len,
                kv_in_place: false,
                kv_layers: snap.kv_layers.clone(),
            });
        }
        let used = snap.ctx_len.min(self.max_ctx);
        let bytes = used * self.n_head_kv * self.dh * 2;
        unsafe { rad_hip::hipStreamSynchronize(self.stream) };
        let mut kv_layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let mut kb = vec![0u8; bytes];
            let mut vb = vec![0u8; bytes];
            if bytes > 0 {
                unsafe {
                    rad_hip::hipMemcpy(kb.as_mut_ptr() as *mut core::ffi::c_void, l.k_cache.ptr, bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                    rad_hip::hipMemcpy(vb.as_mut_ptr() as *mut core::ffi::c_void, l.v_cache.ptr, bytes, rad_hip::HIP_MEMCPY_DEVICE_TO_HOST);
                }
            }
            kv_layers.push((kb, vb));
        }
        Ok(UbtPrefixSnap { ctx_len: used, kv_in_place: false, kv_layers })
    }

    pub fn restore_prefix_snapshot(&mut self, snap: &UbtPrefixSnap) -> Result<()> {
        if snap.kv_in_place {
            self.ctx_len = snap.ctx_len;
            self.suffix.reset();
            self.gamma_ds.reset();
            return Ok(());
        }
        if snap.kv_layers.len() != self.layers.len() {
            anyhow::bail!("ubtree snapshot layer mismatch");
        }
        let s = self.stream;
        for (l, (kb, vb)) in self.layers.iter().zip(snap.kv_layers.iter()) {
            if !kb.is_empty() {
                unsafe {
                    rad_hip::hipMemcpyAsync(l.k_cache.ptr, kb.as_ptr() as *const core::ffi::c_void, kb.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                    rad_hip::hipMemcpyAsync(l.v_cache.ptr, vb.as_ptr() as *const core::ffi::c_void, vb.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                }
            }
        }
        self.ctx_len = snap.ctx_len;
        self.suffix.reset();
        self.gamma_ds.reset();
        Ok(())
    }

    pub fn restore_prefix_snapshot_seq(&mut self, seq: usize, snap: &UbtPrefixSnap) -> Result<()> {
        if seq == 0 {
            return self.restore_prefix_snapshot(snap);
        }
        if snap.kv_in_place {
            anyhow::bail!("in-place ubtree snapshot only valid for seq 0");
        }
        if snap.kv_layers.len() != self.layers.len() {
            anyhow::bail!("ubtree snapshot layer mismatch");
        }
        if seq - 1 >= self.extra_slots.len() || snap.ctx_len > self.slot_max_ctx(seq) {
            anyhow::bail!("ubtree seq {seq} snapshot overflow");
        }
        let s = self.stream;
        for (li, (kb, vb)) in snap.kv_layers.iter().enumerate() {
            let (kc, vc, _) = self.slot_kv_ptrs(seq, li);
            if !kb.is_empty() {
                unsafe {
                    rad_hip::hipMemcpyAsync(kc as *mut core::ffi::c_void, kb.as_ptr() as *const core::ffi::c_void, kb.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                    rad_hip::hipMemcpyAsync(vc as *mut core::ffi::c_void, vb.as_ptr() as *const core::ffi::c_void, vb.len(), rad_hip::HIP_MEMCPY_HOST_TO_DEVICE, s);
                }
            }
        }
        self.extra_slots[seq - 1].ctx_len = snap.ctx_len;
        Ok(())
    }

    pub fn swa_keep_tail(&self) -> Option<usize> {
        if !self.swa_windows.is_empty() && self.swa_windows.iter().all(|&w| w > 0) {
            self.swa_windows.iter().copied().max().map(|w| w as usize)
        } else {
            None
        }
    }

    pub fn inject_context(&mut self, concat_feats: &[f32], pos0: usize, n_tok: usize) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let s = self.stream;
        let feat_dim = self.target_layer_ids.len() * self.n_embd;
        let n_embd_i = self.n_embd as i32;
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(self.inj_chunk);
            let slice = &concat_feats[off * feat_dim..(off + chunk) * feat_dim];
            let raw = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) };
            dev_copy_from(&mut self.inj_feats, raw, Some(s))?;
            let pos_ids: Vec<i32> = (0..chunk).map(|i| (pos0 + off + i) as i32).collect();
            let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, chunk * 4) };
            dev_copy_from(&mut self.d_pos, pb, Some(s))?;
            dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;

            self.fc.matmul(s, self.inj_feats.ptr as *const f32, self.xq_buf.ptr, self.inj_proj.ptr as *mut f32, chunk)?;
            let inj_q8 = matches!(self.layers[0].wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let inj_fuse_q8 = if inj_q8 && (!cfg!(target_os = "macos") || chunk == 1) && self.n_embd <= 8192 && (self.n_embd & 31) == 0 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.inj_proj.ptr as *mut f32, std::ptr::null(), std::ptr::null(), self.hidden_norm.ptr as *const f32, self.inj_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, chunk as i32, self.eps, 0.0, inj_fuse_q8);
                if inj_q8 && inj_fuse_q8 == 0 {
                    ops::rad_quantize_q8_1(s, self.inj_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, chunk as i32);
                }
            }
            for l in &self.layers {
                l.wk.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_k.ptr as *mut f32, chunk)?;
                l.wv.matmul_prequant(s, self.xq_buf.ptr, self.inj_norm.ptr as *const f32, self.inj_v.ptr as *mut f32, chunk)?;
                let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        s,
                        self.inj_q_dummy.ptr as *mut f32,
                        self.inj_k.ptr as *mut f32,
                        self.inj_v.ptr as *const f32,
                        qn_ptr,
                        kn_ptr,
                        l.k_cache.ptr as *mut u16,
                        l.v_cache.ptr as *mut u16,
                        self.d_pos.ptr as *const i32,
                        self.d_kv_pos.ptr as *const i32,
                        chunk as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.dh as i32,
                        self.max_ctx as i32,
                        self.rope_theta,
                        self.eps,
                        1,
                        0.0,
                        1,
                    );
                }
            }
            off += chunk;
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };
        self.ctx_len = pos0 + n_tok;
        Ok(())
    }

    pub fn inject_accepted_path_dev(
        &mut self,
        target: &StandardLlm,
        path: &[i32],
        pos0: usize,
    ) -> Result<()> {
        let n_tok = path.len();
        if n_tok == 0 {
            return Ok(());
        }
        if n_tok > self.inj_chunk {
            let ch_sz = self.inj_chunk.max(1);
            let mut off = 0usize;
            while off < n_tok {
                let end = (off + ch_sz).min(n_tok);
                self.inject_accepted_path_dev(target, &path[off..end], pos0 + off)?;
                off = end;
            }
            return Ok(());
        }
        self.gamma_ds.observe(n_tok.saturating_sub(1), self.block_size);
        if pos0 + n_tok > self.max_ctx {
            anyhow::bail!("ubtree context overflow: {} + {} > {}", pos0, n_tok, self.max_ctx);
        }
        let s = self.stream;
        let n_embd_i = self.n_embd as i32;
        let n_cap = self.target_layer_ids.len();
        target.gather_tree_cap_feats_to_dev(path, self.inj_feats.ptr as *mut f32, n_cap, s)?;
        let pos_ids: Vec<i32> = (0..n_tok).map(|i| (pos0 + i) as i32).collect();
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, n_tok * 4) };
        dev_copy_from(&mut self.d_inj_pos, pb, Some(s))?;
        dev_copy_from(&mut self.d_inj_kv_pos, pb, Some(s))?;
        let run_inj_body = |this: &Self, gs: HipStream| -> Result<()> {
            this.fc.matmul(gs, this.inj_feats.ptr as *const f32, this.xq_buf.ptr, this.inj_proj.ptr as *mut f32, n_tok)?;
            let inj_q8 = matches!(this.layers[0].wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let inj_fuse_q8 = if inj_q8 && (!cfg!(target_os = "macos") || n_tok == 1) && this.n_embd <= 8192 && (this.n_embd & 31) == 0 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(gs, this.inj_proj.ptr as *mut f32, std::ptr::null(), std::ptr::null(), this.hidden_norm.ptr as *const f32, this.inj_norm.ptr as *mut f32, this.xq_buf.ptr, n_embd_i, n_tok as i32, this.eps, 0.0, inj_fuse_q8);
                if inj_q8 && inj_fuse_q8 == 0 {
                    ops::rad_quantize_q8_1(gs, this.inj_norm.ptr as *const f32, this.xq_buf.ptr, n_embd_i, n_tok as i32);
                }
            }
            let max_pair_b = if cfg!(target_os = "macos") { 16 } else { 8 };
            for l in &this.layers {
                let mut kv_pair_done = false;
                if n_tok >= 1 && n_tok <= max_pair_b && matches!(l.wk.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && l.wk.fmt == l.wv.fmt && l.wk.bias.is_none() && l.wv.bias.is_none() {
                    let k_arg = if l.wk.fmt == LinearFormat::Q8_0 { -(l.wk.n_in as i32) } else { l.wk.n_in as i32 };
                    kv_pair_done = unsafe {
                        ops_ext::rad_llm_pair_q4_b14(
                            gs,
                            l.wk.w.ptr as *const u8,
                            l.wv.w.ptr as *const u8,
                            this.xq_buf.ptr,
                            this.inj_k.ptr as *mut f32,
                            this.inj_v.ptr as *mut f32,
                            l.wk.n_out as i32,
                            l.wv.n_out as i32,
                            k_arg,
                            n_tok as i32,
                        ) == 0
                    };
                }
                if !kv_pair_done {
                    l.wk.matmul_prequant(gs, this.xq_buf.ptr, this.inj_norm.ptr as *const f32, this.inj_k.ptr as *mut f32, n_tok)?;
                    l.wv.matmul_prequant(gs, this.xq_buf.ptr, this.inj_norm.ptr as *const f32, this.inj_v.ptr as *mut f32, n_tok)?;
                }
                let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
                unsafe {
                    ops_ext::rad_llm_qk_norm_rope_kv(
                        gs,
                        this.inj_q_dummy.ptr as *mut f32,
                        this.inj_k.ptr as *mut f32,
                        this.inj_v.ptr as *const f32,
                        qn_ptr,
                        kn_ptr,
                        l.k_cache.ptr as *mut u16,
                        l.v_cache.ptr as *mut u16,
                        this.d_inj_pos.ptr as *const i32,
                        this.d_inj_kv_pos.ptr as *const i32,
                        n_tok as i32,
                        this.n_head as i32,
                        this.n_head_kv as i32,
                        this.dh as i32,
                        this.dh as i32,
                        this.max_ctx as i32,
                        this.rope_theta,
                        this.eps,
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
        if !cfg!(target_os = "macos") && !no_graph && n_tok >= 1 && n_tok <= 8 {
            let slot = n_tok - 1;
            if let Some(ref g) = self.inj_graphs[slot] {
                if g.launch_on(s).is_ok() {
                    ran_inj_graph = true;
                }
            } else if !self.inj_graph_failed[slot] {
                if self.inj_graph_warmed[slot] {
                    unsafe { rad_hip::hipStreamSynchronize(s); }
                    let mut cap_err = false;
                    match unsafe {
                        rad_hip::CapturedGraph::capture(|gs| {
                            if run_inj_body(self, gs).is_err() {
                                cap_err = true;
                            }
                        })
                    } {
                        Ok(g) if !cap_err => {
                            if g.launch_on(s).is_ok() {
                                self.inj_graphs[slot] = Some(g);
                                ran_inj_graph = true;
                            } else {
                                self.inj_graph_failed[slot] = true;
                            }
                        }
                        _ => {
                            self.inj_graph_failed[slot] = true;
                        }
                    }
                } else {
                    self.inj_graph_warmed[slot] = true;
                }
            }
        }
        if !ran_inj_graph {
            run_inj_body(self, s)?;
        }
        self.ctx_len = pos0 + n_tok;
        Ok(())
    }

    fn enqueue_draft_body(
        &self,
        s: HipStream,
        target: &StandardLlm,
        pos0: usize,
        use_dpos: bool,
    ) -> Result<()> {
        let b = self.block_size;
        let n_embd = self.n_embd;
        let n_embd_i = n_embd as i32;
        target.embed_tokens_raw_into_dev_on(s, self.d_toks.ptr as *const i32, self.x.ptr as *mut f32, b)?;
        let can_fuse_q8 = (!cfg!(target_os = "macos") || b == 1) && n_embd <= 8192 && (n_embd & 31) == 0;
        let can_act_q8 = !cfg!(target_os = "macos") && (self.n_ff & 31) == 0;

        let mut pending_delta = false;
        let anc_ptr = if self.is_causal { self.d_causal_anc.ptr as *const u64 } else { std::ptr::null() };
        let gs = self.conv_group_size as i32;

        for (li, l) in self.layers.iter().enumerate() {
            let has_aconv = l.attn_conv_proj.is_some() && l.attn_conv_base.is_some();
            let attn_q8 = matches!(l.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let aconv_q8 = l.attn_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let attn_fuse = if ((has_aconv && aconv_q8) || (!has_aconv && attn_q8)) && can_fuse_q8 { 1 } else { 0 };
            let delta_in = if pending_delta { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, delta_in, std::ptr::null(), l.input_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.eps, 0.0, attn_fuse);
            }
            let attn_in_ptr = if let (Some(ref cp), Some(ref cb)) = (&l.attn_conv_proj, &l.attn_conv_base) {
                if attn_fuse != 0 {
                    cp.matmul_prequant(s, self.xq_buf.ptr, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *mut f32, b)?;
                } else {
                    cp.matmul(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, self.dyn_buf.ptr as *mut f32, b)?;
                }
                let conv_q8_ok = attn_q8 && (n_embd & 31) == 0 && unsafe {
                    ops::rad_dflash2_conv_q8(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32, gs, 0, b as i32) == 0
                };
                if !conv_q8_ok {
                    unsafe {
                        ops::rad_dflash2_conv(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.x_conv.ptr as *mut f32, n_embd_i, b as i32, gs, 0, b as i32);
                        if attn_q8 {
                            ops::rad_quantize_q8_1(s, self.x_conv.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
                        }
                    }
                }
                self.x_conv.ptr as *const f32
            } else {
                if attn_q8 && attn_fuse == 0 {
                    unsafe { ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32); }
                }
                self.x_norm.ptr as *const f32
            };
            let max_qkv_b = if cfg!(target_os = "macos") || l.wq.fmt == LinearFormat::Q8_0 { 16 } else { 8 };
            let min_qkv_b = if l.wq.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
            let mut qkv_done = false;
            if b >= min_qkv_b && b <= max_qkv_b && matches!(l.wq.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && l.wq.fmt == l.wk.fmt && l.wq.fmt == l.wv.fmt && l.wq.bias.is_none() && l.wk.bias.is_none() && l.wv.bias.is_none() {
                let k_arg = if l.wq.fmt == LinearFormat::Q8_0 { -(l.wq.n_in as i32) } else { l.wq.n_in as i32 };
                qkv_done = unsafe {
                    ops_ext::rad_llm_qkv_q4_b4(
                        s,
                        l.wq.w.ptr as *const u8,
                        l.wk.w.ptr as *const u8,
                        l.wv.w.ptr as *const u8,
                        self.xq_buf.ptr,
                        self.q_buf.ptr as *mut f32,
                        self.k_buf.ptr as *mut f32,
                        self.v_buf.ptr as *mut f32,
                        l.wq.n_out as i32,
                        l.wk.n_out as i32,
                        k_arg,
                        b as i32,
                    ) == 0
                };
            }
            if !qkv_done {
                l.wq.matmul_prequant(s, self.xq_buf.ptr, attn_in_ptr, self.q_buf.ptr as *mut f32, b)?;
                l.wk.matmul_prequant(s, self.xq_buf.ptr, attn_in_ptr, self.k_buf.ptr as *mut f32, b)?;
                l.wv.matmul_prequant(s, self.xq_buf.ptr, attn_in_ptr, self.v_buf.ptr as *mut f32, b)?;
            }
            let qn_ptr = l.q_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            let kn_ptr = l.k_norm.as_ref().map(|d| d.ptr as *const f32).unwrap_or(std::ptr::null());
            unsafe {
                ops_ext::rad_llm_qk_norm_rope_kv(
                    s,
                    self.q_buf.ptr as *mut f32,
                    self.k_buf.ptr as *mut f32,
                    self.v_buf.ptr as *const f32,
                    qn_ptr,
                    kn_ptr,
                    l.k_cache.ptr as *mut u16,
                    l.v_cache.ptr as *mut u16,
                    self.d_pos.ptr as *const i32,
                    self.d_kv_pos.ptr as *const i32,
                    b as i32,
                    self.n_head as i32,
                    self.n_head_kv as i32,
                    self.dh as i32,
                    self.dh as i32,
                    self.max_ctx as i32,
                    self.rope_theta,
                    self.eps,
                    1,
                    0.0,
                    1,
                );
                if use_dpos {
                    ops_ext::rad_llm_gqa_tree_dpos(
                        s,
                        self.q_buf.ptr as *const f32,
                        l.k_cache.ptr as *const u16,
                        l.v_cache.ptr as *const u16,
                        anc_ptr,
                        self.attn_out.ptr as *mut f32,
                        self.d_pos.ptr as *const i32,
                        b as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.max_ctx as i32,
                        self.swa_windows.get(li).copied().unwrap_or(0),
                        0.0,
                    );
                } else {
                    ops_ext::rad_llm_gqa_tree(
                        s,
                        self.q_buf.ptr as *const f32,
                        l.k_cache.ptr as *const u16,
                        l.v_cache.ptr as *const u16,
                        anc_ptr,
                        self.attn_out.ptr as *mut f32,
                        pos0 as i32,
                        b as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.dh as i32,
                        self.max_ctx as i32,
                        self.swa_windows.get(li).copied().unwrap_or(0),
                        0.0,
                    );
                }
            }
            l.wo.matmul(s, self.attn_out.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
            let attn_delta = if let Some(ref cb) = l.attn_conv_base {
                unsafe {
                    ops::rad_dflash2_conv_add(s, self.proj_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.x.ptr as *mut f32, n_embd_i, b as i32, gs, 1, b as i32);
                }
                std::ptr::null()
            } else {
                self.proj_out.ptr as *const f32
            };
            let has_mconv = l.mlp_conv_proj.is_some() && l.mlp_conv_base.is_some();
            let ffn_q8 = matches!(l.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
            let mconv_q8 = l.mlp_conv_proj.as_ref().map(|cp| matches!(cp.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)).unwrap_or(false);
            let ffn_fuse = if ((has_mconv && mconv_q8) || (!has_mconv && ffn_q8)) && can_fuse_q8 { 1 } else { 0 };
            unsafe {
                ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, attn_delta, std::ptr::null(), l.post_attn_norm.ptr as *const f32, self.x_norm.ptr as *mut f32, self.xq_buf.ptr, n_embd_i, b as i32, self.eps, 0.0, ffn_fuse);
            }
            let mlp_in_ptr = if let (Some(ref cp), Some(ref cb)) = (&l.mlp_conv_proj, &l.mlp_conv_base) {
                if ffn_fuse != 0 {
                    cp.matmul_prequant(s, self.xq_buf.ptr, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *mut f32, b)?;
                } else {
                    cp.matmul(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, self.dyn_buf.ptr as *mut f32, b)?;
                }
                let conv_q8_ok = ffn_q8 && (n_embd & 31) == 0 && unsafe {
                    ops::rad_dflash2_conv_q8(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32, gs, 0, b as i32) == 0
                };
                if !conv_q8_ok {
                    unsafe {
                        ops::rad_dflash2_conv(s, self.x_norm.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.x_conv.ptr as *mut f32, n_embd_i, b as i32, gs, 0, b as i32);
                        if ffn_q8 {
                            ops::rad_quantize_q8_1(s, self.x_conv.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32);
                        }
                    }
                }
                self.x_conv.ptr as *const f32
            } else {
                if ffn_q8 && ffn_fuse == 0 {
                    unsafe { ops::rad_quantize_q8_1(s, self.x_norm.ptr as *const f32, self.xq_buf.ptr, n_embd_i, b as i32); }
                }
                self.x_norm.ptr as *const f32
            };
            let max_gu_b = if cfg!(target_os = "macos") || l.w_gate.fmt == LinearFormat::Q8_0 { 16 } else { 8 };
            let min_gu_b = if l.w_gate.fmt == LinearFormat::Q8_0 { 1 } else { 2 };
            let mut gu_fused = false;
            if b >= min_gu_b && b <= max_gu_b && matches!(l.w_gate.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && l.w_gate.fmt == l.w_up.fmt && matches!(l.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && l.w_gate.bias.is_none() && l.w_up.bias.is_none() {
                let k_arg = if l.w_gate.fmt == LinearFormat::Q8_0 { -(l.w_gate.n_in as i32) } else { l.w_gate.n_in as i32 };
                gu_fused = unsafe {
                    ops_ext::rad_llm_gu_act_q4_b4(
                        s,
                        l.w_gate.w.ptr as *const u8,
                        l.w_up.w.ptr as *const u8,
                        self.xq_buf.ptr,
                        self.act_buf.ptr as *mut core::ffi::c_void,
                        self.n_ff as i32,
                        k_arg,
                        b as i32,
                        0,
                    ) == 0
                };
            }
            if gu_fused {
                l.w_down.matmul_prequant(s, self.act_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
            } else {
                l.w_gate.matmul_prequant(s, self.xq_buf.ptr, mlp_in_ptr, self.gate_buf.ptr as *mut f32, b)?;
                l.w_up.matmul_prequant(s, self.xq_buf.ptr, mlp_in_ptr, self.up_buf.ptr as *mut f32, b)?;
                let dn_q8 = matches!(l.w_down.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && can_act_q8;
                let wq_mode = if dn_q8 { 1 } else if cfg!(target_os = "macos") && l.w_down.fmt == LinearFormat::Q4_0 && (self.n_ff & 31) == 0 { 1 } else { 0 };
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
                        wq_mode,
                    );
                }
                if wq_mode != 0 {
                    l.w_down.matmul_prequant(s, self.xq_buf.ptr, self.act_buf.ptr as *const f32, self.proj_out.ptr as *mut f32, b)?;
                } else {
                    l.w_down.matmul(s, self.act_buf.ptr as *const f32, self.xq_buf.ptr, self.proj_out.ptr as *mut f32, b)?;
                }
            }
            if let Some(ref cb) = l.mlp_conv_base {
                unsafe {
                    ops::rad_dflash2_conv_add(s, self.proj_out.ptr as *const f32, self.dyn_buf.ptr as *const f32, cb.ptr as *const f32, self.x.ptr as *mut f32, n_embd_i, b as i32, gs, 1, b as i32);
                }
                pending_delta = false;
            } else {
                pending_delta = true;
            }
        }

        let final_delta = if pending_delta { self.proj_out.ptr as *const f32 } else { std::ptr::null() };
        let fuse_out_q8 = if !cfg!(target_os = "macos") && self.n_embd <= 8192 && (self.n_embd & 31) == 0 && self.df2_selector.is_some() { 1 } else { 0 };
        unsafe {
            ops_ext::rad_llm_post_res_rmsnorm_q8(s, self.x.ptr as *mut f32, final_delta, std::ptr::null(), self.output_norm.ptr as *const f32, self.h_out.ptr as *mut f32, if fuse_out_q8 != 0 { self.xq_buf.ptr } else { std::ptr::null_mut() }, n_embd_i, b as i32, self.eps, 0.0, fuse_out_q8);
        }
        Ok(())
    }

    pub(crate) fn ensure_draft_vocab(&mut self, target: &StandardLlm) -> (i32, usize) {
        if !self.draft_vocab_init {
            self.draft_vocab_init = true;
            let def_pref = if target.cfg.vocab_size == 248_320 { 49152 } else { 0 };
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

    pub fn draft_tree(
        &mut self,
        anchor_tok: i32,
        target: &mut StandardLlm,
        tree_nodes: usize,
    ) -> Result<UBTreeProposal> {
        let b = self.block_size;
        let depth_count = b - 1;
        let k = self.candidate_k;
        let rank = self.rank;
        let n_embd = self.n_embd;
        let n_embd_i = n_embd as i32;
        let s = self.stream;
        let pos0 = self.ctx_len;

        let mut blk_toks = vec![self.mask_token_id; b];
        blk_toks[0] = anchor_tok;
        let pos_ids: Vec<i32> = (0..b).map(|i| (pos0 + i) as i32).collect();
        let tb = unsafe { std::slice::from_raw_parts(blk_toks.as_ptr() as *const u8, b * 4) };
        let pb = unsafe { std::slice::from_raw_parts(pos_ids.as_ptr() as *const u8, b * 4) };
        dev_copy_from(&mut self.d_toks, tb, Some(s))?;
        dev_copy_from(&mut self.d_pos, pb, Some(s))?;
        dev_copy_from(&mut self.d_kv_pos, pb, Some(s))?;

        let (df2_sub_mode, df2_sub_n) = self.ensure_draft_vocab(target);
        let ab = unsafe { std::slice::from_raw_parts(&anchor_tok as *const i32 as *const u8, 4) };
        let df2_graph_mode: usize = if let Some(ref mut df2) = self.df2_selector {
            dev_copy_from(&mut df2.d_draft_toks, ab, Some(s))?;
            if target.can_screen_lm_head(depth_count) {
                let use_tree = df2.tree_b > 0 || tree_nodes > b;
                if use_tree { (if df2.tree_b > 0 { df2.tree_b } else { tree_nodes }).clamp(b, 32) } else { 1 }
            } else {
                0
            }
        } else {
            0
        };
        let mut ran_full_df2_graph = false;
        let mut ran_graph = false;
        let no_graph = std::env::var("RAD_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        if !cfg!(target_os = "macos") && !no_graph && !self.draft_graph_failed {
            let tkey = target.tok_embd_ptr() ^ (df2_graph_mode << 48);
            if self.draft_graph.as_ref().map(|(tk, _)| *tk != tkey).unwrap_or(false) {
                self.draft_graph = None;
                self.draft_graph_warmed = false;
            }
            let run_body_and_df2 = |this: &Self, gs: HipStream| -> Result<()> {
                this.enqueue_draft_body(gs, target, pos0, true)?;
                if df2_graph_mode > 0 {
                    let df2 = this.df2_selector.as_ref().unwrap();
                    let hp = unsafe { (this.h_out.ptr as *const f32).add(n_embd) };
                    if !cfg!(target_os = "macos") && n_embd <= 8192 && (n_embd & 31) == 0 && matches!(df2.hidden_proj.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                        let xq_hp = unsafe { (this.xq_buf.ptr as *mut u8).add((n_embd / 32) * 40) as *mut core::ffi::c_void };
                        df2.hidden_proj.matmul_prequant(gs, xq_hp, hp, df2.h_proj.ptr as *mut f32, depth_count)?;
                        if !target.try_lm_head_screen_topk16_sub_prequant_on(gs, hp, xq_hp as *const core::ffi::c_void, depth_count, df2_sub_mode, df2_sub_n, df2.d_cand_ids.ptr as *mut i32, df2.d_cand_vals.ptr as *mut f32) {
                            anyhow::bail!("screen failed");
                        }
                    } else {
                        df2.hidden_proj.matmul(gs, hp, this.xq_buf.ptr, df2.h_proj.ptr as *mut f32, depth_count)?;
                        if !target.try_lm_head_screen_topk16_sub_on(gs, hp, this.xq_buf.ptr, depth_count, df2_sub_mode, df2_sub_n, df2.d_cand_ids.ptr as *mut i32, df2.d_cand_vals.ptr as *mut f32) {
                            anyhow::bail!("screen failed");
                        }
                    }
                    let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
                    if df2_graph_mode > 1 {
                        unsafe {
                            ops::rad_dflash2_select_tree(gs, df2.d_cand_ids.ptr as *const i32, df2.d_cand_vals.ptr as *const f32, df2.h_proj.ptr as *const f32, df2.pred_cb.ptr as *const u16, df2.succ_cb.ptr as *const u16, df2.d_draft_toks.ptr as *mut i32, df2.d_tree_parent.ptr as *mut i32, df2.d_tree_depth.ptr as *mut i32, df2.d_tree_anc32.ptr as *mut u32, df2.d_best_b.ptr as *mut i32, b as i32, df2_graph_mode as i32, rank as i32, eff_softcap, df2.evict_alpha);
                        }
                    } else {
                        let eff_evict_alpha = if df2.evict_alpha > 0.0 && target.cfg.n_expert >= 128 { 1.0 + df2.evict_alpha } else { df2.evict_alpha };
                        unsafe {
                            ops::rad_dflash2_select_path(gs, df2.d_cand_ids.ptr as *const i32, df2.d_cand_vals.ptr as *const f32, df2.h_proj.ptr as *const f32, df2.pred_cb.ptr as *const u16, df2.succ_cb.ptr as *const u16, df2.d_draft_toks.ptr as *mut i32, df2.d_best_b.ptr as *mut i32, 1, b as i32, rank as i32, eff_softcap, eff_evict_alpha);
                        }
                    }
                }
                Ok(())
            };
            if self.draft_graph.is_none() {
                if !self.draft_graph_warmed {
                    self.draft_graph_warmed = true;
                    if run_body_and_df2(self, s).is_ok() {
                        ran_graph = true;
                        ran_full_df2_graph = df2_graph_mode > 0;
                    }
                } else {
                    unsafe { rad_hip::hipStreamSynchronize(s) };
                    let mut cap_ok = false;
                    let cap = unsafe {
                        rad_hip::CapturedGraph::capture(|gs| {
                            if run_body_and_df2(self, gs).is_ok() {
                                cap_ok = true;
                            }
                        })
                    };
                    if let (true, Ok(g)) = (cap_ok, cap) {
                        self.draft_graph = Some((tkey, g));
                    } else {
                        self.draft_graph_failed = true;
                    }
                }
            }
            if !ran_graph {
                if let Some((_, ref g)) = self.draft_graph {
                    g.launch_on(s).map_err(rad_hip::HipFail)?;
                    ran_graph = true;
                    ran_full_df2_graph = df2_graph_mode > 0;
                }
            }
        }
        if !ran_graph {
            self.enqueue_draft_body(s, target, pos0, !cfg!(target_os = "macos"))?;
        }
        let h_pred_ptr = unsafe { (self.h_out.ptr as *const f32).add(n_embd) };
        if let Some(ref mut df2) = self.df2_selector {
            let use_tree = df2.tree_b > 0 || tree_nodes > b;
            if ran_full_df2_graph {
                unsafe { rad_hip::hipStreamSynchronize(s); }
                if use_tree {
                    let tb_n = (if df2.tree_b > 0 { df2.tree_b } else { tree_nodes }).clamp(b, 32);
                    let mut best_b_i = tb_n as i32;
                    let bb_raw = unsafe { std::slice::from_raw_parts_mut(&mut best_b_i as *mut i32 as *mut u8, 4) };
                    dev_copy_to_host(&df2.d_best_b, bb_raw)?;
                    let n = (best_b_i as usize).clamp(2, tb_n);
                    let mut tokens = vec![0i32; n];
                    let mut parents = vec![0i32; n];
                    let mut depths = vec![0i32; n];
                    let mut anc32 = vec![0u32; n];
                    dev_copy_to_host(&df2.d_draft_toks, unsafe { std::slice::from_raw_parts_mut(tokens.as_mut_ptr() as *mut u8, n * 4) })?;
                    dev_copy_to_host(&df2.d_tree_parent, unsafe { std::slice::from_raw_parts_mut(parents.as_mut_ptr() as *mut u8, n * 4) })?;
                    dev_copy_to_host(&df2.d_tree_depth, unsafe { std::slice::from_raw_parts_mut(depths.as_mut_ptr() as *mut u8, n * 4) })?;
                    dev_copy_to_host(&df2.d_tree_anc32, unsafe { std::slice::from_raw_parts_mut(anc32.as_mut_ptr() as *mut u8, n * 4) })?;
                    let anc: Vec<u64> = anc32.into_iter().map(|m| m as u64).collect();
                    return Ok(UBTreeProposal { tokens, parents, depths, anc });
                } else {
                    let mut best_b_i = b as i32;
                    let bb_raw = unsafe { std::slice::from_raw_parts_mut(&mut best_b_i as *mut i32 as *mut u8, 4) };
                    dev_copy_to_host(&df2.d_best_b, bb_raw)?;
                    let n_prop = (best_b_i as usize).clamp(2, b);
                    let n = (1 + self.gamma_ds.apply_flat(n_prop - 1, b)).min(tree_nodes.max(2));
                    let mut tokens = vec![0i32; n];
                    dev_copy_to_host(&df2.d_draft_toks, unsafe { std::slice::from_raw_parts_mut(tokens.as_mut_ptr() as *mut u8, n * 4) })?;
                    let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
                    let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
                    let anc: Vec<u64> = (0..n).map(|i| (1u64 << (i + 1)) - 1).collect();
                    return Ok(UBTreeProposal { tokens, parents, depths, anc });
                }
            }
            df2.hidden_proj.matmul(s, h_pred_ptr, self.xq_buf.ptr, df2.h_proj.ptr as *mut f32, depth_count)?;
            let screened = target.try_lm_head_screen_topk16_on(
                s,
                h_pred_ptr,
                self.xq_buf.ptr,
                depth_count,
                df2.d_cand_ids.ptr as *mut i32,
                df2.d_cand_vals.ptr as *mut f32,
            );
            if !screened {
                unsafe { rad_hip::hipStreamSynchronize(s) };
                let (unary_vals_64, cand_ids_64) = target.lm_head_topk64_dev(h_pred_ptr, depth_count)?;
                let mut cids16 = vec![0i32; depth_count * 16];
                let mut cvals16 = vec![0.0f32; depth_count * 16];
                for d in 0..depth_count {
                    cids16[d * 16..(d + 1) * 16].copy_from_slice(&cand_ids_64[d * 64..d * 64 + 16]);
                    cvals16[d * 16..(d + 1) * 16].copy_from_slice(&unary_vals_64[d * 64..d * 64 + 16]);
                }
                let ib = unsafe { std::slice::from_raw_parts(cids16.as_ptr() as *const u8, cids16.len() * 4) };
                let vb = unsafe { std::slice::from_raw_parts(cvals16.as_ptr() as *const u8, cvals16.len() * 4) };
                dev_copy_from(&mut df2.d_cand_ids, ib, Some(s))?;
                dev_copy_from(&mut df2.d_cand_vals, vb, Some(s))?;
            }
            let eff_softcap = if df2.softcap > 0.0 { df2.softcap } else { target.cfg.final_logit_softcap };
            if use_tree {
                let tb_n = (if df2.tree_b > 0 { df2.tree_b } else { tree_nodes }).clamp(b, 32);
                unsafe {
                    ops::rad_dflash2_select_tree(
                        s,
                        df2.d_cand_ids.ptr as *const i32,
                        df2.d_cand_vals.ptr as *const f32,
                        df2.h_proj.ptr as *const f32,
                        df2.pred_cb.ptr as *const u16,
                        df2.succ_cb.ptr as *const u16,
                        df2.d_draft_toks.ptr as *mut i32,
                        df2.d_tree_parent.ptr as *mut i32,
                        df2.d_tree_depth.ptr as *mut i32,
                        df2.d_tree_anc32.ptr as *mut u32,
                        df2.d_best_b.ptr as *mut i32,
                        b as i32,
                        tb_n as i32,
                        rank as i32,
                        eff_softcap,
                        df2.evict_alpha,
                    );
                    rad_hip::hipStreamSynchronize(s);
                }
                let mut best_b_i = tb_n as i32;
                let bb_raw = unsafe { std::slice::from_raw_parts_mut(&mut best_b_i as *mut i32 as *mut u8, 4) };
                dev_copy_to_host(&df2.d_best_b, bb_raw)?;
                let n = (best_b_i as usize).clamp(2, tb_n);
                let mut tokens = vec![0i32; n];
                let mut parents = vec![0i32; n];
                let mut depths = vec![0i32; n];
                let mut anc32 = vec![0u32; n];
                dev_copy_to_host(&df2.d_draft_toks, unsafe { std::slice::from_raw_parts_mut(tokens.as_mut_ptr() as *mut u8, n * 4) })?;
                dev_copy_to_host(&df2.d_tree_parent, unsafe { std::slice::from_raw_parts_mut(parents.as_mut_ptr() as *mut u8, n * 4) })?;
                dev_copy_to_host(&df2.d_tree_depth, unsafe { std::slice::from_raw_parts_mut(depths.as_mut_ptr() as *mut u8, n * 4) })?;
                dev_copy_to_host(&df2.d_tree_anc32, unsafe { std::slice::from_raw_parts_mut(anc32.as_mut_ptr() as *mut u8, n * 4) })?;
                let anc: Vec<u64> = anc32.into_iter().map(|m| m as u64).collect();
                return Ok(UBTreeProposal { tokens, parents, depths, anc });
            } else {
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
                        df2.d_draft_toks.ptr as *mut i32,
                        df2.d_best_b.ptr as *mut i32,
                        1,
                        b as i32,
                        rank as i32,
                        eff_softcap,
                        eff_evict_alpha,
                    );
                    rad_hip::hipStreamSynchronize(s);
                }
                let mut best_b_i = b as i32;
                let bb_raw = unsafe { std::slice::from_raw_parts_mut(&mut best_b_i as *mut i32 as *mut u8, 4) };
                dev_copy_to_host(&df2.d_best_b, bb_raw)?;
                let n_prop = (best_b_i as usize).clamp(2, b);
                let n = (1 + self.gamma_ds.apply_flat(n_prop - 1, b)).min(tree_nodes.max(2));
                let mut tokens = vec![0i32; n];
                dev_copy_to_host(&df2.d_draft_toks, unsafe { std::slice::from_raw_parts_mut(tokens.as_mut_ptr() as *mut u8, n * 4) })?;
                let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
                let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
                let anc: Vec<u64> = (0..n).map(|i| (1u64 << (i + 1)) - 1).collect();
                return Ok(UBTreeProposal { tokens, parents, depths, anc });
            }
        }
        let Some(ref mut sel) = self.selector else {
            let n_pred_prop = (tree_nodes.clamp(2, b) - 1).min(depth_count);
            let n_pred = self.gamma_ds.apply_flat(n_pred_prop, b);
            let draft_toks = if let Some(toks) = target.try_lm_head_screen_sample_rows(h_pred_ptr, n_pred, None)? {
                toks
            } else {
                unsafe { rad_hip::hipStreamSynchronize(s) };
                target.lm_head_sample_dev(h_pred_ptr, n_pred, None)?
            };
            let n = 1 + draft_toks.len();
            let mut tokens = Vec::with_capacity(n);
            tokens.push(anchor_tok);
            tokens.extend_from_slice(&draft_toks);
            let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
            let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
            let anc: Vec<u64> = (0..n).map(|i| (1u64 << (i + 1)) - 1).collect();
            return Ok(UBTreeProposal { tokens, parents, depths, anc });
        };

        sel.sel_hidden_proj.matmul(s, h_pred_ptr, self.xq_buf.ptr, sel.h_gate.ptr as *mut f32, depth_count)?;
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let (unary_vals_64, cand_ids_64) = target.lm_head_topk64_dev(h_pred_ptr, depth_count)?;
        let mut gate_host = vec![0.0f32; depth_count * rank];
        let gb = unsafe { std::slice::from_raw_parts_mut(gate_host.as_mut_ptr() as *mut u8, gate_host.len() * 4) };
        dev_copy_to_host(&sel.h_gate, gb)?;

        let mut uniq_map: HashMap<i32, usize> = HashMap::with_capacity(depth_count * k + 1);
        let mut uniq_ids: Vec<i32> = Vec::with_capacity(depth_count * k + 1);
        uniq_map.insert(anchor_tok, 0);
        uniq_ids.push(anchor_tok);
        for d in 0..depth_count {
            for c in 0..k {
                let id = cand_ids_64[d * 64 + c];
                if !uniq_map.contains_key(&id) {
                    let idx = uniq_ids.len();
                    uniq_map.insert(id, idx);
                    uniq_ids.push(id);
                }
            }
        }
        let u_cnt = uniq_ids.len();
        let ub = unsafe { std::slice::from_raw_parts(uniq_ids.as_ptr() as *const u8, u_cnt * 4) };
        dev_copy_from(&mut sel.uniq_toks_dev, ub, Some(s))?;
        target.embed_tokens_into_dev_on(s, sel.uniq_toks_dev.ptr as *const i32, sel.uniq_emb.ptr as *mut f32, u_cnt)?;

        let fac_h = sel.pred_in.n_out;
        let share_q8 = matches!(sel.pred_in.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
            && matches!(sel.succ_in.fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0);
        if share_q8 {
            unsafe { ops::rad_quantize_q8_1(s, sel.uniq_emb.ptr as *const f32, self.xq_buf.ptr, n_embd_i, u_cnt as i32); }
            sel.pred_in.matmul_prequant(s, self.xq_buf.ptr, sel.uniq_emb.ptr as *const f32, sel.fac_mid.ptr as *mut f32, u_cnt)?;
            sel.succ_in.matmul_prequant(s, self.xq_buf.ptr, sel.uniq_emb.ptr as *const f32, sel.fac_mid2.ptr as *mut f32, u_cnt)?;
            unsafe {
                ops_ext::rad_llm_silu(s, sel.fac_mid.ptr as *mut f32, (u_cnt * fac_h) as i32);
                ops_ext::rad_llm_silu(s, sel.fac_mid2.ptr as *mut f32, (u_cnt * fac_h) as i32);
            }
            sel.pred_out.matmul(s, sel.fac_mid.ptr as *const f32, self.xq_buf.ptr, sel.pred_f_dev.ptr as *mut f32, u_cnt)?;
            sel.succ_out.matmul(s, sel.fac_mid2.ptr as *const f32, self.xq_buf.ptr, sel.succ_f_dev.ptr as *mut f32, u_cnt)?;
        } else {
            sel.pred_in.matmul(s, sel.uniq_emb.ptr as *const f32, self.xq_buf.ptr, sel.fac_mid.ptr as *mut f32, u_cnt)?;
            unsafe { ops_ext::rad_llm_silu(s, sel.fac_mid.ptr as *mut f32, (u_cnt * fac_h) as i32); }
            sel.pred_out.matmul(s, sel.fac_mid.ptr as *const f32, self.xq_buf.ptr, sel.pred_f_dev.ptr as *mut f32, u_cnt)?;

            sel.succ_in.matmul(s, sel.uniq_emb.ptr as *const f32, self.xq_buf.ptr, sel.fac_mid.ptr as *mut f32, u_cnt)?;
            unsafe { ops_ext::rad_llm_silu(s, sel.fac_mid.ptr as *mut f32, (u_cnt * fac_h) as i32); }
            sel.succ_out.matmul(s, sel.fac_mid.ptr as *const f32, self.xq_buf.ptr, sel.succ_f_dev.ptr as *mut f32, u_cnt)?;
        }
        unsafe { rad_hip::hipStreamSynchronize(s) };

        let mut pred_f = vec![0.0f32; u_cnt * rank];
        let mut succ_f = vec![0.0f32; u_cnt * rank];
        let pfb = unsafe { std::slice::from_raw_parts_mut(pred_f.as_mut_ptr() as *mut u8, pred_f.len() * 4) };
        let sfb = unsafe { std::slice::from_raw_parts_mut(succ_f.as_mut_ptr() as *mut u8, succ_f.len() * 4) };
        dev_copy_to_host(&sel.pred_f_dev, pfb)?;
        dev_copy_to_host(&sel.succ_f_dev, sfb)?;

        let budget = tree_nodes.clamp(2, 64) - 1;
        let width = self.supertree_width.clamp(1, k);
        let mut tokens: Vec<i32> = vec![anchor_tok];
        let mut parents: Vec<i32> = vec![-1];
        let mut depths: Vec<i32> = vec![0];
        let mut path_scores: Vec<f32> = vec![0.0f32];
        let mut frontier: Vec<usize> = vec![0];
        let mut state_vec = vec![0.0f32; rank];
        let mut row_logits = vec![0.0f32; k];

        for d in 0..depth_count {
            if frontier.is_empty() {
                break;
            }
            let alpha = sel.alpha_scales.get(d).copied().unwrap_or(1.0);
            let lam = sel.lam_scales.get(d).copied().unwrap_or(1.0);
            let g_row = &gate_host[d * rank..(d + 1) * rank];
            let mut expanded: Vec<(f32, usize, usize)> = Vec::with_capacity(frontier.len() * k);

            for (fi, &pnode) in frontier.iter().enumerate() {
                let ptok = tokens[pnode];
                let pu = uniq_map[&ptok];
                let pf = &pred_f[pu * rank..(pu + 1) * rank];
                for r in 0..rank {
                    state_vec[r] = g_row[r] * pf[r];
                }
                let mut mx = f32::NEG_INFINITY;
                for c in 0..k {
                    let cid = cand_ids_64[d * 64 + c];
                    let cu = uniq_map[&cid];
                    let sf = &succ_f[cu * rank..(cu + 1) * rank];
                    let mut d0 = 0.0f32;
                    let mut d1 = 0.0f32;
                    let mut d2 = 0.0f32;
                    let mut d3 = 0.0f32;
                    let chunks = rank & !3;
                    let mut r = 0usize;
                    while r < chunks {
                        d0 += state_vec[r] * sf[r];
                        d1 += state_vec[r + 1] * sf[r + 1];
                        d2 += state_vec[r + 2] * sf[r + 2];
                        d3 += state_vec[r + 3] * sf[r + 3];
                        r += 4;
                    }
                    let mut dot = (d0 + d1) + (d2 + d3);
                    while r < rank {
                        dot += state_vec[r] * sf[r];
                        r += 1;
                    }
                    let sc = alpha * unary_vals_64[d * 64 + c] + lam * dot;
                    row_logits[c] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut se = 0.0f32;
                for c in 0..k {
                    se += (row_logits[c] - mx).exp();
                }
                let lse = mx + se.max(1e-30).ln();
                let base_sc = path_scores[pnode];
                for c in 0..k {
                    expanded.push((base_sc + (row_logits[c] - lse), fi, c));
                }
            }
            expanded.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.1 * k + a.2).cmp(&(b.1 * k + b.2))));
            let take = width.min(expanded.len());
            let mut next_frontier = Vec::with_capacity(take);
            for &(sc, fi, c) in &expanded[..take] {
                let pnode = frontier[fi];
                tokens.push(cand_ids_64[d * 64 + c]);
                parents.push(pnode as i32);
                depths.push((d + 1) as i32);
                path_scores.push(sc);
                next_frontier.push(tokens.len() - 1);
            }
            frontier = next_frontier;
        }

        if tokens.len() - 1 > budget {
            let mut order: Vec<usize> = (1..tokens.len()).collect();
            order.sort_by(|&a, &b| {
                let sa = path_scores[a] + self.depth_bonus * (depths[a] as f32);
                let sb = path_scores[b] + self.depth_bonus * (depths[b] as f32);
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            });
            order.truncate(budget);
            order.sort_unstable();
            let mut remap = vec![-1i32; tokens.len()];
            remap[0] = 0;
            for (new_i, &old_i) in order.iter().enumerate() {
                remap[old_i] = (new_i + 1) as i32;
            }
            let mut n_toks = Vec::with_capacity(budget + 1);
            let mut n_pars = Vec::with_capacity(budget + 1);
            let mut n_deps = Vec::with_capacity(budget + 1);
            n_toks.push(tokens[0]);
            n_pars.push(-1);
            n_deps.push(0);
            for &old_i in &order {
                n_toks.push(tokens[old_i]);
                n_pars.push(remap[parents[old_i] as usize]);
                n_deps.push(depths[old_i]);
            }
            tokens = n_toks;
            parents = n_pars;
            depths = n_deps;
        }

        let n = tokens.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 1..n {
            children[parents[i] as usize].push(i);
        }
        let mut dfs_order: Vec<usize> = Vec::with_capacity(n);
        let mut stack: Vec<usize> = Vec::with_capacity(n);
        stack.push(0);
        while let Some(u) = stack.pop() {
            dfs_order.push(u);
            for &ch in children[u].iter().rev() {
                stack.push(ch);
            }
        }
        let mut remap = vec![0usize; n];
        for (new_i, &old_i) in dfs_order.iter().enumerate() {
            remap[old_i] = new_i;
        }
        let mut d_toks = Vec::with_capacity(n);
        let mut d_pars = Vec::with_capacity(n);
        let mut d_deps = Vec::with_capacity(n);
        for &old_i in &dfs_order {
            d_toks.push(tokens[old_i]);
            d_pars.push(if parents[old_i] < 0 { -1 } else { remap[parents[old_i] as usize] as i32 });
            d_deps.push(depths[old_i]);
        }
        tokens = d_toks;
        parents = d_pars;
        depths = d_deps;

        let mut anc = vec![0u64; n];
        anc[0] = 1u64;
        for i in 1..n {
            let p = parents[i] as usize;
            anc[i] = anc[p] | (1u64 << (i as u32));
        }
        Ok(UBTreeProposal { tokens, parents, depths, anc })
    }
}
