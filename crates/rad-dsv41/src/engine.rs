use anyhow::Result;
use core::ffi::c_void;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaAuxStream, CudaBuf, CudaCapturedGraph, CudaFail, CudaPinnedBuf, CudaStream};
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;
use crate::config::DeepseekV41Config;
use crate::cuda_ops;
use crate::engram::{EngramHost, EngramLayerWeights, EngramPrefetch};
use crate::mtp::{build_sam_sp_table, init_sp_ctx, ngram_draft_cfg, ngram_draft_suffix, prediction_draft_cfg, sam_probe_with_dv, sam_soft_prior_lookup, DsparkMtp, RadMarkovB1State, RadSamSpTable};
use crate::safetensors::SafetensorsIndex;
use crate::vision::Dsv41Vision;
use crate::weights::{load_raw_buf_replicated, CompressorWeights, EmbedWeights, Exl3Linear, IndexerWeights, LayerWeights};

pub const MAX_BATCH: usize = 4096;
pub const MAX_DECODE_BATCH: usize = 256;
pub const SW_SLOT_RING: usize = 4352;
pub const MAX_KV_SLOTS: usize = 4;
pub const SW_TOTAL_RING: usize = SW_SLOT_RING * MAX_KV_SLOTS;

pub(crate) fn dspark_qnorm_enabled() -> bool {
    static QNORM: OnceLock<bool> = OnceLock::new();
    *QNORM.get_or_init(|| std::env::var("RAD_DSPARK_QNORM").map(|v| v == "1").unwrap_or(false))
}

pub(crate) fn dspark_pos_shift() -> i32 {
    static PSHIFT: OnceLock<i32> = OnceLock::new();
    *PSHIFT.get_or_init(|| {
        std::env::var("RAD_DSPARK_POS_SHIFT")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0)
    })
}

pub struct KvCacheLayer {
    pub k_cache: CudaBuf,
}

pub struct CompKvSlot {
    pub layer_id: usize,
    pub weights: CompressorWeights,
    pub raw_kv: Option<CudaBuf>,
    pub raw_gate: Option<CudaBuf>,
    pub comp_kv: CudaBuf,
}

pub struct IndexKvSlot {
    pub layer_id: usize,
    #[allow(dead_code)]
    pub comp_cap: usize,
    pub weights: IndexerWeights,
    pub k_cache: Option<CudaBuf>,
}

pub struct Dsv41Engine {
    pub cfg: DeepseekV41Config,
    pub rank: usize,
    pub world: usize,
    pub max_ctx: usize,
    pub embed: EmbedWeights,
    pub final_norm: CudaBuf,
    pub head: Exl3Linear,
    pub draft_head: Option<(CudaBuf, CudaBuf)>,
    pub cert_head_norms: Option<(CudaBuf, CudaBuf)>,
    pub cert_head_lb: Option<(CudaBuf, CudaBuf)>,
    pub head_screen: Option<(CudaBuf, CudaBuf, CudaBuf)>,
    pub layers: Vec<LayerWeights>,
    pub kv_caches: Vec<KvCacheLayer>,
    pub comp_slots: Vec<CompKvSlot>,
    pub idx_slots: Vec<IndexKvSlot>,
    pub d_idx_q: CudaBuf,
    pub d_idx_w: CudaBuf,
    pub d_idx_k_tmp: CudaBuf,
    pub d_idx_topk: CudaBuf,
    pub d_idx_scores: CudaBuf,
    pub d_idx_cand_blks: Option<CudaBuf>,
    pub engram_layers: Vec<EngramLayerWeights>,
    pub engram_host: Option<EngramHost>,
    pub pending_engram: VecDeque<EngramPrefetch>,
    pub r1_engram_plan: Option<(Vec<i32>, Vec<(usize, usize)>, usize)>,
    pub d_engram_in: CudaBuf,
    pub d_engram_kv: CudaBuf,
    pub d_engram_raw: Vec<CudaBuf>,
    pub tok_history: Vec<i32>,
    pub multi_engram_ctx: Vec<[i32; 4]>,
    pub multi_histories: Vec<Vec<i32>>,
    pub mtp: Option<DsparkMtp>,
    pub vision: Option<Dsv41Vision>,
    pub d_vis_rows: Option<CudaBuf>,
    pub vis_spans: Vec<(usize, usize, usize)>,
    pub d_streams: CudaBuf,
    pub d_normed: CudaBuf,
    pub d_xrot: CudaBuf,
    pub d_z_scratch: CudaBuf,
    pub aux_stream: CudaAuxStream,
    pub d_xrot_aux: CudaBuf,
    pub d_z_aux: CudaBuf,
    pub d_kv_aux: CudaBuf,
    pub d_q_lora: CudaBuf,
    pub d_q_normed: CudaBuf,
    pub d_q: CudaBuf,
    pub d_kv: CudaBuf,
    pub d_kv_normed: CudaBuf,
    pub d_attn_out: CudaBuf,
    pub d_wo_mid: CudaBuf,
    pub d_branch_out: CudaBuf,
    pub d_h_coeff: CudaBuf,
    pub d_pre_a: CudaBuf,
    pub d_pre_b: CudaBuf,
    pub d_gate_raw: CudaBuf,
    pub d_gate_sel: CudaBuf,
    pub d_topk_ids: CudaBuf,
    pub d_topk_weights: CudaBuf,
    pub d_moe_gate: CudaBuf,
    pub d_moe_act: CudaBuf,
    pub d_moe_outs: CudaBuf,
    pub d_shared_g: CudaBuf,
    pub d_shared_out: CudaBuf,
    pub d_logits: CudaBuf,
    pub d_tok_ids: CudaBuf,
    pub d_start_pos: CudaBuf,
    pub d_multi_bases: CudaBuf,
    pub d_multi_pos: CudaBuf,
    pub d_gather_idx: CudaBuf,
    pub d_arg_vals: CudaBuf,
    pub d_arg_ids: CudaBuf,
    pub d_best_val: CudaPinnedBuf,
    pub d_best_id: CudaPinnedBuf,
    pub d_topk_vals: CudaPinnedBuf,
    pub d_topk_ids_out: CudaPinnedBuf,
    pub h_ar_buf: Vec<u16>,
    pub attn_graphs: HashMap<(usize, usize, u16, usize, usize, bool), CudaCapturedGraph>,
    pub tree_attn_graphs: HashMap<(usize, usize, usize, usize, bool), CudaCapturedGraph>,
    pub attn_multi_graphs: HashMap<(usize, usize, usize), CudaCapturedGraph>,
    pub ffn_graphs: HashMap<(usize, usize), CudaCapturedGraph>,
    pub mtp_attn_graphs: HashMap<(usize, u8, usize), CudaCapturedGraph>,
    pub mtp_ffn_graphs: HashMap<usize, CudaCapturedGraph>,
    pub mtp_prefix_attn_graphs: HashMap<(usize, usize, usize, u8, usize), CudaCapturedGraph>,
    pub mtp_prefix_ffn_graphs: HashMap<(usize, usize, usize, bool), CudaCapturedGraph>,
    pub mtp_prefix_head_graphs: HashMap<usize, CudaCapturedGraph>,
    pub mtp_multi_attn_graphs: HashMap<(usize, usize, usize), CudaCapturedGraph>,
    pub mtp_multi_ffn_graphs: HashMap<(usize, usize), CudaCapturedGraph>,
    pub mtp_multi_head_graphs: HashMap<(usize, usize), CudaCapturedGraph>,
    pub head_mtp_graphs: HashMap<(usize, usize, usize), CudaCapturedGraph>,
    pub head_topk_graphs: HashMap<(usize, usize, usize), CudaCapturedGraph>,
    pub head_multi_graphs: HashMap<(usize, usize), CudaCapturedGraph>,
    pub head_multi_topk_graphs: HashMap<(usize, usize), CudaCapturedGraph>,
    pub tree_head_graphs: HashMap<(usize, usize, usize), CudaCapturedGraph>,
    pub mega_layer_graphs: HashMap<(usize, usize, u64, usize, usize, bool), CudaCapturedGraph>,
    pub mega_tree_graphs: HashMap<(usize, usize, usize, usize, bool), CudaCapturedGraph>,
    pub mega_multi_graphs: HashMap<(usize, usize, usize), CudaCapturedGraph>,
    pub mtp_mega_graphs: HashMap<(u8, usize, bool), CudaCapturedGraph>,
    pub mtp_prefix_mega_graphs: HashMap<(usize, usize, u8, usize, bool), CudaCapturedGraph>,
    pub mtp_multi_mega_graphs: HashMap<(usize, usize, usize, bool), CudaCapturedGraph>,
    pub mtp_head_graph: Option<CudaCapturedGraph>,
    pub engram_host_rank: usize,
    pub last_draft_len: usize,
    pub last_acc: usize,
    pub dspark_blocks: usize,
    pub conf_bias: f32,
    pub ver_base_ms: f32,
    pub ver_slope_ms: f32,
    pub draft_blk_ms_ema: f32,
    pub ema_pos_acc: [f32; 16],
    pub last_draft_logits: Vec<f32>,
    pub last_draft_probs: Vec<f32>,
    pub last_fork_cands: Vec<(usize, i32, f32)>,
    pub last_fork_branches: Vec<ForkBranch>,
    pub last_blocks_drafted: usize,
    pub last_multi_p_acc: Vec<Vec<f32>>,
    pub last_multi_logits: Vec<Vec<f32>>,
    pub pos: usize,
    pub kv_slot_base: usize,
    pub kv_slot_ctx: usize,
    pub kv_raw_base: usize,
    pub dsa_slot_valid: bool,
    pub wht_scale: f32,
    pub expert_top_p: f32,
    pub expert_top_p_anchor_full: bool,
}

#[derive(Clone, Debug)]
pub struct ForkBranch {
    pub depth: usize,
    pub toks: Vec<i32>,
    pub cont_probs: Vec<f32>,
    pub margin: f32,
}

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
        }
    }
}

impl SamplingParams {
    pub fn needs_sampling(&self) -> bool {
        self.temperature > 1e-4
            || (self.repetition_penalty - 1.0).abs() > 1e-4
            || self.presence_penalty.abs() > 1e-4
            || self.frequency_penalty.abs() > 1e-4
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[allow(dead_code)]
fn uniform_f32(seed: u64) -> f32 {
    (((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) as f32
}

pub fn build_sampling_dist(
    cands: &[(f32, i32)],
    recent_ids: &[u32],
    ban_tok: Option<i32>,
    params: &SamplingParams,
) -> Vec<(i32, f32)> {
    if cands.is_empty() {
        return vec![(0, 1.0f32)];
    }
    let win_start = recent_ids.len().saturating_sub(256);
    let recent = &recent_ids[win_start..];
    let has_rep = (params.repetition_penalty - 1.0).abs() > 1e-4;
    let has_pres = params.presence_penalty.abs() > 1e-4;
    let has_freq = params.frequency_penalty.abs() > 1e-4;
    let mut scored: Vec<(f32, i32)> = Vec::with_capacity(cands.len());
    for &(v, id) in cands {
        let mut s = v;
        if has_rep || has_pres || has_freq {
            let id_u32 = id as u32;
            let mut cnt = 0usize;
            for &t in recent {
                if t == id_u32 {
                    cnt += 1;
                }
            }
            if cnt > 0 {
                if has_rep {
                    if s > 0.0 {
                        s /= params.repetition_penalty;
                    } else {
                        s *= params.repetition_penalty;
                    }
                }
                if has_pres {
                    s -= params.presence_penalty;
                }
                if has_freq {
                    s -= params.frequency_penalty * (cnt as f32);
                }
            }
        }
        if ban_tok == Some(id) {
            s -= 8.0f32;
        }
        scored.push((s, id));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if params.temperature <= 1e-4 {
        return vec![(scored[0].1, 1.0f32)];
    }
    if params.top_k > 0 && params.top_k < scored.len() {
        scored.truncate(params.top_k);
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-4);
    let max_s = scored[0].0;
    let mut probs: Vec<(f32, i32)> = Vec::with_capacity(scored.len());
    let mut sum_p = 0.0f32;
    for &(s, id) in &scored {
        let p = ((s - max_s) * inv_t).exp();
        sum_p += p;
        probs.push((p, id));
    }
    if sum_p <= 0.0 || !sum_p.is_finite() {
        return vec![(scored[0].1, 1.0f32)];
    }
    let top_p = params.top_p.clamp(1e-4, 1.0);
    let mut keep_sum = 0.0f32;
    let mut keep_n = 0usize;
    for &(p, _) in &probs {
        keep_sum += p / sum_p;
        keep_n += 1;
        if keep_sum >= top_p {
            break;
        }
    }
    keep_n = keep_n.max(1).min(probs.len());
    let total_kept: f32 = probs[..keep_n].iter().map(|&(p, _)| p).sum();
    if total_kept <= 0.0 || !total_kept.is_finite() {
        return vec![(scored[0].1, 1.0f32)];
    }
    let inv_kept = 1.0f32 / total_kept;
    probs[..keep_n].iter().map(|&(p, id)| (id, p * inv_kept)).collect()
}

pub fn sample_from_dist(dist: &[(i32, f32)], step_seed: u64) -> i32 {
    if dist.is_empty() {
        return 0;
    }
    if dist.len() == 1 {
        return dist[0].0;
    }
    let mut best_id = dist[0].0;
    let mut best_sc = f64::NEG_INFINITY;
    for &(id, p) in dist {
        if p <= 0.0 || !p.is_finite() {
            continue;
        }
        let h = splitmix64(step_seed ^ (id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let u = ((h >> 11) as f64) * (1.0 / 9007199254740992.0) + (0.5 / 9007199254740992.0);
        let g = -(-u.ln()).ln();
        let sc = (p as f64).ln() + g;
        if sc > best_sc || (sc == best_sc && id < best_id) {
            best_sc = sc;
            best_id = id;
        }
    }
    best_id
}

pub fn verify_coupled_gumbel_token(p_dist: &[(i32, f32)], draft_tok: i32, step_seed: u64) -> (bool, i32) {
    let picked = sample_from_dist(p_dist, step_seed);
    (picked == draft_tok, picked)
}

#[allow(dead_code)]
pub fn prob_in_dist(dist: &[(i32, f32)], tok: i32) -> f32 {
    for &(id, p) in dist {
        if id == tok {
            return p;
        }
    }
    0.0f32
}

#[allow(dead_code)]
pub fn sample_residual_dist(p_dist: &[(i32, f32)], q_dist: &[(i32, f32)], step_seed: u64) -> i32 {
    let mut res: Vec<(i32, f32)> = Vec::with_capacity(p_dist.len());
    let mut sum = 0.0f32;
    for &(id, p) in p_dist {
        let diff = (p - prob_in_dist(q_dist, id)).max(0.0f32);
        if diff > 0.0 {
            sum += diff;
            res.push((id, diff));
        }
    }
    if sum <= 1e-12 || !sum.is_finite() {
        return sample_from_dist(p_dist, step_seed);
    }
    let inv = 1.0f32 / sum;
    for (_, p) in &mut res {
        *p *= inv;
    }
    sample_from_dist(&res, step_seed)
}

#[allow(dead_code)]
pub fn verify_speculative_token(
    p_dist: &[(i32, f32)],
    q_dist: &[(i32, f32)],
    draft_tok: i32,
    step_seed: u64,
) -> (bool, i32) {
    if q_dist.is_empty() {
        let picked = sample_from_dist(p_dist, step_seed);
        return (picked == draft_tok, picked);
    }
    let p_d = prob_in_dist(p_dist, draft_tok);
    let q_d = prob_in_dist(q_dist, draft_tok);
    if q_d > 0.0 && (p_d >= q_d || uniform_f32(step_seed ^ 0x517cc1b727220a95) * q_d <= p_d) {
        (true, draft_tok)
    } else {
        (false, sample_residual_dist(p_dist, q_dist, step_seed ^ 0x9e3779b97f4a7c15))
    }
}

pub fn sample_from_candidates(
    cands: &[(f32, i32)],
    recent_ids: &[u32],
    ban_tok: Option<i32>,
    params: &SamplingParams,
    step_seed: u64,
) -> i32 {
    let dist = build_sampling_dist(cands, recent_ids, ban_tok, params);
    sample_from_dist(&dist, step_seed)
}

fn prefill_chunk_plan(n: usize, chunk_sz: usize) -> Vec<(usize, usize, u8)> {
    let dec_tail = 2560usize;
    let mut out = Vec::new();
    if n <= dec_tail + 2048 {
        let mut ci = 0usize;
        while ci < n {
            let ce = (ci + chunk_sz).min(n);
            out.push((ci, ce - ci, 0u8));
            ci = ce;
        }
        return out;
    }
    let tail_rem = n & 63;
    let enc_end = n - tail_rem - dec_tail;
    let mut ci = 0usize;
    while ci < enc_end {
        if enc_end - ci < 2048 && (n - ci) <= chunk_sz {
            break;
        }
        let ce = (ci + chunk_sz).min(enc_end);
        out.push((ci, ce - ci, 1u8));
        ci = ce;
    }
    while ci < n {
        let ce = (ci + chunk_sz).min(n);
        out.push((ci, ce - ci, 0u8));
        ci = ce;
    }
    out
}

impl Dsv41Engine {
    pub fn load(
        model_dir: &Path,
        overlay_path: Option<&Path>,
        engram_dir: Option<&Path>,
        max_ctx: usize,
        comm: &mut Tp2Comm,
        max_layers: Option<usize>,
        load_mtp: bool,
    ) -> Result<Self> {
        let rank = comm.rank;
        let world = comm.world_size();
        comm.set_nodelay(false);
        let cfg: DeepseekV41Config = if world > 1 && !comm.is_weights_owner() {
            let bytes = comm.recv_bytes()?;
            serde_json::from_slice(&bytes)?
        } else {
            let text = std::fs::read_to_string(model_dir.join("config.json"))?;
            if world > 1 {
                comm.send_bytes(text.as_bytes())?;
            }
            serde_json::from_str(&text)?
        };
        let tc = cfg.text_config.clone();
        let mut idx_opt = if world > 1 && !comm.is_weights_owner() {
            None
        } else {
            let mut idx = SafetensorsIndex::open(model_dir)?;
            if let Some(ov) = overlay_path {
                let n = idx.add_overlay(ov)?;
                println!("[overlay] applied {n} tensors from {}", ov.display());
            }
            Some(idx)
        };
        let is_janght = if world > 1 && !comm.is_weights_owner() {
            comm.recv_u64_slice()?[0] != 0
        } else {
            let j = idx_opt.as_ref().map(|i| i.is_janght()).unwrap_or(false);
            if world > 1 {
                comm.send_u64_slice(&[if j { 1 } else { 0 }])?;
            }
            j
        };

        let embed = EmbedWeights::load(idx_opt.as_mut(), comm)?;
        let final_norm = load_raw_buf_replicated(idx_opt.as_mut(), "norm.weight", comm)?;
        let head = Exl3Linear::load_col_shard(idx_opt.as_mut(), "head", comm)?;

        let n_layers = max_layers.unwrap_or(tc.num_hidden_layers).min(tc.num_hidden_layers);
        let mut layers = Vec::with_capacity(n_layers);
        let mut kv_caches = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(LayerWeights::load(idx_opt.as_mut(), &cfg, l, comm)?);
            if let Some(ref mut idx) = idx_opt {
                idx.evict_non_aux_shards();
            }
            kv_caches.push(KvCacheLayer {
                k_cache: CudaBuf::new(SW_TOTAL_RING * tc.head_dim * 2).map_err(CudaFail)?,
            });
            if rank == 0 && (l == 0 || (l + 1) % 5 == 0 || l + 1 == n_layers) {
                println!("[load] layer {}/{n_layers} ready (world={world})", l + 1);
                let _ = std::io::stdout().flush();
            }
        }
        let mut comp_slots = Vec::new();
        for &lid in &tc.kv_source_layer_ids {
            if lid < n_layers {
                let ratio = tc.compress_ratios.get(lid).copied().unwrap_or(1).max(1);
                let weights = CompressorWeights::load(idx_opt.as_mut(), lid, ratio, comm)?;
                let raw_kv = if ratio > 1 {
                    Some(CudaBuf::new(SW_TOTAL_RING * tc.head_dim * 2).map_err(CudaFail)?)
                } else {
                    None
                };
                let raw_gate = if ratio > 1 {
                    Some(CudaBuf::new(SW_TOTAL_RING * tc.head_dim * 2).map_err(CudaFail)?)
                } else {
                    None
                };
                let comp_cap = (max_ctx / ratio).max(1);
                let comp_kv = CudaBuf::new(comp_cap * tc.head_dim * 2).map_err(CudaFail)?;
                comp_slots.push(CompKvSlot {
                    layer_id: lid,
                    weights,
                    raw_kv,
                    raw_gate,
                    comp_kv,
                });
            }
        }
        let mut idx_slots = Vec::new();
        for &lid in &tc.index_source_layer_ids {
            if lid < n_layers {
                let ratio = tc.compress_ratios.get(lid).copied().unwrap_or(1).max(1);
                let comp_cap = (max_ctx / ratio).max(1);
                let has_kv = tc.kv_source_layer_ids.contains(&lid);
                let weights = IndexerWeights::load(idx_opt.as_mut(), lid, has_kv, comm)?;
                let k_cache = if has_kv {
                    Some(CudaBuf::new(comp_cap * tc.index_head_dim * 2).map_err(CudaFail)?)
                } else {
                    None
                };
                idx_slots.push(IndexKvSlot {
                    layer_id: lid,
                    comp_cap,
                    weights,
                    k_cache,
                });
            }
        }
        if rank == 0 && !idx_slots.is_empty() {
            println!("[load] DSA Lightning Indexer ({} layers, topk={}) ready", idx_slots.len(), tc.index_topk);
            let _ = std::io::stdout().flush();
        }
        let engram_host_rank = std::env::var("RAD_ENGRAM_HOST_RANK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
            .min(world.saturating_sub(1));
        let mut engram_layers = Vec::new();
        let engram_host = if let Some(edir) = engram_dir {
            for (tidx, &lid) in tc.engram_layer_ids.iter().enumerate() {
                if lid < n_layers {
                    engram_layers.push(EngramLayerWeights::load(idx_opt.as_mut(), lid, tidx, comm)?);
                }
            }
            if rank == engram_host_rank && !engram_layers.is_empty() {
                let tok_path = model_dir.join("tokenizer.json");
                let tok_opt = if tok_path.exists() {
                    Some(
                        tokenizers::Tokenizer::from_file(&tok_path)
                            .map_err(|e| anyhow::anyhow!("tokenizer load for engram failed: {e}"))?,
                    )
                } else {
                    None
                };
                Some(EngramHost::open(edir, tok_opt.as_ref(), tc.vocab_size, cfg.pad_token_id as usize)?)
            } else {
                None
            }
        } else {
            None
        };
        let mtp = if load_mtp && n_layers == tc.num_hidden_layers && tc.num_nextn_predict_layers > 0 {
            let m = DsparkMtp::load(idx_opt.as_mut(), &cfg, max_ctx, comm)?;
            if rank == 0 {
                println!("[load] DSpark MTP ({} layers, block={}) ready", m.layers.len(), tc.dspark_block_size);
                let _ = std::io::stdout().flush();
            }
            Some(m)
        } else {
            None
        };
        let vision = if let Some(vc) = cfg.vision_config.clone() {
            let v_opt = Dsv41Vision::load(idx_opt.as_mut(), vc, tc.hidden_size, comm)?;
            if rank == 0 {
                if let Some(ref v) = v_opt {
                    println!("[load] Vision encoder ({} ViT layers, max_tokens={}) ready", v.blocks.len(), v.cfg.max_image_tokens);
                    let _ = std::io::stdout().flush();
                }
            }
            v_opt
        } else {
            None
        };

        let d = tc.hidden_size;
        let wht_scale = 1.0f32 / 128.0f32.sqrt();
        let use_head_screen = std::env::var("RAD_NO_HEAD_SCREEN").map(|v| v != "1").unwrap_or(true);
        let use_draft_q4 = std::env::var("RAD_DRAFT_HEAD_Q4")
            .map(|v| v == "1")
            .unwrap_or_else(|_| head.is_affine());
        let use_cert_head = std::env::var("RAD_NO_CERT_HEAD").map(|v| v != "1").unwrap_or(true)
            && head.is_affine()
            && (head.k % 128) == 0
            && (head.n % 128) == 0;
        let (draft_head, cert_head_norms, cert_head_lb) = if (use_draft_q4 || use_cert_head) && !head.is_fp8() && !head.is_mxfp8() && (head.k % 128) == 0 && (head.n % 128) == 0 && (mtp.is_some() || use_cert_head) {
            let w_q4 = CudaBuf::new(head.n * (head.k / 2)).map_err(CudaFail)?;
            let s_q4 = CudaBuf::new(head.n * (head.k / 32) * 2).map_err(CudaFail)?;
            let (norms, lb) = if head.is_affine() {
                let err_l2 = CudaBuf::new(head.n * 4).map_err(CudaFail)?;
                let w_l2 = CudaBuf::new(head.n * 4).map_err(CudaFail)?;
                let lb_loc = CudaBuf::new(32 * 4).map_err(CudaFail)?;
                let lb_peer = CudaBuf::new(32 * 4).map_err(CudaFail)?;
                unsafe {
                    cuda_ops::rad_cuda_janght_affine_to_int4_g32_swz(
                        head.trellis.ptr,
                        head.suh.ptr,
                        head.svh.ptr,
                        w_q4.ptr,
                        s_q4.ptr,
                        err_l2.ptr,
                        w_l2.ptr,
                        head.n as i32,
                        head.k as i32,
                        head.affine_bits() as i32,
                        std::ptr::null_mut(),
                    );
                }
                (Some((err_l2, w_l2)), Some((lb_loc, lb_peer)))
            } else {
                unsafe {
                    cuda_ops::rad_cuda_exl3_to_int4_g32(
                        head.trellis.ptr,
                        head.suh.ptr,
                        head.svh.ptr,
                        w_q4.ptr,
                        s_q4.ptr,
                        head.k as i32,
                        head.n as i32,
                        head.bits as i32,
                        wht_scale,
                        std::ptr::null_mut(),
                    );
                }
                (None, None)
            };
            rad_cuda::sync_device().map_err(CudaFail)?;
            (Some((w_q4, s_q4)), norms, lb)
        } else {
            (None, None, None)
        };
        let sl_mode: i32 = std::env::var("RAD_DSPARK_I2_SHORTLIST")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(0);
        let want_i2_sl = sl_mode == 1;
        let head_screen = if use_head_screen && (!head.is_affine() || want_i2_sl || cert_head_norms.is_none()) && !head.is_fp8() && !head.is_mxfp8() && (head.k % 128) == 0 && (head.n % 128) == 0 {
            let w_q2 = CudaBuf::new(head.n * (head.k / 4)).map_err(CudaFail)?;
            let s_q2 = CudaBuf::new(head.n * (head.k / 64) * 2).map_err(CudaFail)?;
            let n_blks = head.n / 128;
            let meta = CudaBuf::new((32 * n_blks + 1024 + 16) * 4).map_err(CudaFail)?;
            unsafe {
                if head.is_affine() {
                    cuda_ops::rad_cuda_janght_affine_to_int2_g64(
                        head.trellis.ptr,
                        head.suh.ptr,
                        head.svh.ptr,
                        w_q2.ptr,
                        s_q2.ptr,
                        head.n as i32,
                        head.k as i32,
                        head.affine_bits() as i32,
                        std::ptr::null_mut(),
                    );
                } else {
                    cuda_ops::rad_cuda_exl3_to_int2_g64(
                        head.trellis.ptr,
                        head.suh.ptr,
                        head.svh.ptr,
                        w_q2.ptr,
                        s_q2.ptr,
                        head.k as i32,
                        head.n as i32,
                        head.bits as i32,
                        wht_scale,
                        std::ptr::null_mut(),
                    );
                }
            }
            rad_cuda::sync_device().map_err(CudaFail)?;
            Some((w_q2, s_q2, meta))
        } else {
            None
        };
        let aux_stream = CudaAuxStream::new().map_err(CudaFail)?;
        unsafe {
            cuda_ops::rad_cuda_mhc_init_ws();
            cuda_ops::rad_cuda_moe_init_meta();
            cuda_ops::rad_cuda_fp4_moe_init_meta();
            cuda_ops::rad_cuda_exl3_cublas_warmup(std::ptr::null_mut());
            if is_janght {
                cuda_ops::rad_cuda_janght_warmup(aux_stream.stream);
            }
        }
        comm.set_nodelay(true);
        let n_heads_local = tc.num_attention_heads / world;
        let groups_local = tc.o_groups / world;
        let vocab_local = tc.vocab_size / world;
        let max_head_m = MAX_DECODE_BATCH;
        let inter_local = tc.moe_intermediate_size / world;
        let z_elems = (MAX_BATCH * n_heads_local * tc.head_dim)
            .max(MAX_BATCH * tc.num_experts_per_tok * d)
            .max(max_head_m * vocab_local);
        let engram_in_bytes = if engram_layers.is_empty() { 4 } else { MAX_BATCH * 6144 * 2 };
        let engram_kv_bytes = if engram_layers.is_empty() { 4 } else { MAX_BATCH * 5 * d * 2 };

        let all_janght = layers.iter().all(|l| l.janght_moe.is_some());

        Ok(Self {
            cfg,
            rank,
            world,
            max_ctx,
            embed,
            final_norm,
            head,
            draft_head,
            cert_head_norms,
            cert_head_lb,
            head_screen,
            layers,
            kv_caches,
            comp_slots,
            idx_slots,
            d_idx_q: CudaBuf::new(MAX_BATCH * tc.index_n_heads * tc.index_head_dim * 2).map_err(CudaFail)?,
            d_idx_w: CudaBuf::new(MAX_BATCH * tc.index_n_heads * 4).map_err(CudaFail)?,
            d_idx_k_tmp: CudaBuf::new(MAX_BATCH * tc.index_head_dim * 2).map_err(CudaFail)?,
            d_idx_topk: CudaBuf::new(MAX_BATCH * tc.index_topk.max(1) * 4).map_err(CudaFail)?,
            d_idx_scores: CudaBuf::new(64 * max_ctx * 4).map_err(CudaFail)?,
            d_idx_cand_blks: if !tc.index_source_layer_ids.is_empty() && tc.candidate_topk_blocks > 0 {
                Some(CudaBuf::new(MAX_BATCH * tc.candidate_topk_blocks * 4).map_err(CudaFail)?)
            } else {
                None
            },
            engram_layers: {
                engram_layers
            },
            engram_host,
            pending_engram: VecDeque::new(),
            r1_engram_plan: None,
            d_engram_in: CudaBuf::new(engram_in_bytes).map_err(CudaFail)?,
            d_engram_kv: CudaBuf::new(engram_kv_bytes).map_err(CudaFail)?,
            d_engram_raw: (0..tc.engram_layer_ids.len())
                .map(|_| CudaBuf::new(64 * 24 * 264).map_err(CudaFail))
                .collect::<Result<Vec<_>, _>>()?,
            tok_history: Vec::with_capacity(max_ctx),
            multi_engram_ctx: Vec::new(),
            multi_histories: Vec::new(),
            mtp,
            vision,
            d_vis_rows: None,
            vis_spans: Vec::new(),
            d_streams: CudaBuf::new(MAX_BATCH * 4 * d * 2).map_err(CudaFail)?,
            d_normed: CudaBuf::new(MAX_BATCH * d * 2).map_err(CudaFail)?,
            d_xrot: CudaBuf::new(if all_janght { 16 } else { MAX_BATCH * (n_heads_local * tc.head_dim).max(3 * d) * 2 }).map_err(CudaFail)?,
            d_z_scratch: CudaBuf::new(if all_janght { 64 * 1024 * 1024 } else { z_elems * 4 }).map_err(CudaFail)?,
            aux_stream,
            d_xrot_aux: CudaBuf::new(if all_janght { 16 } else { MAX_BATCH * (3 * d) * 2 }).map_err(CudaFail)?,
            d_z_aux: CudaBuf::new(if all_janght { 16 } else { (MAX_BATCH * d * 4).max(3 * d * d * 2) }).map_err(CudaFail)?,
            d_kv_aux: CudaBuf::new(MAX_BATCH * tc.head_dim * 2).map_err(CudaFail)?,
            d_q_lora: CudaBuf::new(MAX_BATCH * tc.q_lora_rank * 2).map_err(CudaFail)?,
            d_q_normed: CudaBuf::new(MAX_BATCH * tc.q_lora_rank * 2).map_err(CudaFail)?,
            d_q: CudaBuf::new(MAX_BATCH * n_heads_local * tc.head_dim * 2).map_err(CudaFail)?,
            d_kv: CudaBuf::new(MAX_BATCH * tc.head_dim * 2).map_err(CudaFail)?,
            d_kv_normed: CudaBuf::new(MAX_BATCH * tc.head_dim * 2).map_err(CudaFail)?,
            d_attn_out: CudaBuf::new(MAX_BATCH * n_heads_local * tc.head_dim * 2).map_err(CudaFail)?,
            d_wo_mid: CudaBuf::new(MAX_BATCH * groups_local * tc.o_lora_rank * 2).map_err(CudaFail)?,
            d_branch_out: CudaBuf::new(MAX_BATCH * d * 2).map_err(CudaFail)?,
            d_h_coeff: CudaBuf::new(MAX_BATCH * 24 * 4).map_err(CudaFail)?,
            d_pre_a: CudaBuf::new(MAX_BATCH * 4 * 4).map_err(CudaFail)?,
            d_pre_b: CudaBuf::new(MAX_BATCH * 4 * 4).map_err(CudaFail)?,
            d_gate_raw: CudaBuf::new(MAX_BATCH * tc.n_routed_experts * 4).map_err(CudaFail)?,
            d_gate_sel: CudaBuf::new(MAX_BATCH * tc.n_routed_experts * 4).map_err(CudaFail)?,
            d_topk_ids: CudaBuf::new(MAX_BATCH * tc.num_experts_per_tok * 4).map_err(CudaFail)?,
            d_topk_weights: CudaBuf::new(MAX_BATCH * tc.num_experts_per_tok * 4).map_err(CudaFail)?,
            d_moe_gate: CudaBuf::new(if all_janght { 16 } else { MAX_BATCH * tc.num_experts_per_tok * inter_local * 2 }).map_err(CudaFail)?,
            d_moe_act: CudaBuf::new(MAX_BATCH * tc.num_experts_per_tok * inter_local * 2).map_err(CudaFail)?,
            d_moe_outs: CudaBuf::new(MAX_BATCH * tc.num_experts_per_tok * d * 2).map_err(CudaFail)?,
            d_shared_g: CudaBuf::new(MAX_BATCH * (tc.moe_intermediate_size / world) * 2).map_err(CudaFail)?,
            d_shared_out: CudaBuf::new(MAX_BATCH * d * 2).map_err(CudaFail)?,
            d_logits: CudaBuf::new(max_head_m * vocab_local * 2).map_err(CudaFail)?,
            d_tok_ids: CudaBuf::new((MAX_BATCH + 256) * 4).map_err(CudaFail)?,
            d_start_pos: CudaBuf::new(400).map_err(CudaFail)?,
            d_multi_bases: CudaBuf::new(MAX_BATCH * 4).map_err(CudaFail)?,
            d_multi_pos: CudaBuf::new(MAX_BATCH * 4).map_err(CudaFail)?,
            d_gather_idx: CudaBuf::new(MAX_DECODE_BATCH * 4).map_err(CudaFail)?,
            d_arg_vals: CudaBuf::new(max_head_m * 256 * 4).map_err(CudaFail)?,
            d_arg_ids: CudaBuf::new(max_head_m * 256 * 4).map_err(CudaFail)?,
            d_best_val: CudaPinnedBuf::new(max_head_m * 4).map_err(CudaFail)?,
            d_best_id: CudaPinnedBuf::new(max_head_m * 4).map_err(CudaFail)?,
            d_topk_vals: CudaPinnedBuf::new(max_head_m * 32 * 4).map_err(CudaFail)?,
            d_topk_ids_out: CudaPinnedBuf::new(max_head_m * 32 * 4).map_err(CudaFail)?,
            h_ar_buf: if comm.rdma_ptrs().is_some() { Vec::new() } else { vec![0u16; MAX_BATCH * d] },
            attn_graphs: HashMap::new(),
            tree_attn_graphs: HashMap::new(),
            attn_multi_graphs: HashMap::new(),
            ffn_graphs: HashMap::new(),
            mtp_attn_graphs: HashMap::new(),
            mtp_ffn_graphs: HashMap::new(),
            mtp_prefix_attn_graphs: HashMap::new(),
            mtp_prefix_ffn_graphs: HashMap::new(),
            mtp_prefix_head_graphs: HashMap::new(),
            mtp_multi_attn_graphs: HashMap::new(),
            mtp_multi_ffn_graphs: HashMap::new(),
            mtp_multi_head_graphs: HashMap::new(),
            head_mtp_graphs: HashMap::new(),
            head_topk_graphs: HashMap::new(),
            head_multi_graphs: HashMap::new(),
            head_multi_topk_graphs: HashMap::new(),
            tree_head_graphs: HashMap::new(),
            mega_layer_graphs: HashMap::new(),
            mega_tree_graphs: HashMap::new(),
            mega_multi_graphs: HashMap::new(),
            mtp_mega_graphs: HashMap::new(),
            mtp_prefix_mega_graphs: HashMap::new(),
            mtp_multi_mega_graphs: HashMap::new(),
            mtp_head_graph: None,
            engram_host_rank,
            last_draft_len: 1,
            last_acc: 0,
            dspark_blocks: 2,
            conf_bias: 0.0f32,
            ver_base_ms: 22.0f32,
            ver_slope_ms: 3.6f32,
            draft_blk_ms_ema: 1.6f32,
            ema_pos_acc: [0.74f32, 0.66f32, 0.60f32, 0.56f32, 0.52f32, 0.48f32, 0.46f32, 0.44f32, 0.42f32, 0.40f32, 0.38f32, 0.36f32, 0.35f32, 0.34f32, 0.33f32, 0.32f32],
            last_draft_logits: Vec::new(),
            last_draft_probs: Vec::new(),
            last_fork_cands: Vec::new(),
            last_fork_branches: Vec::new(),
            last_blocks_drafted: 1,
            last_multi_p_acc: Vec::new(),
            last_multi_logits: Vec::new(),
            pos: 0,
            kv_slot_base: 0,
            kv_slot_ctx: max_ctx,
            kv_raw_base: 0,
            dsa_slot_valid: true,
            wht_scale: 1.0f32 / 128.0f32.sqrt(),
            expert_top_p: std::env::var("RAD_DSV41_EXPERT_TOPP")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(if is_janght { 1.0f32 } else { 0.85f32 })
                .clamp(0.1f32, 1.0f32),
            expert_top_p_anchor_full: std::env::var("RAD_DSV41_EXPERT_TOPP_ANCHOR_FULL")
                .map(|v| v == "1")
                .unwrap_or(false),
        })
    }

    pub fn hfd_reset_slot(&self, slot: usize) {
        if let Some(ref mtp) = self.mtp {
            let s = slot.min(mtp.hfd_slots.saturating_sub(1));
            let vl = mtp.hfd_v_local;
            unsafe {
                let fp = (mtp.d_hfd_f.ptr as *mut u8).add(s * vl * 16 * 2) as *mut c_void;
                let bp = (mtp.d_hfd_b.ptr as *mut u8).add(s * vl * 2) as *mut c_void;
                let ap = (mtp.d_hfd_act.ptr as *mut u8).add(s * vl) as *mut c_void;
                cuda_ops::rad_cuda_hfd_reset_slot(fp, bp, ap, vl as i32, std::ptr::null_mut());
            }
        }
    }

    pub fn hfd_update_miss(&self, slot: usize, prev_tok: i32, target_tok: i32, draft_tok: i32) {
        if target_tok == draft_tok || target_tok < 0 || draft_tok < 0 {
            return;
        }
        if let Some(ref mtp) = self.mtp {
            let s = slot.min(mtp.hfd_slots.saturating_sub(1));
            let vl = mtp.hfd_v_local;
            let v_off = (self.rank * vl) as i32;
            let v_tot = self.cfg.text_config.vocab_size as i32;
            let m_rank = self.cfg.text_config.dspark_markov_rank.max(1) as i32;
            unsafe {
                let fp = (mtp.d_hfd_f.ptr as *mut u8).add(s * vl * 16 * 2) as *mut c_void;
                let bp = (mtp.d_hfd_b.ptr as *mut u8).add(s * vl * 2) as *mut c_void;
                let ap = (mtp.d_hfd_act.ptr as *mut u8).add(s * vl) as *mut c_void;
                cuda_ops::rad_cuda_hfd_pa_update_miss(
                    fp,
                    bp,
                    ap,
                    mtp.markov_embed.ptr,
                    prev_tok,
                    target_tok,
                    draft_tok,
                    v_off,
                    vl as i32,
                    v_tot,
                    m_rank,
                    1.0f32,
                    std::ptr::null_mut(),
                );
            }
        }
    }

    pub fn total_graph_count(&self) -> usize {
        self.attn_graphs.len()
            + self.tree_attn_graphs.len()
            + self.attn_multi_graphs.len()
            + self.ffn_graphs.len()
            + self.head_mtp_graphs.len()
            + self.head_topk_graphs.len()
            + self.head_multi_graphs.len()
            + self.head_multi_topk_graphs.len()
            + self.tree_head_graphs.len()
            + self.mega_layer_graphs.len()
            + self.mega_tree_graphs.len()
            + self.mega_multi_graphs.len()
            + self.mtp_mega_graphs.len()
            + self.mtp_prefix_mega_graphs.len()
            + self.mtp_multi_mega_graphs.len()
    }

    fn eff_moe_units_f(m_len: f32, batch_b: usize) -> f32 {
        if m_len <= 1.0f32 {
            return 0.0f32;
        }
        let u = (64.0f32 * (1.0f32 - (378.0f32 / 384.0f32).powf(m_len)) - 1.0f32).max(0.0f32);
        if batch_b <= 1 {
            u * 0.90f32
        } else {
            let sb = 1.0f32 + 0.03f32 * ((batch_b - 1) as f32);
            u * 0.90f32 * sb
        }
    }

    fn eff_moe_units(m_len: usize, batch_b: usize) -> f32 {
        Self::eff_moe_units_f(m_len as f32, batch_b)
    }

    pub fn est_ver_ms(&self, m_len: usize) -> f32 {
        self.est_ver_ms_batch(m_len, 1)
    }

    pub fn est_ver_ms_f(&self, m_len: f32) -> f32 {
        if m_len <= 1.0f32 {
            return self.ver_base_ms.max(16.0f32);
        }
        let u = Self::eff_moe_units_f(m_len.clamp(1.0f32, 32.0f32), 1);
        (self.ver_base_ms + self.ver_slope_ms * u).max(18.0f32)
    }

    pub fn est_ver_ms_batch(&self, m_len: usize, batch_b: usize) -> f32 {
        let bx = if batch_b > 1 { 1.0f32 * ((batch_b - 1) as f32) } else { 0.0f32 };
        if m_len <= 1 {
            return (self.ver_base_ms + bx).max(16.0f32);
        }
        let u = Self::eff_moe_units(m_len.clamp(2, 32), batch_b);
        (self.ver_base_ms + bx + self.ver_slope_ms * u).max(18.0f32)
    }

    pub fn observe_verify_ms(&mut self, m_len: usize, ver_ms: f32) {
        self.observe_verify_ms_batch(m_len, 1, ver_ms);
    }

    pub fn observe_verify_ms_batch(&mut self, m_len: usize, batch_b: usize, ver_ms: f32) {
        if m_len == 0 || m_len > 32 || !(ver_ms > 10.0f32 && ver_ms < 120.0f32) {
            return;
        }
        let bx = if batch_b > 1 { 1.0f32 * ((batch_b - 1) as f32) } else { 0.0f32 };
        let adj_ms = (ver_ms - bx).max(14.0f32);
        if m_len == 1 {
            self.ver_base_ms = (0.85f32 * self.ver_base_ms + 0.15f32 * adj_ms).clamp(14.0f32, 30.0f32);
            return;
        }
        let u = Self::eff_moe_units(m_len, batch_b);
        let pred = self.ver_base_ms + self.ver_slope_ms * u;
        let err = (adj_ms - pred).clamp(-6.0f32, 6.0f32);
        self.ver_base_ms = (self.ver_base_ms + 0.03f32 * err).clamp(14.0f32, 30.0f32);
        if m_len >= 4 {
            let obs_slope = ((adj_ms - self.ver_base_ms) / u.max(1.0f32)).clamp(1.6f32, 6.0f32);
            self.ver_slope_ms = (0.88f32 * self.ver_slope_ms + 0.12f32 * obs_slope).clamp(1.6f32, 6.0f32);
        }
    }

    pub fn observe_pos_acc(&mut self, n_verified: usize, k_acc: usize) {
        let checked = k_acc.min(n_verified).min(self.ema_pos_acc.len());
        for j in 0..checked {
            let y = if j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            self.ema_pos_acc[j] = (0.90f32 * self.ema_pos_acc[j] + 0.10f32 * y).clamp(0.05f32, 0.98f32);
        }
    }

    pub fn warm_engram_one(&self, ctx4: [i32; 4]) {
        if let Some(ref eh) = self.engram_host {
            eh.warm_table0_ctx(&[ctx4]);
        }
    }

    pub fn warm_engram_flat(&self, flat: &[i32]) {
        if flat.len() < 4 {
            return;
        }
        if let Some(ref eh) = self.engram_host {
            let n = flat.len() / 4;
            let mut ctx = Vec::with_capacity(n);
            for i in 0..n {
                ctx.push([flat[i * 4], flat[i * 4 + 1], flat[i * 4 + 2], flat[i * 4 + 3]]);
            }
            eh.warm_table0_ctx(&ctx);
        }
    }

    pub fn observe_platt_conf(&mut self, logits: &[f32], n_verified: usize, k_acc: usize) {
        let checked = k_acc.min(n_verified).min(logits.len());
        let lr = 0.08f32;
        for j in 0..checked {
            let y = if j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            let p = 1.0f32 / (1.0f32 + (-(logits[j] + self.conf_bias)).exp());
            self.conf_bias = (self.conf_bias + lr * (y - p)).clamp(-1.8f32, 2.2f32);
        }
    }

    pub(crate) unsafe fn embed_to_mhc(&self, tok_ids: *const i32, dst: *mut c_void, mi: i32, stream: CudaStream) {
        let d = self.cfg.text_config.hidden_size as i32;
        match &self.embed {
            EmbedWeights::Bf16(buf) => {
                cuda_ops::rad_cuda_embed_to_mhc_f16(buf.ptr, tok_ids, dst, mi, d, stream);
            }
            EmbedWeights::Affine { weight, scales, biases, bits } => {
                cuda_ops::rad_cuda_janght_affine_embed_to_mhc_bf16(
                    weight.ptr,
                    scales.ptr,
                    biases.ptr,
                    tok_ids,
                    dst,
                    mi,
                    d,
                    *bits as i32,
                    stream,
                );
            }
        }
    }

    unsafe fn exl3_proj_impl(
        &self,
        x: *const c_void,
        w: &Exl3Linear,
        xrot: *mut c_void,
        z_buf: *mut c_void,
        y: *mut c_void,
        m: i32,
        prerot: bool,
        add_to_y: i32,
        max_w_elems: usize,
        stream: CudaStream,
    ) {
        if w.is_f16() {
            cuda_ops::rad_cuda_dense_gemm_f16(
                x, w.trellis.ptr, y, m, w.k as i32, w.n as i32, add_to_y, stream,
            );
            return;
        }
        if w.is_mxfp8() {
            let swz_ptr = w.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4w_ptr = w.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4s_ptr = w.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            cuda_ops::rad_cuda_janght_mxfp8_gemm_f16(
                x, w.trellis.ptr, w.suh.ptr, swz_ptr, i4w_ptr, i4s_ptr,
                std::ptr::null(), y, m, w.k as i32, w.n as i32, add_to_y, 0.0f32, stream,
            );
            return;
        }
        if w.is_affine() {
            cuda_ops::rad_cuda_janght_affine_lm_head_f16(
                w.trellis.ptr, w.suh.ptr, w.svh.ptr, x, y,
                m, w.n as i32, w.k as i32, w.affine_bits() as i32, stream,
            );
            return;
        }
        if w.is_fp8() {
            let scratch = if m <= 64 || (w.k * w.n) <= max_w_elems { z_buf } else { std::ptr::null_mut() };
            cuda_ops::rad_cuda_fp8_ue8m0_gemm_f16(
                x, w.trellis.ptr, w.suh.ptr, scratch, y,
                m, w.k as i32, w.n as i32, add_to_y, stream,
            );
            return;
        }
        if m >= 128 && (w.k % 128) == 0 && (w.n % 128) == 0 && (w.k * w.n) <= max_w_elems {
            cuda_ops::rad_cuda_exl3_cublas_f16(
                x, w.trellis.ptr, if prerot { std::ptr::null() } else { w.suh.ptr }, w.svh.ptr,
                z_buf, y, m, w.k as i32, w.n as i32, w.bits as i32,
                self.wht_scale, if prerot { 0 } else { 1 }, add_to_y, stream,
            );
            return;
        }
        let x_in = if prerot {
            x
        } else {
            cuda_ops::rad_cuda_wht128_pre_mul_f16(x, w.suh.ptr, xrot, m, w.k as i32, self.wht_scale, stream);
            xrot as *const c_void
        };
        cuda_ops::rad_cuda_exl3_mma_f16(
            x_in, w.trellis.ptr, w.svh.ptr, z_buf, y, m, w.k as i32, w.n as i32, w.bits as i32, self.wht_scale, add_to_y, stream,
        );
    }

    pub(crate) fn fetch_engram_table_ring(
        &mut self,
        e_idx: usize,
        m: usize,
        cur_engram_pf: &mut Option<EngramPrefetch>,
        comm: &mut Tp2Comm,
        stream: CudaStream,
    ) -> Result<()> {
        let table_idx = self.engram_layers[e_idx].table_idx;
        let eng_bytes = m * 24 * 264;
        if self.rank == self.engram_host_rank {
            let row_buf = cur_engram_pf.as_mut().unwrap().take_table(table_idx)?;
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            let bytes = row_buf.as_bytes();
            if self.world > 1 {
                let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(bytes), bytes.len())?;
            }
            self.d_engram_raw[e_idx].copy_from(bytes, Some(stream)).map_err(CudaFail)?;
        } else {
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, eng_bytes)?;
            self.d_engram_raw[e_idx].copy_from(&row_bytes, Some(stream)).map_err(CudaFail)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn enqueue_engram_wkv_gate(
        &self,
        e_idx: usize,
        m: usize,
        comm: &Tp2Comm,
        use_ring: bool,
        stream: CudaStream,
    ) {
        self.enqueue_engram_wkv_gate_from(e_idx, self.d_attn_out.ptr, m, comm, use_ring, stream);
    }

    pub(crate) unsafe fn enqueue_engram_wkv_gate_from(
        &self,
        e_idx: usize,
        raw_ptr: *const c_void,
        m: usize,
        comm: &Tp2Comm,
        use_ring: bool,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let mi = m as i32;
        let ew = &self.engram_layers[e_idx];
        cuda_ops::rad_cuda_engram_decode_fp8_to_f16(
            raw_ptr,
            self.d_engram_in.ptr,
            (m * 24) as i32,
            stream,
        );
        if self.world == 2 && use_ring && m <= 32 && ew.wkv.is_mxfp8() && ew.wkv.n == 5 * d && (ew.wkv.n / 2) % 8 == 0 {
            if let (Some(ref i4w), Some(ref i4s), Some((rs0, rr0))) = (&ew.wkv.i4_w, &ew.wkv.i4_s, comm.rdma_ptrs_slot(0)) {
                let half_n = ew.wkv.n / 2;
                let k = ew.wkv.k;
                let w_off = if self.rank == 1 { half_n * (k / 2) } else { 0 };
                let s_off = if self.rank == 1 { half_n * (k / 32) * 2 } else { 0 };
                let w_ptr = (i4w.ptr as *const u8).add(w_off) as *const c_void;
                let s_ptr = (i4s.ptr as *const u8).add(s_off) as *const c_void;
                cuda_ops::rad_cuda_janght_mxfp8_gemm_f16(
                    self.d_engram_in.ptr,
                    ew.wkv.trellis.ptr,
                    ew.wkv.suh.ptr,
                    std::ptr::null(),
                    w_ptr,
                    s_ptr,
                    std::ptr::null(),
                    rs0,
                    mi,
                    k as i32,
                    half_n as i32,
                    0,
                    0.0f32,
                    stream,
                );
                let half_bytes = m * half_n * 2;
                comm.rdma_ring_enqueue(0, half_bytes, stream);
                let (kv_lo, kv_hi) = if self.rank == 0 {
                    (rs0 as *const c_void, rr0 as *const c_void)
                } else {
                    (rr0 as *const c_void, rs0 as *const c_void)
                };
                cuda_ops::rad_cuda_engram_gate_split_f32(
                    self.d_streams.ptr,
                    kv_lo,
                    kv_hi,
                    ew.q_weight.ptr,
                    ew.k_weight.ptr,
                    mi,
                    d as i32,
                    tc.rms_norm_eps,
                    stream,
                );
                return;
            }
        }
        self.exl3_proj(self.d_engram_in.ptr, &ew.wkv, self.d_engram_kv.ptr, mi, 0, stream);
        cuda_ops::rad_cuda_engram_gate_f32(
            self.d_streams.ptr,
            self.d_engram_kv.ptr,
            ew.q_weight.ptr,
            ew.k_weight.ptr,
            mi,
            d as i32,
            tc.rms_norm_eps,
            stream,
        );
    }

    pub(crate) unsafe fn exl3_proj(&self, x: *const c_void, w: &Exl3Linear, y: *mut c_void, m: i32, add_to_y: i32, stream: CudaStream) {
        self.exl3_proj_impl(x, w, self.d_xrot.ptr, self.d_z_scratch.ptr, y, m, false, add_to_y, self.d_z_scratch.len / 2, stream);
    }

    pub(crate) unsafe fn head_proj(&self, x: *const c_void, y: *mut c_void, m: i32, stream: CudaStream) {
        if m >= 1 && m <= 32 {
            if let Some((ref w_q2, ref s_q2, ref meta)) = self.head_screen {
                let n_blks = (self.head.n / 128) as i32;
                let top_per_m = if m <= 6 { 12 } else if m <= 16 { 8 } else { 6 };
                let max_act = (m * top_per_m).min(n_blks);
                let blk_max = meta.ptr;
                let act_ptr = (meta.ptr as *mut u8).add(32 * (n_blks as usize) * 4) as *mut c_void;
                let nact_ptr = (act_ptr as *mut u8).add(1024 * 4) as *mut c_void;
                cuda_ops::rad_cuda_int2_g64_screen_f16(
                    x, w_q2.ptr, s_q2.ptr, y, blk_max, act_ptr, nact_ptr,
                    m, self.head.k as i32, self.head.n as i32, top_per_m, max_act, stream,
                );
                if self.head.is_affine() {
                    cuda_ops::rad_cuda_janght_affine_sparse_nblks_f16(
                        self.head.trellis.ptr, self.head.suh.ptr, self.head.svh.ptr,
                        x, y, act_ptr, nact_ptr,
                        m, self.head.n as i32, self.head.k as i32,
                        self.head.affine_bits() as i32, max_act, stream,
                    );
                } else {
                    cuda_ops::rad_cuda_wht128_pre_mul_f16(x, self.head.suh.ptr, self.d_xrot.ptr, m, self.head.k as i32, self.wht_scale, stream);
                    cuda_ops::rad_cuda_exl3_mma_sparse_nblks_f16(
                        self.d_xrot.ptr, self.head.trellis.ptr, self.head.svh.ptr, y,
                        act_ptr, nact_ptr, m, self.head.k as i32, self.head.n as i32,
                        self.head.bits as i32, self.wht_scale, max_act, stream,
                    );
                }
                return;
            }
        }
        self.exl3_proj(x, &self.head, y, m, 0, stream);
    }

    pub(crate) fn draft_shortlist_mode(&self) -> i32 {
        static SL_MODE: OnceLock<i32> = OnceLock::new();
        let mode = *SL_MODE.get_or_init(|| {
            std::env::var("RAD_DSPARK_I2_SHORTLIST")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(0)
        });
        if !self.head.is_affine() {
            return 0;
        }
        if mode == 1 && self.head_screen.is_some() {
            1
        } else if mode == 2 && self.draft_head.is_some() {
            2
        } else {
            0
        }
    }

    pub(crate) fn use_draft_shortlist(&self) -> bool {
        self.draft_shortlist_mode() != 0
    }

    pub(crate) unsafe fn draft_head_proj_shortlist(
        &self,
        x: *const c_void,
        y: *mut c_void,
        sl_ids: *mut c_void,
        sl_scores: *mut c_void,
        m: i32,
        stream: CudaStream,
    ) -> bool {
        let mode = self.draft_shortlist_mode();
        if m >= 1 && m <= 32 && mode != 0 {
            if mode == 1 {
                if let Some((ref w_q2, ref s_q2, ref meta)) = self.head_screen {
                    let n_blks = (self.head.n / 128) as i32;
                    let top_per_m = 4;
                    let max_act = (m * top_per_m).min(n_blks);
                    let blk_max = meta.ptr;
                    let act_ptr = (meta.ptr as *mut u8).add(32 * (n_blks as usize) * 4) as *mut c_void;
                    let nact_ptr = (act_ptr as *mut u8).add(1024 * 4) as *mut c_void;
                    cuda_ops::rad_cuda_int2_g64_screen_f16(
                        x, w_q2.ptr, s_q2.ptr, y, blk_max, act_ptr, nact_ptr,
                        m, self.head.k as i32, self.head.n as i32, top_per_m, max_act, stream,
                    );
                    cuda_ops::rad_cuda_janght_dspark_shortlist512_f16(
                        self.head.trellis.ptr, self.head.suh.ptr, self.head.svh.ptr,
                        x, y, sl_ids, sl_scores,
                        m, self.head.n as i32, self.head.k as i32, self.head.affine_bits() as i32, stream,
                    );
                    return true;
                }
            } else if mode == 2 {
                if let Some((ref w_q4, ref s_q4)) = self.draft_head {
                    cuda_ops::rad_cuda_janght_int4_tc_head_f16(
                        x, w_q4.ptr, s_q4.ptr, y, m, self.head.k as i32, self.head.n as i32, stream,
                    );
                    cuda_ops::rad_cuda_janght_dspark_shortlist512_f16(
                        self.head.trellis.ptr, self.head.suh.ptr, self.head.svh.ptr,
                        x, y, sl_ids, sl_scores,
                        m, self.head.n as i32, self.head.k as i32, self.head.affine_bits() as i32, stream,
                    );
                    return true;
                }
            }
        }
        self.draft_head_proj(x, y, m, stream);
        false
    }

    pub(crate) unsafe fn head_proj_cert(&self, x: *const c_void, y: *mut c_void, m: i32, comm: &Tp2Comm, stream: CudaStream) {
        if m >= 1 && m <= 32 && self.head.is_affine() {
            if let (Some((ref w_q4, ref s_q4)), Some((ref err_l2, ref w_l2)), Some((ref lb_loc, ref lb_peer))) =
                (&self.draft_head, &self.cert_head_norms, &self.cert_head_lb)
            {
                let bits = self.head.affine_bits() as i32;
                cuda_ops::rad_cuda_janght_affine_cert_head_p1_f16(
                    self.head.trellis.ptr,
                    self.head.suh.ptr,
                    self.head.svh.ptr,
                    w_q4.ptr,
                    s_q4.ptr,
                    x,
                    y,
                    lb_loc.ptr,
                    m,
                    self.head.n as i32,
                    self.head.k as i32,
                    bits,
                    stream,
                );
                let peer_ptr = if self.world > 1 && comm.rdma_ring_active() {
                    let lb_bytes = ((m as usize * 4) + 15) & !15;
                    comm.rdma_ring_exchange_inline(lb_loc.ptr, lb_peer.ptr, lb_bytes, stream);
                    lb_peer.ptr as *const c_void
                } else {
                    std::ptr::null()
                };
                cuda_ops::rad_cuda_janght_affine_cert_head_p2_f16(
                    self.head.trellis.ptr,
                    self.head.suh.ptr,
                    self.head.svh.ptr,
                    err_l2.ptr,
                    w_l2.ptr,
                    x,
                    y,
                    lb_loc.ptr,
                    peer_ptr,
                    m,
                    self.head.n as i32,
                    self.head.k as i32,
                    bits,
                    stream,
                );
                return;
            }
        }
        self.head_proj(x, y, m, stream);
    }

    pub(crate) unsafe fn draft_head_proj(&self, x: *const c_void, y: *mut c_void, m: i32, stream: CudaStream) {
        if let Some((ref w_q4, ref s_q4)) = self.draft_head {
            if self.head.is_affine() {
                cuda_ops::rad_cuda_janght_int4_tc_head_f16(
                    x, w_q4.ptr, s_q4.ptr, y, m, self.head.k as i32, self.head.n as i32, stream,
                );
            } else {
                cuda_ops::rad_cuda_int4_g32_gemm_f16(
                    x, w_q4.ptr, s_q4.ptr, y, m, self.head.k as i32, self.head.n as i32, stream,
                );
            }
            return;
        }
        self.head_proj(x, y, m, stream);
    }

    pub(crate) unsafe fn exl3_proj_prerot(&self, x_rot: *const c_void, w: &Exl3Linear, y: *mut c_void, m: i32, add_to_y: i32, stream: CudaStream) {
        self.exl3_proj_impl(x_rot, w, self.d_xrot.ptr, self.d_z_scratch.ptr, y, m, true, add_to_y, self.d_z_scratch.len / 2, stream);
    }

    pub(crate) unsafe fn exl3_proj_swiglu(
        &self, x: *const c_void, w: &Exl3Linear, gate_in: *const c_void, next_suh: *const c_void,
        y: *mut c_void, m: i32, swiglu_limit: f32, stream: CudaStream,
    ) {
        if w.is_mxfp8() {
            let swz_ptr = w.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4w_ptr = w.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4s_ptr = w.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            cuda_ops::rad_cuda_janght_mxfp8_gemm_f16(
                x, w.trellis.ptr, w.suh.ptr, swz_ptr, i4w_ptr, i4s_ptr,
                gate_in, y, m, w.k as i32, w.n as i32, 0, swiglu_limit, stream,
            );
            return;
        }
        if w.is_fp8() {
            let scratch = if m <= 64 || (w.k * w.n) <= self.d_z_scratch.len / 2 { self.d_z_scratch.ptr } else { std::ptr::null_mut() };
            cuda_ops::rad_cuda_fp8_ue8m0_swiglu_f16(x, w.trellis.ptr, w.suh.ptr, scratch, gate_in, next_suh, y, m, w.k as i32, w.n as i32, self.wht_scale, swiglu_limit, stream);
            return;
        }
        if m >= 128 && (w.k % 128) == 0 && (w.n % 128) == 0 && (w.k * w.n) <= self.d_z_scratch.len / 2 {
            cuda_ops::rad_cuda_exl3_cublas_swiglu_f16(
                x, w.trellis.ptr, w.suh.ptr, w.svh.ptr, self.d_z_scratch.ptr,
                gate_in, next_suh, self.d_xrot.ptr, y, m, w.k as i32, w.n as i32,
                w.bits as i32, self.wht_scale, swiglu_limit, stream,
            );
            return;
        }
        cuda_ops::rad_cuda_wht128_pre_mul_f16(x, w.suh.ptr, self.d_xrot.ptr, m, w.k as i32, self.wht_scale, stream);
        cuda_ops::rad_cuda_exl3_mma_swiglu_f16(self.d_xrot.ptr, w.trellis.ptr, w.svh.ptr, self.d_z_scratch.ptr, gate_in, next_suh, y, m, w.k as i32, w.n as i32, w.bits as i32, self.wht_scale, swiglu_limit, stream);
    }

    pub(crate) unsafe fn exl3_proj_aux(&self, x: *const c_void, w: &Exl3Linear, y: *mut c_void, m: i32, add_to_y: i32, stream: CudaStream) {
        self.exl3_proj_impl(x, w, self.d_xrot_aux.ptr, self.d_z_aux.ptr, y, m, false, add_to_y, self.d_z_aux.len / 2, stream);
    }

    pub(crate) unsafe fn exl3_proj_prerot_aux(&self, x_rot: *const c_void, w: &Exl3Linear, y: *mut c_void, m: i32, add_to_y: i32, stream: CudaStream) {
        self.exl3_proj_impl(x_rot, w, self.d_xrot_aux.ptr, self.d_z_aux.ptr, y, m, true, add_to_y, self.d_z_aux.len / 2, stream);
    }

    pub(crate) unsafe fn exl3_proj_swiglu_aux(
        &self, x: *const c_void, w: &Exl3Linear, gate_in: *const c_void, next_suh: *const c_void,
        y: *mut c_void, m: i32, swiglu_limit: f32, stream: CudaStream,
    ) {
        if w.is_mxfp8() {
            let swz_ptr = w.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4w_ptr = w.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4s_ptr = w.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            cuda_ops::rad_cuda_janght_mxfp8_gemm_f16(
                x, w.trellis.ptr, w.suh.ptr, swz_ptr, i4w_ptr, i4s_ptr,
                gate_in, y, m, w.k as i32, w.n as i32, 0, swiglu_limit, stream,
            );
            return;
        }
        if w.is_fp8() {
            let scratch = if m <= 64 || (w.k * w.n) <= self.d_z_aux.len / 2 { self.d_z_aux.ptr } else { std::ptr::null_mut() };
            cuda_ops::rad_cuda_fp8_ue8m0_swiglu_f16(x, w.trellis.ptr, w.suh.ptr, scratch, gate_in, next_suh, y, m, w.k as i32, w.n as i32, self.wht_scale, swiglu_limit, stream);
            return;
        }
        if m >= 128 && (w.k % 128) == 0 && (w.n % 128) == 0 && (w.k * w.n) <= self.d_z_aux.len / 2 {
            cuda_ops::rad_cuda_exl3_cublas_swiglu_f16(
                x, w.trellis.ptr, w.suh.ptr, w.svh.ptr, self.d_z_aux.ptr,
                gate_in, next_suh, self.d_xrot_aux.ptr, y, m, w.k as i32, w.n as i32,
                w.bits as i32, self.wht_scale, swiglu_limit, stream,
            );
            return;
        }
        cuda_ops::rad_cuda_wht128_pre_mul_f16(x, w.suh.ptr, self.d_xrot_aux.ptr, m, w.k as i32, self.wht_scale, stream);
        cuda_ops::rad_cuda_exl3_mma_swiglu_f16(self.d_xrot_aux.ptr, w.trellis.ptr, w.svh.ptr, self.d_z_aux.ptr, gate_in, next_suh, y, m, w.k as i32, w.n as i32, w.bits as i32, self.wht_scale, swiglu_limit, stream);
    }

    pub(crate) unsafe fn shared_gu_swiglu_proj_prequant(
        &self,
        x: *const c_void,
        lw: &LayerWeights,
        y: *mut c_void,
        m: i32,
        swiglu_limit: f32,
        use_aux: bool,
        prequant_i8: bool,
        stream: CudaStream,
    ) {
        if prequant_i8 && m <= 32 && lw.shared_w1.is_mxfp8() && lw.shared_w3.is_mxfp8() {
            if let (Some(ref w1), Some(ref s1), Some(ref w3), Some(ref s3)) = (&lw.shared_w1.i4_w, &lw.shared_w1.i4_s, &lw.shared_w3.i4_w, &lw.shared_w3.i4_s) {
                if (lw.shared_w1.k & 127) == 0 && (lw.shared_w1.n & 7) == 0 {
                    cuda_ops::rad_cuda_janght_mxfp8_dual_swiglu_prequant_i8_f16(
                        w1.ptr, s1.ptr, w3.ptr, s3.ptr, y, m, lw.shared_w1.k as i32, lw.shared_w1.n as i32, swiglu_limit, stream,
                    );
                    return;
                }
            }
        }
        self.shared_gu_swiglu_proj(x, lw, y, m, swiglu_limit, use_aux, stream);
    }

    pub(crate) unsafe fn qkv_a_dual_proj_prequant(
        &self,
        x: *const c_void,
        lw: &LayerWeights,
        q_out: *mut c_void,
        kv_out: *mut c_void,
        m: i32,
        prequant_i8: bool,
        stream: CudaStream,
    ) -> bool {
        if prequant_i8 && m <= 32 && lw.wq_a.is_mxfp8() && lw.wkv.is_mxfp8() && lw.wq_a.k == lw.wkv.k {
            if let (Some(ref w1), Some(ref s1), Some(ref w2), Some(ref s2)) = (&lw.wq_a.i4_w, &lw.wq_a.i4_s, &lw.wkv.i4_w, &lw.wkv.i4_s) {
                if (lw.wq_a.k & 127) == 0 && (lw.wq_a.n & 7) == 0 && (lw.wkv.n & 7) == 0 {
                    cuda_ops::rad_cuda_janght_mxfp8_dual_proj_prequant_i8_f16(
                        w1.ptr, s1.ptr, q_out, lw.wq_a.n as i32,
                        w2.ptr, s2.ptr, kv_out, lw.wkv.n as i32,
                        m, lw.wq_a.k as i32, stream,
                    );
                    return true;
                }
            }
        }
        self.qkv_a_dual_proj(x, lw, q_out, kv_out, m, stream)
    }

    pub(crate) unsafe fn shared_gu_swiglu_proj(
        &self,
        x: *const c_void,
        lw: &LayerWeights,
        y: *mut c_void,
        m: i32,
        swiglu_limit: f32,
        use_aux: bool,
        stream: CudaStream,
    ) {
        if lw.shared_w1.is_mxfp8() && lw.shared_w3.is_mxfp8() {
            let w1 = &lw.shared_w1;
            let w3 = &lw.shared_w3;
            let swz1 = w1.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4w1 = w1.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4s1 = w1.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let swz3 = w3.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4w3 = w3.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4s3 = w3.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            cuda_ops::rad_cuda_janght_mxfp8_dual_swiglu_f16(
                x,
                w1.trellis.ptr, w1.suh.ptr, swz1, i4w1, i4s1,
                w3.trellis.ptr, w3.suh.ptr, swz3, i4w3, i4s3,
                y, m, w1.k as i32, w1.n as i32, swiglu_limit, stream,
            );
            return;
        }
        if use_aux {
            self.exl3_proj_aux(x, &lw.shared_w1, y, m, 0, stream);
            self.exl3_proj_swiglu_aux(x, &lw.shared_w3, y, lw.shared_w2.suh_or_null(), y, m, swiglu_limit, stream);
        } else {
            self.exl3_proj(x, &lw.shared_w1, y, m, 0, stream);
            self.exl3_proj_swiglu(x, &lw.shared_w3, y, lw.shared_w2.suh_or_null(), y, m, swiglu_limit, stream);
        }
    }

    pub(crate) unsafe fn qkv_a_dual_proj(
        &self,
        x: *const c_void,
        lw: &LayerWeights,
        q_out: *mut c_void,
        kv_out: *mut c_void,
        m: i32,
        stream: CudaStream,
    ) -> bool {
        if lw.wq_a.is_mxfp8() && lw.wkv.is_mxfp8() && lw.wq_a.k == lw.wkv.k {
            let w1 = &lw.wq_a;
            let w2 = &lw.wkv;
            let swz1 = w1.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4w1 = w1.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4s1 = w1.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let swz2 = w2.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4w2 = w2.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let i4s2 = w2.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            cuda_ops::rad_cuda_janght_mxfp8_dual_proj_f16(
                x,
                w1.trellis.ptr, w1.suh.ptr, swz1, i4w1, i4s1, q_out, w1.n as i32,
                w2.trellis.ptr, w2.suh.ptr, swz2, i4w2, i4s2, kv_out, w2.n as i32,
                m, w1.k as i32, stream,
            );
            return true;
        }
        false
    }

    pub(crate) unsafe fn moe_route_layer(
        &self,
        lw: &LayerWeights,
        mi: i32,
        n_experts: i32,
        top_k: i32,
        scaling_factor: f32,
        eff_top_p: f32,
        keep_first: i32,
        stream: CudaStream,
    ) {
        let d = self.cfg.text_config.hidden_size as i32;
        if mi <= 32 {
            if let (Some(ref wi8), Some(ref si8)) = (&lw.gate_w_i8, &lw.gate_s_i8) {
                cuda_ops::rad_cuda_moe_route_i8_tc_topp(
                    self.d_normed.ptr,
                    wi8.ptr,
                    si8.ptr,
                    lw.gate_bias.ptr,
                    self.d_gate_raw.ptr,
                    self.d_gate_sel.ptr,
                    self.d_topk_ids.ptr,
                    self.d_topk_weights.ptr,
                    mi,
                    n_experts,
                    d,
                    top_k,
                    scaling_factor,
                    eff_top_p,
                    keep_first,
                    stream,
                );
                return;
            }
        }
        cuda_ops::rad_cuda_moe_route_sqrtsoftplus_topp(
            self.d_normed.ptr,
            lw.gate_w.ptr,
            lw.gate_bias.ptr,
            self.d_gate_raw.ptr,
            self.d_gate_sel.ptr,
            self.d_topk_ids.ptr,
            self.d_topk_weights.ptr,
            mi,
            n_experts,
            d,
            top_k,
            scaling_factor,
            eff_top_p,
            keep_first,
            stream,
        );
    }

    pub(crate) unsafe fn q_norm_and_proj(
        &self,
        q_in: *const c_void,
        norm_w: *const c_void,
        wq_b: &Exl3Linear,
        q_out: *mut c_void,
        mi: i32,
        stream: CudaStream,
    ) {
        let eps = self.cfg.text_config.rms_norm_eps;
        if mi <= 32 && wq_b.is_mxfp8() && (wq_b.k & 127) == 0 && (wq_b.n & 7) == 0 {
            if let (Some(ref wi4), Some(ref si4)) = (&wq_b.i4_w, &wq_b.i4_s) {
                cuda_ops::rad_cuda_rms_norm_bf16w_i8_f16(q_in, norm_w, self.d_q_normed.ptr, mi, wq_b.k as i32, eps, stream);
                cuda_ops::rad_cuda_janght_mxfp8_gemm_prequant_i8_f16(
                    wi4.ptr, si4.ptr, std::ptr::null(), q_out, mi, wq_b.k as i32, wq_b.n as i32, 0, 0.0f32, stream,
                );
                return;
            }
        }
        if wq_b.is_fp8() || wq_b.is_mxfp8() || wq_b.is_f16() || wq_b.is_affine() {
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(q_in, norm_w, self.d_q_normed.ptr, mi, wq_b.k as i32, eps, stream);
            self.exl3_proj(self.d_q_normed.ptr, wq_b, q_out, mi, 0, stream);
        } else {
            cuda_ops::rad_cuda_rms_norm_bf16w_wht128_f16(q_in, norm_w, wq_b.suh.ptr, self.d_xrot.ptr, mi, wq_b.k as i32, eps, self.wht_scale, stream);
            self.exl3_proj_prerot(self.d_xrot.ptr, wq_b, q_out, mi, 0, stream);
        }
    }

    pub(crate) unsafe fn wo_ab_proj(&self, lw: &LayerWeights, branch_dst: *mut c_void, mi: i32, stream: CudaStream) {
        let groups_local = lw.wo_a_slices.len() as i32;
        let s0 = &lw.wo_a_slices[0];
        let fuse_rot = mi < 128 && !s0.is_fp8() && !s0.is_mxfp8() && !lw.wo_b.is_fp8() && !lw.wo_b.is_mxfp8() && !lw.wo_b.is_f16() && (s0.n % 128) == 0;
        if s0.is_mxfp8() {
            cuda_ops::rad_cuda_janght_mxfp8_batched_group_f16(
                self.d_attn_out.ptr,
                lw.wo_a_mxfp8_w.as_ptr(),
                lw.wo_a_mxfp8_sc.as_ptr(),
                lw.wo_a_mxfp8_swz.as_ptr(),
                lw.wo_a_mxfp8_i4w.as_ptr(),
                lw.wo_a_mxfp8_i4s.as_ptr(),
                self.d_z_scratch.ptr,
                self.d_wo_mid.ptr,
                mi,
                groups_local,
                s0.k as i32,
                s0.n as i32,
                stream,
            );
        } else if s0.is_fp8() {
            let scratch = if (lw.wo_a_slices.len() * s0.k * s0.n) <= 33_554_432 { self.d_z_scratch.ptr } else { std::ptr::null_mut() };
            cuda_ops::rad_cuda_fp8_ue8m0_batched_group_f16(
                self.d_attn_out.ptr, lw.d_wo_a_trel.ptr as *const *const c_void, lw.d_wo_a_suh.ptr as *const *const c_void,
                scratch, self.d_wo_mid.ptr,
                mi, groups_local, s0.k as i32, s0.n as i32, stream,
            );
        } else if mi >= 128 && (s0.k % 128) == 0 && (s0.n % 128) == 0 {
            cuda_ops::rad_cuda_exl3_batched_group_cublas_f16(
                self.d_attn_out.ptr,
                lw.d_wo_a_trel.ptr as *const *const c_void,
                lw.d_wo_a_suh.ptr as *const *const c_void,
                lw.d_wo_a_svh.ptr as *const *const c_void,
                self.d_z_scratch.ptr,
                self.d_wo_mid.ptr,
                mi,
                groups_local,
                s0.k as i32,
                s0.n as i32,
                s0.bits as i32,
                self.wht_scale,
                stream,
            );
        } else {
            cuda_ops::rad_cuda_exl3_batched_group_mma_f16(
                self.d_attn_out.ptr,
                lw.d_wo_a_trel.ptr as *const *const c_void,
                lw.d_wo_a_suh.ptr as *const *const c_void,
                lw.d_wo_a_svh.ptr as *const *const c_void,
                if fuse_rot { lw.wo_b.suh_or_null() } else { std::ptr::null() },
                self.d_z_scratch.ptr,
                self.d_wo_mid.ptr,
                self.d_xrot.ptr,
                mi,
                groups_local,
                s0.k as i32,
                s0.n as i32,
                s0.bits as i32,
                self.wht_scale,
                stream,
            );
        }
        if fuse_rot {
            self.exl3_proj_prerot(self.d_wo_mid.ptr, &lw.wo_b, branch_dst, mi, 0, stream);
        } else {
            self.exl3_proj(self.d_wo_mid.ptr, &lw.wo_b, branch_dst, mi, 0, stream);
        }
    }

    pub(crate) unsafe fn moe_experts_and_combine(
        &self,
        lw: &LayerWeights,
        tk: i32,
        mi: i32,
        join_aux: bool,
        branch_dst: *mut c_void,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size as i32;
        let exp_start = lw.expert_start as i32;
        let n_local = lw.n_local_experts as i32;
        if let Some(ref jm) = lw.janght_moe {
            let wait_ev = if join_aux {
                self.aux_stream.record_join_event()
            } else {
                std::ptr::null_mut()
            };
            cuda_ops::rad_cuda_janght_moe_forward_ev_f16(
                self.d_normed.ptr,
                self.d_topk_ids.ptr as *const i32,
                self.d_topk_weights.ptr as *const f32,
                self.d_shared_out.ptr as *const c_void,
                self.d_moe_gate.ptr,
                self.d_moe_act.ptr,
                self.d_moe_outs.ptr,
                branch_dst,
                mi,
                jm.e_cnt as i32,
                tk,
                jm.k_gu as i32,
                jm.i_rank as i32,
                tc.swiglu_limit,
                jm.gu_bits_x2 as i32,
                jm.g_packed.ptr,
                jm.g_scale.ptr,
                jm.g_su.ptr,
                jm.g_ocol.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                jm.g_wout.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                jm.g_nout as i32,
                jm.u_packed.ptr,
                jm.u_scale.ptr,
                jm.u_ocol.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                jm.u_wout.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                jm.u_nout as i32,
                if jm.dn_is_jangh { 1 } else { 0 },
                jm.dn_param as i32,
                jm.d_packed.ptr,
                jm.d_scale.ptr,
                jm.d_su.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                jm.d_cs.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                jm.d_ocol.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                jm.d_wout.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                jm.d_nout as i32,
                wait_ev,
                stream,
            );
            return;
        }
        self.moe_experts_proj(lw, tk, mi, stream);
        if join_aux {
            self.aux_stream.join(stream);
        }
        cuda_ops::rad_cuda_moe_weighted_sum_f16(
            self.d_moe_outs.ptr,
            self.d_topk_weights.ptr as *const f32,
            self.d_topk_ids.ptr as *const i32,
            self.d_shared_out.ptr,
            branch_dst,
            mi,
            tk,
            d,
            exp_start,
            n_local,
            stream,
        );
    }

    pub(crate) unsafe fn moe_experts_proj(&self, lw: &LayerWeights, tk: i32, mi: i32, stream: CudaStream) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size as i32;
        let inter = lw.w1_slab.n_dim as i32;
        let exp_start = lw.expert_start as i32;
        let n_local = lw.n_local_experts as i32;
        if lw.w1_slab.bits == 1 {
            cuda_ops::rad_cuda_fp4_ue8m0_moe_w13_f16(
                self.d_normed.ptr,
                lw.w1_slab.d_trel.ptr as *const *const c_void,
                lw.w1_slab.d_suh.ptr as *const *const c_void,
                lw.w3_slab.d_trel.ptr as *const *const c_void,
                lw.w3_slab.d_suh.ptr as *const *const c_void,
                self.d_topk_ids.ptr as *const i32,
                self.d_moe_gate.ptr,
                self.d_moe_act.ptr,
                tk, mi, d, inter, tc.swiglu_limit, exp_start, n_local, stream,
            );
            cuda_ops::rad_cuda_fp4_ue8m0_moe_w2_reuse_f16(
                self.d_moe_act.ptr,
                lw.w2_slab.d_trel.ptr as *const *const c_void,
                lw.w2_slab.d_suh.ptr as *const *const c_void,
                self.d_topk_ids.ptr as *const i32,
                self.d_moe_outs.ptr,
                tk, mi, inter, d, exp_start, n_local, stream,
            );
        } else {
            let bits = lw.w1_slab.bits as i32;
            let bits2 = lw.w2_slab.bits as i32;
            let bits3 = lw.w3_slab.bits as i32;
            cuda_ops::rad_cuda_exl3_moe_mma_w13_f16(
                self.d_normed.ptr,
                lw.w1_slab.d_trel.ptr as *const *const c_void,
                lw.w1_slab.d_suh.ptr as *const *const c_void,
                lw.w1_slab.d_svh.ptr as *const *const c_void,
                lw.w3_slab.d_trel.ptr as *const *const c_void,
                lw.w3_slab.d_suh.ptr as *const *const c_void,
                lw.w3_slab.d_svh.ptr as *const *const c_void,
                lw.w2_slab.d_suh.ptr as *const *const c_void,
                self.d_topk_ids.ptr as *const i32,
                self.d_z_scratch.ptr,
                self.d_moe_gate.ptr,
                self.d_moe_act.ptr,
                self.d_moe_outs.ptr,
                tk, mi, d, inter, bits, bits3, self.wht_scale, tc.swiglu_limit, exp_start, n_local, stream,
            );
            cuda_ops::rad_cuda_exl3_moe_mma_f16(
                self.d_moe_act.ptr,
                lw.w2_slab.d_trel.ptr as *const *const c_void,
                std::ptr::null(),
                lw.w2_slab.d_svh.ptr as *const *const c_void,
                std::ptr::null(),
                self.d_topk_ids.ptr as *const i32,
                self.d_z_scratch.ptr,
                std::ptr::null(),
                self.d_moe_outs.ptr,
                self.d_moe_gate.ptr,
                tk, mi, inter, d, bits2, self.wht_scale, tc.swiglu_limit, 1, exp_start, n_local, 1, stream,
            );
        }
    }

    unsafe fn enqueue_qkv_proj(
        &self,
        l: usize,
        mi: i32,
        start_pos: i32,
        d_sp: *const i32,
        r_theta: f32,
        r_orig: i32,
        prequant_i8: bool,
        rsqrt_ready: bool,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let n_heads_local = tc.num_attention_heads / self.world;
        let lw = &self.layers[l];
        let aux = self.aux_stream.stream;
        let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
        if l > 0 && !has_engram {
            let dual_ok = self.qkv_a_dual_proj_prequant(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, prequant_i8, stream);
            self.aux_stream.fork(stream);
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tc.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        self.d_streams.ptr,
                        mtp.d_taps_f16.ptr,
                        mi,
                        d as i32,
                        (3 * d) as i32,
                        (slot * d) as i32,
                        aux,
                    );
                }
            }
            if mi < 128 {
                if rsqrt_ready {
                    cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(
                        self.d_streams.ptr,
                        lw.hc_attn_fn.ptr,
                        lw.hc_attn_base.ptr,
                        lw.hc_attn_scale.ptr,
                        self.d_h_coeff.ptr,
                        self.d_pre_a.ptr,
                        mi,
                        d as i32,
                        tc.rms_norm_eps,
                        tc.hc_eps,
                        aux,
                    );
                } else {
                    cuda_ops::rad_cuda_mhc_coeff_proj_only(
                        self.d_streams.ptr,
                        lw.hc_attn_fn.ptr,
                        lw.hc_attn_base.ptr,
                        lw.hc_attn_scale.ptr,
                        self.d_h_coeff.ptr,
                        self.d_pre_a.ptr,
                        mi,
                        d as i32,
                        tc.rms_norm_eps,
                        tc.hc_eps,
                        aux,
                    );
                }
            }
            if !dual_ok {
                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            }
            let k_ptr = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                self.d_kv.ptr, lw.kv_norm.ptr, k_ptr,
                mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                r_theta, r_orig, tc.rms_norm_eps, aux,
            );
            if !dual_ok {
                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, mi, stream);
            cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, std::ptr::null_mut(), mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, r_theta, r_orig, 1.0f32, stream);
            self.aux_stream.join(stream);
        } else {
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tc.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        self.d_streams.ptr,
                        mtp.d_taps_f16.ptr,
                        mi,
                        d as i32,
                        (3 * d) as i32,
                        (slot * d) as i32,
                        stream,
                    );
                }
            }
            let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(
                self.d_streams.ptr,
                lw.hc_attn_fn.ptr,
                lw.hc_attn_base.ptr,
                lw.hc_attn_scale.ptr,
                prev_pre,
                lw.attn_norm.ptr,
                self.d_h_coeff.ptr,
                self.d_pre_a.ptr,
                self.d_normed.ptr,
                mi,
                d as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                stream,
            );
            let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, stream);
            self.aux_stream.fork(stream);
            if !dual_ok {
                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            }
            let k_ptr = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                self.d_kv.ptr, lw.kv_norm.ptr, k_ptr,
                mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                r_theta, r_orig, tc.rms_norm_eps, aux,
            );
            if !dual_ok {
                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, mi, stream);
            cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, std::ptr::null_mut(), mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, r_theta, r_orig, 1.0f32, stream);
            self.aux_stream.join(stream);
        }
    }

    pub(crate) unsafe fn enqueue_wo_proj(&self, l: usize, m: usize, branch_dst: *mut c_void, stream: CudaStream) {
        let mi = m as i32;
        let lw = &self.layers[l];
        self.wo_ab_proj(lw, branch_dst, mi, stream);
    }

    unsafe fn enqueue_qkv_proj_tree(
        &self,
        l: usize,
        mi: i32,
        start_pos: i32,
        d_sp: *const i32,
        main_len: i32,
        fork_depth: i32,
        r_theta: f32,
        r_orig: i32,
        prequant_i8: bool,
        rsqrt_ready: bool,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let n_heads_local = tc.num_attention_heads / self.world;
        let lw = &self.layers[l];
        let aux = self.aux_stream.stream;
        let pre_normed = l > 0 && !self.engram_layers.iter().any(|e| e.layer_id == l);
        if pre_normed {
            let dual_ok = self.qkv_a_dual_proj_prequant(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, prequant_i8, stream);
            self.aux_stream.fork(stream);
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tc.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        self.d_streams.ptr,
                        mtp.d_taps_f16.ptr,
                        mi,
                        d as i32,
                        (3 * d) as i32,
                        (slot * d) as i32,
                        aux,
                    );
                }
            }
            if rsqrt_ready {
                cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(
                    self.d_streams.ptr,
                    lw.hc_attn_fn.ptr,
                    lw.hc_attn_base.ptr,
                    lw.hc_attn_scale.ptr,
                    self.d_h_coeff.ptr,
                    self.d_pre_a.ptr,
                    mi,
                    d as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    aux,
                );
            } else {
                cuda_ops::rad_cuda_mhc_coeff_proj_only(
                    self.d_streams.ptr,
                    lw.hc_attn_fn.ptr,
                    lw.hc_attn_base.ptr,
                    lw.hc_attn_scale.ptr,
                    self.d_h_coeff.ptr,
                    self.d_pre_a.ptr,
                    mi,
                    d as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    aux,
                );
            }
            if !dual_ok {
                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            }
            let k_ptr = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
            cuda_ops::rad_cuda_rope_yarn_tree_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, aux);
            cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, k_ptr, k_ptr, mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, aux);
            if !dual_ok {
                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, mi, stream);
            cuda_ops::rad_cuda_rope_yarn_tree_f16(self.d_q.ptr, std::ptr::null_mut(), mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, stream);
            self.aux_stream.join(stream);
        } else {
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tc.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        self.d_streams.ptr,
                        mtp.d_taps_f16.ptr,
                        mi,
                        d as i32,
                        (3 * d) as i32,
                        (slot * d) as i32,
                        stream,
                    );
                }
            }
            let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(
                self.d_streams.ptr,
                lw.hc_attn_fn.ptr,
                lw.hc_attn_base.ptr,
                lw.hc_attn_scale.ptr,
                prev_pre,
                lw.attn_norm.ptr,
                self.d_h_coeff.ptr,
                self.d_pre_a.ptr,
                self.d_normed.ptr,
                mi,
                d as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                stream,
            );
            let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, stream);
            self.aux_stream.fork(stream);
            if !dual_ok {
                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            }
            let k_ptr = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
            cuda_ops::rad_cuda_rope_yarn_tree_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, aux);
            cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, k_ptr, k_ptr, mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, aux);
            if !dual_ok {
                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, mi, stream);
            cuda_ops::rad_cuda_rope_yarn_tree_f16(self.d_q.ptr, std::ptr::null_mut(), mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, stream);
            self.aux_stream.join(stream);
        }
    }

    unsafe fn enqueue_attn_half_tree(
        &self,
        l: usize,
        m: usize,
        start_pos: i32,
        d_sp: *const i32,
        main_len: i32,
        fork_depth: i32,
        prev_mix: Option<(*const c_void, *const c_void)>,
        branch_dst: *mut c_void,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let mi = m as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let lw = &self.layers[l];
        let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
        let fuse_attn_i8 = prev_mix.is_some()
            && mi <= 32
            && (d & 31) == 0
            && l > 0
            && !has_engram
            && lw.wq_a.is_mxfp8()
            && lw.wq_a.i4_w.is_some()
            && lw.wkv.is_mxfp8()
            && lw.wkv.i4_w.is_some();
        if let Some((b_self_p, b_peer_p)) = prev_mix {
            if fuse_attn_i8 {
                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                    self.d_streams.ptr,
                    b_self_p,
                    b_peer_p,
                    self.d_h_coeff.ptr as *const f32,
                    self.d_pre_b.ptr,
                    lw.attn_norm.ptr,
                    self.d_normed.ptr,
                    self.d_pre_a.ptr,
                    mi,
                    d as i32,
                    tc.hc_sinkhorn_iters as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    stream,
                    stream,
                );
            } else {
                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                    self.d_streams.ptr,
                    b_self_p,
                    b_peer_p,
                    self.d_h_coeff.ptr as *const f32,
                    self.d_pre_b.ptr,
                    lw.attn_norm.ptr,
                    self.d_normed.ptr,
                    mi,
                    d as i32,
                    tc.hc_sinkhorn_iters as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    stream,
                );
            }
        }
        let is_comp = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
        let (r_theta, r_orig) = if is_comp {
            (tc.compress_rope_theta, tc.rope_scaling.original_max_position_embeddings as i32)
        } else {
            (tc.rope_theta, 0)
        };
        self.enqueue_qkv_proj_tree(l, mi, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, fuse_attn_i8, fuse_attn_i8, stream);
        if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == l) {
            let ratio = self.comp_slots[cs_idx].weights.ratio;
            let raw_off = self.kv_raw_base * tc.head_dim * 2;
            let cmp_off = (self.kv_slot_base / ratio) * tc.head_dim * 2;
            let cmp_dst = (self.comp_slots[cs_idx].comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
            self.exl3_proj(self.d_normed.ptr, &self.comp_slots[cs_idx].weights.wkv, self.d_kv.ptr, mi, 0, stream);
            if ratio == 1 {
                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, self.comp_slots[cs_idx].weights.norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
                cuda_ops::rad_cuda_rope_yarn_tree_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, stream);
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, cmp_dst, cmp_dst, mi, start_pos, d_sp, self.kv_slot_ctx as i32, tc.head_dim as i32, stream);
            } else if let (Some(ref rk), Some(ref wg), Some(ref rg)) = (&self.comp_slots[cs_idx].raw_kv, &self.comp_slots[cs_idx].weights.wgate, &self.comp_slots[cs_idx].raw_gate) {
                let raw_dst = (rk.ptr as *mut u8).add(raw_off) as *mut c_void;
                let rg_dst = (rg.ptr as *mut u8).add(raw_off) as *mut c_void;
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, raw_dst, raw_dst, mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                self.exl3_proj(self.d_normed.ptr, wg, self.d_kv.ptr, mi, 0, stream);
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, rg_dst, rg_dst, mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                let (c_start, n_pairs) = if !d_sp.is_null() {
                    (0, (mi + 1) / 2 + 1)
                } else {
                    let cs = start_pos / 2;
                    let ce = (start_pos + mi) / 2;
                    (cs, ce - cs)
                };
                if n_pairs > 0 {
                    cuda_ops::rad_cuda_csa2_compress_pair_f16(
                        raw_dst,
                        rg_dst,
                        self.comp_slots[cs_idx].weights.norm.ptr,
                        cmp_dst,
                        c_start,
                        n_pairs,
                        d_sp,
                        mi,
                        SW_SLOT_RING as i32,
                        tc.head_dim as i32,
                        tc.qk_rope_head_dim as i32,
                        r_theta,
                        r_orig,
                        tc.rms_norm_eps,
                        stream,
                    );
                }
            }
        }
        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
        let sw = tc.sliding_window as i32;
        let (comp_ptr, comp_ratio, comp_cap) = if is_comp {
            if let Some(cs) = self.comp_slots.iter().rfind(|s| s.layer_id <= l) {
                let r = cs.weights.ratio as i32;
                let cp = (cs.comp_kv.ptr as *const u8).add((self.kv_slot_base / cs.weights.ratio) * tc.head_dim * 2) as *const c_void;
                (cp, r, (self.kv_slot_ctx / cs.weights.ratio).max(1) as i32)
            } else {
                (std::ptr::null(), 0, 1)
            }
        } else {
            (std::ptr::null(), 0, 1)
        };
        if is_comp && !comp_ptr.is_null() && self.dsa_slot_valid {
            if let Some(is_idx) = self.idx_slots.iter().position(|s| s.layer_id == l) {
                let islot = &self.idx_slots[is_idx];
                let idx_k_off = (self.kv_slot_base / (comp_ratio as usize)) * tc.index_head_dim * 2;
                let idx_slot_cap = (self.kv_slot_ctx / (comp_ratio as usize)).max(1) as i32;
                if let (Some(ref wk), Some(ref k_norm), Some(ref kc)) = (&islot.weights.wk, &islot.weights.k_norm, &islot.k_cache) {
                    let kc_slot = (kc.ptr as *mut u8).add(idx_k_off) as *mut c_void;
                    if comp_ratio == 1 {
                        cuda_ops::rad_cuda_idx_gather_comp_new_f16(
                            comp_ptr,
                            self.d_kv_aux.ptr,
                            if d_sp.is_null() { start_pos } else { 0 },
                            mi,
                            d_sp,
                            mi,
                            1,
                            comp_cap,
                            stream,
                        );
                        self.exl3_proj(self.d_kv_aux.ptr, wk, self.d_idx_k_tmp.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_idx_k_tmp.ptr, k_norm.ptr, self.d_idx_k_tmp.ptr, mi, tc.index_head_dim as i32, tc.rms_norm_eps, stream);
                        cuda_ops::rad_cuda_rope_yarn_tree_f16(std::ptr::null_mut(), self.d_idx_k_tmp.ptr, mi, 0, 1, tc.index_head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, stream);
                        cuda_ops::rad_cuda_kv_scatter_f16(self.d_idx_k_tmp.ptr, self.d_idx_k_tmp.ptr, kc_slot, kc_slot, mi, start_pos, d_sp, idx_slot_cap, tc.index_head_dim as i32, stream);
                    } else {
                        let (c_start, n_new) = if !d_sp.is_null() {
                            (0, (mi + 1) / 2 + 1)
                        } else {
                            let cs = start_pos / comp_ratio;
                            let ce = (start_pos + mi) / comp_ratio;
                            (cs, ce - cs)
                        };
                        if n_new > 0 {
                            cuda_ops::rad_cuda_idx_gather_comp_new_f16(
                                comp_ptr,
                                self.d_kv_aux.ptr,
                                c_start,
                                n_new,
                                d_sp,
                                mi,
                                comp_ratio,
                                comp_cap,
                                stream,
                            );
                            self.exl3_proj(self.d_kv_aux.ptr, wk, self.d_idx_k_tmp.ptr, n_new, 0, stream);
                            cuda_ops::rad_cuda_idx_k_norm_rope_scatter_f16(
                                self.d_idx_k_tmp.ptr,
                                k_norm.ptr,
                                kc_slot,
                                c_start,
                                n_new,
                                d_sp,
                                mi,
                                comp_ratio,
                                idx_slot_cap,
                                tc.qk_rope_head_dim as i32,
                                r_theta,
                                r_orig,
                                tc.rms_norm_eps,
                                stream,
                            );
                        }
                    }
                }
            }
        }
        let k_ptr = (self.kv_caches[l].k_cache.ptr as *const u8).add(self.kv_raw_base * tc.head_dim * 2) as *const c_void;
        cuda_ops::rad_cuda_mqa_attn_sink_causal_tree_f16(
            self.d_q.ptr,
            k_ptr,
            comp_ptr,
            sink_ptr,
            self.d_attn_out.ptr,
            mi,
            n_heads_local as i32,
            start_pos,
            d_sp,
            main_len,
            fork_depth,
            self.kv_slot_ctx as i32,
            SW_SLOT_RING as i32,
            sw,
            comp_ratio,
            attn_scale,
            tc.qk_rope_head_dim as i32,
            r_theta,
            r_orig,
            stream,
        );
        self.enqueue_wo_proj(l, m, branch_dst, stream);
    }

    unsafe fn enqueue_attn_half(
        &self,
        l: usize,
        m: usize,
        start_pos: i32,
        d_sp: *const i32,
        prev_mix: Option<(*const c_void, *const c_void)>,
        branch_dst: *mut c_void,
        use_dsa: bool,
        n_comp_grid: i32,
        comm_opt: Option<&mut Tp2Comm>,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let mi = m as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let lw = &self.layers[l];
        let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
        let fuse_attn_i8 = prev_mix.is_some()
            && mi <= 32
            && (d & 31) == 0
            && l > 0
            && !has_engram
            && lw.wq_a.is_mxfp8()
            && lw.wq_a.i4_w.is_some()
            && lw.wkv.is_mxfp8()
            && lw.wkv.i4_w.is_some();
        if let Some((b_self_p, b_peer_p)) = prev_mix {
            if fuse_attn_i8 {
                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                    self.d_streams.ptr,
                    b_self_p,
                    b_peer_p,
                    self.d_h_coeff.ptr as *const f32,
                    self.d_pre_b.ptr,
                    lw.attn_norm.ptr,
                    self.d_normed.ptr,
                    self.d_pre_a.ptr,
                    mi,
                    d as i32,
                    tc.hc_sinkhorn_iters as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    stream,
                    stream,
                );
            } else {
                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                    self.d_streams.ptr,
                    b_self_p,
                    b_peer_p,
                    self.d_h_coeff.ptr as *const f32,
                    self.d_pre_b.ptr,
                    lw.attn_norm.ptr,
                    self.d_normed.ptr,
                    mi,
                    d as i32,
                    tc.hc_sinkhorn_iters as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    stream,
                );
            }
        }
        let is_comp = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
        let (r_theta, r_orig) = if is_comp {
            (tc.compress_rope_theta, tc.rope_scaling.original_max_position_embeddings as i32)
        } else {
            (tc.rope_theta, 0)
        };
        self.enqueue_qkv_proj(l, mi, start_pos, d_sp, r_theta, r_orig, fuse_attn_i8, fuse_attn_i8, stream);
        if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == l) {
            let ratio = self.comp_slots[cs_idx].weights.ratio;
            let raw_off = self.kv_raw_base * tc.head_dim * 2;
            let cmp_off = (self.kv_slot_base / ratio) * tc.head_dim * 2;
            let cmp_dst = (self.comp_slots[cs_idx].comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
            self.exl3_proj(self.d_normed.ptr, &self.comp_slots[cs_idx].weights.wkv, self.d_kv.ptr, mi, 0, stream);
            if ratio == 1 {
                cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                    self.d_kv.ptr, self.comp_slots[cs_idx].weights.norm.ptr, cmp_dst,
                    mi, start_pos, d_sp, self.kv_slot_ctx as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                    r_theta, r_orig, tc.rms_norm_eps, stream,
                );
            } else if let (Some(ref rk), Some(ref wg), Some(ref rg)) = (&self.comp_slots[cs_idx].raw_kv, &self.comp_slots[cs_idx].weights.wgate, &self.comp_slots[cs_idx].raw_gate) {
                let raw_dst = (rk.ptr as *mut u8).add(raw_off) as *mut c_void;
                let rg_dst = (rg.ptr as *mut u8).add(raw_off) as *mut c_void;
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, raw_dst, raw_dst, mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                self.exl3_proj(self.d_normed.ptr, wg, self.d_kv.ptr, mi, 0, stream);
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, rg_dst, rg_dst, mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                let (c_start, n_pairs) = if !d_sp.is_null() {
                    (0, (mi + 1) / 2 + 1)
                } else {
                    let cs = start_pos / 2;
                    let ce = (start_pos + mi) / 2;
                    (cs, ce - cs)
                };
                if n_pairs > 0 {
                    cuda_ops::rad_cuda_csa2_compress_pair_f16(
                        raw_dst,
                        rg_dst,
                        self.comp_slots[cs_idx].weights.norm.ptr,
                        cmp_dst,
                        c_start,
                        n_pairs,
                        d_sp,
                        mi,
                        SW_SLOT_RING as i32,
                        tc.head_dim as i32,
                        tc.qk_rope_head_dim as i32,
                        r_theta,
                        r_orig,
                        tc.rms_norm_eps,
                        stream,
                    );
                }
            }
        }
        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
        let sw = tc.sliding_window as i32;
        let (comp_ptr, comp_ratio, comp_cap) = if is_comp {
            if let Some(cs) = self.comp_slots.iter().rfind(|s| s.layer_id <= l) {
                let r = cs.weights.ratio as i32;
                let cp = (cs.comp_kv.ptr as *const u8).add((self.kv_slot_base / cs.weights.ratio) * tc.head_dim * 2) as *const c_void;
                (cp, r, (self.kv_slot_ctx / cs.weights.ratio).max(1) as i32)
            } else {
                (std::ptr::null(), 0, 1)
            }
        } else {
            (std::ptr::null(), 0, 1)
        };
        if is_comp && !comp_ptr.is_null() && self.dsa_slot_valid {
            if let Some(is_idx) = self.idx_slots.iter().position(|s| s.layer_id == l) {
                let islot = &self.idx_slots[is_idx];
                let idx_k_off = (self.kv_slot_base / (comp_ratio as usize)) * tc.index_head_dim * 2;
                let idx_slot_cap = (self.kv_slot_ctx / (comp_ratio as usize)).max(1) as i32;
                if let (Some(ref wk), Some(ref k_norm), Some(ref kc)) = (&islot.weights.wk, &islot.weights.k_norm, &islot.k_cache) {
                    let (c_start, n_new) = if !d_sp.is_null() {
                        let nn = if comp_ratio == 1 { mi } else { (mi + 1) / 2 + 1 };
                        (0, nn)
                    } else {
                        let cs = start_pos / comp_ratio;
                        let ce = (start_pos + mi) / comp_ratio;
                        (cs, ce - cs)
                    };
                    if n_new > 0 {
                        let kc_slot = (kc.ptr as *mut u8).add(idx_k_off) as *mut c_void;
                        cuda_ops::rad_cuda_idx_gather_comp_new_f16(
                            comp_ptr,
                            self.d_kv_aux.ptr,
                            c_start,
                            n_new,
                            d_sp,
                            mi,
                            comp_ratio,
                            comp_cap,
                            stream,
                        );
                        self.exl3_proj(self.d_kv_aux.ptr, wk, self.d_idx_k_tmp.ptr, n_new, 0, stream);
                        cuda_ops::rad_cuda_idx_k_norm_rope_scatter_f16(
                            self.d_idx_k_tmp.ptr,
                            k_norm.ptr,
                            kc_slot,
                            c_start,
                            n_new,
                            d_sp,
                            mi,
                            comp_ratio,
                            idx_slot_cap,
                            tc.qk_rope_head_dim as i32,
                            r_theta,
                            r_orig,
                            tc.rms_norm_eps,
                            stream,
                        );
                    }
                }
                if use_dsa {
                    if let Some(k_ptr_base) = self.idx_slots.iter().rfind(|s| s.layer_id <= l && s.k_cache.is_some()).and_then(|s| s.k_cache.as_ref()).map(|b| b.ptr) {
                        let k_ptr = (k_ptr_base as *const u8).add(idx_k_off) as *const c_void;
                        self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &islot.weights.wq_b, self.d_idx_q.ptr, mi, stream);
                        cuda_ops::rad_cuda_rope_yarn_f16(
                            self.d_idx_q.ptr,
                            std::ptr::null_mut(),
                            mi,
                            tc.index_n_heads as i32,
                            0,
                            tc.index_head_dim as i32,
                            tc.qk_rope_head_dim as i32,
                            start_pos,
                            d_sp,
                            r_theta,
                            r_orig,
                            1.0f32,
                            stream,
                        );
                        cuda_ops::rad_cuda_idx_weights_proj_f16(
                            self.d_normed.ptr,
                            islot.weights.weights_proj.ptr,
                            self.d_idx_w.ptr,
                            mi,
                            tc.index_n_heads as i32,
                            d as i32,
                            stream,
                        );
                        let cand_topk = tc.candidate_topk_blocks as i32;
                        let cand_keys = (tc.candidate_topk_blocks * tc.candidate_block_size.max(1)) as i32;
                        let cand_ptr = self.d_idx_cand_blks.as_ref().map(|b| b.ptr).unwrap_or(std::ptr::null_mut());
                        let cand_ok = !cand_ptr.is_null() && cand_topk > 0 && comp_ratio == 1 && n_comp_grid > cand_keys;
                        let cand_mode = if !cand_ok {
                            0
                        } else if l == tc.candidate_source_layer_id {
                            1
                        } else if l > tc.candidate_source_layer_id {
                            2
                        } else {
                            0
                        };
                        let do_split = d_sp.is_null()
                            && self.world == 2
                            && mi >= 128
                            && n_comp_grid >= 8192
                            && comm_opt.as_ref().and_then(|c| c.rdma_ptrs()).is_some();
                        if do_split {
                            let comm = comm_opt.unwrap();
                            let h0 = ((mi / 2) & !31).max(1);
                            let (r_beg, r_cnt) = if self.rank == 0 { (0, h0) } else { (h0, mi - h0) };
                            cuda_ops::rad_cuda_idx_score_topk512_range_f16(
                                self.d_idx_q.ptr,
                                k_ptr,
                                self.d_idx_w.ptr,
                                self.d_idx_scores.ptr,
                                self.d_idx_topk.ptr,
                                cand_ptr,
                                cand_mode,
                                cand_topk,
                                r_beg,
                                r_cnt,
                                start_pos,
                                d_sp,
                                self.kv_slot_ctx as i32,
                                comp_ratio,
                                n_comp_grid,
                                self.max_ctx as i32,
                                tc.index_topk as i32,
                                stream,
                            );
                            let (s_ptr, r_ptr) = comm.rdma_ptrs().unwrap();
                            let row_bytes = tc.index_topk * 4;
                            let big_bytes = (h0.max(mi - h0) as usize) * row_bytes;
                            let src_off = (r_beg as usize) * row_bytes;
                            let my_bytes = (r_cnt as usize) * row_bytes;
                            let peer_off = if self.rank == 0 { (h0 as usize) * row_bytes } else { 0 };
                            let peer_bytes = if self.rank == 0 { ((mi - h0) as usize) * row_bytes } else { (h0 as usize) * row_bytes };
                            let _ = rad_cuda::copy_d2d_async(
                                s_ptr,
                                (self.d_idx_topk.ptr as *const u8).add(src_off) as *const c_void,
                                my_bytes,
                                stream,
                            );
                            let _ = rad_cuda::sync_stream(stream);
                            let _ = comm.rdma_exchange_mapped_slot(big_bytes, 0);
                            let _ = rad_cuda::copy_d2d_async(
                                (self.d_idx_topk.ptr as *mut u8).add(peer_off) as *mut c_void,
                                r_ptr,
                                peer_bytes,
                                stream,
                            );
                        } else {
                            cuda_ops::rad_cuda_idx_score_topk512_range_f16(
                                self.d_idx_q.ptr,
                                k_ptr,
                                self.d_idx_w.ptr,
                                self.d_idx_scores.ptr,
                                self.d_idx_topk.ptr,
                                cand_ptr,
                                cand_mode,
                                cand_topk,
                                0,
                                mi,
                                start_pos,
                                d_sp,
                                self.kv_slot_ctx as i32,
                                comp_ratio,
                                n_comp_grid,
                                self.max_ctx as i32,
                                tc.index_topk as i32,
                                stream,
                            );
                        }
                    }
                }
            }
        }
        let k_ptr = (self.kv_caches[l].k_cache.ptr as *const u8).add(self.kv_raw_base * tc.head_dim * 2) as *const c_void;
        let fused_fp8_woa = m >= 128
            && d_sp.is_null()
            && tc.head_dim == 512
            && (n_heads_local % 16) == 0
            && lw.wo_a_slices[0].is_mxfp8()
            && lw.wo_a_slices[0].k == 4096
            && !lw.wo_a_mxfp8_swz.is_empty()
            && !lw.wo_a_mxfp8_swz[0].is_null();
        if fused_fp8_woa {
            if use_dsa && is_comp && !comp_ptr.is_null() {
                cuda_ops::rad_cuda_mqa_attn_sink_sparse_fp8_woa_f16(
                    self.d_q.ptr,
                    k_ptr,
                    comp_ptr,
                    self.d_idx_topk.ptr,
                    sink_ptr,
                    self.d_attn_out.ptr,
                    mi,
                    n_heads_local as i32,
                    start_pos,
                    d_sp,
                    self.kv_slot_ctx as i32,
                    SW_SLOT_RING as i32,
                    sw,
                    tc.index_topk as i32,
                    attn_scale,
                    tc.qk_rope_head_dim as i32,
                    r_theta,
                    r_orig,
                    stream,
                );
            } else {
                cuda_ops::rad_cuda_mqa_attn_sink_causal_fp8_woa_f16(
                    self.d_q.ptr,
                    k_ptr,
                    comp_ptr,
                    sink_ptr,
                    self.d_attn_out.ptr,
                    mi,
                    n_heads_local as i32,
                    start_pos,
                    d_sp,
                    self.kv_slot_ctx as i32,
                    SW_SLOT_RING as i32,
                    sw,
                    comp_ratio,
                    attn_scale,
                    tc.qk_rope_head_dim as i32,
                    r_theta,
                    r_orig,
                    stream,
                );
            }
            let s0 = &lw.wo_a_slices[0];
            cuda_ops::rad_cuda_janght_mxfp8_batched_group_prequant_f16(
                self.d_attn_out.ptr,
                lw.wo_a_mxfp8_w.as_ptr(),
                lw.wo_a_mxfp8_swz.as_ptr(),
                self.d_wo_mid.ptr,
                mi,
                lw.wo_a_slices.len() as i32,
                s0.k as i32,
                s0.n as i32,
                stream,
            );
            self.exl3_proj(self.d_wo_mid.ptr, &lw.wo_b, branch_dst, mi, 0, stream);
            return;
        }
        if use_dsa && is_comp && !comp_ptr.is_null() {
            cuda_ops::rad_cuda_mqa_attn_sink_sparse_f16(
                self.d_q.ptr,
                k_ptr,
                comp_ptr,
                self.d_idx_topk.ptr,
                sink_ptr,
                self.d_attn_out.ptr,
                self.d_z_scratch.ptr,
                mi,
                n_heads_local as i32,
                start_pos,
                d_sp,
                self.kv_slot_ctx as i32,
                SW_SLOT_RING as i32,
                sw,
                tc.index_topk as i32,
                attn_scale,
                tc.qk_rope_head_dim as i32,
                r_theta,
                r_orig,
                stream,
            );
        } else {
            cuda_ops::rad_cuda_mqa_attn_sink_causal_f16(
                self.d_q.ptr,
                k_ptr,
                k_ptr,
                comp_ptr,
                sink_ptr,
                self.d_attn_out.ptr,
                self.d_z_scratch.ptr,
                mi,
                n_heads_local as i32,
                start_pos,
                d_sp,
                self.kv_slot_ctx as i32,
                SW_SLOT_RING as i32,
                sw,
                comp_ratio,
                tc.head_dim as i32,
                attn_scale,
                tc.qk_rope_head_dim as i32,
                r_theta,
                r_orig,
                stream,
            );
        }
        self.enqueue_wo_proj(l, m, branch_dst, stream);
    }

    pub(crate) unsafe fn enqueue_ffn_half(
        &self,
        l: usize,
        mi: i32,
        b_self: *const c_void,
        b_peer: *const c_void,
        branch_dst: *mut c_void,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let lw = &self.layers[l];
        let aux = self.aux_stream.stream;
        let fuse_ffn_i8 = mi <= 32
            && (d & 31) == 0
            && lw.janght_moe.is_some()
            && lw.shared_w1.is_mxfp8()
            && lw.shared_w1.i4_w.is_some()
            && lw.shared_w3.is_mxfp8()
            && lw.shared_w3.i4_w.is_some();
        if fuse_ffn_i8 {
            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                self.d_streams.ptr,
                b_self,
                b_peer,
                self.d_h_coeff.ptr as *const f32,
                self.d_pre_a.ptr,
                lw.ffn_norm.ptr,
                self.d_normed.ptr,
                self.d_pre_b.ptr,
                mi,
                d as i32,
                tc.hc_sinkhorn_iters as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                aux,
                stream,
            );
        } else {
            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(
                self.d_streams.ptr,
                b_self,
                b_peer,
                lw.hc_ffn_fn.ptr,
                lw.hc_ffn_base.ptr,
                lw.hc_ffn_scale.ptr,
                self.d_pre_a.ptr,
                lw.ffn_norm.ptr,
                self.d_h_coeff.ptr,
                self.d_pre_b.ptr,
                self.d_normed.ptr,
                mi,
                d as i32,
                tc.hc_sinkhorn_iters as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                stream,
            );
        }
        static FUSE_W2_ACCUM: OnceLock<bool> = OnceLock::new();
        let fuse_w2_env = *FUSE_W2_ACCUM.get_or_init(|| std::env::var("RAD_FUSE_W2_ACCUM").map(|v| v != "0").unwrap_or(true));
        let fuse_w2_accum = fuse_w2_env && lw.janght_moe.is_none() && mi >= 128 && lw.w1_slab.bits != 1 && (lw.w1_slab.n_dim % 128) == 0 && (d % 128) == 0;
        self.aux_stream.fork(stream);
        if fuse_ffn_i8 {
            cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(
                self.d_streams.ptr,
                lw.hc_ffn_fn.ptr,
                lw.hc_ffn_base.ptr,
                lw.hc_ffn_scale.ptr,
                self.d_h_coeff.ptr,
                self.d_pre_b.ptr,
                mi,
                d as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                aux,
            );
        }
        self.shared_gu_swiglu_proj_prequant(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, fuse_ffn_i8, aux);
        self.exl3_proj_prerot_aux(
            self.d_shared_g.ptr,
            &lw.shared_w2,
            self.d_shared_out.ptr,
            mi,
            0,
            aux,
        );

        static COAL_K: OnceLock<i32> = OnceLock::new();
        let coal_k = *COAL_K.get_or_init(|| {
            std::env::var("RAD_MOE_COAL_K")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(6)
                .clamp(0, 8)
        });
        let eff_top_p = if mi >= 128 || lw.janght_moe.is_some() { 1.0f32 } else { self.expert_top_p };
        let keep_first = if lw.janght_moe.is_some() {
            0
        } else if coal_k > 0 && mi >= 2 && mi <= 32 {
            1 + coal_k
        } else if self.expert_top_p_anchor_full && mi > 1 && mi < 128 {
            1
        } else {
            0
        };
        self.moe_route_layer(
            lw,
            mi,
            tc.n_routed_experts as i32,
            tc.num_experts_per_tok as i32,
            tc.routed_scaling_factor,
            eff_top_p,
            keep_first,
            stream,
        );

        let tk = tc.num_experts_per_tok as i32;
        let exp_start = lw.expert_start as i32;
        let n_local = lw.n_local_experts as i32;
        if fuse_w2_accum {
            let inter = lw.w1_slab.n_dim as i32;
            let bits = lw.w1_slab.bits as i32;
            let bits2 = lw.w2_slab.bits as i32;
            let bits3 = lw.w3_slab.bits as i32;
            cuda_ops::rad_cuda_exl3_moe_mma_w13_f16(
                self.d_normed.ptr,
                lw.w1_slab.d_trel.ptr as *const *const c_void,
                lw.w1_slab.d_suh.ptr as *const *const c_void,
                lw.w1_slab.d_svh.ptr as *const *const c_void,
                lw.w3_slab.d_trel.ptr as *const *const c_void,
                lw.w3_slab.d_suh.ptr as *const *const c_void,
                lw.w3_slab.d_svh.ptr as *const *const c_void,
                lw.w2_slab.d_suh.ptr as *const *const c_void,
                self.d_topk_ids.ptr as *const i32,
                self.d_z_scratch.ptr,
                self.d_moe_gate.ptr,
                self.d_moe_act.ptr,
                self.d_moe_outs.ptr,
                tk, mi, d as i32, inter, bits, bits3, self.wht_scale, tc.swiglu_limit, exp_start, n_local, stream,
            );
            self.aux_stream.join(stream);
            cuda_ops::rad_cuda_exl3_moe_mma_w2_accum_f16(
                self.d_moe_act.ptr,
                lw.w2_slab.d_trel.ptr as *const *const c_void,
                lw.w2_slab.d_svh.ptr as *const *const c_void,
                self.d_topk_ids.ptr as *const i32,
                self.d_topk_weights.ptr as *const f32,
                self.d_z_scratch.ptr,
                self.d_shared_out.ptr,
                self.d_moe_gate.ptr,
                tk, mi, inter, d as i32, bits2, self.wht_scale, exp_start, n_local, 1, stream,
            );
            let _ = rad_cuda::copy_d2d_async(branch_dst, self.d_shared_out.ptr, (mi as usize) * d * 2, stream);
        } else {
            self.moe_experts_and_combine(lw, tk, mi, true, branch_dst, stream);
        }
    }

    pub(crate) fn exchange_branch_slot(&mut self, m: usize, slot: usize, comm: &mut Tp2Comm) -> Result<(*const c_void, *const c_void)> {
        self.exchange_branch_slot_pf(m, slot, None, comm)
    }

    pub(crate) fn exchange_branch_slot_pf(
        &mut self,
        m: usize,
        slot: usize,
        pf: Option<(*const c_void, usize)>,
        comm: &mut Tp2Comm,
    ) -> Result<(*const c_void, *const c_void)> {
        if self.world <= 1 {
            return Ok((self.d_branch_out.ptr, std::ptr::null()));
        }
        let d = self.cfg.text_config.hidden_size;
        let elems = m * d;
        static L2_PF: OnceLock<bool> = OnceLock::new();
        let do_pf = *L2_PF.get_or_init(|| std::env::var("RAD_L2_PREFETCH").map(|v| v == "1").unwrap_or(false));
        rad_cuda::sync_stream(std::ptr::null_mut()).map_err(CudaFail)?;
        if do_pf {
            if let Some((p, nb)) = pf {
                unsafe { cuda_ops::rad_cuda_l2_prefetch(p, nb, self.aux_stream.stream) };
            }
        }
        if let Some((s_ptr, r_ptr)) = comm.rdma_ptrs_slot(slot) {
            comm.rdma_exchange_mapped_slot(elems * 2, slot)?;
            return Ok((s_ptr, r_ptr));
        }
        let raw_out = unsafe { std::slice::from_raw_parts_mut(self.h_ar_buf.as_mut_ptr() as *mut u8, elems * 2) };
        self.d_branch_out.copy_to_host(raw_out).map_err(CudaFail)?;
        comm.all_reduce_sum_f16(&mut self.h_ar_buf[..elems])?;
        let raw_in = unsafe { std::slice::from_raw_parts(self.h_ar_buf.as_ptr() as *const u8, elems * 2) };
        self.d_branch_out.copy_from(raw_in, None).map_err(CudaFail)?;
        Ok((self.d_branch_out.ptr, std::ptr::null()))
    }

    fn forward_encoder_layer_rs(
        &mut self,
        l: usize,
        m: usize,
        start_pos: i32,
        cur_engram_pf: Option<&mut EngramPrefetch>,
        can_skip_dec: bool,
        do_prof: bool,
        comm: &mut Tp2Comm,
        t_eng_us: &mut f64,
        t_attn_us: &mut f64,
        t_ar1_us: &mut f64,
        t_ffn_us: &mut f64,
        t_ar2_us: &mut f64,
    ) -> Result<()> {
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let mi = m as i32;
        let m_loc = m / 2;
        let m_loci = m_loc as i32;
        let my_row0 = self.rank * m_loc;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let stream: CudaStream = std::ptr::null_mut();

        if let Some(e_idx) = self.engram_layers.iter().position(|e| e.layer_id == l) {
            let te0 = if do_prof { Some(Instant::now()) } else { None };
            let table_idx = self.engram_layers[e_idx].table_idx;
            let half_eng = m_loc * 24 * 264;
            if self.rank == self.engram_host_rank {
                let row_buf = cur_engram_pf.unwrap().take_table(table_idx)?;
                let bytes = row_buf.as_bytes();
                let (peer_sl, my_sl) = if self.rank == 1 {
                    (&bytes[..half_eng], &bytes[half_eng..2 * half_eng])
                } else {
                    (&bytes[half_eng..2 * half_eng], &bytes[..half_eng])
                };
                let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(peer_sl), half_eng)?;
                self.d_attn_out.copy_from(my_sl, Some(stream)).map_err(CudaFail)?;
            } else {
                let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, half_eng)?;
                self.d_attn_out.copy_from(&row_bytes, Some(stream)).map_err(CudaFail)?;
            }
            if let Some(t0) = te0 {
                *t_eng_us += t0.elapsed().as_secs_f64() * 1e6;
            }
            unsafe {
                cuda_ops::rad_cuda_engram_decode_fp8_to_f16(self.d_attn_out.ptr, self.d_engram_in.ptr, (m_loc * 24) as i32, stream);
                let ew = &self.engram_layers[e_idx];
                self.exl3_proj(self.d_engram_in.ptr, &ew.wkv, self.d_engram_kv.ptr, m_loci, 0, stream);
                cuda_ops::rad_cuda_engram_gate_f32(self.d_streams.ptr, self.d_engram_kv.ptr, ew.q_weight.ptr, ew.k_weight.ptr, m_loci, d as i32, tc.rms_norm_eps, stream);
            }
        }

        let is_comp = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
        let comp_ratio = if is_comp {
            self.comp_slots.iter().rfind(|s| s.layer_id <= l).map(|cs| cs.weights.ratio as i32).unwrap_or(0)
        } else {
            0
        };
        let n_comp_end = if is_comp && comp_ratio > 0 {
            (start_pos + mi).min(self.kv_slot_ctx as i32) / comp_ratio
        } else {
            0
        };
        let use_dsa = self.dsa_slot_valid && !self.idx_slots.is_empty() && is_comp && n_comp_end > tc.index_topk as i32;
        let is_comp_src = self.comp_slots.iter().any(|s| s.layer_id == l);
        let is_idx_src = self.idx_slots.iter().any(|s| s.layer_id == l);
        let (r_theta, r_orig) = if is_comp {
            (tc.compress_rope_theta, tc.rope_scaling.original_max_position_embeddings as i32)
        } else {
            (tc.rope_theta, 0)
        };

        let tp0 = if do_prof { Some(Instant::now()) } else { None };
        let is_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
        unsafe {
            let lw = &self.layers[l];
            if l == 0 || is_engram {
                let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(
                    self.d_streams.ptr,
                    lw.hc_attn_fn.ptr,
                    lw.hc_attn_base.ptr,
                    lw.hc_attn_scale.ptr,
                    prev_pre,
                    lw.attn_norm.ptr,
                    self.d_h_coeff.ptr,
                    self.d_pre_a.ptr,
                    self.d_normed.ptr,
                    m_loci,
                    d as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    stream,
                );
            }
            let q_lora_loc = (self.d_q_lora.ptr as *mut u8).add(my_row0 * tc.q_lora_rank * 2) as *mut c_void;
            let q_normed_loc = (self.d_q_normed.ptr as *mut u8).add(my_row0 * tc.q_lora_rank * 2) as *mut c_void;
            let kv_loc = (self.d_kv.ptr as *mut u8).add(my_row0 * tc.head_dim * 2) as *mut c_void;
            let kv_normed_loc = (self.d_kv_normed.ptr as *mut u8).add(my_row0 * tc.head_dim * 2) as *mut c_void;
            if !self.qkv_a_dual_proj(self.d_normed.ptr, lw, q_lora_loc, kv_loc, m_loci, stream) {
                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, q_lora_loc, m_loci, 0, stream);
                self.exl3_proj(self.d_normed.ptr, &lw.wkv, kv_loc, m_loci, 0, stream);
            }
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(q_lora_loc, lw.q_norm.ptr, q_normed_loc, m_loci, tc.q_lora_rank as i32, tc.rms_norm_eps, stream);
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(kv_loc, lw.kv_norm.ptr, kv_normed_loc, m_loci, tc.head_dim as i32, tc.rms_norm_eps, stream);
            cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), kv_normed_loc, m_loci, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos + my_row0 as i32, std::ptr::null(), r_theta, r_orig, 1.0f32, stream);
            comm.rdma_allgather_bytes(q_normed_loc, self.d_q_normed.ptr, m_loc * tc.q_lora_rank * 2, 0, stream)?;
            comm.rdma_allgather_bytes(kv_normed_loc, self.d_kv_normed.ptr, m_loc * tc.head_dim * 2, 0, stream)?;
            if is_comp_src || (use_dsa && is_idx_src) {
                comm.rdma_allgather_bytes(self.d_normed.ptr, self.d_normed.ptr, m_loc * d * 2, 0, stream)?;
            }
            let k_ptr_mut = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, k_ptr_mut, k_ptr_mut, mi, start_pos, std::ptr::null(), SW_SLOT_RING as i32, tc.head_dim as i32, stream);
            self.exl3_proj(self.d_q_normed.ptr, &lw.wq_b, self.d_q.ptr, mi, 0, stream);
            cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, std::ptr::null_mut(), mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, std::ptr::null(), r_theta, r_orig, 1.0f32, stream);

            if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == l) {
                let ratio = self.comp_slots[cs_idx].weights.ratio;
                let raw_off = self.kv_raw_base * tc.head_dim * 2;
                let cmp_off = (self.kv_slot_base / ratio) * tc.head_dim * 2;
                let cmp_dst = (self.comp_slots[cs_idx].comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
                self.exl3_proj(self.d_normed.ptr, &self.comp_slots[cs_idx].weights.wkv, self.d_kv.ptr, mi, 0, stream);
                if ratio == 1 {
                    cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(self.d_kv.ptr, self.comp_slots[cs_idx].weights.norm.ptr, cmp_dst, mi, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, stream);
                } else if let (Some(ref rk), Some(ref wg), Some(ref rg)) = (&self.comp_slots[cs_idx].raw_kv, &self.comp_slots[cs_idx].weights.wgate, &self.comp_slots[cs_idx].raw_gate) {
                    let raw_dst = (rk.ptr as *mut u8).add(raw_off) as *mut c_void;
                    let rg_dst = (rg.ptr as *mut u8).add(raw_off) as *mut c_void;
                    cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, raw_dst, raw_dst, mi, start_pos, std::ptr::null(), SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                    self.exl3_proj(self.d_normed.ptr, wg, self.d_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, rg_dst, rg_dst, mi, start_pos, std::ptr::null(), SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                    let c_start = start_pos / 2;
                    let n_pairs = (start_pos + mi) / 2 - c_start;
                    if n_pairs > 0 {
                        cuda_ops::rad_cuda_csa2_compress_pair_f16(raw_dst, rg_dst, self.comp_slots[cs_idx].weights.norm.ptr, cmp_dst, c_start, n_pairs, std::ptr::null(), mi, SW_SLOT_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, stream);
                    }
                }
            }

            let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
            let sw = tc.sliding_window as i32;
            let (comp_ptr, comp_ratio, comp_cap) = if is_comp {
                if let Some(cs) = self.comp_slots.iter().rfind(|s| s.layer_id <= l) {
                    let r = cs.weights.ratio as i32;
                    let cp = (cs.comp_kv.ptr as *const u8).add((self.kv_slot_base / cs.weights.ratio) * tc.head_dim * 2) as *const c_void;
                    (cp, r, (self.kv_slot_ctx / cs.weights.ratio).max(1) as i32)
                } else {
                    (std::ptr::null(), 0, 1)
                }
            } else {
                (std::ptr::null(), 0, 1)
            };

            if is_comp && !comp_ptr.is_null() && self.dsa_slot_valid {
                if let Some(is_idx) = self.idx_slots.iter().position(|s| s.layer_id == l) {
                    let islot = &self.idx_slots[is_idx];
                    let idx_k_off = (self.kv_slot_base / (comp_ratio as usize)) * tc.index_head_dim * 2;
                    let idx_slot_cap = (self.kv_slot_ctx / (comp_ratio as usize)).max(1) as i32;
                    if let (Some(ref wk), Some(ref k_norm), Some(ref kc)) = (&islot.weights.wk, &islot.weights.k_norm, &islot.k_cache) {
                        let c_start = start_pos / comp_ratio;
                        let n_new = (start_pos + mi) / comp_ratio - c_start;
                        if n_new > 0 {
                            let kc_slot = (kc.ptr as *mut u8).add(idx_k_off) as *mut c_void;
                            cuda_ops::rad_cuda_idx_gather_comp_new_f16(comp_ptr, self.d_kv_aux.ptr, c_start, n_new, std::ptr::null(), mi, comp_ratio, comp_cap, stream);
                            self.exl3_proj(self.d_kv_aux.ptr, wk, self.d_idx_k_tmp.ptr, n_new, 0, stream);
                            cuda_ops::rad_cuda_idx_k_norm_rope_scatter_f16(self.d_idx_k_tmp.ptr, k_norm.ptr, kc_slot, c_start, n_new, std::ptr::null(), mi, comp_ratio, idx_slot_cap, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, stream);
                        }
                    }
                    if use_dsa {
                        if let Some(k_ptr_base) = self.idx_slots.iter().rfind(|s| s.layer_id <= l && s.k_cache.is_some()).and_then(|s| s.k_cache.as_ref()).map(|b| b.ptr) {
                            let k_ptr_idx = (k_ptr_base as *const u8).add(idx_k_off) as *const c_void;
                            self.exl3_proj(self.d_q_normed.ptr, &islot.weights.wq_b, self.d_idx_q.ptr, mi, 0, stream);
                            cuda_ops::rad_cuda_rope_yarn_f16(self.d_idx_q.ptr, std::ptr::null_mut(), mi, tc.index_n_heads as i32, 0, tc.index_head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, std::ptr::null(), r_theta, r_orig, 1.0f32, stream);
                            cuda_ops::rad_cuda_idx_weights_proj_f16(self.d_normed.ptr, islot.weights.weights_proj.ptr, self.d_idx_w.ptr, mi, tc.index_n_heads as i32, d as i32, stream);
                            let cand_topk = tc.candidate_topk_blocks as i32;
                            let cand_keys = (tc.candidate_topk_blocks * tc.candidate_block_size.max(1)) as i32;
                            let cand_ptr = self.d_idx_cand_blks.as_ref().map(|b| b.ptr).unwrap_or(std::ptr::null_mut());
                            let cand_ok = !cand_ptr.is_null() && cand_topk > 0 && comp_ratio == 1 && n_comp_end > cand_keys;
                            let cand_mode = if !cand_ok { 0 } else if l == tc.candidate_source_layer_id { 1 } else if l > tc.candidate_source_layer_id { 2 } else { 0 };
                            if n_comp_end >= 8192 {
                                let h0 = ((mi / 2) & !31).max(1);
                                let (r_beg, r_cnt) = if self.rank == 0 { (0, h0) } else { (h0, mi - h0) };
                                cuda_ops::rad_cuda_idx_score_topk512_range_f16(self.d_idx_q.ptr, k_ptr_idx, self.d_idx_w.ptr, self.d_idx_scores.ptr, self.d_idx_topk.ptr, cand_ptr, cand_mode, cand_topk, r_beg, r_cnt, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, comp_ratio, n_comp_end, self.max_ctx as i32, tc.index_topk as i32, stream);
                                let idx_slot = comm.next_rs_slot();
                                let (s_ptr, r_ptr) = comm.rdma_ptrs_slot(idx_slot).unwrap();
                                let row_bytes = tc.index_topk * 4;
                                let big_bytes = (h0.max(mi - h0) as usize) * row_bytes;
                                let src_off = (r_beg as usize) * row_bytes;
                                let my_bytes = (r_cnt as usize) * row_bytes;
                                let peer_off = if self.rank == 0 { (h0 as usize) * row_bytes } else { 0 };
                                let peer_bytes = if self.rank == 0 { ((mi - h0) as usize) * row_bytes } else { (h0 as usize) * row_bytes };
                                let _ = rad_cuda::copy_d2d_async(s_ptr, (self.d_idx_topk.ptr as *const u8).add(src_off) as *const c_void, my_bytes, stream);
                                let _ = rad_cuda::sync_stream(stream);
                                let _ = comm.rdma_exchange_mapped_slot(big_bytes, idx_slot);
                                let _ = rad_cuda::copy_d2d_async((self.d_idx_topk.ptr as *mut u8).add(peer_off) as *mut c_void, r_ptr, peer_bytes, stream);
                            } else {
                                cuda_ops::rad_cuda_idx_score_topk512_range_f16(self.d_idx_q.ptr, k_ptr_idx, self.d_idx_w.ptr, self.d_idx_scores.ptr, self.d_idx_topk.ptr, cand_ptr, cand_mode, cand_topk, 0, mi, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, comp_ratio, n_comp_end, self.max_ctx as i32, tc.index_topk as i32, stream);
                            }
                        }
                    }
                }
            }

            let k_ptr = (self.kv_caches[l].k_cache.ptr as *const u8).add(self.kv_raw_base * tc.head_dim * 2) as *const c_void;
            let fused_fp8_woa = tc.head_dim == 512
                && (n_heads_local % 16) == 0
                && lw.wo_a_slices[0].is_mxfp8()
                && lw.wo_a_slices[0].k == 4096
                && !lw.wo_a_mxfp8_swz.is_empty()
                && !lw.wo_a_mxfp8_swz[0].is_null();
            if fused_fp8_woa {
                if use_dsa && is_comp && !comp_ptr.is_null() {
                    cuda_ops::rad_cuda_mqa_attn_sink_sparse_fp8_woa_f16(self.d_q.ptr, k_ptr, comp_ptr, self.d_idx_topk.ptr, sink_ptr, self.d_attn_out.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, SW_SLOT_RING as i32, sw, tc.index_topk as i32, attn_scale, tc.qk_rope_head_dim as i32, r_theta, r_orig, stream);
                } else {
                    cuda_ops::rad_cuda_mqa_attn_sink_causal_fp8_woa_f16(self.d_q.ptr, k_ptr, comp_ptr, sink_ptr, self.d_attn_out.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, SW_SLOT_RING as i32, sw, comp_ratio, attn_scale, tc.qk_rope_head_dim as i32, r_theta, r_orig, stream);
                }
                let s0 = &lw.wo_a_slices[0];
                cuda_ops::rad_cuda_janght_mxfp8_batched_group_prequant_f16(self.d_attn_out.ptr, lw.wo_a_mxfp8_w.as_ptr(), lw.wo_a_mxfp8_swz.as_ptr(), self.d_wo_mid.ptr, mi, lw.wo_a_slices.len() as i32, s0.k as i32, s0.n as i32, stream);
                self.exl3_proj(self.d_wo_mid.ptr, &lw.wo_b, self.d_branch_out.ptr, mi, 0, stream);
            } else {
                if use_dsa && is_comp && !comp_ptr.is_null() {
                    cuda_ops::rad_cuda_mqa_attn_sink_sparse_f16(self.d_q.ptr, k_ptr, comp_ptr, self.d_idx_topk.ptr, sink_ptr, self.d_attn_out.ptr, self.d_z_scratch.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, SW_SLOT_RING as i32, sw, tc.index_topk as i32, attn_scale, tc.qk_rope_head_dim as i32, r_theta, r_orig, stream);
                } else {
                    cuda_ops::rad_cuda_mqa_attn_sink_causal_f16(self.d_q.ptr, k_ptr, k_ptr, comp_ptr, sink_ptr, self.d_attn_out.ptr, self.d_z_scratch.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, SW_SLOT_RING as i32, sw, comp_ratio, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, r_theta, r_orig, stream);
                }
                self.enqueue_wo_proj(l, m, self.d_branch_out.ptr, stream);
            }
        }
        if let Some(t0) = tp0 {
            rad_cuda::sync_device().map_err(CudaFail)?;
            *t_attn_us += t0.elapsed().as_secs_f64() * 1e6;
        }

        let tp1 = if do_prof { Some(Instant::now()) } else { None };
        let ar1_slot = comm.next_rs_slot();
        let (b_self, b_peer) = comm.rdma_exchange_half_f16(self.d_branch_out.ptr, m_loc, d, ar1_slot, stream)?;
        if let Some(t1) = tp1 {
            *t_ar1_us += t1.elapsed().as_secs_f64() * 1e6;
        }

        let tp2 = if do_prof { Some(Instant::now()) } else { None };
        let tk = tc.num_experts_per_tok as i32;
        unsafe {
            let lw = &self.layers[l];
            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
            self.moe_route_layer(lw, m_loci, tc.n_routed_experts as i32, tk, tc.routed_scaling_factor, 1.0f32, 0, stream);
        }
        comm.rdma_allgather_bytes(self.d_normed.ptr, self.d_normed.ptr, m_loc * d * 2, 0, stream)?;
        comm.rdma_allgather_bytes(self.d_topk_ids.ptr, self.d_topk_ids.ptr, m_loc * (tk as usize) * 4, 0, stream)?;
        comm.rdma_allgather_bytes(self.d_topk_weights.ptr, self.d_topk_weights.ptr, m_loc * (tk as usize) * 4, 0, stream)?;
        unsafe {
            let lw = &self.layers[l];
            let aux = self.aux_stream.stream;
            self.aux_stream.fork(stream);
            self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, aux);
            self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
            self.moe_experts_and_combine(lw, tk, mi, true, self.d_branch_out.ptr, stream);
        }
        if let Some(t2) = tp2 {
            rad_cuda::sync_device().map_err(CudaFail)?;
            *t_ffn_us += t2.elapsed().as_secs_f64() * 1e6;
        }

        let tp3 = if do_prof { Some(Instant::now()) } else { None };
        let ar2_slot = comm.next_rs_slot();
        let (b_self2, b_peer2) = comm.rdma_exchange_half_f16(self.d_branch_out.ptr, m_loc, d, ar2_slot, stream)?;
        if let Some(t3) = tp3 {
            *t_ar2_us += t3.elapsed().as_secs_f64() * 1e6;
        }

        let next_is_engram = l + 1 < self.layers.len() && self.engram_layers.iter().any(|e| e.layer_id == l + 1);
        if l + 1 < 20 && l + 1 < self.layers.len() {
            unsafe {
                if !next_is_engram {
                    let nlw = &self.layers[l + 1];
                    cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self2, b_peer2, nlw.hc_attn_fn.ptr, nlw.hc_attn_base.ptr, nlw.hc_attn_scale.ptr, self.d_pre_b.ptr, nlw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                } else {
                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                }
            }
        } else if l + 1 < self.layers.len() {
            if can_skip_dec {
                unsafe {
                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, self.layers[l + 1].attn_norm.ptr, self.d_normed.ptr, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                }
                comm.rdma_allgather_bytes(self.d_normed.ptr, self.d_normed.ptr, m_loc * d * 2, 0, stream)?;
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    let nlw = &self.layers[l + 1];
                    cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self2, b_peer2, nlw.hc_attn_fn.ptr, nlw.hc_attn_base.ptr, nlw.hc_attn_scale.ptr, self.d_pre_b.ptr, nlw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    rad_cuda::copy_d2d_async(self.d_attn_out.ptr, self.d_streams.ptr, m_loc * 4 * d * 2, stream).map_err(CudaFail)?;
                }
                comm.rdma_allgather_bytes(self.d_attn_out.ptr, self.d_streams.ptr, m_loc * 4 * d * 2, 0, stream)?;
                comm.rdma_allgather_bytes(self.d_normed.ptr, self.d_normed.ptr, m_loc * d * 2, 0, stream)?;
                comm.rdma_allgather_bytes(self.d_h_coeff.ptr, self.d_h_coeff.ptr, m_loc * 24 * 4, 0, stream)?;
                comm.rdma_allgather_bytes(self.d_pre_a.ptr, self.d_pre_a.ptr, m_loc * 4 * 4, 0, stream)?;
                comm.rdma_allgather_bytes(self.d_pre_b.ptr, self.d_pre_b.ptr, m_loc * 4 * 4, 0, stream)?;
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            }
        }
        Ok(())
    }

    fn forward_layers(&mut self, tokens: &[i32], comm: &mut Tp2Comm, update_mtp: bool, skip_dec_after_l20: bool, shrink_dec: bool) -> Result<(usize, i32)> {
        let m = tokens.len();
        let mi = m as i32;
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let n_heads_local = tc.num_attention_heads / self.world;
        let stream: CudaStream = std::ptr::null_mut();

        if self.tok_history.len() > self.pos {
            self.tok_history.truncate(self.pos);
        }
        self.tok_history.extend_from_slice(tokens);

        let start_pos = self.pos as i32;
        self.d_start_pos.copy_from(&start_pos.to_le_bytes(), Some(stream)).map_err(CudaFail)?;
        let rdma_ptrs = comm.rdma_ptrs();
        let (branch_dst0, branch_dst1) = (rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr), comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr));
        let use_graph = matches!(m, 1..=32 | 48 | 64) && rdma_ptrs.is_some();
        static NO_ROW_SHARD: OnceLock<bool> = OnceLock::new();
        let no_rs = *NO_ROW_SHARD.get_or_init(|| std::env::var("RAD_NO_ROW_SHARD").map(|v| v == "1").unwrap_or(false));
        let rs_enabled = !no_rs
            && self.world == 2
            && !use_graph
            && m >= 1024
            && (m & 63) == 0
            && rdma_ptrs.is_some()
            && self.vis_spans.is_empty()
            && self.layers.len() >= 20;

        if rs_enabled {
            let m_loc = m / 2;
            let my_row0 = self.rank * m_loc;
            let local_toks = &tokens[my_row0..my_row0 + m_loc];
            let tok_bytes = unsafe { std::slice::from_raw_parts(local_toks.as_ptr() as *const u8, m_loc * 4) };
            self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
            unsafe {
                self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, m_loc as i32, stream);
            }
        } else {
            let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, m * 4) };
            self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
            unsafe {
                self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, stream);
                if !self.vis_spans.is_empty() {
                    if let Some(ref d_vis) = self.d_vis_rows {
                        for &(span_start, row_off, span_len) in &self.vis_spans {
                            let ov_start = self.pos.max(span_start);
                            let ov_end = (self.pos + m).min(span_start + span_len);
                            if ov_start < ov_end {
                                let cnt = ov_end - ov_start;
                                let src_row = row_off + (ov_start - span_start);
                                let dst_row = ov_start - self.pos;
                                let src_ptr = (d_vis.ptr as *const u8).add(src_row * d * 2) as *const c_void;
                                let dst_ptr = (self.d_streams.ptr as *mut u8).add(dst_row * 4 * d * 2) as *mut c_void;
                                cuda_ops::rad_cuda_overlay_vis_mhc_bf16(src_ptr, dst_ptr, cnt as i32, d as i32, stream);
                            }
                        }
                    }
                }
            }
        }
        let d_sp_ptr = self.d_start_pos.ptr as *const i32;
        static PROF_STEP: OnceLock<bool> = OnceLock::new();
        let do_prof = *PROF_STEP.get_or_init(|| std::env::var("RAD_PROF_STEP").map(|v| v == "1").unwrap_or(false))
            && self.rank == 0
            && (m <= 32 || m >= 512);
        let mut t_attn_us = 0.0f64;
        let mut t_ar1_us = 0.0f64;
        let mut t_ffn_us = 0.0f64;
        let mut t_ar2_us = 0.0f64;
        let mut t_eng_us = 0.0f64;

        let t_eng_pre = if do_prof { Some(Instant::now()) } else { None };
        let mut cur_engram_pf = if !self.engram_layers.is_empty() {
            if self.engram_host_rank == 0 {
                if self.rank == 0 {
                    if let Some(pf) = self.pending_engram.pop_front() {
                        Some(pf)
                    } else {
                        self.engram_host
                            .as_ref()
                            .map(|eh| eh.start_prefetch_seq(&self.tok_history, self.pos, m))
                    }
                } else {
                    None
                }
            } else {
                let mut pbuf = [0u8; 12];
                if self.rank == 0 {
                    for k in 0..3 {
                        let back = 3 - k;
                        let v = if self.pos >= back {
                            self.tok_history.get(self.pos - back).copied().unwrap_or(2)
                        } else {
                            -1i32
                        };
                        pbuf[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                comm.bcast_small_rdma(0, &mut pbuf)?;
                if self.rank == 0 {
                    None
                } else if let Some(pf) = self.pending_engram.pop_front() {
                    if let Some((ref fh, ref chunks, ref mut next_q)) = self.r1_engram_plan {
                        if *next_q < chunks.len() {
                            if let Some(ref eh) = self.engram_host {
                                let (cs, cl) = chunks[*next_q];
                                self.pending_engram.push_back(eh.start_prefetch_seq(fh, 3 + cs, cl));
                                *next_q += 1;
                            }
                        }
                    }
                    Some(pf)
                } else {
                    let mut seq = Vec::with_capacity(3 + m);
                    for k in 0..3 {
                        let v = i32::from_le_bytes([
                            pbuf[k * 4],
                            pbuf[k * 4 + 1],
                            pbuf[k * 4 + 2],
                            pbuf[k * 4 + 3],
                        ]);
                        seq.push(v);
                    }
                    seq.extend_from_slice(tokens);
                    let mut ctx4 = Vec::with_capacity(m);
                    for mr in 0..m {
                        let i = 3 + mr;
                        ctx4.push([seq[i], seq[i - 1], seq[i - 2], seq[i - 3]]);
                    }
                    self.engram_host.as_ref().map(|eh| eh.start_prefetch_ctx(&ctx4))
                }
            }
        } else {
            None
        };
        if let Some(te) = t_eng_pre {
            t_eng_us += te.elapsed().as_secs_f64() * 1e6;
        }

        let can_skip_dec = skip_dec_after_l20 && !use_graph && m >= 256 && self.layers.len() == 40 && tc.kv_source_layer_ids.contains(&20);
        let can_shrink_dec = shrink_dec
            && !can_skip_dec
            && !use_graph
            && m >= 512
            && self.layers.len() == 40
            && tc.sliding_window == 128
            && self.engram_layers.iter().all(|e| e.layer_id < 21)
            && self.comp_slots.iter().all(|s| s.layer_id < 21)
            && self.idx_slots.iter().all(|s| s.layer_id < 21 || s.weights.wk.is_none());
        let mut cur_m = m;
        let mut cur_mi = mi;
        let mut cur_start_pos = start_pos;
        let use_ring = use_graph && !do_prof && !rs_enabled && !can_skip_dec && !can_shrink_dec && comm.rdma_ring_active();
        if use_ring {
            let n_layers = self.layers.len();
            let mut seg_ranges: Vec<(usize, usize)> = Vec::new();
            let mut s0 = 0usize;
            for l in 1..n_layers {
                if self.engram_layers.iter().any(|e| e.layer_id == l) {
                    seg_ranges.push((s0, l));
                    s0 = l;
                }
            }
            seg_ranges.push((s0, n_layers));
            let (rs0, rr0) = comm.rdma_ptrs_slot(0).unwrap();
            let (rs1, rr1) = comm.rdma_ptrs_slot(1).unwrap();
            let n_bytes = cur_m * d * 2;
            for (seg_idx, &(seg_start, seg_end)) in seg_ranges.iter().enumerate() {
                let seg_e_idx = self.engram_layers.iter().position(|e| e.layer_id == seg_start);
                if let Some(e_idx) = seg_e_idx {
                    self.fetch_engram_table_ring(e_idx, cur_m, &mut cur_engram_pf, comm, stream)?;
                }
                let mut mode_hash: u64 = 0xcbf29ce484222325;
                let mut layer_dsa: Vec<(bool, i32)> = Vec::with_capacity(seg_end - seg_start);
                for l in seg_start..seg_end {
                    let is_comp = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
                    let comp_ratio = if is_comp {
                        self.comp_slots.iter().rfind(|s| s.layer_id <= l).map(|cs| cs.weights.ratio as i32).unwrap_or(0)
                    } else {
                        0
                    };
                    let n_comp_end = if is_comp && comp_ratio > 0 {
                        (cur_start_pos + cur_mi).min(self.kv_slot_ctx as i32) / comp_ratio
                    } else {
                        0
                    };
                    let use_dsa = self.dsa_slot_valid && !self.idx_slots.is_empty() && is_comp && n_comp_end > tc.index_topk as i32;
                    let is_idx_src = use_dsa && self.idx_slots.iter().any(|s| s.layer_id == l);
                    let n_comp_grid = if is_idx_src {
                        ((n_comp_end + 4095) / 4096) * 4096
                    } else {
                        n_comp_end
                    };
                    let sw = tc.sliding_window as i32;
                    let mut eff_len = (cur_start_pos + cur_mi).min(self.max_ctx as i32);
                    if sw > 0 {
                        let raw_len = eff_len.min(sw);
                        eff_len = raw_len + if comp_ratio > 0 { eff_len / comp_ratio } else { 0 };
                    }
                    let base_ctas = (n_heads_local / 16) * cur_m;
                    let attn_mode: u16 = if use_dsa {
                        if is_idx_src {
                            16u16.saturating_add((n_comp_grid / 4096) as u16)
                        } else {
                            15u16
                        }
                    } else if eff_len >= 256 && cur_m <= 16 && base_ctas < 48 {
                        2
                    } else if cur_m >= 32 && (n_heads_local % 32) == 0 {
                        3
                    } else {
                        1
                    };
                    mode_hash ^= attn_mode as u64;
                    mode_hash = mode_hash.wrapping_mul(0x100000001b3);
                    layer_dsa.push((use_dsa, n_comp_grid));
                }
                let mkey = (seg_idx, cur_m, mode_hash, self.kv_slot_base, self.kv_slot_ctx, self.dsa_slot_valid);
                if !self.mega_layer_graphs.contains_key(&mkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            if let Some(e_idx) = seg_e_idx {
                                self.enqueue_engram_wkv_gate_from(e_idx, self.d_engram_raw[e_idx].ptr, cur_m, comm, true, gs);
                            }
                            for (off_l, l) in (seg_start..seg_end).enumerate() {
                                let (use_dsa_l, n_comp_grid_l) = layer_dsa[off_l];
                                let prev_mix = if l > seg_start {
                                    Some((rs1 as *const c_void, rr1 as *const c_void))
                                } else {
                                    None
                                };
                                self.enqueue_attn_half(l, cur_m, cur_start_pos, d_sp_ptr, prev_mix, branch_dst0, use_dsa_l, n_comp_grid_l, None, gs);
                                comm.rdma_ring_enqueue(0, n_bytes, gs);
                                self.enqueue_ffn_half(l, cur_mi, rs0 as *const c_void, rr0 as *const c_void, branch_dst1, gs);
                                comm.rdma_ring_enqueue(1, n_bytes, gs);
                            }
                            if seg_end < n_layers {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(
                                    self.d_streams.ptr,
                                    rs1 as *const c_void,
                                    rr1 as *const c_void,
                                    self.d_h_coeff.ptr as *const f32,
                                    cur_mi,
                                    d as i32,
                                    tc.hc_sinkhorn_iters as i32,
                                    tc.hc_eps,
                                    gs,
                                );
                            } else {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                                    self.d_streams.ptr,
                                    rs1 as *const c_void,
                                    rr1 as *const c_void,
                                    self.d_h_coeff.ptr as *const f32,
                                    self.d_pre_b.ptr,
                                    self.final_norm.ptr,
                                    self.d_normed.ptr,
                                    cur_mi,
                                    d as i32,
                                    tc.hc_sinkhorn_iters as i32,
                                    tc.rms_norm_eps,
                                    tc.hc_eps,
                                    gs,
                                );
                            }
                        })
                    }
                    .map_err(CudaFail)?;
                    if self.mega_layer_graphs.len() >= 48 {
                        let cur_base = self.kv_slot_base;
                        self.mega_layer_graphs.retain(|k, _| k.3 == cur_base);
                        if self.mega_layer_graphs.len() >= 48 {
                            self.mega_layer_graphs.clear();
                        }
                    }
                    self.mega_layer_graphs.insert(mkey, g);
                }
                self.mega_layer_graphs.get(&mkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            }
        } else {
        for l in 0..self.layers.len() {
            if rs_enabled && l < 20 {
                self.forward_encoder_layer_rs(
                    l,
                    m,
                    start_pos,
                    cur_engram_pf.as_mut(),
                    can_skip_dec,
                    do_prof,
                    comm,
                    &mut t_eng_us,
                    &mut t_attn_us,
                    &mut t_ar1_us,
                    &mut t_ffn_us,
                    &mut t_ar2_us,
                )?;
                continue;
            }
            if can_shrink_dec && l >= 21 {
                let need_l = ((129 + (39 - l) * 127 + 15) & !15).min(cur_m);
                if need_l < cur_m {
                    let delta = cur_m - need_l;
                    let scratch_ptr = self.d_z_scratch.ptr;
                    let scratch_len = self.d_z_scratch.len;
                    let shift_left = |buf_ptr: *mut c_void, row_bytes: usize| -> Result<()> {
                        let total = need_l * row_bytes;
                        let src_off = delta * row_bytes;
                        let mut done = 0usize;
                        while done < total {
                            let chunk = (total - done).min(scratch_len);
                            unsafe {
                                let sp = (buf_ptr as *const u8).add(src_off + done) as *const c_void;
                                let dp = (buf_ptr as *mut u8).add(done) as *mut c_void;
                                rad_cuda::copy_d2d_async(scratch_ptr, sp, chunk, stream).map_err(CudaFail)?;
                                rad_cuda::copy_d2d_async(dp, scratch_ptr, chunk, stream).map_err(CudaFail)?;
                            }
                            done += chunk;
                        }
                        Ok(())
                    };
                    shift_left(self.d_streams.ptr, 4 * d * 2)?;
                    shift_left(self.d_normed.ptr, d * 2)?;
                    shift_left(self.d_h_coeff.ptr, 24 * 4)?;
                    shift_left(self.d_pre_a.ptr, 4 * 4)?;
                    if tc.index_topk > 0 {
                        shift_left(self.d_idx_topk.ptr, tc.index_topk * 4)?;
                    }
                    if let Some(ref cb) = self.d_idx_cand_blks {
                        if tc.candidate_topk_blocks > 0 {
                            shift_left(cb.ptr, tc.candidate_topk_blocks * 4)?;
                        }
                    }
                    if let Some(ref mtp) = self.mtp {
                        if tc.dspark_target_layer_ids.iter().any(|&tid| tid < l) {
                            shift_left(mtp.d_taps_f16.ptr, 3 * d * 2)?;
                        }
                    }
                    cur_start_pos += delta as i32;
                    cur_m = need_l;
                    cur_mi = need_l as i32;
                }
            }
            if can_skip_dec && l == 20 {
                let r_theta = tc.compress_rope_theta;
                let r_orig = tc.rope_scaling.original_max_position_embeddings as i32;
                let mut cmp_dst_l20: *const c_void = std::ptr::null();
                if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == 20) {
                    let ratio = self.comp_slots[cs_idx].weights.ratio;
                    let cmp_off = (self.kv_slot_base / ratio) * tc.head_dim * 2;
                    unsafe {
                        let cmp_dst = (self.comp_slots[cs_idx].comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
                        cmp_dst_l20 = cmp_dst as *const c_void;
                        self.exl3_proj(self.d_normed.ptr, &self.comp_slots[cs_idx].weights.wkv, self.d_kv.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                            self.d_kv.ptr,
                            self.comp_slots[cs_idx].weights.norm.ptr,
                            cmp_dst,
                            mi,
                            start_pos,
                            std::ptr::null(),
                            self.kv_slot_ctx as i32,
                            tc.head_dim as i32,
                            tc.qk_rope_head_dim as i32,
                            r_theta,
                            r_orig,
                            tc.rms_norm_eps,
                            stream,
                        );
                    }
                }
                if !cmp_dst_l20.is_null() && self.dsa_slot_valid {
                    if let Some(is_idx) = self.idx_slots.iter().position(|s| s.layer_id == 20) {
                        let islot = &self.idx_slots[is_idx];
                        let idx_k_off = self.kv_slot_base * tc.index_head_dim * 2;
                        let idx_slot_cap = self.kv_slot_ctx.max(1) as i32;
                        if let (Some(ref wk), Some(ref k_norm), Some(ref kc)) = (&islot.weights.wk, &islot.weights.k_norm, &islot.k_cache) {
                            unsafe {
                                let kc_slot = (kc.ptr as *mut u8).add(idx_k_off) as *mut c_void;
                                cuda_ops::rad_cuda_idx_gather_comp_new_f16(
                                    cmp_dst_l20,
                                    self.d_kv_aux.ptr,
                                    start_pos,
                                    mi,
                                    std::ptr::null(),
                                    mi,
                                    1,
                                    idx_slot_cap,
                                    stream,
                                );
                                self.exl3_proj(self.d_kv_aux.ptr, wk, self.d_idx_k_tmp.ptr, mi, 0, stream);
                                cuda_ops::rad_cuda_idx_k_norm_rope_scatter_f16(
                                    self.d_idx_k_tmp.ptr,
                                    k_norm.ptr,
                                    kc_slot,
                                    start_pos,
                                    mi,
                                    std::ptr::null(),
                                    mi,
                                    1,
                                    idx_slot_cap,
                                    tc.qk_rope_head_dim as i32,
                                    r_theta,
                                    r_orig,
                                    tc.rms_norm_eps,
                                    stream,
                                );
                            }
                        }
                    }
                }
                break;
            }
            if let Some(e_idx) = self.engram_layers.iter().position(|e| e.layer_id == l) {
                let te0 = if do_prof { Some(Instant::now()) } else { None };
                let table_idx = self.engram_layers[e_idx].table_idx;
                let eng_bytes = m * 24 * 264;
                if self.rank == self.engram_host_rank {
                    let row_buf = cur_engram_pf
                        .as_mut()
                        .unwrap()
                        .take_table(table_idx)?;
                    let bytes = row_buf.as_bytes();
                    if self.world > 1 {
                        let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(bytes), bytes.len())?;
                    }
                    self.d_attn_out.copy_from(bytes, Some(stream)).map_err(CudaFail)?;
                } else {
                    let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, eng_bytes)?;
                    self.d_attn_out.copy_from(&row_bytes, Some(stream)).map_err(CudaFail)?;
                }
                if let Some(t0) = te0 {
                    t_eng_us += t0.elapsed().as_secs_f64() * 1e6;
                }
                unsafe {
                    cuda_ops::rad_cuda_engram_decode_fp8_to_f16(
                        self.d_attn_out.ptr,
                        self.d_engram_in.ptr,
                        (m * 24) as i32,
                        stream,
                    );
                    let ew = &self.engram_layers[e_idx];
                    self.exl3_proj(self.d_engram_in.ptr, &ew.wkv, self.d_engram_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_engram_gate_f32(
                        self.d_streams.ptr,
                        self.d_engram_kv.ptr,
                        ew.q_weight.ptr,
                        ew.k_weight.ptr,
                        mi,
                        d as i32,
                        tc.rms_norm_eps,
                        stream,
                    );
                }
            }
            let is_comp = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
            let comp_ratio = if is_comp {
                self.comp_slots.iter().rfind(|s| s.layer_id <= l).map(|cs| cs.weights.ratio as i32).unwrap_or(0)
            } else {
                0
            };
            let n_comp_end = if is_comp && comp_ratio > 0 {
                (cur_start_pos + cur_mi).min(self.kv_slot_ctx as i32) / comp_ratio
            } else {
                0
            };
            let use_dsa = self.dsa_slot_valid && !self.idx_slots.is_empty() && is_comp && n_comp_end > tc.index_topk as i32;
            let is_idx_src = use_dsa && self.idx_slots.iter().any(|s| s.layer_id == l);
            let n_comp_grid = if use_graph && is_idx_src {
                ((n_comp_end + 4095) / 4096) * 4096
            } else {
                n_comp_end
            };
            let tp0 = if do_prof { Some(Instant::now()) } else { None };
            if use_graph {
                let sw = tc.sliding_window as i32;
                let mut eff_len = (cur_start_pos + cur_mi).min(self.max_ctx as i32);
                if sw > 0 {
                    let raw_len = eff_len.min(sw);
                    eff_len = raw_len + if comp_ratio > 0 { eff_len / comp_ratio } else { 0 };
                }
                let base_ctas = (n_heads_local / 16) * cur_m;
                let attn_mode: u16 = if use_dsa {
                    if is_idx_src {
                        16u16.saturating_add((n_comp_grid / 4096) as u16)
                    } else {
                        15u16
                    }
                } else if eff_len >= 256 && cur_m <= 16 && base_ctas < 48 {
                    2
                } else if cur_m >= 32 && (n_heads_local % 32) == 0 {
                    3
                } else {
                    1
                };
                let gkey = (l, cur_m, attn_mode, self.kv_slot_base, self.kv_slot_ctx, self.dsa_slot_valid);
                if !self.attn_graphs.contains_key(&gkey) {
                    let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
                    let prev_mix = if l > 0 && !has_engram {
                        comm.rdma_ptrs_slot(1).map(|(s, r)| (s as *const c_void, r as *const c_void))
                    } else {
                        None
                    };
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_attn_half(l, cur_m, cur_start_pos, d_sp_ptr, prev_mix, branch_dst0, use_dsa, n_comp_grid, None, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.attn_graphs.insert(gkey, g);
                }
                self.attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_attn_half(l, cur_m, cur_start_pos, std::ptr::null(), None, branch_dst0, use_dsa, n_comp_grid, Some(comm), stream);
                }
            }
            if let Some(t0) = tp0 {
                rad_cuda::sync_device().map_err(CudaFail)?;
                t_attn_us += t0.elapsed().as_secs_f64() * 1e6;
            }
            let tp1 = if do_prof { Some(Instant::now()) } else { None };
            let pf0 = Some((self.layers[l].shared_w1.trellis.ptr as *const c_void, self.layers[l].shared_w1.trellis.len));
            let (b_self, b_peer) = self.exchange_branch_slot_pf(cur_m, 0, pf0, comm)?;
            if let Some(t1) = tp1 {
                t_ar1_us += t1.elapsed().as_secs_f64() * 1e6;
            }
            let tp2 = if do_prof { Some(Instant::now()) } else { None };
            if use_graph {
                let gkey = (l, cur_m);
                if !self.ffn_graphs.contains_key(&gkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_ffn_half(l, cur_mi, b_self, b_peer, branch_dst1, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.ffn_graphs.insert(gkey, g);
                }
                self.ffn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_ffn_half(l, cur_mi, b_self, b_peer, branch_dst1, stream);
                }
            }
            if let Some(t2) = tp2 {
                rad_cuda::sync_device().map_err(CudaFail)?;
                t_ffn_us += t2.elapsed().as_secs_f64() * 1e6;
            }
            let tp3 = if do_prof { Some(Instant::now()) } else { None };
            let pf1 = if l + 1 < self.layers.len() {
                Some((self.layers[l + 1].wq_a.trellis.ptr as *const c_void, self.layers[l + 1].wq_a.trellis.len))
            } else {
                None
            };
            let (b_self2, b_peer2) = self.exchange_branch_slot_pf(cur_m, 1, pf1, comm)?;
            if let Some(t3) = tp3 {
                t_ar2_us += t3.elapsed().as_secs_f64() * 1e6;
            }

            let next_is_engram = l + 1 < self.layers.len() && self.engram_layers.iter().any(|e| e.layer_id == l + 1);
            if !(use_graph && !next_is_engram && l + 1 < self.layers.len()) {
                unsafe {
                    if !next_is_engram {
                        if l + 1 < self.layers.len() && cur_m >= 128 {
                            let nlw = &self.layers[l + 1];
                            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(
                                self.d_streams.ptr,
                                b_self2,
                                b_peer2,
                                nlw.hc_attn_fn.ptr,
                                nlw.hc_attn_base.ptr,
                                nlw.hc_attn_scale.ptr,
                                self.d_pre_b.ptr,
                                nlw.attn_norm.ptr,
                                self.d_h_coeff.ptr,
                                self.d_pre_a.ptr,
                                self.d_normed.ptr,
                                cur_mi,
                                d as i32,
                                tc.hc_sinkhorn_iters as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                stream,
                            );
                        } else {
                            let next_norm = if l + 1 < self.layers.len() {
                                self.layers[l + 1].attn_norm.ptr
                            } else {
                                self.final_norm.ptr
                            };
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
                                self.d_streams.ptr,
                                b_self2,
                                b_peer2,
                                self.d_h_coeff.ptr as *const f32,
                                self.d_pre_b.ptr,
                                next_norm,
                                self.d_normed.ptr,
                                cur_mi,
                                d as i32,
                                tc.hc_sinkhorn_iters as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                stream,
                            );
                        }
                    } else {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(
                            self.d_streams.ptr,
                            b_self2,
                            b_peer2,
                            self.d_h_coeff.ptr as *const f32,
                            cur_mi,
                            d as i32,
                            tc.hc_sinkhorn_iters as i32,
                            tc.hc_eps,
                            stream,
                        );
                    }
                }
            }
        }
        }
        if do_prof {
            println!(
                "[prof] M={m} pos={start_pos} eng_ms={:.2} attn_ms={:.2} ar1_ms={:.2} ffn_ms={:.2} ar2_ms={:.2} tot_ms={:.2}",
                t_eng_us * 1e-3,
                t_attn_us * 1e-3,
                t_ar1_us * 1e-3,
                t_ffn_us * 1e-3,
                t_ar2_us * 1e-3,
                (t_eng_us + t_attn_us + t_ar1_us + t_ffn_us + t_ar2_us) * 1e-3
            );
        }
        if update_mtp {
            if let Some(mtp) = self.mtp.take() {
                unsafe {
                    self.exl3_proj(mtp.d_taps_f16.ptr, &mtp.main_proj, mtp.d_main_proj.ptr, cur_mi, 0, stream);
                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(mtp.d_main_proj.ptr, mtp.main_norm.ptr, mtp.d_main_x.ptr, cur_mi, d as i32, tc.rms_norm_eps, stream);
                    for ml in 0..mtp.layers.len() {
                        let mlw = &mtp.layers[ml];
                        self.exl3_proj(mtp.d_main_x.ptr, &mlw.wkv, self.d_kv.ptr, cur_mi, 0, stream);
                        let k_ptr = (mtp.kv_caches[ml].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
                        cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                            self.d_kv.ptr, mlw.kv_norm.ptr, k_ptr,
                            cur_mi, cur_start_pos, std::ptr::null(), SW_SLOT_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                            tc.rope_theta, 0, tc.rms_norm_eps, stream,
                        );
                    }
                }
                self.mtp = Some(mtp);
            }
        }
        self.pos += m;
        Ok((cur_m, cur_start_pos))
    }

    unsafe fn enqueue_update_mtp_aux(&self, mtp: &DsparkMtp, mi: i32, start_pos: i32, d_sp: *const i32, aux: CudaStream) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        self.exl3_proj_aux(mtp.d_taps_f16.ptr, &mtp.main_proj, mtp.d_main_proj.ptr, mi, 0, aux);
        cuda_ops::rad_cuda_rms_norm_bf16w_f16(mtp.d_main_proj.ptr, mtp.main_norm.ptr, mtp.d_main_x.ptr, mi, d as i32, tc.rms_norm_eps, aux);
        for ml in 0..mtp.layers.len() {
            let mlw = &mtp.layers[ml];
            self.exl3_proj_aux(mtp.d_main_x.ptr, &mlw.wkv, self.d_kv_aux.ptr, mi, 0, aux);
            let k_ptr = (mtp.kv_caches[ml].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                self.d_kv_aux.ptr, mlw.kv_norm.ptr, k_ptr,
                mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                tc.rope_theta, 0, tc.rms_norm_eps, aux,
            );
        }
    }

    unsafe fn enqueue_update_mtp_aux_tree(&self, mtp: &DsparkMtp, mi: i32, start_pos: i32, d_sp: *const i32, main_len: i32, fork_depth: i32, aux: CudaStream) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        self.exl3_proj_aux(mtp.d_taps_f16.ptr, &mtp.main_proj, mtp.d_main_proj.ptr, mi, 0, aux);
        cuda_ops::rad_cuda_rms_norm_bf16w_f16(mtp.d_main_proj.ptr, mtp.main_norm.ptr, mtp.d_main_x.ptr, mi, d as i32, tc.rms_norm_eps, aux);
        for ml in 0..mtp.layers.len() {
            let mlw = &mtp.layers[ml];
            self.exl3_proj_aux(mtp.d_main_x.ptr, &mlw.wkv, self.d_kv_aux.ptr, mi, 0, aux);
            let k_ptr = (mtp.kv_caches[ml].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv_aux.ptr, mlw.kv_norm.ptr, self.d_kv_aux.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
            cuda_ops::rad_cuda_rope_yarn_tree_f16(std::ptr::null_mut(), self.d_kv_aux.ptr, mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, tc.rope_theta, 0, 1.0f32, aux);
            cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_aux.ptr, self.d_kv_aux.ptr, k_ptr, k_ptr, mi, start_pos, d_sp, SW_SLOT_RING as i32, tc.head_dim as i32, aux);
        }
    }

    pub fn copy_kv_rows_all_layers(&mut self, src_pos: i32, dst_pos: i32, count: i32) -> Result<()> {
        if count <= 0 || src_pos == dst_pos {
            return Ok(());
        }
        let tc = &self.cfg.text_config;
        let stream: CudaStream = std::ptr::null_mut();
        let raw_off = self.kv_raw_base * tc.head_dim * 2;
        unsafe {
            for kv in &self.kv_caches {
                let kp = (kv.k_cache.ptr as *mut u8).add(raw_off) as *mut c_void;
                cuda_ops::rad_cuda_kv_copy_rows_f16(kp, src_pos, dst_pos, count, SW_SLOT_RING as i32, tc.head_dim as i32, stream);
            }
            if let Some(ref mtp) = self.mtp {
                for kv in &mtp.kv_caches {
                    let kp = (kv.k_cache.ptr as *mut u8).add(raw_off) as *mut c_void;
                    cuda_ops::rad_cuda_kv_copy_rows_f16(kp, src_pos, dst_pos, count, SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                }
            }
            for cs in &self.comp_slots {
                if cs.weights.ratio == 1 {
                    let cmp_off = self.kv_slot_base * tc.head_dim * 2;
                    let cp = (cs.comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
                    cuda_ops::rad_cuda_kv_copy_rows_f16(cp, src_pos, dst_pos, count, self.kv_slot_ctx as i32, tc.head_dim as i32, stream);
                } else {
                    if let Some(ref rk) = cs.raw_kv {
                        let rp = (rk.ptr as *mut u8).add(raw_off) as *mut c_void;
                        cuda_ops::rad_cuda_kv_copy_rows_f16(rp, src_pos, dst_pos, count, SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                    }
                    if let Some(ref rg) = cs.raw_gate {
                        let gp = (rg.ptr as *mut u8).add(raw_off) as *mut c_void;
                        cuda_ops::rad_cuda_kv_copy_rows_f16(gp, src_pos, dst_pos, count, SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                    }
                    let c0 = dst_pos / 2;
                    let c1 = (dst_pos + count) / 2;
                    let n_pairs = c1 - c0;
                    if n_pairs > 0 {
                        if let (Some(ref rk), Some(ref rg)) = (&cs.raw_kv, &cs.raw_gate) {
                            let rp = (rk.ptr as *const u8).add(raw_off) as *const c_void;
                            let gp = (rg.ptr as *const u8).add(raw_off) as *const c_void;
                            let cmp_off = (self.kv_slot_base / cs.weights.ratio) * tc.head_dim * 2;
                            let cp = (cs.comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
                            let c_start = c0;
                            let r_theta = tc.compress_rope_theta;
                            let r_orig = tc.rope_scaling.original_max_position_embeddings as i32;
                            cuda_ops::rad_cuda_csa2_compress_pair_f16(
                                rp,
                                gp,
                                cs.weights.norm.ptr,
                                cp,
                                c_start,
                                n_pairs,
                                std::ptr::null(),
                                n_pairs,
                                SW_SLOT_RING as i32,
                                tc.head_dim as i32,
                                tc.qk_rope_head_dim as i32,
                                r_theta,
                                r_orig,
                                tc.rms_norm_eps,
                                stream,
                            );
                            if let Some(islot) = self.idx_slots.iter().find(|s| s.layer_id == cs.layer_id) {
                                if let (Some(ref wk), Some(ref k_norm), Some(ref kc)) = (&islot.weights.wk, &islot.weights.k_norm, &islot.k_cache) {
                                    let comp_cap = (self.kv_slot_ctx / cs.weights.ratio).max(1) as i32;
                                    let idx_off = (self.kv_slot_base / cs.weights.ratio) * tc.index_head_dim * 2;
                                    let kp = (kc.ptr as *mut u8).add(idx_off) as *mut c_void;
                                    cuda_ops::rad_cuda_idx_gather_comp_new_f16(
                                        cp as *const c_void,
                                        self.d_kv_aux.ptr,
                                        c_start,
                                        n_pairs,
                                        std::ptr::null(),
                                        n_pairs,
                                        cs.weights.ratio as i32,
                                        comp_cap,
                                        stream,
                                    );
                                    self.exl3_proj(self.d_kv_aux.ptr, wk, self.d_idx_k_tmp.ptr, n_pairs, 0, stream);
                                    cuda_ops::rad_cuda_idx_k_norm_rope_scatter_f16(
                                        self.d_idx_k_tmp.ptr,
                                        k_norm.ptr,
                                        kp,
                                        c_start,
                                        n_pairs,
                                        std::ptr::null(),
                                        n_pairs,
                                        cs.weights.ratio as i32,
                                        comp_cap,
                                        tc.qk_rope_head_dim as i32,
                                        r_theta,
                                        r_orig,
                                        tc.rms_norm_eps,
                                        stream,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            for islot in &self.idx_slots {
                let ratio = tc.compress_ratios.get(islot.layer_id).copied().unwrap_or(0);
                if ratio == 1 {
                    if let Some(ref kc) = islot.k_cache {
                        let idx_off = self.kv_slot_base * tc.index_head_dim * 2;
                        let kp = (kc.ptr as *mut u8).add(idx_off) as *mut c_void;
                        cuda_ops::rad_cuda_kv_copy_rows_f16(kp, src_pos, dst_pos, count, self.kv_slot_ctx as i32, tc.index_head_dim as i32, stream);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn step_batch_tree(&mut self, tokens: &[i32], main_len: usize, fork_depth: usize, comm: &mut Tp2Comm) -> Result<Vec<i32>> {
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let m = tokens.len();
        let mi = m as i32;
        let start_pos = self.pos as i32;
        let stream: CudaStream = std::ptr::null_mut();

        if self.tok_history.len() < self.pos + main_len {
            self.tok_history.resize(self.pos + main_len, 2);
        }
        for i in 0..main_len {
            self.tok_history[self.pos + i] = tokens[i];
        }

        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, m * 4) };
        self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
        unsafe {
            self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, stream);
        }

        let sp_arr = [start_pos, main_len as i32, fork_depth as i32, 0i32];
        let sp_bytes = unsafe { std::slice::from_raw_parts(sp_arr.as_ptr() as *const u8, 16) };
        self.d_start_pos.copy_from(sp_bytes, Some(stream)).map_err(CudaFail)?;
        let rdma_ptrs = comm.rdma_ptrs();
        let (branch_dst0, branch_dst1) = (rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr), comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr));
        let use_graph = matches!(m, 2..=24) && rdma_ptrs.is_some();
        let d_sp_ptr = self.d_start_pos.ptr as *const i32;

        let mut cur_engram_pf = if !self.engram_layers.is_empty() {
            let mut pbuf = [0u8; 12];
            if self.rank == 0 {
                for k in 0..3 {
                    let back = 3 - k;
                    let v = if self.pos >= back {
                        self.tok_history.get(self.pos - back).copied().unwrap_or(2)
                    } else {
                        -1i32
                    };
                    pbuf[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            if self.world > 1 && self.engram_host_rank != 0 {
                comm.bcast_small_rdma(0, &mut pbuf)?;
            }
            if self.rank == self.engram_host_rank {
                let mut seq = Vec::with_capacity(3 + main_len);
                for k in 0..3 {
                    let v = i32::from_le_bytes([pbuf[k * 4], pbuf[k * 4 + 1], pbuf[k * 4 + 2], pbuf[k * 4 + 3]]);
                    seq.push(v);
                }
                seq.extend_from_slice(&tokens[..main_len]);
                let mut ctx4 = Vec::with_capacity(m);
                for mr in 0..m {
                    if mr < main_len {
                        let i = 3 + mr;
                        ctx4.push([seq[i], seq[i - 1], seq[i - 2], seq[i - 3]]);
                    } else {
                        let fi = mr - main_len;
                        let c0 = tokens[mr];
                        let c1 = if fi == 0 { seq[3 + fork_depth] } else { tokens[mr - 1] };
                        let c2 = if fi == 0 { seq[2 + fork_depth] } else if fi == 1 { seq[3 + fork_depth] } else { tokens[mr - 2] };
                        let c3 = if fi == 0 { seq[1 + fork_depth] } else if fi == 1 { seq[2 + fork_depth] } else if fi == 2 { seq[3 + fork_depth] } else { tokens[mr - 3] };
                        ctx4.push([c0, c1, c2, c3]);
                    }
                }
                self.engram_host.as_ref().map(|eh| eh.start_prefetch_ctx(&ctx4))
            } else {
                None
            }
        } else {
            None
        };

        for l in 0..self.layers.len() {
            if let Some(e_idx) = self.engram_layers.iter().position(|e| e.layer_id == l) {
                let table_idx = self.engram_layers[e_idx].table_idx;
                let eng_bytes = m * 24 * 264;
                if self.rank == self.engram_host_rank {
                    let row_buf = cur_engram_pf.as_mut().unwrap().take_table(table_idx)?;
                    let bytes = row_buf.as_bytes();
                    if self.world > 1 {
                        let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(bytes), bytes.len())?;
                    }
                    self.d_attn_out.copy_from(bytes, Some(stream)).map_err(CudaFail)?;
                } else {
                    let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, eng_bytes)?;
                    self.d_attn_out.copy_from(&row_bytes, Some(stream)).map_err(CudaFail)?;
                }
                unsafe {
                    cuda_ops::rad_cuda_engram_decode_fp8_to_f16(self.d_attn_out.ptr, self.d_engram_in.ptr, (m * 24) as i32, stream);
                    let ew = &self.engram_layers[e_idx];
                    self.exl3_proj(self.d_engram_in.ptr, &ew.wkv, self.d_engram_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_engram_gate_f32(self.d_streams.ptr, self.d_engram_kv.ptr, ew.q_weight.ptr, ew.k_weight.ptr, mi, d as i32, tc.rms_norm_eps, stream);
                }
            }
            if use_graph {
                let gkey = (l, m, self.kv_slot_base, self.kv_slot_ctx, self.dsa_slot_valid);
                if !self.tree_attn_graphs.contains_key(&gkey) {
                    let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
                    let prev_mix = if l > 0 && !has_engram {
                        comm.rdma_ptrs_slot(1).map(|(s, r)| (s as *const c_void, r as *const c_void))
                    } else {
                        None
                    };
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_attn_half_tree(l, m, start_pos, d_sp_ptr, -1, -1, prev_mix, branch_dst0, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.tree_attn_graphs.insert(gkey, g);
                }
                self.tree_attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_attn_half_tree(l, m, start_pos, std::ptr::null(), main_len as i32, fork_depth as i32, None, branch_dst0, stream);
                }
            }
            let pf0 = Some((self.layers[l].shared_w1.trellis.ptr as *const c_void, self.layers[l].shared_w1.trellis.len));
            let (b_self, b_peer) = self.exchange_branch_slot_pf(m, 0, pf0, comm)?;
            if use_graph {
                let gkey = (l, m);
                if !self.ffn_graphs.contains_key(&gkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_ffn_half(l, mi, b_self, b_peer, branch_dst1, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.ffn_graphs.insert(gkey, g);
                }
                self.ffn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_ffn_half(l, mi, b_self, b_peer, branch_dst1, stream);
                }
            }
            let pf1 = if l + 1 < self.layers.len() {
                Some((self.layers[l + 1].wq_a.trellis.ptr as *const c_void, self.layers[l + 1].wq_a.trellis.len))
            } else {
                None
            };
            let (b_self2, b_peer2) = self.exchange_branch_slot_pf(m, 1, pf1, comm)?;
            let next_is_engram = l + 1 < self.layers.len() && self.engram_layers.iter().any(|e| e.layer_id == l + 1);
            if !(use_graph && !next_is_engram && l + 1 < self.layers.len()) {
                unsafe {
                    if !next_is_engram {
                        let next_norm = if l + 1 < self.layers.len() { self.layers[l + 1].attn_norm.ptr } else { self.final_norm.ptr };
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, next_norm, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    } else {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                    }
                }
            }
        }
        self.pos += main_len;

        let has_mtp = self.mtp.is_some();
        unsafe {
            if has_mtp {
                self.aux_stream.fork(stream);
                if let Some(ref mtp) = self.mtp {
                    self.enqueue_update_mtp_aux_tree(mtp, mi, start_pos, d_sp_ptr, -1, -1, self.aux_stream.stream);
                }
            }
            self.head_proj_cert(self.d_normed.ptr, self.d_logits.ptr, mi, comm, stream);
            cuda_ops::rad_cuda_argmax_f16(
                self.d_logits.ptr,
                self.d_arg_vals.ptr,
                self.d_arg_ids.ptr,
                self.d_best_val.ptr,
                self.d_best_id.ptr,
                mi,
                self.head.n as i32,
                stream,
            );
            if has_mtp {
                self.aux_stream.join(stream);
            }
        }
        rad_cuda::sync_device().map_err(CudaFail)?;
        let mut best_vals = self.d_best_val.as_f32_slice()[..m].to_vec();
        let mut best_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_best_id.ptr as *const i32, m) }.to_vec();
        let offset = (self.rank * self.head.n) as i32;
        for id in &mut best_ids {
            *id += offset;
        }
        comm.all_reduce_argmax(&mut best_vals, &mut best_ids)?;
        Ok(best_ids)
    }

    pub fn step_batch_tree_multi(
        &mut self,
        tokens: &[i32],
        main_len: usize,
        pos_off: &[i32],
        anc_mask: &[u32],
        comp_lim_off: &[i32],
        parent_row: &[i32],
        comm: &mut Tp2Comm,
    ) -> Result<Vec<i32>> {
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let m = tokens.len();
        let mi = m as i32;
        let start_pos = self.pos as i32;
        let stream: CudaStream = std::ptr::null_mut();

        if self.tok_history.len() < self.pos + main_len {
            self.tok_history.resize(self.pos + main_len, 2);
        }
        for i in 0..main_len {
            self.tok_history[self.pos + i] = tokens[i];
        }

        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, m * 4) };
        self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
        unsafe {
            self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, stream);
        }

        let mut sp_arr = [0i32; 100];
        sp_arr[0] = start_pos;
        sp_arr[1] = -2i32;
        sp_arr[2] = 0i32;
        sp_arr[3] = main_len as i32;
        for mr in 0..m.min(32) {
            sp_arr[4 + mr] = pos_off[mr];
            sp_arr[36 + mr] = anc_mask[mr] as i32;
            sp_arr[68 + mr] = comp_lim_off[mr];
        }
        let sp_bytes = unsafe { std::slice::from_raw_parts(sp_arr.as_ptr() as *const u8, 400) };
        self.d_start_pos.copy_from(sp_bytes, Some(stream)).map_err(CudaFail)?;
        let rdma_ptrs = comm.rdma_ptrs();
        let (branch_dst0, branch_dst1) = (
            rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr),
            comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr),
        );
        let use_graph = matches!(m, 2..=32) && rdma_ptrs.is_some();
        let d_sp_ptr = self.d_start_pos.ptr as *const i32;

        let mut cur_engram_pf = if !self.engram_layers.is_empty() {
            let mut pbuf = [0u8; 12];
            if self.rank == 0 {
                for k in 0..3 {
                    let back = 3 - k;
                    let v = if self.pos >= back {
                        self.tok_history.get(self.pos - back).copied().unwrap_or(2)
                    } else {
                        -1i32
                    };
                    pbuf[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            if self.world > 1 && self.engram_host_rank != 0 {
                comm.bcast_small_rdma(0, &mut pbuf)?;
            }
            if self.rank == self.engram_host_rank {
                let mut prev3 = [-1i32; 3];
                for k in 0..3 {
                    prev3[k] = i32::from_le_bytes([pbuf[k * 4], pbuf[k * 4 + 1], pbuf[k * 4 + 2], pbuf[k * 4 + 3]]);
                }
                let mut ctx4 = Vec::with_capacity(m);
                for mr in 0..m {
                    let mut c = [tokens[mr], -1i32, -1i32, -1i32];
                    let mut cur_p = parent_row[mr];
                    let mut back_from_start = 0usize;
                    for k in 1..4usize {
                        if cur_p >= 0 {
                            c[k] = tokens[cur_p as usize];
                            cur_p = parent_row[cur_p as usize];
                        } else {
                            if back_from_start < 3 {
                                c[k] = prev3[2 - back_from_start];
                            }
                            back_from_start += 1;
                        }
                    }
                    ctx4.push(c);
                }
                self.engram_host.as_ref().map(|eh| eh.start_prefetch_ctx(&ctx4))
            } else {
                None
            }
        } else {
            None
        };

        let use_ring = use_graph && comm.rdma_ring_active();
        if use_ring {
            let n_layers = self.layers.len();
            let mut seg_ranges: Vec<(usize, usize)> = Vec::new();
            let mut s0 = 0usize;
            for l in 1..n_layers {
                if self.engram_layers.iter().any(|e| e.layer_id == l) {
                    seg_ranges.push((s0, l));
                    s0 = l;
                }
            }
            seg_ranges.push((s0, n_layers));
            let (rs0, rr0) = comm.rdma_ptrs_slot(0).unwrap();
            let (rs1, rr1) = comm.rdma_ptrs_slot(1).unwrap();
            let n_bytes = m * d * 2;
            for (seg_idx, &(seg_start, seg_end)) in seg_ranges.iter().enumerate() {
                let seg_e_idx = self.engram_layers.iter().position(|e| e.layer_id == seg_start);
                if let Some(e_idx) = seg_e_idx {
                    self.fetch_engram_table_ring(e_idx, m, &mut cur_engram_pf, comm, stream)?;
                }
                let mkey = (seg_idx, m, self.kv_slot_base, self.kv_slot_ctx, self.dsa_slot_valid);
                if !self.mega_tree_graphs.contains_key(&mkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            if let Some(e_idx) = seg_e_idx {
                                self.enqueue_engram_wkv_gate_from(e_idx, self.d_engram_raw[e_idx].ptr, m, comm, true, gs);
                            }
                            for l in seg_start..seg_end {
                                let prev_mix = if l > seg_start {
                                    Some((rs1 as *const c_void, rr1 as *const c_void))
                                } else {
                                    None
                                };
                                self.enqueue_attn_half_tree(l, m, start_pos, d_sp_ptr, -1, -1, prev_mix, branch_dst0, gs);
                                comm.rdma_ring_enqueue(0, n_bytes, gs);
                                self.enqueue_ffn_half(l, mi, rs0 as *const c_void, rr0 as *const c_void, branch_dst1, gs);
                                comm.rdma_ring_enqueue(1, n_bytes, gs);
                            }
                            if seg_end < n_layers {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                            } else {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, self.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            }
                        })
                    }
                    .map_err(CudaFail)?;
                    if self.mega_tree_graphs.len() >= 18 {
                        let cur_base = self.kv_slot_base;
                        self.mega_tree_graphs.retain(|k, _| k.2 == cur_base);
                        if self.mega_tree_graphs.len() >= 18 {
                            self.mega_tree_graphs.clear();
                        }
                    }
                    self.mega_tree_graphs.insert(mkey, g);
                }
                self.mega_tree_graphs.get(&mkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            }
        } else {
        for l in 0..self.layers.len() {
            if let Some(e_idx) = self.engram_layers.iter().position(|e| e.layer_id == l) {
                let table_idx = self.engram_layers[e_idx].table_idx;
                let eng_bytes = m * 24 * 264;
                if self.rank == self.engram_host_rank {
                    let row_buf = cur_engram_pf.as_mut().unwrap().take_table(table_idx)?;
                    let bytes = row_buf.as_bytes();
                    if self.world > 1 {
                        let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(bytes), bytes.len())?;
                    }
                    self.d_attn_out.copy_from(bytes, Some(stream)).map_err(CudaFail)?;
                } else {
                    let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, eng_bytes)?;
                    self.d_attn_out.copy_from(&row_bytes, Some(stream)).map_err(CudaFail)?;
                }
                unsafe {
                    cuda_ops::rad_cuda_engram_decode_fp8_to_f16(self.d_attn_out.ptr, self.d_engram_in.ptr, (m * 24) as i32, stream);
                    let ew = &self.engram_layers[e_idx];
                    self.exl3_proj(self.d_engram_in.ptr, &ew.wkv, self.d_engram_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_engram_gate_f32(self.d_streams.ptr, self.d_engram_kv.ptr, ew.q_weight.ptr, ew.k_weight.ptr, mi, d as i32, tc.rms_norm_eps, stream);
                }
            }
            if use_graph {
                let gkey = (l, m, self.kv_slot_base, self.kv_slot_ctx, self.dsa_slot_valid);
                if !self.tree_attn_graphs.contains_key(&gkey) {
                    let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
                    let prev_mix = if l > 0 && !has_engram {
                        comm.rdma_ptrs_slot(1).map(|(s, r)| (s as *const c_void, r as *const c_void))
                    } else {
                        None
                    };
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_attn_half_tree(l, m, start_pos, d_sp_ptr, -1, -1, prev_mix, branch_dst0, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.tree_attn_graphs.insert(gkey, g);
                }
                self.tree_attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_attn_half_tree(l, m, start_pos, d_sp_ptr, -1, -1, None, branch_dst0, stream);
                }
            }
            let pf0 = Some((self.layers[l].shared_w1.trellis.ptr as *const c_void, self.layers[l].shared_w1.trellis.len));
            let (b_self, b_peer) = self.exchange_branch_slot_pf(m, 0, pf0, comm)?;
            if use_graph {
                let gkey = (l, m);
                if !self.ffn_graphs.contains_key(&gkey) {
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_ffn_half(l, mi, b_self, b_peer, branch_dst1, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.ffn_graphs.insert(gkey, g);
                }
                self.ffn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_ffn_half(l, mi, b_self, b_peer, branch_dst1, stream);
                }
            }
            let pf1 = if l + 1 < self.layers.len() {
                Some((self.layers[l + 1].wq_a.trellis.ptr as *const c_void, self.layers[l + 1].wq_a.trellis.len))
            } else {
                None
            };
            let (b_self2, b_peer2) = self.exchange_branch_slot_pf(m, 1, pf1, comm)?;
            let next_is_engram = l + 1 < self.layers.len() && self.engram_layers.iter().any(|e| e.layer_id == l + 1);
            if !(use_graph && !next_is_engram && l + 1 < self.layers.len()) {
                unsafe {
                    if !next_is_engram {
                        let next_norm = if l + 1 < self.layers.len() { self.layers[l + 1].attn_norm.ptr } else { self.final_norm.ptr };
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, next_norm, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    } else {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                    }
                }
            }
        }
        }
        self.pos += main_len;

        let has_mtp = self.mtp.is_some();
        if use_graph {
            let hkey = (m, self.kv_slot_base, self.kv_slot_ctx);
            if !self.tree_head_graphs.contains_key(&hkey) {
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
                        if has_mtp {
                            self.aux_stream.fork(gs);
                            if let Some(ref mtp) = self.mtp {
                                self.enqueue_update_mtp_aux_tree(mtp, mi, start_pos, d_sp_ptr, -1, -1, self.aux_stream.stream);
                            }
                        }
                        self.head_proj_cert(self.d_normed.ptr, self.d_logits.ptr, mi, comm, gs);
                        cuda_ops::rad_cuda_argmax_f16(
                            self.d_logits.ptr,
                            self.d_arg_vals.ptr,
                            self.d_arg_ids.ptr,
                            self.d_best_val.ptr,
                            self.d_best_id.ptr,
                            mi,
                            self.head.n as i32,
                            gs,
                        );
                        if has_mtp {
                            self.aux_stream.join(gs);
                        }
                    })
                }
                .map_err(CudaFail)?;
                self.tree_head_graphs.insert(hkey, g);
            }
            self.tree_head_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
        unsafe {
            if has_mtp {
                self.aux_stream.fork(stream);
                if let Some(ref mtp) = self.mtp {
                    self.enqueue_update_mtp_aux_tree(mtp, mi, start_pos, d_sp_ptr, -1, -1, self.aux_stream.stream);
                }
            }
            self.head_proj_cert(self.d_normed.ptr, self.d_logits.ptr, mi, comm, stream);
            cuda_ops::rad_cuda_argmax_f16(
                self.d_logits.ptr,
                self.d_arg_vals.ptr,
                self.d_arg_ids.ptr,
                self.d_best_val.ptr,
                self.d_best_id.ptr,
                mi,
                self.head.n as i32,
                stream,
            );
            if has_mtp {
                self.aux_stream.join(stream);
            }
        }
        }
        rad_cuda::sync_device().map_err(CudaFail)?;
        let mut best_vals = self.d_best_val.as_f32_slice()[..m].to_vec();
        let mut best_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_best_id.ptr as *const i32, m) }.to_vec();
        let offset = (self.rank * self.head.n) as i32;
        for id in &mut best_ids {
            *id += offset;
        }
        comm.all_reduce_argmax(&mut best_vals, &mut best_ids)?;
        Ok(best_ids)
    }

    pub fn start_r1_engram_plan(&mut self, plan: &[i32]) {
        self.pending_engram.clear();
        self.r1_engram_plan = None;
        if plan.len() <= 3 || self.engram_layers.is_empty() {
            return;
        }
        let Some(ref eh) = self.engram_host else {
            return;
        };
        let n = plan.len() - 3;
        let chunk_sz = std::env::var("RAD_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8192)
            .clamp(512, SW_SLOT_RING.saturating_sub(256));
        let plan_chunks = prefill_chunk_plan(n, chunk_sz);
        let chunks: Vec<(usize, usize)> = plan_chunks.into_iter().map(|(cs, cl, _)| (cs, cl)).collect();
        let fh = plan.to_vec();
        let init_q = chunks.len().min(2);
        for k in 0..init_q {
            let (cs, cl) = chunks[k];
            self.pending_engram.push_back(eh.start_prefetch_seq(&fh, 3 + cs, cl));
        }
        self.r1_engram_plan = Some((fh, chunks, init_q));
    }

    pub fn clear_r1_engram_plan(&mut self) {
        self.pending_engram.clear();
        self.r1_engram_plan = None;
    }

    pub fn set_vision_spans(&mut self, spans: Vec<(usize, usize, usize)>, bf16_bytes: &[u8]) -> Result<()> {
        if spans.is_empty() || bf16_bytes.is_empty() {
            self.vis_spans.clear();
            self.d_vis_rows = None;
            return Ok(());
        }
        let mut buf = CudaBuf::new(bf16_bytes.len()).map_err(CudaFail)?;
        buf.copy_from(bf16_bytes, None).map_err(CudaFail)?;
        self.d_vis_rows = Some(buf);
        self.vis_spans = spans;
        Ok(())
    }

    pub fn clear_vision_spans(&mut self) {
        self.vis_spans.clear();
        self.d_vis_rows = None;
    }

    pub fn step_batch_no_head(&mut self, tokens: &[i32], comm: &mut Tp2Comm, update_mtp: bool) -> Result<()> {
        let _ = self.forward_layers(tokens, comm, update_mtp, !update_mtp, false)?;
        if tokens.len() <= 64 && comm.rdma_ring_active() {
            rad_cuda::sync_stream(std::ptr::null_mut()).map_err(CudaFail)?;
        }
        Ok(())
    }

    pub fn step_batch_no_head_shrink(&mut self, tokens: &[i32], comm: &mut Tp2Comm) -> Result<()> {
        let _ = self.forward_layers(tokens, comm, true, false, true)?;
        Ok(())
    }

    pub fn step_batch(&mut self, tokens: &[i32], comm: &mut Tp2Comm) -> Result<Vec<i32>> {
        let m = tokens.len();
        let start_pos = self.pos as i32;
        let _ = self.forward_layers(tokens, comm, false, false, false)?;
        let stream: CudaStream = std::ptr::null_mut();
        let has_mtp = self.mtp.is_some();
        let use_head_graph = matches!(m, 1..=32 | 48 | 64)
            && comm.rdma_ptrs().is_some();
        if use_head_graph {
            let hkey = (m, self.kv_slot_base, self.kv_slot_ctx);
            if !self.head_mtp_graphs.contains_key(&hkey) {
                let d_sp = self.d_start_pos.ptr as *const i32;
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
                        if has_mtp {
                            self.aux_stream.fork(gs);
                            if let Some(ref mtp) = self.mtp {
                                self.enqueue_update_mtp_aux(mtp, m as i32, start_pos, d_sp, self.aux_stream.stream);
                            }
                        }
                        self.head_proj_cert(self.d_normed.ptr, self.d_logits.ptr, m as i32, comm, gs);
                        cuda_ops::rad_cuda_argmax_f16(
                            self.d_logits.ptr,
                            self.d_arg_vals.ptr,
                            self.d_arg_ids.ptr,
                            self.d_best_val.ptr,
                            self.d_best_id.ptr,
                            m as i32,
                            self.head.n as i32,
                            gs,
                        );
                        if has_mtp {
                            self.aux_stream.join(gs);
                        }
                    })
                }
                .map_err(CudaFail)?;
                self.head_mtp_graphs.insert(hkey, g);
            }
            self.head_mtp_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
            unsafe {
                if has_mtp {
                    self.aux_stream.fork(stream);
                    if let Some(ref mtp) = self.mtp {
                        self.enqueue_update_mtp_aux(mtp, m as i32, start_pos, std::ptr::null(), self.aux_stream.stream);
                    }
                }
                self.head_proj_cert(self.d_normed.ptr, self.d_logits.ptr, m as i32, comm, stream);
                cuda_ops::rad_cuda_argmax_f16(
                    self.d_logits.ptr,
                    self.d_arg_vals.ptr,
                    self.d_arg_ids.ptr,
                    self.d_best_val.ptr,
                    self.d_best_id.ptr,
                    m as i32,
                    self.head.n as i32,
                    stream,
                );
                if has_mtp {
                    self.aux_stream.join(stream);
                }
            }
        }
        rad_cuda::sync_device().map_err(CudaFail)?;
        let mut best_vals = self.d_best_val.as_f32_slice()[..m].to_vec();
        let mut best_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_best_id.ptr as *const i32, m) }.to_vec();
        let offset = (self.rank * self.head.n) as i32;
        for id in &mut best_ids {
            *id += offset;
        }
        comm.all_reduce_argmax(&mut best_vals, &mut best_ids)?;
        Ok(best_ids)
    }

    pub fn step_batch_last(&mut self, tokens: &[i32], comm: &mut Tp2Comm) -> Result<i32> {
        let (final_m, final_sp) = self.forward_layers(tokens, comm, false, false, true)?;
        let d = self.cfg.text_config.hidden_size;
        let stream: CudaStream = std::ptr::null_mut();
        let last = final_m - 1;
        let has_mtp = self.mtp.is_some();
        unsafe {
            if has_mtp {
                self.aux_stream.fork(stream);
                if let Some(ref mtp) = self.mtp {
                    self.enqueue_update_mtp_aux(mtp, final_m as i32, final_sp, std::ptr::null(), self.aux_stream.stream);
                }
            }
            let head_in = (self.d_normed.ptr as *const u8).add(last * d * 2) as *const c_void;
            self.head_proj_cert(head_in, self.d_logits.ptr, 1, comm, stream);
            cuda_ops::rad_cuda_argmax_f16(
                self.d_logits.ptr,
                self.d_arg_vals.ptr,
                self.d_arg_ids.ptr,
                self.d_best_val.ptr,
                self.d_best_id.ptr,
                1,
                self.head.n as i32,
                stream,
            );
            if has_mtp {
                self.aux_stream.join(stream);
            }
        }
        rad_cuda::sync_device().map_err(CudaFail)?;
        let mut best_vals = [self.d_best_val.as_f32_slice()[0]];
        let mut best_ids = [unsafe { *(self.d_best_id.ptr as *const i32) }];
        best_ids[0] += (self.rank * self.head.n) as i32;
        comm.all_reduce_argmax(&mut best_vals, &mut best_ids)?;
        Ok(best_ids[0])
    }

    pub fn step_batch_topk(&mut self, tokens: &[i32], comm: &mut Tp2Comm) -> Result<Vec<Vec<(f32, i32)>>> {
        let m = tokens.len();
        let start_pos = self.pos as i32;
        let _ = self.forward_layers(tokens, comm, false, false, false)?;
        let stream: CudaStream = std::ptr::null_mut();
        let has_mtp = self.mtp.is_some();
        let use_graph = matches!(m, 1..=24 | 32 | 48 | 64) && comm.rdma_ptrs().is_some();
        if use_graph {
            let d_sp_ptr = self.d_start_pos.ptr as *const i32;
            let hkey = (m, self.kv_slot_base, self.kv_slot_ctx);
            if !self.head_topk_graphs.contains_key(&hkey) {
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
                        if has_mtp {
                            self.aux_stream.fork(gs);
                            if let Some(ref mtp) = self.mtp {
                                self.enqueue_update_mtp_aux(mtp, m as i32, start_pos, d_sp_ptr, self.aux_stream.stream);
                            }
                        }
                        self.head_proj(self.d_normed.ptr, self.d_logits.ptr, m as i32, gs);
                        cuda_ops::rad_cuda_topk32_f16(
                            self.d_logits.ptr,
                            self.d_topk_vals.ptr,
                            self.d_topk_ids_out.ptr,
                            m as i32,
                            self.head.n as i32,
                            gs,
                        );
                        if has_mtp {
                            self.aux_stream.join(gs);
                        }
                    })
                }
                .map_err(CudaFail)?;
                self.head_topk_graphs.insert(hkey, g);
            }
            self.head_topk_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
            unsafe {
                if has_mtp {
                    self.aux_stream.fork(stream);
                    if let Some(ref mtp) = self.mtp {
                        self.enqueue_update_mtp_aux(mtp, m as i32, start_pos, std::ptr::null(), self.aux_stream.stream);
                    }
                }
                self.head_proj(self.d_normed.ptr, self.d_logits.ptr, m as i32, stream);
                cuda_ops::rad_cuda_topk32_f16(
                    self.d_logits.ptr,
                    self.d_topk_vals.ptr,
                    self.d_topk_ids_out.ptr,
                    m as i32,
                    self.head.n as i32,
                    stream,
                );
                if has_mtp {
                    self.aux_stream.join(stream);
                }
            }
        }
        rad_cuda::sync_device().map_err(CudaFail)?;
        let n_tot = m * 32;
        let local_vals = self.d_topk_vals.as_f32_slice()[..n_tot].to_vec();
        let mut local_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_topk_ids_out.ptr as *const i32, n_tot) }.to_vec();
        let offset = (self.rank * self.head.n) as i32;
        for id in &mut local_ids {
            *id += offset;
        }
        let (all_v, all_i) = comm.all_gather_topk(&local_vals, &local_ids)?;
        let world = comm.world_size();
        let mut rows = Vec::with_capacity(m);
        for r in 0..m {
            let mut row = Vec::with_capacity(32 * world);
            for k in 0..32 {
                let idx = r * 32 + k;
                row.push((all_v[idx], all_i[idx]));
            }
            if world > 1 {
                for k in 0..32 {
                    let idx = n_tot + r * 32 + k;
                    row.push((all_v[idx], all_i[idx]));
                }
            }
            row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            rows.push(row);
        }
        Ok(rows)
    }

    pub fn step_batch_last_topk(&mut self, tokens: &[i32], comm: &mut Tp2Comm) -> Result<Vec<(f32, i32)>> {
        let (final_m, final_sp) = self.forward_layers(tokens, comm, false, false, true)?;
        let d = self.cfg.text_config.hidden_size;
        let stream: CudaStream = std::ptr::null_mut();
        let last = final_m - 1;
        let has_mtp = self.mtp.is_some();
        unsafe {
            if has_mtp {
                self.aux_stream.fork(stream);
                if let Some(ref mtp) = self.mtp {
                    self.enqueue_update_mtp_aux(mtp, final_m as i32, final_sp, std::ptr::null(), self.aux_stream.stream);
                }
            }
            let head_in = (self.d_normed.ptr as *const u8).add(last * d * 2) as *const c_void;
            self.head_proj(head_in, self.d_logits.ptr, 1, stream);
            cuda_ops::rad_cuda_topk32_f16(
                self.d_logits.ptr,
                self.d_topk_vals.ptr,
                self.d_topk_ids_out.ptr,
                1,
                self.head.n as i32,
                stream,
            );
            if has_mtp {
                self.aux_stream.join(stream);
            }
        }
        rad_cuda::sync_device().map_err(CudaFail)?;
        let local_vals = self.d_topk_vals.as_f32_slice()[..32].to_vec();
        let mut local_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_topk_ids_out.ptr as *const i32, 32) }.to_vec();
        let offset = (self.rank * self.head.n) as i32;
        for id in &mut local_ids {
            *id += offset;
        }
        let (all_v, all_i) = comm.all_gather_topk(&local_vals, &local_ids)?;
        let mut row: Vec<(f32, i32)> = all_v.into_iter().zip(all_i.into_iter()).collect();
        row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        Ok(row)
    }

    pub fn prefill_tokens_sampled(&mut self, tokens: &[i32], params: &SamplingParams, seed: u64, comm: &mut Tp2Comm) -> Result<i32> {
        if !params.needs_sampling() {
            return self.prefill_tokens(tokens, comm);
        }
        if tokens.is_empty() {
            return Ok(self.cfg.bos_token_id);
        }
        let n = tokens.len();
        let chunk_sz = std::env::var("RAD_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8192)
            .clamp(512, SW_SLOT_RING.saturating_sub(256));
        let plan_chunks = prefill_chunk_plan(n, chunk_sz);
        self.pending_engram.clear();
        let mut full_hist: Option<(Vec<i32>, usize, Vec<(usize, usize)>, usize)> = None;
        let mut sent_r1_plan = false;
        if self.rank == 0 && !self.engram_layers.is_empty() && plan_chunks.len() > 1 {
            if self.engram_host_rank != 0 {
                let mut plan = Vec::with_capacity(3 + n);
                for k in 0..3 {
                    let back = 3 - k;
                    let tok = if self.pos >= back {
                        self.tok_history.get(self.pos - back).copied().unwrap_or(2)
                    } else {
                        -1
                    };
                    plan.push(tok);
                }
                plan.extend_from_slice(tokens);
                comm.broadcast_cmd_i32_vec(18u32, &plan)?;
                sent_r1_plan = true;
            } else if let Some(ref eh) = self.engram_host {
                let p0 = self.pos;
                let mut fh = Vec::with_capacity(p0 + n);
                let keep = p0.min(self.tok_history.len());
                fh.extend_from_slice(&self.tok_history[..keep]);
                if keep < p0 {
                    fh.resize(p0, 2);
                }
                fh.extend_from_slice(tokens);
                let chunks: Vec<(usize, usize)> = plan_chunks.iter().map(|&(cs, cl, _)| (cs, cl)).collect();
                let init_q = chunks.len().min(2);
                for k in 0..init_q {
                    let (cs, cl) = chunks[k];
                    self.pending_engram.push_back(eh.start_prefetch_seq(&fh, p0 + cs, cl));
                }
                full_hist = Some((fh, p0, chunks, init_q));
            }
        }
        let n_chunks = plan_chunks.len();
        for (ci, &(cs, cl, mode)) in plan_chunks.iter().enumerate() {
            if ci + 1 == n_chunks {
                break;
            }
            let chunk = &tokens[cs..cs + cl];
            if mode == 2 {
                comm.broadcast_cmd_i32_vec(26u32, chunk)?;
                self.step_batch_no_head_shrink(chunk, comm)?;
            } else {
                let need_mtp = mode == 0;
                let cmd = if need_mtp { 1u32 } else { 7u32 };
                comm.broadcast_cmd_i32_vec(cmd, chunk)?;
                self.step_batch_no_head(chunk, comm, need_mtp)?;
            }
            if let Some((ref fh, p0, ref chunks, ref mut next_q)) = full_hist {
                if *next_q < chunks.len() {
                    if let Some(ref eh) = self.engram_host {
                        let (ncs, ncl) = chunks[*next_q];
                        self.pending_engram.push_back(eh.start_prefetch_seq(fh, p0 + ncs, ncl));
                        *next_q += 1;
                    }
                }
            }
        }
        let (last_cs, last_cl, _) = *plan_chunks.last().unwrap();
        let last_chunk = &tokens[last_cs..last_cs + last_cl];
        comm.broadcast_cmd_i32_vec(14u32, last_chunk)?;
        let cands = self.step_batch_last_topk(last_chunk, comm)?;
        if sent_r1_plan {
            let mut c19 = 19u32;
            let _ = comm.broadcast_u32(&mut c19);
        }
        self.pending_engram.clear();
        Ok(sample_from_candidates(&cands, &[], None, params, seed))
    }

    pub fn step_decode(&mut self, token_id: i32, comm: &mut Tp2Comm) -> Result<i32> {
        let out = self.step_batch(&[token_id], comm)?;
        Ok(out[0])
    }

    pub fn profile_step(&mut self, token_id: i32, comm: &mut Tp2Comm) -> Result<()> {
        for &(m_prof, sp_prof) in &[(1usize, self.pos as i32), (6usize, self.pos as i32), (11usize, self.pos as i32), (16usize, self.pos as i32), (2048usize, 2048i32), (4096usize, 4096i32), (6144usize, 6144i32)] {
            self.profile_batch_m(token_id, m_prof, sp_prof, comm, false)?;
            self.profile_batch_m(token_id, m_prof, sp_prof, comm, true)?;
        }
        Ok(())
    }

    fn profile_batch_m(&mut self, token_id: i32, m: usize, start_pos: i32, comm: &mut Tp2Comm, print_out: bool) -> Result<()> {
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let mi = m as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let stream: CudaStream = std::ptr::null_mut();
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let (branch_dst0, branch_dst1) = (comm.rdma_ptrs_slot(0).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr), comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr));
        let sync_t = || -> f64 {
            let _ = rad_cuda::sync_device();
            0.0
        };
        let toks: Vec<i32> = (0..m).map(|i| if i == 0 { token_id } else { 1000 + ((i * 37) % 30000) as i32 }).collect();
        let tok_bytes = unsafe { std::slice::from_raw_parts(toks.as_ptr() as *const u8, m * 4) };
        self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
        unsafe {
            self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, stream);
        }
        let _ = sync_t();
        let lw = &self.layers[0];
        let t0 = std::time::Instant::now();
        unsafe {
            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, std::ptr::null(), lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
        }
        let _ = sync_t();
        let t_mhc1 = t0.elapsed().as_secs_f64() * 1e6;

        let t1 = std::time::Instant::now();
        unsafe {
            if !self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, stream) {
                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
                self.exl3_proj(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, stream);
            }
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_q_lora.ptr, lw.q_norm.ptr, self.d_q_normed.ptr, mi, tc.q_lora_rank as i32, tc.rms_norm_eps, stream);
            self.exl3_proj(self.d_q_normed.ptr, &lw.wq_b, self.d_q.ptr, mi, 0, stream);
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
            cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, std::ptr::null(), tc.rope_theta, 0, 1.0f32, stream);
            cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, self.kv_caches[0].k_cache.ptr, self.kv_caches[0].k_cache.ptr, mi, start_pos, std::ptr::null(), SW_SLOT_RING as i32, tc.head_dim as i32, stream);
        }
        let _ = sync_t();
        let t_qkv = t1.elapsed().as_secs_f64() * 1e6;

        let fused_fp8_woa = m >= 128
            && tc.head_dim == 512
            && (n_heads_local % 16) == 0
            && lw.wo_a_slices[0].is_mxfp8()
            && lw.wo_a_slices[0].k == 4096
            && !lw.wo_a_mxfp8_swz.is_empty()
            && !lw.wo_a_mxfp8_swz[0].is_null();
        let t2 = std::time::Instant::now();
        unsafe {
            let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
            if fused_fp8_woa {
                cuda_ops::rad_cuda_mqa_attn_sink_causal_fp8_woa_f16(self.d_q.ptr, self.kv_caches[0].k_cache.ptr, std::ptr::null(), sink_ptr, self.d_attn_out.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), self.max_ctx as i32, SW_SLOT_RING as i32, tc.sliding_window as i32, 0, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, 0, stream);
            } else {
                cuda_ops::rad_cuda_mqa_attn_sink_causal_f16(self.d_q.ptr, self.kv_caches[0].k_cache.ptr, self.kv_caches[0].k_cache.ptr, std::ptr::null(), sink_ptr, self.d_attn_out.ptr, self.d_z_scratch.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), self.max_ctx as i32, SW_SLOT_RING as i32, tc.sliding_window as i32, 0, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, 0, stream);
            }
        }
        let _ = sync_t();
        let t_attn = t2.elapsed().as_secs_f64() * 1e6;

        let t3 = std::time::Instant::now();
        unsafe {
            if fused_fp8_woa {
                let s0 = &lw.wo_a_slices[0];
                cuda_ops::rad_cuda_janght_mxfp8_batched_group_prequant_f16(
                    self.d_attn_out.ptr,
                    lw.wo_a_mxfp8_w.as_ptr(),
                    lw.wo_a_mxfp8_swz.as_ptr(),
                    self.d_wo_mid.ptr,
                    mi,
                    lw.wo_a_slices.len() as i32,
                    s0.k as i32,
                    s0.n as i32,
                    stream,
                );
                self.exl3_proj(self.d_wo_mid.ptr, &lw.wo_b, branch_dst0, mi, 0, stream);
            } else {
                self.enqueue_wo_proj(0, m, branch_dst0, stream);
            }
        }
        let _ = sync_t();
        let t_wo = t3.elapsed().as_secs_f64() * 1e6;

        let t4 = std::time::Instant::now();
        let (b_self, b_peer) = self.exchange_branch_slot(m, 0, comm)?;
        let _ = sync_t();
        let t_ar1 = t4.elapsed().as_secs_f64() * 1e6;

        let lw = &self.layers[0];
        let t5 = std::time::Instant::now();
        unsafe {
            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
            let coal_k = std::env::var("RAD_MOE_COAL_K")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(4)
                .clamp(0, 8);
            let eff_top_p = if mi >= 128 || lw.janght_moe.is_some() { 1.0f32 } else { self.expert_top_p };
            let keep_first = if lw.janght_moe.is_some() {
                0
            } else if coal_k > 0 && mi >= 2 && mi <= 32 {
                1 + coal_k
            } else if self.expert_top_p_anchor_full && mi > 1 && mi < 128 {
                1
            } else {
                0
            };
            self.moe_route_layer(lw, mi, tc.n_routed_experts as i32, tc.num_experts_per_tok as i32, tc.routed_scaling_factor, eff_top_p, keep_first, stream);
        }
        let _ = sync_t();
        let t_route = t5.elapsed().as_secs_f64() * 1e6;

        static FUSE_W2_ACCUM_P: OnceLock<bool> = OnceLock::new();
        let fuse_w2_env = *FUSE_W2_ACCUM_P.get_or_init(|| std::env::var("RAD_FUSE_W2_ACCUM").map(|v| v == "1").unwrap_or(false));
        let fuse_w2_accum = fuse_w2_env && lw.janght_moe.is_none() && mi >= 128 && lw.w1_slab.bits != 1 && (lw.w1_slab.n_dim % 128) == 0 && (d % 128) == 0;
        let t6 = std::time::Instant::now();
        unsafe {
            self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, false, stream);
            self.exl3_proj_prerot(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, stream);
        }
        let _ = sync_t();
        let t_shared = t6.elapsed().as_secs_f64() * 1e6;

        let t7 = std::time::Instant::now();
        unsafe {
            let tk = tc.num_experts_per_tok as i32;
            let exp_start = lw.expert_start as i32;
            let n_local = lw.n_local_experts as i32;
            if fuse_w2_accum {
                let inter = lw.w1_slab.n_dim as i32;
                let bits = lw.w1_slab.bits as i32;
                let bits2 = lw.w2_slab.bits as i32;
                let bits3 = lw.w3_slab.bits as i32;
                cuda_ops::rad_cuda_exl3_moe_mma_w13_f16(
                    self.d_normed.ptr,
                    lw.w1_slab.d_trel.ptr as *const *const c_void,
                    lw.w1_slab.d_suh.ptr as *const *const c_void,
                    lw.w1_slab.d_svh.ptr as *const *const c_void,
                    lw.w3_slab.d_trel.ptr as *const *const c_void,
                    lw.w3_slab.d_suh.ptr as *const *const c_void,
                    lw.w3_slab.d_svh.ptr as *const *const c_void,
                    lw.w2_slab.d_suh.ptr as *const *const c_void,
                    self.d_topk_ids.ptr as *const i32,
                    self.d_z_scratch.ptr,
                    self.d_moe_gate.ptr,
                    self.d_moe_act.ptr,
                    self.d_moe_outs.ptr,
                    tk, mi, d as i32, inter, bits, bits3, self.wht_scale, tc.swiglu_limit, exp_start, n_local, stream,
                );
                cuda_ops::rad_cuda_exl3_moe_mma_w2_accum_f16(
                    self.d_moe_act.ptr,
                    lw.w2_slab.d_trel.ptr as *const *const c_void,
                    lw.w2_slab.d_svh.ptr as *const *const c_void,
                    self.d_topk_ids.ptr as *const i32,
                    self.d_topk_weights.ptr as *const f32,
                    self.d_z_scratch.ptr,
                    self.d_shared_out.ptr,
                    self.d_moe_gate.ptr,
                    tk, mi, inter, d as i32, bits2, self.wht_scale, exp_start, n_local, 1, stream,
                );
                let _ = rad_cuda::copy_d2d_async(branch_dst1, self.d_shared_out.ptr, (mi as usize) * d * 2, stream);
            } else {
                self.moe_experts_and_combine(lw, tk, mi, false, branch_dst1, stream);
            }
        }
        let _ = sync_t();
        let t_moe = t7.elapsed().as_secs_f64() * 1e6;

        let t8 = std::time::Instant::now();
        let _ = self.exchange_branch_slot(m, 1, comm)?;
        let _ = sync_t();
        let t_ar2 = t8.elapsed().as_secs_f64() * 1e6;

        if self.rank == 0 && print_out {
            let tot = t_mhc1 + t_qkv + t_attn + t_wo + t_ar1 + t_route + t_shared + t_moe + t_ar2;
            println!(
                "PROFILE L0 M={m} pos={start_pos} (us): mhc1={t_mhc1:.0} qkv={t_qkv:.0} attn={t_attn:.0} wo={t_wo:.0} ar1={t_ar1:.0} route={t_route:.0} shared={t_shared:.0} moe={t_moe:.0} ar2={t_ar2:.0} | SUM={tot:.0} us ({:.1} ms x40)",
                tot * 40.0 / 1000.0
            );
        }
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[i32], comm: &mut Tp2Comm) -> Result<i32> {
        if tokens.is_empty() {
            return Ok(self.cfg.bos_token_id);
        }
        let n = tokens.len();
        let chunk_sz = std::env::var("RAD_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8192)
            .clamp(512, SW_SLOT_RING.saturating_sub(256));
        let plan_chunks = prefill_chunk_plan(n, chunk_sz);
        self.pending_engram.clear();
        let mut full_hist: Option<(Vec<i32>, usize, Vec<(usize, usize)>, usize)> = None;
        let mut sent_r1_plan = false;
        if self.rank == 0 && !self.engram_layers.is_empty() && plan_chunks.len() > 1 {
            if self.engram_host_rank != 0 {
                let mut plan = Vec::with_capacity(3 + n);
                for k in 0..3 {
                    let back = 3 - k;
                    let tok = if self.pos >= back {
                        self.tok_history.get(self.pos - back).copied().unwrap_or(2)
                    } else {
                        -1
                    };
                    plan.push(tok);
                }
                plan.extend_from_slice(tokens);
                comm.broadcast_cmd_i32_vec(18u32, &plan)?;
                sent_r1_plan = true;
            } else if let Some(ref eh) = self.engram_host {
                let p0 = self.pos;
                let mut fh = Vec::with_capacity(p0 + n);
                let keep = p0.min(self.tok_history.len());
                fh.extend_from_slice(&self.tok_history[..keep]);
                if keep < p0 {
                    fh.resize(p0, 2);
                }
                fh.extend_from_slice(tokens);
                let chunks: Vec<(usize, usize)> = plan_chunks.iter().map(|&(cs, cl, _)| (cs, cl)).collect();
                let init_q = chunks.len().min(2);
                for k in 0..init_q {
                    let (cs, cl) = chunks[k];
                    self.pending_engram.push_back(eh.start_prefetch_seq(&fh, p0 + cs, cl));
                }
                full_hist = Some((fh, p0, chunks, init_q));
            }
        }
        let n_chunks = plan_chunks.len();
        for (ci, &(cs, cl, mode)) in plan_chunks.iter().enumerate() {
            if ci + 1 == n_chunks {
                break;
            }
            let chunk = &tokens[cs..cs + cl];
            if mode == 2 {
                comm.broadcast_cmd_i32_vec(26u32, chunk)?;
                self.step_batch_no_head_shrink(chunk, comm)?;
            } else {
                let need_mtp = mode == 0;
                let cmd = if need_mtp { 1u32 } else { 7u32 };
                comm.broadcast_cmd_i32_vec(cmd, chunk)?;
                self.step_batch_no_head(chunk, comm, need_mtp)?;
            }
            if let Some((ref fh, p0, ref chunks, ref mut next_q)) = full_hist {
                if *next_q < chunks.len() {
                    if let Some(ref eh) = self.engram_host {
                        let (ncs, ncl) = chunks[*next_q];
                        self.pending_engram.push_back(eh.start_prefetch_seq(fh, p0 + ncs, ncl));
                        *next_q += 1;
                    }
                }
            }
        }
        let (last_cs, last_cl, _) = *plan_chunks.last().unwrap();
        let last_chunk = &tokens[last_cs..last_cs + last_cl];
        comm.broadcast_cmd_i32_vec(6u32, last_chunk)?;
        let r = self.step_batch_last(last_chunk, comm);
        if sent_r1_plan {
            let mut c19 = 19u32;
            let _ = comm.broadcast_u32(&mut c19);
        }
        self.pending_engram.clear();
        r
    }

    pub fn score_prompt_logprobs_chunk(&mut self, tokens: &[i32], targets: &[i32], comm: &mut Tp2Comm) -> Result<Vec<f32>> {
        let m = tokens.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let _ = self.forward_layers(tokens, comm, false, false, false)?;
        let d = self.cfg.text_config.hidden_size;
        let v_local = self.head.n;
        let vocab_offset = (self.rank * v_local) as i32;
        let stream: CudaStream = std::ptr::null_mut();
        let mb = MAX_DECODE_BATCH.min(128);
        let mut local_stats: Vec<f32> = Vec::with_capacity(m * 3);
        let mut r0 = 0usize;
        while r0 < m {
            let r1 = (r0 + mb).min(m);
            let cur_m = r1 - r0;
            let tgt_bytes = unsafe {
                std::slice::from_raw_parts(targets[r0..r1].as_ptr() as *const u8, cur_m * 4)
            };
            self.d_gather_idx.copy_from(tgt_bytes, Some(stream)).map_err(CudaFail)?;
            unsafe {
                let head_in = (self.d_normed.ptr as *const u8).add(r0 * d * 2) as *const c_void;
                self.exl3_proj(head_in, &self.head, self.d_logits.ptr, cur_m as i32, 0, stream);
                cuda_ops::rad_cuda_row_logsumexp_target_f16(
                    self.d_logits.ptr,
                    self.d_gather_idx.ptr as *const i32,
                    self.d_topk_vals.ptr,
                    cur_m as i32,
                    vocab_offset,
                    v_local as i32,
                    stream,
                );
            }
            rad_cuda::sync_device().map_err(CudaFail)?;
            local_stats.extend_from_slice(&self.d_topk_vals.as_f32_slice()[..cur_m * 3]);
            r0 = r1;
        }
        if self.world <= 1 {
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                let mx = local_stats[i * 3];
                let se = local_stats[i * 3 + 1].max(1e-30f32);
                let tv = local_stats[i * 3 + 2];
                out.push(tv - (mx + se.ln()));
            }
            return Ok(out);
        }
        if self.rank == 0 {
            let peer_bytes = comm.recv_bytes()?;
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                let m0 = local_stats[i * 3];
                let s0 = local_stats[i * 3 + 1];
                let t0 = local_stats[i * 3 + 2];
                let off = i * 12;
                let m1 = f32::from_le_bytes([peer_bytes[off], peer_bytes[off + 1], peer_bytes[off + 2], peer_bytes[off + 3]]);
                let s1 = f32::from_le_bytes([peer_bytes[off + 4], peer_bytes[off + 5], peer_bytes[off + 6], peer_bytes[off + 7]]);
                let t1 = f32::from_le_bytes([peer_bytes[off + 8], peer_bytes[off + 9], peer_bytes[off + 10], peer_bytes[off + 11]]);
                let g_mx = m0.max(m1);
                let g_se = (s0 * (m0 - g_mx).exp() + s1 * (m1 - g_mx).exp()).max(1e-30f32);
                let g_tv = if t0.is_finite() { t0 } else { t1 };
                out.push(g_tv - (g_mx + g_se.ln()));
            }
            Ok(out)
        } else {
            let bytes = unsafe {
                std::slice::from_raw_parts(local_stats.as_ptr() as *const u8, local_stats.len() * 4)
            };
            comm.send_bytes(bytes)?;
            Ok(Vec::new())
        }
    }

    pub fn score_prompt_logprobs(&mut self, tokens: &[i32], comm: &mut Tp2Comm) -> Result<Vec<Option<f32>>> {
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut out: Vec<Option<f32>> = vec![None; n];
        if n == 1 {
            return Ok(out);
        }
        let chunk_sz = std::env::var("RAD_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8192)
            .clamp(512, SW_SLOT_RING.saturating_sub(256));
        let mut idx = 0usize;
        while idx < n - 1 {
            let chunk_end = (idx + chunk_sz).min(n - 1);
            let chunk = &tokens[idx..chunk_end];
            let targets = &tokens[idx + 1..chunk_end + 1];
            let mut flat = Vec::with_capacity(1 + chunk.len() * 2);
            flat.push(chunk.len() as i32);
            flat.extend_from_slice(chunk);
            flat.extend_from_slice(targets);
            comm.broadcast_cmd_i32_vec(20u32, &flat)?;
            let lps = self.score_prompt_logprobs_chunk(chunk, targets, comm)?;
            for (k, &lp) in lps.iter().enumerate() {
                out[idx + 1 + k] = Some(lp);
            }
            idx = chunk_end;
        }
        Ok(out)
    }

    pub fn draft_dspark(&mut self, anchor: i32, n_blocks: usize, comm: &mut Tp2Comm) -> Result<Vec<i32>> {
        self.draft_dspark_prefix(anchor, &[], &[], n_blocks, comm)
    }

    pub fn draft_dspark_prefix(&mut self, anchor: i32, prefix: &[i32], history: &[i32], n_blocks: usize, comm: &mut Tp2Comm) -> Result<Vec<i32>> {
        let Some(mut mtp) = self.mtp.take() else {
            let mut v = Vec::with_capacity(1 + prefix.len());
            v.push(anchor);
            v.extend_from_slice(prefix);
            return Ok(v);
        };
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let blk = tc.dspark_block_size.max(2).min(8);
        let l_pre = prefix.len().min(12);
        let n_blk = n_blocks.max(1).min(4);
        let mi = blk as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let stream: CudaStream = std::ptr::null_mut();
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let rdma_ptrs = comm.rdma_ptrs();
        let (branch_dst0, branch_dst1) = (rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr), comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr));
        let use_mtp_graph = rdma_ptrs.is_some();
        let d_sp_ptr = self.d_start_pos.ptr as *const i32;
        let v_local = self.head.n;
        let m_rank = tc.dspark_markov_rank.max(1) as i32;
        let offset = (self.rank * v_local) as i32;
        let hfd_slot = (self.kv_raw_base / SW_SLOT_RING).min(mtp.hfd_slots.saturating_sub(1));
        let (hfd_f_ptr, hfd_b_ptr, hfd_a_ptr) = unsafe {
            (
                (mtp.d_hfd_f.ptr as *const u8).add(hfd_slot * mtp.hfd_v_local * 16 * 2) as *const c_void,
                (mtp.d_hfd_b.ptr as *const u8).add(hfd_slot * mtp.hfd_v_local * 2) as *const c_void,
                (mtp.d_hfd_act.ptr as *const u8).add(hfd_slot * mtp.hfd_v_local) as *const c_void,
            )
        };
        let mut out = Vec::with_capacity(l_pre + n_blk * blk + 1);
        let mut probs = Vec::with_capacity(l_pre + n_blk * blk);
        let mut raw_logits = Vec::with_capacity(n_blk * blk);
        let mut fork_cands: Vec<(usize, i32, f32)> = Vec::with_capacity(n_blk * blk);
        let mut fork_branches: Vec<ForkBranch> = Vec::with_capacity(4);
        out.push(anchor);
        static EVICT_ALPHA: OnceLock<f32> = OnceLock::new();
        static MIN_P1: OnceLock<f32> = OnceLock::new();
        static MIN_P2: OnceLock<f32> = OnceLock::new();
        let evict_alpha = *EVICT_ALPHA.get_or_init(|| {
            std::env::var("RAD_SPARK_EVICT_ALPHA")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0f32)
        });
        let min_p1 = *MIN_P1.get_or_init(|| {
            std::env::var("RAD_DSPARK_MIN_P1")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.22f32)
        });
        let min_p2 = *MIN_P2.get_or_init(|| {
            std::env::var("RAD_DSPARK_MIN_P2")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.28f32)
        });
        let draft_blk_ms = self.draft_blk_ms_ema;
        let conf_bias = self.conf_bias;
        let mut p_cum = 1.0f32;
        for &pt in prefix.iter().take(l_pre) {
            out.push(pt);
            probs.push(0.97f32);
            p_cum *= 0.97f32;
        }
        let mut blocks_drafted = 0usize;
        let mut had_sam_ext = false;
        let use_shortlist_all = self.use_draft_shortlist();
        let in_graph_mk_b1 = use_mtp_graph && comm.rdma_ring_active() && m_rank == 256 && blk <= 8;
        let mut hist_tail = [-1i32; 4];
        let mut hist_tail_len = 0usize;
        if in_graph_mk_b1 {
            let tbl_sz = std::mem::size_of::<RadSamSpTable>();
            let sp_slice = &mut mtp.d_sam_sp_table.as_bytes_mut()[..tbl_sz + 20];
            if self.rank == 0 {
                let tbl = unsafe { &mut *(sp_slice.as_mut_ptr() as *mut RadSamSpTable) };
                build_sam_sp_table(tbl, history);
                let (hctx, hlen) = init_sp_ctx(history, &[]);
                for k in 0..4 {
                    sp_slice[tbl_sz + k * 4..tbl_sz + k * 4 + 4].copy_from_slice(&hctx[k].to_le_bytes());
                }
                sp_slice[tbl_sz + 16..tbl_sz + 20].copy_from_slice(&hlen.to_le_bytes());
            }
            comm.bcast_small_rdma(0, sp_slice)?;
            for k in 0..4 {
                hist_tail[k] = i32::from_le_bytes([
                    sp_slice[tbl_sz + k * 4],
                    sp_slice[tbl_sz + k * 4 + 1],
                    sp_slice[tbl_sz + k * 4 + 2],
                    sp_slice[tbl_sz + k * 4 + 3],
                ]);
            }
            hist_tail_len = (i32::from_le_bytes([
                sp_slice[tbl_sz + 16],
                sp_slice[tbl_sz + 17],
                sp_slice[tbl_sz + 18],
                sp_slice[tbl_sz + 19],
            ]) as usize)
                .min(4);
        }

        for b_idx in 0..n_blk {
            if b_idx > 0 {
                let mut ctrl = [0u8; 88];
                if self.rank == 0 {
                    let cap_ext = 24usize
                        .min(self.kv_slot_ctx.saturating_sub(self.pos + 1))
                        .saturating_sub(out.len())
                        .min(20);
                    let mut sam_dv = false;
                    if cap_ext >= 2 && *out.last().unwrap() != self.cfg.eos_token_id {
                        if let Some((extra, diff_ver)) = ngram_draft_suffix(history, &out, cap_ext) {
                            let n_ext = extra.len().min(20);
                            ctrl[1] = n_ext as u8;
                            ctrl[2] = if diff_ver { 1 } else { 0 };
                            sam_dv = diff_ver;
                            let p_sam = if diff_ver { 0.97f32 } else { 0.80f32 };
                            for (j, &tk) in extra.iter().take(n_ext).enumerate() {
                                ctrl[8 + j * 4..12 + j * 4].copy_from_slice(&tk.to_le_bytes());
                                p_cum *= p_sam;
                            }
                        }
                    }
                    let next_len = out.len() + (ctrl[1] as usize);
                    let last_tok = if ctrl[1] > 0 {
                        let k = (ctrl[1] as usize) - 1;
                        i32::from_le_bytes([ctrl[8 + k * 4], ctrl[9 + k * 4], ctrl[10 + k * 4], ctrl[11 + k * 4]])
                    } else {
                        *out.last().unwrap()
                    };
                    let can_fit = next_len - 1 + blk <= 24
                        && last_tok != self.cfg.eos_token_id
                        && self.pos + next_len - 1 + blk < self.kv_slot_ctx;
                    if can_fit && evict_alpha > 0.0f32 {
                        let t_r2 = draft_blk_ms.max(1.2f32);
                        let dv_r2 = (self.est_ver_ms(8) - self.est_ver_ms(6)).clamp(2.5f32, 5.5f32);
                        let mut e5 = 1.0f32;
                        let mut r5 = 1.0f32;
                        for j in 0..5 {
                            r5 *= self.ema_pos_acc[j];
                            e5 += r5;
                        }
                        let r5_est = e5.max(2.5f32) / (t_r2 + self.est_ver_ms(6)).max(10.0f32);
                        let iter_hurdle = (((t_r2 + dv_r2) * r5_est) / 1.95f32).clamp(0.26f32, 0.46f32);
                        let base_thresh = if b_idx == 1 {
                            min_p1.max(0.24f32)
                        } else if b_idx == 2 {
                            min_p2.min(0.18f32)
                        } else {
                            0.14f32
                        };
                        let thresh = base_thresh.max(iter_hurdle * if b_idx == 1 { 1.0f32 } else { 0.85f32 });
                        if (sam_dv && b_idx <= 2) || p_cum >= thresh {
                            ctrl[0] = 1;
                        }
                    }
                }
                comm.bcast_small_rdma(0, &mut ctrl)?;
                let n_ext = (ctrl[1] as usize).min(20);
                if n_ext > 0 {
                    had_sam_ext = true;
                    let p_sam = if ctrl[2] != 0 { 0.97f32 } else { 0.80f32 };
                    for j in 0..n_ext {
                        let tk = i32::from_le_bytes([ctrl[8 + j * 4], ctrl[9 + j * 4], ctrl[10 + j * 4], ctrl[11 + j * 4]]);
                        out.push(tk);
                        probs.push(p_sam);
                    }
                }
                if ctrl[0] == 0 {
                    break;
                }
            }
            let head_off = out.len() - 1;
            let cur_blk = head_off + blk;
            if cur_blk > 24 {
                break;
            }
            blocks_drafted += 1;
            let qnorm_on = dspark_qnorm_enabled();
            let pos_shift = dspark_pos_shift();
            let cur_mi = cur_blk as i32;
            let use_g = use_mtp_graph && head_off == 0;
            let use_pg = use_mtp_graph && head_off > 0;
            let start_pos = self.pos as i32;
            let rope_pos = (start_pos + pos_shift).max(0);
            let sp_quad = [start_pos, rope_pos, rope_pos + head_off as i32, 0i32];
            let sp_bytes = unsafe { std::slice::from_raw_parts(sp_quad.as_ptr() as *const u8, 16) };
            self.d_start_pos.copy_from(sp_bytes, Some(stream)).map_err(CudaFail)?;
            let d_rp_ptr = unsafe { d_sp_ptr.add(1) };
            let d_rp_q_ptr = unsafe { d_sp_ptr.add(2) };
            let mtp_eff = if tc.sliding_window > 0 && start_pos > tc.sliding_window as i32 { tc.sliding_window as i32 } else { start_pos };
            let mtp_mode: u8 = if mtp_eff >= 1024 && cur_blk <= 16 { 1 } else { 0 };
            let use_shortlist = use_shortlist_all;
            let use_ring_mtp = (use_g || use_pg) && comm.rdma_ring_active();
            let do_l0_dedup = use_ring_mtp && use_g && blk >= 3;
            if do_l0_dedup {
                let ded_in = [out[0], tc.dspark_noise_token_id];
                let tok_bytes = unsafe { std::slice::from_raw_parts(ded_in.as_ptr() as *const u8, 8) };
                self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
            } else {
                let mut draft_in = vec![tc.dspark_noise_token_id; cur_blk];
                for j in 0..=head_off {
                    draft_in[j] = out[j];
                }
                let tok_bytes = unsafe { std::slice::from_raw_parts(draft_in.as_ptr() as *const u8, cur_blk * 4) };
                self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
                unsafe {
                    self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, cur_mi, stream);
                }
            }
            let mut sp0_pre = (-1i32, 0.0f32);
            if in_graph_mk_b1 {
                let (sctx, slen) = init_sp_ctx(&hist_tail[..hist_tail_len], &out);
                unsafe {
                    let st = &mut *(mtp.d_mk_state.ptr as *mut RadMarkovB1State);
                    st.cur_tok = *out.last().unwrap();
                    st.cur_sp_tok = -1;
                    st.cur_sp_boost = 0.0f32;
                    st.sp_ctx_len = slen;
                    st.sp_ctx = sctx;
                }
            } else if use_ring_mtp {
                let mut sp_buf0 = [0u8; 8];
                if self.rank == 0 {
                    let (st, sb) = sam_soft_prior_lookup(history, &out);
                    sp_buf0[0..4].copy_from_slice(&st.to_le_bytes());
                    sp_buf0[4..8].copy_from_slice(&sb.to_bits().to_le_bytes());
                }
                comm.bcast_small_rdma(0, &mut sp_buf0)?;
                sp0_pre = (
                    i32::from_le_bytes([sp_buf0[0], sp_buf0[1], sp_buf0[2], sp_buf0[3]]),
                    f32::from_bits(u32::from_le_bytes([sp_buf0[4], sp_buf0[5], sp_buf0[6], sp_buf0[7]])),
                );
            }

            if use_ring_mtp && use_g {
                let mkey = (mtp_mode, self.kv_raw_base, use_shortlist);
                if !self.mtp_mega_graphs.contains_key(&mkey) {
                    let (rs0, rr0) = comm.rdma_ptrs_slot(0).unwrap();
                    let (rs1, rr1) = comm.rdma_ptrs_slot(1).unwrap();
                    let n_bytes = blk * d * 2;
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            if do_l0_dedup {
                                self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, 2, gs);
                            }
                            for l in 0..mtp.layers.len() {
                                let lw = &mtp.layers[l];
                                let aux = self.aux_stream.stream;
                                let l0_d = l == 0 && do_l0_dedup;
                                let qkv_mi = if l0_d { 2i32 } else { mi };
                                if l > 0 {
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                                }
                                let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, qkv_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, qkv_mi, gs);
                                self.aux_stream.fork(gs);
                                if !dual_ok {
                                    self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, qkv_mi, 0, aux);
                                }
                                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, qkv_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                if !dual_ok {
                                    self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, qkv_mi, 0, gs);
                                }
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, qkv_mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, qkv_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                                self.aux_stream.join(gs);
                                if l0_d {
                                    cuda_ops::rad_cuda_dspark_l0_dedup_scatter_f16(
                                        self.d_streams.ptr,
                                        self.d_q.ptr,
                                        self.d_kv_normed.ptr,
                                        self.d_h_coeff.ptr,
                                        self.d_pre_a.ptr,
                                        mi,
                                        d as i32,
                                        (n_heads_local * tc.head_dim) as i32,
                                        tc.head_dim as i32,
                                        gs,
                                    );
                                }
                                cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                                let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
                                cuda_ops::rad_cuda_mqa_attn_sink_dspark_f16(self.d_q.ptr, mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.d_attn_out.ptr, mi, n_heads_local as i32, start_pos, d_sp_ptr, SW_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, gs);
                                self.wo_ab_proj(lw, branch_dst0, mi, gs);
                                comm.rdma_ring_enqueue(0, n_bytes, gs);
                                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, rs0 as *const c_void, rr0 as *const c_void, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let tk = tc.dspark_num_experts_per_tok as i32;
                                self.aux_stream.fork(gs);
                                self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, aux);
                                self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                                self.moe_route_layer(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, 1.0f32, 0, gs);
                                self.moe_experts_and_combine(lw, tk, mi, true, branch_dst1, gs);
                                comm.rdma_ring_enqueue(1, n_bytes, gs);
                            }
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            if let Some(ref cw) = mtp.conf_head {
                                cuda_ops::rad_cuda_dspark_conf_base_streams(self.d_streams.ptr, self.d_pre_b.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
                            }
                            if use_shortlist {
                                self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, gs);
                                if in_graph_mk_b1 {
                                    let is_d = if self.world > 1 { 1 } else { 0 };
                                    for j in 0..blk {
                                        let ids_ptr = (mtp.d_sl_ids.ptr as *const u8).add(j * 1024 * 4) as *const c_void;
                                        let scs_ptr = (mtp.d_sl_scores.ptr as *const u8).add(j * 1024 * 4) as *const c_void;
                                        cuda_ops::rad_cuda_markov_shortlist512_b1_graph_step(
                                            ids_ptr,
                                            scs_ptr,
                                            mtp.markov_head_i8.ptr,
                                            mtp.markov_head_scale.ptr,
                                            mtp.markov_embed.ptr,
                                            hfd_f_ptr,
                                            hfd_b_ptr,
                                            hfd_a_ptr,
                                            mtp.d_mk_state.ptr,
                                            mtp.d_sam_sp_table.ptr,
                                            offset,
                                            mtp.d_mk_cand_loc.ptr,
                                            v_local as i32,
                                            gs,
                                        );
                                        if self.world > 1 {
                                            comm.rdma_ring_exchange_inline(mtp.d_mk_cand_loc.ptr, mtp.d_mk_cand_peer.ptr, 24, gs);
                                        }
                                        cuda_ops::rad_cuda_markov_commit_b1_graph(
                                            mtp.d_mk_cand_loc.ptr,
                                            mtp.d_mk_cand_peer.ptr,
                                            mtp.d_mk_state.ptr,
                                            j as i32,
                                            is_d,
                                            gs,
                                        );
                                    }
                                }
                            } else {
                                self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, gs);
                                cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, mi, v_local as i32, gs);
                                if in_graph_mk_b1 {
                                    let is_d = if self.world > 1 { 1 } else { 0 };
                                    for j in 0..blk {
                                        let row_ptr = (self.d_logits.ptr as *const u8).add(j * v_local * 2) as *const c_void;
                                        let bt2_ptr = (mtp.d_base_top2.ptr as *const u8).add(j * 16) as *const c_void;
                                        cuda_ops::rad_cuda_markov_top2_b1_graph_step(
                                            row_ptr,
                                            mtp.markov_head_i8.ptr,
                                            mtp.markov_head_scale.ptr,
                                            mtp.markov_head_l2.ptr,
                                            bt2_ptr,
                                            mtp.markov_embed.ptr,
                                            hfd_f_ptr,
                                            hfd_b_ptr,
                                            hfd_a_ptr,
                                            mtp.d_mk_state.ptr,
                                            mtp.d_sam_sp_table.ptr,
                                            offset,
                                            self.d_arg_vals.ptr,
                                            self.d_arg_ids.ptr,
                                            mtp.d_mk_cand_loc.ptr,
                                            v_local as i32,
                                            gs,
                                        );
                                        if self.world > 1 {
                                            comm.rdma_ring_exchange_inline(mtp.d_mk_cand_loc.ptr, mtp.d_mk_cand_peer.ptr, 24, gs);
                                        }
                                        cuda_ops::rad_cuda_markov_commit_b1_graph(
                                            mtp.d_mk_cand_loc.ptr,
                                            mtp.d_mk_cand_peer.ptr,
                                            mtp.d_mk_state.ptr,
                                            j as i32,
                                            is_d,
                                            gs,
                                        );
                                    }
                                }
                            }
                        })
                    }
                    .map_err(CudaFail)?;
                    self.mtp_mega_graphs.insert(mkey, g);
                }
                self.mtp_mega_graphs.get(&mkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else if use_ring_mtp && use_pg {
                let mkey = (cur_blk, head_off, mtp_mode, self.kv_raw_base, use_shortlist);
                if !self.mtp_prefix_mega_graphs.contains_key(&mkey) {
                    let (rs0, rr0) = comm.rdma_ptrs_slot(0).unwrap();
                    let (rs1, rr1) = comm.rdma_ptrs_slot(1).unwrap();
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            for l in 0..mtp.layers.len() {
                                let tail_only = l + 1 == mtp.layers.len();
                                let ex_rows = if tail_only { blk } else { cur_blk };
                                let ex_mi = ex_rows as i32;
                                let n_bytes = ex_rows * d * 2;
                                let lw = &mtp.layers[l];
                                let aux = self.aux_stream.stream;
                                if l > 0 {
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, cur_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                                }
                                let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, cur_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                if tail_only {
                                    self.aux_stream.fork(gs);
                                    self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, cur_mi, 0, aux);
                                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                    cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, cur_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, aux);
                                    let q_in = (self.d_normed.ptr as *const u8).add(head_off * d * 2) as *const c_void;
                                    self.exl3_proj(q_in, &lw.wq_a, self.d_q_lora.ptr, ex_mi, 0, gs);
                                    self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, ex_mi, gs);
                                    if qnorm_on {
                                        cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, ex_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                    }
                                    cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, std::ptr::null_mut(), ex_mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos + head_off as i32, d_rp_q_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                    self.aux_stream.join(gs);
                                } else {
                                    let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, cur_mi, gs);
                                    self.aux_stream.fork(gs);
                                    if !dual_ok {
                                        self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, cur_mi, 0, aux);
                                    }
                                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                    if !dual_ok {
                                        self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, cur_mi, 0, gs);
                                    }
                                    self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, cur_mi, gs);
                                    if qnorm_on {
                                        cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, cur_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                    }
                                    self.aux_stream.join(gs);
                                    cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, self.d_kv_normed.ptr, cur_mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                }
                                let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                                let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
                                let q_off_i = if tail_only { head_off as i32 } else { 0 };
                                cuda_ops::rad_cuda_mqa_attn_sink_dspark_prefix_f16(self.d_q.ptr, mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.d_attn_out.ptr, ex_mi, cur_mi, n_heads_local as i32, start_pos, d_sp_ptr, SW_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, head_off as i32, q_off_i, gs);
                                self.wo_ab_proj(lw, branch_dst0, ex_mi, gs);
                                comm.rdma_ring_enqueue(0, n_bytes, gs);
                                let st_ptr = if tail_only { (self.d_streams.ptr as *mut u8).add(head_off * 4 * d * 2) as *mut c_void } else { self.d_streams.ptr };
                                let hc_ptr = if tail_only { (self.d_h_coeff.ptr as *mut u8).add(head_off * 24 * 4) as *mut c_void } else { self.d_h_coeff.ptr };
                                let pa_ptr = if tail_only { (self.d_pre_a.ptr as *const u8).add(head_off * 4 * 4) as *const c_void } else { self.d_pre_a.ptr as *const c_void };
                                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(st_ptr, rs0 as *const c_void, rr0 as *const c_void, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, pa_ptr, lw.ffn_norm.ptr, hc_ptr, self.d_pre_b.ptr, self.d_normed.ptr, ex_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let tk = tc.dspark_num_experts_per_tok as i32;
                                self.aux_stream.fork(gs);
                                self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, ex_mi, tc.swiglu_limit, true, aux);
                                self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, ex_mi, 0, aux);
                                self.moe_route_layer(lw, ex_mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, 1.0f32, 0, gs);
                                self.moe_experts_and_combine(lw, tk, ex_mi, true, branch_dst1, gs);
                                comm.rdma_ring_enqueue(1, n_bytes, gs);
                            }
                            let st_ptr = (self.d_streams.ptr as *mut u8).add(head_off * 4 * d * 2) as *mut c_void;
                            let hc_ptr = (self.d_h_coeff.ptr as *const u8).add(head_off * 24 * 4) as *const f32;
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(st_ptr, rs1 as *const c_void, rr1 as *const c_void, hc_ptr, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            if let Some(ref cw) = mtp.conf_head {
                                cuda_ops::rad_cuda_dspark_conf_base_streams(st_ptr as *const c_void, self.d_pre_b.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
                            }
                            if use_shortlist {
                                self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, gs);
                                if in_graph_mk_b1 {
                                    let is_d = if self.world > 1 { 1 } else { 0 };
                                    for j in 0..blk {
                                        let ids_ptr = (mtp.d_sl_ids.ptr as *const u8).add(j * 1024 * 4) as *const c_void;
                                        let scs_ptr = (mtp.d_sl_scores.ptr as *const u8).add(j * 1024 * 4) as *const c_void;
                                        cuda_ops::rad_cuda_markov_shortlist512_b1_graph_step(
                                            ids_ptr,
                                            scs_ptr,
                                            mtp.markov_head_i8.ptr,
                                            mtp.markov_head_scale.ptr,
                                            mtp.markov_embed.ptr,
                                            hfd_f_ptr,
                                            hfd_b_ptr,
                                            hfd_a_ptr,
                                            mtp.d_mk_state.ptr,
                                            mtp.d_sam_sp_table.ptr,
                                            offset,
                                            mtp.d_mk_cand_loc.ptr,
                                            v_local as i32,
                                            gs,
                                        );
                                        if self.world > 1 {
                                            comm.rdma_ring_exchange_inline(mtp.d_mk_cand_loc.ptr, mtp.d_mk_cand_peer.ptr, 24, gs);
                                        }
                                        cuda_ops::rad_cuda_markov_commit_b1_graph(
                                            mtp.d_mk_cand_loc.ptr,
                                            mtp.d_mk_cand_peer.ptr,
                                            mtp.d_mk_state.ptr,
                                            j as i32,
                                            is_d,
                                            gs,
                                        );
                                    }
                                }
                            } else {
                                self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, gs);
                                cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, mi, v_local as i32, gs);
                                if in_graph_mk_b1 {
                                    let is_d = if self.world > 1 { 1 } else { 0 };
                                    for j in 0..blk {
                                        let row_ptr = (self.d_logits.ptr as *const u8).add(j * v_local * 2) as *const c_void;
                                        let bt2_ptr = (mtp.d_base_top2.ptr as *const u8).add(j * 16) as *const c_void;
                                        cuda_ops::rad_cuda_markov_top2_b1_graph_step(
                                            row_ptr,
                                            mtp.markov_head_i8.ptr,
                                            mtp.markov_head_scale.ptr,
                                            mtp.markov_head_l2.ptr,
                                            bt2_ptr,
                                            mtp.markov_embed.ptr,
                                            hfd_f_ptr,
                                            hfd_b_ptr,
                                            hfd_a_ptr,
                                            mtp.d_mk_state.ptr,
                                            mtp.d_sam_sp_table.ptr,
                                            offset,
                                            self.d_arg_vals.ptr,
                                            self.d_arg_ids.ptr,
                                            mtp.d_mk_cand_loc.ptr,
                                            v_local as i32,
                                            gs,
                                        );
                                        if self.world > 1 {
                                            comm.rdma_ring_exchange_inline(mtp.d_mk_cand_loc.ptr, mtp.d_mk_cand_peer.ptr, 24, gs);
                                        }
                                        cuda_ops::rad_cuda_markov_commit_b1_graph(
                                            mtp.d_mk_cand_loc.ptr,
                                            mtp.d_mk_cand_peer.ptr,
                                            mtp.d_mk_state.ptr,
                                            j as i32,
                                            is_d,
                                            gs,
                                        );
                                    }
                                }
                            }
                        })
                    }
                    .map_err(CudaFail)?;
                    self.mtp_prefix_mega_graphs.insert(mkey, g);
                }
                self.mtp_prefix_mega_graphs.get(&mkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
            for l in 0..mtp.layers.len() {
                let tail_only = !use_g && head_off > 0 && l + 1 == mtp.layers.len();
                let ex_rows = if tail_only { blk } else { cur_blk };
                let ex_mi = ex_rows as i32;
                if use_g {
                    let gkey = (l, mtp_mode, self.kv_raw_base);
                    if !self.mtp_attn_graphs.contains_key(&gkey) {
                        let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                        let g = unsafe {
                            CudaCapturedGraph::capture(|gs| {
                                let lw = &mtp.layers[l];
                                let aux = self.aux_stream.stream;
                                if l > 0 {
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                                }
                                let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, gs);
                                self.aux_stream.fork(gs);
                                if !dual_ok {
                                    self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
                                }
                                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                if !dual_ok {
                                    self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, gs);
                                }
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                                self.aux_stream.join(gs);
                                cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                                let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
                                cuda_ops::rad_cuda_mqa_attn_sink_dspark_f16(self.d_q.ptr, mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.d_attn_out.ptr, mi, n_heads_local as i32, start_pos, d_sp_ptr, SW_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, gs);
                                self.wo_ab_proj(lw, branch_dst0, mi, gs);
                            })
                        }
                        .map_err(CudaFail)?;
                        self.mtp_attn_graphs.insert(gkey, g);
                    }
                    self.mtp_attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
                } else if use_pg {
                    let gkey = (l, cur_blk, head_off, mtp_mode, self.kv_raw_base);
                    if !self.mtp_prefix_attn_graphs.contains_key(&gkey) {
                        let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                        let g = unsafe {
                            CudaCapturedGraph::capture(|gs| {
                                let lw = &mtp.layers[l];
                                let aux = self.aux_stream.stream;
                                if l > 0 {
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, cur_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                                }
                                let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, cur_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                if tail_only {
                                    self.aux_stream.fork(gs);
                                    self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, cur_mi, 0, aux);
                                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                    cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, cur_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, aux);
                                    let q_in = (self.d_normed.ptr as *const u8).add(head_off * d * 2) as *const c_void;
                                    self.exl3_proj(q_in, &lw.wq_a, self.d_q_lora.ptr, ex_mi, 0, gs);
                                    self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, ex_mi, gs);
                                    if qnorm_on {
                                        cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, ex_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                    }
                                    cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, std::ptr::null_mut(), ex_mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos + head_off as i32, d_rp_q_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                    self.aux_stream.join(gs);
                                } else {
                                    let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, cur_mi, gs);
                                    self.aux_stream.fork(gs);
                                    if !dual_ok {
                                        self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, cur_mi, 0, aux);
                                    }
                                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                    if !dual_ok {
                                        self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, cur_mi, 0, gs);
                                    }
                                    self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, cur_mi, gs);
                                    if qnorm_on {
                                        cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, cur_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                    }
                                    self.aux_stream.join(gs);
                                    cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, self.d_kv_normed.ptr, cur_mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                }
                                let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                                let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
                                let q_off_i = if tail_only { head_off as i32 } else { 0 };
                                cuda_ops::rad_cuda_mqa_attn_sink_dspark_prefix_f16(self.d_q.ptr, mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.d_attn_out.ptr, ex_mi, cur_mi, n_heads_local as i32, start_pos, d_sp_ptr, SW_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, head_off as i32, q_off_i, gs);
                                self.wo_ab_proj(lw, branch_dst0, ex_mi, gs);
                            })
                        }
                        .map_err(CudaFail)?;
                        self.mtp_prefix_attn_graphs.insert(gkey, g);
                    }
                    self.mtp_prefix_attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
                } else {
                    unsafe {
                        let lw = &mtp.layers[l];
                        let aux = self.aux_stream.stream;
                        let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                        cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, cur_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        self.aux_stream.fork(stream);
                        self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, cur_mi, 0, aux);
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                        if tail_only {
                            cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, cur_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, std::ptr::null(), tc.rope_theta, 0, 1.0f32, aux);
                            let q_in = (self.d_normed.ptr as *const u8).add(head_off * d * 2) as *const c_void;
                            self.exl3_proj(q_in, &lw.wq_a, self.d_q_lora.ptr, ex_mi, 0, stream);
                            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, ex_mi, stream);
                            if qnorm_on {
                                cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, ex_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, stream);
                            }
                            cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, std::ptr::null_mut(), ex_mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos + head_off as i32, std::ptr::null(), tc.rope_theta, 0, 1.0f32, stream);
                            self.aux_stream.join(stream);
                        } else {
                            self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, cur_mi, 0, stream);
                            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, cur_mi, stream);
                            if qnorm_on {
                                cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, cur_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, stream);
                            }
                            self.aux_stream.join(stream);
                            cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, self.d_kv_normed.ptr, cur_mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, std::ptr::null(), tc.rope_theta, 0, 1.0f32, stream);
                        }
                        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                        let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
                        let q_off_i = if tail_only { head_off as i32 } else { 0 };
                        cuda_ops::rad_cuda_mqa_attn_sink_dspark_prefix_f16(self.d_q.ptr, mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.d_attn_out.ptr, ex_mi, cur_mi, n_heads_local as i32, start_pos, std::ptr::null(), SW_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, head_off as i32, q_off_i, stream);
                        self.wo_ab_proj(lw, branch_dst0, ex_mi, stream);
                    }
                }
                let pf0 = Some((mtp.layers[l].shared_w1.trellis.ptr as *const c_void, mtp.layers[l].shared_w1.trellis.len));
                let (b_self, b_peer) = self.exchange_branch_slot_pf(ex_rows, 0, pf0, comm)?;
                if use_g {
                    if !self.mtp_ffn_graphs.contains_key(&l) {
                        let g = unsafe {
                            CudaCapturedGraph::capture(|gs| {
                                let lw = &mtp.layers[l];
                                let aux = self.aux_stream.stream;
                                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let tk = tc.dspark_num_experts_per_tok as i32;
                                self.aux_stream.fork(gs);
                                self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, aux);
                                self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                                self.moe_route_layer(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, 1.0f32, 0, gs);
                                self.moe_experts_and_combine(lw, tk, mi, true, branch_dst1, gs);
                            })
                        }
                        .map_err(CudaFail)?;
                        self.mtp_ffn_graphs.insert(l, g);
                    }
                    self.mtp_ffn_graphs.get(&l).unwrap().launch_on(stream).map_err(CudaFail)?;
                } else if use_pg {
                    let fkey = (l, ex_rows, head_off, tail_only);
                    if !self.mtp_prefix_ffn_graphs.contains_key(&fkey) {
                        let g = unsafe {
                            CudaCapturedGraph::capture(|gs| {
                                let lw = &mtp.layers[l];
                                let aux = self.aux_stream.stream;
                                let st_ptr = if tail_only { (self.d_streams.ptr as *mut u8).add(head_off * 4 * d * 2) as *mut c_void } else { self.d_streams.ptr };
                                let hc_ptr = if tail_only { (self.d_h_coeff.ptr as *mut u8).add(head_off * 24 * 4) as *mut c_void } else { self.d_h_coeff.ptr };
                                let pa_ptr = if tail_only { (self.d_pre_a.ptr as *const u8).add(head_off * 4 * 4) as *const c_void } else { self.d_pre_a.ptr as *const c_void };
                                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(st_ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, pa_ptr, lw.ffn_norm.ptr, hc_ptr, self.d_pre_b.ptr, self.d_normed.ptr, ex_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let tk = tc.dspark_num_experts_per_tok as i32;
                                self.aux_stream.fork(gs);
                                self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, ex_mi, tc.swiglu_limit, true, aux);
                                self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, ex_mi, 0, aux);
                                self.moe_route_layer(lw, ex_mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, 1.0f32, 0, gs);
                                self.moe_experts_and_combine(lw, tk, ex_mi, true, branch_dst1, gs);
                            })
                        }
                        .map_err(CudaFail)?;
                        self.mtp_prefix_ffn_graphs.insert(fkey, g);
                    }
                    self.mtp_prefix_ffn_graphs.get(&fkey).unwrap().launch_on(stream).map_err(CudaFail)?;
                } else {
                    unsafe {
                        let lw = &mtp.layers[l];
                        let aux = self.aux_stream.stream;
                        let st_ptr = if tail_only { (self.d_streams.ptr as *mut u8).add(head_off * 4 * d * 2) as *mut c_void } else { self.d_streams.ptr };
                        let hc_ptr = if tail_only { (self.d_h_coeff.ptr as *mut u8).add(head_off * 24 * 4) as *mut c_void } else { self.d_h_coeff.ptr };
                        let pa_ptr = if tail_only { (self.d_pre_a.ptr as *const u8).add(head_off * 4 * 4) as *const c_void } else { self.d_pre_a.ptr as *const c_void };
                        cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(st_ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, pa_ptr, lw.ffn_norm.ptr, hc_ptr, self.d_pre_b.ptr, self.d_normed.ptr, ex_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        let tk = tc.dspark_num_experts_per_tok as i32;
                        self.aux_stream.fork(stream);
                        self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, ex_mi, tc.swiglu_limit, true, aux);
                        self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, ex_mi, 0, aux);
                        self.moe_route_layer(lw, ex_mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, 1.0f32, 0, stream);
                        self.moe_experts_and_combine(lw, tk, ex_mi, true, branch_dst1, stream);
                    }
                }
                let pf1 = if l + 1 < mtp.layers.len() {
                    Some((mtp.layers[l + 1].wq_a.trellis.ptr as *const c_void, mtp.layers[l + 1].wq_a.trellis.len))
                } else {
                    None
                };
                let (b_self2, b_peer2) = self.exchange_branch_slot_pf(ex_rows, 1, pf1, comm)?;
                if !use_g && !use_pg {
                    unsafe {
                        if l + 1 == mtp.layers.len() {
                            let st_ptr = if tail_only { (self.d_streams.ptr as *mut u8).add(head_off * 4 * d * 2) as *mut c_void } else { self.d_streams.ptr };
                            let hc_ptr = if tail_only { (self.d_h_coeff.ptr as *const u8).add(head_off * 24 * 4) as *const f32 } else { self.d_h_coeff.ptr as *const f32 };
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(st_ptr, b_self2, b_peer2, hc_ptr, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, ex_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        } else {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, ex_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                        }
                    }
                }
            }
            if use_g {
                if self.mtp_head_graph.is_none() {
                    let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            if let Some(ref cw) = mtp.conf_head {
                                cuda_ops::rad_cuda_dspark_conf_base_streams(self.d_streams.ptr, self.d_pre_b.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
                            }
                            if use_shortlist {
                                self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, gs);
                            } else {
                                self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, gs);
                                cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, mi, v_local as i32, gs);
                            }
                        })
                    }
                    .map_err(CudaFail)?;
                    self.mtp_head_graph = Some(g);
                }
                self.mtp_head_graph.as_ref().unwrap().launch_on(stream).map_err(CudaFail)?;
            } else if use_pg {
                if !self.mtp_prefix_head_graphs.contains_key(&head_off) {
                    let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            let st_ptr = (self.d_streams.ptr as *mut u8).add(head_off * 4 * d * 2) as *mut c_void;
                            let hc_ptr = (self.d_h_coeff.ptr as *const u8).add(head_off * 24 * 4) as *const f32;
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(st_ptr, rs, rr, hc_ptr, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            if let Some(ref cw) = mtp.conf_head {
                                cuda_ops::rad_cuda_dspark_conf_base_streams(st_ptr as *const c_void, self.d_pre_b.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
                            }
                            if use_shortlist {
                                self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, gs);
                            } else {
                                self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, gs);
                                cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, mi, v_local as i32, gs);
                            }
                        })
                    }
                    .map_err(CudaFail)?;
                    self.mtp_prefix_head_graphs.insert(head_off, g);
                }
                self.mtp_prefix_head_graphs.get(&head_off).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    if let Some(ref cw) = mtp.conf_head {
                        let st_ptr = if head_off > 0 { (self.d_streams.ptr as *const u8).add(head_off * 4 * d * 2) as *const c_void } else { self.d_streams.ptr as *const c_void };
                        cuda_ops::rad_cuda_dspark_conf_base_streams(st_ptr, self.d_pre_b.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, stream);
                    }
                    if use_shortlist {
                        self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, stream);
                    } else {
                        self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, stream);
                        cuda_ops::rad_cuda_logits_top2_rows_f16(self.d_logits.ptr, mtp.d_base_top2.ptr, mi, v_local as i32, stream);
                    }
                }
            }
            }
            let has_conf = mtp.conf_head.is_some();
            if in_graph_mk_b1 {
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                let (otok, oval, osum, oalt_id, oalt_val) = unsafe {
                    let st = &*(mtp.d_mk_state.ptr as *const RadMarkovB1State);
                    (st.out_tok, st.out_val, st.out_sum, st.out_alt_id, st.out_alt_val)
                };
                for i in 0..blk {
                    let prev_tok = *out.last().unwrap();
                    let bid = otok[i];
                    let bval = oval[i];
                    let sum_e = osum[i];
                    let bid2 = oalt_id[i];
                    let bval2 = oalt_val[i];
                    let p_raw = if sum_e > 0.0f32 { (1.0f32 / sum_e).clamp(0.0f32, 1.0f32) } else { 0.5f32 };
                    if bid2 >= 0 && bid2 != bid {
                        fork_cands.push((out.len() - 1, bid2, (bval - bval2).max(0.0f32)));
                    }
                    let p_acc = if has_conf {
                        let cbase = mtp.d_conf_base.as_f32_slice()[i];
                        let cmk = mtp.conf_mk_bias.get(prev_tok as usize).copied().unwrap_or(0.0f32);
                        let z = cbase + cmk;
                        if l_pre == 0 && !had_sam_ext {
                            raw_logits.push(z);
                        }
                        let sig = 1.0f32 / (1.0f32 + (-(z + conf_bias)).exp());
                        (sig * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                    } else {
                        (p_raw * evict_alpha.max(0.0f32)).min(1.0f32).powf(0.60f32)
                    };
                    p_cum *= p_acc;
                    probs.push(p_acc);
                    out.push(bid);
                }
            } else {
            for i in 0..blk {
                let prev_tok = *out.last().unwrap();
                let (sp_tok, sp_boost) = if i == 0 && use_ring_mtp {
                    sp0_pre
                } else {
                    let mut sp_buf = [0u8; 8];
                    if self.rank == 0 {
                        let (st, sb) = sam_soft_prior_lookup(history, &out);
                        sp_buf[0..4].copy_from_slice(&st.to_le_bytes());
                        sp_buf[4..8].copy_from_slice(&sb.to_bits().to_le_bytes());
                    }
                    comm.bcast_small_rdma(0, &mut sp_buf)?;
                    (
                        i32::from_le_bytes([sp_buf[0], sp_buf[1], sp_buf[2], sp_buf[3]]),
                        f32::from_bits(u32::from_le_bytes([sp_buf[4], sp_buf[5], sp_buf[6], sp_buf[7]])),
                    )
                };
                unsafe {
                    if use_shortlist {
                        let ids_ptr = (mtp.d_sl_ids.ptr as *const u8).add(i * 1024 * 4) as *const c_void;
                        let scs_ptr = (mtp.d_sl_scores.ptr as *const u8).add(i * 1024 * 4) as *const c_void;
                        cuda_ops::rad_cuda_markov_shortlist512_top2_hfd_sp_i8_f16(
                            ids_ptr,
                            scs_ptr,
                            mtp.markov_head_i8.ptr,
                            mtp.markov_head_scale.ptr,
                            mtp.markov_embed.ptr,
                            prev_tok,
                            hfd_f_ptr,
                            hfd_b_ptr,
                            hfd_a_ptr,
                            sp_tok,
                            sp_boost,
                            offset,
                            self.d_best_val.ptr,
                            self.d_best_id.ptr,
                            v_local as i32,
                            m_rank,
                            stream,
                        );
                    } else {
                        let row_ptr = (self.d_logits.ptr as *const u8).add(i * v_local * 2) as *const c_void;
                        let bt2_ptr = (mtp.d_base_top2.ptr as *const u8).add(i * 16) as *const c_void;
                        cuda_ops::rad_cuda_markov_top2_conf_cs_hfd_sp_i8_f16(
                            row_ptr,
                            mtp.markov_head_i8.ptr,
                            mtp.markov_head_scale.ptr,
                            mtp.markov_head_l2.ptr,
                            bt2_ptr,
                            mtp.markov_embed.ptr,
                            prev_tok,
                            hfd_f_ptr,
                            hfd_b_ptr,
                            hfd_a_ptr,
                            sp_tok,
                            sp_boost,
                            offset,
                            self.d_arg_vals.ptr,
                            self.d_arg_ids.ptr,
                            self.d_best_val.ptr,
                            self.d_best_id.ptr,
                            v_local as i32,
                            m_rank,
                            stream,
                        );
                    }
                }
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                let bvs = self.d_best_val.as_f32_slice();
                let mut bval = bvs[0];
                let sum_exp = bvs[1];
                let mut bval2 = bvs[2];
                let mut bid = unsafe { *(self.d_best_id.ptr as *const i32) } + offset;
                let raw_id2 = unsafe { *((self.d_best_id.ptr as *const i32).add(1)) };
                let mut bid2 = if raw_id2 >= 0 { raw_id2 + offset } else { -1 };
                let p_raw = comm.all_reduce_top2_conf(&mut bval, &mut bid, &mut bval2, &mut bid2, sum_exp)?;
                if bid2 >= 0 && bid2 != bid {
                    fork_cands.push((out.len() - 1, bid2, (bval - bval2).max(0.0f32)));
                }
                let p_acc = if has_conf {
                    let cbase = mtp.d_conf_base.as_f32_slice()[i];
                    let cmk = mtp.conf_mk_bias.get(prev_tok as usize).copied().unwrap_or(0.0f32);
                    let z = cbase + cmk;
                    if l_pre == 0 && !had_sam_ext {
                        raw_logits.push(z);
                    }
                    let sig = 1.0f32 / (1.0f32 + (-(z + conf_bias)).exp());
                    (sig * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                } else {
                    (p_raw * evict_alpha.max(0.0f32)).min(1.0f32).powf(0.60f32)
                };
                p_cum *= p_acc;
                probs.push(p_acc);
                out.push(bid);
            }
            }
            if b_idx == 0 && !fork_cands.is_empty() {
                static USE_YTREE_CONT: OnceLock<bool> = OnceLock::new();
                let ytree_on = *USE_YTREE_CONT.get_or_init(|| std::env::var("RAD_NO_YTREE").map(|v| v != "1").unwrap_or(true));
                if ytree_on {
                    let mut fctrl = [0u8; 64];
                    let mut sel_meta: Vec<(usize, usize, i32, usize, f32)> = Vec::with_capacity(3);
                    if self.rank == 0 {
                        let eos_id = self.cfg.eos_token_id;
                        let mut scored: Vec<(f32, usize, usize, i32, f32)> = Vec::with_capacity(blk);
                        let mut reach = 1.0f32;
                        for j in 0..l_pre {
                            reach *= probs.get(j).copied().unwrap_or(0.95f32);
                        }
                        for &(depth, alt_tok, margin) in &fork_cands {
                            if depth >= l_pre && depth < l_pre + blk && depth <= 7 {
                                let r1_j = depth - l_pre;
                                let p_j = probs.get(depth).copied().unwrap_or(0.5f32).clamp(0.05f32, 0.95f32);
                                let mut r_here = reach;
                                for k in 0..r1_j {
                                    r_here *= probs.get(l_pre + k).copied().unwrap_or(0.5f32).clamp(0.05f32, 0.98f32);
                                }
                                if alt_tok >= 0 && alt_tok != out[depth + 1] && alt_tok != eos_id && margin < 2.60f32 {
                                    let ev = r_here * (1.0f32 - p_j) * (-0.85f32 * margin).exp();
                                    if ev > 0.022f32 {
                                        scored.push((ev, r1_j, depth, alt_tok, margin));
                                    }
                                }
                            }
                        }
                        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                        let n_sel = scored.len().min(3);
                        fctrl[0] = n_sel as u8;
                        for (fi, &(ev, r1_j, depth, alt_tok, margin)) in scored.iter().take(n_sel).enumerate() {
                            let avail = blk.saturating_sub(r1_j);
                            let want_len = if fi < 2 && ev >= 0.055f32 && margin < 1.35f32 {
                                if fi == 0 && margin < 0.90f32 { 3usize.min(avail) } else { 2usize.min(avail) }
                            } else {
                                1usize
                            };
                            let base = 4 + fi * 16;
                            fctrl[base] = r1_j as u8;
                            fctrl[base + 1] = depth as u8;
                            fctrl[base + 2] = want_len as u8;
                            fctrl[base + 4..base + 8].copy_from_slice(&alt_tok.to_le_bytes());
                            fctrl[base + 8..base + 12].copy_from_slice(&margin.to_bits().to_le_bytes());
                        }
                    }
                    comm.bcast_small_rdma(0, &mut fctrl)?;
                    let n_sel = (fctrl[0] as usize).min(3);
                    for fi in 0..n_sel {
                        let base = 4 + fi * 16;
                        let r1_j = fctrl[base] as usize;
                        let depth = fctrl[base + 1] as usize;
                        let want_len = (fctrl[base + 2] as usize).clamp(1, blk);
                        let alt_tok = i32::from_le_bytes([fctrl[base + 4], fctrl[base + 5], fctrl[base + 6], fctrl[base + 7]]);
                        let margin = f32::from_bits(u32::from_le_bytes([fctrl[base + 8], fctrl[base + 9], fctrl[base + 10], fctrl[base + 11]]));
                        sel_meta.push((r1_j, depth, alt_tok, want_len, margin));
                    }
                    if in_graph_mk_b1 {
                        let mut any_gpu_cont = false;
                        let st_stride = std::mem::size_of::<RadMarkovB1State>();
                        let is_d = if self.world > 1 { 1 } else { 0 };
                        for (fi, &(r1_j, depth, alt_tok, want_len, _)) in sel_meta.iter().enumerate() {
                            if want_len <= 1 || fi >= 3 {
                                continue;
                            }
                            any_gpu_cont = true;
                            let mut fctx = Vec::with_capacity(depth + 2);
                            fctx.extend_from_slice(&out[..=depth]);
                            fctx.push(alt_tok);
                            let (sctx, slen) = init_sp_ctx(&hist_tail[..hist_tail_len], &fctx);
                            unsafe {
                                let fst_ptr = (mtp.d_mk_state.ptr as *mut u8).add((1 + fi) * st_stride) as *mut c_void;
                                let fst = &mut *(fst_ptr as *mut RadMarkovB1State);
                                fst.cur_tok = alt_tok;
                                fst.cur_sp_tok = -1;
                                fst.cur_sp_boost = 0.0f32;
                                fst.sp_ctx_len = slen;
                                fst.sp_ctx = sctx;
                                for fj in 1..want_len {
                                    let rj = r1_j + fj;
                                    if rj >= blk {
                                        break;
                                    }
                                    if use_shortlist {
                                        let ids_ptr = (mtp.d_sl_ids.ptr as *const u8).add(rj * 1024 * 4) as *const c_void;
                                        let scs_ptr = (mtp.d_sl_scores.ptr as *const u8).add(rj * 1024 * 4) as *const c_void;
                                        cuda_ops::rad_cuda_markov_shortlist512_b1_graph_step(
                                            ids_ptr,
                                            scs_ptr,
                                            mtp.markov_head_i8.ptr,
                                            mtp.markov_head_scale.ptr,
                                            mtp.markov_embed.ptr,
                                            hfd_f_ptr,
                                            hfd_b_ptr,
                                            hfd_a_ptr,
                                            fst_ptr,
                                            mtp.d_sam_sp_table.ptr,
                                            offset,
                                            mtp.d_mk_cand_loc.ptr,
                                            v_local as i32,
                                            stream,
                                        );
                                    } else {
                                        let row_ptr = (self.d_logits.ptr as *const u8).add(rj * v_local * 2) as *const c_void;
                                        let bt2_ptr = (mtp.d_base_top2.ptr as *const u8).add(rj * 16) as *const c_void;
                                        cuda_ops::rad_cuda_markov_top2_b1_graph_step(
                                            row_ptr,
                                            mtp.markov_head_i8.ptr,
                                            mtp.markov_head_scale.ptr,
                                            mtp.markov_head_l2.ptr,
                                            bt2_ptr,
                                            mtp.markov_embed.ptr,
                                            hfd_f_ptr,
                                            hfd_b_ptr,
                                            hfd_a_ptr,
                                            fst_ptr,
                                            mtp.d_sam_sp_table.ptr,
                                            offset,
                                            self.d_arg_vals.ptr,
                                            self.d_arg_ids.ptr,
                                            mtp.d_mk_cand_loc.ptr,
                                            v_local as i32,
                                            stream,
                                        );
                                    }
                                    if self.world > 1 {
                                        comm.rdma_ring_exchange_inline(mtp.d_mk_cand_loc.ptr, mtp.d_mk_cand_peer.ptr, 24, stream);
                                    }
                                    cuda_ops::rad_cuda_markov_commit_b1_graph(
                                        mtp.d_mk_cand_loc.ptr,
                                        mtp.d_mk_cand_peer.ptr,
                                        fst_ptr,
                                        (fj - 1) as i32,
                                        is_d,
                                        stream,
                                    );
                                }
                            }
                        }
                        if any_gpu_cont {
                            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                        }
                        for (fi, &(r1_j, depth, alt_tok, want_len, margin)) in sel_meta.iter().enumerate() {
                            let mut ftoks = Vec::with_capacity(8);
                            let mut fprobs = Vec::with_capacity(8);
                            ftoks.push(alt_tok);
                            if want_len > 1 && fi < 3 {
                                let (otok, osum) = unsafe {
                                    let fst_ptr = (mtp.d_mk_state.ptr as *const u8).add((1 + fi) * st_stride) as *const RadMarkovB1State;
                                    ((*fst_ptr).out_tok, (*fst_ptr).out_sum)
                                };
                                let mut fcur = alt_tok;
                                for fj in 1..want_len {
                                    let rj = r1_j + fj;
                                    if rj >= blk {
                                        break;
                                    }
                                    let bid = otok[fj - 1];
                                    let sum_e = osum[fj - 1];
                                    let p_raw = if sum_e > 0.0f32 { (1.0f32 / sum_e).clamp(0.0f32, 1.0f32) } else { 0.5f32 };
                                    let p_c = if has_conf {
                                        let cbase = mtp.d_conf_base.as_f32_slice()[rj];
                                        let cmk = mtp.conf_mk_bias.get(fcur as usize).copied().unwrap_or(0.0f32);
                                        let z = cbase + cmk;
                                        let sig = 1.0f32 / (1.0f32 + (-(z + conf_bias)).exp());
                                        (sig * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                                    } else {
                                        (p_raw * evict_alpha.max(0.0f32)).min(1.0f32).powf(0.60f32)
                                    };
                                    ftoks.push(bid);
                                    fprobs.push(p_c);
                                    fcur = bid;
                                    if bid == self.cfg.eos_token_id {
                                        break;
                                    }
                                }
                            }
                            if self.rank == 0 && !ftoks.is_empty() && *ftoks.last().unwrap() != self.cfg.eos_token_id {
                                let mut fctx = Vec::with_capacity(depth + 1 + ftoks.len());
                                fctx.extend_from_slice(&out[..=depth]);
                                fctx.extend_from_slice(&ftoks);
                                let fcap = 6usize.min(10usize.saturating_sub(ftoks.len()));
                                if fcap >= 2 {
                                    if let Some((extra, fdv)) = ngram_draft_suffix(history, &fctx, fcap) {
                                        if fdv || extra.len() >= 4 {
                                            let p_sam = if fdv { 0.94f32 } else { 0.80f32 };
                                            for &tk in &extra {
                                                ftoks.push(tk);
                                                fprobs.push(p_sam);
                                            }
                                        }
                                    }
                                }
                            }
                            fork_branches.push(ForkBranch {
                                depth,
                                toks: ftoks,
                                cont_probs: fprobs,
                                margin,
                            });
                        }
                    } else {
                    for &(r1_j, depth, alt_tok, want_len, margin) in &sel_meta {
                        let mut ftoks = Vec::with_capacity(8);
                        let mut fprobs = Vec::with_capacity(8);
                        ftoks.push(alt_tok);
                        let mut fcur = alt_tok;
                        for fj in 1..want_len {
                            let rj = r1_j + fj;
                            if rj >= blk {
                                break;
                            }
                            let mut sp_buf = [0u8; 8];
                            if self.rank == 0 {
                                let mut fctx = Vec::with_capacity(depth + 1 + ftoks.len());
                                fctx.extend_from_slice(&out[..=depth]);
                                fctx.extend_from_slice(&ftoks);
                                let (st, sb) = sam_soft_prior_lookup(history, &fctx);
                                sp_buf[0..4].copy_from_slice(&st.to_le_bytes());
                                sp_buf[4..8].copy_from_slice(&sb.to_bits().to_le_bytes());
                            }
                            comm.bcast_small_rdma(0, &mut sp_buf)?;
                            let sp_tok = i32::from_le_bytes([sp_buf[0], sp_buf[1], sp_buf[2], sp_buf[3]]);
                            let sp_boost = f32::from_bits(u32::from_le_bytes([sp_buf[4], sp_buf[5], sp_buf[6], sp_buf[7]]));
                            unsafe {
                                let row_ptr = (self.d_logits.ptr as *const u8).add(rj * v_local * 2) as *const c_void;
                                let bt2_ptr = (mtp.d_base_top2.ptr as *const u8).add(rj * 16) as *const c_void;
                                cuda_ops::rad_cuda_markov_top2_conf_cs_hfd_sp_i8_f16(
                                    row_ptr,
                                    mtp.markov_head_i8.ptr,
                                    mtp.markov_head_scale.ptr,
                                    mtp.markov_head_l2.ptr,
                                    bt2_ptr,
                                    mtp.markov_embed.ptr,
                                    fcur,
                                    hfd_f_ptr,
                                    hfd_b_ptr,
                                    hfd_a_ptr,
                                    sp_tok,
                                    sp_boost,
                                    offset,
                                    self.d_arg_vals.ptr,
                                    self.d_arg_ids.ptr,
                                    self.d_best_val.ptr,
                                    self.d_best_id.ptr,
                                    v_local as i32,
                                    m_rank,
                                    stream,
                                );
                            }
                            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                            let bvs = self.d_best_val.as_f32_slice();
                            let mut bval = bvs[0];
                            let sum_exp = bvs[1];
                            let mut bval2 = bvs[2];
                            let mut bid = unsafe { *(self.d_best_id.ptr as *const i32) } + offset;
                            let raw_id2 = unsafe { *((self.d_best_id.ptr as *const i32).add(1)) };
                            let mut bid2 = if raw_id2 >= 0 { raw_id2 + offset } else { -1 };
                            let p_raw = comm.all_reduce_top2_conf(&mut bval, &mut bid, &mut bval2, &mut bid2, sum_exp)?;
                            let p_c = if has_conf {
                                let cbase = mtp.d_conf_base.as_f32_slice()[rj];
                                let cmk = mtp.conf_mk_bias.get(fcur as usize).copied().unwrap_or(0.0f32);
                                let z = cbase + cmk;
                                let sig = 1.0f32 / (1.0f32 + (-(z + conf_bias)).exp());
                                (sig * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                            } else {
                                (p_raw * evict_alpha.max(0.0f32)).min(1.0f32).powf(0.60f32)
                            };
                            ftoks.push(bid);
                            fprobs.push(p_c);
                            fcur = bid;
                            if bid == self.cfg.eos_token_id {
                                break;
                            }
                        }
                        if self.rank == 0 && !ftoks.is_empty() && *ftoks.last().unwrap() != self.cfg.eos_token_id {
                            let mut fctx = Vec::with_capacity(depth + 1 + ftoks.len());
                            fctx.extend_from_slice(&out[..=depth]);
                            fctx.extend_from_slice(&ftoks);
                            let fcap = 6usize.min(10usize.saturating_sub(ftoks.len()));
                            if fcap >= 2 {
                                if let Some((extra, fdv)) = ngram_draft_suffix(history, &fctx, fcap) {
                                    if fdv || extra.len() >= 4 {
                                        let p_sam = if fdv { 0.94f32 } else { 0.80f32 };
                                        for &tk in &extra {
                                            ftoks.push(tk);
                                            fprobs.push(p_sam);
                                        }
                                    }
                                }
                            }
                        }
                        fork_branches.push(ForkBranch {
                            depth,
                            toks: ftoks,
                            cont_probs: fprobs,
                            margin,
                        });
                    }
                    }
                }
            }
        }
        self.last_draft_logits = raw_logits;
        self.last_draft_probs = probs;
        self.last_fork_cands = fork_cands;
        self.last_fork_branches = fork_branches;
        self.last_blocks_drafted = blocks_drafted;
        self.mtp = Some(mtp);
        Ok(out)
    }

    pub fn step_speculative(&mut self, history: &[i32], anchor: i32, comm: &mut Tp2Comm) -> Result<Vec<i32>> {
        self.step_speculative_with_pred(history, &[], anchor, comm)
    }

    pub fn step_speculative_with_pred(&mut self, history: &[i32], pred_ids: &[i32], anchor: i32, comm: &mut Tp2Comm) -> Result<Vec<i32>> {
        static TRACE_SPEC: OnceLock<bool> = OnceLock::new();
        static MAX_BLK: OnceLock<usize> = OnceLock::new();
        let trace = *TRACE_SPEC.get_or_init(|| std::env::var("RAD_TRACE_SPEC").map(|v| v == "1").unwrap_or(false));
        let max_blk = *MAX_BLK.get_or_init(|| {
            std::env::var("RAD_MAX_DSPARK_BLK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(1, 4)
        });
        let max_k_lim = if self.last_acc >= 96 {
            MAX_DECODE_BATCH
        } else if self.last_acc >= 48 {
            64
        } else {
            31
        };
        let max_k = max_k_lim.min(self.kv_slot_ctx.saturating_sub(self.pos + 1));
        let g_before_draft = self.total_graph_count();
        let t_draft = Instant::now();
        let in_edit = self.last_acc >= 24;
        let mut sam_fork_branch: Option<(Vec<i32>, bool)> = None;
        let (mut draft, mode) = if max_k >= 4 {
            if let Some(pd) = prediction_draft_cfg(pred_ids, history, anchor, max_k.max(64).min(self.kv_slot_ctx.saturating_sub(self.pos + 1)), self.last_acc) {
                (pd, "prediction")
            } else if let Some((ng, is_dv)) = sam_probe_with_dv(history, anchor, max_k, in_edit) {
                let sam_k = ng.len().saturating_sub(1);
                if self.mtp.is_none() || (is_dv && sam_k >= 13) || (!is_dv && sam_k >= 6) || (in_edit && sam_k >= 13) {
                    (ng, "ngram")
                } else if is_dv && sam_k >= 1 && sam_k <= 12 && sam_k + 5 <= 23 && self.mtp.is_some() {
                    let p_len = sam_k.min(12);
                    let pref = &ng[1..1 + p_len];
                    let n_blk = max_blk.min(((self.kv_slot_ctx.saturating_sub(self.pos + p_len + 1)) / 5).max(1));
                    let mut flat = Vec::with_capacity(2 + p_len);
                    flat.push(n_blk as i32);
                    flat.push(anchor);
                    flat.extend_from_slice(pref);
                    comm.broadcast_cmd_i32_vec(25u32, &flat)?;
                    (self.draft_dspark_prefix(anchor, pref, history, n_blk, comm)?, "dspark")
                } else {
                    if sam_k >= 1 {
                        sam_fork_branch = Some((ng[1..1 + sam_k.min(6)].to_vec(), is_dv));
                    }
                    let n_blk = max_blk.min(((self.kv_slot_ctx.saturating_sub(self.pos + 1)) / 5).max(1));
                    comm.broadcast_cmd_u32s(5u32, &[anchor as u32, n_blk as u32])?;
                    (self.draft_dspark_prefix(anchor, &[], history, n_blk, comm)?, "dspark")
                }
            } else if self.mtp.is_some() {
                let n_blk = max_blk.min(((self.kv_slot_ctx.saturating_sub(self.pos + 1)) / 5).max(1));
                comm.broadcast_cmd_u32s(5u32, &[anchor as u32, n_blk as u32])?;
                (self.draft_dspark_prefix(anchor, &[], history, n_blk, comm)?, "dspark")
            } else {
                (vec![anchor], "single")
            }
        } else {
            (vec![anchor], "single")
        };
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
        if mode == "dspark" && self.last_blocks_drafted > 0 && self.total_graph_count() == g_before_draft {
            let per_blk = (draft_ms as f32) / (self.last_blocks_drafted as f32);
            if per_blk > 0.5f32 && per_blk < 20.0f32 {
                self.draft_blk_ms_ema = 0.85f32 * self.draft_blk_ms_ema + 0.15f32 * per_blk;
            }
        }
        let mut neural_draft_cnt = 0usize;
        let mut e_at = [1.0f32; 33];
        let mut reach_at = [1.0f32; 33];
        let mut p_blend = [0.5f32; 32];
        let mut paid_draft_ms_est = (draft_ms as f32).clamp(1.2f32, 16.0f32);
        static USE_YTREE: OnceLock<bool> = OnceLock::new();
        let use_ytree = *USE_YTREE.get_or_init(|| std::env::var("RAD_NO_YTREE").map(|v| v != "1").unwrap_or(true));
        let mut chosen_forks: Vec<(usize, Vec<i32>)> = Vec::new();
        if mode == "dspark" && draft.len() >= 2 {
            neural_draft_cnt = draft.len() - 1;
            let cap_ext = 32usize.min(max_k).saturating_sub(draft.len());
            if cap_ext >= 2 {
                if let Some((extra, diff_ver)) = ngram_draft_suffix(history, &draft, cap_ext) {
                    let p_sam = if diff_ver { 0.95f32 } else { 0.80f32 };
                    for &tk in &extra {
                        draft.push(tk);
                        self.last_draft_probs.push(p_sam);
                    }
                }
            }
            if draft.len() >= 2 && !self.last_draft_probs.is_empty() {
                let k_tot = (draft.len() - 1).min(31);
                let mut pc = 1.0f32;
                let mut ee = 1.0f32;
                for idx in 0..k_tot {
                    let p = self.last_draft_probs.get(idx).copied().unwrap_or(0.5f32);
                    let pe = self.ema_pos_acc[idx.min(self.ema_pos_acc.len() - 1)];
                    let pb = if idx < neural_draft_cnt {
                        if idx < 5 { 0.85f32 * p + 0.15f32 * pe } else { 0.95f32 * p + 0.05f32 * p.max(pe) }
                    } else {
                        p
                    };
                    p_blend[idx] = pb;
                    pc *= pb;
                    ee += pc;
                    e_at[idx + 2] = ee;
                    reach_at[idx + 1] = pc;
                }
                if self.total_graph_count() != g_before_draft {
                    paid_draft_ms_est = (self.last_blocks_drafted.max(1) as f32) * self.draft_blk_ms_ema;
                }
                let p0 = p_blend[0];
                let max_km_cand = if p0 < 0.25f32 { k_tot.min(1) } else { k_tot };
                let eos_id = self.cfg.eos_token_id;
                let can_tree = use_ytree
                    && self.pos + 26 <= self.cfg.text_config.index_topk
                    && self.pos + 26 <= self.kv_slot_ctx;
                let mut cand_branches: Vec<(usize, Vec<i32>, Vec<f32>, f32)> = Vec::new();
                if can_tree {
                    if let Some((ref stoks, is_dv)) = sam_fork_branch {
                        if !stoks.is_empty() && stoks[0] >= 0 && stoks[0] != draft[1] && stoks[0] != eos_id {
                            let cp = if is_dv { 0.94f32 } else { 0.78f32 };
                            let fprobs = vec![cp; stoks.len().saturating_sub(1)];
                            let gap = if is_dv { 0.65f32 } else { 1.15f32 };
                            cand_branches.push((0, stoks.clone(), fprobs, gap));
                        }
                    }
                    for fb in &self.last_fork_branches {
                        if fb.depth < k_tot && fb.depth <= 7 && !fb.toks.is_empty() {
                            let t0 = fb.toks[0];
                            if t0 >= 0 && t0 != draft[fb.depth + 1] && t0 != eos_id {
                                let dup = cand_branches.iter().any(|(d, ts, _, _)| *d == fb.depth && ts[0] == t0);
                                if !dup {
                                    cand_branches.push((fb.depth, fb.toks.clone(), fb.cont_probs.clone(), fb.margin));
                                }
                            }
                        }
                    }
                    if cand_branches.is_empty() {
                        for &(jd, alt_tok, margin) in &self.last_fork_cands {
                            if jd >= k_tot || jd > 5 {
                                break;
                            }
                            if alt_tok >= 0 && alt_tok != draft[jd + 1] && alt_tok != eos_id && margin < 1.8f32 {
                                cand_branches.push((jd, vec![alt_tok], Vec::new(), margin));
                            }
                        }
                    }
                    cand_branches.truncate(3);
                }
                let nf = cand_branches.len();
                let mut fork_gains: Vec<Vec<f32>> = Vec::with_capacity(nf);
                let mut fork_ok: Vec<bool> = vec![false; nf];
                for f in 0..nf {
                    let (jd, ref ftoks, ref fprobs, margin) = cand_branches[f];
                    let p_jd = p_blend[jd];
                    let mut gains = vec![0.0f32];
                    if !ftoks.is_empty() && jd < k_tot && jd <= 7 && p_jd >= 0.16f32 {
                        let r2 = (-0.85f32 * margin).exp();
                        let tie_scale = (p_jd / 0.35f32).min(1.0f32);
                        let p_alt = (0.62f32 * r2 * tie_scale).clamp(0.02f32, 0.58f32);
                        let p_hit0 = reach_at[jd] * (1.0f32 - p_jd) * p_alt;
                        let mut q_cum = 1.0f32;
                        let mut g_acc = p_hit0;
                        gains.push(g_acc);
                        let flim = ftoks.len().min(12);
                        for fl in 2..=flim {
                            let pc = fprobs.get(fl - 2).copied().unwrap_or(0.5f32).clamp(0.05f32, 0.96f32);
                            let qe = self.ema_pos_acc[(jd + fl - 1).min(self.ema_pos_acc.len() - 1)];
                            let pf_step = if pc >= 0.90f32 { pc } else { 0.85f32 * pc + 0.15f32 * qe };
                            q_cum *= pf_step;
                            g_acc += p_hit0 * q_cum;
                            gains.push(g_acc);
                        }
                        fork_ok[f] = true;
                    }
                    fork_gains.push(gains);
                }
                let mut best_km = 0usize;
                let mut best_fl = [0usize; 3];
                let mut best_r = 1.0f32 / (paid_draft_ms_est + self.est_ver_ms(1));
                for km in 1..=max_km_cand {
                    let m_len = 1 + km;
                    let r = e_at[m_len] / (paid_draft_ms_est + self.est_ver_ms(m_len));
                    if r > best_r {
                        best_r = r;
                        best_km = km;
                        best_fl = [0; 3];
                    }
                    if nf == 0 || m_len >= 24 {
                        continue;
                    }
                    let mut cur_fl = [0usize; 3];
                    let mut cap_fl = [0usize; 3];
                    for f in 0..nf {
                        let jd = cand_branches[f].0;
                        cap_fl[f] = if fork_ok[f] && km > jd {
                            fork_gains[f].len().saturating_sub(1)
                        } else {
                            0
                        };
                    }
                    let mut phys_m = m_len;
                    let mut active_f = 0usize;
                    let mut e_tot = e_at[m_len];
                    let mut eff_m = m_len as f32;
                    while phys_m < 24 {
                        let mut pick_f: Option<usize> = None;
                        let mut pick_ratio = 0.0f32;
                        let mut pick_dg = 0.0f32;
                        let mut pick_dm = 0.0f32;
                        for f in 0..nf {
                            if cur_fl[f] >= cap_fl[f] {
                                continue;
                            }
                            if cur_fl[f] == 0 && active_f >= 3 {
                                continue;
                            }
                            let dg = fork_gains[f][cur_fl[f] + 1] - fork_gains[f][cur_fl[f]];
                            let dm = if cur_fl[f] == 0 { 0.72f32 } else { 0.85f32 };
                            let ratio = dg / dm;
                            if ratio > pick_ratio {
                                pick_ratio = ratio;
                                pick_f = Some(f);
                                pick_dg = dg;
                                pick_dm = dm;
                            }
                        }
                        let Some(pf) = pick_f else { break };
                        if pick_dg < 0.02f32 {
                            break;
                        }
                        if cur_fl[pf] == 0 {
                            active_f += 1;
                        }
                        cur_fl[pf] += 1;
                        phys_m += 1;
                        e_tot += pick_dg;
                        eff_m += pick_dm;
                        let fr = e_tot / (paid_draft_ms_est + self.est_ver_ms_f(eff_m));
                        if fr > best_r {
                            best_r = fr;
                            best_km = km;
                            best_fl = cur_fl;
                        }
                    }
                }
                let best_m = 1 + best_km;
                draft.truncate(best_m);
                neural_draft_cnt = neural_draft_cnt.min(best_km);
                for f in 0..nf {
                    if best_fl[f] > 0 && best_km > cand_branches[f].0 {
                        chosen_forks.push((cand_branches[f].0, cand_branches[f].1[..best_fl[f]].to_vec()));
                    }
                }
            }
        }
        self.last_draft_len = draft.len();
        if draft.len() > 1 {
            let start_pos = self.pos;
            let main_len = draft.len();
            if !chosen_forks.is_empty() {
                let mut tree_toks = Vec::with_capacity(16);
                let mut pos_off = Vec::with_capacity(16);
                let mut anc_mask = Vec::with_capacity(16);
                let mut comp_lim_off = Vec::with_capacity(16);
                let mut parent_row = Vec::with_capacity(16);
                for i in 0..main_len {
                    tree_toks.push(draft[i]);
                    pos_off.push(i as i32);
                    anc_mask.push((1u32 << (i + 1)) - 1u32);
                    comp_lim_off.push((i + 1) as i32);
                    parent_row.push(if i == 0 { -1i32 } else { (i - 1) as i32 });
                }
                let mut fork_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(chosen_forks.len());
                for (jd, ftoks) in &chosen_forks {
                    let row0 = tree_toks.len();
                    let mut par = *jd as i32;
                    let mut mask = anc_mask[*jd];
                    for (k, &tk) in ftoks.iter().enumerate() {
                        let r = tree_toks.len();
                        mask |= 1u32 << r;
                        tree_toks.push(tk);
                        pos_off.push((*jd + 1 + k) as i32);
                        anc_mask.push(mask);
                        comp_lim_off.push((*jd + 1) as i32);
                        parent_row.push(par);
                        par = r as i32;
                    }
                    fork_spans.push((*jd, row0, ftoks.len()));
                }
                let tm = tree_toks.len();
                let mut flat = Vec::with_capacity(2 + 5 * tm);
                flat.push(tm as i32);
                flat.push(main_len as i32);
                flat.extend_from_slice(&tree_toks);
                flat.extend_from_slice(&pos_off);
                for &mk in &anc_mask {
                    flat.push(mk as i32);
                }
                flat.extend_from_slice(&comp_lim_off);
                flat.extend_from_slice(&parent_row);
                let g_before = self.total_graph_count();
                let t_ver = Instant::now();
                comm.broadcast_cmd_i32_vec(29u32, &flat)?;
                let preds = self.step_batch_tree_multi(&tree_toks, main_len, &pos_off, &anc_mask, &comp_lim_off, &parent_row, comm)?;
                let ver_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
                if self.total_graph_count() == g_before {
                    self.observe_verify_ms(tm, ver_ms as f32);
                }
                let mut accepted = Vec::with_capacity(16);
                let mut k_acc = 0usize;
                let mut fork_hit = false;
                let mut hit_jd = 0usize;
                let mut hit_row0 = 0usize;
                let mut hit_flen = 0usize;
                let mut hit_last_row = 0usize;
                for i in 0..main_len {
                    let pred = preds[i];
                    accepted.push(pred);
                    k_acc += 1;
                    if i + 1 < main_len && pred != draft[i + 1] {
                        if let Some(&(_, r0, flen)) = fork_spans.iter().find(|&&(jd, r0, _)| jd == i && tree_toks[r0] == pred) {
                            fork_hit = true;
                            hit_jd = i;
                            hit_row0 = r0;
                            for fk in 0..flen {
                                let fp = preds[r0 + fk];
                                accepted.push(fp);
                                k_acc += 1;
                                hit_flen = fk + 1;
                                hit_last_row = r0 + fk;
                                if fk + 1 < flen && fp != tree_toks[r0 + fk + 1] {
                                    break;
                                }
                            }
                        }
                        break;
                    }
                }
                if fork_hit && hit_flen > 0 {
                    let src_p = (start_pos + hit_row0) as i32;
                    let dst_p = (start_pos + hit_jd + 1) as i32;
                    comm.broadcast_cmd_u32s(22u32, &[src_p as u32, dst_p as u32, hit_flen as u32])?;
                    self.copy_kv_rows_all_layers(src_p, dst_p, hit_flen as i32)?;
                    if self.tok_history.len() < start_pos + hit_jd + 1 + hit_flen {
                        self.tok_history.resize(start_pos + hit_jd + 1 + hit_flen, 2);
                    }
                    for fk in 0..hit_flen {
                        self.tok_history[start_pos + hit_jd + 1 + fk] = tree_toks[hit_row0 + fk];
                    }
                }
                let hfd_s = self.kv_raw_base / SW_SLOT_RING;
                let miss_i = if fork_hit { hit_jd } else { k_acc.saturating_sub(1) };
                if miss_i + 1 < main_len && preds[miss_i] != draft[miss_i + 1] {
                    let pt = draft[miss_i];
                    let tt = preds[miss_i];
                    let dt = draft[miss_i + 1];
                    comm.broadcast_cmd_u32s(24u32, &[hfd_s as u32, pt as u32, tt as u32, dt as u32])?;
                    self.hfd_update_miss(hfd_s, pt, tt, dt);
                }
                if !self.last_draft_logits.is_empty() && neural_draft_cnt > 0 {
                    let logits = std::mem::take(&mut self.last_draft_logits);
                    let main_acc = if fork_hit { hit_jd + 1 } else { k_acc };
                    self.observe_platt_conf(&logits, neural_draft_cnt, main_acc);
                    self.observe_pos_acc(neural_draft_cnt, main_acc);
                }
                if k_acc >= main_len {
                    self.dspark_blocks = (self.dspark_blocks + 1).min(max_blk);
                } else if k_acc <= 3 {
                    self.dspark_blocks = 1;
                } else if k_acc + 2 < main_len {
                    self.dspark_blocks = self.dspark_blocks.saturating_sub(1).max(1);
                }
                if trace && self.rank == 0 {
                    let p0 = self.last_draft_probs.first().copied().unwrap_or(0.0);
                    let p1 = self.last_draft_probs.get(1).copied().unwrap_or(0.0);
                    let p2 = self.last_draft_probs.get(2).copied().unwrap_or(0.0);
                    println!(
                        "[spec] mode={mode}+mtree draft={} nf={} acc={k_acc} fhit={fork_hit} flen={hit_flen} draft_ms={draft_ms:.1} ver_ms={ver_ms:.1} p=({p0:.2},{p1:.2},{p2:.2}) vb={:.1} vs={:.2} cb={:.2}",
                        tm, chosen_forks.len(), self.ver_base_ms, self.ver_slope_ms, self.conf_bias
                    );
                }
                self.last_acc = k_acc;
                let new_pos = start_pos + k_acc;
                self.pos = new_pos;
                let ctx_row = if fork_hit { hit_last_row.min(20) } else { k_acc.saturating_sub(1).min(20) };
                if let Some(ref mut mtp) = self.mtp {
                    mtp.last_ctx_row = ctx_row;
                }
                let a0 = *accepted.last().unwrap_or(&anchor);
                let mut wctx = [a0, -1i32, -1i32, -1i32];
                for back in 1..4usize {
                    if k_acc > back {
                        wctx[back] = accepted[k_acc - 1 - back];
                    } else if k_acc == back {
                        wctx[back] = anchor;
                    } else {
                        let hb = back - k_acc;
                        if history.len() >= hb {
                            wctx[back] = history[history.len() - hb];
                        }
                    }
                }
                if !self.engram_layers.is_empty() {
                    if self.engram_host_rank == 0 {
                        self.warm_engram_one(wctx);
                        comm.broadcast_cmd_u32s(3u32, &[new_pos as u32, ctx_row as u32])?;
                    } else {
                        comm.broadcast_cmd_u32s(28u32, &[new_pos as u32, ctx_row as u32, wctx[0] as u32, wctx[1] as u32, wctx[2] as u32, wctx[3] as u32])?;
                    }
                } else {
                    comm.broadcast_cmd_u32s(3u32, &[new_pos as u32, ctx_row as u32])?;
                }
                return Ok(accepted);
            }
            let g_before = self.total_graph_count();
            let t_ver = Instant::now();
            comm.broadcast_cmd_i32_vec(2u32, &draft)?;
            let preds = self.step_batch(&draft, comm)?;
            let ver_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
            if self.total_graph_count() == g_before {
                self.observe_verify_ms(draft.len(), ver_ms as f32);
            }
            let mut accepted = Vec::with_capacity(draft.len());
            let mut k_acc = 0usize;
            for i in 0..draft.len() {
                let pred = preds[i];
                accepted.push(pred);
                k_acc += 1;
                if i + 1 < draft.len() && pred != draft[i + 1] {
                    break;
                }
            }
            if mode == "dspark" {
                if k_acc < draft.len() {
                    let hfd_s = self.kv_raw_base / SW_SLOT_RING;
                    let mi_m = k_acc - 1;
                    let pt = draft[mi_m];
                    let tt = preds[mi_m];
                    let dt = draft[mi_m + 1];
                    comm.broadcast_cmd_u32s(24u32, &[hfd_s as u32, pt as u32, tt as u32, dt as u32])?;
                    self.hfd_update_miss(hfd_s, pt, tt, dt);
                }
                if !self.last_draft_logits.is_empty() && neural_draft_cnt > 0 {
                    let logits = std::mem::take(&mut self.last_draft_logits);
                    self.observe_platt_conf(&logits, neural_draft_cnt, k_acc);
                    self.observe_pos_acc(neural_draft_cnt, k_acc);
                }
                if k_acc == draft.len() {
                    self.dspark_blocks = (self.dspark_blocks + 1).min(max_blk);
                } else if k_acc <= 3 {
                    self.dspark_blocks = 1;
                } else if k_acc + 2 < draft.len() {
                    self.dspark_blocks = self.dspark_blocks.saturating_sub(1).max(1);
                }
            }
            if trace && self.rank == 0 {
                let p0 = self.last_draft_probs.first().copied().unwrap_or(0.0);
                let p1 = self.last_draft_probs.get(1).copied().unwrap_or(0.0);
                let p2 = self.last_draft_probs.get(2).copied().unwrap_or(0.0);
                println!(
                    "[spec] mode={mode} draft={} acc={k_acc} draft_ms={draft_ms:.1} ver_ms={ver_ms:.1} p=({p0:.2},{p1:.2},{p2:.2}) vb={:.1} vs={:.2} cb={:.2}",
                    draft.len(), self.ver_base_ms, self.ver_slope_ms, self.conf_bias
                );
            }
            self.last_acc = k_acc;
            let new_pos = start_pos + k_acc;
            self.pos = new_pos;
            let ctx_row = k_acc.saturating_sub(1).min(20);
            if let Some(ref mut mtp) = self.mtp {
                mtp.last_ctx_row = ctx_row;
            }
            let a0 = *accepted.last().unwrap_or(&anchor);
            let mut wctx = [a0, -1i32, -1i32, -1i32];
            for back in 1..4usize {
                if k_acc > back {
                    wctx[back] = accepted[k_acc - 1 - back];
                } else if k_acc == back {
                    wctx[back] = anchor;
                } else {
                    let hb = back - k_acc;
                    if history.len() >= hb {
                        wctx[back] = history[history.len() - hb];
                    }
                }
            }
            if !self.engram_layers.is_empty() {
                if self.engram_host_rank == 0 {
                    self.warm_engram_one(wctx);
                    comm.broadcast_cmd_u32s(3u32, &[new_pos as u32, ctx_row as u32])?;
                } else {
                    comm.broadcast_cmd_u32s(28u32, &[new_pos as u32, ctx_row as u32, wctx[0] as u32, wctx[1] as u32, wctx[2] as u32, wctx[3] as u32])?;
                }
            } else {
                comm.broadcast_cmd_u32s(3u32, &[new_pos as u32, ctx_row as u32])?;
            }
            return Ok(accepted);
        }
        comm.broadcast_cmd_i32_vec(2u32, &[anchor])?;
        let preds = self.step_batch(&[anchor], comm)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.last_ctx_row = 0;
        }
        Ok(preds)
    }

    pub fn draft_dspark_sampled(
        &mut self,
        anchor: i32,
        n_blocks: usize,
        params: &SamplingParams,
        seed: u64,
        comm: &mut Tp2Comm,
    ) -> Result<(Vec<i32>, Vec<Vec<(i32, f32)>>)> {
        let Some(mtp) = self.mtp.take() else {
            return Ok((vec![anchor], Vec::new()));
        };
        let tc = self.cfg.text_config.clone();
        let d = tc.hidden_size;
        let blk = tc.dspark_block_size.max(2).min(8);
        let n_blk = n_blocks.max(1).min(4);
        let mi = blk as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let stream: CudaStream = std::ptr::null_mut();
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let rdma_ptrs = comm.rdma_ptrs();
        let (branch_dst0, branch_dst1) = (
            rdma_ptrs.map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr),
            comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr),
        );
        let use_mtp_graph = rdma_ptrs.is_some();
        let d_sp_ptr = self.d_start_pos.ptr as *const i32;
        let v_local = self.head.n;
        let m_rank = tc.dspark_markov_rank.max(1) as i32;
        let offset = (self.rank * v_local) as i32;
        let world = comm.world_size();
        let mut out = Vec::with_capacity(n_blk * blk + 1);
        let mut q_dists: Vec<Vec<(i32, f32)>> = Vec::with_capacity(n_blk * blk);
        let mut probs: Vec<f32> = Vec::with_capacity(n_blk * blk);
        let mut p_cum = 1.0f32;
        let mut pc_est = 1.0f32;
        let mut ee_est = 1.0f32;
        let mut blocks_drafted = 0usize;
        let draft_blk_ms = if self.draft_head.is_some() { 3.0f32 } else if self.head_screen.is_some() { 4.2f32 } else { 4.8f32 };
        let ver_ms_at = |m_len: usize| -> f32 {
            14.5f32 + 4.1f32 * (m_len.max(1) as f32)
        };
        out.push(anchor);

        for b_idx in 0..n_blk {
            if b_idx > 0 {
                let m_cur = out.len();
                let cur_t = (b_idx as f32) * draft_blk_ms + ver_ms_at(m_cur);
                let nxt_t = ((b_idx + 1) as f32) * draft_blk_ms + ver_ms_at(m_cur + blk);
                let tail_start = probs.len().saturating_sub(blk);
                let tail_p = probs[tail_start..].iter().copied().sum::<f32>() / (probs.len() - tail_start).max(1) as f32;
                let p_cont = tail_p.clamp(0.45f32, 0.96f32);
                let mut e_extra = 0.0f32;
                let mut pc_proj = pc_est;
                for _ in 0..blk {
                    pc_proj *= p_cont;
                    e_extra += pc_proj;
                }
                let rate_now = ee_est / cur_t;
                let rate_nxt = (ee_est + e_extra) / nxt_t;
                let min_p = if b_idx == 1 { 0.24f32 } else if b_idx == 2 { 0.15f32 } else { 0.12f32 };
                if rate_nxt <= rate_now || (p_cum < min_p && rate_nxt <= rate_now * 1.03f32) {
                    break;
                }
            }
            blocks_drafted += 1;
            let qnorm_on = dspark_qnorm_enabled();
            let pos_shift = dspark_pos_shift();
            let start_pos = (self.pos + b_idx * blk) as i32;
            let rope_pos = (start_pos + pos_shift).max(0);
            let sp_pair = [start_pos, rope_pos];
            let sp_bytes = unsafe { std::slice::from_raw_parts(sp_pair.as_ptr() as *const u8, 8) };
            self.d_start_pos.copy_from(sp_bytes, Some(stream)).map_err(CudaFail)?;
            let d_rp_ptr = unsafe { d_sp_ptr.add(1) };
            let mut draft_in = vec![tc.dspark_noise_token_id; blk];
            draft_in[0] = *out.last().unwrap();
            let tok_bytes = unsafe { std::slice::from_raw_parts(draft_in.as_ptr() as *const u8, blk * 4) };
            self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;

            unsafe {
                self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, mi, stream);
            }

            let mtp_eff = if tc.sliding_window > 0 && start_pos > tc.sliding_window as i32 {
                tc.sliding_window as i32
            } else {
                start_pos
            };
            let mtp_mode: u8 = (if mtp_eff >= 1024 && blk <= 16 { 1 } else { 0 }) | (if b_idx + 1 < n_blk { 2 } else { 0 });

            for l in 0..mtp.layers.len() {
                if use_mtp_graph {
                    let gkey = (l, mtp_mode, self.kv_raw_base);
                    if !self.mtp_attn_graphs.contains_key(&gkey) {
                        let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                        let g = unsafe {
                            CudaCapturedGraph::capture(|gs| {
                                let lw = &mtp.layers[l];
                                let aux = self.aux_stream.stream;
                                if l > 0 {
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                                }
                                let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                self.aux_stream.fork(gs);
                                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
                                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, gs);
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.d_q.ptr, mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                                self.aux_stream.join(gs);
                                cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                                let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
                                cuda_ops::rad_cuda_mqa_attn_sink_dspark_f16(self.d_q.ptr, mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.d_attn_out.ptr, mi, n_heads_local as i32, start_pos, d_sp_ptr, SW_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, gs);
                                if b_idx + 1 < n_blk {
                                    cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, mtp_k, mtp_k, mi, start_pos, d_sp_ptr, SW_SLOT_RING as i32, tc.head_dim as i32, gs);
                                }
                                self.wo_ab_proj(lw, branch_dst0, mi, gs);
                            })
                        }
                        .map_err(CudaFail)?;
                        self.mtp_attn_graphs.insert(gkey, g);
                    }
                    self.mtp_attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
                } else {
                    unsafe {
                        let lw = &mtp.layers[l];
                        let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                        cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_q_lora.ptr, lw.q_norm.ptr, self.d_q_normed.ptr, mi, tc.q_lora_rank as i32, tc.rms_norm_eps, stream);
                        self.exl3_proj(self.d_q_normed.ptr, &lw.wq_b, self.d_q.ptr, mi, 0, stream);
                        if qnorm_on {
                            cuda_ops::rad_cuda_rms_norm_unit_f16(self.d_q.ptr, mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, stream);
                        }
                        self.exl3_proj(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
                        cuda_ops::rad_cuda_rope_yarn_f16(self.d_q.ptr, self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, std::ptr::null(), tc.rope_theta, 0, 1.0f32, stream);
                        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                        let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.kv_raw_base * tc.head_dim * 2) as *mut c_void;
                        cuda_ops::rad_cuda_mqa_attn_sink_dspark_f16(self.d_q.ptr, mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.d_attn_out.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), SW_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, stream);
                        if b_idx + 1 < n_blk {
                            cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, mtp_k, mtp_k, mi, start_pos, std::ptr::null(), SW_SLOT_RING as i32, tc.head_dim as i32, stream);
                        }
                        self.wo_ab_proj(lw, branch_dst0, mi, stream);
                    }
                }
                let pf0 = Some((mtp.layers[l].shared_w1.trellis.ptr as *const c_void, mtp.layers[l].shared_w1.trellis.len));
                let (b_self, b_peer) = self.exchange_branch_slot_pf(blk, 0, pf0, comm)?;
                if use_mtp_graph {
                    if !self.mtp_ffn_graphs.contains_key(&l) {
                        let g = unsafe {
                            CudaCapturedGraph::capture(|gs| {
                                let lw = &mtp.layers[l];
                                let aux = self.aux_stream.stream;
                                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let tk = tc.dspark_num_experts_per_tok as i32;
                                self.aux_stream.fork(gs);
                                self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, aux);
                                self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                                self.moe_route_layer(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, 1.0f32, 0, gs);
                                self.moe_experts_and_combine(lw, tk, mi, true, branch_dst1, gs);
                            })
                        }
                        .map_err(CudaFail)?;
                        self.mtp_ffn_graphs.insert(l, g);
                    }
                    self.mtp_ffn_graphs.get(&l).unwrap().launch_on(stream).map_err(CudaFail)?;
                } else {
                    unsafe {
                        let lw = &mtp.layers[l];
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self, b_peer, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                        cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_ffn_fn.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        let tk = tc.dspark_num_experts_per_tok as i32;
                        cuda_ops::rad_cuda_moe_route_sqrtsoftplus(self.d_normed.ptr, lw.gate_w.ptr, lw.gate_bias.ptr, self.d_gate_raw.ptr, self.d_gate_sel.ptr, self.d_topk_ids.ptr, self.d_topk_weights.ptr, mi, tc.dspark_n_routed_experts as i32, d as i32, tk, tc.routed_scaling_factor, stream);
                        self.exl3_proj(self.d_normed.ptr, &lw.shared_w1, self.d_shared_g.ptr, mi, 0, stream);
                        self.exl3_proj_swiglu(self.d_normed.ptr, &lw.shared_w3, self.d_shared_g.ptr, lw.shared_w2.suh_or_null(), self.d_shared_g.ptr, mi, tc.swiglu_limit, stream);
                        self.exl3_proj_prerot(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, stream);
                        self.moe_experts_and_combine(lw, tk, mi, false, branch_dst1, stream);
                    }
                }
                let pf1 = if l + 1 < mtp.layers.len() {
                    Some((mtp.layers[l + 1].wq_a.trellis.ptr as *const c_void, mtp.layers[l + 1].wq_a.trellis.len))
                } else {
                    None
                };
                let (b_self2, b_peer2) = self.exchange_branch_slot_pf(blk, 1, pf1, comm)?;
                if !use_mtp_graph {
                    unsafe {
                        if l + 1 == mtp.layers.len() {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        } else {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                        }
                    }
                }
            }
            if use_mtp_graph {
                if self.mtp_head_graph.is_none() {
                    let (rs, rr) = comm.rdma_ptrs_slot(1).unwrap();
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs, rr, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            if let Some(ref cw) = mtp.conf_head {
                                cuda_ops::rad_cuda_dspark_conf_base_streams(self.d_streams.ptr, self.d_pre_b.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
                            }
                            self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.mtp_head_graph = Some(g);
                }
                self.mtp_head_graph.as_ref().unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    if let Some(ref cw) = mtp.conf_head {
                        cuda_ops::rad_cuda_dspark_conf_base_streams(self.d_streams.ptr, self.d_pre_b.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, stream);
                    }
                    self.draft_head_proj(self.d_normed.ptr, self.d_logits.ptr, mi, stream);
                }
            }
            let has_conf = mtp.conf_head.is_some();
            for i in 0..blk {
                let prev_tok = *out.last().unwrap();
                unsafe {
                    let row_ptr = (self.d_logits.ptr as *const u8).add(i * v_local * 2) as *const c_void;
                    cuda_ops::rad_cuda_markov_topk32_i8_f16(
                        row_ptr,
                        mtp.markov_head_i8.ptr,
                        mtp.markov_head_scale.ptr,
                        mtp.markov_embed.ptr,
                        prev_tok,
                        self.d_arg_vals.ptr,
                        self.d_arg_ids.ptr,
                        self.d_topk_vals.ptr,
                        self.d_topk_ids_out.ptr,
                        v_local as i32,
                        m_rank,
                        stream,
                    );
                }
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                let local_vals = self.d_topk_vals.as_f32_slice()[..32].to_vec();
                let mut local_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_topk_ids_out.ptr as *const i32, 32) }.to_vec();
                for id in &mut local_ids {
                    *id += offset;
                }
                let (all_v, all_i) = comm.all_gather_topk(&local_vals, &local_ids)?;
                let mut row: Vec<(f32, i32)> = Vec::with_capacity(32 * world);
                for k in 0..all_v.len() {
                    row.push((all_v[k], all_i[k]));
                }
                row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let q_dist = build_sampling_dist(&row, &[], None, params);
                let draft_seed = seed.wrapping_add((self.pos + b_idx * blk + i) as u64);
                let bid = sample_from_dist(&q_dist, draft_seed);
                let p_acc = if has_conf {
                    let cbase = mtp.d_conf_base.as_f32_slice()[i];
                    let cmk = mtp.conf_mk_bias.get(prev_tok as usize).copied().unwrap_or(0.0f32);
                    (1.0f32 / (1.0f32 + (-(cbase + cmk)).exp())).clamp(0.05f32, 0.99f32)
                } else {
                    let p_pick = q_dist
                        .iter()
                        .find(|&&(id, _)| id == bid)
                        .map(|&(_, p)| p)
                        .unwrap_or(0.5f32)
                        .clamp(0.05f32, 1.0f32);
                    (0.55f32 + 0.40f32 * p_pick).clamp(0.55f32, 0.96f32)
                };
                p_cum *= p_acc;
                pc_est *= p_acc;
                ee_est += pc_est;
                probs.push(p_acc);
                out.push(bid);
                q_dists.push(q_dist);
            }
        }
        if out.len() >= 3 {
            let mut e_at = [1.0f32; 24];
            let mut pc = 1.0f32;
            let mut ee = 1.0f32;
            for (idx, &p) in probs.iter().enumerate() {
                pc *= p;
                ee += pc;
                let m_len = idx + 2;
                if m_len < e_at.len() {
                    e_at[m_len] = ee;
                }
            }
            let paid_draft_ms = (blocks_drafted as f32) * draft_blk_ms;
            let cands: &[usize] = &[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 21];
            let mut best_m = out.len();
            let mut best_r = -1.0f32;
            for &cm in cands {
                if cm <= out.len() {
                    let r = e_at[cm] / (paid_draft_ms + ver_ms_at(cm));
                    if r > best_r {
                        best_r = r;
                        best_m = cm;
                    }
                }
            }
            out.truncate(best_m);
            q_dists.truncate(best_m.saturating_sub(1));
        }
        self.mtp = Some(mtp);
        Ok((out, q_dists))
    }

    pub fn step_speculative_sampled(
        &mut self,
        history: &[i32],
        pred_ids: &[i32],
        gen_ids: &[u32],
        cycle_start: usize,
        anchor: i32,
        params: &SamplingParams,
        seed: u64,
        comm: &mut Tp2Comm,
    ) -> Result<Vec<i32>> {
        let tail = if cycle_start <= gen_ids.len() { &gen_ids[cycle_start..] } else { gen_ids };
        let ban_tok = rad_http::detect_loop_next_token(tail).map(|t| t as i32);
        if !params.needs_sampling() && ban_tok.is_none() {
            return self.step_speculative_with_pred(history, pred_ids, anchor, comm);
        }
        if ban_tok.is_some() {
            self.last_acc = 0;
            self.last_draft_len = 1;
            let step_seed = seed.wrapping_add(self.pos as u64);
            comm.broadcast_cmd_i32_vec(13u32, &[anchor])?;
            let rows = self.step_batch_topk(&[anchor], comm)?;
            let picked = sample_from_candidates(&rows[0], tail, ban_tok, params, step_seed);
            if let Some(ref mut mtp) = self.mtp {
                mtp.last_ctx_row = 0;
            }
            return Ok(vec![picked]);
        }
        static TRACE_SPEC: OnceLock<bool> = OnceLock::new();
        static MAX_BLK_S: OnceLock<usize> = OnceLock::new();
        let trace = *TRACE_SPEC.get_or_init(|| std::env::var("RAD_TRACE_SPEC").map(|v| v == "1").unwrap_or(false));
        let max_blk = *MAX_BLK_S.get_or_init(|| {
            std::env::var("RAD_MAX_DSPARK_BLK_SAMPLED")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(1, 4)
        });
        let max_k = 32usize.min(self.kv_slot_ctx.saturating_sub(self.pos + 1));
        let in_edit = self.last_acc >= 12;
        let t_draft = Instant::now();
        let (draft, _q_dists, mode) = if max_k >= 4 {
            if let Some(pd) = prediction_draft_cfg(pred_ids, history, anchor, max_k.max(64).min(self.kv_slot_ctx.saturating_sub(self.pos + 1)), self.last_acc) {
                (pd, Vec::new(), "prediction")
            } else if let Some(ng) = ngram_draft_cfg(history, anchor, max_k, in_edit) {
                (ng, Vec::new(), "ngram")
            } else if self.mtp.is_some() {
                let n_blk = max_blk.min(((self.kv_slot_ctx.saturating_sub(self.pos + 1)) / 5).max(1));
                let args = [
                    anchor as u32,
                    n_blk as u32,
                    params.temperature.to_bits(),
                    params.top_p.to_bits(),
                    params.top_k as u32,
                    (seed & 0xffff_ffff) as u32,
                    (seed >> 32) as u32,
                ];
                comm.broadcast_cmd_u32s(16u32, &args)?;
                let (d, q) = self.draft_dspark_sampled(anchor, n_blk, params, seed, comm)?;
                (d, q, "dspark_sampled")
            } else {
                (vec![anchor], Vec::new(), "single")
            }
        } else {
            (vec![anchor], Vec::new(), "single")
        };
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
        self.last_draft_len = draft.len();
        let start_pos = self.pos;
        let t_ver = Instant::now();
        comm.broadcast_cmd_i32_vec(13u32, &draft)?;
        let rows = self.step_batch_topk(&draft, comm)?;
        let ver_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
        let mut accepted = Vec::with_capacity(draft.len());
        let mut rolling: Vec<u32> = tail.iter().copied().collect();
        let mut k_acc = 0usize;
        for i in 0..draft.len() {
            let step_ban = rad_http::detect_loop_next_token(&rolling).map(|t| t as i32);
            let step_seed = seed.wrapping_add((start_pos + i) as u64);
            let p_dist = build_sampling_dist(&rows[i], &rolling, step_ban, params);
            if i + 1 < draft.len() {
                let (ok, picked) = verify_coupled_gumbel_token(&p_dist, draft[i + 1], step_seed);
                accepted.push(picked);
                rolling.push(picked as u32);
                k_acc += 1;
                if !ok {
                    break;
                }
            } else {
                let bonus = sample_from_dist(&p_dist, step_seed);
                accepted.push(bonus);
                rolling.push(bonus as u32);
                k_acc += 1;
            }
        }
        if mode == "dspark_sampled" {
            if k_acc == draft.len() {
                self.dspark_blocks = (self.dspark_blocks + 1).min(max_blk);
            } else if k_acc <= 4 {
                self.dspark_blocks = 1;
            } else if k_acc + 3 < draft.len() {
                self.dspark_blocks = self.dspark_blocks.saturating_sub(1).max(1);
            }
        }
        if trace && self.rank == 0 {
            println!(
                "[spec-s] mode={mode} draft={} acc={k_acc} next_blk={} draft_ms={draft_ms:.1} ver_ms={ver_ms:.1}",
                draft.len(),
                self.dspark_blocks
            );
        }
        self.last_acc = k_acc;
        let new_pos = start_pos + k_acc;
        self.pos = new_pos;
        let ctx_row = k_acc.saturating_sub(1).min(20);
        if let Some(ref mut mtp) = self.mtp {
            mtp.last_ctx_row = ctx_row;
        }
        if draft.len() > 1 {
            comm.broadcast_cmd_u32s(3u32, &[new_pos as u32, ctx_row as u32])?;
        }
        Ok(accepted)
    }
}

#[cfg(test)]
mod spec_sampling_tests {
    use super::*;

    #[test]
    fn speculative_sampling_is_unbiased() {
        let p_dist = vec![(10, 0.50f32), (20, 0.30f32), (30, 0.15f32), (40, 0.05f32)];
        let q_dist = vec![(10, 0.35f32), (20, 0.45f32), (30, 0.10f32), (40, 0.10f32)];
        let n = 200_000usize;
        let mut counts = [0usize; 4];
        let mut acc_n = 0usize;
        for i in 0..n {
            let s0 = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0x123456789abcdef0;
            let d = sample_from_dist(&q_dist, s0);
            let (ok, out) = verify_speculative_token(&p_dist, &q_dist, d, s0 ^ 0xfedcba9876543210);
            if ok {
                acc_n += 1;
            }
            match out {
                10 => counts[0] += 1,
                20 => counts[1] += 1,
                30 => counts[2] += 1,
                40 => counts[3] += 1,
                _ => panic!("unexpected token {out}"),
            }
        }
        let expected_acc = 0.35 + 0.30 + 0.10 + 0.05;
        let emp_acc = acc_n as f64 / n as f64;
        assert!((emp_acc - expected_acc).abs() < 0.01, "acc={emp_acc} expected={expected_acc}");
        for (idx, &(_, ep)) in p_dist.iter().enumerate() {
            let emp = counts[idx] as f64 / n as f64;
            assert!((emp - ep as f64).abs() < 0.005, "idx={idx} emp={emp} expected={ep}");
        }
    }

    #[test]
    fn gumbel_max_coupling_is_unbiased_and_serial_exact() {
        let p_dist = vec![(10, 0.50f32), (20, 0.30f32), (30, 0.15f32), (40, 0.05f32)];
        let q_dist = vec![(10, 0.45f32), (20, 0.35f32), (30, 0.12f32), (40, 0.08f32)];
        let n = 200_000usize;
        let mut counts = [0usize; 4];
        let mut acc_n = 0usize;
        for i in 0..n {
            let s = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0x243f6a8885a308d3;
            let d = sample_from_dist(&q_dist, s);
            let serial = sample_from_dist(&p_dist, s);
            let (ok, out) = verify_coupled_gumbel_token(&p_dist, d, s);
            assert_eq!(out, serial);
            if ok {
                acc_n += 1;
            }
            match out {
                10 => counts[0] += 1,
                20 => counts[1] += 1,
                30 => counts[2] += 1,
                40 => counts[3] += 1,
                _ => panic!("unexpected token {out}"),
            }
        }
        let emp_acc = acc_n as f64 / n as f64;
        assert!(emp_acc > 0.85, "coupled gumbel acc too low: {emp_acc}");
        for (idx, &(_, ep)) in p_dist.iter().enumerate() {
            let emp = counts[idx] as f64 / n as f64;
            assert!((emp - ep as f64).abs() < 0.005, "idx={idx} emp={emp} expected={ep}");
        }
    }
}
