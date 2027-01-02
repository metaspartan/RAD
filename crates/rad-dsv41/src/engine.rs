use anyhow::Result;
use core::ffi::c_void;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaAuxStream, CudaBuf, CudaCapturedGraph, CudaFail, CudaPinnedBuf, CudaStream};
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;
use crate::config::DeepseekV41Config;
use crate::cuda_ops;
use crate::engram::{EngramHost, EngramLayerWeights, EngramPrefetch};
use crate::mtp::{build_digit_codec, build_digit_codec_from_tokenizer, build_tok_case_variants, build_tok_succ, init_sp_ctx, ngram_draft_cfg, ngram_draft_suffix, prediction_draft_cfg, sam_probe_with_dv_mlen, sam_soft_prior_lookup, DigitCodec, DsparkMtp, RadMarkovB1State, RadSamSpTable, SkeletonSam};
use crate::safetensors::SafetensorsIndex;
use crate::vision::Dsv41Vision;
use crate::weights::{load_raw_buf_replicated, CompressorWeights, EmbedWeights, Exl3Linear, IndexerWeights, LayerWeights};

extern "C" {
    pub(crate) fn cudaEventQuery(ev: rad_cuda::CudaEvent) -> rad_cuda::CudaError;
    fn cudaMemcpy2DAsync(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
        stream: CudaStream,
    ) -> rad_cuda::CudaError;
}

pub struct PollEvent(pub rad_cuda::CudaEvent);
unsafe impl Send for PollEvent {}
unsafe impl Sync for PollEvent {}

impl PollEvent {
    pub fn new() -> Self {
        let mut ev = std::ptr::null_mut();
        let rc = unsafe { rad_cuda::cudaEventCreateWithFlags(&mut ev, rad_cuda::CUDA_EVENT_DISABLE_TIMING) };
        if rc == rad_cuda::CUDA_SUCCESS {
            Self(ev)
        } else {
            Self(std::ptr::null_mut())
        }
    }
}

impl Drop for PollEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = rad_cuda::cudaEventDestroy(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

fn pf_i8_comm_enabled() -> bool {
    static PF_I8_COMM: OnceLock<bool> = OnceLock::new();
    *PF_I8_COMM.get_or_init(|| {
        std::env::var("RAD_PF_I8_COMM")
            .map(|v| v != "0" && v.to_lowercase() != "false")
            .unwrap_or(true)
    })
}

pub(crate) fn hoist_rope_cs_enabled() -> bool {
    static HOIST_ROPE_CS: OnceLock<bool> = OnceLock::new();
    *HOIST_ROPE_CS.get_or_init(|| {
        std::env::var("RAD_HOIST_ROPE_CS")
            .map(|v| v != "0" && v.to_lowercase() != "false")
            .unwrap_or(true)
    })
}

fn mqa_fused_q_rope_enabled() -> bool {
    static MQA_FUSED_Q_ROPE: OnceLock<bool> = OnceLock::new();
    *MQA_FUSED_Q_ROPE.get_or_init(|| {
        std::env::var("RAD_MQA_FUSED_Q_ROPE")
            .map(|v| v != "0" && v.to_lowercase() != "false")
            .unwrap_or(true)
    })
}

fn dec_tail_rs_enabled() -> bool {
    static DEC_TAIL_RS: OnceLock<bool> = OnceLock::new();
    *DEC_TAIL_RS.get_or_init(|| {
        std::env::var("RAD_DEC_TAIL_RS")
            .map(|v| v != "0" && v.to_lowercase() != "false")
            .unwrap_or(true)
    })
}

pub const MAX_BATCH: usize = 16384;
pub const MAX_RS_LOCAL: usize = 8192;
pub const MAX_DEC_PREFILL: usize = 4096;
pub const MAX_DECODE_BATCH: usize = 256;
pub const SW_SLOT_RING: usize = 4352;
pub const SW_DEC_SLOT_RING: usize = 4352;
pub const COMP_RAW_RING: usize = 256;
pub const ENC_SCRATCH_RING: usize = 16640;
pub const MAX_KV_SLOTS: usize = 8;
#[allow(dead_code)]
pub const SW_TOTAL_RING: usize = SW_SLOT_RING * MAX_KV_SLOTS;
pub const SW_DEC_TOTAL_RING: usize = SW_DEC_SLOT_RING * MAX_KV_SLOTS;
pub const COMP_RAW_TOTAL_RING: usize = COMP_RAW_RING * MAX_KV_SLOTS;

pub const TUNE_N: usize = 20;

struct TuneAtomics {
    vals: [AtomicI32; TUNE_N],
    gen: AtomicU64,
}

fn env_bool_i32(name: &str, default_val: bool) -> i32 {
    let b = std::env::var(name)
        .map(|v| v != "0" && v.to_lowercase() != "false")
        .unwrap_or(default_val);
    if b { 1 } else { 0 }
}

fn env_i32(name: &str, default_val: i32) -> i32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(default_val)
}

fn env_f32_x100(name: &str, default_x100: i32) -> i32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .map(|f| (f * 100.0f32).round() as i32)
        .unwrap_or(default_x100)
}

fn tune_state() -> &'static TuneAtomics {
    static STATE: OnceLock<TuneAtomics> = OnceLock::new();
    STATE.get_or_init(|| TuneAtomics {
        vals: [
            AtomicI32::new(env_bool_i32("RAD_TRACE_SPEC", false)),
            AtomicI32::new(env_i32("RAD_DSPARK_I2_SHORTLIST", 3)),
            AtomicI32::new(env_bool_i32("RAD_DSPARK_CONF_NORMED", false)),
            AtomicI32::new(env_bool_i32("RAD_DSPARK_TAP_POST", false)),
            AtomicI32::new(env_i32("RAD_DSPARK_POS_SHIFT", 0)),
            AtomicI32::new(env_bool_i32("RAD_DSPARK_QNORM", false)),
            AtomicI32::new(env_bool_i32("RAD_DRAFT_HEAD_EXACT", false)),
            AtomicI32::new(env_f32_x100("RAD_DSPARK_MIN_P1", 24)),
            AtomicI32::new(env_f32_x100("RAD_DSPARK_MIN_P2", 24)),
            AtomicI32::new(env_bool_i32("RAD_SPEC_NO_TRUNC", false)),
            AtomicI32::new(env_bool_i32("RAD_USE_CERT_HEAD", true)),
            AtomicI32::new(env_bool_i32("RAD_USE_YTREE", true)),
            AtomicI32::new(if std::env::var("RAD_NO_MULTI_KNAPSACK").map(|v| v == "1").unwrap_or(false) { 0 } else { 1 }),
            AtomicI32::new(env_bool_i32("RAD_FORCE_DENSE_MXFP8", false)),
            AtomicI32::new(env_i32("RAD_MTP_MXFP8", 0).clamp(0, 3)),
            AtomicI32::new(env_i32("RAD_MAX_DSPARK_BLK", 5).clamp(1, 5)),
            AtomicI32::new(env_i32("RAD_MULTI_MTP_K", 0)),
            AtomicI32::new(0),
            AtomicI32::new(env_i32("RAD_SEQ_SHARED", 0).clamp(0, 2)),
            AtomicI32::new(env_bool_i32("RAD_DRAFT_I2_RESCORE", false)),
        ],
        gen: AtomicU64::new(0),
    })
}

pub fn tune_gen() -> u64 {
    tune_state().gen.load(Ordering::Acquire)
}

pub fn tune_snapshot() -> [i32; TUNE_N] {
    let st = tune_state();
    let mut out = [0i32; TUNE_N];
    for i in 0..TUNE_N {
        out[i] = st.vals[i].load(Ordering::Relaxed);
    }
    out
}

pub fn tune_apply_slice(vals: &[i32]) {
    let st = tune_state();
    let n = vals.len().min(TUNE_N);
    for i in 0..n {
        st.vals[i].store(vals[i], Ordering::Relaxed);
    }
}

pub fn tune_json() -> serde_json::Value {
    let v = tune_snapshot();
    serde_json::json!({
        "trace_spec": v[0] != 0,
        "shortlist_mode": v[1],
        "conf_normed": v[2] != 0,
        "tap_post": v[3] != 0,
        "pos_shift": v[4],
        "qnorm": v[5] != 0,
        "draft_exact_head": v[6] != 0,
        "min_p1": (v[7] as f32) * 0.01f32,
        "min_p2": (v[8] as f32) * 0.01f32,
        "spec_no_trunc": v[9] != 0,
        "use_cert_head": v[10] != 0,
        "use_ytree": v[11] != 0,
        "use_multi_knapsack": v[12] != 0,
        "dense_mxfp8": v[13] != 0,
        "mtp_mxfp8": v[14],
        "max_dspark_blk": v[15],
        "multi_k_ver": v[16],
        "seq_shared": v[18],
        "draft_i2_rescore": v[19] != 0,
        "gen": tune_gen()
    })
}

pub fn tune_update_json(body: &serde_json::Value) -> serde_json::Value {
    let st = tune_state();
    let set_b = |idx: usize, key: &str| {
        if let Some(val) = body.get(key) {
            let b = val.as_bool().or_else(|| val.as_i64().map(|n| n != 0));
            if let Some(bv) = b {
                st.vals[idx].store(if bv { 1 } else { 0 }, Ordering::Relaxed);
            }
        }
    };
    let set_i = |idx: usize, key: &str, lo: i32, hi: i32| {
        if let Some(n) = body.get(key).and_then(|v| v.as_i64()) {
            st.vals[idx].store((n as i32).clamp(lo, hi), Ordering::Relaxed);
        }
    };
    let set_f100 = |idx: usize, key: &str, lo: i32, hi: i32| {
        if let Some(f) = body.get(key).and_then(|v| v.as_f64()) {
            st.vals[idx].store(((f * 100.0).round() as i32).clamp(lo, hi), Ordering::Relaxed);
        }
    };
    set_b(0, "trace_spec");
    set_i(1, "shortlist_mode", 0, 3);
    set_b(2, "conf_normed");
    set_b(3, "tap_post");
    set_i(4, "pos_shift", -4, 4);
    set_b(5, "qnorm");
    set_b(6, "draft_exact_head");
    set_f100(7, "min_p1", 0, 100);
    set_f100(8, "min_p2", 0, 100);
    set_b(9, "spec_no_trunc");
    set_b(10, "use_cert_head");
    set_b(11, "use_ytree");
    set_b(12, "use_multi_knapsack");
    set_b(13, "dense_mxfp8");
    if let Some(val) = body.get("mtp_mxfp8") {
        let mode = if let Some(b) = val.as_bool() {
            if b { 3 } else { 0 }
        } else if let Some(n) = val.as_i64() {
            (n as i32).clamp(0, 3)
        } else {
            st.vals[14].load(Ordering::Relaxed)
        };
        st.vals[14].store(mode, Ordering::Relaxed);
    }
    set_i(15, "max_dspark_blk", 1, 5);
    set_i(16, "multi_k_ver", 0, 12);
    set_b(17, "reset_ema");
    if let Some(val) = body.get("seq_shared") {
        let mode = if let Some(b) = val.as_bool() {
            if b { 1 } else { 0 }
        } else if let Some(n) = val.as_i64() {
            (n as i32).clamp(0, 2)
        } else {
            st.vals[18].load(Ordering::Relaxed)
        };
        st.vals[18].store(mode, Ordering::Relaxed);
    }
    set_b(19, "draft_i2_rescore");
    st.gen.fetch_add(1, Ordering::Release);
    tune_json()
}

pub(crate) fn tune_trace_spec() -> bool {
    tune_state().vals[0].load(Ordering::Relaxed) != 0
}

pub(crate) fn tune_shortlist_mode() -> i32 {
    tune_state().vals[1].load(Ordering::Relaxed)
}

pub(crate) fn tune_conf_normed() -> bool {
    tune_state().vals[2].load(Ordering::Relaxed) != 0
}

pub(crate) fn tune_tap_post() -> bool {
    tune_state().vals[3].load(Ordering::Relaxed) != 0
}

pub(crate) fn dspark_pos_shift() -> i32 {
    tune_state().vals[4].load(Ordering::Relaxed)
}

pub(crate) fn dspark_qnorm_enabled() -> bool {
    tune_state().vals[5].load(Ordering::Relaxed) != 0
}

pub(crate) fn tune_draft_exact_head() -> bool {
    tune_state().vals[6].load(Ordering::Relaxed) != 0
}

pub(crate) fn tune_min_p1() -> f32 {
    (tune_state().vals[7].load(Ordering::Relaxed) as f32) * 0.01f32
}

pub(crate) fn tune_min_p2() -> f32 {
    (tune_state().vals[8].load(Ordering::Relaxed) as f32) * 0.01f32
}

pub(crate) fn tune_spec_no_trunc() -> bool {
    tune_state().vals[9].load(Ordering::Relaxed) != 0
}

pub(crate) fn tune_use_cert_head() -> bool {
    tune_state().vals[10].load(Ordering::Relaxed) != 0
}

pub(crate) fn tune_use_ytree() -> bool {
    tune_state().vals[11].load(Ordering::Relaxed) != 0
}

pub(crate) fn tune_use_multi_knapsack() -> bool {
    tune_state().vals[12].load(Ordering::Relaxed) != 0
}

pub(crate) fn tune_dense_mxfp8() -> bool {
    tune_state().vals[13].load(Ordering::Relaxed) != 0
}

pub(crate) fn tune_mtp_mxfp8() -> i32 {
    tune_state().vals[14].load(Ordering::Relaxed)
}

pub(crate) fn tune_max_dspark_blk() -> usize {
    tune_state().vals[15].load(Ordering::Relaxed).clamp(1, 5) as usize
}

pub(crate) fn tune_multi_k_ver() -> Option<usize> {
    let v = tune_state().vals[16].load(Ordering::Relaxed);
    if v >= 2 { Some(v as usize) } else { None }
}

pub(crate) fn tune_seq_shared_mode() -> i32 {
    tune_state().vals[18].load(Ordering::Relaxed)
}

pub(crate) fn tune_draft_i2_rescore() -> bool {
    tune_state().vals[19].load(Ordering::Relaxed) != 0
}

fn env_pf_chunk() -> usize {
    static PF_CHUNK: OnceLock<usize> = OnceLock::new();
    *PF_CHUNK.get_or_init(|| {
        std::env::var("RAD_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(16384)
            .clamp(1, MAX_BATCH)
    })
}

fn env_no_fused_fp8_woa() -> bool {
    static NO_WOA: OnceLock<bool> = OnceLock::new();
    *NO_WOA.get_or_init(|| {
        std::env::var("RAD_NO_FUSED_FP8_WOA")
            .map(|v| v != "0" && v.to_lowercase() != "false")
            .unwrap_or(false)
    })
}

#[inline]
pub(crate) fn use_i4_for(w: &Exl3Linear) -> bool {
    let m = tune_mtp_mxfp8();
    let want_mxfp8 = if w.is_mtp_main {
        m == 1 || m == 2
    } else if w.is_mtp {
        m == 2 || (m == 3 && w.mxfp8_n8k64)
    } else {
        tune_dense_mxfp8()
    };
    let has_mxfp8 = w.trellis.len >= w.n * w.k && w.suh.len > 0;
    (!want_mxfp8 || !has_mxfp8) && w.i4_w.is_some() && w.i4_s.is_some() && w.i4_r.is_some()
}

#[inline]
pub(crate) fn tap_slot_before_layer(l: usize, ids: &[usize]) -> Option<usize> {
    if tune_tap_post() {
        if l > 0 { ids.iter().position(|&id| id + 1 == l) } else { None }
    } else {
        ids.iter().position(|&id| id == l)
    }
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

pub struct DboEvent(pub *mut c_void);

unsafe impl Send for DboEvent {}

impl Drop for DboEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                cuda_ops::rad_cuda_event_destroy(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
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
    pub head_i2: Option<(CudaBuf, CudaBuf, CudaBuf, CudaBuf)>,
    pub head_q4q2: Option<(CudaBuf, CudaBuf, CudaBuf, CudaBuf, CudaBuf)>,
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
    pub inflight_engram: Option<EngramPrefetch>,
    pub r0_engram_plan: Option<(Vec<i32>, usize, Vec<(usize, usize)>, usize)>,
    pub r1_engram_plan: Option<(Vec<i32>, Vec<(usize, usize)>, usize)>,
    #[allow(dead_code)]
    pub d_engram_raw: Vec<CudaBuf>,
    pub h_engram_stage: Vec<CudaPinnedBuf>,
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
    pub comm_stream: CudaAuxStream,
    pub dbo_ev_a_ready: DboEvent,
    pub dbo_ev_b_ready: DboEvent,
    pub dbo_ev_a_done: DboEvent,
    pub dbo_ev_b_done: DboEvent,
    pub d_xrot_aux: CudaBuf,
    pub d_z_aux: CudaBuf,
    pub d_kv_aux: CudaBuf,
    pub d_q_lora: CudaBuf,
    pub d_q_normed: CudaBuf,
    pub d_attn_moe_pool: CudaBuf,
    pub attn_out_off: usize,
    pub engram_kv_off: usize,
    pub d_kv: CudaBuf,
    pub d_kv_normed: CudaBuf,
    pub d_enc_k_tmp: CudaBuf,
    pub d_comp_raw_kv_tmp: CudaBuf,
    pub d_comp_raw_gate_tmp: CudaBuf,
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
    pub tree_attn_graphs: HashMap<(usize, usize, bool, usize, usize, bool), CudaCapturedGraph>,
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
    pub head_mtp_graphs: HashMap<(usize, usize, usize, bool), CudaCapturedGraph>,
    pub head_topk_graphs: HashMap<(usize, usize, usize), CudaCapturedGraph>,
    pub head_multi_graphs: HashMap<(usize, usize, bool), CudaCapturedGraph>,
    pub head_multi_topk_graphs: HashMap<(usize, usize), CudaCapturedGraph>,
    pub tree_head_graphs: HashMap<(usize, usize, usize, bool), CudaCapturedGraph>,
    pub mega_layer_graphs: HashMap<(usize, usize, u64, usize, usize, bool), Vec<CudaCapturedGraph>>,
    pub mega_tree_graphs: HashMap<(u64, usize, usize, usize, bool), Vec<CudaCapturedGraph>>,
    pub mega_multi_graphs: HashMap<(usize, usize, usize), Vec<CudaCapturedGraph>>,
    pub mtp_mega_graphs: HashMap<(u8, usize, bool), CudaCapturedGraph>,
    pub mtp_prefix_mega_graphs: HashMap<(usize, usize, u8, usize, bool, bool), CudaCapturedGraph>,
    pub mtp_multi_mega_graphs: HashMap<(usize, usize, usize, bool, bool), CudaCapturedGraph>,
    pub mtp_head_graph: Option<CudaCapturedGraph>,
    pub(crate) poll_event: PollEvent,
    pub engram_host_rank: usize,
    pub last_draft_len: usize,
    pub last_acc: usize,
    pub sam_dv_cap: usize,
    pub sam_hit_streak: usize,
    pub sam_miss_cooldown: u8,
    pub last_draft_had_sam_dv: bool,
    pub dspark_blocks: usize,
    pub conf_bias: f32,
    pub global_conf_bias: f32,
    pub conf_bias_pg: f32,
    pub conf_bias_b2: f32,
    pub platt_a0: f32,
    pub platt_b0: f32,
    pub platt_a1: f32,
    pub platt_b1: f32,
    pub platt_apg: f32,
    pub platt_bpg: f32,
    pub platt_ab2: f32,
    pub platt_bb2: f32,
    pub global_platt_a0: f32,
    pub global_platt_b0: f32,
    pub global_platt_a1: f32,
    pub global_platt_b1: f32,
    pub global_platt_apg: f32,
    pub global_platt_bpg: f32,
    pub global_platt_ab2: f32,
    pub global_platt_bb2: f32,
    pub platt_obs: u32,
    pub platt_steps: u32,
    pub ver_base_ms: f32,
    pub ver_slope_ms: f32,
    pub batch_base_ms: f32,
    pub batch_exp_ms: f32,
    pub batch_lin_ms: f32,
    pub batch_scale: f32,
    pub batch_obs: u32,
    pub batch_scale_by_dsa: [f32; 3],
    pub batch_dsa_intercept: [f32; 3],
    pub batch_obs_by_dsa: [u32; 3],
    pub last_multi_dsa_mode: usize,
    pub draft_blk_ms_ema: f32,
    pub draft_b1_ms_ema: f32,
    pub draft_b2_ms_ema: f32,
    pub multi_draft_b2_ms_ema: f32,
    pub digit_codec: std::sync::Arc<DigitCodec>,
    pub slot_sams: Vec<SkeletonSam>,
    pub(crate) sam_sp_slots: Vec<SamSpSlotState>,
    pub(crate) sam_sp_gpu_slot: [Option<(usize, u64)>; MAX_KV_SLOTS],
    pub(crate) slot_spec: Vec<SlotSpecState>,
    pub(crate) active_spec_slot: usize,
    pub(crate) scoring_exact_mode: bool,
    pub ema_pos_acc: [f32; 16],
    pub ema_pos_obs: u32,
    pub last_draft_logits: Vec<f32>,
    pub last_draft_logits_pg: Vec<f32>,
    pub last_draft_pg_offset: usize,
    pub last_draft_logits_b2: Vec<f32>,
    pub last_draft_b2_offset: usize,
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

pub(crate) const NEUTRAL_EMA_POS_ACC: [f32; 16] = [
    0.65, 0.58, 0.52, 0.48, 0.45, 0.42, 0.40, 0.38,
    0.36, 0.35, 0.34, 0.33, 0.32, 0.31, 0.30, 0.30,
];

#[derive(Clone, Debug)]
pub struct SlotSpecState {
    pub conf_bias: f32,
    pub conf_bias_pg: f32,
    pub conf_bias_b2: f32,
    pub platt_a0: f32,
    pub platt_b0: f32,
    pub platt_a1: f32,
    pub platt_b1: f32,
    pub platt_apg: f32,
    pub platt_bpg: f32,
    pub platt_ab2: f32,
    pub platt_bb2: f32,
    pub platt_obs: u32,
    pub platt_steps: u32,
    pub last_acc: usize,
    pub dspark_blocks: usize,
    pub sam_dv_cap: usize,
    pub sam_hit_streak: usize,
    pub sam_miss_cooldown: u8,
    pub ema_pos_acc: [f32; 16],
    pub ema_pos_obs: u32,
}

impl Default for SlotSpecState {
    fn default() -> Self {
        Self {
            conf_bias: 0.55f32,
            conf_bias_pg: 1.65f32,
            conf_bias_b2: 0.45f32,
            platt_a0: 1.0f32,
            platt_b0: 0.55f32,
            platt_a1: 1.0f32,
            platt_b1: 0.55f32,
            platt_apg: 1.0f32,
            platt_bpg: 1.65f32,
            platt_ab2: 1.0f32,
            platt_bb2: 0.45f32,
            platt_obs: 0,
            platt_steps: 0,
            last_acc: 0,
            dspark_blocks: 1,
            sam_dv_cap: 16,
            sam_hit_streak: 0,
            sam_miss_cooldown: 0,
            ema_pos_acc: NEUTRAL_EMA_POS_ACC,
            ema_pos_obs: 0,
        }
    }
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

pub(crate) fn sample_from_candidates(
    cands: &[(f32, i32)],
    recent_ids: &[u32],
    ban_tok: Option<i32>,
    params: &SamplingParams,
    step_seed: u64,
) -> i32 {
    let dist = build_sampling_dist(cands, recent_ids, ban_tok, params);
    sample_from_dist(&dist, step_seed)
}

fn sam_sp_hash_gram(order: i32, t0: i32, t1: i32, t2: i32, t3: i32) -> u64 {
    let mut h: u64 = 14695981039346656037u64 ^ ((order as u64).wrapping_mul(0x9E3779B97F4A7C15u64));
    if order >= 4 {
        h ^= (t0 as u32) as u64;
        h = h.wrapping_mul(1099511628211u64);
    }
    if order >= 3 {
        h ^= (t1 as u32) as u64;
        h = h.wrapping_mul(1099511628211u64);
    }
    h ^= (t2 as u32) as u64;
    h = h.wrapping_mul(1099511628211u64);
    h ^= (t3 as u32) as u64;
    h = h.wrapping_mul(1099511628211u64);
    if h == 0 { 1 } else { h }
}

fn sam_sp_insert_gram(
    out: &mut RadSamSpTable,
    cnt: &mut [u8; 4096],
    order: i32,
    a: i32,
    b: i32,
    c: i32,
    d: i32,
    nxt: i32,
) -> usize {
    let k = sam_sp_hash_gram(order, a, b, c, d);
    let base = (k & 4095u64) as usize;
    let mut slot = base;
    for p in 0..4usize {
        let idx = (base + p) & 4095;
        if out.keys[idx] == 0u64 || out.keys[idx] == k {
            slot = idx;
            break;
        }
    }
    if out.keys[slot] == k {
        if out.toks[slot] == nxt {
            if cnt[slot] < 250 {
                cnt[slot] += 1;
            }
        } else if cnt[slot] > 1 {
            cnt[slot] -= 1;
        } else {
            out.toks[slot] = nxt;
            cnt[slot] = 0;
        }
    } else {
        out.keys[slot] = k;
        out.toks[slot] = nxt;
        cnt[slot] = 1;
    }
    let cv = cnt[slot];
    out.boosts[slot] = if order == 4 {
        if cv >= 2 { 2.4f32 } else if cv == 1 { 1.7f32 } else { 0.0f32 }
    } else if order == 3 {
        if cv >= 2 { 1.8f32 } else if cv == 1 { 1.2f32 } else { 0.0f32 }
    } else if cv >= 4 {
        1.35f32
    } else if cv >= 2 {
        0.95f32
    } else {
        0.0f32
    };
    slot
}

pub(crate) struct SamSpSlotState {
    pub tbl: RadSamSpTable,
    pub cnt: [u8; 4096],
    pub win: Vec<i32>,
    pub synced_len: usize,
    pub valid: bool,
    pub since_rebuild: usize,
    pub gen: u64,
    pub full_dirty: bool,
    pub dirty_slots: Vec<u16>,
}

impl SamSpSlotState {
    pub fn new() -> Self {
        Self {
            tbl: RadSamSpTable {
                keys: [0u64; 4096],
                toks: [0i32; 4096],
                boosts: [0.0f32; 4096],
                scale: 0.0f32,
                pad: 0i32,
            },
            cnt: [0u8; 4096],
            win: Vec::new(),
            synced_len: 0,
            valid: false,
            since_rebuild: 0,
            gen: 1,
            full_dirty: true,
            dirty_slots: Vec::with_capacity(128),
        }
    }

    pub fn reset(&mut self) {
        self.tbl.keys.fill(0u64);
        self.tbl.toks.fill(0i32);
        self.tbl.boosts.fill(0.0f32);
        self.tbl.scale = 0.0f32;
        self.tbl.pad = 0i32;
        self.cnt.fill(0u8);
        self.win.clear();
        self.synced_len = 0;
        self.valid = false;
        self.since_rebuild = 0;
        self.gen = self.gen.wrapping_add(1);
        self.full_dirty = true;
        self.dirty_slots.clear();
    }

    fn rebuild_tbl_from_win(&mut self) {
        self.tbl.keys.fill(0u64);
        self.tbl.toks.fill(0i32);
        self.tbl.boosts.fill(0.0f32);
        self.tbl.pad = 0i32;
        self.cnt.fill(0u8);
        let n = self.win.len();
        if n < 8 {
            self.tbl.scale = 0.0f32;
            return;
        }
        self.tbl.scale = 1.0f32;
        let start_i = n.saturating_sub(768).max(1);
        for i in start_i..(n - 1) {
            let nxt = self.win[i + 1];
            let t3 = self.win[i];
            let t2 = self.win[i - 1];
            sam_sp_insert_gram(&mut self.tbl, &mut self.cnt, 2, 0, 0, t2, t3, nxt);
            if i >= 2 {
                sam_sp_insert_gram(&mut self.tbl, &mut self.cnt, 3, 0, self.win[i - 2], t2, t3, nxt);
            }
            if i >= 3 {
                sam_sp_insert_gram(&mut self.tbl, &mut self.cnt, 4, self.win[i - 3], self.win[i - 2], t2, t3, nxt);
            }
        }
    }

    pub fn rebuild_from_slice(&mut self, tail: &[i32], total_len: usize) {
        let keep = tail.len().min(771);
        self.win.clear();
        self.win.extend_from_slice(&tail[tail.len() - keep..]);
        self.rebuild_tbl_from_win();
        self.synced_len = total_len;
        self.valid = true;
        self.since_rebuild = 0;
        self.gen = self.gen.wrapping_add(1);
        self.full_dirty = true;
        self.dirty_slots.clear();
    }

    pub fn can_apply_delta(&self, history: &[i32], total_len: usize, max_delta: usize) -> Option<usize> {
        if !self.valid || total_len < self.synced_len {
            return None;
        }
        let delta = total_len - self.synced_len;
        if delta > max_delta || delta > history.len() {
            return None;
        }
        let end = history.len() - delta;
        let cmp = self.win.len().min(end).min(32);
        if self.synced_len > 0 && cmp == 0 {
            return None;
        }
        if &self.win[self.win.len() - cmp..] != &history[end - cmp..end] {
            return None;
        }
        Some(delta)
    }

    pub fn apply_delta(&mut self, added: &[i32], new_total_len: usize) {
        self.dirty_slots.clear();
        self.full_dirty = false;
        let old_n = self.win.len();
        self.win.extend_from_slice(added);
        let new_n = self.win.len();
        self.synced_len = new_total_len;
        self.valid = true;
        if added.is_empty() {
            return;
        }
        if old_n < 8 {
            if new_n >= 8 {
                if self.win.len() > 771 {
                    let drop_n = self.win.len() - 771;
                    self.win.drain(..drop_n);
                }
                self.rebuild_tbl_from_win();
                self.since_rebuild = 0;
                self.full_dirty = true;
            } else {
                self.tbl.scale = 0.0f32;
            }
            self.gen = self.gen.wrapping_add(1);
            return;
        }
        self.tbl.scale = 1.0f32;
        let start_i = old_n.saturating_sub(1).max(1);
        for i in start_i..(new_n - 1) {
            let nxt = self.win[i + 1];
            let t3 = self.win[i];
            let t2 = self.win[i - 1];
            let s2 = sam_sp_insert_gram(&mut self.tbl, &mut self.cnt, 2, 0, 0, t2, t3, nxt);
            self.dirty_slots.push(s2 as u16);
            if i >= 2 {
                let s3 = sam_sp_insert_gram(&mut self.tbl, &mut self.cnt, 3, 0, self.win[i - 2], t2, t3, nxt);
                self.dirty_slots.push(s3 as u16);
            }
            if i >= 3 {
                let s4 = sam_sp_insert_gram(&mut self.tbl, &mut self.cnt, 4, self.win[i - 3], self.win[i - 2], t2, t3, nxt);
                self.dirty_slots.push(s4 as u16);
            }
        }
        self.since_rebuild += added.len();
        if self.win.len() > 771 && self.since_rebuild >= 256 {
            let drop_n = self.win.len() - 771;
            self.win.drain(..drop_n);
            self.rebuild_tbl_from_win();
            self.since_rebuild = 0;
            self.full_dirty = true;
            self.dirty_slots.clear();
        }
        self.gen = self.gen.wrapping_add(1);
    }

    pub fn copy_to_slice(&self, dst: &mut [u8]) {
        let sz = std::mem::size_of::<RadSamSpTable>();
        let src = unsafe { std::slice::from_raw_parts(&self.tbl as *const RadSamSpTable as *const u8, sz) };
        dst[..sz].copy_from_slice(src);
    }

    pub fn copy_delta_to_table(&self, dst: &mut RadSamSpTable) {
        for &idx in &self.dirty_slots {
            let i = idx as usize;
            dst.keys[i] = self.tbl.keys[i];
            dst.toks[i] = self.tbl.toks[i];
            dst.boosts[i] = self.tbl.boosts[i];
        }
        dst.scale = self.tbl.scale;
        dst.pad = self.tbl.pad;
    }
}

pub(crate) struct RsReshardPlan {
    pub k0: usize,
    pub k0_src: usize,
    pub s0: usize,
    pub s0_src: usize,
    pub s1: usize,
    pub s1_src: usize,
    pub k1: usize,
    pub k1_src: usize,
}

pub(crate) fn compute_rs_reshard_plan(old_m_loc: usize, win_start: usize, new_m: usize) -> RsReshardPlan {
    let new_m_loc = new_m / 2;
    let mid = win_start + new_m_loc;
    let end = win_start + new_m;
    let k0_a = win_start.min(old_m_loc);
    let k0_b = mid.min(old_m_loc);
    let s0_a = mid.min(old_m_loc);
    let s0_b = end.min(old_m_loc);
    let s1_a = win_start.max(old_m_loc);
    let s1_b = mid.max(old_m_loc);
    let k1_a = mid.max(old_m_loc);
    let k1_b = end.max(old_m_loc);
    RsReshardPlan {
        k0: k0_b - k0_a,
        k0_src: k0_a,
        s0: s0_b - s0_a,
        s0_src: s0_a,
        s1: s1_b - s1_a,
        s1_src: s1_a - old_m_loc,
        k1: k1_b - k1_a,
        k1_src: k1_a - old_m_loc,
    }
}

pub(crate) fn compute_rs_allgather_plan(old_m_loc: usize, win_start: usize, new_m: usize) -> (usize, usize, usize, usize) {
    let end = win_start + new_m;
    let r0_a = win_start.min(old_m_loc);
    let r0_b = end.min(old_m_loc);
    let r1_a = win_start.max(old_m_loc);
    let r1_b = end.max(old_m_loc);
    (r0_b - r0_a, r0_a, r1_b - r1_a, r1_a - old_m_loc)
}

pub(crate) fn compute_dsa_split_h0(start_pos: i32, mi: i32) -> i32 {
    if mi < 512 {
        return ((mi / 2) & !31).max(1);
    }
    let s = start_pos.max(0) as f64;
    let m_f = mi as f64;
    let h_quad = -s + (s * s + 0.5f64 * m_f * (2.0f64 * s + m_f)).sqrt();
    let h_f = 0.70f64 * h_quad + 0.30f64 * (0.5f64 * m_f);
    let h_round = ((h_f / 64.0f64).round() as i32) * 64;
    h_round.clamp(256, mi - 256)
}

pub(crate) fn prefill_chunk_plan(n: usize, enc_chunk_sz: usize, dec_chunk_sz: usize) -> Vec<(usize, usize, u8)> {
    let dec_tail = 2560usize;
    let mut out = Vec::new();
    if n <= dec_tail + 256 {
        let mut ci = 0usize;
        while ci < n {
            let ce = (ci + dec_chunk_sz).min(n);
            out.push((ci, ce - ci, 0u8));
            ci = ce;
        }
        return out;
    }
    let enc_step = if enc_chunk_sz >= 1024 {
        enc_chunk_sz & !63
    } else {
        enc_chunk_sz.max(256)
    };
    if enc_step >= dec_tail + 1024 {
        let mut ci = 0usize;
        let mut rem = n;
        while rem > enc_step {
            let take = if rem >= enc_step + dec_tail {
                enc_step
            } else {
                ((rem - dec_tail) & !63).max(1024)
            };
            out.push((ci, take, 1u8));
            ci += take;
            rem -= take;
        }
        out.push((ci, rem, 2u8));
        return out;
    }
    let enc_end = n - dec_tail;
    let mut ci = 0usize;
    while ci < enc_end {
        let rem = enc_end - ci;
        if rem >= enc_step + 1024 {
            out.push((ci, enc_step, 1u8));
            ci += enc_step;
        } else if rem > enc_step {
            let first = if enc_step >= 2048 {
                let half = ((rem / 2) & !63).max(1024).min(enc_step);
                if rem - half >= 1024 {
                    half
                } else {
                    ((rem - 256).min(enc_step) & !63).max(256)
                }
            } else if enc_step >= 1024 {
                ((rem - 256).min(enc_step) & !63).max(256)
            } else {
                (rem - 256).min(enc_step).max(256)
            };
            out.push((ci, first, 1u8));
            ci += first;
        } else if (rem & 63) != 0 && rem >= 1280 {
            let aligned = (rem - 256) & !63;
            out.push((ci, aligned, 1u8));
            ci += aligned;
            out.push((ci, rem - aligned, 1u8));
            ci = enc_end;
        } else {
            out.push((ci, rem, 1u8));
            ci = enc_end;
        }
    }
    out.push((enc_end, dec_tail, 2u8));
    out
}

pub(crate) fn ring_copy_spans(
    src_ring: usize,
    dst_ring: usize,
    pos_beg: usize,
    n_rows: usize,
) -> Vec<(usize, usize, usize)> {
    let mut spans = Vec::with_capacity(3);
    let mut done = 0usize;
    while done < n_rows {
        let p = pos_beg + done;
        let s_off = p % src_ring;
        let d_off = p % dst_ring;
        let take = (n_rows - done).min(src_ring - s_off).min(dst_ring - d_off);
        spans.push((s_off, d_off, take));
        done += take;
    }
    spans
}

unsafe fn copy_ring_rows_d2d(
    src_base: *const c_void,
    src_ring: usize,
    dst_base: *mut c_void,
    dst_ring: usize,
    pos_beg: usize,
    n_rows: usize,
    row_bytes: usize,
    stream: CudaStream,
) -> Result<()> {
    if n_rows == 0 {
        return Ok(());
    }
    for (s_off, d_off, take) in ring_copy_spans(src_ring, dst_ring, pos_beg, n_rows) {
        let sp = (src_base as *const u8).add(s_off * row_bytes) as *const c_void;
        let dp = (dst_base as *mut u8).add(d_off * row_bytes) as *mut c_void;
        rad_cuda::copy_d2d_async(dp, sp, take * row_bytes, stream).map_err(CudaFail)?;
    }
    Ok(())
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
                k_cache: CudaBuf::new(Self::layer_sw_ring(l) * MAX_KV_SLOTS * tc.head_dim * 2).map_err(CudaFail)?,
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
                    Some(CudaBuf::new(COMP_RAW_TOTAL_RING * tc.head_dim * 2).map_err(CudaFail)?)
                } else {
                    None
                };
                let raw_gate = if ratio > 1 {
                    Some(CudaBuf::new(COMP_RAW_TOTAL_RING * tc.head_dim * 2).map_err(CudaFail)?)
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
                    Some(CudaBuf::new(comp_cap * 144).map_err(CudaFail)?)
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
                Some(EngramHost::open_with_model_dir(edir, Some(model_dir), tok_opt.as_ref(), tc.vocab_size, cfg.pad_token_id as usize)?)
            } else {
                None
            }
        } else {
            None
        };
        let (tok_succ_v, tok_var_v, tok_pair_var_v, digit_codec_v) = if rank == 0 {
            let tok_path = model_dir.join("tokenizer.json");
            if tok_path.exists() {
                match tokenizers::Tokenizer::from_file(&tok_path) {
                    Ok(t) => {
                        let succ = build_tok_succ(&t, tc.vocab_size);
                        let (vars, pvars) = build_tok_case_variants(&t, tc.vocab_size);
                        let dcodec = build_digit_codec_from_tokenizer(&t, tc.vocab_size);
                        (succ, vars, pvars, dcodec)
                    }
                    Err(_) => (Vec::new(), Vec::new(), std::collections::HashMap::new(), build_digit_codec(&[])),
                }
            } else {
                (Vec::new(), Vec::new(), std::collections::HashMap::new(), build_digit_codec(&[]))
            }
        } else {
            (Vec::new(), Vec::new(), std::collections::HashMap::new(), build_digit_codec(&[]))
        };
        let tok_succ = std::sync::Arc::new(tok_succ_v);
        let tok_variants = std::sync::Arc::new(tok_var_v);
        let tok_pair_variants = std::sync::Arc::new(tok_pair_var_v);
        let digit_codec = std::sync::Arc::new(digit_codec_v);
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
                let err_l2 = CudaBuf::new(head.n * 32).map_err(CudaFail)?;
                let w_l2 = CudaBuf::new(head.n * 32).map_err(CudaFail)?;
                let lb_loc = CudaBuf::new(64 * 4).map_err(CudaFail)?;
                let lb_peer = CudaBuf::new(64 * 4).map_err(CudaFail)?;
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
            .unwrap_or(3);
        let want_i2_sl = sl_mode == 1;
        let want_i2_rescore = std::env::var("RAD_DRAFT_I2_RESCORE")
            .map(|v| v != "0" && v.to_lowercase() != "false")
            .unwrap_or(false);
        let alloc_head_i2 = sl_mode == 3
            || want_i2_rescore
            || std::env::var("RAD_ALLOC_HEAD_I2").map(|v| v == "1").unwrap_or(false);
        let head_i2 = if alloc_head_i2 && head.is_affine() && head.k == 5120 && (head.affine_bits() == 6 || head.affine_bits() == 8) {
            let v_pad = (head.n + 7) & !7;
            let w_i2 = CudaBuf::new(v_pad * (head.k / 64) * 4 * 4).map_err(CudaFail)?;
            let s_i2 = CudaBuf::new(v_pad * (head.k / 64) * 2).map_err(CudaFail)?;
            let xq_buf = CudaBuf::new(64 * head.k).map_err(CudaFail)?;
            let xsc_buf = CudaBuf::new(64 * (head.k / 64) * 4).map_err(CudaFail)?;
            unsafe {
                cuda_ops::rad_cuda_janght_build_dspark_head_i2_g64(
                    head.trellis.ptr,
                    head.suh.ptr,
                    head.svh.ptr,
                    w_i2.ptr,
                    s_i2.ptr,
                    head.n as i32,
                    head.k as i32,
                    head.affine_bits() as i32,
                    std::ptr::null_mut(),
                );
            }
            rad_cuda::sync_device().map_err(CudaFail)?;
            Some((w_i2, s_i2, xq_buf, xsc_buf))
        } else {
            None
        };
        let want_head_q4q2 = std::env::var("RAD_HEAD_Q4Q2")
            .map(|v| v != "0" && v.to_lowercase() != "false")
            .unwrap_or(true);
        let head_q4q2 = if want_head_q4q2
            && head.is_affine()
            && head.k == 5120
            && (head.affine_bits() == 6 || head.affine_bits() == 8)
        {
            let v_pad = (head.n + 7) & !7;
            let col_perm = CudaBuf::new(head.k * 4).map_err(CudaFail)?;
            let w_hi4 = CudaBuf::new(v_pad * 512).map_err(CudaFail)?;
            let s_hi4 = CudaBuf::new(v_pad * 64).map_err(CudaFail)?;
            let w_lo2 = CudaBuf::new(v_pad * 1024).map_err(CudaFail)?;
            let s_lo2 = CudaBuf::new(v_pad * 128).map_err(CudaFail)?;
            unsafe {
                cuda_ops::rad_cuda_janght_build_head_q4q2(
                    head.trellis.ptr,
                    head.suh.ptr,
                    head.svh.ptr,
                    col_perm.ptr,
                    w_hi4.ptr,
                    s_hi4.ptr,
                    w_lo2.ptr,
                    s_lo2.ptr,
                    head.n as i32,
                    head.k as i32,
                    head.affine_bits() as i32,
                    std::ptr::null_mut(),
                );
            }
            rad_cuda::sync_device().map_err(CudaFail)?;
            Some((col_perm, w_hi4, s_hi4, w_lo2, s_lo2))
        } else {
            None
        };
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
        let comm_stream = CudaAuxStream::new().map_err(CudaFail)?;
        let dbo_ev_a_ready = DboEvent(unsafe { cuda_ops::rad_cuda_event_create() });
        let dbo_ev_b_ready = DboEvent(unsafe { cuda_ops::rad_cuda_event_create() });
        let dbo_ev_a_done = DboEvent(unsafe { cuda_ops::rad_cuda_event_create() });
        let dbo_ev_b_done = DboEvent(unsafe { cuda_ops::rad_cuda_event_create() });
        unsafe {
            cuda_ops::rad_cuda_mhc_init_ws();
            cuda_ops::rad_cuda_moe_init_meta();
            cuda_ops::rad_cuda_fp4_moe_init_meta();
            cuda_ops::rad_cuda_exl3_cublas_warmup(std::ptr::null_mut());
            cuda_ops::rad_cuda_dsa_warmup();
            if is_janght {
                cuda_ops::rad_cuda_janght_warmup(aux_stream.stream);
                cuda_ops::rad_cuda_janght_pin_l2_stream(aux_stream.stream);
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
        let all_janght = layers.iter().all(|l| l.janght_moe.is_some());
        let q_bytes = MAX_BATCH * n_heads_local * tc.head_dim * 2;
        let wo_mid_bytes = MAX_BATCH * groups_local * tc.o_lora_rank * 2;
        let fp8_woa_bytes = MAX_BATCH * n_heads_local * tc.head_dim
            + ((MAX_BATCH + 127) & !127) * groups_local * 128;
        let attn_out_bytes = if all_janght {
            fp8_woa_bytes.max(MAX_DEC_PREFILL * n_heads_local * tc.head_dim * 2)
        } else {
            q_bytes
        };
        let moe_outs_bytes = MAX_BATCH * tc.num_experts_per_tok * d * 2;
        let engram_in_bytes = if engram_layers.is_empty() { 0 } else { MAX_RS_LOCAL * 6144 * 2 };
        let engram_kv_bytes = if engram_layers.is_empty() { 0 } else { MAX_RS_LOCAL * 5 * d * 2 };
        let engram_kv_off = (engram_in_bytes + 255) & !255;
        let attn_out_off = (q_bytes.max(wo_mid_bytes).max(engram_kv_off + engram_kv_bytes) + 255) & !255;
        let attn_moe_pool_bytes = (attn_out_off + attn_out_bytes).max(moe_outs_bytes);

        let d_attn_moe_pool = CudaBuf::new(attn_moe_pool_bytes).map_err(CudaFail)?;
        let do_prefill_prewarm = std::env::var("RAD_NO_PREFILL_PREWARM").map(|v| v != "1").unwrap_or(true);
        if is_janght && do_prefill_prewarm && !layers.is_empty() {
            let l0 = &layers[0];
            let mut projs: Vec<(&Exl3Linear, i32)> = vec![
                (&l0.wq_a, 0),
                (&l0.wkv, 0),
                (&l0.wq_b, 0),
                (&l0.wo_b, 0),
                (&l0.shared_w1, 0),
                (&l0.shared_w2, 0),
                (&l0.shared_w3, 0),
            ];
            if layers.len() > 1 {
                let l1 = &layers[1];
                projs.push((&l1.shared_w1, 0));
                projs.push((&l1.shared_w2, 0));
                projs.push((&l1.shared_w3, 0));
            }
            if !l0.wo_a_slices.is_empty() {
                let w0 = &l0.wo_a_slices[0];
                projs.push((w0, (l0.wo_a_slices.len() * w0.n) as i32));
            }
            if let Some(el0) = engram_layers.first() {
                projs.push((&el0.wkv, 0));
            }
            for cs in &comp_slots {
                projs.push((&cs.weights.wkv, 0));
                if let Some(ref wg) = cs.weights.wgate {
                    projs.push((wg, 0));
                }
            }
            for islot in &idx_slots {
                projs.push((&islot.weights.wq_b, 0));
                if let Some(ref wk) = islot.weights.wk {
                    projs.push((wk, 0));
                }
            }
            let stream: CudaStream = std::ptr::null_mut();
            let lt_x_cap = 16384usize * 4096usize;
            let m_list: &[i32] = &[
                384, 512, 640, 768, 896, 1024, 1152, 1280, 1536, 1792, 2048, 2304, 2560, 3072,
                3136, 3616, 3648, 4096, 4608, 5120, 5440, 5632, 5952, 6144, 6272, 7232, 7296,
                8192, 9216, 9984, 10240, 11264, 16384,
            ];
            let mut warmed_shapes = std::collections::HashSet::<(usize, usize, i32)>::new();
            for (w, ldc_ov) in projs {
                if !warmed_shapes.insert((w.k, w.n, ldc_ov)) {
                    continue;
                }
                if let Some(ref swz) = w.mxfp8_swz {
                    let eff_ldc = if ldc_ov > 0 { ldc_ov as usize } else { w.n };
                    for &m_pre in m_list {
                        let m_u = m_pre as usize;
                        if m_u * w.k <= lt_x_cap && m_u * eff_ldc * 2 <= attn_moe_pool_bytes {
                            unsafe {
                                cuda_ops::rad_cuda_janght_prewarm_prefill_lt(
                                    w.trellis.ptr,
                                    swz.ptr,
                                    d_attn_moe_pool.ptr,
                                    m_pre,
                                    w.k as i32,
                                    w.n as i32,
                                    ldc_ov,
                                    stream,
                                );
                            }
                        }
                    }
                }
            }
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            let mut aux_projs: Vec<(&Exl3Linear, i32)> = vec![
                (&l0.wq_b, 0),
                (&l0.wo_b, 0),
                (&l0.shared_w1, 0),
                (&l0.shared_w2, 0),
                (&l0.shared_w3, 0),
            ];
            if !l0.wo_a_slices.is_empty() {
                let w0 = &l0.wo_a_slices[0];
                aux_projs.push((w0, (l0.wo_a_slices.len() * w0.n) as i32));
            }
            if layers.len() > 1 {
                let l1 = &layers[1];
                aux_projs.push((&l1.shared_w1, 0));
                aux_projs.push((&l1.shared_w2, 0));
                aux_projs.push((&l1.shared_w3, 0));
            }
            let aux_m_list: &[i32] = &[
                384, 512, 640, 768, 896, 1024, 1152, 1280, 1536, 1792, 2048, 2304, 2560, 3072,
                4096, 4608, 5120, 6144, 8192,
            ];
            let mut warmed_aux_shapes = std::collections::HashSet::<(usize, usize, i32)>::new();
            for (w, ldc_ov) in aux_projs {
                if !warmed_aux_shapes.insert((w.k, w.n, ldc_ov)) {
                    continue;
                }
                if let Some(ref swz) = w.mxfp8_swz {
                    let eff_ldc = if ldc_ov > 0 { ldc_ov as usize } else { w.n };
                    for &m_pre in aux_m_list {
                        let m_u = m_pre as usize;
                        if m_u * w.k <= lt_x_cap && m_u * eff_ldc * 2 <= attn_moe_pool_bytes {
                            unsafe {
                                cuda_ops::rad_cuda_janght_prewarm_prefill_lt(
                                    w.trellis.ptr,
                                    swz.ptr,
                                    d_attn_moe_pool.ptr,
                                    m_pre,
                                    w.k as i32,
                                    w.n as i32,
                                    ldc_ov,
                                    aux_stream.stream,
                                );
                            }
                        }
                    }
                }
            }
            rad_cuda::sync_device().map_err(CudaFail)?;
        }

        let init_expert_top_p = std::env::var("RAD_DSV41_EXPERT_TOPP")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(if is_janght { 1.0f32 } else { 0.85f32 })
            .clamp(0.1f32, 1.0f32);
        let (init_ver_base_ms, init_ver_slope_ms) = if init_expert_top_p < 0.99f32 {
            (19.5f32, 2.6f32)
        } else {
            (23.0f32, 4.3f32)
        };
        let mut eng = Self {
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
            head_i2,
            head_q4q2,
            layers,
            kv_caches,
            comp_slots,
            idx_slots,
            d_idx_q: CudaBuf::new(MAX_BATCH * tc.index_n_heads * tc.index_head_dim * 2).map_err(CudaFail)?,
            d_idx_w: CudaBuf::new(MAX_BATCH * tc.index_n_heads * 4).map_err(CudaFail)?,
            d_idx_k_tmp: CudaBuf::new(MAX_BATCH * tc.index_head_dim * 2).map_err(CudaFail)?,
            d_idx_topk: CudaBuf::new(MAX_BATCH * tc.index_topk.max(1) * 4).map_err(CudaFail)?,
            d_idx_scores: CudaBuf::new(16 * max_ctx * 4).map_err(CudaFail)?,
            d_idx_cand_blks: if !tc.index_source_layer_ids.is_empty() && tc.candidate_topk_blocks > 0 {
                Some(CudaBuf::new(MAX_DEC_PREFILL * tc.candidate_topk_blocks * 4).map_err(CudaFail)?)
            } else {
                None
            },
            engram_layers: {
                engram_layers
            },
            engram_host,
            pending_engram: VecDeque::new(),
            inflight_engram: None,
            r0_engram_plan: None,
            r1_engram_plan: None,
            d_engram_raw: (0..tc.engram_layer_ids.len())
                .map(|_| CudaBuf::new(64 * 24 * 264).map_err(CudaFail))
                .collect::<Result<Vec<_>, _>>()?,
            h_engram_stage: (0..tc.engram_layer_ids.len())
                .map(|_| CudaPinnedBuf::new(64 * 24 * 264).map_err(CudaFail))
                .collect::<Result<Vec<_>, _>>()?,
            tok_history: Vec::with_capacity(max_ctx),
            multi_engram_ctx: Vec::new(),
            multi_histories: Vec::new(),
            mtp,
            vision,
            d_vis_rows: None,
            vis_spans: Vec::new(),
            d_streams: CudaBuf::new(MAX_RS_LOCAL * 4 * d * 2).map_err(CudaFail)?,
            d_normed: CudaBuf::new(MAX_BATCH * d * 2).map_err(CudaFail)?,
            d_xrot: CudaBuf::new(if all_janght { 16 } else { MAX_BATCH * (n_heads_local * tc.head_dim).max(3 * d) * 2 }).map_err(CudaFail)?,
            d_z_scratch: CudaBuf::new(if all_janght { 64 * 1024 * 1024 } else { z_elems * 4 }).map_err(CudaFail)?,
            aux_stream,
            comm_stream,
            dbo_ev_a_ready,
            dbo_ev_b_ready,
            dbo_ev_a_done,
            dbo_ev_b_done,
            d_xrot_aux: CudaBuf::new(if all_janght { 16 } else { MAX_BATCH * (3 * d) * 2 }).map_err(CudaFail)?,
            d_z_aux: CudaBuf::new(if all_janght { 16 } else { (MAX_BATCH * d * 4).max(3 * d * d * 2) }).map_err(CudaFail)?,
            d_kv_aux: CudaBuf::new(MAX_BATCH * tc.head_dim * 2).map_err(CudaFail)?,
            d_q_lora: CudaBuf::new(MAX_RS_LOCAL * tc.q_lora_rank * 2).map_err(CudaFail)?,
            d_q_normed: CudaBuf::new(MAX_BATCH * tc.q_lora_rank * 2).map_err(CudaFail)?,
            d_attn_moe_pool,
            attn_out_off,
            engram_kv_off,
            d_kv: CudaBuf::new(MAX_BATCH * tc.head_dim * 2).map_err(CudaFail)?,
            d_kv_normed: CudaBuf::new(MAX_BATCH * tc.head_dim * 2).map_err(CudaFail)?,
            d_enc_k_tmp: CudaBuf::new(ENC_SCRATCH_RING * tc.head_dim * 2).map_err(CudaFail)?,
            d_comp_raw_kv_tmp: CudaBuf::new(ENC_SCRATCH_RING * tc.head_dim * 2).map_err(CudaFail)?,
            d_comp_raw_gate_tmp: CudaBuf::new(ENC_SCRATCH_RING * tc.head_dim * 2).map_err(CudaFail)?,
            d_branch_out: CudaBuf::new(MAX_BATCH * d * 2).map_err(CudaFail)?,
            d_h_coeff: CudaBuf::new(MAX_RS_LOCAL * 24 * 4).map_err(CudaFail)?,
            d_pre_a: CudaBuf::new(MAX_RS_LOCAL * 4 * 4).map_err(CudaFail)?,
            d_pre_b: CudaBuf::new(MAX_RS_LOCAL * 4 * 4).map_err(CudaFail)?,
            d_gate_raw: CudaBuf::new(MAX_RS_LOCAL * tc.n_routed_experts * 4).map_err(CudaFail)?,
            d_gate_sel: CudaBuf::new(MAX_DEC_PREFILL * tc.n_routed_experts * 4).map_err(CudaFail)?,
            d_topk_ids: CudaBuf::new(MAX_BATCH * tc.num_experts_per_tok * 4).map_err(CudaFail)?,
            d_topk_weights: CudaBuf::new(MAX_BATCH * tc.num_experts_per_tok * 4).map_err(CudaFail)?,
            d_moe_gate: CudaBuf::new(if all_janght { 16 } else { MAX_BATCH * tc.num_experts_per_tok * inter_local * 2 }).map_err(CudaFail)?,
            d_moe_act: CudaBuf::new(MAX_BATCH * tc.num_experts_per_tok * inter_local * 2).map_err(CudaFail)?,
            d_shared_g: CudaBuf::new(MAX_RS_LOCAL * (tc.moe_intermediate_size / world) * 2).map_err(CudaFail)?,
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
            poll_event: PollEvent::new(),
            engram_host_rank,
            last_draft_len: 1,
            last_acc: 0,
            sam_dv_cap: 16,
            sam_hit_streak: 0,
            sam_miss_cooldown: 0,
            last_draft_had_sam_dv: false,
            dspark_blocks: 2,
            conf_bias: 0.55f32,
            global_conf_bias: 0.55f32,
            conf_bias_pg: 1.65f32,
            conf_bias_b2: 0.45f32,
            platt_a0: 1.0f32,
            platt_b0: 0.55f32,
            platt_a1: 1.0f32,
            platt_b1: 0.55f32,
            platt_apg: 1.0f32,
            platt_bpg: 1.65f32,
            platt_ab2: 1.0f32,
            platt_bb2: 0.45f32,
            global_platt_a0: 1.0f32,
            global_platt_b0: 0.55f32,
            global_platt_a1: 1.0f32,
            global_platt_b1: 0.55f32,
            global_platt_apg: 1.0f32,
            global_platt_bpg: 1.65f32,
            global_platt_ab2: 1.0f32,
            global_platt_bb2: 0.45f32,
            platt_obs: 0u32,
            platt_steps: 0u32,
            ver_base_ms: init_ver_base_ms,
            ver_slope_ms: init_ver_slope_ms,
            batch_base_ms: 22.0f32,
            batch_exp_ms: 0.40f32,
            batch_lin_ms: 0.30f32,
            batch_scale: 1.0f32,
            batch_obs: 0u32,
            batch_scale_by_dsa: [1.0f32; 3],
            batch_dsa_intercept: [0.0f32, 4.0f32, 16.0f32],
            batch_obs_by_dsa: [0u32; 3],
            last_multi_dsa_mode: 0usize,
            draft_blk_ms_ema: 3.3f32,
            draft_b1_ms_ema: 3.0f32,
            draft_b2_ms_ema: 3.3f32,
            multi_draft_b2_ms_ema: 5.0f32,
            digit_codec: std::sync::Arc::clone(&digit_codec),
            slot_sams: (0..MAX_KV_SLOTS)
                .map(|_| {
                    SkeletonSam::with_tables(
                        std::sync::Arc::clone(&tok_succ),
                        std::sync::Arc::clone(&tok_variants),
                        std::sync::Arc::clone(&tok_pair_variants),
                    )
                    .with_digit_codec(std::sync::Arc::clone(&digit_codec))
                })
                .collect(),
            sam_sp_slots: (0..MAX_KV_SLOTS).map(|_| SamSpSlotState::new()).collect(),
            sam_sp_gpu_slot: [None; MAX_KV_SLOTS],
            slot_spec: (0..MAX_KV_SLOTS).map(|_| SlotSpecState::default()).collect(),
            active_spec_slot: 0,
            scoring_exact_mode: false,
            ema_pos_acc: NEUTRAL_EMA_POS_ACC,
            ema_pos_obs: 0,
            last_draft_logits: Vec::new(),
            last_draft_logits_pg: Vec::new(),
            last_draft_pg_offset: 0usize,
            last_draft_logits_b2: Vec::new(),
            last_draft_b2_offset: 0usize,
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
            expert_top_p: init_expert_top_p,
            expert_top_p_anchor_full: std::env::var("RAD_DSV41_EXPERT_TOPP_ANCHOR_FULL")
                .map(|v| v == "1")
                .unwrap_or(false),
        };
        if eng.world == 2 && comm.rdma_ring_active() && eng.max_ctx >= 4096 {
            let mut prewarm_flag = [if std::env::var("RAD_NO_GRAPH_PREWARM").map(|v| v != "1").unwrap_or(true) { 1u8 } else { 0u8 }];
            comm.bcast_small_rdma(0, &mut prewarm_flag)?;
            if prewarm_flag[0] != 0 {
                eng.prewarm_decode_graphs(comm)?;
            }
        }
        Self::trim_host_heap();
        Ok(eng)
    }

    #[inline]
    pub(crate) fn trim_host_heap() {
        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn malloc_trim(pad: usize) -> i32;
            }
            unsafe {
                malloc_trim(0);
            }
        }
    }

    #[inline]
    pub(crate) fn layer_sw_ring(l: usize) -> usize {
        if l < 20 { SW_SLOT_RING } else { SW_DEC_SLOT_RING }
    }

    #[inline]
    pub(crate) fn layer_raw_base(&self, l: usize) -> usize {
        (self.kv_raw_base / SW_SLOT_RING) * Self::layer_sw_ring(l)
    }

    #[inline]
    pub(crate) fn comp_raw_base(&self) -> usize {
        (self.kv_raw_base / SW_SLOT_RING) * COMP_RAW_RING
    }

    #[inline]
    pub(crate) fn mtp_raw_base(&self) -> usize {
        (self.kv_raw_base / SW_SLOT_RING) * SW_DEC_SLOT_RING
    }

    #[inline]
    pub(crate) fn ptr_q(&self) -> *mut c_void {
        self.d_attn_moe_pool.ptr
    }

    #[inline]
    pub(crate) fn ptr_attn_out(&self) -> *mut c_void {
        unsafe { (self.d_attn_moe_pool.ptr as *mut u8).add(self.attn_out_off) as *mut c_void }
    }

    #[inline]
    pub(crate) fn ptr_wo_mid(&self) -> *mut c_void {
        self.d_attn_moe_pool.ptr
    }

    #[inline]
    pub(crate) fn ptr_moe_outs(&self) -> *mut c_void {
        self.d_attn_moe_pool.ptr
    }

    #[inline]
    pub(crate) fn ptr_engram_in(&self) -> *mut c_void {
        self.d_attn_moe_pool.ptr
    }

    #[inline]
    pub(crate) fn ptr_engram_kv(&self) -> *mut c_void {
        unsafe { (self.d_attn_moe_pool.ptr as *mut u8).add(self.engram_kv_off) as *mut c_void }
    }

    pub(crate) fn copy_to_attn_out(&mut self, bytes: &[u8], stream: Option<CudaStream>) -> Result<()> {
        self.d_attn_moe_pool.copy_from_offset(self.attn_out_off, bytes, stream).map_err(CudaFail)?;
        Ok(())
    }

    pub(crate) fn ring_engram_segments(&self, n_layers: usize) -> Vec<(usize, usize, Option<usize>)> {
        let mut cuts: Vec<(usize, usize)> = self
            .engram_layers
            .iter()
            .enumerate()
            .filter(|(_, e)| e.layer_id < n_layers)
            .map(|(idx, e)| (e.layer_id, idx))
            .collect();
        cuts.sort_by_key(|&(lid, _)| lid);
        let mut segs = Vec::with_capacity(cuts.len() + 1);
        let mut start = 0usize;
        let mut pending_e: Option<usize> = None;
        for (lid, e_idx) in cuts {
            if lid > start {
                segs.push((start, lid, pending_e));
                start = lid;
            }
            pending_e = Some(e_idx);
        }
        if start < n_layers {
            segs.push((start, n_layers, pending_e));
        }
        segs
    }

    pub fn hfd_reset_slot(&mut self, slot: usize) {
        if slot < self.sam_sp_slots.len() {
            self.sam_sp_slots[slot].reset();
        }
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

    pub fn clear_all_graphs(&mut self) {
        let _ = rad_cuda::sync_device();
        self.attn_graphs.clear();
        self.tree_attn_graphs.clear();
        self.attn_multi_graphs.clear();
        self.ffn_graphs.clear();
        self.mtp_attn_graphs.clear();
        self.mtp_ffn_graphs.clear();
        self.mtp_prefix_attn_graphs.clear();
        self.mtp_prefix_ffn_graphs.clear();
        self.mtp_prefix_head_graphs.clear();
        self.mtp_multi_attn_graphs.clear();
        self.mtp_multi_ffn_graphs.clear();
        self.mtp_multi_head_graphs.clear();
        self.head_mtp_graphs.clear();
        self.head_topk_graphs.clear();
        self.head_multi_graphs.clear();
        self.head_multi_topk_graphs.clear();
        self.tree_head_graphs.clear();
        self.mega_layer_graphs.clear();
        self.mega_tree_graphs.clear();
        self.mega_multi_graphs.clear();
        self.mtp_mega_graphs.clear();
        self.mtp_prefix_mega_graphs.clear();
        self.mtp_multi_mega_graphs.clear();
        self.mtp_head_graph = None;
        Self::trim_host_heap();
    }

    pub fn apply_tune_sync(&mut self, vals: &[i32]) {
        tune_apply_slice(vals);
        self.clear_all_graphs();
        if vals.get(17).copied().unwrap_or(0) != 0 {
            self.conf_bias = 0.55f32;
            self.global_conf_bias = 0.55f32;
            self.conf_bias_pg = 1.65f32;
            self.conf_bias_b2 = 0.45f32;
            self.platt_a0 = 1.0f32;
            self.platt_b0 = 0.55f32;
            self.platt_a1 = 1.0f32;
            self.platt_b1 = 0.55f32;
            self.platt_apg = 1.0f32;
            self.platt_bpg = 1.65f32;
            self.platt_ab2 = 1.0f32;
            self.platt_bb2 = 0.45f32;
            self.global_platt_a0 = 1.0f32;
            self.global_platt_b0 = 0.55f32;
            self.global_platt_a1 = 1.0f32;
            self.global_platt_b1 = 0.55f32;
            self.global_platt_apg = 1.0f32;
            self.global_platt_bpg = 1.65f32;
            self.global_platt_ab2 = 1.0f32;
            self.global_platt_bb2 = 0.45f32;
            self.platt_obs = 0u32;
            self.platt_steps = 0u32;
            self.ver_base_ms = 23.0f32;
            self.ver_slope_ms = 4.3f32;
            self.batch_scale = 1.0f32;
            self.batch_obs = 0u32;
            self.batch_scale_by_dsa = [1.0f32; 3];
            self.batch_dsa_intercept = [0.0f32, 4.0f32, 16.0f32];
            self.batch_obs_by_dsa = [0u32; 3];
            self.last_multi_dsa_mode = 0usize;
            self.draft_blk_ms_ema = 3.3f32;
            self.draft_b1_ms_ema = 3.0f32;
            self.draft_b2_ms_ema = 3.3f32;
            self.multi_draft_b2_ms_ema = 5.0f32;
            self.sam_dv_cap = 16;
            self.sam_hit_streak = 0;
            self.sam_miss_cooldown = 0;
            self.last_draft_had_sam_dv = false;
            self.ema_pos_acc = NEUTRAL_EMA_POS_ACC;
            self.ema_pos_obs = 0;
            tune_state().vals[17].store(0, Ordering::Relaxed);
        }
    }

    pub(crate) unsafe fn maybe_tap_final_layer(&self, mi: i32, stream: CudaStream) {
        self.maybe_tap_final_layer_off(mi, 0, stream);
    }

    pub(crate) unsafe fn maybe_tap_final_layer_off(&self, mi: i32, row_off: usize, stream: CudaStream) {
        if !tune_tap_post() {
            return;
        }
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        if let Some(ref mtp) = self.mtp {
            if let Some(slot) = tc.dspark_target_layer_ids.iter().position(|&id| id + 1 == self.layers.len()) {
                let streams_ptr = (self.d_streams.ptr as *const u8).add(row_off * 4 * d * 2) as *const c_void;
                let taps_ptr = (mtp.d_taps_f16.ptr as *mut u8).add(row_off * 3 * d * 2) as *mut c_void;
                cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                    streams_ptr,
                    taps_ptr,
                    mi,
                    d as i32,
                    (3 * d) as i32,
                    (slot * d) as i32,
                    stream,
                );
            }
        }
    }

    pub(crate) unsafe fn enqueue_dspark_conf_base(
        &self,
        streams: *const c_void,
        pre_b: *const c_void,
        normed: *const c_void,
        cw: *const c_void,
        out_base: *mut c_void,
        mi: i32,
        d: i32,
        stream: CudaStream,
    ) {
        if tune_conf_normed() {
            cuda_ops::rad_cuda_dspark_conf_base_f16(normed, cw, out_base, mi, d, stream);
        } else {
            cuda_ops::rad_cuda_dspark_conf_base_streams(streams, pre_b, cw, out_base, mi, d, stream);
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

    #[inline]
    pub(crate) fn use_exact_router_mhc(&self) -> bool {
        static EXACT_RM: OnceLock<bool> = OnceLock::new();
        let env_exact = *EXACT_RM.get_or_init(|| {
            std::env::var("RAD_EXACT_ROUTER_MHC")
                .map(|v| v != "0" && v.to_lowercase() != "false")
                .unwrap_or(false)
        });
        self.scoring_exact_mode || tune_dense_mxfp8() || env_exact
    }

    #[inline]
    pub(crate) fn hc_fn_i8_ptr(&self, buf: &CudaBuf) -> *const c_void {
        if self.use_exact_router_mhc() {
            std::ptr::null()
        } else {
            buf.ptr
        }
    }

    pub fn snapshot_spec_state(&self) -> SlotSpecState {
        SlotSpecState {
            conf_bias: self.conf_bias,
            conf_bias_pg: self.conf_bias_pg,
            conf_bias_b2: self.conf_bias_b2,
            platt_a0: self.platt_a0,
            platt_b0: self.platt_b0,
            platt_a1: self.platt_a1,
            platt_b1: self.platt_b1,
            platt_apg: self.platt_apg,
            platt_bpg: self.platt_bpg,
            platt_ab2: self.platt_ab2,
            platt_bb2: self.platt_bb2,
            platt_obs: self.platt_obs,
            platt_steps: self.platt_steps,
            last_acc: self.last_acc,
            dspark_blocks: self.dspark_blocks,
            sam_dv_cap: self.sam_dv_cap,
            sam_hit_streak: self.sam_hit_streak,
            sam_miss_cooldown: self.sam_miss_cooldown,
            ema_pos_acc: self.ema_pos_acc,
            ema_pos_obs: self.ema_pos_obs,
        }
    }

    pub fn restore_spec_state(&mut self, st: SlotSpecState) {
        self.conf_bias = st.conf_bias;
        self.conf_bias_pg = st.conf_bias_pg;
        self.conf_bias_b2 = st.conf_bias_b2;
        self.platt_a0 = st.platt_a0;
        self.platt_b0 = st.platt_b0;
        self.platt_a1 = st.platt_a1;
        self.platt_b1 = st.platt_b1;
        self.platt_apg = st.platt_apg;
        self.platt_bpg = st.platt_bpg;
        self.platt_ab2 = st.platt_ab2;
        self.platt_bb2 = st.platt_bb2;
        self.platt_obs = st.platt_obs;
        self.platt_steps = st.platt_steps;
        self.last_acc = st.last_acc;
        self.dspark_blocks = st.dspark_blocks;
        self.sam_dv_cap = st.sam_dv_cap;
        self.sam_hit_streak = st.sam_hit_streak;
        self.sam_miss_cooldown = st.sam_miss_cooldown;
        self.ema_pos_acc = st.ema_pos_acc;
        self.ema_pos_obs = st.ema_pos_obs;
    }

    pub fn save_slot_spec_state(&mut self, slot: usize) {
        let s = slot.min(self.slot_spec.len().saturating_sub(1));
        self.slot_spec[s] = self.snapshot_spec_state();
    }

    pub fn load_slot_spec_state(&mut self, slot: usize) {
        let s = slot.min(self.slot_spec.len().saturating_sub(1));
        let st = self.slot_spec[s].clone();
        self.restore_spec_state(st);
        self.active_spec_slot = s;
    }

    pub fn switch_active_spec_slot(&mut self, slot: usize) {
        let s = slot.min(self.slot_spec.len().saturating_sub(1));
        if self.active_spec_slot != s {
            let old = self.active_spec_slot;
            self.save_slot_spec_state(old);
            self.load_slot_spec_state(s);
        }
    }

    pub(crate) fn kick_next_engram_plan_chunk(&mut self) {
        if self.engram_layers.is_empty() {
            return;
        }
        let Some(ref eh) = self.engram_host else {
            return;
        };
        while self.pending_engram.len() < 3 {
            if self.rank == 0 && self.engram_host_rank == 0 {
                if let Some((ref fh, p0, ref chunks, ref mut next_q)) = self.r0_engram_plan {
                    if *next_q < chunks.len() {
                        let (cs, cl) = chunks[*next_q];
                        self.pending_engram.push_back(eh.start_prefetch_seq(fh, p0 + cs, cl));
                        *next_q += 1;
                        continue;
                    }
                }
            } else if self.rank != 0 && self.engram_host_rank == self.rank {
                if let Some((ref fh, ref chunks, ref mut next_q)) = self.r1_engram_plan {
                    if *next_q < chunks.len() {
                        let (cs, cl) = chunks[*next_q];
                        self.pending_engram.push_back(eh.start_prefetch_seq(fh, 3 + cs, cl));
                        *next_q += 1;
                        continue;
                    }
                }
            }
            break;
        }
    }

    #[inline]
    pub(crate) fn eff_expert_k(&self) -> f32 {
        if self.expert_top_p >= 0.999f32 {
            6.0f32
        } else {
            (3.0f32 + 3.0f32 * ((self.expert_top_p - 0.70f32) / 0.30f32).clamp(0.0f32, 1.0f32)).clamp(3.0f32, 6.0f32)
        }
    }

    #[inline]
    pub(crate) fn mtp_expert_top_p(&self) -> f32 {
        static MTP_TOPP_ENV: OnceLock<Option<f32>> = OnceLock::new();
        let env_v = *MTP_TOPP_ENV.get_or_init(|| {
            std::env::var("RAD_MTP_EXPERT_TOP_P")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .map(|v| v.clamp(0.1f32, 1.0f32))
        });
        if let Some(v) = env_v {
            return v;
        }
        1.0f32
    }

    fn eff_moe_units_f(&self, m_len: f32, batch_b: usize) -> f32 {
        if m_len <= 1.0f32 {
            return 0.0f32;
        }
        let k_eff = self.eff_expert_k();
        let u = ((384.0f32 * (1.0f32 - ((384.0f32 - k_eff) / 384.0f32).powf(m_len)) - k_eff) / k_eff).max(0.0f32);
        if batch_b <= 1 {
            u
        } else {
            let sb = 1.0f32 + 0.03f32 * ((batch_b - 1) as f32);
            u * sb
        }
    }

    fn eff_moe_units(&self, m_len: usize, batch_b: usize) -> f32 {
        self.eff_moe_units_f(m_len as f32, batch_b)
    }

    #[inline]
    fn ver_tile_cliff_ms(m_len: f32) -> f32 {
        if m_len > 32.0f32 {
            1.2f32
        } else if m_len > 16.0f32 {
            0.6f32
        } else {
            0.0f32
        }
    }

    pub fn est_ver_ms(&self, m_len: usize) -> f32 {
        self.est_ver_ms_batch(m_len, 1)
    }

    pub fn est_ver_ms_f(&self, m_len: f32) -> f32 {
        if m_len <= 1.0f32 {
            return self.ver_base_ms.max(12.0f32);
        }
        let mc = m_len.clamp(1.0f32, 64.0f32);
        let u = self.eff_moe_units_f(mc, 1);
        (self.ver_base_ms + self.ver_slope_ms * u + Self::ver_tile_cliff_ms(mc)).max(14.0f32)
    }

    pub fn est_ver_ms_batch(&self, m_len: usize, batch_b: usize) -> f32 {
        self.est_ver_ms_batch_dsa(m_len, batch_b, self.last_multi_dsa_mode)
    }

    pub fn est_ver_ms_batch_dsa(&self, m_len: usize, batch_b: usize, dsa_mode: usize) -> f32 {
        if batch_b > 1 {
            let di = dsa_mode.min(2);
            let m_f = m_len.clamp(1, 64) as f32;
            let k_eff = self.eff_expert_k();
            let uniq_exp = 384.0f32 * (1.0f32 - ((384.0f32 - k_eff) / 384.0f32).powf(m_f));
            let slope_part = (self.batch_base_ms + self.batch_exp_ms * uniq_exp + self.batch_lin_ms * m_f).max(12.0f32);
            let eff_scale = if di >= 1 && self.batch_obs_by_dsa[di] == 0 && self.batch_obs_by_dsa[0] >= 4 {
                self.batch_scale_by_dsa[0]
            } else {
                self.batch_scale_by_dsa[di]
            };
            return (slope_part * eff_scale + self.batch_dsa_intercept[di]).max(14.0f32);
        }
        if m_len <= 1 {
            return self.ver_base_ms.max(12.0f32);
        }
        let mc = m_len.clamp(2, 64);
        let u = self.eff_moe_units(mc, 1);
        (self.ver_base_ms + self.ver_slope_ms * u + Self::ver_tile_cliff_ms(mc as f32)).max(14.0f32)
    }

    pub fn observe_verify_ms(&mut self, m_len: usize, ver_ms: f32) {
        self.observe_verify_ms_batch(m_len, 1, ver_ms);
    }

    pub fn observe_verify_ms_batch(&mut self, m_len: usize, batch_b: usize, ver_ms: f32) {
        self.observe_verify_ms_batch_dsa(m_len, batch_b, self.last_multi_dsa_mode, ver_ms);
    }

    pub fn observe_verify_ms_batch_dsa(&mut self, m_len: usize, batch_b: usize, dsa_mode: usize, ver_ms: f32) {
        if m_len == 0 || m_len > 64 || !(ver_ms > 10.0f32 && ver_ms < 220.0f32) {
            return;
        }
        if batch_b > 1 {
            let di = dsa_mode.min(2);
            let m_f = m_len.clamp(1, 64) as f32;
            let k_eff = self.eff_expert_k();
            let uniq_exp = 384.0f32 * (1.0f32 - ((384.0f32 - k_eff) / 384.0f32).powf(m_f));
            let slope_part = (self.batch_base_ms + self.batch_exp_ms * uniq_exp + self.batch_lin_ms * m_f).max(12.0f32);
            let cur_obs = self.batch_obs_by_dsa[di];
            let cur_scale = if di >= 1 && cur_obs == 0 && self.batch_obs_by_dsa[0] >= 4 {
                self.batch_scale_by_dsa[0]
            } else {
                self.batch_scale_by_dsa[di]
            };
            let cur_int = self.batch_dsa_intercept[di];
            let pred = slope_part * cur_scale + cur_int;
            if cur_obs >= 2 && ver_ms > pred * 1.40f32 && ver_ms > pred + 15.0f32 {
                return;
            }
            let alpha = if cur_obs < 4 { 0.30f32 } else { 0.12f32 };
            let next_scale = if di >= 1 {
                let err = (ver_ms - pred).clamp(-20.0f32, 20.0f32);
                let int_lo = if di == 2 { 6.0f32 } else { 0.0f32 };
                let int_hi = if di == 2 { 45.0f32 } else { 35.0f32 };
                let next_int = (cur_int + alpha * 0.85f32 * err).clamp(int_lo, int_hi);
                self.batch_dsa_intercept[di] = next_int;
                let rem_err = (ver_ms - (slope_part * cur_scale + next_int)).clamp(-16.0f32, 16.0f32);
                let anchor_scale = if self.batch_obs_by_dsa[0] >= 4 {
                    self.batch_scale_by_dsa[0]
                } else {
                    1.0f32
                };
                (cur_scale + alpha * 0.15f32 * (rem_err / slope_part) - 0.02f32 * (cur_scale - anchor_scale)).clamp(0.55f32, 1.35f32)
            } else {
                let obs_scale = (ver_ms / slope_part).clamp(0.55f32, 1.45f32);
                ((1.0f32 - alpha) * cur_scale + alpha * obs_scale).clamp(0.55f32, 1.35f32)
            };
            self.batch_scale_by_dsa[di] = next_scale;
            self.batch_obs_by_dsa[di] = cur_obs.saturating_add(1);
            self.batch_scale = next_scale;
            self.batch_obs = self.batch_obs_by_dsa[di];
            return;
        }
        let adj_ms = ver_ms.max(12.0f32);
        if m_len == 1 {
            self.ver_base_ms = (0.85f32 * self.ver_base_ms + 0.15f32 * adj_ms).clamp(13.0f32, 27.0f32);
            return;
        }
        let u = self.eff_moe_units(m_len, 1);
        let cliff = Self::ver_tile_cliff_ms(m_len as f32);
        let pred = self.ver_base_ms + self.ver_slope_ms * u + cliff;
        if adj_ms > pred * 1.45f32 && adj_ms > pred + 15.0f32 {
            return;
        }
        let err = (adj_ms - pred).clamp(-12.0f32, 12.0f32);
        let base_alpha = if m_len <= 2 { 0.14f32 } else if m_len <= 4 { 0.05f32 } else { 0.01f32 };
        self.ver_base_ms = (self.ver_base_ms + base_alpha * err).clamp(13.0f32, 27.0f32);
        if m_len >= 2 && m_len <= 32 {
            let obs_slope = ((adj_ms - self.ver_base_ms - cliff) / u.max(0.8f32)).clamp(1.2f32, 6.5f32);
            let slope_alpha = if m_len <= 12 { 0.14f32 } else { 0.10f32 };
            self.ver_slope_ms = ((1.0f32 - slope_alpha) * self.ver_slope_ms + slope_alpha * obs_slope).clamp(1.2f32, 6.5f32);
        }
    }

    pub fn probe_slot_sam(&mut self, slot: usize, history: &[i32], anchor: i32, max_k: usize) -> Option<(Vec<i32>, bool)> {
        self.probe_slot_sam_streak(slot, history, anchor, max_k, false)
    }

    pub fn probe_slot_sam_streak_mlen(
        &mut self,
        slot: usize,
        history: &[i32],
        anchor: i32,
        max_k: usize,
        in_streak: bool,
    ) -> Option<(Vec<i32>, usize, bool)> {
        let s = slot.min(self.slot_sams.len().saturating_sub(1));
        self.slot_sams[s].sync_to_history(history);
        self.slot_sams[s].probe_anchor_streak_mlen(anchor, max_k, in_streak)
    }

    pub fn probe_slot_sam_streak(
        &mut self,
        slot: usize,
        history: &[i32],
        anchor: i32,
        max_k: usize,
        in_streak: bool,
    ) -> Option<(Vec<i32>, bool)> {
        self.probe_slot_sam_streak_mlen(slot, history, anchor, max_k, in_streak).map(|(v, _, dv)| (v, dv))
    }

    pub fn extend_slot_sam(
        &mut self,
        slot: usize,
        history: &[i32],
        extra: &[i32],
        max_k: usize,
        min_match_len: usize,
    ) -> Option<(Vec<i32>, bool)> {
        self.extend_slot_sam_streak(slot, history, extra, max_k, min_match_len, false)
    }

    pub fn extend_slot_sam_streak(
        &mut self,
        slot: usize,
        history: &[i32],
        extra: &[i32],
        max_k: usize,
        min_match_len: usize,
        in_streak: bool,
    ) -> Option<(Vec<i32>, bool)> {
        let s = slot.min(self.slot_sams.len().saturating_sub(1));
        self.slot_sams[s].sync_to_history(history);
        self.slot_sams[s]
            .probe_extra_streak(extra, max_k, min_match_len, in_streak)
            .map(|(toks, _mlen, is_dv)| (toks, is_dv))
    }

    pub fn observe_pos_acc(&mut self, n_verified: usize, k_acc: usize) {
        let checked = k_acc.min(n_verified).min(self.ema_pos_acc.len());
        for j in 0..checked {
            let y = if j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            self.ema_pos_acc[j] = (0.90f32 * self.ema_pos_acc[j] + 0.10f32 * y).clamp(0.05f32, 0.98f32);
        }
        if checked > 0 {
            self.ema_pos_obs = self.ema_pos_obs.saturating_add(1);
        }
    }

    pub fn observe_pos_acc_slot(&mut self, slot: usize, n_verified: usize, k_acc: usize) {
        let s = slot.min(self.slot_spec.len().saturating_sub(1));
        let checked = k_acc.min(n_verified).min(self.slot_spec[s].ema_pos_acc.len());
        if checked == 0 {
            return;
        }
        for j in 0..checked {
            let y = if j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            self.slot_spec[s].ema_pos_acc[j] = (0.90f32 * self.slot_spec[s].ema_pos_acc[j] + 0.10f32 * y).clamp(0.05f32, 0.98f32);
        }
        self.slot_spec[s].ema_pos_obs = self.slot_spec[s].ema_pos_obs.saturating_add(1);
        if s == self.active_spec_slot {
            self.ema_pos_acc = self.slot_spec[s].ema_pos_acc;
            self.ema_pos_obs = self.slot_spec[s].ema_pos_obs;
        }
    }

    pub fn warm_engram_one(&self, ctx4: [i32; 4]) {
        if let Some(ref eh) = self.engram_host {
            eh.warm_table0_only_ctx(&[ctx4]);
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
            eh.warm_table0_only_ctx(&ctx);
        }
    }

    #[allow(dead_code)]
    fn warm_engram_ctx_synced(&self, ctx: &[[i32; 4]], comm: &mut Tp2Comm) {
        if self.engram_layers.is_empty() || ctx.is_empty() {
            return;
        }
        if self.rank == self.engram_host_rank {
            if let Some(ref eh) = self.engram_host {
                eh.warm_table0_only_ctx(ctx);
            }
        } else if self.rank == 0 {
            let mut flat = Vec::with_capacity(ctx.len() * 4);
            for c in ctx {
                flat.extend_from_slice(c);
            }
            let _ = comm.broadcast_cmd_i32_vec(27u32, &flat);
        }
    }

    pub fn observe_platt_conf(&mut self, logits: &[f32], n_verified: usize, k_acc: usize) {
        let checked = k_acc.min(n_verified).min(logits.len());
        let cold = self.platt_steps < 8;
        let lr_a = 0.04f32;
        let lr_b = if cold { 0.22f32 } else { 0.12f32 };
        let wd_a = 0.02f32;
        let wd_b = 0.01f32;
        for j in 0..checked {
            let y = if j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            let z = logits[j];
            let zc = z.clamp(-6.0f32, 6.0f32);
            if cold {
                let p = 1.0f32 / (1.0f32 + (-(self.platt_a0 * z + self.platt_b0)).exp());
                let err = y - p;
                self.platt_b0 = (self.platt_b0 + lr_b * (err - wd_b * (self.platt_b0 - 0.55f32))).clamp(-3.5f32, 4.5f32);
                self.platt_b1 = self.platt_b0;
                if j == 0 {
                    self.platt_a0 = (self.platt_a0 + lr_a * (err * zc - wd_a * (self.platt_a0 - 1.0f32))).clamp(0.25f32, 2.5f32);
                } else {
                    self.platt_a1 = (self.platt_a1 + lr_a * (err * zc - wd_a * (self.platt_a1 - 1.0f32))).clamp(0.25f32, 2.5f32);
                }
            } else if j == 0 {
                let p = 1.0f32 / (1.0f32 + (-(self.platt_a0 * z + self.platt_b0)).exp());
                let err = y - p;
                self.platt_a0 = (self.platt_a0 + lr_a * (err * zc - wd_a * (self.platt_a0 - 1.0f32))).clamp(0.25f32, 2.5f32);
                self.platt_b0 = (self.platt_b0 + lr_b * (err - wd_b * (self.platt_b0 - 0.55f32))).clamp(-3.5f32, 4.5f32);
            } else {
                let p = 1.0f32 / (1.0f32 + (-(self.platt_a1 * z + self.platt_b1)).exp());
                let err = y - p;
                self.platt_a1 = (self.platt_a1 + lr_a * (err * zc - wd_a * (self.platt_a1 - 1.0f32))).clamp(0.25f32, 2.5f32);
                self.platt_b1 = (self.platt_b1 + lr_b * (err - wd_b * (self.platt_b1 - 0.55f32))).clamp(-3.5f32, 4.5f32);
            }
        }
        if checked > 0 {
            self.platt_obs = self.platt_obs.saturating_add(checked as u32);
            self.conf_bias = self.platt_b0;
            self.global_platt_a0 = (0.97f32 * self.global_platt_a0 + 0.03f32 * self.platt_a0).clamp(0.25f32, 2.5f32);
            self.global_platt_b0 = (0.97f32 * self.global_platt_b0 + 0.03f32 * self.platt_b0).clamp(-3.0f32, 4.0f32);
            self.global_platt_a1 = (0.97f32 * self.global_platt_a1 + 0.03f32 * self.platt_a1).clamp(0.25f32, 2.5f32);
            self.global_platt_b1 = (0.97f32 * self.global_platt_b1 + 0.03f32 * self.platt_b1).clamp(-3.0f32, 4.0f32);
            self.global_conf_bias = (0.97f32 * self.global_conf_bias + 0.03f32 * self.conf_bias).clamp(-1.0f32, 4.5f32);
        }
    }

    pub fn observe_platt_conf_slot(&mut self, slot: usize, logits: &[f32], n_verified: usize, k_acc: usize) {
        let s = slot.min(self.slot_spec.len().saturating_sub(1));
        let checked = k_acc.min(n_verified).min(logits.len());
        let lr = 0.14f32;
        for j in 0..checked {
            let y = if j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            let p = 1.0f32 / (1.0f32 + (-(logits[j] + self.slot_spec[s].conf_bias)).exp());
            self.slot_spec[s].conf_bias = (self.slot_spec[s].conf_bias + lr * (y - p)).clamp(-2.0f32, 5.5f32);
        }
        if checked > 0 {
            self.global_conf_bias = (0.985f32 * self.global_conf_bias + 0.015f32 * self.slot_spec[s].conf_bias).clamp(-1.0f32, 4.5f32);
        }
        if s == self.active_spec_slot {
            self.conf_bias = self.slot_spec[s].conf_bias;
        }
    }

    #[allow(dead_code)]
    pub fn observe_platt_conf_pg_slot(&mut self, slot: usize, logits_pg: &[f32], pg_offset: usize, n_verified: usize, k_acc: usize) {
        if k_acc <= pg_offset || n_verified <= pg_offset {
            return;
        }
        let s = slot.min(self.slot_spec.len().saturating_sub(1));
        let checked = (k_acc - pg_offset).min(n_verified - pg_offset).min(logits_pg.len());
        let lr = 0.12f32;
        for j in 0..checked {
            let y = if pg_offset + j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            let p = 1.0f32 / (1.0f32 + (-(logits_pg[j] + self.slot_spec[s].conf_bias_pg)).exp());
            self.slot_spec[s].conf_bias_pg = (self.slot_spec[s].conf_bias_pg + lr * (y - p)).clamp(-2.0f32, 5.5f32);
        }
        if s == self.active_spec_slot {
            self.conf_bias_pg = self.slot_spec[s].conf_bias_pg;
        }
    }

    pub fn observe_platt_conf_b2_slot(&mut self, slot: usize, logits_b2: &[f32], b2_offset: usize, n_verified: usize, k_acc: usize) {
        if k_acc <= b2_offset || n_verified <= b2_offset {
            return;
        }
        let s = slot.min(self.slot_spec.len().saturating_sub(1));
        let checked = (k_acc - b2_offset).min(n_verified - b2_offset).min(logits_b2.len());
        let lr = 0.12f32;
        for j in 0..checked {
            let y = if b2_offset + j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            let p = 1.0f32 / (1.0f32 + (-(logits_b2[j] + self.slot_spec[s].conf_bias_b2)).exp());
            self.slot_spec[s].conf_bias_b2 = (self.slot_spec[s].conf_bias_b2 + lr * (y - p)).clamp(-2.0f32, 5.5f32);
        }
        if s == self.active_spec_slot {
            self.conf_bias_b2 = self.slot_spec[s].conf_bias_b2;
        }
    }

    fn update_sam_streak(&mut self, sam_used: bool, used_sam_dv: bool, mode: &str, draft_len: usize, sam_prefix_len: usize, k_acc: usize) {
        if sam_prefix_len >= 4 {
            if k_acc >= 1 + sam_prefix_len {
                self.sam_hit_streak = self.sam_hit_streak.saturating_add(1);
                if used_sam_dv {
                    self.sam_dv_cap = match self.sam_dv_cap {
                        0..=14 => 20,
                        15..=20 => 28,
                        _ => 36,
                    };
                } else {
                    self.sam_dv_cap = self.sam_dv_cap.max(16);
                }
            } else {
                self.sam_hit_streak = 0;
                if used_sam_dv {
                    self.sam_dv_cap = if k_acc <= 4 { 12 } else { 16 };
                }
            }
            return;
        }
        if sam_used {
            if k_acc >= draft_len {
                if k_acc >= 4 {
                    self.sam_hit_streak = self.sam_hit_streak.saturating_add(1);
                    if used_sam_dv && draft_len >= 4 {
                        self.sam_dv_cap = match self.sam_dv_cap {
                            0..=14 => 20,
                            15..=20 => 28,
                            _ => 36,
                        };
                    } else if !used_sam_dv {
                        self.sam_dv_cap = self.sam_dv_cap.max(16);
                    }
                }
            } else if used_sam_dv && draft_len >= 8 {
                if k_acc * 4 >= draft_len * 3 {
                    self.sam_dv_cap = self.sam_dv_cap.clamp(16, 36);
                    self.sam_hit_streak = self.sam_hit_streak.saturating_sub(1);
                } else {
                    self.sam_dv_cap = if k_acc <= 4 { 12 } else { 16 };
                    self.sam_hit_streak = 0;
                    if mode == "ngram" && k_acc <= 2 && draft_len >= 10 {
                        self.sam_miss_cooldown = 1;
                    }
                }
            } else {
                self.sam_hit_streak = 0;
                if used_sam_dv && mode == "ngram" && k_acc == 1 {
                    self.sam_miss_cooldown = 1;
                }
            }
        } else if k_acc < draft_len {
            self.sam_hit_streak = 0;
            if self.sam_dv_cap > 16 {
                self.sam_dv_cap = self.sam_dv_cap.saturating_sub(8).max(16);
            }
        }
    }

    pub fn observe_platt_conf_pg(&mut self, logits_pg: &[f32], pg_offset: usize, n_verified: usize, k_acc: usize) {
        if k_acc <= pg_offset || n_verified <= pg_offset {
            return;
        }
        let checked = (k_acc - pg_offset).min(n_verified - pg_offset).min(logits_pg.len());
        let lr_a = 0.04f32;
        let lr_b = 0.12f32;
        let wd_a = 0.02f32;
        let wd_b = 0.01f32;
        for j in 0..checked {
            let y = if pg_offset + j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            let z = logits_pg[j];
            let zc = z.clamp(-6.0f32, 6.0f32);
            let p = 1.0f32 / (1.0f32 + (-(self.platt_apg * z + self.platt_bpg)).exp());
            let err = y - p;
            self.platt_apg = (self.platt_apg + lr_a * (err * zc - wd_a * (self.platt_apg - 1.0f32))).clamp(0.25f32, 2.5f32);
            self.platt_bpg = (self.platt_bpg + lr_b * (err - wd_b * (self.platt_bpg - 1.65f32))).clamp(-2.0f32, 5.5f32);
        }
        if checked > 0 {
            self.platt_obs = self.platt_obs.saturating_add(checked as u32);
            self.conf_bias_pg = self.platt_bpg;
            self.global_platt_apg = (0.97f32 * self.global_platt_apg + 0.03f32 * self.platt_apg).clamp(0.25f32, 2.5f32);
            self.global_platt_bpg = (0.97f32 * self.global_platt_bpg + 0.03f32 * self.platt_bpg).clamp(-1.5f32, 5.0f32);
        }
    }

    pub fn observe_platt_conf_b2(&mut self, logits_b2: &[f32], b2_offset: usize, n_verified: usize, k_acc: usize) {
        if k_acc <= b2_offset || n_verified <= b2_offset {
            return;
        }
        let checked = (k_acc - b2_offset).min(n_verified - b2_offset).min(logits_b2.len());
        let lr_a = 0.04f32;
        let lr_b = 0.12f32;
        let wd_a = 0.02f32;
        let wd_b = 0.01f32;
        for j in 0..checked {
            let y = if b2_offset + j + 1 < k_acc { 1.0f32 } else { 0.0f32 };
            let z = logits_b2[j];
            let zc = z.clamp(-6.0f32, 6.0f32);
            let p = 1.0f32 / (1.0f32 + (-(self.platt_ab2 * z + self.platt_bb2)).exp());
            let err = y - p;
            self.platt_ab2 = (self.platt_ab2 + lr_a * (err * zc - wd_a * (self.platt_ab2 - 1.0f32))).clamp(0.25f32, 2.5f32);
            self.platt_bb2 = (self.platt_bb2 + lr_b * (err - wd_b * (self.platt_bb2 - 0.45f32))).clamp(-2.0f32, 4.5f32);
        }
        if checked > 0 {
            self.platt_obs = self.platt_obs.saturating_add(checked as u32);
            self.global_platt_ab2 = (0.97f32 * self.global_platt_ab2 + 0.03f32 * self.platt_ab2).clamp(0.25f32, 2.5f32);
            self.global_platt_bb2 = (0.97f32 * self.global_platt_bb2 + 0.03f32 * self.platt_bb2).clamp(-1.5f32, 4.0f32);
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
            let want_i4 = !self.scoring_exact_mode && use_i4_for(w);
            if !want_i4 && w.mxfp8_n8k64 && (w.k & 63) == 0 && (w.n & 7) == 0 {
                cuda_ops::rad_cuda_janght_mxfp8_swz_gemm_f16(
                    x, w.trellis.ptr, w.suh.ptr, std::ptr::null(), y, m, w.k as i32, w.n as i32, add_to_y, 0.0f32, stream,
                );
                return;
            }
            let swz_ptr = w.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let (i4w_ptr, i4s_ptr, i4r_ptr) = if want_i4 || w.mxfp8_n8k64 {
                (
                    w.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w.i4_r.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null())
            };
            cuda_ops::rad_cuda_janght_mxfp8_gemm_f16(
                x, w.trellis.ptr, w.suh.ptr, swz_ptr, i4w_ptr, i4s_ptr, i4r_ptr,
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

    pub(crate) fn fetch_one_engram_table_ring(
        &mut self,
        e_idx: usize,
        m: usize,
        cur_engram_pf: &mut Option<EngramPrefetch>,
        comm: &mut Tp2Comm,
        _stream: CudaStream,
    ) -> Result<()> {
        let eng_bytes = m * 24 * 264;
        if self.rank == self.engram_host_rank {
            let table_idx = self.engram_layers[e_idx].table_idx;
            let row_buf = cur_engram_pf.as_mut().unwrap().take_table(table_idx)?;
            let dst = &mut self.h_engram_stage[e_idx].as_bytes_mut()[..eng_bytes];
            comm.bcast_small_rdma_into(self.engram_host_rank, Some(row_buf.as_bytes()), dst)?;
        } else {
            let dst = &mut self.h_engram_stage[e_idx].as_bytes_mut()[..eng_bytes];
            comm.bcast_small_rdma_into(self.engram_host_rank, None, dst)?;
        }
        std::sync::atomic::fence(Ordering::Release);
        Ok(())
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
            self.ptr_engram_in(),
            (m * 24) as i32,
            stream,
        );
        if self.world == 2 && use_ring && m <= 48 && ew.wkv.is_mxfp8() && ew.wkv.n == 5 * d && (ew.wkv.n / 2) % 8 == 0 && use_i4_for(&ew.wkv) {
            if let (Some(ref i4w), Some(ref i4s), Some(ref i4r), Some((rs0, rr0))) = (&ew.wkv.i4_w, &ew.wkv.i4_s, &ew.wkv.i4_r, comm.rdma_ptrs_slot(0)) {
                let half_n = ew.wkv.n / 2;
                let k = ew.wkv.k;
                let w_off = if self.rank == 1 { half_n * (k / 2) } else { 0 };
                let s_off = if self.rank == 1 { half_n * (k / 32) } else { 0 };
                let r_off = if self.rank == 1 { half_n * 4 } else { 0 };
                let w_ptr = (i4w.ptr as *const u8).add(w_off) as *const c_void;
                let s_ptr = (i4s.ptr as *const u8).add(s_off) as *const c_void;
                let r_ptr = (i4r.ptr as *const u8).add(r_off) as *const c_void;
                cuda_ops::rad_cuda_janght_mxfp8_gemm_f16(
                    self.ptr_engram_in(),
                    ew.wkv.trellis.ptr,
                    ew.wkv.suh.ptr,
                    std::ptr::null(),
                    w_ptr,
                    s_ptr,
                    r_ptr,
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
        self.exl3_proj(self.ptr_engram_in(), &ew.wkv, self.ptr_engram_kv(), mi, 0, stream);
        cuda_ops::rad_cuda_engram_gate_f32(
            self.d_streams.ptr,
            self.ptr_engram_kv(),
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
        let mode = tune_shortlist_mode();
        if !self.head.is_affine() {
            return 0;
        }
        if mode == 3 && self.head_i2.is_some() {
            3
        } else if mode == 1 && self.head_screen.is_some() {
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
        if m >= 1 && m <= 64 && mode != 0 {
            if mode == 3 {
                if let Some((ref w_i2, ref s_i2, ref xq_buf, ref xsc_buf)) = self.head_i2 {
                    cuda_ops::rad_cuda_janght_dspark_head_i2_shortlist512_f16(
                        self.head.trellis.ptr,
                        self.head.suh.ptr,
                        self.head.svh.ptr,
                        w_i2.ptr,
                        s_i2.ptr,
                        x,
                        xq_buf.ptr,
                        xsc_buf.ptr,
                        y,
                        sl_ids,
                        sl_scores,
                        m,
                        self.head.n as i32,
                        self.head.k as i32,
                        self.head.affine_bits() as i32,
                        stream,
                    );
                    return true;
                }
            } else if mode == 1 && m <= 32 {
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
            } else if mode == 2 && m <= 64 {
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
        if tune_use_cert_head() && m >= 1 && m <= 64 && self.head.is_affine() {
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

    pub(crate) unsafe fn head_proj_cert_argmax(&self, x: *const c_void, m: i32, comm: &Tp2Comm, stream: CudaStream) {
        if tune_use_cert_head() && m >= 1 && m <= 64 && self.head.is_affine() {
            if let Some((ref col_perm, ref w_hi4, ref s_hi4, ref w_lo2, ref s_lo2)) = self.head_q4q2 {
                let bits = self.head.affine_bits() as i32;
                let mut m0 = 0i32;
                while m0 < m {
                    let sub = (m - m0).min(64);
                    let x_sub = (x as *const u8).add((m0 as usize) * self.head.k * 2) as *const c_void;
                    let bv_sub = (self.d_best_val.ptr as *mut u8).add((m0 as usize) * 4) as *mut c_void;
                    let bi_sub = (self.d_best_id.ptr as *mut u8).add((m0 as usize) * 4) as *mut c_void;
                    cuda_ops::rad_cuda_janght_affine_q4q2_head_argmax_f16(
                        self.head.trellis.ptr,
                        self.head.suh.ptr,
                        self.head.svh.ptr,
                        col_perm.ptr,
                        w_hi4.ptr,
                        s_hi4.ptr,
                        w_lo2.ptr,
                        s_lo2.ptr,
                        x_sub,
                        bv_sub,
                        bi_sub,
                        sub,
                        self.head.n as i32,
                        self.head.k as i32,
                        bits,
                        stream,
                    );
                    m0 += sub;
                }
                return;
            }
            if let (Some(_), Some(_), Some(_)) = (&self.draft_head, &self.cert_head_norms, &self.cert_head_lb) {
                let mut m0 = 0i32;
                while m0 < m {
                    let sub = (m - m0).min(64);
                    let x_sub = (x as *const u8).add((m0 as usize) * self.head.k * 2) as *const c_void;
                    let bv_sub = (self.d_best_val.ptr as *mut u8).add((m0 as usize) * 4) as *mut c_void;
                    let bi_sub = (self.d_best_id.ptr as *mut u8).add((m0 as usize) * 4) as *mut c_void;
                    self.head_proj_cert(x_sub, self.d_logits.ptr, sub, comm, stream);
                    cuda_ops::rad_cuda_janght_cert_head_argmax_f32(
                        bv_sub,
                        bi_sub,
                        sub,
                        self.head.n as i32,
                        stream,
                    );
                    m0 += sub;
                }
                return;
            }
        }
        self.head_proj(x, self.d_logits.ptr, m, stream);
        cuda_ops::rad_cuda_argmax_f16(
            self.d_logits.ptr,
            self.d_arg_vals.ptr,
            self.d_arg_ids.ptr,
            self.d_best_val.ptr,
            self.d_best_id.ptr,
            m,
            self.head.n as i32,
            stream,
        );
    }

    pub(crate) unsafe fn draft_head_proj(&self, x: *const c_void, y: *mut c_void, m: i32, stream: CudaStream) {
        if tune_draft_exact_head() {
            self.exl3_proj(x, &self.head, y, m, 0, stream);
            return;
        }
        if tune_draft_i2_rescore() && m >= 1 && m <= 64 && self.head.is_affine() && self.head.k == 5120 {
            if let Some((ref w_i2, ref s_i2, ref xq_buf, ref xsc_buf)) = self.head_i2 {
                cuda_ops::rad_cuda_janght_dspark_head_i2_rescore_full_f16(
                    self.head.trellis.ptr,
                    self.head.suh.ptr,
                    self.head.svh.ptr,
                    w_i2.ptr,
                    s_i2.ptr,
                    x,
                    xq_buf.ptr,
                    xsc_buf.ptr,
                    y,
                    m,
                    self.head.n as i32,
                    self.head.k as i32,
                    self.head.affine_bits() as i32,
                    stream,
                );
                return;
            }
        }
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
            let want_i4 = !self.scoring_exact_mode && use_i4_for(w);
            if !want_i4 && w.mxfp8_n8k64 && (w.k & 63) == 0 && (w.n & 7) == 0 {
                cuda_ops::rad_cuda_janght_mxfp8_swz_gemm_f16(
                    x, w.trellis.ptr, w.suh.ptr, gate_in, y, m, w.k as i32, w.n as i32, 0, swiglu_limit, stream,
                );
                return;
            }
            let swz_ptr = w.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let (i4w_ptr, i4s_ptr, i4r_ptr) = if want_i4 || w.mxfp8_n8k64 {
                (
                    w.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w.i4_r.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null())
            };
            cuda_ops::rad_cuda_janght_mxfp8_gemm_f16(
                x, w.trellis.ptr, w.suh.ptr, swz_ptr, i4w_ptr, i4s_ptr, i4r_ptr,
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
            let want_i4 = !self.scoring_exact_mode && use_i4_for(w);
            if !want_i4 && w.mxfp8_n8k64 && (w.k & 63) == 0 && (w.n & 7) == 0 {
                cuda_ops::rad_cuda_janght_mxfp8_swz_gemm_f16(
                    x, w.trellis.ptr, w.suh.ptr, gate_in, y, m, w.k as i32, w.n as i32, 0, swiglu_limit, stream,
                );
                return;
            }
            let swz_ptr = w.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let (i4w_ptr, i4s_ptr, i4r_ptr) = if want_i4 || w.mxfp8_n8k64 {
                (
                    w.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w.i4_r.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null())
            };
            cuda_ops::rad_cuda_janght_mxfp8_gemm_f16(
                x, w.trellis.ptr, w.suh.ptr, swz_ptr, i4w_ptr, i4s_ptr, i4r_ptr,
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
        if !self.scoring_exact_mode && prequant_i8 && m <= 48 && lw.shared_w1.is_mxfp8() && lw.shared_w3.is_mxfp8() && use_i4_for(&lw.shared_w1) && use_i4_for(&lw.shared_w3) {
            if let (Some(ref w1), Some(ref s1), Some(ref r1), Some(ref w3), Some(ref s3), Some(ref r3)) = (&lw.shared_w1.i4_w, &lw.shared_w1.i4_s, &lw.shared_w1.i4_r, &lw.shared_w3.i4_w, &lw.shared_w3.i4_s, &lw.shared_w3.i4_r) {
                if (lw.shared_w1.k & 127) == 0 && (lw.shared_w1.n & 7) == 0 {
                    cuda_ops::rad_cuda_janght_mxfp8_dual_swiglu_prequant_i8_f16(
                        w1.ptr, s1.ptr, r1.ptr, w3.ptr, s3.ptr, r3.ptr, y, m, lw.shared_w1.k as i32, lw.shared_w1.n as i32, swiglu_limit, stream,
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
        if !self.scoring_exact_mode && prequant_i8 && m <= 48 && lw.wq_a.is_mxfp8() && lw.wkv.is_mxfp8() && lw.wq_a.k == lw.wkv.k && use_i4_for(&lw.wq_a) && use_i4_for(&lw.wkv) {
            if let (Some(ref w1), Some(ref s1), Some(ref r1), Some(ref w2), Some(ref s2), Some(ref r2)) = (&lw.wq_a.i4_w, &lw.wq_a.i4_s, &lw.wq_a.i4_r, &lw.wkv.i4_w, &lw.wkv.i4_s, &lw.wkv.i4_r) {
                if (lw.wq_a.k & 127) == 0 && (lw.wq_a.n & 7) == 0 && (lw.wkv.n & 7) == 0 {
                    cuda_ops::rad_cuda_janght_mxfp8_dual_proj_prequant_i8_f16(
                        w1.ptr, s1.ptr, r1.ptr, q_out, lw.wq_a.n as i32,
                        w2.ptr, s2.ptr, r2.ptr, kv_out, lw.wkv.n as i32,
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
            let u1 = !self.scoring_exact_mode && use_i4_for(w1);
            let u3 = !self.scoring_exact_mode && use_i4_for(w3);
            if !u1 && !u3 && w1.mxfp8_n8k64 && w3.mxfp8_n8k64 && (w1.k & 63) == 0 && (w1.n & 7) == 0 {
                cuda_ops::rad_cuda_janght_mxfp8_swz_dual_swiglu_f16(
                    x,
                    w1.trellis.ptr, w1.suh.ptr,
                    w3.trellis.ptr, w3.suh.ptr,
                    y, m, w1.k as i32, w1.n as i32, swiglu_limit, stream,
                );
                return;
            }
            let fp8_ok = !w1.mxfp8_n8k64 && !w3.mxfp8_n8k64 && w1.trellis.len >= w1.n * w1.k && w3.trellis.len >= w3.n * w3.k;
            if (u1 && u3) || (!u1 && !u3 && fp8_ok) {
                let swz1 = w1.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
                let swz3 = w3.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
                let (i4w1, i4s1, i4r1, i4w3, i4s3, i4r3) = if u1 && u3 {
                    (
                        w1.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                        w1.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                        w1.i4_r.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                        w3.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                        w3.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                        w3.i4_r.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    )
                } else {
                    (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null())
                };
                cuda_ops::rad_cuda_janght_mxfp8_dual_swiglu_f16(
                    x,
                    w1.trellis.ptr, w1.suh.ptr, swz1, i4w1, i4s1, i4r1,
                    w3.trellis.ptr, w3.suh.ptr, swz3, i4w3, i4s3, i4r3,
                    y, m, w1.k as i32, w1.n as i32, swiglu_limit, stream,
                );
                return;
            }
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
            let u1 = !self.scoring_exact_mode && use_i4_for(w1);
            let u2 = !self.scoring_exact_mode && use_i4_for(w2);
            let fp8_ok = !w1.mxfp8_n8k64 && !w2.mxfp8_n8k64 && w1.trellis.len >= w1.n * w1.k && w2.trellis.len >= w2.n * w2.k;
            if !((u1 && u2) || (!u1 && !u2 && fp8_ok)) {
                return false;
            }
            let swz1 = w1.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let swz2 = w2.mxfp8_swz.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());
            let (i4w1, i4s1, i4r1, i4w2, i4s2, i4r2) = if u1 && u2 {
                (
                    w1.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w1.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w1.i4_r.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w2.i4_w.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w2.i4_s.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                    w2.i4_r.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null())
            };
            cuda_ops::rad_cuda_janght_mxfp8_dual_proj_f16(
                x,
                w1.trellis.ptr, w1.suh.ptr, swz1, i4w1, i4s1, i4r1, q_out, w1.n as i32,
                w2.trellis.ptr, w2.suh.ptr, swz2, i4w2, i4s2, i4r2, kv_out, w2.n as i32,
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
        self.moe_route_layer_prequant(lw, mi, n_experts, top_k, scaling_factor, eff_top_p, keep_first, false, stream);
    }

    pub(crate) unsafe fn moe_route_layer_prequant(
        &self,
        lw: &LayerWeights,
        mi: i32,
        n_experts: i32,
        top_k: i32,
        scaling_factor: f32,
        eff_top_p: f32,
        keep_first: i32,
        prequant_row_i8: bool,
        stream: CudaStream,
    ) {
        self.moe_route_layer_prequant_ptr(
            self.d_normed.ptr,
            lw,
            mi,
            n_experts,
            top_k,
            scaling_factor,
            eff_top_p,
            keep_first,
            prequant_row_i8,
            stream,
        );
    }

    pub(crate) unsafe fn moe_route_layer_prequant_ptr(
        &self,
        x_normed: *const c_void,
        lw: &LayerWeights,
        mi: i32,
        n_experts: i32,
        top_k: i32,
        scaling_factor: f32,
        eff_top_p: f32,
        keep_first: i32,
        prequant_row_i8: bool,
        stream: CudaStream,
    ) {
        self.moe_route_layer_prequant_ptrs(
            x_normed,
            self.d_topk_ids.ptr,
            self.d_topk_weights.ptr,
            lw,
            mi,
            n_experts,
            top_k,
            scaling_factor,
            eff_top_p,
            keep_first,
            prequant_row_i8,
            stream,
        );
    }

    pub(crate) unsafe fn moe_route_layer_prequant_ptrs(
        &self,
        x_normed: *const c_void,
        topk_ids_dst: *mut c_void,
        topk_wts_dst: *mut c_void,
        lw: &LayerWeights,
        mi: i32,
        n_experts: i32,
        top_k: i32,
        scaling_factor: f32,
        eff_top_p: f32,
        keep_first: i32,
        prequant_row_i8: bool,
        stream: CudaStream,
    ) {
        let d = self.cfg.text_config.hidden_size as i32;
        if !self.use_exact_router_mhc() && mi <= 48 {
            if let (Some(ref wi8), Some(ref si8)) = (&lw.gate_w_i8, &lw.gate_s_i8) {
                cuda_ops::rad_cuda_moe_route_i8_tc_topp_prequant(
                    x_normed,
                    wi8.ptr,
                    si8.ptr,
                    lw.gate_bias.ptr,
                    self.d_gate_raw.ptr,
                    self.d_gate_sel.ptr,
                    topk_ids_dst,
                    topk_wts_dst,
                    mi,
                    n_experts,
                    d,
                    top_k,
                    scaling_factor,
                    eff_top_p,
                    keep_first,
                    if prequant_row_i8 { 1 } else { 0 },
                    stream,
                );
                return;
            }
        }
        cuda_ops::rad_cuda_moe_route_sqrtsoftplus_topp(
            x_normed,
            lw.gate_w.ptr,
            lw.gate_bias.ptr,
            self.d_gate_raw.ptr,
            self.d_gate_sel.ptr,
            topk_ids_dst,
            topk_wts_dst,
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
        if !self.scoring_exact_mode && mi <= 48 && wq_b.is_mxfp8() && (wq_b.k & 127) == 0 && (wq_b.n & 7) == 0 && use_i4_for(wq_b) {
            if let (Some(ref wi4), Some(ref si4), Some(ref ri4)) = (&wq_b.i4_w, &wq_b.i4_s, &wq_b.i4_r) {
                cuda_ops::rad_cuda_rms_norm_bf16w_i8_f16(q_in, norm_w, self.d_q_normed.ptr, mi, wq_b.k as i32, eps, stream);
                cuda_ops::rad_cuda_janght_mxfp8_gemm_prequant_i8_f16(
                    wi4.ptr, si4.ptr, ri4.ptr, std::ptr::null(), q_out, mi, wq_b.k as i32, wq_b.n as i32, 0, 0.0f32, stream,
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

    pub(crate) unsafe fn q_norm_and_proj_rope(
        &self,
        q_in: *const c_void,
        norm_w: *const c_void,
        wq_b: &Exl3Linear,
        q_out: *mut c_void,
        mi: i32,
        n_heads_local: i32,
        start_pos: i32,
        d_sp: *const i32,
        d_pos: *const i32,
        r_theta: f32,
        r_orig: i32,
        skip_q_rope: bool,
        rope_precomputed: bool,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let eps = tc.rms_norm_eps;
        if !skip_q_rope
            && mi <= 48
            && tc.head_dim == 512
            && tc.qk_rope_head_dim == 64
            && wq_b.is_mxfp8()
            && (wq_b.k & 127) == 0
            && (wq_b.n & 7) == 0
            && !self.scoring_exact_mode
            && use_i4_for(wq_b)
        {
            if let (Some(ref wi4), Some(ref si4), Some(ref ri4)) = (&wq_b.i4_w, &wq_b.i4_s, &wq_b.i4_r) {
                cuda_ops::rad_cuda_rms_norm_bf16w_i8_f16(q_in, norm_w, self.d_q_normed.ptr, mi, wq_b.k as i32, eps, stream);
                let rope_dim_arg = if rope_precomputed {
                    -(tc.qk_rope_head_dim as i32)
                } else {
                    tc.qk_rope_head_dim as i32
                };
                cuda_ops::rad_cuda_janght_wq_b_rope_prequant_i8_f16(
                    wi4.ptr,
                    si4.ptr,
                    ri4.ptr,
                    q_out,
                    mi,
                    wq_b.k as i32,
                    wq_b.n as i32,
                    start_pos,
                    d_sp,
                    d_pos,
                    rope_dim_arg,
                    r_theta,
                    r_orig,
                    1.0f32,
                    stream,
                );
                return;
            }
        }
        self.q_norm_and_proj(q_in, norm_w, wq_b, q_out, mi, stream);
        if skip_q_rope {
            return;
        }
        if !d_pos.is_null() {
            cuda_ops::rad_cuda_rope_yarn_multi_f16(
                q_out,
                std::ptr::null_mut(),
                mi,
                n_heads_local,
                0,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                d_pos,
                r_theta,
                r_orig,
                1.0f32,
                stream,
            );
        } else {
            cuda_ops::rad_cuda_rope_yarn_f16(
                q_out,
                std::ptr::null_mut(),
                mi,
                n_heads_local,
                0,
                tc.head_dim as i32,
                tc.qk_rope_head_dim as i32,
                start_pos,
                d_sp,
                r_theta,
                r_orig,
                1.0f32,
                stream,
            );
        }
    }

    pub(crate) unsafe fn wo_ab_proj(&self, lw: &LayerWeights, branch_dst: *mut c_void, mi: i32, stream: CudaStream) {
        let groups_local = lw.wo_a_slices.len() as i32;
        let s0 = &lw.wo_a_slices[0];
        let u_s0 = !self.scoring_exact_mode && use_i4_for(s0);
        let u_wob = !self.scoring_exact_mode && use_i4_for(&lw.wo_b);
        if s0.is_mxfp8()
            && lw.wo_b.is_mxfp8()
            && !u_s0
            && !u_wob
            && s0.mxfp8_n8k64
            && lw.wo_b.mxfp8_n8k64
            && (s0.k & 63) == 0
            && (s0.n & 31) == 0
            && (((groups_local as usize) * s0.n) & 63) == 0
            && (lw.wo_b.n & 7) == 0
            && groups_local <= 8
            && !lw.wo_a_mxfp8_w.is_empty()
        {
            cuda_ops::rad_cuda_janght_mxfp8_swz_wo_ab_f16(
                self.ptr_attn_out(),
                lw.wo_a_mxfp8_w.as_ptr(),
                lw.wo_a_mxfp8_sc.as_ptr(),
                lw.wo_b.trellis.ptr,
                lw.wo_b.suh.ptr,
                branch_dst,
                mi,
                groups_local,
                s0.k as i32,
                s0.n as i32,
                lw.wo_b.n as i32,
                stream,
            );
            return;
        }
        if mi <= 48
            && s0.is_mxfp8()
            && lw.wo_b.is_mxfp8()
            && u_s0
            && u_wob
            && (s0.k & 127) == 0
            && (s0.n & 63) == 0
            && (lw.wo_b.n & 7) == 0
            && groups_local <= 8
            && !lw.wo_a_mxfp8_i4w.is_empty()
            && !lw.wo_a_mxfp8_i4w[0].is_null()
            && !lw.wo_a_mxfp8_i4s[0].is_null()
            && !lw.wo_a_mxfp8_i4r[0].is_null()
        {
            if let (Some(ref bw), Some(ref bs), Some(ref br)) = (&lw.wo_b.i4_w, &lw.wo_b.i4_s, &lw.wo_b.i4_r) {
                cuda_ops::rad_cuda_janght_wo_ab_i4_f16(
                    self.ptr_attn_out(),
                    lw.wo_a_mxfp8_i4w.as_ptr(),
                    lw.wo_a_mxfp8_i4s.as_ptr(),
                    lw.wo_a_mxfp8_i4r.as_ptr(),
                    bw.ptr,
                    bs.ptr,
                    br.ptr,
                    branch_dst,
                    mi,
                    groups_local,
                    s0.k as i32,
                    s0.n as i32,
                    lw.wo_b.n as i32,
                    stream,
                );
                return;
            }
        }
        let fuse_rot = mi < 128 && !s0.is_fp8() && !s0.is_mxfp8() && !lw.wo_b.is_fp8() && !lw.wo_b.is_mxfp8() && !lw.wo_b.is_f16() && (s0.n % 128) == 0;
        if s0.is_mxfp8() {
            let (i4w_arr, i4s_arr, i4r_arr) = if u_s0 || s0.mxfp8_n8k64 || s0.trellis.len < s0.n * s0.k {
                (lw.wo_a_mxfp8_i4w.as_ptr(), lw.wo_a_mxfp8_i4s.as_ptr(), lw.wo_a_mxfp8_i4r.as_ptr())
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null())
            };
            cuda_ops::rad_cuda_janght_mxfp8_batched_group_f16(
                self.ptr_attn_out(),
                lw.wo_a_mxfp8_w.as_ptr(),
                lw.wo_a_mxfp8_sc.as_ptr(),
                lw.wo_a_mxfp8_swz.as_ptr(),
                i4w_arr,
                i4s_arr,
                i4r_arr,
                self.d_z_scratch.ptr,
                self.ptr_wo_mid(),
                mi,
                groups_local,
                s0.k as i32,
                s0.n as i32,
                stream,
            );
        } else if s0.is_fp8() {
            let scratch = if (lw.wo_a_slices.len() * s0.k * s0.n) <= 33_554_432 { self.d_z_scratch.ptr } else { std::ptr::null_mut() };
            cuda_ops::rad_cuda_fp8_ue8m0_batched_group_f16(
                self.ptr_attn_out(), lw.d_wo_a_trel.ptr as *const *const c_void, lw.d_wo_a_suh.ptr as *const *const c_void,
                scratch, self.ptr_wo_mid(),
                mi, groups_local, s0.k as i32, s0.n as i32, stream,
            );
        } else if mi >= 128 && (s0.k % 128) == 0 && (s0.n % 128) == 0 {
            cuda_ops::rad_cuda_exl3_batched_group_cublas_f16(
                self.ptr_attn_out(),
                lw.d_wo_a_trel.ptr as *const *const c_void,
                lw.d_wo_a_suh.ptr as *const *const c_void,
                lw.d_wo_a_svh.ptr as *const *const c_void,
                self.d_z_scratch.ptr,
                self.ptr_wo_mid(),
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
                self.ptr_attn_out(),
                lw.d_wo_a_trel.ptr as *const *const c_void,
                lw.d_wo_a_suh.ptr as *const *const c_void,
                lw.d_wo_a_svh.ptr as *const *const c_void,
                if fuse_rot { lw.wo_b.suh_or_null() } else { std::ptr::null() },
                self.d_z_scratch.ptr,
                self.ptr_wo_mid(),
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
            self.exl3_proj_prerot(self.ptr_wo_mid(), &lw.wo_b, branch_dst, mi, 0, stream);
        } else {
            self.exl3_proj(self.ptr_wo_mid(), &lw.wo_b, branch_dst, mi, 0, stream);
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
        self.moe_experts_and_combine_prepped(lw, tk, mi, join_aux, false, branch_dst, stream);
    }

    pub(crate) unsafe fn moe_experts_and_combine_prepped(
        &self,
        lw: &LayerWeights,
        tk: i32,
        mi: i32,
        join_aux: bool,
        prep_done: bool,
        branch_dst: *mut c_void,
        stream: CudaStream,
    ) {
        self.moe_experts_and_combine_prepped_ptr(self.d_normed.ptr, lw, tk, mi, join_aux, prep_done, branch_dst, stream);
    }

    pub(crate) unsafe fn moe_experts_and_combine_prepped_ptr(
        &self,
        x_normed: *const c_void,
        lw: &LayerWeights,
        tk: i32,
        mi: i32,
        join_aux: bool,
        prep_done: bool,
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
            let mut g_nout_flags = jm.g_nout as i32;
            if jm.g_ocol_uniform {
                g_nout_flags |= 1 << 30;
            }
            if prep_done {
                g_nout_flags |= 1 << 29;
            }
            cuda_ops::rad_cuda_janght_moe_forward_ev_f16(
                x_normed,
                self.d_topk_ids.ptr as *const i32,
                self.d_topk_weights.ptr as *const f32,
                self.d_shared_out.ptr as *const c_void,
                self.d_moe_gate.ptr,
                self.d_moe_act.ptr,
                self.ptr_moe_outs(),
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
                g_nout_flags,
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
        self.moe_experts_proj_ptr(x_normed, lw, tk, mi, stream);
        if join_aux {
            self.aux_stream.join(stream);
        }
        cuda_ops::rad_cuda_moe_weighted_sum_f16(
            self.ptr_moe_outs(),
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

    #[allow(dead_code)]
    pub(crate) unsafe fn moe_experts_proj(&self, lw: &LayerWeights, tk: i32, mi: i32, stream: CudaStream) {
        self.moe_experts_proj_ptr(self.d_normed.ptr, lw, tk, mi, stream);
    }

    pub(crate) unsafe fn moe_experts_proj_ptr(&self, x_normed: *const c_void, lw: &LayerWeights, tk: i32, mi: i32, stream: CudaStream) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size as i32;
        let inter = lw.w1_slab.n_dim as i32;
        let exp_start = lw.expert_start as i32;
        let n_local = lw.n_local_experts as i32;
        if lw.w1_slab.bits == 1 {
            cuda_ops::rad_cuda_fp4_ue8m0_moe_w13_f16(
                x_normed,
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
                self.ptr_moe_outs(),
                tk, mi, inter, d, exp_start, n_local, stream,
            );
        } else {
            let bits = lw.w1_slab.bits as i32;
            let bits2 = lw.w2_slab.bits as i32;
            let bits3 = lw.w3_slab.bits as i32;
            cuda_ops::rad_cuda_exl3_moe_mma_w13_f16(
                x_normed,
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
                self.ptr_moe_outs(),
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
                self.ptr_moe_outs(),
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
        row_off: usize,
        skip_q_rope: bool,
        rope_precomputed: bool,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let n_heads_local = tc.num_attention_heads / self.world;
        let lw = &self.layers[l];
        let aux = self.aux_stream.stream;
        let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
        let streams_ptr = (self.d_streams.ptr as *mut u8).add(row_off * 4 * d * 2) as *mut c_void;
        let normed_ptr = (self.d_normed.ptr as *mut u8).add(row_off * d * 2) as *mut c_void;
        let h_coeff_ptr = (self.d_h_coeff.ptr as *mut u8).add(row_off * 24 * 4) as *mut c_void;
        let pre_a_ptr = (self.d_pre_a.ptr as *mut u8).add(row_off * 4 * 4) as *mut c_void;
        let pre_b_ptr = (self.d_pre_b.ptr as *mut u8).add(row_off * 4 * 4) as *mut c_void;
        if l > 0 && !has_engram {
            let dual_ok = self.qkv_a_dual_proj_prequant(normed_ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, prequant_i8, stream);
            self.aux_stream.fork(stream);
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tap_slot_before_layer(l, &tc.dspark_target_layer_ids) {
                    let taps_ptr = (mtp.d_taps_f16.ptr as *mut u8).add(row_off * 3 * d * 2) as *mut c_void;
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        streams_ptr,
                        taps_ptr,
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
                        streams_ptr,
                        lw.hc_attn_fn.ptr,
                        self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                        lw.hc_attn_fn_sc.ptr,
                        lw.hc_attn_base.ptr,
                        lw.hc_attn_scale.ptr,
                        h_coeff_ptr,
                        pre_a_ptr,
                        mi,
                        d as i32,
                        tc.rms_norm_eps,
                        tc.hc_eps,
                        aux,
                    );
                } else {
                    cuda_ops::rad_cuda_mhc_coeff_proj_only(
                        streams_ptr,
                        lw.hc_attn_fn.ptr,
                        self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                        lw.hc_attn_fn_sc.ptr,
                        lw.hc_attn_base.ptr,
                        lw.hc_attn_scale.ptr,
                        h_coeff_ptr,
                        pre_a_ptr,
                        mi,
                        d as i32,
                        tc.rms_norm_eps,
                        tc.hc_eps,
                        aux,
                    );
                }
            }
            if !dual_ok {
                self.exl3_proj_aux(normed_ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            }
            let k_ptr = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.layer_raw_base(l) * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                self.d_kv.ptr, lw.kv_norm.ptr, k_ptr,
                mi, start_pos, d_sp, Self::layer_sw_ring(l) as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                r_theta, r_orig, tc.rms_norm_eps, aux,
            );
            if !dual_ok {
                self.exl3_proj(normed_ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            self.q_norm_and_proj_rope(
                self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(),
                mi, n_heads_local as i32, start_pos, d_sp, std::ptr::null(), r_theta, r_orig, skip_q_rope, rope_precomputed, stream,
            );
            self.aux_stream.join(stream);
        } else {
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tap_slot_before_layer(l, &tc.dspark_target_layer_ids) {
                    let taps_ptr = (mtp.d_taps_f16.ptr as *mut u8).add(row_off * 3 * d * 2) as *mut c_void;
                    cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                        streams_ptr,
                        taps_ptr,
                        mi,
                        d as i32,
                        (3 * d) as i32,
                        (slot * d) as i32,
                        stream,
                    );
                }
            }
            let prev_pre = if l == 0 { std::ptr::null() } else { pre_b_ptr as *const c_void };
            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(
                streams_ptr,
                lw.hc_attn_fn.ptr,
                self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                lw.hc_attn_fn_sc.ptr,
                lw.hc_attn_base.ptr,
                lw.hc_attn_scale.ptr,
                prev_pre,
                lw.attn_norm.ptr,
                h_coeff_ptr,
                pre_a_ptr,
                normed_ptr,
                mi,
                d as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                stream,
            );
            let dual_ok = self.qkv_a_dual_proj(normed_ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, stream);
            self.aux_stream.fork(stream);
            if !dual_ok {
                self.exl3_proj_aux(normed_ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
            }
            let k_ptr = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.layer_raw_base(l) * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                self.d_kv.ptr, lw.kv_norm.ptr, k_ptr,
                mi, start_pos, d_sp, Self::layer_sw_ring(l) as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                r_theta, r_orig, tc.rms_norm_eps, aux,
            );
            if !dual_ok {
                self.exl3_proj(normed_ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            self.q_norm_and_proj_rope(
                self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(),
                mi, n_heads_local as i32, start_pos, d_sp, std::ptr::null(), r_theta, r_orig, skip_q_rope, rope_precomputed, stream,
            );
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
        rope_precomputed: bool,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let n_heads_local = tc.num_attention_heads / self.world;
        let lw = &self.layers[l];
        let aux = self.aux_stream.stream;
        let pre_normed = l > 0 && !self.engram_layers.iter().any(|e| e.layer_id == l);
        let d_tree_pos = self.d_multi_pos.ptr as *const i32;
        let d_tree_base_sw = self.d_multi_bases.ptr as *const i32;
        let sw_ring = Self::layer_sw_ring(l);
        let sw_ring_i = sw_ring as i32;
        let use_tree_fused = mi <= 32 && sw_ring == SW_SLOT_RING;
        if pre_normed {
            let dual_ok = self.qkv_a_dual_proj_prequant(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, prequant_i8, stream);
            self.aux_stream.fork(stream);
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tap_slot_before_layer(l, &tc.dspark_target_layer_ids) {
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
                    self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                    lw.hc_attn_fn_sc.ptr,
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
                    self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                    lw.hc_attn_fn_sc.ptr,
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
            let k_ptr = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.layer_raw_base(l) * tc.head_dim * 2) as *mut c_void;
            if use_tree_fused {
                cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                    self.d_kv.ptr, lw.kv_norm.ptr, k_ptr, mi,
                    d_tree_base_sw, d_tree_pos, sw_ring_i, sw_ring_i,
                    tc.head_dim as i32, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, aux,
                );
            } else {
                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                cuda_ops::rad_cuda_rope_yarn_tree_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, aux);
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, k_ptr, k_ptr, mi, start_pos, d_sp, sw_ring_i, tc.head_dim as i32, aux);
            }
            if !dual_ok {
                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            if use_tree_fused {
                self.q_norm_and_proj_rope(
                    self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(),
                    mi, n_heads_local as i32, start_pos, std::ptr::null(), d_tree_pos, r_theta, r_orig, false, rope_precomputed, stream,
                );
            } else {
                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), mi, stream);
                cuda_ops::rad_cuda_rope_yarn_tree_f16(self.ptr_q(), std::ptr::null_mut(), mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, stream);
            }
            self.aux_stream.join(stream);
        } else {
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tap_slot_before_layer(l, &tc.dspark_target_layer_ids) {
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
                self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                lw.hc_attn_fn_sc.ptr,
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
            let k_ptr = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.layer_raw_base(l) * tc.head_dim * 2) as *mut c_void;
            if use_tree_fused {
                cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                    self.d_kv.ptr, lw.kv_norm.ptr, k_ptr, mi,
                    d_tree_base_sw, d_tree_pos, sw_ring_i, sw_ring_i,
                    tc.head_dim as i32, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, aux,
                );
            } else {
                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                cuda_ops::rad_cuda_rope_yarn_tree_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, aux);
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, k_ptr, k_ptr, mi, start_pos, d_sp, sw_ring_i, tc.head_dim as i32, aux);
            }
            if !dual_ok {
                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
            }
            if use_tree_fused {
                self.q_norm_and_proj_rope(
                    self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(),
                    mi, n_heads_local as i32, start_pos, std::ptr::null(), d_tree_pos, r_theta, r_orig, false, rope_precomputed, stream,
                );
            } else {
                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), mi, stream);
                cuda_ops::rad_cuda_rope_yarn_tree_f16(self.ptr_q(), std::ptr::null_mut(), mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, stream);
            }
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
        use_dsa: bool,
        n_comp_grid: i32,
        rope_precomputed: bool,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let mi = m as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let lw = &self.layers[l];
        let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
        let fuse_attn_i8 = !self.use_exact_router_mhc()
            && prev_mix.is_some()
            && mi <= 32
            && (d & 31) == 0
            && l > 0
            && !has_engram
            && lw.wq_a.is_mxfp8()
            && use_i4_for(&lw.wq_a)
            && lw.wkv.is_mxfp8()
            && use_i4_for(&lw.wkv);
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
        self.enqueue_qkv_proj_tree(l, mi, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, fuse_attn_i8, fuse_attn_i8, rope_precomputed, stream);
        if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == l) {
            let ratio = self.comp_slots[cs_idx].weights.ratio;
            let raw_off = self.comp_raw_base() * tc.head_dim * 2;
            let cmp_off = (self.kv_slot_base / ratio) * tc.head_dim * 2;
            let cmp_dst = (self.comp_slots[cs_idx].comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
            self.exl3_proj(self.d_normed.ptr, &self.comp_slots[cs_idx].weights.wkv, self.d_kv.ptr, mi, 0, stream);
            if ratio == 1 {
                if mi <= 32 {
                    let d_tree_pos = self.d_multi_pos.ptr as *const i32;
                    let d_tree_base_ctx = (self.d_multi_bases.ptr as *const u8).add(32 * 4) as *const i32;
                    let ctx_i = self.kv_slot_ctx as i32;
                    cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                        self.d_kv.ptr, self.comp_slots[cs_idx].weights.norm.ptr, cmp_dst, mi,
                        d_tree_base_ctx, d_tree_pos, ctx_i, ctx_i,
                        tc.head_dim as i32, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, stream,
                    );
                } else {
                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, self.comp_slots[cs_idx].weights.norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
                    cuda_ops::rad_cuda_rope_yarn_tree_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, r_theta, r_orig, 1.0f32, stream);
                    cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, cmp_dst, cmp_dst, mi, start_pos, d_sp, self.kv_slot_ctx as i32, tc.head_dim as i32, stream);
                }
            } else if let (Some(ref rk), Some(ref wg), Some(ref rg)) = (&self.comp_slots[cs_idx].raw_kv, &self.comp_slots[cs_idx].weights.wgate, &self.comp_slots[cs_idx].raw_gate) {
                let raw_dst = (rk.ptr as *mut u8).add(raw_off) as *mut c_void;
                let rg_dst = (rg.ptr as *mut u8).add(raw_off) as *mut c_void;
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, raw_dst, raw_dst, mi, start_pos, d_sp, COMP_RAW_RING as i32, tc.head_dim as i32, stream);
                self.exl3_proj(self.d_normed.ptr, wg, self.d_kv.ptr, mi, 0, stream);
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, rg_dst, rg_dst, mi, start_pos, d_sp, COMP_RAW_RING as i32, tc.head_dim as i32, stream);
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
                        COMP_RAW_RING as i32,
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
                let idx_k_off = (self.kv_slot_base / (comp_ratio as usize)) * 144;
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
                        cuda_ops::rad_cuda_idx_k_quant_scatter_f16(self.d_idx_k_tmp.ptr, kc_slot, start_pos, d_sp, mi, idx_slot_cap, stream);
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
                if use_dsa {
                    if let Some(k_ptr_base) = self.idx_slots.iter().rfind(|s| s.layer_id <= l && s.k_cache.is_some()).and_then(|s| s.k_cache.as_ref()).map(|b| b.ptr) {
                        let k_ptr_idx = (k_ptr_base as *const u8).add(idx_k_off) as *const c_void;
                        self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &islot.weights.wq_b, self.d_idx_q.ptr, mi, stream);
                        cuda_ops::rad_cuda_rope_yarn_tree_f16(
                            self.d_idx_q.ptr,
                            std::ptr::null_mut(),
                            mi,
                            tc.index_n_heads as i32,
                            0,
                            tc.index_head_dim as i32,
                            tc.qk_rope_head_dim as i32,
                            start_pos,
                            d_sp,
                            main_len,
                            fork_depth,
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
                        let cand_ptr = self
                            .d_idx_cand_blks
                            .as_ref()
                            .map(|b| b.ptr)
                            .unwrap_or(std::ptr::null_mut());
                        let cand_ok = !cand_ptr.is_null() && cand_topk > 0 && comp_ratio == 1 && n_comp_grid > cand_keys && m <= MAX_DEC_PREFILL;
                        let cand_mode = if !cand_ok {
                            0
                        } else if l == tc.candidate_source_layer_id {
                            1
                        } else if l > tc.candidate_source_layer_id {
                            2
                        } else {
                            0
                        };
                        let score_stride = if d_sp.is_null() && n_comp_grid > 0 {
                            ((n_comp_grid + 15) & !15).max(512).min((self.max_ctx as i32).max(512))
                        } else {
                            self.max_ctx as i32
                        };
                        let idx_row_blk = 16i32.min(mi).max(1);
                        let mut off = 0i32;
                        while off < mi {
                            let nr = (mi - off).min(idx_row_blk);
                            cuda_ops::rad_cuda_idx_score_topk512_range_f16(
                                self.d_idx_q.ptr,
                                k_ptr_idx,
                                self.d_idx_w.ptr,
                                self.d_idx_scores.ptr,
                                self.d_idx_topk.ptr,
                                cand_ptr,
                                cand_mode,
                                cand_topk,
                                off,
                                nr,
                                start_pos,
                                d_sp,
                                self.kv_slot_ctx as i32,
                                comp_ratio,
                                n_comp_grid,
                                score_stride,
                                tc.index_topk as i32,
                                stream,
                            );
                            off += nr;
                        }
                    }
                }
            }
        }
        let k_ptr = (self.kv_caches[l].k_cache.ptr as *const u8).add(self.layer_raw_base(l) * tc.head_dim * 2) as *const c_void;
        let topk_ptr = if use_dsa && is_comp && !comp_ptr.is_null() {
            self.d_idx_topk.ptr as *const c_void
        } else {
            std::ptr::null()
        };
        let topk_arg = if !topk_ptr.is_null() { tc.index_topk as i32 } else { 0 };
        cuda_ops::rad_cuda_mqa_attn_sink_causal_tree_f16(
            self.ptr_q(),
            k_ptr,
            comp_ptr,
            topk_ptr,
            sink_ptr,
            self.ptr_attn_out(),
            mi,
            n_heads_local as i32,
            start_pos,
            d_sp,
            main_len,
            fork_depth,
            self.kv_slot_ctx as i32,
            Self::layer_sw_ring(l) as i32,
            sw,
            comp_ratio,
            topk_arg,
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
        row_off: usize,
        skip_comp_idx_k_write: bool,
        rope_precomputed: bool,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let mi = m as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let lw = &self.layers[l];
        let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
        let streams_ptr = (self.d_streams.ptr as *mut u8).add(row_off * 4 * d * 2) as *mut c_void;
        let normed_ptr = (self.d_normed.ptr as *mut u8).add(row_off * d * 2) as *mut c_void;
        let h_coeff_ptr = (self.d_h_coeff.ptr as *mut u8).add(row_off * 24 * 4) as *mut c_void;
        let pre_a_ptr = (self.d_pre_a.ptr as *mut u8).add(row_off * 4 * 4) as *mut c_void;
        let pre_b_ptr = (self.d_pre_b.ptr as *mut u8).add(row_off * 4 * 4) as *mut c_void;
        let idx_topk_ptr = (self.d_idx_topk.ptr as *mut u8).add(row_off * tc.index_topk.max(1) * 4) as *mut c_void;
        let fuse_attn_i8 = !self.use_exact_router_mhc()
            && prev_mix.is_some()
            && mi <= 48
            && (d & 31) == 0
            && l > 0
            && !has_engram
            && lw.wq_a.is_mxfp8()
            && use_i4_for(&lw.wq_a)
            && lw.wkv.is_mxfp8()
            && use_i4_for(&lw.wkv);
        if let Some((b_self_p, b_peer_p)) = prev_mix {
            if fuse_attn_i8 {
                cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                    streams_ptr,
                    b_self_p,
                    b_peer_p,
                    h_coeff_ptr as *const f32,
                    pre_b_ptr,
                    lw.attn_norm.ptr,
                    normed_ptr,
                    pre_a_ptr,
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
                    streams_ptr,
                    b_self_p,
                    b_peer_p,
                    h_coeff_ptr as *const f32,
                    pre_b_ptr,
                    lw.attn_norm.ptr,
                    normed_ptr,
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
        let fused_fp8_woa = !env_no_fused_fp8_woa()
            && m >= 128
            && (m & 15) == 0
            && d_sp.is_null()
            && tc.head_dim == 512
            && (n_heads_local % 16) == 0
            && lw.wo_a_slices[0].is_mxfp8()
            && lw.wo_a_slices[0].k == 4096
            && !lw.wo_a_mxfp8_swz.is_empty()
            && !lw.wo_a_mxfp8_swz[0].is_null();
        let fuse_q_rope = fused_fp8_woa && mqa_fused_q_rope_enabled();
        self.enqueue_qkv_proj(l, mi, start_pos, d_sp, r_theta, r_orig, fuse_attn_i8, fuse_attn_i8, row_off, fuse_q_rope, rope_precomputed, stream);
        if !skip_comp_idx_k_write {
        if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == l) {
            let ratio = self.comp_slots[cs_idx].weights.ratio;
            let raw_off = self.comp_raw_base() * tc.head_dim * 2;
            let cmp_off = (self.kv_slot_base / ratio) * tc.head_dim * 2;
            let cmp_dst = (self.comp_slots[cs_idx].comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
            self.exl3_proj(normed_ptr, &self.comp_slots[cs_idx].weights.wkv, self.d_kv.ptr, mi, 0, stream);
            if ratio == 1 {
                cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                    self.d_kv.ptr, self.comp_slots[cs_idx].weights.norm.ptr, cmp_dst,
                    mi, start_pos, d_sp, self.kv_slot_ctx as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                    r_theta, r_orig, tc.rms_norm_eps, stream,
                );
            } else if let (Some(ref rk), Some(ref wg), Some(ref rg)) = (&self.comp_slots[cs_idx].raw_kv, &self.comp_slots[cs_idx].weights.wgate, &self.comp_slots[cs_idx].raw_gate) {
                let raw_dst = (rk.ptr as *mut u8).add(raw_off) as *mut c_void;
                let rg_dst = (rg.ptr as *mut u8).add(raw_off) as *mut c_void;
                if m > COMP_RAW_RING - 16 && d_sp.is_null() {
                    let row_bytes = tc.head_dim * 2;
                    let sp_u = start_pos as usize;
                    let prior_carry = sp_u % ratio;
                    if prior_carry > 0 {
                        let _ = copy_ring_rows_d2d(raw_dst as *const c_void, COMP_RAW_RING, self.d_comp_raw_kv_tmp.ptr, ENC_SCRATCH_RING, sp_u - prior_carry, prior_carry, row_bytes, stream);
                        let _ = copy_ring_rows_d2d(rg_dst as *const c_void, COMP_RAW_RING, self.d_comp_raw_gate_tmp.ptr, ENC_SCRATCH_RING, sp_u - prior_carry, prior_carry, row_bytes, stream);
                    }
                    cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, self.d_comp_raw_kv_tmp.ptr, self.d_comp_raw_kv_tmp.ptr, mi, start_pos, std::ptr::null(), ENC_SCRATCH_RING as i32, tc.head_dim as i32, stream);
                    self.exl3_proj(normed_ptr, wg, self.d_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, self.d_comp_raw_gate_tmp.ptr, self.d_comp_raw_gate_tmp.ptr, mi, start_pos, std::ptr::null(), ENC_SCRATCH_RING as i32, tc.head_dim as i32, stream);
                    let c_start = start_pos / 2;
                    let n_pairs = (start_pos + mi) / 2 - c_start;
                    if n_pairs > 0 {
                        cuda_ops::rad_cuda_csa2_compress_pair_f16(
                            self.d_comp_raw_kv_tmp.ptr,
                            self.d_comp_raw_gate_tmp.ptr,
                            self.comp_slots[cs_idx].weights.norm.ptr,
                            cmp_dst,
                            c_start,
                            n_pairs,
                            std::ptr::null(),
                            mi,
                            ENC_SCRATCH_RING as i32,
                            tc.head_dim as i32,
                            tc.qk_rope_head_dim as i32,
                            r_theta,
                            r_orig,
                            tc.rms_norm_eps,
                            stream,
                        );
                    }
                    let keep_c = m.min(COMP_RAW_RING);
                    let _ = copy_ring_rows_d2d(self.d_comp_raw_kv_tmp.ptr as *const c_void, ENC_SCRATCH_RING, raw_dst, COMP_RAW_RING, sp_u + m - keep_c, keep_c, row_bytes, stream);
                    let _ = copy_ring_rows_d2d(self.d_comp_raw_gate_tmp.ptr as *const c_void, ENC_SCRATCH_RING, rg_dst, COMP_RAW_RING, sp_u + m - keep_c, keep_c, row_bytes, stream);
                } else {
                    cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, raw_dst, raw_dst, mi, start_pos, d_sp, COMP_RAW_RING as i32, tc.head_dim as i32, stream);
                    self.exl3_proj(normed_ptr, wg, self.d_kv.ptr, mi, 0, stream);
                    cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, rg_dst, rg_dst, mi, start_pos, d_sp, COMP_RAW_RING as i32, tc.head_dim as i32, stream);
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
                            COMP_RAW_RING as i32,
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
                let idx_k_off = (self.kv_slot_base / (comp_ratio as usize)) * 144;
                let idx_slot_cap = (self.kv_slot_ctx / (comp_ratio as usize)).max(1) as i32;
                if !skip_comp_idx_k_write {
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
                }
                if use_dsa {
                    if let Some(k_ptr_base) = self.idx_slots.iter().rfind(|s| s.layer_id <= l && s.k_cache.is_some()).and_then(|s| s.k_cache.as_ref()).map(|b| b.ptr) {
                        let k_ptr = (k_ptr_base as *const u8).add(idx_k_off) as *const c_void;
                        let cand_topk = tc.candidate_topk_blocks as i32;
                        let cand_keys = (tc.candidate_topk_blocks * tc.candidate_block_size.max(1)) as i32;
                        let cand_ptr = self
                            .d_idx_cand_blks
                            .as_ref()
                            .map(|b| (b.ptr as *mut u8).add(row_off * tc.candidate_topk_blocks * 4) as *mut c_void)
                            .unwrap_or(std::ptr::null_mut());
                        let cand_ok = !cand_ptr.is_null() && cand_topk > 0 && comp_ratio == 1 && n_comp_grid > cand_keys && row_off + m <= MAX_DEC_PREFILL;
                        let cand_mode = if !cand_ok {
                            0
                        } else if l == tc.candidate_source_layer_id {
                            1
                        } else if l > tc.candidate_source_layer_id {
                            2
                        } else {
                            0
                        };
                        let score_stride = if d_sp.is_null() && n_comp_grid > 0 {
                            ((n_comp_grid + 15) & !15).max(512).min((self.max_ctx as i32).max(512))
                        } else {
                            self.max_ctx as i32
                        };
                        let h0 = compute_dsa_split_h0(start_pos, mi);
                        let idx_row_bytes = tc.index_topk * 4;
                        let idx_big_bytes = (h0.max(mi - h0) as usize) * idx_row_bytes;
                        let cand_row_bytes = tc.candidate_topk_blocks * 4;
                        let cand_big_bytes = (h0.max(mi - h0) as usize) * cand_row_bytes;
                        let do_split = d_sp.is_null()
                            && self.world == 2
                            && mi >= 1024
                            && n_comp_grid >= 2048
                            && idx_big_bytes <= 40 * 1024 * 1024
                            && (cand_mode != 1 || cand_big_bytes <= 40 * 1024 * 1024)
                            && comm_opt.as_ref().and_then(|c| c.rdma_ptrs()).is_some();
                        if do_split {
                            let comm = comm_opt.unwrap();
                            let (r_beg, r_cnt) = if self.rank == 0 { (0, h0) } else { (h0, mi - h0) };
                            let ql_sub = (self.d_q_lora.ptr as *const u8).add((r_beg as usize) * tc.q_lora_rank * 2) as *const c_void;
                            let iq_sub = (self.d_idx_q.ptr as *mut u8).add((r_beg as usize) * tc.index_n_heads * tc.index_head_dim * 2) as *mut c_void;
                            let np_sub = (normed_ptr as *const u8).add((r_beg as usize) * d * 2) as *const c_void;
                            let iw_sub = (self.d_idx_w.ptr as *mut u8).add((r_beg as usize) * tc.index_n_heads * 4) as *mut c_void;
                            self.q_norm_and_proj(ql_sub, lw.q_norm.ptr, &islot.weights.wq_b, iq_sub, r_cnt, stream);
                            cuda_ops::rad_cuda_rope_yarn_f16(
                                iq_sub,
                                std::ptr::null_mut(),
                                r_cnt,
                                tc.index_n_heads as i32,
                                0,
                                tc.index_head_dim as i32,
                                tc.qk_rope_head_dim as i32,
                                start_pos + r_beg,
                                d_sp,
                                r_theta,
                                r_orig,
                                1.0f32,
                                stream,
                            );
                            cuda_ops::rad_cuda_idx_weights_proj_f16(
                                np_sub,
                                islot.weights.weights_proj.ptr,
                                iw_sub,
                                r_cnt,
                                tc.index_n_heads as i32,
                                d as i32,
                                stream,
                            );
                            let max_idx_rows = ((16 * self.max_ctx) / (score_stride.max(1) as usize)).max(1) as i32;
                            let idx_row_blk = max_idx_rows.min(r_cnt);
                            let mut off = 0i32;
                            while off < r_cnt {
                                let nr = (r_cnt - off).min(idx_row_blk);
                                cuda_ops::rad_cuda_idx_score_topk512_range_f16(
                                    self.d_idx_q.ptr,
                                    k_ptr,
                                    self.d_idx_w.ptr,
                                    self.d_idx_scores.ptr,
                                    idx_topk_ptr,
                                    cand_ptr,
                                    cand_mode,
                                    cand_topk,
                                    r_beg + off,
                                    nr,
                                    start_pos,
                                    d_sp,
                                    self.kv_slot_ctx as i32,
                                    comp_ratio,
                                    n_comp_grid,
                                    score_stride,
                                    tc.index_topk as i32,
                                    stream,
                                );
                                off += nr;
                            }
                            let (s_ptr, r_ptr) = comm.rdma_ptrs().unwrap();
                            let row_bytes = idx_row_bytes;
                            let big_bytes = idx_big_bytes;
                            let src_off = (r_beg as usize) * row_bytes;
                            let my_bytes = (r_cnt as usize) * row_bytes;
                            let peer_off = if self.rank == 0 { (h0 as usize) * row_bytes } else { 0 };
                            let peer_bytes = if self.rank == 0 { ((mi - h0) as usize) * row_bytes } else { (h0 as usize) * row_bytes };
                            comm.rdma_drain_slot(0);
                            let _ = rad_cuda::copy_d2d_async(
                                s_ptr,
                                (idx_topk_ptr as *const u8).add(src_off) as *const c_void,
                                my_bytes,
                                stream,
                            );
                            let _ = rad_cuda::sync_stream(stream);
                            let _ = comm.rdma_exchange_mapped_slot(big_bytes, 0);
                            let _ = rad_cuda::copy_d2d_async(
                                (idx_topk_ptr as *mut u8).add(peer_off) as *mut c_void,
                                r_ptr,
                                peer_bytes,
                                stream,
                            );
                            if cand_mode == 1 && !cand_ptr.is_null() {
                                let c_src_off = (r_beg as usize) * cand_row_bytes;
                                let c_my_bytes = (r_cnt as usize) * cand_row_bytes;
                                let c_peer_off = if self.rank == 0 { (h0 as usize) * cand_row_bytes } else { 0 };
                                let c_peer_bytes = if self.rank == 0 { ((mi - h0) as usize) * cand_row_bytes } else { (h0 as usize) * cand_row_bytes };
                                comm.rdma_drain_slot(0);
                                let _ = rad_cuda::copy_d2d_async(
                                    s_ptr,
                                    (cand_ptr as *const u8).add(c_src_off) as *const c_void,
                                    c_my_bytes,
                                    stream,
                                );
                                let _ = rad_cuda::sync_stream(stream);
                                let _ = comm.rdma_exchange_mapped_slot(cand_big_bytes, 0);
                                let _ = rad_cuda::copy_d2d_async(
                                    (cand_ptr as *mut u8).add(c_peer_off) as *mut c_void,
                                    r_ptr,
                                    c_peer_bytes,
                                    stream,
                                );
                            }
                        } else {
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
                                normed_ptr,
                                islot.weights.weights_proj.ptr,
                                self.d_idx_w.ptr,
                                mi,
                                tc.index_n_heads as i32,
                                d as i32,
                                stream,
                            );
                            let max_idx_rows = ((16 * self.max_ctx) / (score_stride.max(1) as usize)).max(1) as i32;
                            let idx_row_blk = if d_sp.is_null() {
                                max_idx_rows.min(mi)
                            } else {
                                ((32 * self.max_ctx) / (score_stride.max(1) as usize)).max(1).min(mi as usize) as i32
                            };
                            let mut off = 0i32;
                            while off < mi {
                                let nr = (mi - off).min(idx_row_blk);
                                cuda_ops::rad_cuda_idx_score_topk512_range_f16(
                                    self.d_idx_q.ptr,
                                    k_ptr,
                                    self.d_idx_w.ptr,
                                    self.d_idx_scores.ptr,
                                    idx_topk_ptr,
                                    cand_ptr,
                                    cand_mode,
                                    cand_topk,
                                    off,
                                    nr,
                                    start_pos,
                                    d_sp,
                                    self.kv_slot_ctx as i32,
                                    comp_ratio,
                                    n_comp_grid,
                                    score_stride,
                                    tc.index_topk as i32,
                                    stream,
                                );
                                off += nr;
                            }
                        }
                    }
                }
            }
        }
        let k_ptr = (self.kv_caches[l].k_cache.ptr as *const u8).add(self.layer_raw_base(l) * tc.head_dim * 2) as *const c_void;
        let sw_ring_l = Self::layer_sw_ring(l) as i32;
        if fused_fp8_woa {
            let mqa_rope_dim = if fuse_q_rope {
                -(tc.qk_rope_head_dim as i32)
            } else {
                tc.qk_rope_head_dim as i32
            };
            if use_dsa && is_comp && !comp_ptr.is_null() {
                cuda_ops::rad_cuda_mqa_attn_sink_sparse_fp8_woa_f16(
                    self.ptr_q(),
                    k_ptr,
                    comp_ptr,
                    idx_topk_ptr,
                    sink_ptr,
                    self.ptr_attn_out(),
                    mi,
                    n_heads_local as i32,
                    start_pos,
                    d_sp,
                    self.kv_slot_ctx as i32,
                    sw_ring_l,
                    sw,
                    tc.index_topk as i32,
                    attn_scale,
                    mqa_rope_dim,
                    r_theta,
                    r_orig,
                    stream,
                );
            } else {
                cuda_ops::rad_cuda_mqa_attn_sink_causal_fp8_woa_f16(
                    self.ptr_q(),
                    k_ptr,
                    comp_ptr,
                    sink_ptr,
                    self.ptr_attn_out(),
                    mi,
                    n_heads_local as i32,
                    start_pos,
                    d_sp,
                    self.kv_slot_ctx as i32,
                    sw_ring_l,
                    sw,
                    comp_ratio,
                    attn_scale,
                    mqa_rope_dim,
                    r_theta,
                    r_orig,
                    stream,
                );
            }
            let s0 = &lw.wo_a_slices[0];
            cuda_ops::rad_cuda_janght_mxfp8_batched_group_prequant_f16(
                self.ptr_attn_out(),
                lw.wo_a_mxfp8_w.as_ptr(),
                lw.wo_a_mxfp8_swz.as_ptr(),
                self.ptr_wo_mid(),
                mi,
                lw.wo_a_slices.len() as i32,
                s0.k as i32,
                s0.n as i32,
                stream,
            );
            self.exl3_proj(self.ptr_wo_mid(), &lw.wo_b, branch_dst, mi, 0, stream);
            return;
        }
        if use_dsa && is_comp && !comp_ptr.is_null() {
            cuda_ops::rad_cuda_mqa_attn_sink_sparse_f16(
                self.ptr_q(),
                k_ptr,
                comp_ptr,
                idx_topk_ptr,
                sink_ptr,
                self.ptr_attn_out(),
                self.d_z_scratch.ptr,
                mi,
                n_heads_local as i32,
                start_pos,
                d_sp,
                self.kv_slot_ctx as i32,
                sw_ring_l,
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
                self.ptr_q(),
                k_ptr,
                k_ptr,
                comp_ptr,
                sink_ptr,
                self.ptr_attn_out(),
                self.d_z_scratch.ptr,
                mi,
                n_heads_local as i32,
                start_pos,
                d_sp,
                self.kv_slot_ctx as i32,
                sw_ring_l,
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
        self.enqueue_ffn_half_off(l, mi, b_self, b_peer, branch_dst, 0, stream);
    }

    pub(crate) unsafe fn enqueue_ffn_half_off(
        &self,
        l: usize,
        mi: i32,
        b_self: *const c_void,
        b_peer: *const c_void,
        branch_dst: *mut c_void,
        row_off: usize,
        stream: CudaStream,
    ) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let lw = &self.layers[l];
        let aux = self.aux_stream.stream;
        let streams_ptr = (self.d_streams.ptr as *mut u8).add(row_off * 4 * d * 2) as *mut c_void;
        let normed_ptr = (self.d_normed.ptr as *mut u8).add(row_off * d * 2) as *mut c_void;
        let h_coeff_ptr = (self.d_h_coeff.ptr as *mut u8).add(row_off * 24 * 4) as *mut c_void;
        let pre_a_ptr = (self.d_pre_a.ptr as *mut u8).add(row_off * 4 * 4) as *mut c_void;
        let pre_b_ptr = (self.d_pre_b.ptr as *mut u8).add(row_off * 4 * 4) as *mut c_void;
        let fuse_ffn_i8 = !self.use_exact_router_mhc()
            && mi <= 48
            && (d & 31) == 0
            && lw.janght_moe.is_some()
            && lw.shared_w1.is_mxfp8()
            && use_i4_for(&lw.shared_w1)
            && lw.shared_w3.is_mxfp8()
            && use_i4_for(&lw.shared_w3);
        if fuse_ffn_i8 {
            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                streams_ptr,
                b_self,
                b_peer,
                h_coeff_ptr as *const f32,
                pre_a_ptr,
                lw.ffn_norm.ptr,
                normed_ptr,
                pre_b_ptr,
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
                streams_ptr,
                b_self,
                b_peer,
                lw.hc_ffn_fn.ptr,
                self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8),
                lw.hc_ffn_fn_sc.ptr,
                lw.hc_ffn_base.ptr,
                lw.hc_ffn_scale.ptr,
                pre_a_ptr,
                lw.ffn_norm.ptr,
                h_coeff_ptr,
                pre_b_ptr,
                normed_ptr,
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
                streams_ptr,
                lw.hc_ffn_fn.ptr,
                self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8),
                lw.hc_ffn_fn_sc.ptr,
                lw.hc_ffn_base.ptr,
                lw.hc_ffn_scale.ptr,
                h_coeff_ptr,
                pre_b_ptr,
                mi,
                d as i32,
                tc.rms_norm_eps,
                tc.hc_eps,
                aux,
            );
        }
        self.shared_gu_swiglu_proj_prequant(normed_ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, fuse_ffn_i8, aux);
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
        let eff_top_p = if mi > 48 || self.scoring_exact_mode { 1.0f32 } else { self.expert_top_p };
        let keep_first = if lw.janght_moe.is_some() {
            0
        } else if coal_k > 0 && mi >= 2 && mi <= 32 {
            1 + coal_k
        } else if self.expert_top_p_anchor_full && mi > 1 && mi < 128 {
            1
        } else {
            0
        };
        let tk = tc.num_experts_per_tok as i32;
        let mut prep_done = false;
        if mi <= 48 {
            if let Some(ref jm) = lw.janght_moe {
                let x_per_route = jm.g_ocol.is_some() && jm.g_nout > 0 && !jm.g_ocol_uniform;
                if !x_per_route {
                    let g_nout_flags = if jm.g_ocol_uniform { (jm.g_nout as i32) | (1 << 30) } else { jm.g_nout as i32 };
                    cuda_ops::rad_cuda_janght_moe_prep_ahead_f16(
                        normed_ptr,
                        jm.g_su.ptr,
                        jm.g_ocol.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null()),
                        mi,
                        tk,
                        jm.k_gu as i32,
                        jm.gu_bits_x2 as i32,
                        g_nout_flags,
                        stream,
                    );
                    prep_done = true;
                }
            }
        }
        self.moe_route_layer_prequant_ptr(
            normed_ptr,
            lw,
            mi,
            tc.n_routed_experts as i32,
            tk,
            tc.routed_scaling_factor,
            eff_top_p,
            keep_first,
            fuse_ffn_i8,
            stream,
        );

        let exp_start = lw.expert_start as i32;
        let n_local = lw.n_local_experts as i32;
        if fuse_w2_accum {
            let inter = lw.w1_slab.n_dim as i32;
            let bits = lw.w1_slab.bits as i32;
            let bits2 = lw.w2_slab.bits as i32;
            let bits3 = lw.w3_slab.bits as i32;
            cuda_ops::rad_cuda_exl3_moe_mma_w13_f16(
                normed_ptr,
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
                self.ptr_moe_outs(),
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
        } else if lw.janght_moe.is_some() && (tune_seq_shared_mode() == 1 || (tune_seq_shared_mode() == 2 && mi >= 2 && mi <= 6)) {
            self.aux_stream.join(stream);
            self.moe_experts_and_combine_prepped_ptr(normed_ptr, lw, tk, mi, false, prep_done, branch_dst, stream);
        } else {
            self.moe_experts_and_combine_prepped_ptr(normed_ptr, lw, tk, mi, true, prep_done, branch_dst, stream);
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
            let total_bytes = elems * 2;
            let max_rdma = 40 * 1024 * 1024;
            if total_bytes <= max_rdma {
                comm.rdma_exchange_mapped_slot(total_bytes, slot)?;
                return Ok((s_ptr, r_ptr));
            }
            let stream: CudaStream = std::ptr::null_mut();
            let peer_buf = self.ptr_q();
            let mut off = 0usize;
            while off < total_bytes {
                let ch = (total_bytes - off).min(max_rdma);
                unsafe {
                    let sp = (self.d_branch_out.ptr as *const u8).add(off) as *const c_void;
                    rad_cuda::copy_d2d_async(s_ptr, sp, ch, stream).map_err(CudaFail)?;
                }
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                comm.rdma_exchange_mapped_slot(ch, slot)?;
                unsafe {
                    let dp = (peer_buf as *mut u8).add(off) as *mut c_void;
                    rad_cuda::copy_d2d_async(dp, r_ptr, ch, stream).map_err(CudaFail)?;
                }
                off += ch;
            }
            return Ok((self.d_branch_out.ptr, peer_buf as *const c_void));
        }
        let raw_out = unsafe { std::slice::from_raw_parts_mut(self.h_ar_buf.as_mut_ptr() as *mut u8, elems * 2) };
        self.d_branch_out.copy_to_host(raw_out).map_err(CudaFail)?;
        comm.all_reduce_sum_f16(&mut self.h_ar_buf[..elems])?;
        let raw_in = unsafe { std::slice::from_raw_parts(self.h_ar_buf.as_ptr() as *const u8, elems * 2) };
        self.d_branch_out.copy_from(raw_in, None).map_err(CudaFail)?;
        Ok((self.d_branch_out.ptr, std::ptr::null()))
    }

    fn exchange_half_f16_or_i8(
        &self,
        full_buf: *mut c_void,
        m_loc: usize,
        cols: usize,
        slot: usize,
        use_i8: bool,
        comm: &mut Tp2Comm,
        stream: CudaStream,
    ) -> Result<(*const c_void, *const c_void)> {
        let half_elems = m_loc * cols;
        if use_i8 && (half_elems & 31) == 0 {
            let i8_bytes = (half_elems / 32) * 36;
            if i8_bytes <= 50 * 1024 * 1024 {
                if let Some((s_ptr, r_ptr)) = comm.rdma_ptrs_slot(slot) {
                    let half_bytes_f16 = half_elems * 2;
                    let my_off = if self.rank == 0 { 0 } else { half_bytes_f16 };
                    let peer_off = if self.rank == 0 { half_bytes_f16 } else { 0 };
                    let my_ptr = unsafe { (full_buf as *const u8).add(my_off) as *const c_void };
                    let peer_ptr_mut = unsafe { (full_buf as *mut u8).add(peer_off) as *mut c_void };
                    comm.rdma_drain_slot(slot);
                    unsafe {
                        cuda_ops::rad_cuda_quant_f16_to_i8_blk32(peer_ptr_mut as *const c_void, s_ptr, half_elems as i32, stream);
                    }
                    rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                    comm.rdma_exchange_mapped_slot(i8_bytes, slot)?;
                    unsafe {
                        cuda_ops::rad_cuda_dequant_i8_blk32_to_f16(r_ptr, peer_ptr_mut, half_elems as i32, stream);
                    }
                    return Ok((my_ptr, peer_ptr_mut as *const c_void));
                }
            }
        }
        let half_bytes = half_elems * 2;
        if half_bytes > 50 * 1024 * 1024 {
            let my_off = if self.rank == 0 { 0 } else { half_bytes };
            let peer_off = if self.rank == 0 { half_bytes } else { 0 };
            let my_ptr = unsafe { (full_buf as *const u8).add(my_off) as *const c_void };
            let peer_ptr_mut = unsafe { (full_buf as *mut u8).add(peer_off) as *mut c_void };
            let max_ch = 50 * 1024 * 1024usize;
            let mut off = 0usize;
            while off < half_bytes {
                let cur_slot = comm.next_rs_slot();
                let (s_ptr, r_ptr) = comm.rdma_ptrs_slot(cur_slot).ok_or_else(|| {
                    anyhow::anyhow!("exchange_half_f16_or_i8 chunked requires active RDMA")
                })?;
                let ch = (half_bytes - off).min(max_ch);
                comm.rdma_drain_slot(cur_slot);
                unsafe {
                    let sp = (peer_ptr_mut as *const u8).add(off) as *const c_void;
                    rad_cuda::copy_d2d_async(s_ptr, sp, ch, stream).map_err(CudaFail)?;
                }
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                comm.rdma_exchange_mapped_slot(ch, cur_slot)?;
                unsafe {
                    let dp = (peer_ptr_mut as *mut u8).add(off) as *mut c_void;
                    rad_cuda::copy_d2d_async(dp, r_ptr, ch, stream).map_err(CudaFail)?;
                }
                off += ch;
            }
            return Ok((my_ptr, peer_ptr_mut as *const c_void));
        }
        Ok(comm.rdma_exchange_half_f16(full_buf as *const c_void, m_loc, cols, slot, stream)?)
    }

    fn reshard_rs_window(
        &self,
        old_m_loc: usize,
        win_start: usize,
        new_m: usize,
        comm: &mut Tp2Comm,
        stream: CudaStream,
    ) -> Result<()> {
        let d = self.cfg.text_config.hidden_size;
        let new_m_loc = new_m / 2;
        let p = compute_rs_reshard_plan(old_m_loc, win_start, new_m);
        let (k_my, k_src, k_dst, s_my, s_src, r_my, r_dst) = if self.rank == 0 {
            (p.k0, p.k0_src, 0usize, p.s0, p.s0_src, p.s1, p.k0)
        } else {
            (p.k1, p.k1_src, p.s0, p.s1, p.s1_src, p.s0, 0usize)
        };
        let max_s = p.s0.max(p.s1);
        let s_row = 4 * d * 2;
        let n_row = d * 2;
        let h_row = 24 * 4;
        let p_row = 4 * 4;
        unsafe {
            if k_my > 0 {
                let sp = (self.d_streams.ptr as *const u8).add(k_src * s_row) as *const c_void;
                rad_cuda::copy_d2d_async(self.ptr_attn_out(), sp, k_my * s_row, stream).map_err(CudaFail)?;
            }
            if s_my > 0 {
                let sp = (self.d_streams.ptr as *const u8).add(s_src * s_row) as *const c_void;
                let dp = (self.ptr_attn_out() as *mut u8).add(k_my * s_row) as *mut c_void;
                rad_cuda::copy_d2d_async(dp, sp, s_my * s_row, stream).map_err(CudaFail)?;
            }
            if k_my > 0 {
                let dp = (self.d_streams.ptr as *mut u8).add(k_dst * s_row) as *mut c_void;
                rad_cuda::copy_d2d_async(dp, self.ptr_attn_out() as *const c_void, k_my * s_row, stream).map_err(CudaFail)?;
            }
        }
        let ko1 = k_my * n_row;
        let ko2 = ko1 + k_my * h_row;
        let ko3 = ko2 + k_my * p_row;
        let old_normed_loc = unsafe { (self.d_normed.ptr as *const u8).add((self.rank * old_m_loc) * n_row) };
        let new_normed_loc = unsafe { (self.d_normed.ptr as *mut u8).add((self.rank * new_m_loc) * n_row) };
        let o_n = max_s * s_row;
        let o_h = o_n + max_s * n_row;
        let o_a = o_h + max_s * h_row;
        let o_b = o_a + max_s * p_row;
        let tot_packed = o_b + max_s * p_row;
        if max_s > 0 && tot_packed <= 50 * 1024 * 1024 {
            let ex_slot = comm.next_rs_slot();
            let (s_ptr, r_ptr) = comm.rdma_ptrs_slot(ex_slot).unwrap();
            comm.rdma_drain_slot(ex_slot);
            if s_my > 0 {
                unsafe {
                    let sp = (self.ptr_attn_out() as *const u8).add(k_my * s_row) as *const c_void;
                    rad_cuda::copy_d2d_async(s_ptr, sp, s_my * s_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((s_ptr as *mut u8).add(o_n) as *mut c_void, old_normed_loc.add(s_src * n_row) as *const c_void, s_my * n_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((s_ptr as *mut u8).add(o_h) as *mut c_void, (self.d_h_coeff.ptr as *const u8).add(s_src * h_row) as *const c_void, s_my * h_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((s_ptr as *mut u8).add(o_a) as *mut c_void, (self.d_pre_a.ptr as *const u8).add(s_src * p_row) as *const c_void, s_my * p_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((s_ptr as *mut u8).add(o_b) as *mut c_void, (self.d_pre_b.ptr as *const u8).add(s_src * p_row) as *const c_void, s_my * p_row, stream).map_err(CudaFail)?;
                }
            }
            if k_my > 0 {
                unsafe {
                    let stg = self.ptr_attn_out() as *mut u8;
                    rad_cuda::copy_d2d_async(stg as *mut c_void, old_normed_loc.add(k_src * n_row) as *const c_void, k_my * n_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async(stg.add(ko1) as *mut c_void, (self.d_h_coeff.ptr as *const u8).add(k_src * h_row) as *const c_void, k_my * h_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async(stg.add(ko2) as *mut c_void, (self.d_pre_a.ptr as *const u8).add(k_src * p_row) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async(stg.add(ko3) as *mut c_void, (self.d_pre_b.ptr as *const u8).add(k_src * p_row) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
                }
            }
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            comm.rdma_exchange_mapped_slot(tot_packed, ex_slot)?;
            if k_my > 0 {
                unsafe {
                    let stg = self.ptr_attn_out() as *const u8;
                    rad_cuda::copy_d2d_async(new_normed_loc.add(k_dst * n_row) as *mut c_void, stg as *const c_void, k_my * n_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_h_coeff.ptr as *mut u8).add(k_dst * h_row) as *mut c_void, stg.add(ko1) as *const c_void, k_my * h_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_pre_a.ptr as *mut u8).add(k_dst * p_row) as *mut c_void, stg.add(ko2) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_pre_b.ptr as *mut u8).add(k_dst * p_row) as *mut c_void, stg.add(ko3) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
                }
            }
            if r_my > 0 {
                unsafe {
                    let rp = r_ptr as *const u8;
                    rad_cuda::copy_d2d_async((self.d_streams.ptr as *mut u8).add(r_dst * s_row) as *mut c_void, rp as *const c_void, r_my * s_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async(new_normed_loc.add(r_dst * n_row) as *mut c_void, rp.add(o_n) as *const c_void, r_my * n_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_h_coeff.ptr as *mut u8).add(r_dst * h_row) as *mut c_void, rp.add(o_h) as *const c_void, r_my * h_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_pre_a.ptr as *mut u8).add(r_dst * p_row) as *mut c_void, rp.add(o_a) as *const c_void, r_my * p_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_pre_b.ptr as *mut u8).add(r_dst * p_row) as *mut c_void, rp.add(o_b) as *const c_void, r_my * p_row, stream).map_err(CudaFail)?;
                }
            }
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            return Ok(());
        }
        let mut s_off = 0usize;
        while s_off < max_s {
            let cnt = (max_s - s_off).min(1024);
            let xfer = cnt * s_row;
            let ex_slot = comm.next_rs_slot();
            let (s_ptr, r_ptr) = comm.rdma_ptrs_slot(ex_slot).unwrap();
            comm.rdma_drain_slot(ex_slot);
            if s_off < s_my {
                let send_cnt = (s_my - s_off).min(cnt);
                unsafe {
                    let sp = (self.ptr_attn_out() as *const u8).add((k_my + s_off) * s_row) as *const c_void;
                    rad_cuda::copy_d2d_async(s_ptr, sp, send_cnt * s_row, stream).map_err(CudaFail)?;
                }
            }
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            comm.rdma_exchange_mapped_slot(xfer, ex_slot)?;
            if s_off < r_my {
                let recv_cnt = (r_my - s_off).min(cnt);
                unsafe {
                    let dp = (self.d_streams.ptr as *mut u8).add((r_dst + s_off) * s_row) as *mut c_void;
                    rad_cuda::copy_d2d_async(dp, r_ptr, recv_cnt * s_row, stream).map_err(CudaFail)?;
                }
            }
            s_off += cnt;
        }
        if k_my > 0 {
            unsafe {
                let stg = self.ptr_attn_out() as *mut u8;
                rad_cuda::copy_d2d_async(stg as *mut c_void, old_normed_loc.add(k_src * n_row) as *const c_void, k_my * n_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async(stg.add(ko1) as *mut c_void, (self.d_h_coeff.ptr as *const u8).add(k_src * h_row) as *const c_void, k_my * h_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async(stg.add(ko2) as *mut c_void, (self.d_pre_a.ptr as *const u8).add(k_src * p_row) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async(stg.add(ko3) as *mut c_void, (self.d_pre_b.ptr as *const u8).add(k_src * p_row) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
            }
        }
        if max_s > 0 {
            let o1 = max_s * n_row;
            let o2 = o1 + max_s * h_row;
            let o3 = o2 + max_s * p_row;
            let tot_meta = o3 + max_s * p_row;
            let meta_slot = comm.next_rs_slot();
            let (ms_ptr, mr_ptr) = comm.rdma_ptrs_slot(meta_slot).unwrap();
            comm.rdma_drain_slot(meta_slot);
            if s_my > 0 {
                unsafe {
                    rad_cuda::copy_d2d_async(ms_ptr, old_normed_loc.add(s_src * n_row) as *const c_void, s_my * n_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((ms_ptr as *mut u8).add(o1) as *mut c_void, (self.d_h_coeff.ptr as *const u8).add(s_src * h_row) as *const c_void, s_my * h_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((ms_ptr as *mut u8).add(o2) as *mut c_void, (self.d_pre_a.ptr as *const u8).add(s_src * p_row) as *const c_void, s_my * p_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((ms_ptr as *mut u8).add(o3) as *mut c_void, (self.d_pre_b.ptr as *const u8).add(s_src * p_row) as *const c_void, s_my * p_row, stream).map_err(CudaFail)?;
                }
            }
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            comm.rdma_exchange_mapped_slot(tot_meta, meta_slot)?;
            if k_my > 0 {
                unsafe {
                    let stg = self.ptr_attn_out() as *const u8;
                    rad_cuda::copy_d2d_async(new_normed_loc.add(k_dst * n_row) as *mut c_void, stg as *const c_void, k_my * n_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_h_coeff.ptr as *mut u8).add(k_dst * h_row) as *mut c_void, stg.add(ko1) as *const c_void, k_my * h_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_pre_a.ptr as *mut u8).add(k_dst * p_row) as *mut c_void, stg.add(ko2) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_pre_b.ptr as *mut u8).add(k_dst * p_row) as *mut c_void, stg.add(ko3) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
                }
            }
            if r_my > 0 {
                unsafe {
                    let rp = mr_ptr as *const u8;
                    rad_cuda::copy_d2d_async(new_normed_loc.add(r_dst * n_row) as *mut c_void, rp as *const c_void, r_my * n_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_h_coeff.ptr as *mut u8).add(r_dst * h_row) as *mut c_void, rp.add(o1) as *const c_void, r_my * h_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_pre_a.ptr as *mut u8).add(r_dst * p_row) as *mut c_void, rp.add(o2) as *const c_void, r_my * p_row, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async((self.d_pre_b.ptr as *mut u8).add(r_dst * p_row) as *mut c_void, rp.add(o3) as *const c_void, r_my * p_row, stream).map_err(CudaFail)?;
                }
            }
        } else if k_my > 0 {
            unsafe {
                let stg = self.ptr_attn_out() as *const u8;
                rad_cuda::copy_d2d_async(new_normed_loc.add(k_dst * n_row) as *mut c_void, stg as *const c_void, k_my * n_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async((self.d_h_coeff.ptr as *mut u8).add(k_dst * h_row) as *mut c_void, stg.add(ko1) as *const c_void, k_my * h_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async((self.d_pre_a.ptr as *mut u8).add(k_dst * p_row) as *mut c_void, stg.add(ko2) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async((self.d_pre_b.ptr as *mut u8).add(k_dst * p_row) as *mut c_void, stg.add(ko3) as *const c_void, k_my * p_row, stream).map_err(CudaFail)?;
            }
        }
        rad_cuda::sync_stream(stream).map_err(CudaFail)?;
        Ok(())
    }

    fn allgather_rs_window(
        &self,
        old_m_loc: usize,
        win_start: usize,
        new_m: usize,
        comm: &mut Tp2Comm,
        stream: CudaStream,
    ) -> Result<()> {
        let d = self.cfg.text_config.hidden_size;
        let (r0_rows, r0_loc_off, r1_rows, r1_loc_off) = compute_rs_allgather_plan(old_m_loc, win_start, new_m);
        let max_r = r0_rows.max(r1_rows);
        let my_rows = if self.rank == 0 { r0_rows } else { r1_rows };
        let my_loc_off = if self.rank == 0 { r0_loc_off } else { r1_loc_off };
        let peer_rows = if self.rank == 0 { r1_rows } else { r0_rows };
        let my_dst_row = if self.rank == 0 { 0usize } else { r0_rows };
        let peer_dst_row = if self.rank == 0 { r0_rows } else { 0usize };
        let s_row = 4 * d * 2;
        if my_rows > 0 {
            unsafe {
                let src_p = (self.d_streams.ptr as *const u8).add(my_loc_off * s_row) as *const c_void;
                rad_cuda::copy_d2d_async(self.ptr_attn_out(), src_p, my_rows * s_row, stream).map_err(CudaFail)?;
                let dst_p = (self.d_streams.ptr as *mut u8).add(my_dst_row * s_row) as *mut c_void;
                rad_cuda::copy_d2d_async(dst_p, self.ptr_attn_out() as *const c_void, my_rows * s_row, stream).map_err(CudaFail)?;
            }
        }
        let mut s_off = 0usize;
        while s_off < max_r {
            let cnt = (max_r - s_off).min(1024);
            let xfer = cnt * s_row;
            let ex_slot = comm.next_rs_slot();
            let (s_ptr, r_ptr) = comm.rdma_ptrs_slot(ex_slot).unwrap();
            comm.rdma_drain_slot(ex_slot);
            if s_off < my_rows {
                let send_cnt = (my_rows - s_off).min(cnt);
                unsafe {
                    let sp = (self.ptr_attn_out() as *const u8).add(s_off * s_row) as *const c_void;
                    rad_cuda::copy_d2d_async(s_ptr, sp, send_cnt * s_row, stream).map_err(CudaFail)?;
                }
            }
            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            comm.rdma_exchange_mapped_slot(xfer, ex_slot)?;
            if s_off < peer_rows {
                let recv_cnt = (peer_rows - s_off).min(cnt);
                unsafe {
                    let dp = (self.d_streams.ptr as *mut u8).add((peer_dst_row + s_off) * s_row) as *mut c_void;
                    rad_cuda::copy_d2d_async(dp, r_ptr, recv_cnt * s_row, stream).map_err(CudaFail)?;
                }
            }
            s_off += cnt;
        }
        let n_row = d * 2;
        let h_row = 24 * 4;
        let p_row = 4 * 4;
        let o1 = max_r * n_row;
        let o2 = o1 + max_r * h_row;
        let o3 = o2 + max_r * p_row;
        let tot_meta = o3 + max_r * p_row;
        let meta_slot = comm.next_rs_slot();
        let (ms_ptr, mr_ptr) = comm.rdma_ptrs_slot(meta_slot).unwrap();
        comm.rdma_drain_slot(meta_slot);
        let normed_loc = unsafe { (self.d_normed.ptr as *const u8).add((self.rank * old_m_loc) * n_row) };
        if my_rows > 0 {
            unsafe {
                let sn = normed_loc.add(my_loc_off * n_row) as *const c_void;
                let sh = (self.d_h_coeff.ptr as *const u8).add(my_loc_off * h_row) as *const c_void;
                let sa = (self.d_pre_a.ptr as *const u8).add(my_loc_off * p_row) as *const c_void;
                let sb = (self.d_pre_b.ptr as *const u8).add(my_loc_off * p_row) as *const c_void;
                rad_cuda::copy_d2d_async(ms_ptr, sn, my_rows * n_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async((ms_ptr as *mut u8).add(o1) as *mut c_void, sh, my_rows * h_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async((ms_ptr as *mut u8).add(o2) as *mut c_void, sa, my_rows * p_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async((ms_ptr as *mut u8).add(o3) as *mut c_void, sb, my_rows * p_row, stream).map_err(CudaFail)?;
            }
        }
        rad_cuda::sync_stream(stream).map_err(CudaFail)?;
        comm.rdma_exchange_mapped_slot(tot_meta, meta_slot)?;
        let (p0, p1) = if self.rank == 0 {
            (ms_ptr as *const u8, mr_ptr as *const u8)
        } else {
            (mr_ptr as *const u8, ms_ptr as *const u8)
        };
        unsafe {
            if r0_rows > 0 {
                rad_cuda::copy_d2d_async(self.d_normed.ptr, p0 as *const c_void, r0_rows * n_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async(self.d_h_coeff.ptr, p0.add(o1) as *const c_void, r0_rows * h_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async(self.d_pre_a.ptr, p0.add(o2) as *const c_void, r0_rows * p_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async(self.d_pre_b.ptr, p0.add(o3) as *const c_void, r0_rows * p_row, stream).map_err(CudaFail)?;
            }
            if r1_rows > 0 {
                rad_cuda::copy_d2d_async((self.d_normed.ptr as *mut u8).add(r0_rows * n_row) as *mut c_void, p1 as *const c_void, r1_rows * n_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async((self.d_h_coeff.ptr as *mut u8).add(r0_rows * h_row) as *mut c_void, p1.add(o1) as *const c_void, r1_rows * h_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async((self.d_pre_a.ptr as *mut u8).add(r0_rows * p_row) as *mut c_void, p1.add(o2) as *const c_void, r1_rows * p_row, stream).map_err(CudaFail)?;
                rad_cuda::copy_d2d_async((self.d_pre_b.ptr as *mut u8).add(r0_rows * p_row) as *mut c_void, p1.add(o3) as *const c_void, r1_rows * p_row, stream).map_err(CudaFail)?;
            }
        }
        rad_cuda::sync_stream(stream).map_err(CudaFail)?;
        Ok(())
    }

    fn forward_encoder_layer_rs(
        &mut self,
        l: usize,
        m: usize,
        real_m: usize,
        start_pos: i32,
        cur_engram_pf: Option<&mut EngramPrefetch>,
        can_skip_dec: bool,
        l20_shrink_rs: bool,
        dec_tail_rs: bool,
        skip_comp_idx_k_write: bool,
        cand_row_off: usize,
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
        let mi_real = real_m as i32;
        let m_loc = m / 2;
        let m_loci = m_loc as i32;
        let my_row0 = self.rank * m_loc;
        let peer_row0 = (1 - self.rank) * m_loc;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let stream: CudaStream = std::ptr::null_mut();
        let normed_loc = unsafe { (self.d_normed.ptr as *mut u8).add(my_row0 * d * 2) as *mut c_void };
        let normed_peer = unsafe { (self.d_normed.ptr as *mut u8).add(peer_row0 * d * 2) as *mut c_void };
        let half_elems = m_loc * d;
        let use_i8_comm = !self.scoring_exact_mode && pf_i8_comm_enabled() && (half_elems & 31) == 0;

        if l >= 20 {
            if let Some(ref mtp) = self.mtp {
                if let Some(slot) = tap_slot_before_layer(l, &tc.dspark_target_layer_ids) {
                    let keep_t = 144usize.min(m_loc);
                    let tap_dst_row = 512usize - keep_t;
                    let tap_bytes = keep_t * d * 2;
                    let tap_slot = comm.next_rs_slot();
                    if let Some((s_ptr, r_ptr)) = comm.rdma_ptrs_slot(tap_slot) {
                        comm.rdma_drain_slot(tap_slot);
                        unsafe {
                            let st_src = (self.d_streams.ptr as *const u8).add((m_loc - keep_t) * 4 * d * 2) as *const c_void;
                            if self.rank == 1 {
                                cuda_ops::rad_cuda_mhc_collapse_mean_to_f16(
                                    st_src,
                                    s_ptr,
                                    keep_t as i32,
                                    d as i32,
                                    d as i32,
                                    0,
                                    stream,
                                );
                            }
                            rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                            comm.rdma_exchange_mapped_slot(tap_bytes, tap_slot)?;
                            let tap_src = if self.rank == 1 { s_ptr as *const c_void } else { r_ptr as *const c_void };
                            let tap_out_col = (mtp.d_taps_f16.ptr as *mut u8).add((tap_dst_row * 3 * d + slot * d) * 2) as *mut c_void;
                            let rc = cudaMemcpy2DAsync(
                                tap_out_col,
                                3 * d * 2,
                                tap_src,
                                d * 2,
                                d * 2,
                                keep_t,
                                rad_cuda::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            );
                            if rc != rad_cuda::CUDA_SUCCESS {
                                return Err(CudaFail(rc).into());
                            }
                        }
                    }
                }
            }
        }

        if let Some(e_idx) = self.engram_layers.iter().position(|e| e.layer_id == l) {
            let te0 = if do_prof { Some(Instant::now()) } else { None };
            let table_idx = self.engram_layers[e_idx].table_idx;
            let half_eng = m_loc * 24 * 264;
            let eng_dptr: *const c_void = if self.rank == self.engram_host_rank {
                let row_buf = cur_engram_pf.unwrap().take_table(table_idx)?;
                if table_idx == 1 {
                    self.kick_next_engram_plan_chunk();
                }
                let bytes = row_buf.as_bytes();
                let mut pad_tail = Vec::new();
                let (peer_sl, my_sl) = if bytes.len() >= 2 * half_eng {
                    if self.rank == 1 {
                        (&bytes[..half_eng], &bytes[half_eng..2 * half_eng])
                    } else {
                        (&bytes[half_eng..2 * half_eng], &bytes[..half_eng])
                    }
                } else {
                    let tail_avail = bytes.len().saturating_sub(half_eng);
                    pad_tail.resize(half_eng, 0u8);
                    if tail_avail > 0 {
                        pad_tail[..tail_avail].copy_from_slice(&bytes[half_eng..half_eng + tail_avail]);
                    }
                    if self.rank == 1 {
                        (&bytes[..half_eng], pad_tail.as_slice())
                    } else {
                        (pad_tail.as_slice(), &bytes[..half_eng])
                    }
                };
                if let Some(dp) = comm.exchange_half_engram_rdma_dptr(self.engram_host_rank, Some(peer_sl), Some(my_sl), half_eng, stream)? {
                    dp
                } else {
                    let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(peer_sl), half_eng)?;
                    self.copy_to_attn_out(my_sl, Some(stream))?;
                    self.ptr_attn_out() as *const c_void
                }
            } else if let Some(dp) = comm.exchange_half_engram_rdma_dptr(self.engram_host_rank, None, None, half_eng, stream)? {
                dp
            } else {
                let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, half_eng)?;
                self.copy_to_attn_out(&row_bytes, Some(stream))?;
                self.ptr_attn_out() as *const c_void
            };
            if let Some(t0) = te0 {
                *t_eng_us += t0.elapsed().as_secs_f64() * 1e6;
            }
            unsafe {
                let ew = &self.engram_layers[e_idx];
                let eng_row_bytes = 24 * 264;
                let mut r0 = 0usize;
                while r0 < m_loc {
                    let sub = (m_loc - r0).min(MAX_RS_LOCAL);
                    let raw_sub = (eng_dptr as *const u8).add(r0 * eng_row_bytes) as *const c_void;
                    let streams_sub = (self.d_streams.ptr as *mut u8).add(r0 * 4 * d * 2) as *mut c_void;
                    cuda_ops::rad_cuda_engram_decode_fp8_to_f16(raw_sub, self.ptr_engram_in(), (sub * 24) as i32, stream);
                    self.exl3_proj(self.ptr_engram_in(), &ew.wkv, self.ptr_engram_kv(), sub as i32, 0, stream);
                    cuda_ops::rad_cuda_engram_gate_f32(streams_sub, self.ptr_engram_kv(), ew.q_weight.ptr, ew.k_weight.ptr, sub as i32, d as i32, tc.rms_norm_eps, stream);
                    r0 += sub;
                }
            }
        }

        let is_comp = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
        let (comp_ptr, comp_ratio, comp_cap) = if is_comp {
            if let Some(cs) = self.comp_slots.iter().rfind(|s| s.layer_id <= l) {
                let r = cs.weights.ratio as i32;
                let cp = unsafe { (cs.comp_kv.ptr as *const u8).add((self.kv_slot_base / cs.weights.ratio) * tc.head_dim * 2) as *const c_void };
                (cp, r, (self.kv_slot_ctx / cs.weights.ratio).max(1) as i32)
            } else {
                (std::ptr::null(), 0, 1)
            }
        } else {
            (std::ptr::null(), 0, 1)
        };
        let n_comp_end = if is_comp && comp_ratio > 0 {
            (start_pos + mi_real).min(self.kv_slot_ctx as i32) / comp_ratio
        } else {
            0
        };
        let use_dsa = self.dsa_slot_valid && !self.idx_slots.is_empty() && is_comp && n_comp_end > tc.index_topk as i32;
        let (r_theta, r_orig) = if is_comp {
            (tc.compress_rope_theta, tc.rope_scaling.original_max_position_embeddings as i32)
        } else {
            (tc.rope_theta, 0)
        };
        let cs_idx_opt = if skip_comp_idx_k_write {
            None
        } else {
            self.comp_slots.iter().position(|s| s.layer_id == l)
        };
        let is_idx_opt = if is_comp && !comp_ptr.is_null() && self.dsa_slot_valid {
            self.idx_slots.iter().position(|s| s.layer_id == l)
        } else {
            None
        };
        let idx_k_ptr_base = if use_dsa && is_idx_opt.is_some() {
            self.idx_slots.iter().rfind(|s| s.layer_id <= l && s.k_cache.is_some()).and_then(|s| s.k_cache.as_ref()).map(|b| b.ptr)
        } else {
            None
        };

        let tp0 = if do_prof { Some(Instant::now()) } else { None };
        let is_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
        let mut overlapped_ar1: Option<(*const c_void, *const c_void)> = None;
        unsafe {
            let lw = &self.layers[l];
            let fused_fp8_woa = !env_no_fused_fp8_woa()
                && (m & 15) == 0
                && tc.head_dim == 512
                && (n_heads_local % 16) == 0
                && lw.wo_a_slices[0].is_mxfp8()
                && lw.wo_a_slices[0].k == 4096
                && !lw.wo_a_mxfp8_swz.is_empty()
                && !lw.wo_a_mxfp8_swz[0].is_null();
            let fuse_q_rope = fused_fp8_woa && mqa_fused_q_rope_enabled();
            if l == 0 || is_engram {
                let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(
                    self.d_streams.ptr,
                    lw.hc_attn_fn.ptr,
                    self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                    lw.hc_attn_fn_sc.ptr,
                    lw.hc_attn_base.ptr,
                    lw.hc_attn_scale.ptr,
                    prev_pre,
                    lw.attn_norm.ptr,
                    self.d_h_coeff.ptr,
                    self.d_pre_a.ptr,
                    normed_loc,
                    m_loci,
                    d as i32,
                    tc.rms_norm_eps,
                    tc.hc_eps,
                    stream,
                );
            }
            let q_lora_loc = self.d_q_lora.ptr;
            let q_normed_loc = (self.d_q_normed.ptr as *mut u8).add(my_row0 * tc.q_lora_rank * 2) as *mut c_void;
            let kv_loc = (self.d_kv.ptr as *mut u8).add(my_row0 * tc.head_dim * 2) as *mut c_void;
            let kv_normed_loc = (self.d_kv_normed.ptr as *mut u8).add(my_row0 * tc.head_dim * 2) as *mut c_void;
            let dual_ok = self.qkv_a_dual_proj(normed_loc, lw, q_lora_loc, kv_loc, m_loci, stream);
            if !dual_ok {
                self.exl3_proj(normed_loc, &lw.wq_a, q_lora_loc, m_loci, 0, stream);
                self.exl3_proj(normed_loc, &lw.wkv, kv_loc, m_loci, 0, stream);
            }
            let m_pad = (m_loc + 127) & !127;
            let k_blk_pad = ((d >> 5) + 3) & !3;
            let mut slot0_mxfp8_ready = dual_ok
                && m_loci >= 128
                && (m_loci & 15) == 0
                && m_loc <= 8192
                && (d & 31) == 0
                && (lw.wq_a.n & 31) == 0
                && (lw.wkv.n & 31) == 0
                && lw.wq_a.k == d
                && lw.wq_a.mxfp8_swz.is_some()
                && lw.wkv.mxfp8_swz.is_some()
                && m_loc * d <= 6144 * 8192
                && m_pad * k_blk_pad <= 8192 * 520;
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(q_lora_loc, lw.q_norm.ptr, q_normed_loc, m_loci, tc.q_lora_rank as i32, tc.rms_norm_eps, stream);
            let aux = self.aux_stream.stream;
            let q_my = (self.ptr_q() as *mut u8).add(my_row0 * n_heads_local * tc.head_dim * 2) as *mut c_void;
            let q_peer = (self.ptr_q() as *mut u8).add(peer_row0 * n_heads_local * tc.head_dim * 2) as *mut c_void;
            let q_normed_peer = (self.d_q_normed.ptr as *const u8).add(peer_row0 * tc.q_lora_rank * 2) as *const c_void;
            self.aux_stream.fork(stream);
            self.exl3_proj_aux(q_normed_loc, &lw.wq_b, q_my, m_loci, 0, aux);
            if !fuse_q_rope {
                cuda_ops::rad_cuda_rope_yarn_f16(q_my, std::ptr::null_mut(), m_loci, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos + my_row0 as i32, std::ptr::null(), r_theta, r_orig, 1.0f32, aux);
            }
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(kv_loc, lw.kv_norm.ptr, kv_normed_loc, m_loci, tc.head_dim as i32, tc.rms_norm_eps, stream);
            cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), kv_normed_loc, m_loci, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos + my_row0 as i32, std::ptr::null(), r_theta, r_orig, 1.0f32, stream);

            let mut ag_items: Vec<(*const c_void, *mut c_void, usize)> = Vec::with_capacity(5);
            ag_items.push((q_normed_loc as *const c_void, self.d_q_normed.ptr, m_loc * tc.q_lora_rank * 2));
            ag_items.push((kv_normed_loc as *const c_void, self.d_kv_normed.ptr, m_loc * tc.head_dim * 2));
            if let Some(cs_idx) = cs_idx_opt {
                let cw_kv = &self.comp_slots[cs_idx].weights.wkv;
                if slot0_mxfp8_ready
                    && cw_kv.is_mxfp8()
                    && !cw_kv.mxfp8_n8k64
                    && cw_kv.k == d
                    && (cw_kv.n & 31) == 0
                    && cw_kv.trellis.len >= cw_kv.n * cw_kv.k
                {
                    if let Some(ref swz) = cw_kv.mxfp8_swz {
                        cuda_ops::rad_cuda_janght_mxfp8_gemm_reuse_slot0_f16(
                            cw_kv.trellis.ptr,
                            swz.ptr,
                            kv_loc,
                            m_loci,
                            cw_kv.k as i32,
                            cw_kv.n as i32,
                            0,
                            stream,
                        );
                    } else {
                        slot0_mxfp8_ready = false;
                        self.exl3_proj(normed_loc, cw_kv, kv_loc, m_loci, 0, stream);
                    }
                } else {
                    slot0_mxfp8_ready = false;
                    self.exl3_proj(normed_loc, cw_kv, kv_loc, m_loci, 0, stream);
                }
                ag_items.push((kv_loc as *const c_void, self.d_kv.ptr, m_loc * tc.head_dim * 2));
                if self.comp_slots[cs_idx].weights.ratio > 1 {
                    if let (Some(_), Some(ref wg), Some(_)) = (&self.comp_slots[cs_idx].raw_kv, &self.comp_slots[cs_idx].weights.wgate, &self.comp_slots[cs_idx].raw_gate) {
                        let kv_aux_loc = (self.d_kv_aux.ptr as *mut u8).add(my_row0 * tc.head_dim * 2) as *mut c_void;
                        if slot0_mxfp8_ready
                            && wg.is_mxfp8()
                            && !wg.mxfp8_n8k64
                            && wg.k == d
                            && (wg.n & 31) == 0
                            && wg.trellis.len >= wg.n * wg.k
                        {
                            if let Some(ref swz) = wg.mxfp8_swz {
                                cuda_ops::rad_cuda_janght_mxfp8_gemm_reuse_slot0_f16(
                                    wg.trellis.ptr,
                                    swz.ptr,
                                    kv_aux_loc,
                                    m_loci,
                                    wg.k as i32,
                                    wg.n as i32,
                                    0,
                                    stream,
                                );
                            } else {
                                self.exl3_proj(normed_loc, wg, kv_aux_loc, m_loci, 0, stream);
                            }
                        } else {
                            self.exl3_proj(normed_loc, wg, kv_aux_loc, m_loci, 0, stream);
                        }
                        ag_items.push((kv_aux_loc as *const c_void, self.d_kv_aux.ptr, m_loc * tc.head_dim * 2));
                    }
                }
            }
            if let (Some(is_idx), Some(_)) = (is_idx_opt, idx_k_ptr_base) {
                let islot = &self.idx_slots[is_idx];
                let idx_w_loc = (self.d_idx_w.ptr as *mut u8).add(my_row0 * tc.index_n_heads * 4) as *mut c_void;
                cuda_ops::rad_cuda_idx_weights_proj_f16(normed_loc, islot.weights.weights_proj.ptr, idx_w_loc, m_loci, tc.index_n_heads as i32, d as i32, stream);
                ag_items.push((idx_w_loc as *const c_void, self.d_idx_w.ptr, m_loc * tc.index_n_heads * 4));
            }
            comm.rdma_allgather_multi(&ag_items, stream)?;
            self.aux_stream.fork(stream);
            self.exl3_proj_aux(q_normed_peer, &lw.wq_b, q_peer, m_loci, 0, aux);
            if !fuse_q_rope {
                cuda_ops::rad_cuda_rope_yarn_f16(q_peer, std::ptr::null_mut(), m_loci, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos + peer_row0 as i32, std::ptr::null(), r_theta, r_orig, 1.0f32, aux);
            }

            let k_ptr_persist = (self.kv_caches[l].k_cache.ptr as *mut u8).add(self.layer_raw_base(l) * tc.head_dim * 2) as *mut c_void;
            let row_bytes = tc.head_dim * 2;
            let sp_u = start_pos as usize;
            let sw_ring_persist = Self::layer_sw_ring(l);
            let use_enc_k_tmp = m > sw_ring_persist - 256 || real_m < m;
            let (k_ptr_attn, sw_ring_attn) = if use_enc_k_tmp {
                let prior = sp_u.min(tc.sliding_window);
                if prior > 0 {
                    copy_ring_rows_d2d(k_ptr_persist as *const c_void, sw_ring_persist, self.d_enc_k_tmp.ptr, ENC_SCRATCH_RING, sp_u - prior, prior, row_bytes, stream)?;
                }
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, self.d_enc_k_tmp.ptr, self.d_enc_k_tmp.ptr, mi, start_pos, std::ptr::null(), ENC_SCRATCH_RING as i32, tc.head_dim as i32, stream);
                (self.d_enc_k_tmp.ptr as *const c_void, ENC_SCRATCH_RING as i32)
            } else {
                let sw_ring_l = sw_ring_persist as i32;
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, k_ptr_persist, k_ptr_persist, mi, start_pos, std::ptr::null(), sw_ring_l, tc.head_dim as i32, stream);
                (k_ptr_persist as *const c_void, sw_ring_l)
            };

            if let Some(cs_idx) = cs_idx_opt {
                let ratio = self.comp_slots[cs_idx].weights.ratio;
                let raw_off = self.comp_raw_base() * row_bytes;
                let cmp_off = (self.kv_slot_base / ratio) * row_bytes;
                let cmp_dst = (self.comp_slots[cs_idx].comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
                if ratio == 1 {
                    cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(self.d_kv.ptr, self.comp_slots[cs_idx].weights.norm.ptr, cmp_dst, mi_real, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, stream);
                } else if let (Some(ref rk), Some(_), Some(ref rg)) = (&self.comp_slots[cs_idx].raw_kv, &self.comp_slots[cs_idx].weights.wgate, &self.comp_slots[cs_idx].raw_gate) {
                    let raw_dst = (rk.ptr as *mut u8).add(raw_off) as *mut c_void;
                    let rg_dst = (rg.ptr as *mut u8).add(raw_off) as *mut c_void;
                    let c_start = start_pos / 2;
                    let n_pairs = (start_pos + mi_real) / 2 - c_start;
                    if real_m > COMP_RAW_RING - 16 {
                        let prior_carry = sp_u % ratio;
                        if prior_carry > 0 {
                            copy_ring_rows_d2d(raw_dst as *const c_void, COMP_RAW_RING, self.d_comp_raw_kv_tmp.ptr, ENC_SCRATCH_RING, sp_u - prior_carry, prior_carry, row_bytes, stream)?;
                            copy_ring_rows_d2d(rg_dst as *const c_void, COMP_RAW_RING, self.d_comp_raw_gate_tmp.ptr, ENC_SCRATCH_RING, sp_u - prior_carry, prior_carry, row_bytes, stream)?;
                        }
                        cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, self.d_comp_raw_kv_tmp.ptr, self.d_comp_raw_kv_tmp.ptr, mi_real, start_pos, std::ptr::null(), ENC_SCRATCH_RING as i32, tc.head_dim as i32, stream);
                        cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_aux.ptr, self.d_kv_aux.ptr, self.d_comp_raw_gate_tmp.ptr, self.d_comp_raw_gate_tmp.ptr, mi_real, start_pos, std::ptr::null(), ENC_SCRATCH_RING as i32, tc.head_dim as i32, stream);
                        if n_pairs > 0 {
                            cuda_ops::rad_cuda_csa2_compress_pair_f16(self.d_comp_raw_kv_tmp.ptr, self.d_comp_raw_gate_tmp.ptr, self.comp_slots[cs_idx].weights.norm.ptr, cmp_dst, c_start, n_pairs, std::ptr::null(), mi_real, ENC_SCRATCH_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, stream);
                        }
                        let keep_c = real_m.min(COMP_RAW_RING);
                        copy_ring_rows_d2d(self.d_comp_raw_kv_tmp.ptr as *const c_void, ENC_SCRATCH_RING, raw_dst, COMP_RAW_RING, sp_u + real_m - keep_c, keep_c, row_bytes, stream)?;
                        copy_ring_rows_d2d(self.d_comp_raw_gate_tmp.ptr as *const c_void, ENC_SCRATCH_RING, rg_dst, COMP_RAW_RING, sp_u + real_m - keep_c, keep_c, row_bytes, stream)?;
                    } else {
                        cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv.ptr, self.d_kv.ptr, raw_dst, raw_dst, mi_real, start_pos, std::ptr::null(), COMP_RAW_RING as i32, tc.head_dim as i32, stream);
                        cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_aux.ptr, self.d_kv_aux.ptr, rg_dst, rg_dst, mi_real, start_pos, std::ptr::null(), COMP_RAW_RING as i32, tc.head_dim as i32, stream);
                        if n_pairs > 0 {
                            cuda_ops::rad_cuda_csa2_compress_pair_f16(raw_dst, rg_dst, self.comp_slots[cs_idx].weights.norm.ptr, cmp_dst, c_start, n_pairs, std::ptr::null(), mi_real, COMP_RAW_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, stream);
                        }
                    }
                }
            }

            if let Some(is_idx) = is_idx_opt {
                let islot = &self.idx_slots[is_idx];
                let idx_k_off = (self.kv_slot_base / (comp_ratio as usize)) * 144;
                let idx_slot_cap = (self.kv_slot_ctx / (comp_ratio as usize)).max(1) as i32;
                if !skip_comp_idx_k_write {
                    if let (Some(ref wk), Some(ref k_norm), Some(ref kc)) = (&islot.weights.wk, &islot.weights.k_norm, &islot.k_cache) {
                        let c_start = start_pos / comp_ratio;
                        let n_new = (start_pos + mi_real) / comp_ratio - c_start;
                        if n_new > 0 {
                            let kc_slot = (kc.ptr as *mut u8).add(idx_k_off) as *mut c_void;
                            cuda_ops::rad_cuda_idx_gather_comp_new_f16(comp_ptr, self.d_kv_aux.ptr, c_start, n_new, std::ptr::null(), mi_real, comp_ratio, comp_cap, stream);
                            self.exl3_proj(self.d_kv_aux.ptr, wk, self.d_idx_k_tmp.ptr, n_new, 0, stream);
                            cuda_ops::rad_cuda_idx_k_norm_rope_scatter_f16(self.d_idx_k_tmp.ptr, k_norm.ptr, kc_slot, c_start, n_new, std::ptr::null(), mi_real, comp_ratio, idx_slot_cap, tc.qk_rope_head_dim as i32, r_theta, r_orig, tc.rms_norm_eps, stream);
                        }
                    }
                }
                if let Some(k_ptr_base) = idx_k_ptr_base {
                    let k_ptr_idx = (k_ptr_base as *const u8).add(idx_k_off) as *const c_void;
                    let cand_topk = tc.candidate_topk_blocks as i32;
                    let cand_keys = (tc.candidate_topk_blocks * tc.candidate_block_size.max(1)) as i32;
                    let cand_ptr = self
                        .d_idx_cand_blks
                        .as_ref()
                        .map(|b| (b.ptr as *mut u8).add(cand_row_off * tc.candidate_topk_blocks * 4) as *mut c_void)
                        .unwrap_or(std::ptr::null_mut());
                    let cand_ok = !cand_ptr.is_null() && cand_topk > 0 && comp_ratio == 1 && n_comp_end > cand_keys && cand_row_off + m <= MAX_DEC_PREFILL;
                    let cand_mode = if !cand_ok { 0 } else if l == tc.candidate_source_layer_id { 1 } else if l > tc.candidate_source_layer_id { 2 } else { 0 };
                    let score_stride = ((n_comp_end + 15) & !15).max(512).min((self.max_ctx as i32).max(512));
                    let max_idx_rows = ((16 * self.max_ctx) / (score_stride.max(1) as usize)).max(1) as i32;
                    let idx_row_blk = max_idx_rows.min(mi);
                    let h0 = compute_dsa_split_h0(start_pos, mi);
                    let idx_row_bytes = tc.index_topk * 4;
                    let idx_big_bytes = (h0.max(mi - h0) as usize) * idx_row_bytes;
                    let cand_row_bytes = tc.candidate_topk_blocks * 4;
                    let cand_big_bytes = (h0.max(mi - h0) as usize) * cand_row_bytes;
                    if n_comp_end >= 2048
                        && mi >= 1024
                        && idx_big_bytes <= 50 * 1024 * 1024
                        && (cand_mode != 1 || cand_big_bytes <= 50 * 1024 * 1024)
                    {
                        let (r_beg, r_cnt) = if self.rank == 0 { (0, h0) } else { (h0, mi - h0) };
                        let qn_idx = (self.d_q_normed.ptr as *const u8).add((r_beg as usize) * tc.q_lora_rank * 2) as *const c_void;
                        let iq_idx = (self.d_idx_q.ptr as *mut u8).add((r_beg as usize) * tc.index_n_heads * tc.index_head_dim * 2) as *mut c_void;
                        self.exl3_proj(qn_idx, &islot.weights.wq_b, iq_idx, r_cnt, 0, stream);
                        cuda_ops::rad_cuda_rope_yarn_f16(iq_idx, std::ptr::null_mut(), r_cnt, tc.index_n_heads as i32, 0, tc.index_head_dim as i32, tc.qk_rope_head_dim as i32, start_pos + r_beg, std::ptr::null(), r_theta, r_orig, 1.0f32, stream);
                        let mut off = 0i32;
                        while off < r_cnt {
                            let nr = (r_cnt - off).min(idx_row_blk);
                            cuda_ops::rad_cuda_idx_score_topk512_range_f16(self.d_idx_q.ptr, k_ptr_idx, self.d_idx_w.ptr, self.d_idx_scores.ptr, self.d_idx_topk.ptr, cand_ptr, cand_mode, cand_topk, r_beg + off, nr, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, comp_ratio, n_comp_end, score_stride, tc.index_topk as i32, stream);
                            off += nr;
                        }
                        let idx_slot = comm.next_rs_slot();
                        let (s_ptr, r_ptr) = comm.rdma_ptrs_slot(idx_slot).unwrap();
                        let row_bytes = idx_row_bytes;
                        let big_bytes = idx_big_bytes;
                        let src_off = (r_beg as usize) * row_bytes;
                        let my_bytes = (r_cnt as usize) * row_bytes;
                        let peer_off = if self.rank == 0 { (h0 as usize) * row_bytes } else { 0 };
                        let peer_bytes = if self.rank == 0 { ((mi - h0) as usize) * row_bytes } else { (h0 as usize) * row_bytes };
                        comm.rdma_drain_slot(idx_slot);
                        let _ = rad_cuda::copy_d2d_async(s_ptr, (self.d_idx_topk.ptr as *const u8).add(src_off) as *const c_void, my_bytes, stream);
                        let _ = rad_cuda::sync_stream(stream);
                        let _ = comm.rdma_exchange_mapped_slot(big_bytes, idx_slot);
                        let _ = rad_cuda::copy_d2d_async((self.d_idx_topk.ptr as *mut u8).add(peer_off) as *mut c_void, r_ptr, peer_bytes, stream);
                        if cand_mode == 1 && !cand_ptr.is_null() {
                            let c_slot = comm.next_rs_slot();
                            let (cs_ptr, cr_ptr) = comm.rdma_ptrs_slot(c_slot).unwrap();
                            let c_row_bytes = tc.candidate_topk_blocks * 4;
                            let c_big_bytes = (h0.max(mi - h0) as usize) * c_row_bytes;
                            let c_src_off = (r_beg as usize) * c_row_bytes;
                            let c_my_bytes = (r_cnt as usize) * c_row_bytes;
                            let c_peer_off = if self.rank == 0 { (h0 as usize) * c_row_bytes } else { 0 };
                            let c_peer_bytes = if self.rank == 0 { ((mi - h0) as usize) * c_row_bytes } else { (h0 as usize) * c_row_bytes };
                            comm.rdma_drain_slot(c_slot);
                            let _ = rad_cuda::copy_d2d_async(cs_ptr, (cand_ptr as *const u8).add(c_src_off) as *const c_void, c_my_bytes, stream);
                            let _ = rad_cuda::sync_stream(stream);
                            let _ = comm.rdma_exchange_mapped_slot(c_big_bytes, c_slot);
                            let _ = rad_cuda::copy_d2d_async((cand_ptr as *mut u8).add(c_peer_off) as *mut c_void, cr_ptr, c_peer_bytes, stream);
                        }
                    } else {
                        self.exl3_proj(self.d_q_normed.ptr, &islot.weights.wq_b, self.d_idx_q.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_rope_yarn_f16(self.d_idx_q.ptr, std::ptr::null_mut(), mi, tc.index_n_heads as i32, 0, tc.index_head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, std::ptr::null(), r_theta, r_orig, 1.0f32, stream);
                        let mut off = 0i32;
                        while off < mi {
                            let nr = (mi - off).min(idx_row_blk);
                            cuda_ops::rad_cuda_idx_score_topk512_range_f16(self.d_idx_q.ptr, k_ptr_idx, self.d_idx_w.ptr, self.d_idx_scores.ptr, self.d_idx_topk.ptr, cand_ptr, cand_mode, cand_topk, off, nr, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, comp_ratio, n_comp_end, score_stride, tc.index_topk as i32, stream);
                            off += nr;
                        }
                    }
                }
            }
            self.aux_stream.join(stream);

            let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
            let sw = tc.sliding_window as i32;
            let k_ptr = k_ptr_attn;
            let sw_ring_l = sw_ring_attn;
            if fused_fp8_woa {
                let mqa_rope_dim = if fuse_q_rope {
                    -(tc.qk_rope_head_dim as i32)
                } else {
                    tc.qk_rope_head_dim as i32
                };
                if use_dsa && is_comp && !comp_ptr.is_null() {
                    cuda_ops::rad_cuda_mqa_attn_sink_sparse_fp8_woa_f16(self.ptr_q(), k_ptr, comp_ptr, self.d_idx_topk.ptr, sink_ptr, self.ptr_attn_out(), mi, n_heads_local as i32, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, sw_ring_l, sw, tc.index_topk as i32, attn_scale, mqa_rope_dim, r_theta, r_orig, stream);
                } else {
                    cuda_ops::rad_cuda_mqa_attn_sink_causal_fp8_woa_f16(self.ptr_q(), k_ptr, comp_ptr, sink_ptr, self.ptr_attn_out(), mi, n_heads_local as i32, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, sw_ring_l, sw, comp_ratio, attn_scale, mqa_rope_dim, r_theta, r_orig, stream);
                }
                if use_enc_k_tmp {
                    let keep = if can_skip_dec { real_m.min(tc.sliding_window) } else { real_m.min(sw_ring_persist) };
                    copy_ring_rows_d2d(self.d_enc_k_tmp.ptr as *const c_void, ENC_SCRATCH_RING, k_ptr_persist, sw_ring_persist, sp_u + real_m - keep, keep, row_bytes, stream)?;
                }
                let s0 = &lw.wo_a_slices[0];
                let xfer_bytes = if use_i8_comm { (half_elems / 32) * 36 } else { half_elems * 2 };
                let can_split_wo_a = (m_loc & 127) == 0
                    && (peer_row0 & 127) == 0
                    && (my_row0 & 127) == 0;
                if xfer_bytes <= 50 * 1024 * 1024 {
                    let ar1_slot = comm.next_rs_slot();
                    if let Some((s_ptr, r_ptr)) = comm.rdma_ptrs_slot(ar1_slot) {
                        let wo_mid_peer = (self.ptr_wo_mid() as *mut u8).add(peer_row0 * lw.wo_b.k * 2) as *mut c_void;
                        let wo_mid_my = (self.ptr_wo_mid() as *mut u8).add(my_row0 * lw.wo_b.k * 2) as *mut c_void;
                        let my_branch_dst = (self.d_branch_out.ptr as *mut u8).add(my_row0 * d * 2) as *mut c_void;
                        let peer_branch_dst = (self.d_branch_out.ptr as *mut u8).add(peer_row0 * d * 2) as *mut c_void;
                        let aux = self.aux_stream.stream;
                        comm.rdma_drain_slot(ar1_slot);
                        if can_split_wo_a {
                            cuda_ops::rad_cuda_janght_mxfp8_batched_group_prequant_slice_f16(
                                self.ptr_attn_out(),
                                lw.wo_a_mxfp8_w.as_ptr(),
                                lw.wo_a_mxfp8_swz.as_ptr(),
                                wo_mid_peer,
                                mi,
                                peer_row0 as i32,
                                m_loci,
                                lw.wo_a_slices.len() as i32,
                                s0.k as i32,
                                s0.n as i32,
                                stream,
                            );
                        } else {
                            cuda_ops::rad_cuda_janght_mxfp8_batched_group_prequant_f16(
                                self.ptr_attn_out(),
                                lw.wo_a_mxfp8_w.as_ptr(),
                                lw.wo_a_mxfp8_swz.as_ptr(),
                                self.ptr_wo_mid(),
                                mi,
                                lw.wo_a_slices.len() as i32,
                                s0.k as i32,
                                s0.n as i32,
                                stream,
                            );
                        }
                        self.exl3_proj(wo_mid_peer as *const c_void, &lw.wo_b, peer_branch_dst, m_loci, 0, stream);
                        if use_i8_comm {
                            cuda_ops::rad_cuda_quant_f16_to_i8_blk32(peer_branch_dst as *const c_void, s_ptr, half_elems as i32, stream);
                        } else {
                            rad_cuda::copy_d2d_async(s_ptr, peer_branch_dst as *const c_void, xfer_bytes, stream).map_err(CudaFail)?;
                        }
                        self.aux_stream.fork(stream);
                        if can_split_wo_a {
                            cuda_ops::rad_cuda_janght_mxfp8_batched_group_prequant_slice_f16(
                                self.ptr_attn_out(),
                                lw.wo_a_mxfp8_w.as_ptr(),
                                lw.wo_a_mxfp8_swz.as_ptr(),
                                wo_mid_my,
                                mi,
                                my_row0 as i32,
                                m_loci,
                                lw.wo_a_slices.len() as i32,
                                s0.k as i32,
                                s0.n as i32,
                                aux,
                            );
                        }
                        self.exl3_proj_aux(wo_mid_my as *const c_void, &lw.wo_b, my_branch_dst, m_loci, 0, aux);
                        rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                        if let Some(t0) = tp0 {
                            *t_attn_us += t0.elapsed().as_secs_f64() * 1e6;
                        }
                        let tp1 = if do_prof { Some(Instant::now()) } else { None };
                        comm.rdma_exchange_mapped_slot(xfer_bytes, ar1_slot)?;
                        if let Some(t1) = tp1 {
                            *t_ar1_us += t1.elapsed().as_secs_f64() * 1e6;
                        }
                        self.aux_stream.join(stream);
                        let peer_ptr = if use_i8_comm {
                            cuda_ops::rad_cuda_dequant_i8_blk32_to_f16(r_ptr, peer_branch_dst, half_elems as i32, stream);
                            peer_branch_dst as *const c_void
                        } else {
                            r_ptr as *const c_void
                        };
                        overlapped_ar1 = Some((my_branch_dst as *const c_void, peer_ptr));
                    }
                }
                if overlapped_ar1.is_none() {
                    cuda_ops::rad_cuda_janght_mxfp8_batched_group_prequant_f16(
                        self.ptr_attn_out(),
                        lw.wo_a_mxfp8_w.as_ptr(),
                        lw.wo_a_mxfp8_swz.as_ptr(),
                        self.ptr_wo_mid(),
                        mi,
                        lw.wo_a_slices.len() as i32,
                        s0.k as i32,
                        s0.n as i32,
                        stream,
                    );
                    self.exl3_proj(self.ptr_wo_mid(), &lw.wo_b, self.d_branch_out.ptr, mi, 0, stream);
                }
            } else {
                if use_dsa && is_comp && !comp_ptr.is_null() {
                    cuda_ops::rad_cuda_mqa_attn_sink_sparse_f16(self.ptr_q(), k_ptr, comp_ptr, self.d_idx_topk.ptr, sink_ptr, self.ptr_attn_out(), self.d_z_scratch.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, sw_ring_l, sw, tc.index_topk as i32, attn_scale, tc.qk_rope_head_dim as i32, r_theta, r_orig, stream);
                } else {
                    cuda_ops::rad_cuda_mqa_attn_sink_causal_f16(self.ptr_q(), k_ptr, k_ptr, comp_ptr, sink_ptr, self.ptr_attn_out(), self.d_z_scratch.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), self.kv_slot_ctx as i32, sw_ring_l, sw, comp_ratio, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, r_theta, r_orig, stream);
                }
                if use_enc_k_tmp {
                    let keep = if can_skip_dec { real_m.min(tc.sliding_window) } else { real_m.min(sw_ring_persist) };
                    copy_ring_rows_d2d(self.d_enc_k_tmp.ptr as *const c_void, ENC_SCRATCH_RING, k_ptr_persist, sw_ring_persist, sp_u + real_m - keep, keep, row_bytes, stream)?;
                }
                self.enqueue_wo_proj(l, m, self.d_branch_out.ptr, stream);
            }
        }
        let (b_self, b_peer) = if let Some(pair) = overlapped_ar1 {
            pair
        } else {
            if let Some(t0) = tp0 {
                rad_cuda::sync_device().map_err(CudaFail)?;
                *t_attn_us += t0.elapsed().as_secs_f64() * 1e6;
            }
            let tp1 = if do_prof { Some(Instant::now()) } else { None };
            let ar1_slot = comm.next_rs_slot();
            let pair = self.exchange_half_f16_or_i8(self.d_branch_out.ptr, m_loc, d, ar1_slot, use_i8_comm, comm, stream)?;
            if let Some(t1) = tp1 {
                *t_ar1_us += t1.elapsed().as_secs_f64() * 1e6;
            }
            pair
        };

        let tp2 = if do_prof { Some(Instant::now()) } else { None };
        let tk = tc.num_experts_per_tok as i32;
        let topk_ids_loc = unsafe { (self.d_topk_ids.ptr as *mut u8).add(my_row0 * (tk as usize) * 4) as *mut c_void };
        let topk_wts_loc = unsafe { (self.d_topk_weights.ptr as *mut u8).add(my_row0 * (tk as usize) * 4) as *mut c_void };
        unsafe {
            let lw = &self.layers[l];
            let aux = self.aux_stream.stream;
            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, normed_loc, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
            self.aux_stream.fork(stream);
            let shared_g_my = self.d_shared_g.ptr;
            let shared_out_my = (self.d_shared_out.ptr as *mut u8).add(my_row0 * d * 2) as *mut c_void;
            self.shared_gu_swiglu_proj(normed_loc, lw, shared_g_my, m_loci, tc.swiglu_limit, true, aux);
            self.exl3_proj_prerot_aux(shared_g_my, &lw.shared_w2, shared_out_my, m_loci, 0, aux);
            self.moe_route_layer_prequant_ptrs(normed_loc, topk_ids_loc, topk_wts_loc, lw, m_loci, tc.n_routed_experts as i32, tk, tc.routed_scaling_factor, 1.0f32, 0, false, stream);
        }
        let norm_i8_bytes = (half_elems / 32) * 36;
        let ids_bytes = m_loc * (tk as usize) * 4;
        let wts_bytes = m_loc * (tk as usize) * 4;
        let tot_i8_bytes = norm_i8_bytes + ids_bytes + wts_bytes;
        let mut did_i8_ag = false;
        if use_i8_comm && tot_i8_bytes <= 50 * 1024 * 1024 {
            let ag_slot = comm.next_rs_slot();
            if let Some((s_ptr, r_ptr)) = comm.rdma_ptrs_slot(ag_slot) {
                comm.rdma_drain_slot(ag_slot);
                unsafe {
                    cuda_ops::rad_cuda_quant_f16_to_i8_blk32(normed_loc as *const c_void, s_ptr, half_elems as i32, stream);
                    let sp_ids = (s_ptr as *mut u8).add(norm_i8_bytes) as *mut c_void;
                    let sp_wts = (s_ptr as *mut u8).add(norm_i8_bytes + ids_bytes) as *mut c_void;
                    rad_cuda::copy_d2d_async(sp_ids, topk_ids_loc as *const c_void, ids_bytes, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async(sp_wts, topk_wts_loc as *const c_void, wts_bytes, stream).map_err(CudaFail)?;
                }
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                comm.rdma_exchange_mapped_slot(tot_i8_bytes, ag_slot)?;
                unsafe {
                    let topk_ids_peer = (self.d_topk_ids.ptr as *mut u8).add(peer_row0 * (tk as usize) * 4) as *mut c_void;
                    let topk_wts_peer = (self.d_topk_weights.ptr as *mut u8).add(peer_row0 * (tk as usize) * 4) as *mut c_void;
                    let rp_ids = (r_ptr as *const u8).add(norm_i8_bytes) as *const c_void;
                    let rp_wts = (r_ptr as *const u8).add(norm_i8_bytes + ids_bytes) as *const c_void;
                    cuda_ops::rad_cuda_dequant_i8_blk32_to_f16(r_ptr, normed_peer, half_elems as i32, stream);
                    rad_cuda::copy_d2d_async(topk_ids_peer, rp_ids, ids_bytes, stream).map_err(CudaFail)?;
                    rad_cuda::copy_d2d_async(topk_wts_peer, rp_wts, wts_bytes, stream).map_err(CudaFail)?;
                }
                did_i8_ag = true;
            }
        }
        if !did_i8_ag {
            comm.rdma_allgather_multi(
                &[
                    (normed_loc as *const c_void, self.d_normed.ptr, m_loc * d * 2),
                    (topk_ids_loc as *const c_void, self.d_topk_ids.ptr, ids_bytes),
                    (topk_wts_loc as *const c_void, self.d_topk_weights.ptr, wts_bytes),
                ],
                stream,
            )?;
        }
        let q_bytes = (half_elems / 32) * 36;
        let can_ovl_ar2 = self.world == 2
            && use_i8_comm
            && m_loc >= 512
            && self.layers[l].janght_moe.is_some()
            && q_bytes <= 50 * 1024 * 1024
            && comm.rdma_ptrs().is_some();
        let mut overlapped_ar2: Option<(*const c_void, *const c_void)> = None;
        unsafe {
            let lw = &self.layers[l];
            let aux = self.aux_stream.stream;
            self.aux_stream.fork(stream);
            let shared_g_peer = self.d_shared_g.ptr;
            let shared_out_peer = (self.d_shared_out.ptr as *mut u8).add(peer_row0 * d * 2) as *mut c_void;
            self.shared_gu_swiglu_proj(normed_peer as *const c_void, lw, shared_g_peer, m_loci, tc.swiglu_limit, true, aux);
            self.exl3_proj_prerot_aux(shared_g_peer, &lw.shared_w2, shared_out_peer, m_loci, 0, aux);
            if can_ovl_ar2 {
                let ar2_slot = comm.next_rs_slot();
                if let Some((s_ptr, r_ptr)) = comm.rdma_ptrs_slot(ar2_slot) {
                    let my_branch_dst = (self.d_branch_out.ptr as *mut u8).add(my_row0 * d * 2) as *mut c_void;
                    let peer_branch_dst = (self.d_branch_out.ptr as *mut u8).add(peer_row0 * d * 2) as *mut c_void;
                    comm.rdma_drain_slot(ar2_slot);
                    self.moe_experts_and_combine(lw, tk, mi, true, std::ptr::null_mut(), stream);
                    self.aux_stream.join(stream);
                    cuda_ops::rad_cuda_moe_combine_i8_blk32_rows(
                        self.ptr_moe_outs(),
                        std::ptr::null(),
                        self.d_topk_weights.ptr as *const f32,
                        self.d_shared_out.ptr,
                        s_ptr,
                        peer_row0 as i32,
                        m_loci,
                        d as i32,
                        tk,
                        stream,
                    );
                    self.aux_stream.fork(stream);
                    cuda_ops::rad_cuda_moe_combine_rows_f16(
                        self.ptr_moe_outs(),
                        std::ptr::null(),
                        self.d_topk_weights.ptr as *const f32,
                        self.d_shared_out.ptr,
                        self.d_branch_out.ptr,
                        my_row0 as i32,
                        m_loci,
                        d as i32,
                        tk,
                        aux,
                    );
                    rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                    if let Some(t2) = tp2 {
                        *t_ffn_us += t2.elapsed().as_secs_f64() * 1e6;
                    }
                    let tp3 = if do_prof { Some(Instant::now()) } else { None };
                    comm.rdma_exchange_mapped_slot(q_bytes, ar2_slot)?;
                    if let Some(t3) = tp3 {
                        *t_ar2_us += t3.elapsed().as_secs_f64() * 1e6;
                    }
                    cuda_ops::rad_cuda_dequant_i8_blk32_to_f16(r_ptr, peer_branch_dst, half_elems as i32, stream);
                    self.aux_stream.join(stream);
                    overlapped_ar2 = Some((my_branch_dst as *const c_void, peer_branch_dst as *const c_void));
                }
            }
            if overlapped_ar2.is_none() {
                self.moe_experts_and_combine(lw, tk, mi, true, self.d_branch_out.ptr, stream);
            }
        }
        let (b_self2, b_peer2) = if let Some(pair) = overlapped_ar2 {
            pair
        } else {
            if let Some(t2) = tp2 {
                rad_cuda::sync_device().map_err(CudaFail)?;
                *t_ffn_us += t2.elapsed().as_secs_f64() * 1e6;
            }
            let tp3 = if do_prof { Some(Instant::now()) } else { None };
            let ar2_slot = comm.next_rs_slot();
            let pair = self.exchange_half_f16_or_i8(self.d_branch_out.ptr, m_loc, d, ar2_slot, use_i8_comm, comm, stream)?;
            if let Some(t3) = tp3 {
                *t_ar2_us += t3.elapsed().as_secs_f64() * 1e6;
            }
            pair
        };

        let next_is_engram = l + 1 < self.layers.len() && self.engram_layers.iter().any(|e| e.layer_id == l + 1);
        if l + 1 < 20 && l + 1 < self.layers.len() {
            unsafe {
                if !next_is_engram {
                    let nlw = &self.layers[l + 1];
                    cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self2, b_peer2, nlw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&nlw.hc_attn_fn_i8), nlw.hc_attn_fn_sc.ptr, nlw.hc_attn_base.ptr, nlw.hc_attn_scale.ptr, self.d_pre_b.ptr, nlw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, normed_loc, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                } else {
                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, stream);
                }
            }
        } else if l == 19 && l + 1 < self.layers.len() {
            if can_skip_dec {
                unsafe {
                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, b_self2, b_peer2, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, self.layers[l + 1].attn_norm.ptr, normed_loc, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                }
                if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == 20) {
                    let kv_loc = unsafe { (self.d_kv.ptr as *mut u8).add(my_row0 * tc.head_dim * 2) as *mut c_void };
                    unsafe {
                        self.exl3_proj(normed_loc, &self.comp_slots[cs_idx].weights.wkv, kv_loc, m_loci, 0, stream);
                    }
                    comm.rdma_allgather_bytes(kv_loc, self.d_kv.ptr, m_loc * tc.head_dim * 2, 0, stream)?;
                } else {
                    comm.rdma_allgather_bytes(normed_loc, self.d_normed.ptr, m_loc * d * 2, 0, stream)?;
                }
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            } else if l20_shrink_rs {
                unsafe {
                    let nlw = &self.layers[l + 1];
                    cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self2, b_peer2, nlw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&nlw.hc_attn_fn_i8), nlw.hc_attn_fn_sc.ptr, nlw.hc_attn_base.ptr, nlw.hc_attn_scale.ptr, self.d_pre_b.ptr, nlw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, normed_loc, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                }
                if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == 20) {
                    let kv_loc = unsafe { (self.d_kv.ptr as *mut u8).add(my_row0 * tc.head_dim * 2) as *mut c_void };
                    unsafe {
                        self.exl3_proj(normed_loc, &self.comp_slots[cs_idx].weights.wkv, kv_loc, m_loci, 0, stream);
                    }
                    comm.rdma_allgather_bytes(kv_loc, self.d_kv.ptr, m_loc * tc.head_dim * 2, 0, stream)?;
                }
                let dec_tail = 2560usize;
                let tail_start = real_m - dec_tail;
                if dec_tail_rs {
                    self.reshard_rs_window(m_loc, tail_start, dec_tail, comm, stream)?;
                } else {
                    self.allgather_rs_window(m_loc, tail_start, dec_tail, comm, stream)?;
                }
            } else {
                unsafe {
                    let nlw = &self.layers[l + 1];
                    cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self2, b_peer2, nlw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&nlw.hc_attn_fn_i8), nlw.hc_attn_fn_sc.ptr, nlw.hc_attn_base.ptr, nlw.hc_attn_scale.ptr, self.d_pre_b.ptr, nlw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, normed_loc, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                    rad_cuda::copy_d2d_async(self.ptr_attn_out(), self.d_streams.ptr, m_loc * 4 * d * 2, stream).map_err(CudaFail)?;
                }
                comm.rdma_allgather_bytes(self.ptr_attn_out(), self.d_streams.ptr, m_loc * 4 * d * 2, 0, stream)?;
                comm.rdma_allgather_multi(
                    &[
                        (normed_loc as *const c_void, self.d_normed.ptr, m_loc * d * 2),
                        (self.d_h_coeff.ptr as *const c_void, self.d_h_coeff.ptr, m_loc * 24 * 4),
                        (self.d_pre_a.ptr as *const c_void, self.d_pre_a.ptr, m_loc * 4 * 4),
                        (self.d_pre_b.ptr as *const c_void, self.d_pre_b.ptr, m_loc * 4 * 4),
                    ],
                    stream,
                )?;
                rad_cuda::sync_stream(stream).map_err(CudaFail)?;
            }
        } else if dec_tail_rs && l >= 20 && l <= 35 && l + 1 < self.layers.len() {
            unsafe {
                let nlw = &self.layers[l + 1];
                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self2, b_peer2, nlw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&nlw.hc_attn_fn_i8), nlw.hc_attn_fn_sc.ptr, nlw.hc_attn_base.ptr, nlw.hc_attn_scale.ptr, self.d_pre_b.ptr, nlw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, normed_loc, m_loci, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
            }
            if l == 21 {
                self.reshard_rs_window(m_loc, 256, 2304, comm, stream)?;
            } else if l == 23 {
                self.reshard_rs_window(m_loc, 256, 2048, comm, stream)?;
            } else if l == 25 {
                self.reshard_rs_window(m_loc, 256, 1792, comm, stream)?;
            } else if l == 27 {
                self.reshard_rs_window(m_loc, 256, 1536, comm, stream)?;
            } else if l == 29 {
                self.reshard_rs_window(m_loc, 256, 1280, comm, stream)?;
            } else if l == 31 {
                self.reshard_rs_window(m_loc, 256, 1024, comm, stream)?;
            } else if l == 33 {
                self.reshard_rs_window(m_loc, 256, 768, comm, stream)?;
            } else if l == 35 {
                self.allgather_rs_window(m_loc, 256, 512, comm, stream)?;
                if let Some(ref cand_b) = self.d_idx_cand_blks {
                    let c_row = tc.candidate_topk_blocks * 4;
                    if 2560 * c_row <= cand_b.len {
                        unsafe {
                            let sp = (cand_b.ptr as *const u8).add(2048 * c_row) as *const c_void;
                            rad_cuda::copy_d2d_async(cand_b.ptr, sp, 512 * c_row, stream).map_err(CudaFail)?;
                        }
                        rad_cuda::sync_stream(stream).map_err(CudaFail)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn capture_mega_layer_graph(
        &mut self,
        cur_m: usize,
        cur_start_pos: i32,
        comm: &Tp2Comm,
    ) -> Result<(usize, usize, u64, usize, usize, bool)> {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let cur_mi = cur_m as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let n_layers = self.layers.len();
        let mut mode_hash: u64 = 0xcbf29ce484222325;
        let mut layer_dsa: Vec<(bool, i32)> = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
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
            let cand_topk = tc.candidate_topk_blocks as i32;
            let cand_keys = (tc.candidate_topk_blocks * tc.candidate_block_size.max(1)) as i32;
            let cand_ok_l = use_dsa
                && self.d_idx_cand_blks.is_some()
                && cand_topk > 0
                && comp_ratio == 1
                && n_comp_end > cand_keys
                && cur_m <= MAX_DEC_PREFILL
                && l >= tc.candidate_source_layer_id;
            let base_ctas = (n_heads_local / 16) * cur_m;
            let attn_mode: u16 = if use_dsa {
                let base_m: u16 = if is_idx_src { 16u16 } else { 15u16 };
                if cand_ok_l { base_m | 32u16 } else { base_m }
            } else if cur_m <= 16 && base_ctas < 48 {
                2
            } else if cur_m >= 32 && (n_heads_local % 32) == 0 {
                3
            } else {
                1
            };
            mode_hash ^= attn_mode as u64;
            mode_hash = mode_hash.wrapping_mul(0x100000001b3);
            layer_dsa.push((use_dsa, if cand_ok_l { cand_keys + 1 } else { 0 }));
        }
        let mkey = (0usize, cur_m, mode_hash, self.kv_slot_base, self.kv_slot_ctx, self.dsa_slot_valid);
        if !self.mega_layer_graphs.contains_key(&mkey) {
            let (rs0, rr0) = comm.rdma_ptrs_slot(0).unwrap();
            let (rs1, rr1) = comm.rdma_ptrs_slot(1).unwrap();
            let branch_dst0 = rs0;
            let branch_dst1 = rs1;
            let d_sp_ptr = self.d_start_pos.ptr as *const i32;
            let n_bytes = cur_m * d * 2;
            let use_hoisted_rope = hoist_rope_cs_enabled()
                && cur_m <= 48
                && tc.head_dim == 512
                && tc.qk_rope_head_dim == 64
                && tc.rope_scaling.original_max_position_embeddings > 0;
            let segs = self.ring_engram_segments(n_layers);
            let mut g_segs = Vec::with_capacity(segs.len());
            for (si, &(s_beg, s_end, _)) in segs.iter().enumerate() {
                let is_last = si + 1 == segs.len();
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
                        if use_hoisted_rope {
                            let has_s0 = (s_beg..s_end).any(|l| tc.compress_ratios.get(l).copied().unwrap_or(0) == 0);
                            let has_s1 = (s_beg..s_end).any(|l| tc.compress_ratios.get(l).copied().unwrap_or(0) > 0);
                            if has_s0 {
                                cuda_ops::rad_cuda_janght_precompute_rope_cs(
                                    cur_mi,
                                    cur_start_pos,
                                    d_sp_ptr,
                                    std::ptr::null(),
                                    tc.qk_rope_head_dim as i32,
                                    tc.rope_theta,
                                    0,
                                    1.0f32,
                                    0,
                                    gs,
                                );
                            }
                            if has_s1 {
                                cuda_ops::rad_cuda_janght_precompute_rope_cs(
                                    cur_mi,
                                    cur_start_pos,
                                    d_sp_ptr,
                                    std::ptr::null(),
                                    tc.qk_rope_head_dim as i32,
                                    tc.compress_rope_theta,
                                    tc.rope_scaling.original_max_position_embeddings as i32,
                                    1.0f32,
                                    1,
                                    gs,
                                );
                            }
                        }
                        for l in s_beg..s_end {
                            let eng_opt = self.engram_layers.iter().position(|e| e.layer_id == l);
                            if let Some(e_idx) = eng_opt {
                                if l > 0 {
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
                                }
                                self.enqueue_engram_wkv_gate_from(e_idx, self.h_engram_stage[e_idx].ptr, cur_m, comm, true, gs);
                            }
                            let (use_dsa_l, n_comp_grid_l) = layer_dsa[l];
                            let prev_mix = if l > 0 && eng_opt.is_none() {
                                Some((rs1 as *const c_void, rr1 as *const c_void))
                            } else {
                                None
                            };
                            self.enqueue_attn_half(l, cur_m, cur_start_pos, d_sp_ptr, prev_mix, branch_dst0, use_dsa_l, n_comp_grid_l, None, 0, false, use_hoisted_rope, gs);
                            comm.rdma_ring_enqueue(0, n_bytes, gs);
                            self.enqueue_ffn_half(l, cur_mi, rs0 as *const c_void, rr0 as *const c_void, branch_dst1, gs);
                            comm.rdma_ring_enqueue(1, n_bytes, gs);
                        }
                        if is_last {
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
                            self.maybe_tap_final_layer(cur_mi, gs);
                        }
                    })
                }
                .map_err(CudaFail)?;
                g_segs.push(g);
            }
            if self.mega_layer_graphs.len() >= 48 {
                let cur_base = self.kv_slot_base;
                let cur_ctx = self.kv_slot_ctx;
                self.mega_layer_graphs.retain(|k, _| k.3 == cur_base && k.4 == cur_ctx);
                if self.mega_layer_graphs.len() >= 48 {
                    self.mega_layer_graphs.clear();
                }
                Self::trim_host_heap();
            }
            self.mega_layer_graphs.insert(mkey, g_segs);
        }
        Ok(mkey)
    }

    pub(crate) fn capture_head_mtp_graph(&mut self, m: usize, comm: &Tp2Comm) -> Result<(usize, usize, usize, bool)> {
        let hkey = (m, self.kv_slot_base, self.kv_slot_ctx, tune_use_cert_head());
        if !self.head_mtp_graphs.contains_key(&hkey) {
            let has_mtp = self.mtp.is_some();
            let d_sp = self.d_start_pos.ptr as *const i32;
            let g = unsafe {
                CudaCapturedGraph::capture(|gs| {
                    if has_mtp {
                        self.aux_stream.fork(gs);
                        if let Some(ref mtp) = self.mtp {
                            self.enqueue_update_mtp_aux(mtp, m as i32, 0, d_sp, self.aux_stream.stream);
                        }
                    }
                    self.head_proj_cert_argmax(self.d_normed.ptr, m as i32, comm, gs);
                    if has_mtp {
                        self.aux_stream.join(gs);
                    }
                })
            }
            .map_err(CudaFail)?;
            self.head_mtp_graphs.insert(hkey, g);
        }
        Ok(hkey)
    }

    pub(crate) fn capture_mega_tree_graph(&mut self, m: usize, start_pos: i32, comm: &Tp2Comm) -> Result<(u64, usize, usize, usize, bool)> {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let mi = m as i32;
        let n_layers = self.layers.len();
        let segs = self.ring_engram_segments(n_layers);
        let (rs0, rr0) = comm.rdma_ptrs_slot(0).unwrap();
        let (rs1, rr1) = comm.rdma_ptrs_slot(1).unwrap();
        let branch_dst0 = rs0;
        let branch_dst1 = rs1;
        let d_sp_ptr = self.d_start_pos.ptr as *const i32;
        let n_bytes = m * d * 2;
        let mut dsa_mask: u64 = 0;
        let mut layer_dsa: Vec<(bool, i32)> = Vec::with_capacity(n_layers);
        let cand_topk = tc.candidate_topk_blocks as i32;
        let cand_keys = (tc.candidate_topk_blocks * tc.candidate_block_size.max(1)) as i32;
        for l in 0..n_layers {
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
            let use_dsa_l = self.dsa_slot_valid && !self.idx_slots.is_empty() && is_comp && n_comp_end > tc.index_topk as i32;
            let cand_ok_l = use_dsa_l
                && self.d_idx_cand_blks.is_some()
                && cand_topk > 0
                && comp_ratio == 1
                && n_comp_end > cand_keys
                && m <= MAX_DEC_PREFILL
                && l >= tc.candidate_source_layer_id;
            if use_dsa_l && l < 63 {
                dsa_mask |= 1u64 << l;
            }
            if cand_ok_l {
                dsa_mask |= 1u64 << 63;
            }
            layer_dsa.push((use_dsa_l, if cand_ok_l { cand_keys + 1 } else { 0 }));
        }
        let mkey = (dsa_mask, m, self.kv_slot_base, self.kv_slot_ctx, self.dsa_slot_valid);
        if !self.mega_tree_graphs.contains_key(&mkey) {
            let d_tree_pos = self.d_multi_pos.ptr as *const i32;
            let use_hoisted_rope = hoist_rope_cs_enabled()
                && m <= 32
                && tc.head_dim == 512
                && tc.qk_rope_head_dim == 64
                && tc.rope_scaling.original_max_position_embeddings > 0;
            let mut g_segs = Vec::with_capacity(segs.len());
            for (si, &(s_beg, s_end, _)) in segs.iter().enumerate() {
                let is_last = si + 1 == segs.len();
                let g = unsafe {
                    CudaCapturedGraph::capture(|gs| {
                        if use_hoisted_rope {
                            let has_s0 = (s_beg..s_end).any(|l| tc.compress_ratios.get(l).copied().unwrap_or(0) == 0);
                            let has_s1 = (s_beg..s_end).any(|l| tc.compress_ratios.get(l).copied().unwrap_or(0) > 0);
                            if has_s0 {
                                cuda_ops::rad_cuda_janght_precompute_rope_cs(
                                    mi,
                                    0,
                                    std::ptr::null(),
                                    d_tree_pos,
                                    tc.qk_rope_head_dim as i32,
                                    tc.rope_theta,
                                    0,
                                    1.0f32,
                                    0,
                                    gs,
                                );
                            }
                            if has_s1 {
                                cuda_ops::rad_cuda_janght_precompute_rope_cs(
                                    mi,
                                    0,
                                    std::ptr::null(),
                                    d_tree_pos,
                                    tc.qk_rope_head_dim as i32,
                                    tc.compress_rope_theta,
                                    tc.rope_scaling.original_max_position_embeddings as i32,
                                    1.0f32,
                                    1,
                                    gs,
                                );
                            }
                        }
                        for l in s_beg..s_end {
                            let eng_opt = self.engram_layers.iter().position(|e| e.layer_id == l);
                            if let Some(e_idx) = eng_opt {
                                if l > 0 {
                                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                                }
                                self.enqueue_engram_wkv_gate_from(e_idx, self.h_engram_stage[e_idx].ptr, m, comm, true, gs);
                            }
                            let prev_mix = if l > 0 && eng_opt.is_none() {
                                Some((rs1 as *const c_void, rr1 as *const c_void))
                            } else {
                                None
                            };
                            let (use_dsa_l, n_comp_grid_l) = layer_dsa[l];
                            self.enqueue_attn_half_tree(l, m, start_pos, d_sp_ptr, -1, -1, prev_mix, branch_dst0, use_dsa_l, n_comp_grid_l, use_hoisted_rope, gs);
                            comm.rdma_ring_enqueue(0, n_bytes, gs);
                            self.enqueue_ffn_half(l, mi, rs0 as *const c_void, rr0 as *const c_void, branch_dst1, gs);
                            comm.rdma_ring_enqueue(1, n_bytes, gs);
                        }
                        if is_last {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, self.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            self.maybe_tap_final_layer(mi, gs);
                        }
                    })
                }
                .map_err(CudaFail)?;
                g_segs.push(g);
            }
            if self.mega_tree_graphs.len() >= 24 {
                let cur_base = self.kv_slot_base;
                let cur_ctx = self.kv_slot_ctx;
                self.mega_tree_graphs.retain(|k, _| k.2 == cur_base && k.3 == cur_ctx);
                if self.mega_tree_graphs.len() >= 24 {
                    self.mega_tree_graphs.clear();
                }
                Self::trim_host_heap();
            }
            self.mega_tree_graphs.insert(mkey, g_segs);
        }
        Ok(mkey)
    }

    pub(crate) fn capture_tree_head_graph(&mut self, m: usize, comm: &Tp2Comm) -> Result<(usize, usize, usize, bool)> {
        let hkey = (m, self.kv_slot_base, self.kv_slot_ctx, tune_use_cert_head());
        if !self.tree_head_graphs.contains_key(&hkey) {
            let has_mtp = self.mtp.is_some();
            let d_sp_ptr = self.d_start_pos.ptr as *const i32;
            let g = unsafe {
                CudaCapturedGraph::capture(|gs| {
                    if has_mtp {
                        self.aux_stream.fork(gs);
                        if let Some(ref mtp) = self.mtp {
                            self.enqueue_update_mtp_aux_tree(mtp, m as i32, 0, d_sp_ptr, -1, -1, self.aux_stream.stream);
                        }
                    }
                    self.head_proj_cert_argmax(self.d_normed.ptr, m as i32, comm, gs);
                    if has_mtp {
                        self.aux_stream.join(gs);
                    }
                })
            }
            .map_err(CudaFail)?;
            self.tree_head_graphs.insert(hkey, g);
        }
        Ok(hkey)
    }

    pub(crate) fn capture_mtp_mega_graph(&mut self, mtp: &DsparkMtp, mtp_mode: u8, comm: &Tp2Comm) -> Result<(u8, usize, bool)> {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let blk = tc.dspark_block_size.max(2).min(8);
        let mi = blk as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let d_sp_ptr = self.d_start_pos.ptr as *const i32;
        let d_rp_ptr = unsafe { d_sp_ptr.add(1) };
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
        let use_shortlist = self.use_draft_shortlist();
        let mkey = (mtp_mode, self.kv_raw_base, use_shortlist);
        if !self.mtp_mega_graphs.contains_key(&mkey) {
            let (rs0, rr0) = comm.rdma_ptrs_slot(0).unwrap();
            let (rs1, rr1) = comm.rdma_ptrs_slot(1).unwrap();
            let branch_dst0 = rs0;
            let branch_dst1 = rs1;
            let qnorm_on = dspark_qnorm_enabled();
            let pos_shift = dspark_pos_shift();
            let do_l0_dedup = blk >= 3;
            let in_graph_mk_b1 = comm.rdma_ring_active() && m_rank == 256 && blk <= 8;
            let use_hoisted_rope = hoist_rope_cs_enabled()
                && !qnorm_on
                && blk <= 48
                && tc.head_dim == 512
                && tc.qk_rope_head_dim == 64
                && mtp.layers.len() > 1;
            let n_bytes = blk * d * 2;
            let g = unsafe {
                CudaCapturedGraph::capture(|gs| {
                    if use_hoisted_rope {
                        cuda_ops::rad_cuda_janght_precompute_rope_cs(
                            mi,
                            0,
                            d_rp_ptr,
                            std::ptr::null(),
                            tc.qk_rope_head_dim as i32,
                            tc.rope_theta,
                            0,
                            1.0f32,
                            0,
                            gs,
                        );
                    }
                    if do_l0_dedup {
                        self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, 2, gs);
                    }
                    for l in 0..mtp.layers.len() {
                        let lw = &mtp.layers[l];
                        let aux = self.aux_stream.stream;
                        let l0_d = l == 0 && do_l0_dedup;
                        let qkv_mi = if l0_d { 2i32 } else { mi };
                        let fuse_q_rope_l = l > 0 && !l0_d && !qnorm_on;
                        let fuse_i8 = l > 0
                            && qkv_mi <= 32
                            && (d & 31) == 0
                            && lw.wq_a.is_mxfp8()
                            && use_i4_for(&lw.wq_a)
                            && lw.wkv.is_mxfp8()
                            && use_i4_for(&lw.wkv);
                        if fuse_i8 {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                                self.d_streams.ptr,
                                rs1 as *const c_void,
                                rr1 as *const c_void,
                                self.d_h_coeff.ptr as *const f32,
                                self.d_pre_b.ptr,
                                lw.attn_norm.ptr,
                                self.d_normed.ptr,
                                self.d_pre_a.ptr,
                                qkv_mi,
                                d as i32,
                                tc.hc_sinkhorn_iters as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                gs,
                                gs,
                            );
                            let dual_ok = self.qkv_a_dual_proj_prequant(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, qkv_mi, true, gs);
                            self.aux_stream.fork(gs);
                            cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(
                                self.d_streams.ptr,
                                lw.hc_attn_fn.ptr,
                                self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                                lw.hc_attn_fn_sc.ptr,
                                lw.hc_attn_base.ptr,
                                lw.hc_attn_scale.ptr,
                                self.d_h_coeff.ptr,
                                self.d_pre_a.ptr,
                                qkv_mi,
                                d as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                aux,
                            );
                            if !dual_ok {
                                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, qkv_mi, 0, aux);
                            }
                            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, qkv_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                            if fuse_q_rope_l {
                                cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, qkv_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, 0, d_rp_ptr, tc.rope_theta, 0, 1.0f32, aux);
                            }
                            if !dual_ok {
                                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, qkv_mi, 0, gs);
                            }
                            if fuse_q_rope_l {
                                self.q_norm_and_proj_rope(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), qkv_mi, n_heads_local as i32, 0, d_rp_ptr, std::ptr::null(), tc.rope_theta, 0, false, use_hoisted_rope, gs);
                            } else {
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), qkv_mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), qkv_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                            }
                            self.aux_stream.join(gs);
                        } else {
                            if l > 0 {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                            }
                            let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, qkv_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, qkv_mi, gs);
                            self.aux_stream.fork(gs);
                            if !dual_ok {
                                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, qkv_mi, 0, aux);
                            }
                            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, qkv_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                            if fuse_q_rope_l {
                                cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, qkv_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, 0, d_rp_ptr, tc.rope_theta, 0, 1.0f32, aux);
                            }
                            if !dual_ok {
                                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, qkv_mi, 0, gs);
                            }
                            if fuse_q_rope_l {
                                self.q_norm_and_proj_rope(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), qkv_mi, n_heads_local as i32, 0, d_rp_ptr, std::ptr::null(), tc.rope_theta, 0, false, use_hoisted_rope, gs);
                            } else {
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), qkv_mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), qkv_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                            }
                            self.aux_stream.join(gs);
                        }
                        if l0_d {
                            cuda_ops::rad_cuda_dspark_l0_dedup_scatter_f16(
                                self.d_streams.ptr,
                                self.ptr_q(),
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
                        if !fuse_q_rope_l {
                            cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, 0, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                        }
                        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                        let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
                        cuda_ops::rad_cuda_mqa_attn_sink_dspark_f16(self.ptr_q(), mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.ptr_attn_out(), mi, n_heads_local as i32, 0, d_sp_ptr, SW_DEC_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, gs);
                        self.wo_ab_proj(lw, branch_dst0, mi, gs);
                        comm.rdma_ring_enqueue(0, n_bytes, gs);
                        let fuse_ffn_i8 = mi <= 32
                            && (d & 31) == 0
                            && lw.janght_moe.is_some()
                            && lw.shared_w1.is_mxfp8()
                            && use_i4_for(&lw.shared_w1)
                            && lw.shared_w3.is_mxfp8()
                            && use_i4_for(&lw.shared_w3);
                        if fuse_ffn_i8 {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(self.d_streams.ptr, rs0 as *const c_void, rr0 as *const c_void, self.d_h_coeff.ptr as *const f32, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_normed.ptr, self.d_pre_b.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, aux, gs);
                        } else {
                            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, rs0 as *const c_void, rr0 as *const c_void, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                        }
                        let tk = tc.dspark_num_experts_per_tok as i32;
                        self.aux_stream.fork(gs);
                        if fuse_ffn_i8 {
                            cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(self.d_streams.ptr, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, aux);
                        }
                        self.shared_gu_swiglu_proj_prequant(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, fuse_ffn_i8, aux);
                        self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                        self.moe_route_layer_prequant(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, fuse_ffn_i8, gs);
                        self.moe_experts_and_combine(lw, tk, mi, true, branch_dst1, gs);
                        comm.rdma_ring_enqueue(1, n_bytes, gs);
                    }
                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                    if let Some(ref cw) = mtp.conf_head {
                        self.enqueue_dspark_conf_base(self.d_streams.ptr, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
                    }
                    if use_shortlist {
                        self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, gs);
                        if in_graph_mk_b1 {
                            let is_d = if self.world > 1 { 1 } else { 0 };
                            for j in 0..blk {
                                let ids_ptr = (mtp.d_sl_ids.ptr as *const u8).add(j * 512 * 4) as *const c_void;
                                let scs_ptr = (mtp.d_sl_scores.ptr as *const u8).add(j * 512 * 4) as *const c_void;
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
        Ok(mkey)
    }

    pub(crate) fn capture_mtp_prefix_mega_graph(
        &mut self,
        mtp: &DsparkMtp,
        cur_blk: usize,
        head_off: usize,
        mtp_mode: u8,
        comm: &Tp2Comm,
    ) -> Result<(usize, usize, u8, usize, bool, bool)> {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        let blk = tc.dspark_block_size.max(2).min(8);
        let mi = blk as i32;
        let cur_mi = cur_blk as i32;
        let n_heads_local = tc.num_attention_heads / self.world;
        let attn_scale = 1.0f32 / (tc.head_dim as f32).sqrt();
        let d_sp_ptr = self.d_start_pos.ptr as *const i32;
        let d_rp_ptr = unsafe { d_sp_ptr.add(1) };
        let d_rp_q_ptr = unsafe { d_sp_ptr.add(2) };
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
        let pos_shift = dspark_pos_shift();
        let scatter_clean = pos_shift == 0;
        let use_shortlist = self.use_draft_shortlist();
        let mkey = (cur_blk, head_off, mtp_mode, self.kv_raw_base, use_shortlist, scatter_clean);
        if !self.mtp_prefix_mega_graphs.contains_key(&mkey) {
            let (rs0, rr0) = comm.rdma_ptrs_slot(0).unwrap();
            let (rs1, rr1) = comm.rdma_ptrs_slot(1).unwrap();
            let branch_dst0 = rs0;
            let branch_dst1 = rs1;
            let qnorm_on = dspark_qnorm_enabled();
            let do_l0_pg_dedup = blk >= 3 && mtp.layers.len() > 1;
            let in_graph_mk_b1 = comm.rdma_ring_active() && m_rank == 256 && blk <= 8;
            let use_hoisted_rope = hoist_rope_cs_enabled()
                && !qnorm_on
                && cur_blk <= 48
                && tc.head_dim == 512
                && tc.qk_rope_head_dim == 64
                && mtp.layers.len() > 2;
            let g = unsafe {
                CudaCapturedGraph::capture(|gs| {
                    if use_hoisted_rope {
                        cuda_ops::rad_cuda_janght_precompute_rope_cs(
                            cur_mi,
                            0,
                            d_rp_ptr,
                            std::ptr::null(),
                            tc.qk_rope_head_dim as i32,
                            tc.rope_theta,
                            0,
                            1.0f32,
                            0,
                            gs,
                        );
                    }
                    let l0_pg_mi = (head_off + 2) as i32;
                    if do_l0_pg_dedup {
                        self.embed_to_mhc(self.d_tok_ids.ptr as *const i32, self.d_streams.ptr, l0_pg_mi, gs);
                    }
                    for l in 0..mtp.layers.len() {
                        let tail_only = l + 1 == mtp.layers.len();
                        let ex_rows = if tail_only { blk } else { cur_blk };
                        let ex_mi = ex_rows as i32;
                        let n_bytes = ex_rows * d * 2;
                        let lw = &mtp.layers[l];
                        let aux = self.aux_stream.stream;
                        let l0_d = l == 0 && do_l0_pg_dedup;
                        let qkv_mi = if l0_d { l0_pg_mi } else { cur_mi };
                        let fuse_q_rope_l = l > 0 && !l0_d && !qnorm_on;
                        let fuse_i8_tail = tail_only
                            && l > 0
                            && !self.scoring_exact_mode
                            && cur_mi <= 32
                            && (d & 127) == 0
                            && lw.wq_a.is_mxfp8()
                            && use_i4_for(&lw.wq_a)
                            && lw.wkv.is_mxfp8()
                            && use_i4_for(&lw.wkv)
                            && lw.wq_a.k == d
                            && lw.wkv.k == d
                            && (lw.wq_a.n & 7) == 0
                            && (lw.wkv.n & 7) == 0
                            && lw.wq_a.i4_w.is_some()
                            && lw.wq_a.i4_s.is_some()
                            && lw.wq_a.i4_r.is_some()
                            && lw.wkv.i4_w.is_some()
                            && lw.wkv.i4_s.is_some()
                            && lw.wkv.i4_r.is_some();
                        let fuse_i8 = l > 0
                            && !tail_only
                            && cur_mi <= 32
                            && (d & 31) == 0
                            && lw.wq_a.is_mxfp8()
                            && use_i4_for(&lw.wq_a)
                            && lw.wkv.is_mxfp8()
                            && use_i4_for(&lw.wkv);
                        if fuse_i8_tail {
                            let (wqa_w, wqa_s, wqa_r) = (
                                lw.wq_a.i4_w.as_ref().unwrap(),
                                lw.wq_a.i4_s.as_ref().unwrap(),
                                lw.wq_a.i4_r.as_ref().unwrap(),
                            );
                            let (wkv_w, wkv_s, wkv_r) = (
                                lw.wkv.i4_w.as_ref().unwrap(),
                                lw.wkv.i4_s.as_ref().unwrap(),
                                lw.wkv.i4_r.as_ref().unwrap(),
                            );
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                                self.d_streams.ptr,
                                rs1 as *const c_void,
                                rr1 as *const c_void,
                                self.d_h_coeff.ptr as *const f32,
                                self.d_pre_b.ptr,
                                lw.attn_norm.ptr,
                                self.d_normed.ptr,
                                self.d_pre_a.ptr,
                                cur_mi,
                                d as i32,
                                tc.hc_sinkhorn_iters as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                gs,
                                gs,
                            );
                            cuda_ops::rad_cuda_janght_mxfp8_gemm_prequant_i8_f16(
                                wkv_w.ptr,
                                wkv_s.ptr,
                                wkv_r.ptr,
                                std::ptr::null(),
                                self.d_kv.ptr,
                                cur_mi,
                                lw.wkv.k as i32,
                                lw.wkv.n as i32,
                                0,
                                0.0f32,
                                gs,
                            );
                            cuda_ops::rad_cuda_janght_mxfp8_gemm_prequant_i8_rowoff_f16(
                                wqa_w.ptr,
                                wqa_s.ptr,
                                wqa_r.ptr,
                                std::ptr::null(),
                                self.d_q_lora.ptr,
                                head_off as i32,
                                ex_mi,
                                lw.wq_a.k as i32,
                                lw.wq_a.n as i32,
                                0,
                                0.0f32,
                                gs,
                            );
                            self.aux_stream.fork(gs);
                            let st_t = (self.d_streams.ptr as *const u8).add(head_off * 4 * d * 2) as *const c_void;
                            let hc_t = (self.d_h_coeff.ptr as *mut u8).add(head_off * 24 * 4) as *mut c_void;
                            let pa_t = (self.d_pre_a.ptr as *mut u8).add(head_off * 4 * 4) as *mut c_void;
                            cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(
                                st_t,
                                lw.hc_attn_fn.ptr,
                                self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                                lw.hc_attn_fn_sc.ptr,
                                lw.hc_attn_base.ptr,
                                lw.hc_attn_scale.ptr,
                                hc_t,
                                pa_t,
                                ex_mi,
                                d as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                aux,
                            );
                            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                            cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, cur_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, 0, d_rp_ptr, tc.rope_theta, 0, 1.0f32, aux);
                            if !qnorm_on {
                                self.q_norm_and_proj_rope(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), ex_mi, n_heads_local as i32, head_off as i32, d_rp_q_ptr, std::ptr::null(), tc.rope_theta, 0, false, false, gs);
                            } else {
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), ex_mi, gs);
                                cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), ex_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), std::ptr::null_mut(), ex_mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, head_off as i32, d_rp_q_ptr, tc.rope_theta, 0, 1.0f32, gs);
                            }
                            self.aux_stream.join(gs);
                        } else if fuse_i8 {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
                                self.d_streams.ptr,
                                rs1 as *const c_void,
                                rr1 as *const c_void,
                                self.d_h_coeff.ptr as *const f32,
                                self.d_pre_b.ptr,
                                lw.attn_norm.ptr,
                                self.d_normed.ptr,
                                self.d_pre_a.ptr,
                                cur_mi,
                                d as i32,
                                tc.hc_sinkhorn_iters as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                gs,
                                gs,
                            );
                            let dual_ok = self.qkv_a_dual_proj_prequant(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, cur_mi, true, gs);
                            self.aux_stream.fork(gs);
                            cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(
                                self.d_streams.ptr,
                                lw.hc_attn_fn.ptr,
                                self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8),
                                lw.hc_attn_fn_sc.ptr,
                                lw.hc_attn_base.ptr,
                                lw.hc_attn_scale.ptr,
                                self.d_h_coeff.ptr,
                                self.d_pre_a.ptr,
                                cur_mi,
                                d as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                aux,
                            );
                            if !dual_ok {
                                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, cur_mi, 0, aux);
                            }
                            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                            if fuse_q_rope_l {
                                cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, cur_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, 0, d_rp_ptr, tc.rope_theta, 0, 1.0f32, aux);
                            }
                            if !dual_ok {
                                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, cur_mi, 0, gs);
                            }
                            if fuse_q_rope_l {
                                self.q_norm_and_proj_rope(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), cur_mi, n_heads_local as i32, 0, d_rp_ptr, std::ptr::null(), tc.rope_theta, 0, false, use_hoisted_rope, gs);
                            } else {
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), cur_mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), cur_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                            }
                            self.aux_stream.join(gs);
                            if !fuse_q_rope_l {
                                cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), self.d_kv_normed.ptr, cur_mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, 0, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                            }
                        } else {
                            if l > 0 {
                                cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(self.d_streams.ptr, rs1 as *const c_void, rr1 as *const c_void, self.d_h_coeff.ptr as *const f32, cur_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.hc_eps, gs);
                            }
                            let prev_pre = if l == 0 { std::ptr::null() } else { self.d_pre_b.ptr as *const c_void };
                            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, qkv_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                            if tail_only {
                                self.aux_stream.fork(gs);
                                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, cur_mi, 0, aux);
                                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, cur_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, 0, d_rp_ptr, tc.rope_theta, 0, 1.0f32, aux);
                                let q_in = (self.d_normed.ptr as *const u8).add(head_off * d * 2) as *const c_void;
                                self.exl3_proj(q_in, &lw.wq_a, self.d_q_lora.ptr, ex_mi, 0, gs);
                                if !qnorm_on {
                                    self.q_norm_and_proj_rope(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), ex_mi, n_heads_local as i32, head_off as i32, d_rp_q_ptr, std::ptr::null(), tc.rope_theta, 0, false, false, gs);
                                } else {
                                    self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), ex_mi, gs);
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), ex_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                    cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), std::ptr::null_mut(), ex_mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, head_off as i32, d_rp_q_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                }
                                self.aux_stream.join(gs);
                            } else {
                                let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, qkv_mi, gs);
                                self.aux_stream.fork(gs);
                                if !dual_ok {
                                    self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, qkv_mi, 0, aux);
                                }
                                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, qkv_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                if fuse_q_rope_l {
                                    cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, qkv_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, 0, d_rp_ptr, tc.rope_theta, 0, 1.0f32, aux);
                                }
                                if !dual_ok {
                                    self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, qkv_mi, 0, gs);
                                }
                                if fuse_q_rope_l {
                                    self.q_norm_and_proj_rope(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), qkv_mi, n_heads_local as i32, 0, d_rp_ptr, std::ptr::null(), tc.rope_theta, 0, false, use_hoisted_rope, gs);
                                } else {
                                    self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), qkv_mi, gs);
                                    if qnorm_on {
                                        cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), qkv_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                    }
                                }
                                self.aux_stream.join(gs);
                                if l0_d {
                                    cuda_ops::rad_cuda_dspark_l0_prefix_dedup_scatter_f16(
                                        self.d_streams.ptr,
                                        self.ptr_q(),
                                        self.d_kv_normed.ptr,
                                        self.d_h_coeff.ptr,
                                        self.d_pre_a.ptr,
                                        head_off as i32,
                                        cur_mi,
                                        d as i32,
                                        (n_heads_local * tc.head_dim) as i32,
                                        tc.head_dim as i32,
                                        gs,
                                    );
                                }
                                if !fuse_q_rope_l {
                                    cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), self.d_kv_normed.ptr, cur_mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, 0, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                }
                            }
                        }
                        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                        let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
                        let q_off_i = if tail_only { head_off as i32 } else { 0 };
                        cuda_ops::rad_cuda_mqa_attn_sink_dspark_prefix_f16(self.ptr_q(), mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.ptr_attn_out(), ex_mi, cur_mi, n_heads_local as i32, 0, d_sp_ptr, SW_DEC_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, head_off as i32, q_off_i, gs);
                        if scatter_clean {
                            cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, mtp_k, mtp_k, head_off as i32, 0, d_sp_ptr, SW_DEC_SLOT_RING as i32, tc.head_dim as i32, gs);
                        }
                        self.wo_ab_proj(lw, branch_dst0, ex_mi, gs);
                        comm.rdma_ring_enqueue(0, n_bytes, gs);
                        let st_ptr = if tail_only { (self.d_streams.ptr as *mut u8).add(head_off * 4 * d * 2) as *mut c_void } else { self.d_streams.ptr };
                        let hc_ptr = if tail_only { (self.d_h_coeff.ptr as *mut u8).add(head_off * 24 * 4) as *mut c_void } else { self.d_h_coeff.ptr };
                        let pa_ptr = if tail_only { (self.d_pre_a.ptr as *const u8).add(head_off * 4 * 4) as *const c_void } else { self.d_pre_a.ptr as *const c_void };
                        let fuse_ffn_i8 = ex_mi <= 32
                            && (d & 31) == 0
                            && lw.janght_moe.is_some()
                            && lw.shared_w1.is_mxfp8()
                            && use_i4_for(&lw.shared_w1)
                            && lw.shared_w3.is_mxfp8()
                            && use_i4_for(&lw.shared_w3);
                        if fuse_ffn_i8 {
                            cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(st_ptr, rs0 as *const c_void, rr0 as *const c_void, hc_ptr as *const f32, pa_ptr, lw.ffn_norm.ptr, self.d_normed.ptr, self.d_pre_b.ptr, ex_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, aux, gs);
                        } else {
                            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(st_ptr, rs0 as *const c_void, rr0 as *const c_void, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, pa_ptr, lw.ffn_norm.ptr, hc_ptr, self.d_pre_b.ptr, self.d_normed.ptr, ex_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                        }
                        let tk = tc.dspark_num_experts_per_tok as i32;
                        self.aux_stream.fork(gs);
                        if fuse_ffn_i8 {
                            cuda_ops::rad_cuda_mhc_coeff_proj_rsqrt_ready(st_ptr, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, hc_ptr, self.d_pre_b.ptr, ex_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, aux);
                        }
                        self.shared_gu_swiglu_proj_prequant(self.d_normed.ptr, lw, self.d_shared_g.ptr, ex_mi, tc.swiglu_limit, true, fuse_ffn_i8, aux);
                        self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, ex_mi, 0, aux);
                        self.moe_route_layer_prequant(lw, ex_mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, fuse_ffn_i8, gs);
                        self.moe_experts_and_combine(lw, tk, ex_mi, true, branch_dst1, gs);
                        comm.rdma_ring_enqueue(1, n_bytes, gs);
                    }
                    let st_ptr = (self.d_streams.ptr as *mut u8).add(head_off * 4 * d * 2) as *mut c_void;
                    let hc_ptr = (self.d_h_coeff.ptr as *const u8).add(head_off * 24 * 4) as *const f32;
                    cuda_ops::rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(st_ptr, rs1 as *const c_void, rr1 as *const c_void, hc_ptr, self.d_pre_b.ptr, mtp.final_norm.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                    if let Some(ref cw) = mtp.conf_head {
                        self.enqueue_dspark_conf_base(st_ptr as *const c_void, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
                    }
                    if use_shortlist {
                        self.draft_head_proj_shortlist(self.d_normed.ptr, self.d_logits.ptr, mtp.d_sl_ids.ptr, mtp.d_sl_scores.ptr, mi, gs);
                        if in_graph_mk_b1 {
                            let is_d = if self.world > 1 { 1 } else { 0 };
                            for j in 0..blk {
                                let ids_ptr = (mtp.d_sl_ids.ptr as *const u8).add(j * 512 * 4) as *const c_void;
                                let scs_ptr = (mtp.d_sl_scores.ptr as *const u8).add(j * 512 * 4) as *const c_void;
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
            if self.mtp_prefix_mega_graphs.len() >= 32 {
                let cur_raw = self.kv_raw_base;
                self.mtp_prefix_mega_graphs.retain(|k, _| k.3 == cur_raw);
                if self.mtp_prefix_mega_graphs.len() >= 32 {
                    self.mtp_prefix_mega_graphs.clear();
                }
                Self::trim_host_heap();
            }
            self.mtp_prefix_mega_graphs.insert(mkey, g);
        }
        Ok(mkey)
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
        let use_graph = !self.scoring_exact_mode && !skip_dec_after_l20 && matches!(m, 1..=32 | 36 | 48 | 64) && rdma_ptrs.is_some();
        static NO_ROW_SHARD: OnceLock<bool> = OnceLock::new();
        let no_rs = *NO_ROW_SHARD.get_or_init(|| std::env::var("RAD_NO_ROW_SHARD").map(|v| v == "1").unwrap_or(false));
        let can_skip_dec = skip_dec_after_l20 && !use_graph && m >= 1 && self.layers.len() == 40 && tc.kv_source_layer_ids.contains(&20);
        let can_shrink_dec = shrink_dec
            && !can_skip_dec
            && !use_graph
            && m >= 512
            && self.layers.len() == 40
            && tc.sliding_window == 128
            && self.engram_layers.iter().all(|e| e.layer_id < 21)
            && self.comp_slots.iter().all(|s| s.layer_id < 21)
            && self.idx_slots.iter().all(|s| s.layer_id < 21 || s.weights.wk.is_none());
        let l20_shrink_ok = !can_skip_dec
            && can_shrink_dec
            && m > 2560
            && tc.kv_source_layer_ids.contains(&20)
            && self.comp_slots.iter().find(|s| s.layer_id == 20).map(|s| s.weights.ratio == 1).unwrap_or(true);
        let m_pad256 = (m + 255) & !255;
        let m_pad64 = (m + 63) & !63;
        let want_pad_rs = !no_rs
            && self.world == 2
            && !use_graph
            && m >= 1024
            && rdma_ptrs.is_some()
            && self.vis_spans.is_empty()
            && self.layers.len() >= 20
            && (can_skip_dec || l20_shrink_ok);
        let m_pad = if want_pad_rs && (m & 255) != 0 && m_pad256 <= MAX_BATCH {
            m_pad256
        } else if want_pad_rs && (m & 63) != 0 && m_pad64 <= MAX_BATCH {
            m_pad64
        } else {
            m
        };
        let pad_for_rs = m_pad > m;
        let rs_enabled = !no_rs
            && self.world == 2
            && !use_graph
            && m_pad >= 1024
            && (m_pad & 63) == 0
            && rdma_ptrs.is_some()
            && self.vis_spans.is_empty()
            && self.layers.len() >= 20;

        if rs_enabled {
            let m_loc = m_pad / 2;
            let my_row0 = self.rank * m_loc;
            let pad_buf;
            let local_toks: &[i32] = if my_row0 + m_loc <= m {
                &tokens[my_row0..my_row0 + m_loc]
            } else {
                let mut v = Vec::with_capacity(m_loc);
                if my_row0 < m {
                    v.extend_from_slice(&tokens[my_row0..m]);
                }
                v.resize(m_loc, 0i32);
                pad_buf = v;
                &pad_buf
            };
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
                        self.kick_next_engram_plan_chunk();
                        Some(pf)
                    } else {
                        self.engram_host.as_ref().map(|eh| {
                            if m <= 64 {
                                let mut ctx4 = Vec::with_capacity(m);
                                for mr in 0..m {
                                    let p = self.pos + mr;
                                    let mut c = [-1i32; 4];
                                    for k in 0..4usize {
                                        if p >= k {
                                            c[k] = self.tok_history.get(p - k).copied().unwrap_or(2);
                                        }
                                    }
                                    ctx4.push(c);
                                }
                                eh.start_prefetch_ctx_staged(&ctx4)
                            } else if pad_for_rs {
                                let mut ctx4 = Vec::with_capacity(m_pad);
                                for mr in 0..m {
                                    let p = self.pos + mr;
                                    let mut c = [-1i32; 4];
                                    for k in 0..4usize {
                                        if p >= k {
                                            c[k] = self.tok_history.get(p - k).copied().unwrap_or(2);
                                        }
                                    }
                                    ctx4.push(c);
                                }
                                let last_c = ctx4.last().copied().unwrap_or([-1i32; 4]);
                                ctx4.resize(m_pad, last_c);
                                eh.start_prefetch_ctx(&ctx4)
                            } else {
                                eh.start_prefetch_seq(&self.tok_history, self.pos, m)
                            }
                        })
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
                    self.kick_next_engram_plan_chunk();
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
                    let mut ctx4 = Vec::with_capacity(m_pad);
                    for mr in 0..m {
                        let i = 3 + mr;
                        ctx4.push([seq[i], seq[i - 1], seq[i - 2], seq[i - 3]]);
                    }
                    if pad_for_rs {
                        let last_c = ctx4.last().copied().unwrap_or([-1i32; 4]);
                        ctx4.resize(m_pad, last_c);
                    }
                    self.engram_host.as_ref().map(|eh| {
                        if m <= 64 {
                            eh.start_prefetch_ctx_staged(&ctx4)
                        } else {
                            eh.start_prefetch_ctx(&ctx4)
                        }
                    })
                }
            }
        } else {
            None
        };
        if let Some(te) = t_eng_pre {
            t_eng_us += te.elapsed().as_secs_f64() * 1e6;
        }

        let l20_shrink_rs = rs_enabled && l20_shrink_ok;
        let dec_tail_rs = dec_tail_rs_enabled()
            && l20_shrink_rs
            && self.engram_layers.iter().all(|e| e.layer_id < 20);
        let mut cur_m = m;
        let mut cur_mi = mi;
        let mut cur_start_pos = start_pos;
        let mut cur_row_off = 0usize;
        let use_ring = use_graph && !do_prof && !rs_enabled && !can_skip_dec && !can_shrink_dec && comm.rdma_ring_active();
        if use_ring {
            let tr_ring = tune_trace_spec() && self.rank == 0;
            let segs = self.ring_engram_segments(self.layers.len());
            let mkey = self.capture_mega_layer_graph(cur_m, cur_start_pos, comm)?;
            let t_rl = if tr_ring { Some(Instant::now()) } else { None };
            let mut eng0_ms = 0.0f64;
            let mut eng1_ms = 0.0f64;
            for (si, &(_, _, eng_opt)) in segs.iter().enumerate() {
                if let Some(e_idx) = eng_opt {
                    let t_re = if tr_ring { Some(Instant::now()) } else { None };
                    self.fetch_one_engram_table_ring(e_idx, cur_m, &mut cur_engram_pf, comm, stream)?;
                    if let Some(t0) = t_re {
                        let em = t0.elapsed().as_secs_f64() * 1000.0;
                        if e_idx == 0 {
                            eng0_ms += em;
                        } else {
                            eng1_ms += em;
                        }
                    }
                }
                self.mega_layer_graphs.get(&mkey).unwrap()[si].launch_on(stream).map_err(CudaFail)?;
            }
            if let Some(tl) = t_rl {
                let _ = rad_cuda::sync_stream(stream);
                let lms = tl.elapsed().as_secs_f64() * 1000.0;
                println!("[ring] M={cur_m} pos={cur_start_pos} eng0_ms={eng0_ms:.2} eng1_ms={eng1_ms:.2} mega_ms={lms:.2}");
            }
        } else {
        for l in 0..self.layers.len() {
            if rs_enabled && l < 20 {
                self.forward_encoder_layer_rs(
                    l,
                    m_pad,
                    m,
                    start_pos,
                    cur_engram_pf.as_mut(),
                    can_skip_dec,
                    l20_shrink_rs,
                    dec_tail_rs,
                    false,
                    0,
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
            if (can_skip_dec || l20_shrink_rs) && l == 20 {
                let r_theta = tc.compress_rope_theta;
                let r_orig = tc.rope_scaling.original_max_position_embeddings as i32;
                let mut cmp_dst_l20: *const c_void = std::ptr::null();
                if let Some(cs_idx) = self.comp_slots.iter().position(|s| s.layer_id == 20) {
                    let ratio = self.comp_slots[cs_idx].weights.ratio;
                    let cmp_off = (self.kv_slot_base / ratio) * tc.head_dim * 2;
                    unsafe {
                        let cmp_dst = (self.comp_slots[cs_idx].comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
                        cmp_dst_l20 = cmp_dst as *const c_void;
                        if !rs_enabled {
                            self.exl3_proj(self.d_normed.ptr, &self.comp_slots[cs_idx].weights.wkv, self.d_kv.ptr, mi, 0, stream);
                        }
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
                        let idx_k_off = self.kv_slot_base * 144;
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
                if can_skip_dec {
                    break;
                }
                let dec_tail = 2560usize;
                cur_start_pos = start_pos + (m - dec_tail) as i32;
                cur_m = dec_tail;
                cur_mi = dec_tail as i32;
                cur_row_off = 0;
            }
            if dec_tail_rs && l >= 20 && l <= 35 {
                let cand_row_off = ((l - 20) / 2) * 256;
                self.forward_encoder_layer_rs(
                    l,
                    cur_m,
                    cur_m,
                    cur_start_pos,
                    None,
                    false,
                    false,
                    true,
                    l == 20,
                    cand_row_off,
                    do_prof,
                    comm,
                    &mut t_eng_us,
                    &mut t_attn_us,
                    &mut t_ar1_us,
                    &mut t_ffn_us,
                    &mut t_ar2_us,
                )?;
                if matches!(l, 21 | 23 | 25 | 27 | 29 | 31 | 33) {
                    cur_start_pos += 256;
                    cur_m -= 256;
                    cur_mi = cur_m as i32;
                } else if l == 35 {
                    cur_start_pos += 256;
                    cur_m = 512;
                    cur_mi = 512;
                    cur_row_off = 0;
                }
                continue;
            }
            if can_shrink_dec && l >= 21 {
                let need_l = ((129 + (39 - l) * 127 + 15) & !15).min(cur_m);
                if need_l < cur_m {
                    let delta = cur_m - need_l;
                    cur_row_off += delta;
                    cur_start_pos += delta as i32;
                    cur_m = need_l;
                    cur_mi = need_l as i32;
                }
            }
            if let Some(e_idx) = self.engram_layers.iter().position(|e| e.layer_id == l) {
                let te0 = if do_prof { Some(Instant::now()) } else { None };
                let table_idx = self.engram_layers[e_idx].table_idx;
                let eng_bytes = m * 24 * 264;
                let eng_dptr: *const c_void = if self.rank == self.engram_host_rank {
                    let row_buf = cur_engram_pf
                        .as_mut()
                        .unwrap()
                        .take_table(table_idx)?;
                    if table_idx == 1 {
                        self.kick_next_engram_plan_chunk();
                    }
                    let bytes = row_buf.as_bytes();
                    if self.world > 1 {
                        if let Some(dp) = comm.bcast_bytes_rdma_to_dptr(self.engram_host_rank, Some(bytes), bytes.len(), stream)? {
                            dp
                        } else {
                            let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(bytes), bytes.len())?;
                            self.copy_to_attn_out(bytes, Some(stream))?;
                            self.ptr_attn_out() as *const c_void
                        }
                    } else {
                        self.copy_to_attn_out(bytes, Some(stream))?;
                        self.ptr_attn_out() as *const c_void
                    }
                } else if let Some(dp) = comm.bcast_bytes_rdma_to_dptr(self.engram_host_rank, None, eng_bytes, stream)? {
                    dp
                } else {
                    let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, eng_bytes)?;
                    self.copy_to_attn_out(&row_bytes, Some(stream))?;
                    self.ptr_attn_out() as *const c_void
                };
                if let Some(t0) = te0 {
                    t_eng_us += t0.elapsed().as_secs_f64() * 1e6;
                }
                unsafe {
                    let ew = &self.engram_layers[e_idx];
                    let mut r0 = 0usize;
                    while r0 < m {
                        let sub = (m - r0).min(MAX_RS_LOCAL);
                        let raw_sub = (eng_dptr as *const u8).add(r0 * 24 * 264) as *const c_void;
                        let streams_sub = (self.d_streams.ptr as *mut u8).add(r0 * 4 * d * 2) as *mut c_void;
                        cuda_ops::rad_cuda_engram_decode_fp8_to_f16(
                            raw_sub,
                            self.ptr_engram_in(),
                            (sub * 24) as i32,
                            stream,
                        );
                        self.exl3_proj(self.ptr_engram_in(), &ew.wkv, self.ptr_engram_kv(), sub as i32, 0, stream);
                        cuda_ops::rad_cuda_engram_gate_f32(
                            streams_sub,
                            self.ptr_engram_kv(),
                            ew.q_weight.ptr,
                            ew.k_weight.ptr,
                            sub as i32,
                            d as i32,
                            tc.rms_norm_eps,
                            stream,
                        );
                        r0 += sub;
                    }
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
                let base_ctas = (n_heads_local / 16) * cur_m;
                let attn_mode: u16 = if use_dsa {
                    if is_idx_src {
                        16u16.saturating_add((n_comp_grid / 4096) as u16)
                    } else {
                        15u16
                    }
                } else if cur_m <= 16 && base_ctas < 48 {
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
                            self.enqueue_attn_half(l, cur_m, cur_start_pos, d_sp_ptr, prev_mix, branch_dst0, use_dsa, n_comp_grid, None, 0, false, false, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.attn_graphs.insert(gkey, g);
                }
                self.attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                let b_dst0 = if cur_m * d * 2 <= 40 * 1024 * 1024 { branch_dst0 } else { self.d_branch_out.ptr };
                unsafe {
                    self.enqueue_attn_half(l, cur_m, cur_start_pos, std::ptr::null(), None, b_dst0, use_dsa, n_comp_grid, Some(comm), cur_row_off, l20_shrink_rs && l == 20, false, stream);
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
                let b_dst1 = if cur_m * d * 2 <= 40 * 1024 * 1024 { branch_dst1 } else { self.d_branch_out.ptr };
                unsafe {
                    self.enqueue_ffn_half_off(l, cur_mi, b_self, b_peer, b_dst1, cur_row_off, stream);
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
                    let streams_ptr = (self.d_streams.ptr as *mut u8).add(cur_row_off * 4 * d * 2) as *mut c_void;
                    let normed_ptr = (self.d_normed.ptr as *mut u8).add(cur_row_off * d * 2) as *mut c_void;
                    let h_coeff_ptr = (self.d_h_coeff.ptr as *mut u8).add(cur_row_off * 24 * 4) as *mut c_void;
                    let pre_a_ptr = (self.d_pre_a.ptr as *mut u8).add(cur_row_off * 4 * 4) as *mut c_void;
                    let pre_b_ptr = (self.d_pre_b.ptr as *mut u8).add(cur_row_off * 4 * 4) as *mut c_void;
                    if !next_is_engram {
                        if l + 1 < self.layers.len() && cur_m >= 128 {
                            let nlw = &self.layers[l + 1];
                            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(
                                streams_ptr,
                                b_self2,
                                b_peer2,
                                nlw.hc_attn_fn.ptr,
                                self.hc_fn_i8_ptr(&nlw.hc_attn_fn_i8),
                                nlw.hc_attn_fn_sc.ptr,
                                nlw.hc_attn_base.ptr,
                                nlw.hc_attn_scale.ptr,
                                pre_b_ptr,
                                nlw.attn_norm.ptr,
                                h_coeff_ptr,
                                pre_a_ptr,
                                normed_ptr,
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
                                streams_ptr,
                                b_self2,
                                b_peer2,
                                h_coeff_ptr as *const f32,
                                pre_b_ptr,
                                next_norm,
                                normed_ptr,
                                cur_mi,
                                d as i32,
                                tc.hc_sinkhorn_iters as i32,
                                tc.rms_norm_eps,
                                tc.hc_eps,
                                stream,
                            );
                            if l + 1 == self.layers.len() {
                                self.maybe_tap_final_layer_off(cur_mi, cur_row_off, stream);
                            }
                        }
                    } else {
                        cuda_ops::rad_cuda_mhc_sinkhorn_mix_f16(
                            streams_ptr,
                            b_self2,
                            b_peer2,
                            h_coeff_ptr as *const f32,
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
        if cur_row_off > 0 {
            let compact_buf = |buf_ptr: *mut c_void, row_bytes: usize| -> Result<()> {
                let total = cur_m * row_bytes;
                let src_off = cur_row_off * row_bytes;
                if cur_row_off >= cur_m {
                    unsafe {
                        let sp = (buf_ptr as *const u8).add(src_off) as *const c_void;
                        rad_cuda::copy_d2d_async(buf_ptr, sp, total, stream).map_err(CudaFail)?;
                    }
                    return Ok(());
                }
                let scratch_ptr = self.d_z_scratch.ptr;
                let scratch_len = self.d_z_scratch.len;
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
            compact_buf(self.d_normed.ptr, d * 2)?;
            if let Some(ref mtp) = self.mtp {
                compact_buf(mtp.d_taps_f16.ptr, 3 * d * 2)?;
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
                        let k_ptr = (mtp.kv_caches[ml].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
                        cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                            self.d_kv.ptr, mlw.kv_norm.ptr, k_ptr,
                            cur_mi, cur_start_pos, std::ptr::null(), SW_DEC_SLOT_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                            tc.rope_theta, 0, tc.rms_norm_eps, stream,
                        );
                    }
                }
                self.mtp = Some(mtp);
            }
        }
        if !use_graph {
            self.kick_next_engram_plan_chunk();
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
            let k_ptr = (mtp.kv_caches[ml].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
            cuda_ops::rad_cuda_kv_norm_rope_scatter_f16(
                self.d_kv_aux.ptr, mlw.kv_norm.ptr, k_ptr,
                mi, start_pos, d_sp, SW_DEC_SLOT_RING as i32, tc.head_dim as i32, tc.qk_rope_head_dim as i32,
                tc.rope_theta, 0, tc.rms_norm_eps, aux,
            );
        }
    }

    unsafe fn enqueue_update_mtp_aux_tree(&self, mtp: &DsparkMtp, mi: i32, start_pos: i32, d_sp: *const i32, main_len: i32, fork_depth: i32, aux: CudaStream) {
        let tc = &self.cfg.text_config;
        let d = tc.hidden_size;
        self.exl3_proj_aux(mtp.d_taps_f16.ptr, &mtp.main_proj, mtp.d_main_proj.ptr, mi, 0, aux);
        cuda_ops::rad_cuda_rms_norm_bf16w_f16(mtp.d_main_proj.ptr, mtp.main_norm.ptr, mtp.d_main_x.ptr, mi, d as i32, tc.rms_norm_eps, aux);
        let d_tree_pos = self.d_multi_pos.ptr as *const i32;
        let d_tree_base_sw = self.d_multi_bases.ptr as *const i32;
        for ml in 0..mtp.layers.len() {
            let mlw = &mtp.layers[ml];
            self.exl3_proj_aux(mtp.d_main_x.ptr, &mlw.wkv, self.d_kv_aux.ptr, mi, 0, aux);
            let k_ptr = (mtp.kv_caches[ml].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
            if mi <= 32 && SW_DEC_SLOT_RING == SW_SLOT_RING {
                cuda_ops::rad_cuda_kv_norm_rope_scatter_multi_f16(
                    self.d_kv_aux.ptr, mlw.kv_norm.ptr, k_ptr, mi,
                    d_tree_base_sw, d_tree_pos, SW_DEC_SLOT_RING as i32, SW_DEC_SLOT_RING as i32,
                    tc.head_dim as i32, tc.qk_rope_head_dim as i32, tc.rope_theta, 0, tc.rms_norm_eps, aux,
                );
            } else {
                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv_aux.ptr, mlw.kv_norm.ptr, self.d_kv_aux.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                cuda_ops::rad_cuda_rope_yarn_tree_f16(std::ptr::null_mut(), self.d_kv_aux.ptr, mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, d_sp, main_len, fork_depth, tc.rope_theta, 0, 1.0f32, aux);
                cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_aux.ptr, self.d_kv_aux.ptr, k_ptr, k_ptr, mi, start_pos, d_sp, SW_DEC_SLOT_RING as i32, tc.head_dim as i32, aux);
            }
        }
    }

    pub fn copy_kv_rows_all_layers(&mut self, src_pos: i32, dst_pos: i32, count: i32) -> Result<()> {
        if count <= 0 || src_pos == dst_pos {
            return Ok(());
        }
        let tc = &self.cfg.text_config;
        let stream: CudaStream = std::ptr::null_mut();
        let comp_raw_off = self.comp_raw_base() * tc.head_dim * 2;
        let mtp_off = self.mtp_raw_base() * tc.head_dim * 2;
        unsafe {
            for (l, kv) in self.kv_caches.iter().enumerate() {
                let loff = self.layer_raw_base(l) * tc.head_dim * 2;
                let kp = (kv.k_cache.ptr as *mut u8).add(loff) as *mut c_void;
                cuda_ops::rad_cuda_kv_copy_rows_f16(kp, src_pos, dst_pos, count, Self::layer_sw_ring(l) as i32, tc.head_dim as i32, stream);
            }
            if let Some(ref mtp) = self.mtp {
                for kv in &mtp.kv_caches {
                    let kp = (kv.k_cache.ptr as *mut u8).add(mtp_off) as *mut c_void;
                    cuda_ops::rad_cuda_kv_copy_rows_f16(kp, src_pos, dst_pos, count, SW_DEC_SLOT_RING as i32, tc.head_dim as i32, stream);
                }
            }
            for cs in &self.comp_slots {
                if cs.weights.ratio == 1 {
                    let cmp_off = self.kv_slot_base * tc.head_dim * 2;
                    let cp = (cs.comp_kv.ptr as *mut u8).add(cmp_off) as *mut c_void;
                    cuda_ops::rad_cuda_kv_copy_rows_f16(cp, src_pos, dst_pos, count, self.kv_slot_ctx as i32, tc.head_dim as i32, stream);
                } else {
                    if let Some(ref rk) = cs.raw_kv {
                        let rp = (rk.ptr as *mut u8).add(comp_raw_off) as *mut c_void;
                        cuda_ops::rad_cuda_kv_copy_rows_f16(rp, src_pos, dst_pos, count, COMP_RAW_RING as i32, tc.head_dim as i32, stream);
                    }
                    if let Some(ref rg) = cs.raw_gate {
                        let gp = (rg.ptr as *mut u8).add(comp_raw_off) as *mut c_void;
                        cuda_ops::rad_cuda_kv_copy_rows_f16(gp, src_pos, dst_pos, count, COMP_RAW_RING as i32, tc.head_dim as i32, stream);
                    }
                    let c0 = dst_pos / 2;
                    let c1 = (dst_pos + count) / 2;
                    let n_pairs = c1 - c0;
                    if n_pairs > 0 {
                        if let (Some(ref rk), Some(ref rg)) = (&cs.raw_kv, &cs.raw_gate) {
                            let rp = (rk.ptr as *const u8).add(comp_raw_off) as *const c_void;
                            let gp = (rg.ptr as *const u8).add(comp_raw_off) as *const c_void;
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
                                COMP_RAW_RING as i32,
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
                                    let idx_off = (self.kv_slot_base / cs.weights.ratio) * 144;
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
                        let idx_off = self.kv_slot_base * 144;
                        let kp = (kc.ptr as *mut u8).add(idx_off) as *mut c_void;
                        cuda_ops::rad_cuda_kv_copy_rows_f16(kp, src_pos, dst_pos, count, self.kv_slot_ctx as i32, 72, stream);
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
        let mut tree_pos = [0i32; 32];
        let mut tree_bases = [0i32; 64];
        let sw_ring_i = SW_SLOT_RING as i32;
        let ctx_i = self.kv_slot_ctx.max(1) as i32;
        for mr in 0..m.min(32) {
            let p = if mr >= main_len {
                start_pos + fork_depth as i32 + 1 + (mr - main_len) as i32
            } else {
                start_pos + mr as i32
            };
            tree_pos[mr] = p;
            tree_bases[mr] = ((start_pos + mr as i32) % sw_ring_i) - (p % sw_ring_i);
            tree_bases[32 + mr] = ((start_pos + mr as i32) % ctx_i) - (p % ctx_i);
        }
        let tp_bytes = unsafe { std::slice::from_raw_parts(tree_pos.as_ptr() as *const u8, m.min(32) * 4) };
        self.d_multi_pos.copy_from(tp_bytes, Some(stream)).map_err(CudaFail)?;
        let tb_bytes = unsafe { std::slice::from_raw_parts(tree_bases.as_ptr() as *const u8, 64 * 4) };
        self.d_multi_bases.copy_from(tb_bytes, Some(stream)).map_err(CudaFail)?;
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
                self.engram_host.as_ref().map(|eh| eh.start_prefetch_ctx_staged(&ctx4))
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
                let eng_dptr: *const c_void = if self.rank == self.engram_host_rank {
                    let row_buf = cur_engram_pf.as_mut().unwrap().take_table(table_idx)?;
                    let bytes = row_buf.as_bytes();
                    if self.world > 1 {
                        if let Some(dp) = comm.bcast_bytes_rdma_to_dptr(self.engram_host_rank, Some(bytes), bytes.len(), stream)? {
                            dp
                        } else {
                            let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(bytes), bytes.len())?;
                            self.copy_to_attn_out(bytes, Some(stream))?;
                            self.ptr_attn_out() as *const c_void
                        }
                    } else {
                        self.copy_to_attn_out(bytes, Some(stream))?;
                        self.ptr_attn_out() as *const c_void
                    }
                } else if let Some(dp) = comm.bcast_bytes_rdma_to_dptr(self.engram_host_rank, None, eng_bytes, stream)? {
                    dp
                } else {
                    let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, eng_bytes)?;
                    self.copy_to_attn_out(&row_bytes, Some(stream))?;
                    self.ptr_attn_out() as *const c_void
                };
                unsafe {
                    cuda_ops::rad_cuda_engram_decode_fp8_to_f16(eng_dptr, self.ptr_engram_in(), (m * 24) as i32, stream);
                    let ew = &self.engram_layers[e_idx];
                    self.exl3_proj(self.ptr_engram_in(), &ew.wkv, self.ptr_engram_kv(), mi, 0, stream);
                    cuda_ops::rad_cuda_engram_gate_f32(self.d_streams.ptr, self.ptr_engram_kv(), ew.q_weight.ptr, ew.k_weight.ptr, mi, d as i32, tc.rms_norm_eps, stream);
                }
            }
            let is_comp_l = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
            let comp_ratio_l = if is_comp_l {
                self.comp_slots.iter().rfind(|s| s.layer_id <= l).map(|cs| cs.weights.ratio as i32).unwrap_or(0)
            } else {
                0
            };
            let n_comp_end_l = if is_comp_l && comp_ratio_l > 0 {
                (start_pos + mi).min(self.kv_slot_ctx as i32) / comp_ratio_l
            } else {
                0
            };
            let use_dsa_l = self.dsa_slot_valid && !self.idx_slots.is_empty() && is_comp_l && n_comp_end_l > tc.index_topk as i32;
            if use_graph {
                let gkey = (l, m, use_dsa_l, self.kv_slot_base, self.kv_slot_ctx, self.dsa_slot_valid);
                if !self.tree_attn_graphs.contains_key(&gkey) {
                    let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
                    let prev_mix = if l > 0 && !has_engram {
                        comm.rdma_ptrs_slot(1).map(|(s, r)| (s as *const c_void, r as *const c_void))
                    } else {
                        None
                    };
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_attn_half_tree(l, m, start_pos, d_sp_ptr, -1, -1, prev_mix, branch_dst0, use_dsa_l, 0, false, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.tree_attn_graphs.insert(gkey, g);
                }
                self.tree_attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_attn_half_tree(l, m, start_pos, std::ptr::null(), main_len as i32, fork_depth as i32, None, branch_dst0, use_dsa_l, n_comp_end_l, false, stream);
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
                        if l + 1 == self.layers.len() {
                            self.maybe_tap_final_layer(mi, stream);
                        }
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
            self.head_proj_cert_argmax(self.d_normed.ptr, mi, comm, stream);
            if has_mtp {
                self.aux_stream.join(stream);
            }
        }
        rad_cuda::sync_stream(stream).map_err(CudaFail)?;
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
        let mut tree_pos = [0i32; 32];
        let mut tree_bases = [0i32; 64];
        let sw_ring_i = SW_SLOT_RING as i32;
        let ctx_i = self.kv_slot_ctx.max(1) as i32;
        for mr in 0..m.min(32) {
            let p = start_pos + pos_off[mr];
            tree_pos[mr] = p;
            tree_bases[mr] = ((start_pos + mr as i32) % sw_ring_i) - (p % sw_ring_i);
            tree_bases[32 + mr] = ((start_pos + mr as i32) % ctx_i) - (p % ctx_i);
        }
        let tp_bytes = unsafe { std::slice::from_raw_parts(tree_pos.as_ptr() as *const u8, m.min(32) * 4) };
        self.d_multi_pos.copy_from(tp_bytes, Some(stream)).map_err(CudaFail)?;
        let tb_bytes = unsafe { std::slice::from_raw_parts(tree_bases.as_ptr() as *const u8, 64 * 4) };
        self.d_multi_bases.copy_from(tb_bytes, Some(stream)).map_err(CudaFail)?;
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
                self.engram_host.as_ref().map(|eh| eh.start_prefetch_ctx_staged(&ctx4))
            } else {
                None
            }
        } else {
            None
        };

        let use_ring = use_graph && comm.rdma_ring_active();
        if use_ring {
            let n_layers = self.layers.len();
            let segs = self.ring_engram_segments(n_layers);
            let mkey = self.capture_mega_tree_graph(m, start_pos, comm)?;
            for (si, &(_, _, eng_opt)) in segs.iter().enumerate() {
                if let Some(e_idx) = eng_opt {
                    self.fetch_one_engram_table_ring(e_idx, m, &mut cur_engram_pf, comm, stream)?;
                }
                self.mega_tree_graphs.get(&mkey).unwrap()[si].launch_on(stream).map_err(CudaFail)?;
            }
        } else {
        for l in 0..self.layers.len() {
            if let Some(e_idx) = self.engram_layers.iter().position(|e| e.layer_id == l) {
                let table_idx = self.engram_layers[e_idx].table_idx;
                let eng_bytes = m * 24 * 264;
                let eng_dptr: *const c_void = if self.rank == self.engram_host_rank {
                    let row_buf = cur_engram_pf.as_mut().unwrap().take_table(table_idx)?;
                    let bytes = row_buf.as_bytes();
                    if self.world > 1 {
                        if let Some(dp) = comm.bcast_bytes_rdma_to_dptr(self.engram_host_rank, Some(bytes), bytes.len(), stream)? {
                            dp
                        } else {
                            let _ = comm.bcast_bytes_rdma(self.engram_host_rank, Some(bytes), bytes.len())?;
                            self.copy_to_attn_out(bytes, Some(stream))?;
                            self.ptr_attn_out() as *const c_void
                        }
                    } else {
                        self.copy_to_attn_out(bytes, Some(stream))?;
                        self.ptr_attn_out() as *const c_void
                    }
                } else if let Some(dp) = comm.bcast_bytes_rdma_to_dptr(self.engram_host_rank, None, eng_bytes, stream)? {
                    dp
                } else {
                    let row_bytes = comm.bcast_bytes_rdma(self.engram_host_rank, None, eng_bytes)?;
                    self.copy_to_attn_out(&row_bytes, Some(stream))?;
                    self.ptr_attn_out() as *const c_void
                };
                unsafe {
                    cuda_ops::rad_cuda_engram_decode_fp8_to_f16(eng_dptr, self.ptr_engram_in(), (m * 24) as i32, stream);
                    let ew = &self.engram_layers[e_idx];
                    self.exl3_proj(self.ptr_engram_in(), &ew.wkv, self.ptr_engram_kv(), mi, 0, stream);
                    cuda_ops::rad_cuda_engram_gate_f32(self.d_streams.ptr, self.ptr_engram_kv(), ew.q_weight.ptr, ew.k_weight.ptr, mi, d as i32, tc.rms_norm_eps, stream);
                }
            }
            let is_comp_l = tc.compress_ratios.get(l).copied().unwrap_or(0) > 0;
            let comp_ratio_l = if is_comp_l {
                self.comp_slots.iter().rfind(|s| s.layer_id <= l).map(|cs| cs.weights.ratio as i32).unwrap_or(0)
            } else {
                0
            };
            let n_comp_end_l = if is_comp_l && comp_ratio_l > 0 {
                (start_pos + mi).min(self.kv_slot_ctx as i32) / comp_ratio_l
            } else {
                0
            };
            let use_dsa_l = self.dsa_slot_valid && !self.idx_slots.is_empty() && is_comp_l && n_comp_end_l > tc.index_topk as i32;
            if use_graph {
                let gkey = (l, m, use_dsa_l, self.kv_slot_base, self.kv_slot_ctx, self.dsa_slot_valid);
                if !self.tree_attn_graphs.contains_key(&gkey) {
                    let has_engram = self.engram_layers.iter().any(|e| e.layer_id == l);
                    let prev_mix = if l > 0 && !has_engram {
                        comm.rdma_ptrs_slot(1).map(|(s, r)| (s as *const c_void, r as *const c_void))
                    } else {
                        None
                    };
                    let g = unsafe {
                        CudaCapturedGraph::capture(|gs| {
                            self.enqueue_attn_half_tree(l, m, start_pos, d_sp_ptr, -1, -1, prev_mix, branch_dst0, use_dsa_l, 0, false, gs);
                        })
                    }
                    .map_err(CudaFail)?;
                    self.tree_attn_graphs.insert(gkey, g);
                }
                self.tree_attn_graphs.get(&gkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else {
                unsafe {
                    self.enqueue_attn_half_tree(l, m, start_pos, d_sp_ptr, -1, -1, None, branch_dst0, use_dsa_l, n_comp_end_l, false, stream);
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
                        if l + 1 == self.layers.len() {
                            self.maybe_tap_final_layer(mi, stream);
                        }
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
            let hkey = self.capture_tree_head_graph(m, comm)?;
            self.tree_head_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
        unsafe {
            if has_mtp {
                self.aux_stream.fork(stream);
                if let Some(ref mtp) = self.mtp {
                    self.enqueue_update_mtp_aux_tree(mtp, mi, start_pos, d_sp_ptr, -1, -1, self.aux_stream.stream);
                }
            }
            self.head_proj_cert_argmax(self.d_normed.ptr, mi, comm, stream);
            if has_mtp {
                self.aux_stream.join(stream);
            }
        }
        }
        rad_cuda::sync_stream(stream).map_err(CudaFail)?;
        let mut best_vals = self.d_best_val.as_f32_slice()[..m].to_vec();
        let mut best_ids: Vec<i32> = unsafe { std::slice::from_raw_parts(self.d_best_id.ptr as *const i32, m) }.to_vec();
        let offset = (self.rank * self.head.n) as i32;
        for id in &mut best_ids {
            *id += offset;
        }
        comm.all_reduce_argmax(&mut best_vals, &mut best_ids)?;
        Ok(best_ids)
    }

    pub(crate) fn prefill_chunk_sizes(&self, has_rdma: bool) -> (usize, usize) {
        static NO_ROW_SHARD: OnceLock<bool> = OnceLock::new();
        let no_rs = *NO_ROW_SHARD.get_or_init(|| std::env::var("RAD_NO_ROW_SHARD").map(|v| v == "1").unwrap_or(false));
        let env_chunk = env_pf_chunk();
        let tc = &self.cfg.text_config;
        let rs_ok = !no_rs && self.world == 2 && has_rdma && self.vis_spans.is_empty() && self.layers.len() >= 20;
        let shrink_rs_ok = rs_ok
            && self.layers.len() == 40
            && tc.sliding_window == 128
            && tc.kv_source_layer_ids.contains(&20)
            && self.engram_layers.iter().all(|e| e.layer_id < 21)
            && self.comp_slots.iter().all(|s| s.layer_id < 21)
            && self.idx_slots.iter().all(|s| s.layer_id < 21 || s.weights.wk.is_none());
        let dec_sz = env_chunk.clamp(512, MAX_DEC_PREFILL);
        let all_janght = !self.layers.is_empty() && self.layers.iter().all(|l| l.janght_moe.is_some());
        let pf16k_ok = shrink_rs_ok
            && all_janght
            && !env_no_fused_fp8_woa()
            && tc.head_dim == 512
            && ((tc.num_attention_heads / self.world) % 16) == 0
            && self.layers[..20].iter().all(|l| {
                !l.wo_a_slices.is_empty()
                    && l.wo_a_slices[0].is_mxfp8()
                    && l.wo_a_slices[0].k == 4096
                    && !l.wo_a_mxfp8_swz.is_empty()
                    && !l.wo_a_mxfp8_swz[0].is_null()
            });
        let enc_cap = if pf16k_ok {
            ENC_SCRATCH_RING.saturating_sub(256).min(MAX_BATCH)
        } else {
            MAX_DEC_PREFILL
        };
        let enc_sz = if rs_ok {
            (env_chunk.clamp(1024, enc_cap) & !63).max(1024)
        } else {
            dec_sz
        };
        (enc_sz, dec_sz)
    }

    pub fn start_r1_engram_plan(&mut self, plan: &[i32], has_rdma: bool) {
        self.pending_engram.clear();
        self.r1_engram_plan = None;
        if plan.len() <= 3 || self.engram_layers.is_empty() {
            return;
        }
        let Some(ref eh) = self.engram_host else {
            return;
        };
        let n = plan.len() - 3;
        let (enc_sz, dec_sz) = self.prefill_chunk_sizes(has_rdma);
        let plan_chunks = prefill_chunk_plan(n, enc_sz, dec_sz);
        let chunks: Vec<(usize, usize)> = plan_chunks.into_iter().map(|(cs, cl, _)| (cs, cl)).collect();
        let fh = plan.to_vec();
        let init_q = chunks.len().min(3);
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

    pub fn start_inflight_engram_chunk(&mut self, seq: &[i32]) {
        self.inflight_engram = None;
        if seq.len() <= 3 || self.engram_layers.is_empty() {
            return;
        }
        let Some(ref eh) = self.engram_host else {
            return;
        };
        let n = seq.len() - 3;
        self.inflight_engram = Some(eh.start_prefetch_seq(seq, 3, n));
    }

    pub fn clear_inflight_engram(&mut self) {
        self.inflight_engram = None;
    }

    pub fn activate_inflight_engram(&mut self) {
        if let Some(pf) = self.inflight_engram.take() {
            self.pending_engram.push_front(pf);
        }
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
        let use_head_graph = matches!(m, 1..=32 | 36 | 48 | 64)
            && comm.rdma_ptrs().is_some();
        if use_head_graph {
            let hkey = self.capture_head_mtp_graph(m, comm)?;
            self.head_mtp_graphs.get(&hkey).unwrap().launch_on(stream).map_err(CudaFail)?;
        } else {
            unsafe {
                if has_mtp {
                    self.aux_stream.fork(stream);
                    if let Some(ref mtp) = self.mtp {
                        self.enqueue_update_mtp_aux(mtp, m as i32, start_pos, std::ptr::null(), self.aux_stream.stream);
                    }
                }
                self.head_proj_cert_argmax(self.d_normed.ptr, m as i32, comm, stream);
                if has_mtp {
                    self.aux_stream.join(stream);
                }
            }
        }
        rad_cuda::sync_stream(stream).map_err(CudaFail)?;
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
            self.head_proj_cert_argmax(head_in, 1, comm, stream);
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
        self.sam_dv_cap = 16;
        self.sam_hit_streak = 0;
        self.sam_miss_cooldown = 0;
        self.last_draft_had_sam_dv = false;
        self.last_acc = 0;
        self.dspark_blocks = 1;
        self.ver_base_ms = self.ver_base_ms.clamp(13.0f32, 27.0f32);
        self.ver_slope_ms = self.ver_slope_ms.clamp(1.2f32, 6.5f32);
        self.platt_a0 = 0.50f32 * self.global_platt_a0 + 0.50f32 * 1.0f32;
        self.platt_b0 = 0.50f32 * self.global_platt_b0 + 0.50f32 * 0.55f32;
        self.platt_a1 = 0.50f32 * self.global_platt_a1 + 0.50f32 * 1.0f32;
        self.platt_b1 = 0.50f32 * self.global_platt_b1 + 0.50f32 * 0.55f32;
        self.platt_apg = 0.50f32 * self.global_platt_apg + 0.50f32 * 1.0f32;
        self.platt_bpg = 0.50f32 * self.global_platt_bpg + 0.50f32 * 1.65f32;
        self.platt_ab2 = 0.50f32 * self.global_platt_ab2 + 0.50f32 * 1.0f32;
        self.platt_bb2 = 0.50f32 * self.global_platt_bb2 + 0.50f32 * 0.45f32;
        self.platt_obs = 0;
        self.platt_steps = 0;
        self.conf_bias = self.platt_b0;
        self.conf_bias_pg = self.platt_bpg;
        self.conf_bias_b2 = self.platt_bb2;
        self.ema_pos_acc = NEUTRAL_EMA_POS_ACC;
        self.ema_pos_obs = 0;
        let n = tokens.len();
        let (enc_sz, dec_sz) = self.prefill_chunk_sizes(comm.rdma_ptrs().is_some());
        let plan_chunks = prefill_chunk_plan(n, enc_sz, dec_sz);
        self.pending_engram.clear();
        self.r0_engram_plan = None;
        let mut sent_r1_plan = false;
        if self.rank == 0 && !self.engram_layers.is_empty() && (plan_chunks.len() > 1 || n >= 4096) {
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
                let init_q = chunks.len().min(3);
                for k in 0..init_q {
                    let (cs, cl) = chunks[k];
                    self.pending_engram.push_back(eh.start_prefetch_seq(&fh, p0 + cs, cl));
                }
                self.r0_engram_plan = Some((fh, p0, chunks, init_q));
            }
        }
        if self.pos > 0 {
            let hfd_s = self.kv_raw_base / SW_SLOT_RING;
            comm.broadcast_cmd_u32s(23u32, &[hfd_s as u32])?;
            self.hfd_reset_slot(hfd_s);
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
            self.kick_next_engram_plan_chunk();
        }
        let (last_cs, last_cl, _) = *plan_chunks.last().unwrap();
        let last_chunk = &tokens[last_cs..last_cs + last_cl];
        comm.broadcast_cmd_i32_vec(14u32, last_chunk)?;
        let res = self.step_batch_last_topk(last_chunk, comm);
        if sent_r1_plan {
            let mut c19 = 19u32;
            let _ = comm.broadcast_u32(&mut c19);
        }
        self.pending_engram.clear();
        self.r0_engram_plan = None;
        let cands = res?;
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
        let (branch_dst0, branch_dst1) = if m * d * 2 <= 40 * 1024 * 1024 {
            (comm.rdma_ptrs_slot(0).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr), comm.rdma_ptrs_slot(1).map(|(s, _)| s).unwrap_or(self.d_branch_out.ptr))
        } else {
            (self.d_branch_out.ptr, self.d_branch_out.ptr)
        };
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
            cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, std::ptr::null(), lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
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
            self.exl3_proj(self.d_q_normed.ptr, &lw.wq_b, self.ptr_q(), mi, 0, stream);
            cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
            cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, start_pos, std::ptr::null(), tc.rope_theta, 0, 1.0f32, stream);
            let (prof_k, prof_ring) = if m > SW_SLOT_RING - 256 {
                (self.d_enc_k_tmp.ptr, ENC_SCRATCH_RING as i32)
            } else {
                (self.kv_caches[0].k_cache.ptr, SW_SLOT_RING as i32)
            };
            cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, prof_k, prof_k, mi, start_pos, std::ptr::null(), prof_ring, tc.head_dim as i32, stream);
        }
        let _ = sync_t();
        let t_qkv = t1.elapsed().as_secs_f64() * 1e6;

        let fused_fp8_woa = !env_no_fused_fp8_woa()
            && m >= 128
            && (m & 15) == 0
            && tc.head_dim == 512
            && (n_heads_local % 16) == 0
            && lw.wo_a_slices[0].is_mxfp8()
            && lw.wo_a_slices[0].k == 4096
            && !lw.wo_a_mxfp8_swz.is_empty()
            && !lw.wo_a_mxfp8_swz[0].is_null();
        let t2 = std::time::Instant::now();
        unsafe {
            let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
            let (prof_k, prof_ring) = if m > SW_SLOT_RING - 256 {
                (self.d_enc_k_tmp.ptr as *const c_void, ENC_SCRATCH_RING as i32)
            } else {
                (self.kv_caches[0].k_cache.ptr as *const c_void, SW_SLOT_RING as i32)
            };
            if fused_fp8_woa {
                cuda_ops::rad_cuda_mqa_attn_sink_causal_fp8_woa_f16(self.ptr_q(), prof_k, std::ptr::null(), sink_ptr, self.ptr_attn_out(), mi, n_heads_local as i32, start_pos, std::ptr::null(), self.max_ctx as i32, prof_ring, tc.sliding_window as i32, 0, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, 0, stream);
            } else {
                cuda_ops::rad_cuda_mqa_attn_sink_causal_f16(self.ptr_q(), prof_k, prof_k, std::ptr::null(), sink_ptr, self.ptr_attn_out(), self.d_z_scratch.ptr, mi, n_heads_local as i32, start_pos, std::ptr::null(), self.max_ctx as i32, prof_ring, tc.sliding_window as i32, 0, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, 0, stream);
            }
        }
        let _ = sync_t();
        let t_attn = t2.elapsed().as_secs_f64() * 1e6;

        let t3 = std::time::Instant::now();
        unsafe {
            if fused_fp8_woa {
                let s0 = &lw.wo_a_slices[0];
                cuda_ops::rad_cuda_janght_mxfp8_batched_group_prequant_f16(
                    self.ptr_attn_out(),
                    lw.wo_a_mxfp8_w.as_ptr(),
                    lw.wo_a_mxfp8_swz.as_ptr(),
                    self.ptr_wo_mid(),
                    mi,
                    lw.wo_a_slices.len() as i32,
                    s0.k as i32,
                    s0.n as i32,
                    stream,
                );
                self.exl3_proj(self.ptr_wo_mid(), &lw.wo_b, branch_dst0, mi, 0, stream);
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
            cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
            let coal_k = std::env::var("RAD_MOE_COAL_K")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(4)
                .clamp(0, 8);
            let eff_top_p = if mi > 48 || self.scoring_exact_mode { 1.0f32 } else { self.expert_top_p };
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
                    self.ptr_moe_outs(),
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
        self.sam_dv_cap = 16;
        self.sam_hit_streak = 0;
        self.sam_miss_cooldown = 0;
        self.last_draft_had_sam_dv = false;
        self.last_acc = 0;
        self.dspark_blocks = 1;
        self.ver_base_ms = self.ver_base_ms.clamp(13.0f32, 27.0f32);
        self.ver_slope_ms = self.ver_slope_ms.clamp(1.2f32, 6.5f32);
        self.platt_a0 = 0.50f32 * self.global_platt_a0 + 0.50f32 * 1.0f32;
        self.platt_b0 = 0.50f32 * self.global_platt_b0 + 0.50f32 * 0.55f32;
        self.platt_a1 = 0.50f32 * self.global_platt_a1 + 0.50f32 * 1.0f32;
        self.platt_b1 = 0.50f32 * self.global_platt_b1 + 0.50f32 * 0.55f32;
        self.platt_apg = 0.50f32 * self.global_platt_apg + 0.50f32 * 1.0f32;
        self.platt_bpg = 0.50f32 * self.global_platt_bpg + 0.50f32 * 1.65f32;
        self.platt_ab2 = 0.50f32 * self.global_platt_ab2 + 0.50f32 * 1.0f32;
        self.platt_bb2 = 0.50f32 * self.global_platt_bb2 + 0.50f32 * 0.45f32;
        self.platt_obs = 0;
        self.platt_steps = 0;
        self.conf_bias = self.platt_b0;
        self.conf_bias_pg = self.platt_bpg;
        self.conf_bias_b2 = self.platt_bb2;
        self.ema_pos_acc = NEUTRAL_EMA_POS_ACC;
        self.ema_pos_obs = 0;
        let n = tokens.len();
        let (enc_sz, dec_sz) = self.prefill_chunk_sizes(comm.rdma_ptrs().is_some());
        let plan_chunks = prefill_chunk_plan(n, enc_sz, dec_sz);
        self.pending_engram.clear();
        self.r0_engram_plan = None;
        let mut sent_r1_plan = false;
        if self.rank == 0 && !self.engram_layers.is_empty() && (plan_chunks.len() > 1 || n >= 4096) {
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
                let init_q = chunks.len().min(3);
                for k in 0..init_q {
                    let (cs, cl) = chunks[k];
                    self.pending_engram.push_back(eh.start_prefetch_seq(&fh, p0 + cs, cl));
                }
                self.r0_engram_plan = Some((fh, p0, chunks, init_q));
            }
        }
        if self.pos > 0 {
            let hfd_s = self.kv_raw_base / SW_SLOT_RING;
            comm.broadcast_cmd_u32s(23u32, &[hfd_s as u32])?;
            self.hfd_reset_slot(hfd_s);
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
            self.kick_next_engram_plan_chunk();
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
        self.r0_engram_plan = None;
        r
    }

    pub fn score_prompt_logprobs_chunk(&mut self, tokens: &[i32], targets: &[i32], comm: &mut Tp2Comm) -> Result<Vec<f32>> {
        let m = tokens.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        self.scoring_exact_mode = true;
        unsafe {
            cuda_ops::rad_cuda_set_exact_pf_mode(1);
        }
        let fwd_res = self.forward_layers(tokens, comm, false, false, false);
        unsafe {
            cuda_ops::rad_cuda_set_exact_pf_mode(0);
        }
        self.scoring_exact_mode = false;
        let _ = fwd_res?;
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
        let chunk_sz = env_pf_chunk().min(MAX_DEC_PREFILL);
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
        let l_pre = prefix.len().min(20);
        let n_blk = n_blocks.max(1).min(5);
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
        let mut raw_logits_pg = Vec::with_capacity(n_blk * blk);
        let mut pg_offset: usize = 0;
        let mut raw_logits_b2 = Vec::with_capacity(n_blk * blk);
        let mut b2_offset: usize = 0;
        let mut fork_cands: Vec<(usize, i32, f32)> = Vec::with_capacity(n_blk * blk);
        let mut fork_branches: Vec<ForkBranch> = Vec::with_capacity(4);
        out.push(anchor);
        static EVICT_ALPHA: OnceLock<f32> = OnceLock::new();
        let evict_alpha = *EVICT_ALPHA.get_or_init(|| {
            std::env::var("RAD_SPARK_EVICT_ALPHA")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0f32)
        });
        let min_p1 = tune_min_p1();
        let min_p2 = tune_min_p2();
        let mut draft_b1_ms = self.draft_b1_ms_ema;
        let mut draft_b2_ms = self.draft_b2_ms_ema;
        let platt_a0 = self.platt_a0;
        let platt_b0 = self.platt_b0;
        let platt_a1 = self.platt_a1;
        let platt_b1 = self.platt_b1;
        let platt_apg = self.platt_apg;
        let platt_bpg = self.platt_bpg;
        let platt_ab2 = self.platt_ab2;
        let platt_bb2 = self.platt_bb2;
        for &pt in prefix.iter().take(l_pre) {
            out.push(pt);
            probs.push(0.97f32);
        }
        let mut blocks_drafted = 0usize;
        let mut had_sam_ext = false;
        self.last_draft_had_sam_dv = l_pre > 0;
        let use_shortlist_all = self.use_draft_shortlist();
        let in_graph_mk_b1 = use_mtp_graph && comm.rdma_ring_active() && m_rank == 256 && blk <= 8;
        let mut hist_tail = [-1i32; 4];
        let mut hist_tail_len = 0usize;
        if in_graph_mk_b1 {
            let tbl_sz = std::mem::size_of::<RadSamSpTable>();
            let sp_slot = hfd_slot.min(self.sam_sp_slots.len().saturating_sub(1));
            let mut pkt = [0u8; 160];
            if self.rank == 0 {
                let (hctx, hlen) = init_sp_ctx(history, &[]);
                for k in 0..4 {
                    pkt[8 + k * 4..12 + k * 4].copy_from_slice(&hctx[k].to_le_bytes());
                }
                pkt[24..28].copy_from_slice(&hlen.to_le_bytes());
                if let Some(delta) = self.sam_sp_slots[sp_slot].can_apply_delta(history, history.len(), 32) {
                    pkt[0] = 1u8;
                    pkt[1] = delta as u8;
                    pkt[4..8].copy_from_slice(&(history.len() as u32).to_le_bytes());
                    let st = history.len() - delta;
                    for j in 0..delta {
                        pkt[28 + j * 4..32 + j * 4].copy_from_slice(&history[st + j].to_le_bytes());
                    }
                } else {
                    let tail_n = history.len().min(771);
                    pkt[0] = 0u8;
                    pkt[1] = 0u8;
                    pkt[4..8].copy_from_slice(&(tail_n as u32).to_le_bytes());
                    pkt[28..32].copy_from_slice(&(history.len() as u32).to_le_bytes());
                }
            }
            comm.bcast_small_rdma(0, &mut pkt)?;
            for k in 0..4 {
                hist_tail[k] = i32::from_le_bytes([
                    pkt[8 + k * 4],
                    pkt[9 + k * 4],
                    pkt[10 + k * 4],
                    pkt[11 + k * 4],
                ]);
            }
            hist_tail_len = (i32::from_le_bytes([pkt[24], pkt[25], pkt[26], pkt[27]]) as usize).min(4);
            let prev_gen = self.sam_sp_slots[sp_slot].gen;
            let mut used_delta = false;
            if pkt[0] == 1u8 {
                let n_delta = (pkt[1] as usize).min(32);
                let new_total = u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) as usize;
                let mut added = [0i32; 32];
                for j in 0..n_delta {
                    added[j] = i32::from_le_bytes([
                        pkt[28 + j * 4],
                        pkt[29 + j * 4],
                        pkt[30 + j * 4],
                        pkt[31 + j * 4],
                    ]);
                }
                self.sam_sp_slots[sp_slot].apply_delta(&added[..n_delta], new_total);
                used_delta = true;
            } else {
                let tail_n = (u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) as usize).min(771);
                let total_len = u32::from_le_bytes([pkt[28], pkt[29], pkt[30], pkt[31]]) as usize;
                if tail_n > 0 {
                    let mut tail_buf = vec![0u8; tail_n * 4];
                    if self.rank == 0 {
                        let st = history.len().saturating_sub(tail_n);
                        for j in 0..tail_n {
                            tail_buf[j * 4..j * 4 + 4].copy_from_slice(&history[st + j].to_le_bytes());
                        }
                    }
                    comm.bcast_small_rdma(0, &mut tail_buf)?;
                    let mut tail_toks = Vec::with_capacity(tail_n);
                    for j in 0..tail_n {
                        tail_toks.push(i32::from_le_bytes([
                            tail_buf[j * 4],
                            tail_buf[j * 4 + 1],
                            tail_buf[j * 4 + 2],
                            tail_buf[j * 4 + 3],
                        ]));
                    }
                    self.sam_sp_slots[sp_slot].rebuild_from_slice(&tail_toks, total_len);
                } else {
                    self.sam_sp_slots[sp_slot].rebuild_from_slice(&[], total_len);
                }
            }
            if used_delta
                && !self.sam_sp_slots[sp_slot].full_dirty
                && self.sam_sp_gpu_slot[0] == Some((sp_slot, prev_gen))
            {
                let dst_tbl = unsafe { &mut *(mtp.d_sam_sp_table.ptr as *mut RadSamSpTable) };
                self.sam_sp_slots[sp_slot].copy_delta_to_table(dst_tbl);
            } else {
                let sp_slice = &mut mtp.d_sam_sp_table.as_bytes_mut()[..tbl_sz];
                self.sam_sp_slots[sp_slot].copy_to_slice(sp_slice);
            }
            self.sam_sp_gpu_slot[0] = Some((sp_slot, self.sam_sp_slots[sp_slot].gen));
        }

        let mut kv_cached_clean: usize = 0;
        let mut engram_warmed: usize = 0;
        if self.rank == self.engram_host_rank && !out.is_empty() {
            if let Some(ref eh) = self.engram_host {
                let mut w_ctx = Vec::with_capacity(out.len());
                for idx in 0..out.len() {
                    let mut c = [-1i32; 4];
                    for back in 0..4usize {
                        c[back] = if idx >= back {
                            out[idx - back]
                        } else {
                            let hb = back - idx;
                            if hist_tail_len >= hb {
                                hist_tail[hist_tail_len - hb]
                            } else {
                                -1
                            }
                        };
                    }
                    w_ctx.push(c);
                }
                eh.warm_table0_only_ctx(&w_ctx);
                engram_warmed = out.len();
            }
        }
        let mut last_blk_probs_start: usize = 0;
        let mut last_blk_probs_end: usize = 0;
        for b_idx in 0..n_blk {
            let mut blk_had_sam_ext = false;
            if b_idx > 0 {
                let mut ctrl = [0u8; 88];
                if self.rank == 0 {
                    let sam_lim = (1 + self.sam_dv_cap)
                        .min(31)
                        .min(self.kv_slot_ctx.saturating_sub(self.pos + 1));
                    let cap_ext = sam_lim.saturating_sub(out.len()).min(20);
                    let in_streak = self.sam_hit_streak >= 1;
                    let mut sam_dv = false;
                    if cap_ext >= 2 && *out.last().unwrap() != self.cfg.eos_token_id {
                        let sam_ext = self
                            .extend_slot_sam_streak(hfd_slot, history, &out, cap_ext, 3, in_streak)
                            .or_else(|| ngram_draft_suffix(history, &out, cap_ext));
                        if let Some((extra, true)) = sam_ext {
                            let n_ext = extra.len().min(20);
                            ctrl[1] = n_ext as u8;
                            ctrl[2] = 1;
                            sam_dv = true;
                            for (j, &tk) in extra.iter().take(n_ext).enumerate() {
                                ctrl[8 + j * 4..12 + j * 4].copy_from_slice(&tk.to_le_bytes());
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
                    let can_fit = next_len - 1 + blk <= 30
                        && next_len - 1 - kv_cached_clean + blk <= 28
                        && (!sam_dv || next_len + blk <= sam_lim)
                        && last_tok != self.cfg.eos_token_id
                        && self.pos + next_len - 1 + blk < self.kv_slot_ctx;
                    if can_fit && evict_alpha > 0.0f32 {
                        let b1_ms = draft_b1_ms.max(1.0f32);
                        let b2_ms = draft_b2_ms.max(1.0f32);
                        let cur_draft_ms = (b1_ms + ((b_idx.saturating_sub(1)) as f32) * b2_ms).max(1.0f32);
                        let next_blk_ms = b2_ms;
                        let mut e_cur = 1.0f32;
                        let mut r_cur = 1.0f32;
                        for (idx, &pp) in probs.iter().enumerate() {
                            let pe = self.ema_pos_acc[idx.min(self.ema_pos_acc.len() - 1)];
                            let pb = if pp >= 0.85f32 || self.platt_steps >= 14 {
                                pp
                            } else {
                                let w = (14 - self.platt_steps) as f32 / 14.0f32;
                                if idx < 5 {
                                    let alpha = 0.15f32 * w;
                                    (1.0f32 - alpha) * pp + alpha * pe
                                } else {
                                    let alpha = 0.05f32 * w;
                                    (1.0f32 - alpha) * pp + alpha * pp.max(pe)
                                }
                            };
                            r_cur *= pb;
                            e_cur += r_cur;
                        }
                        let p_sam_ext = if sam_dv { 0.97f32 } else { 0.80f32 };
                        for _ in 0..(ctrl[1] as usize) {
                            r_cur *= p_sam_ext;
                            e_cur += r_cur;
                        }
                        let mut log_sum = 0.0f32;
                        let mut cnt_p = 0usize;
                        let mut min_p_last_block = 1.0f32;
                        let p_slice = if last_blk_probs_end > last_blk_probs_start && last_blk_probs_end <= probs.len() {
                            &probs[last_blk_probs_start..last_blk_probs_end]
                        } else {
                            let tail_start = probs.len().saturating_sub(blk);
                            &probs[tail_start..]
                        };
                        for &pp in p_slice {
                            let pc = pp.clamp(0.05f32, 0.99f32);
                            log_sum += pc.ln();
                            if pc < min_p_last_block {
                                min_p_last_block = pc;
                            }
                            cnt_p += 1;
                        }
                        if cnt_p == 0 {
                            min_p_last_block = 0.50f32;
                        }
                        let p_blk = if cnt_p > 0 { (log_sum / (cnt_p as f32)).exp() } else { 0.50f32 };
                        let tail_n = p_slice.len().min(3);
                        let p_tail = if tail_n > 0 {
                            let mut ls = 0.0f32;
                            for &pp in &p_slice[p_slice.len() - tail_n..] {
                                ls += pp.clamp(0.05f32, 0.99f32).ln();
                            }
                            (ls / (tail_n as f32)).exp()
                        } else {
                            p_blk
                        };
                        let p_est_src = p_blk.max(0.70f32 * p_tail + 0.30f32 * p_blk);
                        let decay = if p_est_src >= 0.85f32 {
                            0.97f32
                        } else if p_est_src >= 0.75f32 {
                            0.94f32
                        } else {
                            0.86f32
                        };
                        let p_next_blk = (p_est_src * decay).clamp(0.05f32, 0.98f32);
                        let mut e_next = e_cur;
                        let mut r_next = r_cur;
                        let rate_cur = e_cur / (cur_draft_ms + self.est_ver_ms(next_len)).max(10.0f32);
                        let mut best_rate_next = 0.0f32;
                        for j in 0..blk {
                            let pe = self.ema_pos_acc[(next_len.saturating_sub(1) + j).min(self.ema_pos_acc.len() - 1)];
                            let p_est = if p_est_src >= 0.85f32 || self.platt_steps >= 14 {
                                p_next_blk.clamp(0.05f32, 0.98f32)
                            } else {
                                let w = (14 - self.platt_steps) as f32 / 14.0f32;
                                if p_est_src >= 0.75f32 {
                                    let alpha = 0.10f32 * w;
                                    ((1.0f32 - alpha) * p_next_blk + alpha * p_next_blk.max(pe)).clamp(0.05f32, 0.98f32)
                                } else {
                                    let alpha = 0.15f32 * w;
                                    ((1.0f32 - alpha) * p_next_blk + alpha * pe).clamp(0.05f32, 0.98f32)
                                }
                            };
                            r_next *= p_est;
                            e_next += r_next;
                            let rn = e_next / (cur_draft_ms + next_blk_ms + self.est_ver_ms(next_len + j + 1)).max(10.0f32);
                            if rn > best_rate_next {
                                best_rate_next = rn;
                            }
                        }
                        let base_thresh = if b_idx == 1 {
                            min_p1
                        } else if b_idx == 2 {
                            min_p2
                        } else {
                            (min_p2 * 0.75f32).min(0.18f32)
                        };
                        let ev_r_thresh = if best_rate_next > rate_cur * 1.015f32 {
                            base_thresh.min(0.24f32)
                        } else {
                            base_thresh
                        };
                        let min_p_blk = if b_idx == 1 { 0.50f32 } else if b_idx == 2 { 0.60f32 } else { 0.74f32 };
                        let conf_ok = min_p_last_block >= 0.45f32;
                        let opt_b2 = b_idx == 1 && conf_ok && r_cur >= base_thresh && p_est_src >= 0.74f32;
                        let opt_b3 = b_idx == 2 && conf_ok && r_cur >= base_thresh && p_est_src >= 0.80f32;
                        let rate_fac = if p_est_src >= 0.78f32 { 0.96f32 } else { 1.00f32 };
                        if opt_b2
                            || opt_b3
                            || (sam_dv && ctrl[1] >= 2 && b_idx <= 2 && r_cur >= 0.25f32 && p_est_src >= 0.58f32)
                            || (p_est_src >= min_p_blk && r_cur >= ev_r_thresh && (tune_spec_no_trunc() || best_rate_next > rate_cur * rate_fac))
                        {
                            ctrl[0] = 1;
                        }
                    }
                }
                comm.bcast_small_rdma(0, &mut ctrl)?;
                let n_ext = (ctrl[1] as usize).min(20);
                if n_ext > 0 {
                    had_sam_ext = true;
                    blk_had_sam_ext = true;
                    if ctrl[2] != 0 {
                        self.last_draft_had_sam_dv = true;
                    }
                    let p_sam = if ctrl[2] != 0 { 0.985f32 } else { 0.80f32 };
                    for j in 0..n_ext {
                        let tk = i32::from_le_bytes([ctrl[8 + j * 4], ctrl[9 + j * 4], ctrl[10 + j * 4], ctrl[11 + j * 4]]);
                        out.push(tk);
                        probs.push(p_sam);
                    }
                }
                if ctrl[0] == 0 {
                    break;
                }
                if self.rank == self.engram_host_rank && out.len() > engram_warmed {
                    let warm_end = out.len();
                    if let Some(ref eh) = self.engram_host {
                        let mut w_ctx = Vec::with_capacity(warm_end - engram_warmed);
                        for idx in engram_warmed..warm_end {
                            let mut c = [-1i32; 4];
                            for back in 0..4usize {
                                c[back] = if idx >= back {
                                    out[idx - back]
                                } else {
                                    let hb = back - idx;
                                    if hist_tail_len >= hb {
                                        hist_tail[hist_tail_len - hb]
                                    } else {
                                        -1
                                    }
                                };
                            }
                            w_ctx.push(c);
                        }
                        eh.warm_table0_only_ctx(&w_ctx);
                        engram_warmed = warm_end;
                    }
                }
            }
            let head_off = out.len() - 1 - kv_cached_clean;
            let is_sam_grafted = (b_idx == 0 && l_pre > 0) || blk_had_sam_ext;
            let cur_blk = head_off + blk;
            if cur_blk > 28 {
                break;
            }
            blocks_drafted += 1;
            let g_before_blk = self.total_graph_count();
            let t_blk = Instant::now();
            let qnorm_on = dspark_qnorm_enabled();
            let pos_shift = dspark_pos_shift();
            let cur_mi = cur_blk as i32;
            let use_g = use_mtp_graph && head_off == 0;
            let use_pg = use_mtp_graph && head_off > 0;
            let start_pos = (self.pos + kv_cached_clean) as i32;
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
            let do_l0_pg_dedup = use_ring_mtp && use_pg && blk >= 3 && mtp.layers.len() > 1;
            if do_l0_dedup {
                let ded_in = [out[0], tc.dspark_noise_token_id];
                let tok_bytes = unsafe { std::slice::from_raw_parts(ded_in.as_ptr() as *const u8, 8) };
                self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
            } else if do_l0_pg_dedup {
                let l0_len = head_off + 2;
                let mut ded_in = Vec::with_capacity(l0_len);
                for j in 0..=head_off {
                    ded_in.push(out[kv_cached_clean + j]);
                }
                ded_in.push(tc.dspark_noise_token_id);
                let tok_bytes = unsafe { std::slice::from_raw_parts(ded_in.as_ptr() as *const u8, l0_len * 4) };
                self.d_tok_ids.copy_from(tok_bytes, Some(stream)).map_err(CudaFail)?;
            } else {
                let mut draft_in = vec![tc.dspark_noise_token_id; cur_blk];
                for j in 0..=head_off {
                    draft_in[j] = out[kv_cached_clean + j];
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
                    for j in 0..blk {
                        std::ptr::write_volatile(&mut st.out_tok[j], -1i32);
                    }
                }
                std::sync::atomic::fence(Ordering::Release);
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
                let mkey = self.capture_mtp_mega_graph(&mtp, mtp_mode, comm)?;
                self.mtp_mega_graphs.get(&mkey).unwrap().launch_on(stream).map_err(CudaFail)?;
            } else if use_ring_mtp && use_pg {
                let scatter_clean = pos_shift == 0;
                let mkey = self.capture_mtp_prefix_mega_graph(&mtp, cur_blk, head_off, mtp_mode, comm)?;
                self.mtp_prefix_mega_graphs.get(&mkey).unwrap().launch_on(stream).map_err(CudaFail)?;
                if scatter_clean {
                    kv_cached_clean += head_off;
                }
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
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let dual_ok = self.qkv_a_dual_proj(self.d_normed.ptr, lw, self.d_q_lora.ptr, self.d_kv.ptr, mi, gs);
                                self.aux_stream.fork(gs);
                                if !dual_ok {
                                    self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
                                }
                                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                if !dual_ok {
                                    self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, gs);
                                }
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                                self.aux_stream.join(gs);
                                cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                                let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
                                cuda_ops::rad_cuda_mqa_attn_sink_dspark_f16(self.ptr_q(), mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.ptr_attn_out(), mi, n_heads_local as i32, start_pos, d_sp_ptr, SW_DEC_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, gs);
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
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, cur_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                if tail_only {
                                    self.aux_stream.fork(gs);
                                    self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, cur_mi, 0, aux);
                                    cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                    cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, cur_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, aux);
                                    let q_in = (self.d_normed.ptr as *const u8).add(head_off * d * 2) as *const c_void;
                                    self.exl3_proj(q_in, &lw.wq_a, self.d_q_lora.ptr, ex_mi, 0, gs);
                                    self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), ex_mi, gs);
                                    if qnorm_on {
                                        cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), ex_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                    }
                                    cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), std::ptr::null_mut(), ex_mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos + head_off as i32, d_rp_q_ptr, tc.rope_theta, 0, 1.0f32, gs);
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
                                    self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), cur_mi, gs);
                                    if qnorm_on {
                                        cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), cur_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                    }
                                    self.aux_stream.join(gs);
                                    cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), self.d_kv_normed.ptr, cur_mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                }
                                let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                                let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
                                let q_off_i = if tail_only { head_off as i32 } else { 0 };
                                cuda_ops::rad_cuda_mqa_attn_sink_dspark_prefix_f16(self.ptr_q(), mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.ptr_attn_out(), ex_mi, cur_mi, n_heads_local as i32, start_pos, d_sp_ptr, SW_DEC_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, head_off as i32, q_off_i, gs);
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
                        cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, cur_mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        self.aux_stream.fork(stream);
                        self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, cur_mi, 0, aux);
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, cur_mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                        if tail_only {
                            cuda_ops::rad_cuda_rope_yarn_f16(std::ptr::null_mut(), self.d_kv_normed.ptr, cur_mi, 0, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, std::ptr::null(), tc.rope_theta, 0, 1.0f32, aux);
                            let q_in = (self.d_normed.ptr as *const u8).add(head_off * d * 2) as *const c_void;
                            self.exl3_proj(q_in, &lw.wq_a, self.d_q_lora.ptr, ex_mi, 0, stream);
                            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), ex_mi, stream);
                            if qnorm_on {
                                cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), ex_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, stream);
                            }
                            cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), std::ptr::null_mut(), ex_mi, n_heads_local as i32, 0, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos + head_off as i32, std::ptr::null(), tc.rope_theta, 0, 1.0f32, stream);
                            self.aux_stream.join(stream);
                        } else {
                            self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, cur_mi, 0, stream);
                            self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), cur_mi, stream);
                            if qnorm_on {
                                cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), cur_mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, stream);
                            }
                            self.aux_stream.join(stream);
                            cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), self.d_kv_normed.ptr, cur_mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, std::ptr::null(), tc.rope_theta, 0, 1.0f32, stream);
                        }
                        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                        let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
                        let q_off_i = if tail_only { head_off as i32 } else { 0 };
                        cuda_ops::rad_cuda_mqa_attn_sink_dspark_prefix_f16(self.ptr_q(), mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.ptr_attn_out(), ex_mi, cur_mi, n_heads_local as i32, start_pos, std::ptr::null(), SW_DEC_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, head_off as i32, q_off_i, stream);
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
                                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let tk = tc.dspark_num_experts_per_tok as i32;
                                self.aux_stream.fork(gs);
                                self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, aux);
                                self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                                self.moe_route_layer(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, gs);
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
                                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(st_ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, pa_ptr, lw.ffn_norm.ptr, hc_ptr, self.d_pre_b.ptr, self.d_normed.ptr, ex_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let tk = tc.dspark_num_experts_per_tok as i32;
                                self.aux_stream.fork(gs);
                                self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, ex_mi, tc.swiglu_limit, true, aux);
                                self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, ex_mi, 0, aux);
                                self.moe_route_layer(lw, ex_mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, gs);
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
                        cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(st_ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, pa_ptr, lw.ffn_norm.ptr, hc_ptr, self.d_pre_b.ptr, self.d_normed.ptr, ex_mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        let tk = tc.dspark_num_experts_per_tok as i32;
                        self.aux_stream.fork(stream);
                        self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, ex_mi, tc.swiglu_limit, true, aux);
                        self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, ex_mi, 0, aux);
                        self.moe_route_layer(lw, ex_mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, stream);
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
                                self.enqueue_dspark_conf_base(self.d_streams.ptr, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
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
                                self.enqueue_dspark_conf_base(st_ptr as *const c_void, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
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
                        self.enqueue_dspark_conf_base(st_ptr, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, stream);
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
            last_blk_probs_start = probs.len();
            if in_graph_mk_b1 {
                if self.rank == self.engram_host_rank {
                    if let Some(ref eh) = self.engram_host {
                        let ev = self.poll_event.0;
                        let rec_ok = !ev.is_null() && unsafe { rad_cuda::cudaEventRecord(ev, stream) } == rad_cuda::CUDA_SUCCESS;
                        if rec_ok {
                            let mut polled_toks = [-1i32; 8];
                            let mut w_ctx = [[-1i32; 4]; 8];
                            let mut polled_n = 0usize;
                            let mut warmed_n = 0usize;
                            let early_target = if blk >= 3 { 2usize } else { blk };
                            let base_len = out.len();
                            let otok_base = unsafe {
                                let st = mtp.d_mk_state.ptr as *const RadMarkovB1State;
                                std::ptr::addr_of!((*st).out_tok) as *const i32
                            };
                            let mut spin = 0u32;
                            loop {
                                while polled_n < blk {
                                    let tk = unsafe { std::ptr::read_volatile(otok_base.add(polled_n)) };
                                    if tk < 0 {
                                        break;
                                    }
                                    polled_toks[polled_n] = tk;
                                    let idx = base_len + polled_n;
                                    let mut c = [-1i32; 4];
                                    for back in 0..4usize {
                                        c[back] = if back == 0 {
                                            tk
                                        } else if idx >= back {
                                            let prev_i = idx - back;
                                            if prev_i < base_len {
                                                out[prev_i]
                                            } else {
                                                polled_toks[prev_i - base_len]
                                            }
                                        } else {
                                            let hb = back - idx;
                                            if hist_tail_len >= hb {
                                                hist_tail[hist_tail_len - hb]
                                            } else {
                                                -1
                                            }
                                        };
                                    }
                                    w_ctx[polled_n] = c;
                                    polled_n += 1;
                                }
                                if warmed_n == 0 && polled_n >= early_target && polled_n < blk {
                                    eh.warm_table0_only_ctx(&w_ctx[..polled_n]);
                                    warmed_n = polled_n;
                                } else if blk >= 5 && warmed_n < 4 && polled_n >= 4 && polled_n < blk {
                                    eh.warm_table0_only_ctx(&w_ctx[warmed_n..polled_n]);
                                    warmed_n = polled_n;
                                }
                                if polled_n >= blk {
                                    break;
                                }
                                spin = spin.wrapping_add(1);
                                if (spin & 63) == 0 {
                                    let qrc = unsafe { cudaEventQuery(ev) };
                                    if qrc != 600 {
                                        break;
                                    }
                                }
                                std::hint::spin_loop();
                            }
                            if warmed_n > 0 && engram_warmed == base_len {
                                engram_warmed = base_len + warmed_n;
                            }
                        }
                    }
                }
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
                        if head_off > 0 && is_sam_grafted {
                            if raw_logits_pg.is_empty() {
                                pg_offset = probs.len();
                            }
                            if probs.len() == pg_offset + raw_logits_pg.len() {
                                raw_logits_pg.push(z);
                            }
                            let sig_pg = 1.0f32 / (1.0f32 + (-(platt_apg * z + platt_bpg)).exp());
                            let p_soft = p_raw.clamp(0.02f32, 0.995f32).powf(0.75f32);
                            let p_cal = if p_raw >= 0.85f32 {
                                (0.60f32 * sig_pg + 0.40f32 * p_soft).max(p_soft * 0.90f32)
                            } else {
                                0.70f32 * sig_pg + 0.30f32 * p_soft
                            };
                            (p_cal * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                        } else if head_off > 0 {
                            if raw_logits_b2.is_empty() {
                                b2_offset = probs.len();
                            }
                            if probs.len() == b2_offset + raw_logits_b2.len() {
                                raw_logits_b2.push(z);
                            }
                            let sig_b2 = 1.0f32 / (1.0f32 + (-(platt_ab2 * z + platt_bb2)).exp());
                            let p_soft = p_raw.clamp(0.02f32, 0.995f32).powf(0.70f32);
                            let p_cal = 0.55f32 * sig_b2 + 0.45f32 * p_soft;
                            (p_cal * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                        } else {
                            if l_pre == 0 && !had_sam_ext {
                                raw_logits.push(z);
                            }
                            let (pa, pb) = if i == 0 { (platt_a0, platt_b0) } else { (platt_a1, platt_b1) };
                            let sig = 1.0f32 / (1.0f32 + (-(pa * z + pb)).exp());
                            (sig * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                        }
                    } else {
                        (p_raw * evict_alpha.max(0.0f32)).min(1.0f32).powf(0.60f32)
                    };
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
                        let ids_ptr = (mtp.d_sl_ids.ptr as *const u8).add(i * 512 * 4) as *const c_void;
                        let scs_ptr = (mtp.d_sl_scores.ptr as *const u8).add(i * 512 * 4) as *const c_void;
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
                    if head_off > 0 && is_sam_grafted {
                        if raw_logits_pg.is_empty() {
                            pg_offset = probs.len();
                        }
                        if probs.len() == pg_offset + raw_logits_pg.len() {
                            raw_logits_pg.push(z);
                        }
                        let sig_pg = 1.0f32 / (1.0f32 + (-(platt_apg * z + platt_bpg)).exp());
                        let p_soft = p_raw.clamp(0.02f32, 0.995f32).powf(0.75f32);
                        let p_cal = if p_raw >= 0.85f32 {
                            (0.60f32 * sig_pg + 0.40f32 * p_soft).max(p_soft * 0.90f32)
                        } else {
                            0.70f32 * sig_pg + 0.30f32 * p_soft
                        };
                        (p_cal * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                    } else if head_off > 0 {
                        if raw_logits_b2.is_empty() {
                            b2_offset = probs.len();
                        }
                        if probs.len() == b2_offset + raw_logits_b2.len() {
                            raw_logits_b2.push(z);
                        }
                        let sig_b2 = 1.0f32 / (1.0f32 + (-(platt_ab2 * z + platt_bb2)).exp());
                        let p_soft = p_raw.clamp(0.02f32, 0.995f32).powf(0.70f32);
                        let p_cal = 0.55f32 * sig_b2 + 0.45f32 * p_soft;
                        (p_cal * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                    } else {
                        if l_pre == 0 && !had_sam_ext {
                            raw_logits.push(z);
                        }
                        let (pa, pb) = if i == 0 { (platt_a0, platt_b0) } else { (platt_a1, platt_b1) };
                        let sig = 1.0f32 / (1.0f32 + (-(pa * z + pb)).exp());
                        (sig * evict_alpha.max(0.0f32)).clamp(0.05f32, 0.99f32)
                    }
                } else {
                    (p_raw * evict_alpha.max(0.0f32)).min(1.0f32).powf(0.60f32)
                };
                probs.push(p_acc);
                out.push(bid);
            }
            }
            last_blk_probs_end = probs.len();
            if self.rank == 0 && self.total_graph_count() == g_before_blk {
                let blk_dt = t_blk.elapsed().as_secs_f32() * 1000.0;
                if blk_dt > 0.5f32 && blk_dt < 20.0f32 {
                    if b_idx == 0 && head_off == 0 {
                        draft_b1_ms = 0.85f32 * draft_b1_ms + 0.15f32 * blk_dt;
                    } else {
                        draft_b2_ms = 0.85f32 * draft_b2_ms + 0.15f32 * blk_dt;
                    }
                }
            }
            if !in_graph_mk_b1 && self.rank == self.engram_host_rank && out.len() > engram_warmed {
                let warm_end = out.len();
                if let Some(ref eh) = self.engram_host {
                    let mut w_ctx = Vec::with_capacity(warm_end - engram_warmed);
                    for idx in engram_warmed..warm_end {
                        let mut c = [-1i32; 4];
                        for back in 0..4usize {
                            c[back] = if idx >= back {
                                out[idx - back]
                            } else {
                                let hb = back - idx;
                                if hist_tail_len >= hb {
                                    hist_tail[hist_tail_len - hb]
                                } else {
                                    -1
                                }
                            };
                        }
                        w_ctx.push(c);
                    }
                    eh.warm_table0_only_ctx(&w_ctx);
                    engram_warmed = warm_end;
                }
            }
            if b_idx == 0 && !fork_cands.is_empty() {
                let ytree_on = tune_use_ytree();
                static YTREE_GPU_CONT: OnceLock<bool> = OnceLock::new();
                let ytree_gpu_cont = *YTREE_GPU_CONT.get_or_init(|| {
                    std::env::var("RAD_YTREE_GPU_CONT").map(|v| v == "1").unwrap_or(false)
                });
                if ytree_on && ytree_gpu_cont {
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
                                if alt_tok >= 0 && alt_tok != out[depth + 1] && alt_tok != eos_id && margin < 1.10f32 {
                                    let ev = r_here * (1.0f32 - p_j) * (-1.15f32 * margin).exp();
                                    if ev > 0.080f32 {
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
                                        let ids_ptr = (mtp.d_sl_ids.ptr as *const u8).add(rj * 512 * 4) as *const c_void;
                                        let scs_ptr = (mtp.d_sl_scores.ptr as *const u8).add(rj * 512 * 4) as *const c_void;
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
                                        let sig = 1.0f32 / (1.0f32 + (-(platt_a1 * z + platt_b1)).exp());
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
                                    let fext = self
                                        .extend_slot_sam_streak(hfd_slot, history, &fctx, fcap, 3, self.sam_hit_streak >= 1)
                                        .or_else(|| ngram_draft_suffix(history, &fctx, fcap));
                                    if let Some((extra, fdv)) = fext {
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
                                let sig = 1.0f32 / (1.0f32 + (-(platt_a1 * z + platt_b1)).exp());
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
                                let fext = self
                                    .extend_slot_sam(hfd_slot, history, &fctx, fcap, 3)
                                    .or_else(|| ngram_draft_suffix(history, &fctx, fcap));
                                if let Some((extra, fdv)) = fext {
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
                    if self.rank == self.engram_host_rank && !fork_branches.is_empty() {
                        if let Some(ref eh) = self.engram_host {
                            let mut fw_ctx = Vec::new();
                            for fb in &fork_branches {
                                for fi in 0..fb.toks.len() {
                                    let idx = fb.depth + 1 + fi;
                                    let mut c = [-1i32; 4];
                                    for back in 0..4usize {
                                        c[back] = if back <= fi {
                                            fb.toks[fi - back]
                                        } else if idx >= back {
                                            out[idx - back]
                                        } else {
                                            let hb = back - idx;
                                            if hist_tail_len >= hb {
                                                hist_tail[hist_tail_len - hb]
                                            } else {
                                                -1
                                            }
                                        };
                                    }
                                    fw_ctx.push(c);
                                }
                            }
                            if !fw_ctx.is_empty() {
                                eh.warm_table0_only_ctx(&fw_ctx);
                            }
                        }
                    }
                }
            }
        }
        let _ = engram_warmed;
        self.draft_b1_ms_ema = draft_b1_ms;
        self.draft_b2_ms_ema = draft_b2_ms;
        self.last_draft_logits = raw_logits;
        self.last_draft_logits_pg = raw_logits_pg;
        self.last_draft_pg_offset = pg_offset;
        self.last_draft_logits_b2 = raw_logits_b2;
        self.last_draft_b2_offset = b2_offset;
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
        let trace = tune_trace_spec();
        let max_blk = tune_max_dspark_blk();
        let rem_ctx_k = self.kv_slot_ctx.saturating_sub(self.pos + 1);
        let max_k = 31usize.min(rem_ctx_k);
        let sam_max_k = 63usize.min(rem_ctx_k);
        let g_before_draft = self.total_graph_count();
        let t_draft = Instant::now();
        let in_edit = self.last_acc >= 10;
        let sam_cap = (1 + self.sam_dv_cap).min(1 + sam_max_k);
        let neural_cap = (1 + self.sam_dv_cap).min(1 + max_k);
        let in_streak = self.sam_hit_streak >= 1;
        let allow_standalone_sam = if self.sam_miss_cooldown > 0 {
            self.sam_miss_cooldown -= 1;
            false
        } else {
            true
        };
        let mut used_sam_dv = false;
        let mut had_sam_tail = false;
        let mut sam_prefix_len: usize = 0;
        self.last_draft_had_sam_dv = false;
        let mut sam_fork_branch: Option<(Vec<i32>, bool)> = None;
        let b1_slot = self.kv_raw_base / SW_SLOT_RING;
        let (mut draft, mode) = if max_k >= 4 {
            if let Some(pd) = prediction_draft_cfg(pred_ids, history, anchor, max_k.max(64).min(rem_ctx_k), self.last_acc) {
                (pd, "prediction")
            } else if let Some((mut ng, mlen, is_dv)) = self
                .probe_slot_sam_streak_mlen(b1_slot, history, anchor, sam_cap, in_streak)
                .or_else(|| sam_probe_with_dv_mlen(history, anchor, sam_cap, in_edit))
            {
                let sam_k = ng.len().saturating_sub(1);
                if self.mtp.is_none()
                    || (allow_standalone_sam
                        && ((is_dv && sam_k >= 10 && (sam_k + 2 >= sam_cap || mlen >= 10))
                            || (self.sam_hit_streak >= 1 && is_dv && sam_k >= 7)
                            || (in_edit && in_streak && is_dv && sam_k >= 6)
                            || (!is_dv && mlen >= 14 && sam_k >= 8)))
                {
                    used_sam_dv = true;
                    if !(is_dv || in_edit) && ng.len() > 1 + max_k {
                        ng.truncate(1 + max_k);
                    }
                    if ng.len() > 32 && ng.len() < 36 {
                        ng.truncate(32);
                    } else if ng.len() > 36 && ng.len() < 48 {
                        ng.truncate(36);
                    } else if ng.len() > 48 && ng.len() < 64 {
                        ng.truncate(48);
                    }
                    if !self.engram_layers.is_empty() && !ng.is_empty() {
                        let hl = history.len();
                        let mut w_ctx = Vec::with_capacity(ng.len());
                        for idx in 0..ng.len() {
                            let mut c = [-1i32; 4];
                            for back in 0..4usize {
                                c[back] = if idx >= back {
                                    ng[idx - back]
                                } else {
                                    let hb = back - idx;
                                    if hl >= hb { history[hl - hb] } else { -1 }
                                };
                            }
                            w_ctx.push(c);
                        }
                        self.warm_engram_ctx_synced(&w_ctx, comm);
                    }
                    (ng, "ngram")
                } else if ((is_dv && sam_k >= 1) || (!is_dv && mlen >= 8 && sam_k >= 3)) && self.mtp.is_some() {
                    used_sam_dv = is_dv;
                    let p_len = if !in_streak {
                        let cap = if mlen >= 10 { 12usize } else { 10usize };
                        let c = sam_k.min(cap);
                        if c <= 6 { c } else { c & !1 }
                    } else if sam_k <= 6 {
                        sam_k
                    } else {
                        (sam_k & !1).min(14)
                    };
                    sam_prefix_len = p_len;
                    let pref = &ng[1..1 + p_len];
                    let blk_cap = if p_len > 10 { 1 } else if p_len >= 6 { 2 } else { max_blk };
                    let n_blk = blk_cap.min(max_blk).min(((self.kv_slot_ctx.saturating_sub(self.pos + p_len + 1)) / 5).max(1));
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
        let use_ytree = tune_use_ytree();
        let mut chosen_forks: Vec<(usize, Vec<i32>)> = Vec::new();
        if mode == "dspark" && draft.len() >= 2 {
            if self.last_draft_had_sam_dv {
                used_sam_dv = true;
            }
            neural_draft_cnt = draft.len() - 1;
            let cap_ext = neural_cap.saturating_sub(draft.len());
            if cap_ext >= 2 {
                let tail_min = if in_streak { 2 } else { 3 };
                let tail_ext = self
                    .extend_slot_sam_streak(b1_slot, history, &draft, cap_ext, tail_min, in_streak)
                    .or_else(|| ngram_draft_suffix(history, &draft, cap_ext));
                if let Some((extra, diff_ver)) = tail_ext {
                    if diff_ver || extra.len() >= 2 {
                        had_sam_tail = true;
                        if diff_ver {
                            used_sam_dv = true;
                        }
                        let take_n = if diff_ver { extra.len() } else { extra.len().min(6) };
                        let p_sam = if diff_ver { 0.985f32 } else { 0.78f32 };
                        for &tk in extra.iter().take(take_n) {
                            draft.push(tk);
                            self.last_draft_probs.push(p_sam);
                        }
                    }
                }
            }
            if draft.len() >= 2 && !self.last_draft_probs.is_empty() && !tune_spec_no_trunc() {
                let k_tot = (draft.len() - 1).min(31);
                let mut pc = 1.0f32;
                let mut ee = 1.0f32;
                for idx in 0..k_tot {
                    let p = self.last_draft_probs.get(idx).copied().unwrap_or(0.5f32);
                    let pe = self.ema_pos_acc[idx.min(self.ema_pos_acc.len() - 1)];
                    let pb = if p >= 0.85f32 || self.platt_steps >= 14 {
                        p
                    } else if idx < neural_draft_cnt {
                        let w = (14 - self.platt_steps) as f32 / 14.0f32;
                        if idx < 5 {
                            let alpha = 0.15f32 * w;
                            (1.0f32 - alpha) * p + alpha * pe
                        } else {
                            let alpha = 0.05f32 * w;
                            (1.0f32 - alpha) * p + alpha * p.max(pe)
                        }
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
                    let nb = self.last_blocks_drafted.max(1);
                    paid_draft_ms_est = self.draft_b1_ms_ema + ((nb - 1) as f32) * self.draft_b2_ms_ema;
                }
                let p0 = p_blend[0];
                let max_km_cand = if p0 < 0.25f32 { k_tot.min(1) } else { k_tot };
                let eos_id = self.cfg.eos_token_id;
                let can_tree = use_ytree
                    && self.pos + 26 <= self.kv_slot_ctx;
                let mut cand_branches: Vec<(usize, Vec<i32>, Vec<f32>, f32)> = Vec::new();
                if can_tree {
                    if let Some((ref stoks, is_dv)) = sam_fork_branch {
                        if !stoks.is_empty() && stoks[0] >= 0 && stoks[0] != draft[1] && stoks[0] != eos_id {
                            let cp = if is_dv { 0.94f32 } else { 0.78f32 };
                            let fprobs = vec![cp; stoks.len().saturating_sub(1)];
                            let gap = if is_dv { 0.65f32 } else { 0.85f32 };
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
                    let fork_cands_snap = self.last_fork_cands.clone();
                    for &(jd, alt_tok, margin) in &fork_cands_snap {
                        if jd >= k_tot || jd > 9 {
                            continue;
                        }
                        if alt_tok >= 0 && alt_tok != draft[jd + 1] && alt_tok != eos_id && margin < 1.25f32 {
                            let dup = cand_branches.iter().any(|(d, ts, _, _)| *d == jd && ts[0] == alt_tok);
                            if dup {
                                continue;
                            }
                            let mut ftoks = Vec::with_capacity(8);
                            let mut fprobs = Vec::with_capacity(7);
                            ftoks.push(alt_tok);
                            let mut fctx = Vec::with_capacity(jd + 2);
                            fctx.extend_from_slice(&draft[..=jd]);
                            fctx.push(alt_tok);
                            if let Some((extra, fdv)) = self
                                .extend_slot_sam_streak(b1_slot, history, &fctx, 6, 3, in_streak)
                                .or_else(|| ngram_draft_suffix(history, &fctx, 6))
                            {
                                if fdv || extra.len() >= 3 {
                                    let p_sam = if fdv { 0.95f32 } else { 0.80f32 };
                                    for &tk in &extra {
                                        ftoks.push(tk);
                                        fprobs.push(p_sam);
                                    }
                                }
                            }
                            cand_branches.push((jd, ftoks, fprobs, margin));
                        }
                    }
                    cand_branches.sort_by(|a, b| {
                        let ev_a = reach_at[a.0]
                            * (1.0f32 - p_blend[a.0])
                            * (-1.15f32 * a.3).exp()
                            * (1.0f32 + 0.35f32 * (a.1.len().saturating_sub(1).min(4) as f32));
                        let ev_b = reach_at[b.0]
                            * (1.0f32 - p_blend[b.0])
                            * (-1.15f32 * b.3).exp()
                            * (1.0f32 + 0.35f32 * (b.1.len().saturating_sub(1).min(4) as f32));
                        ev_b.total_cmp(&ev_a)
                    });
                    cand_branches.truncate(3);
                }
                let nf = cand_branches.len();
                let mut fork_gains: Vec<Vec<f32>> = Vec::with_capacity(nf);
                let mut fork_ok: Vec<bool> = vec![false; nf];
                for f in 0..nf {
                    let (jd, ref ftoks, ref fprobs, margin) = cand_branches[f];
                    let p_jd = p_blend[jd];
                    let mut gains = vec![0.0f32];
                    if !ftoks.is_empty() && jd < k_tot && jd <= 9 && p_jd >= 0.16f32 && margin < 1.25f32 {
                        let r2 = (-1.15f32 * margin).exp();
                        let tie_scale = (p_jd / 0.35f32).min(1.0f32);
                        let p_alt = (0.28f32 * r2 * tie_scale).clamp(0.01f32, 0.35f32);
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
                            let dm = if cur_fl[f] == 0 { 0.70f32 } else { 0.88f32 };
                            let ratio = dg / dm;
                            if ratio > pick_ratio {
                                pick_ratio = ratio;
                                pick_f = Some(f);
                                pick_dg = dg;
                                pick_dm = dm;
                            }
                        }
                        let Some(pf) = pick_f else { break };
                        if pick_dg < 0.06f32 {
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
                        if fr > best_r * 1.008f32 {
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
                    comm.broadcast_cmd_i32_vec(24u32, &[hfd_s as i32, pt, tt, dt])?;
                    self.hfd_update_miss(hfd_s, pt, tt, dt);
                }
                let main_acc = if fork_hit { hit_jd + 1 } else { k_acc };
                let prev_platt_obs = self.platt_obs;
                if !self.last_draft_logits.is_empty() && neural_draft_cnt > 0 {
                    let logits = std::mem::take(&mut self.last_draft_logits);
                    self.observe_platt_conf(&logits, neural_draft_cnt, main_acc);
                    self.observe_pos_acc(neural_draft_cnt, main_acc);
                }
                if !self.last_draft_logits_b2.is_empty() && neural_draft_cnt > 0 {
                    let logits_b2 = std::mem::take(&mut self.last_draft_logits_b2);
                    let b2_off = self.last_draft_b2_offset;
                    self.observe_platt_conf_b2(&logits_b2, b2_off, neural_draft_cnt, main_acc);
                }
                if !self.last_draft_logits_pg.is_empty() && neural_draft_cnt > 0 {
                    let logits_pg = std::mem::take(&mut self.last_draft_logits_pg);
                    let pg_off = self.last_draft_pg_offset;
                    self.observe_platt_conf_pg(&logits_pg, pg_off, neural_draft_cnt, main_acc);
                }
                if self.platt_obs > prev_platt_obs {
                    self.platt_steps = self.platt_steps.saturating_add(1);
                }
                if k_acc >= main_len {
                    self.dspark_blocks = (self.dspark_blocks + 1).min(max_blk);
                } else if k_acc <= 3 {
                    self.dspark_blocks = 1;
                } else if k_acc + 2 < main_len {
                    self.dspark_blocks = self.dspark_blocks.saturating_sub(1).max(1);
                }
                let sam_tail_kept = had_sam_tail && main_len > neural_draft_cnt + 1;
                let sam_used = used_sam_dv || sam_tail_kept;
                let eff_sam_pre = sam_prefix_len.min(main_len.saturating_sub(1));
                self.update_sam_streak(sam_used, used_sam_dv, mode, main_len, eff_sam_pre, main_acc);
                if trace && self.rank == 0 {
                    let p0 = self.last_draft_probs.first().copied().unwrap_or(0.0);
                    let p1 = self.last_draft_probs.get(1).copied().unwrap_or(0.0);
                    let p2 = self.last_draft_probs.get(2).copied().unwrap_or(0.0);
                    let cu = if tune_use_cert_head() { unsafe { cuda_ops::rad_cuda_janght_cert_head_last_union_cnt() } } else { -1 };
                    let z0 = self.mtp.as_ref().map(|m| m.d_conf_base.as_f32_slice()[0]).unwrap_or(0.0);
                    let z1 = self.mtp.as_ref().map(|m| m.d_conf_base.as_f32_slice()[1]).unwrap_or(0.0);
                    println!(
                        "[spec] mode={mode}+mtree draft={} nf={} acc={k_acc} fhit={fork_hit} flen={hit_flen} draft_ms={draft_ms:.1} ver_ms={ver_ms:.1} p=({p0:.2},{p1:.2},{p2:.2}) cb0=({z0:.2},{z1:.2}) cu={cu} vb={:.1} vs={:.2} cb={:.2}",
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
                    comm.broadcast_cmd_i32_vec(24u32, &[hfd_s as i32, pt, tt, dt])?;
                    self.hfd_update_miss(hfd_s, pt, tt, dt);
                }
                let prev_platt_obs = self.platt_obs;
                if !self.last_draft_logits.is_empty() && neural_draft_cnt > 0 {
                    let logits = std::mem::take(&mut self.last_draft_logits);
                    self.observe_platt_conf(&logits, neural_draft_cnt, k_acc);
                    self.observe_pos_acc(neural_draft_cnt, k_acc);
                }
                if !self.last_draft_logits_b2.is_empty() && neural_draft_cnt > 0 {
                    let logits_b2 = std::mem::take(&mut self.last_draft_logits_b2);
                    let b2_off = self.last_draft_b2_offset;
                    self.observe_platt_conf_b2(&logits_b2, b2_off, neural_draft_cnt, k_acc);
                }
                if !self.last_draft_logits_pg.is_empty() && neural_draft_cnt > 0 {
                    let logits_pg = std::mem::take(&mut self.last_draft_logits_pg);
                    let pg_off = self.last_draft_pg_offset;
                    self.observe_platt_conf_pg(&logits_pg, pg_off, neural_draft_cnt, k_acc);
                }
                if self.platt_obs > prev_platt_obs {
                    self.platt_steps = self.platt_steps.saturating_add(1);
                }
                if k_acc == draft.len() {
                    self.dspark_blocks = (self.dspark_blocks + 1).min(max_blk);
                } else if k_acc <= 3 {
                    self.dspark_blocks = 1;
                } else if k_acc + 2 < draft.len() {
                    self.dspark_blocks = self.dspark_blocks.saturating_sub(1).max(1);
                }
            }
            let sam_tail_kept = had_sam_tail && draft.len() > neural_draft_cnt + 1;
            let sam_used = used_sam_dv || sam_tail_kept;
            let eff_sam_pre = sam_prefix_len.min(draft.len().saturating_sub(1));
            self.update_sam_streak(sam_used, used_sam_dv, mode, draft.len(), eff_sam_pre, k_acc);
            if trace && self.rank == 0 {
                let p0 = self.last_draft_probs.first().copied().unwrap_or(0.0);
                let p1 = self.last_draft_probs.get(1).copied().unwrap_or(0.0);
                let p2 = self.last_draft_probs.get(2).copied().unwrap_or(0.0);
                let cu = if tune_use_cert_head() { unsafe { cuda_ops::rad_cuda_janght_cert_head_last_union_cnt() } } else { -1 };
                let z0 = self.mtp.as_ref().map(|m| m.d_conf_base.as_f32_slice()[0]).unwrap_or(0.0);
                let z1 = self.mtp.as_ref().map(|m| m.d_conf_base.as_f32_slice()[1]).unwrap_or(0.0);
                println!(
                    "[spec] mode={mode} draft={} acc={k_acc} draft_ms={draft_ms:.1} ver_ms={ver_ms:.1} p=({p0:.2},{p1:.2},{p2:.2}) cb0=({z0:.2},{z1:.2}) cu={cu} vb={:.1} vs={:.2} cb={:.2} scap={} sstr={}",
                    draft.len(), self.ver_base_ms, self.ver_slope_ms, self.conf_bias, self.sam_dv_cap, self.sam_hit_streak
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
        let g_before1 = self.total_graph_count();
        let t_ver1 = Instant::now();
        comm.broadcast_cmd_i32_vec(2u32, &[anchor])?;
        let preds = self.step_batch(&[anchor], comm)?;
        let ver_ms1 = t_ver1.elapsed().as_secs_f64() * 1000.0;
        if self.total_graph_count() == g_before1 {
            self.observe_verify_ms(1, ver_ms1 as f32);
        }
        if trace && self.rank == 0 {
            let p0 = self.last_draft_probs.first().copied().unwrap_or(0.0);
            println!(
                "[spec] mode={mode}+skip draft=1 acc=1 draft_ms={draft_ms:.1} ver_ms={ver_ms1:.1} p0={p0:.2} vb={:.1} vs={:.2} cb={:.2}",
                self.ver_base_ms, self.ver_slope_ms, self.conf_bias
            );
        }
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
                                cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                self.aux_stream.fork(gs);
                                self.exl3_proj_aux(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, aux);
                                cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, aux);
                                self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, gs);
                                self.q_norm_and_proj(self.d_q_lora.ptr, lw.q_norm.ptr, &lw.wq_b, self.ptr_q(), mi, gs);
                                if qnorm_on {
                                    cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, gs);
                                }
                                self.aux_stream.join(gs);
                                cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, d_rp_ptr, tc.rope_theta, 0, 1.0f32, gs);
                                let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                                let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
                                cuda_ops::rad_cuda_mqa_attn_sink_dspark_f16(self.ptr_q(), mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.ptr_attn_out(), mi, n_heads_local as i32, start_pos, d_sp_ptr, SW_DEC_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, gs);
                                if b_idx + 1 < n_blk {
                                    cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, mtp_k, mtp_k, mi, start_pos, d_sp_ptr, SW_DEC_SLOT_RING as i32, tc.head_dim as i32, gs);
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
                        cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_attn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_attn_fn_i8), lw.hc_attn_fn_sc.ptr, lw.hc_attn_base.ptr, lw.hc_attn_scale.ptr, prev_pre, lw.attn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_a.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
                        self.exl3_proj(self.d_normed.ptr, &lw.wq_a, self.d_q_lora.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_q_lora.ptr, lw.q_norm.ptr, self.d_q_normed.ptr, mi, tc.q_lora_rank as i32, tc.rms_norm_eps, stream);
                        self.exl3_proj(self.d_q_normed.ptr, &lw.wq_b, self.ptr_q(), mi, 0, stream);
                        if qnorm_on {
                            cuda_ops::rad_cuda_rms_norm_unit_f16(self.ptr_q(), mi * n_heads_local as i32, tc.head_dim as i32, tc.rms_norm_eps, stream);
                        }
                        self.exl3_proj(self.d_normed.ptr, &lw.wkv, self.d_kv.ptr, mi, 0, stream);
                        cuda_ops::rad_cuda_rms_norm_bf16w_f16(self.d_kv.ptr, lw.kv_norm.ptr, self.d_kv_normed.ptr, mi, tc.head_dim as i32, tc.rms_norm_eps, stream);
                        cuda_ops::rad_cuda_rope_yarn_f16(self.ptr_q(), self.d_kv_normed.ptr, mi, n_heads_local as i32, 1, tc.head_dim as i32, tc.qk_rope_head_dim as i32, rope_pos, std::ptr::null(), tc.rope_theta, 0, 1.0f32, stream);
                        let sink_ptr = (lw.attn_sink.ptr as *const f32).add(self.rank * n_heads_local);
                        let mtp_k = (mtp.kv_caches[l].k_cache.ptr as *mut u8).add(self.mtp_raw_base() * tc.head_dim * 2) as *mut c_void;
                        cuda_ops::rad_cuda_mqa_attn_sink_dspark_f16(self.ptr_q(), mtp_k, self.d_z_scratch.ptr, self.d_kv_normed.ptr, sink_ptr, self.ptr_attn_out(), mi, n_heads_local as i32, start_pos, std::ptr::null(), SW_DEC_SLOT_RING as i32, tc.sliding_window as i32, tc.head_dim as i32, attn_scale, tc.qk_rope_head_dim as i32, tc.rope_theta, pos_shift, stream);
                        if b_idx + 1 < n_blk {
                            cuda_ops::rad_cuda_kv_scatter_f16(self.d_kv_normed.ptr, self.d_kv_normed.ptr, mtp_k, mtp_k, mi, start_pos, std::ptr::null(), SW_DEC_SLOT_RING as i32, tc.head_dim as i32, stream);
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
                                cuda_ops::rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(self.d_streams.ptr, b_self, b_peer, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.hc_sinkhorn_iters as i32, tc.rms_norm_eps, tc.hc_eps, gs);
                                let tk = tc.dspark_num_experts_per_tok as i32;
                                self.aux_stream.fork(gs);
                                self.shared_gu_swiglu_proj(self.d_normed.ptr, lw, self.d_shared_g.ptr, mi, tc.swiglu_limit, true, aux);
                                self.exl3_proj_prerot_aux(self.d_shared_g.ptr, &lw.shared_w2, self.d_shared_out.ptr, mi, 0, aux);
                                self.moe_route_layer(lw, mi, tc.dspark_n_routed_experts as i32, tk, tc.routed_scaling_factor, self.mtp_expert_top_p(), 0, gs);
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
                        cuda_ops::rad_cuda_mhc_pre_coeff_rmsnorm(self.d_streams.ptr, lw.hc_ffn_fn.ptr, self.hc_fn_i8_ptr(&lw.hc_ffn_fn_i8), lw.hc_ffn_fn_sc.ptr, lw.hc_ffn_base.ptr, lw.hc_ffn_scale.ptr, self.d_pre_a.ptr, lw.ffn_norm.ptr, self.d_h_coeff.ptr, self.d_pre_b.ptr, self.d_normed.ptr, mi, d as i32, tc.rms_norm_eps, tc.hc_eps, stream);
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
                                self.enqueue_dspark_conf_base(self.d_streams.ptr, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, gs);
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
                        self.enqueue_dspark_conf_base(self.d_streams.ptr, self.d_pre_b.ptr, self.d_normed.ptr, cw.ptr, mtp.d_conf_base.ptr, mi, d as i32, stream);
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
        let trace = tune_trace_spec();
        static MAX_BLK_S: OnceLock<usize> = OnceLock::new();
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
        let b1_slot = self.kv_raw_base / SW_SLOT_RING;
        let (draft, _q_dists, mode) = if max_k >= 4 {
            if let Some(pd) = prediction_draft_cfg(pred_ids, history, anchor, max_k.max(64).min(self.kv_slot_ctx.saturating_sub(self.pos + 1)), self.last_acc) {
                (pd, Vec::new(), "prediction")
            } else if let Some((ng, _)) = self.probe_slot_sam(b1_slot, history, anchor, max_k) {
                (ng, Vec::new(), "ngram")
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

    #[test]
    fn prefill_chunk_plan_covers_exact_and_hits_fp8_tc_tail() {
        for &(enc_sz, dec_sz) in &[(16384usize, 4096usize), (16384, 2560), (8192, 4096), (6144, 4096), (6144, 2560), (4096, 4096), (2560, 2560)] {
            for &n in &[512usize, 2560, 2816, 2817, 2879, 2880, 3000, 3584, 3712, 3713, 3776, 3840, 3841, 4096, 4100, 6697, 8192, 8705, 8959, 8960, 15453, 15462, 15463, 15465, 16383, 16384, 16385, 18943, 18944, 18945, 32768, 34050, 34080, 34100, 34111, 34277, 65536, 68554, 131072, 262144, 274216, 1026000] {
                let plan = prefill_chunk_plan(n, enc_sz, dec_sz);
                assert!(!plan.is_empty());
                let mut pos = 0usize;
                for (idx, &(cs, cl, mode)) in plan.iter().enumerate() {
                    assert_eq!(cs, pos);
                    assert!(cl > 0);
                    if n > 2816 {
                        if idx + 1 == plan.len() {
                            assert_eq!(mode, 2u8);
                            assert!(cl >= 2560 && cl <= enc_sz.max(2560), "n={n} enc={enc_sz} tail cl={cl}");
                            if enc_sz >= 3584 {
                                assert!(((cl + 63) & !63) <= enc_sz, "n={n} enc={enc_sz} padded tail exceeds enc_sz cl={cl}");
                                assert!((cl & 63) == 0 || cl > 2560, "n={n} enc={enc_sz} unaligned tail cl={cl}");
                            } else {
                                assert_eq!(cl & 63, 0, "n={n} enc={enc_sz} unaligned tail cl={cl}");
                            }
                        } else {
                            assert_eq!(mode, 1u8);
                            assert!(cl >= 1 && cl <= enc_sz, "n={n} enc={enc_sz} cl={cl}");
                            if enc_sz >= 3584 {
                                assert_eq!(cl & 63, 0, "n={n} enc={enc_sz} unaligned enc cl={cl}");
                                assert!(cl >= 1024, "n={n} enc={enc_sz} tiny enc cl={cl}");
                            } else {
                                assert!((cl & 63) == 0 || cl < 1280, "n={n} enc={enc_sz} unaligned cl={cl}");
                            }
                        }
                    } else {
                        assert_eq!(mode, 0u8);
                        assert!(cl <= dec_sz);
                    }
                    pos += cl;
                }
                assert_eq!(pos, n);
            }
        }
        assert_eq!(prefill_chunk_plan(8192, 8192, 4096), vec![(0, 8192, 2u8)]);
        assert_eq!(prefill_chunk_plan(15453, 16384, 2560), vec![(0, 15453, 2u8)]);
        assert_eq!(prefill_chunk_plan(15463, 16384, 2560), vec![(0, 15463, 2u8)]);
        assert_eq!(prefill_chunk_plan(16384, 16384, 2560), vec![(0, 16384, 2u8)]);
        assert_eq!(prefill_chunk_plan(32768, 16384, 2560).len(), 2);
        assert_eq!(prefill_chunk_plan(65536, 16384, 2560).len(), 4);
        assert_eq!(prefill_chunk_plan(131072, 16384, 2560).len(), 8);
        assert_eq!(prefill_chunk_plan(262144, 16384, 2560).len(), 16);
        let p15462 = prefill_chunk_plan(15462, 8192, 4096);
        assert_eq!(p15462.len(), 2);
        assert_eq!(p15462[0].1 & 63, 0);
        assert!(p15462[1].1 > 2560);
    }

    #[test]
    fn rs_reshard_and_allgather_plans_exact() {
        let sim_reshard = |r0: &[usize], r1: &[usize], win_start: usize, new_m: usize| -> (Vec<usize>, Vec<usize>) {
            assert_eq!(r0.len(), r1.len());
            let old_m_loc = r0.len();
            let p = compute_rs_reshard_plan(old_m_loc, win_start, new_m);
            let new_m_loc = new_m / 2;
            assert_eq!(p.k0 + p.s1, new_m_loc);
            assert_eq!(p.s0 + p.k1, new_m_loc);
            let mut n0 = Vec::with_capacity(new_m_loc);
            n0.extend_from_slice(&r0[p.k0_src..p.k0_src + p.k0]);
            n0.extend_from_slice(&r1[p.s1_src..p.s1_src + p.s1]);
            let mut n1 = Vec::with_capacity(new_m_loc);
            n1.extend_from_slice(&r0[p.s0_src..p.s0_src + p.s0]);
            n1.extend_from_slice(&r1[p.k1_src..p.k1_src + p.k1]);
            (n0, n1)
        };
        let sim_allgather = |r0: &[usize], r1: &[usize], win_start: usize, new_m: usize| -> Vec<usize> {
            assert_eq!(r0.len(), r1.len());
            let (r0_rows, r0_off, r1_rows, r1_off) = compute_rs_allgather_plan(r0.len(), win_start, new_m);
            assert_eq!(r0_rows + r1_rows, new_m);
            let mut out = Vec::with_capacity(new_m);
            out.extend_from_slice(&r0[r0_off..r0_off + r0_rows]);
            out.extend_from_slice(&r1[r1_off..r1_off + r1_rows]);
            out
        };
        for &real_m in &[2561usize, 2562, 2623, 2624, 2817, 3000, 4096, 6272, 8192, 15463, 16383, 16384] {
            let m_pad = if ((real_m + 255) & !255) <= MAX_BATCH {
                (real_m + 255) & !255
            } else {
                (real_m + 63) & !63
            };
            let m_loc = m_pad / 2;
            let r0: Vec<usize> = (0..m_loc).collect();
            let r1: Vec<usize> = (m_loc..m_pad).collect();

            let ag2560 = sim_allgather(&r0, &r1, real_m - 2560, 2560);
            let exp2560: Vec<usize> = (real_m - 2560..real_m).collect();
            assert_eq!(ag2560, exp2560, "allgather L20 failed real_m={real_m}");

            let (d0, d1) = sim_reshard(&r0, &r1, real_m - 2560, 2560);
            assert_eq!([d0.as_slice(), d1.as_slice()].concat(), exp2560, "reshard L20 failed real_m={real_m}");

            let (mut s0, mut s1) = (d0, d1);
            for &next_m in &[2304usize, 2048, 1792, 1536, 1280, 1024, 768] {
                let (n0, n1) = sim_reshard(&s0, &s1, 256, next_m);
                let exp: Vec<usize> = (real_m - next_m..real_m).collect();
                assert_eq!([n0.as_slice(), n1.as_slice()].concat(), exp, "reshard next_m={next_m} failed real_m={real_m}");
                s0 = n0;
                s1 = n1;
            }

            let g = sim_allgather(&s0, &s1, 256, 512);
            let exp512: Vec<usize> = (real_m - 512..real_m).collect();
            assert_eq!(g, exp512, "allgather L36 failed real_m={real_m}");
        }
    }

    #[test]
    fn ring_copy_spans_exact_modulo_wrap() {
        for &(src_ring, dst_ring) in &[(SW_SLOT_RING, ENC_SCRATCH_RING), (ENC_SCRATCH_RING, SW_SLOT_RING), (COMP_RAW_RING, ENC_SCRATCH_RING), (ENC_SCRATCH_RING, COMP_RAW_RING)] {
            for &pos_beg in &[0usize, 1, 127, 255, 256, 4300, 4351, 4352, 16500, 16639, 16640, 33275, 131000] {
                for &n_rows in &[0usize, 1, 2, 128, 256, 4096, 4352] {
                    if n_rows > src_ring || n_rows > dst_ring {
                        continue;
                    }
                    let spans = ring_copy_spans(src_ring, dst_ring, pos_beg, n_rows);
                    assert!(spans.len() <= 3, "src={src_ring} dst={dst_ring} pos={pos_beg} n={n_rows} spans={spans:?}");
                    let mut src_buf = vec![usize::MAX; src_ring];
                    let mut dst_buf = vec![usize::MAX; dst_ring];
                    for k in 0..n_rows {
                        let p = pos_beg + k;
                        src_buf[p % src_ring] = p;
                    }
                    let mut copied = 0usize;
                    for (s_off, d_off, take) in spans {
                        assert!(take > 0);
                        assert!(s_off + take <= src_ring);
                        assert!(d_off + take <= dst_ring);
                        for j in 0..take {
                            dst_buf[d_off + j] = src_buf[s_off + j];
                        }
                        copied += take;
                    }
                    assert_eq!(copied, n_rows);
                    for k in 0..n_rows {
                        let p = pos_beg + k;
                        assert_eq!(dst_buf[p % dst_ring], p);
                    }
                }
            }
        }
    }

    #[test]
    fn sam_sp_slot_state_matches_full_build() {
        let mut hist: Vec<i32> = Vec::new();
        let mut st = SamSpSlotState::new();
        let mut ref_tbl = RadSamSpTable {
            keys: [0u64; 4096],
            toks: [0i32; 4096],
            boosts: [0.0f32; 4096],
            scale: 0.0f32,
            pad: 0i32,
        };
        let mut gpu_tbl = RadSamSpTable {
            keys: [0u64; 4096],
            toks: [0i32; 4096],
            boosts: [0.0f32; 4096],
            scale: 0.0f32,
            pad: 0i32,
        };
        let mut gpu_gen: Option<u64> = None;
        for step in 0..160usize {
            let add_n = (step % 7) + 1;
            let base = hist.len();
            for j in 0..add_n {
                hist.push((((base + j) * 13 + (step % 5)) % 97) as i32);
            }
            let prev_gen = st.gen;
            let mut used_delta = false;
            if let Some(delta) = st.can_apply_delta(&hist, hist.len(), 32) {
                st.apply_delta(&hist[hist.len() - delta..], hist.len());
                used_delta = true;
            } else {
                let tn = hist.len().min(771);
                st.rebuild_from_slice(&hist[hist.len() - tn..], hist.len());
            }
            if used_delta && !st.full_dirty && gpu_gen == Some(prev_gen) {
                st.copy_delta_to_table(&mut gpu_tbl);
            } else {
                let sz = std::mem::size_of::<RadSamSpTable>();
                let dst_b = unsafe { std::slice::from_raw_parts_mut(&mut gpu_tbl as *mut RadSamSpTable as *mut u8, sz) };
                st.copy_to_slice(dst_b);
            }
            gpu_gen = Some(st.gen);
            assert_eq!(gpu_tbl.scale, st.tbl.scale);
            assert_eq!(gpu_tbl.keys, st.tbl.keys);
            assert_eq!(gpu_tbl.toks, st.tbl.toks);
            assert_eq!(gpu_tbl.boosts, st.tbl.boosts);
            if hist.len() <= 769 {
                crate::mtp::build_sam_sp_table(&mut ref_tbl, &hist);
                assert_eq!(st.tbl.scale, ref_tbl.scale);
                assert_eq!(st.tbl.keys, ref_tbl.keys);
                assert_eq!(st.tbl.toks, ref_tbl.toks);
                assert_eq!(st.tbl.boosts, ref_tbl.boosts);
            }
        }
        let tn = hist.len().min(771);
        st.rebuild_from_slice(&hist[hist.len() - tn..], hist.len());
        crate::mtp::build_sam_sp_table(&mut ref_tbl, &hist);
        assert_eq!(st.tbl.scale, ref_tbl.scale);
        assert_eq!(st.tbl.keys, ref_tbl.keys);
        assert_eq!(st.tbl.toks, ref_tbl.toks);
        assert_eq!(st.tbl.boosts, ref_tbl.boosts);
    }

    #[test]
    fn dsa_split_h0_causal_balanced() {
        assert_eq!(compute_dsa_split_h0(0, 15488), 9984);
        assert_eq!(compute_dsa_split_h0(0, 9216), 5952);
        assert_eq!(compute_dsa_split_h0(9216, 6272), 3392);
        assert_eq!(compute_dsa_split_h0(14464, 1024), 512);
        for &sp in &[0i32, 1024, 4096, 9216, 16384, 32768] {
            for &mi in &[1024i32, 2048, 2560, 4096, 6272, 8192, 9216, 15488, 16384] {
                let h0 = compute_dsa_split_h0(sp, mi);
                assert!(h0 >= 256 && h0 <= mi - 256, "sp={sp} mi={mi} h0={h0}");
                assert_eq!(h0 & 63, 0, "sp={sp} mi={mi} h0={h0}");
            }
        }
    }
}
