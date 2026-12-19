use crate::device::{BlackholeBoard, BLACKHOLE_L1_BYTES_PER_CORE};
use crate::tile::{div_ceil, BFP4_TILE_BYTES, BFP8_TILE_BYTES, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, TILE_DIM};
use serde::{Deserialize, Serialize};

pub const BLACKHOLE_L1_FW_STACK_RESERVE: u64 = 65_536;
pub const BLACKHOLE_L1_CB_SCRATCH_RESERVE: u64 = 122_880;
pub const BLACKHOLE_L1_ALIGN_BYTES: u64 = 64;
pub const DSTREAMER_DEFAULT_TAP_RING_WINDOW: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DStreamerWeightFormat {
    Q4_0,
    Q8_0,
    Bfp4,
    Bfp8,
    Bf16,
}

impl DStreamerWeightFormat {
    pub fn bytes_for_matrix(self, rows: usize, cols: usize) -> u64 {
        if rows == 0 || cols == 0 {
            return 0;
        }
        match self {
            DStreamerWeightFormat::Q4_0 => {
                let blks = div_ceil(cols, 32) as u64;
                (rows as u64) * blks * (Q4_0_BLOCK_BYTES as u64)
            }
            DStreamerWeightFormat::Q8_0 => {
                let blks = div_ceil(cols, 32) as u64;
                (rows as u64) * blks * (Q8_0_BLOCK_BYTES as u64)
            }
            DStreamerWeightFormat::Bfp4 => {
                let rt = div_ceil(rows, TILE_DIM) as u64;
                let ct = div_ceil(cols, TILE_DIM) as u64;
                rt * ct * (BFP4_TILE_BYTES as u64)
            }
            DStreamerWeightFormat::Bfp8 => {
                let rt = div_ceil(rows, TILE_DIM) as u64;
                let ct = div_ceil(cols, TILE_DIM) as u64;
                rt * ct * (BFP8_TILE_BYTES as u64)
            }
            DStreamerWeightFormat::Bf16 => {
                let rt = div_ceil(rows, TILE_DIM) as u64;
                let ct = div_ceil(cols, TILE_DIM) as u64;
                rt * ct * 2048u64
            }
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            DStreamerWeightFormat::Q4_0 => "Q4_0",
            DStreamerWeightFormat::Q8_0 => "Q8_0",
            DStreamerWeightFormat::Bfp4 => "BFP4",
            DStreamerWeightFormat::Bfp8 => "BFP8",
            DStreamerWeightFormat::Bf16 => "BF16",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DStreamerModelProfile {
    pub name: String,
    pub n_adapter_layers: usize,
    pub hidden_dim: usize,
    pub adapter_q_heads: usize,
    pub adapter_kv_heads: usize,
    pub head_dim: usize,
    pub mlp_rank: usize,
    pub tap_layers: usize,
    pub tap_ring_window: usize,
    pub gru_hidden: usize,
    pub shortlist_vocab: usize,
    pub has_anchor_proj: bool,
    pub causal_block: bool,
}

impl DStreamerModelProfile {
    pub fn qwen3_4b_k4() -> Self {
        Self {
            name: "qwen3-4b-k4".to_string(),
            n_adapter_layers: 4,
            hidden_dim: 2560,
            adapter_q_heads: 16,
            adapter_kv_heads: 2,
            head_dim: 128,
            mlp_rank: 1536,
            tap_layers: 4,
            tap_ring_window: DSTREAMER_DEFAULT_TAP_RING_WINDOW,
            gru_hidden: 1024,
            shortlist_vocab: 8192,
            has_anchor_proj: true,
            causal_block: false,
        }
    }

    pub fn qwen4_35b_a3b_hybrid_k4() -> Self {
        Self {
            name: "qwen4-35b-a3b-hybrid-k4".to_string(),
            n_adapter_layers: 4,
            hidden_dim: 2048,
            adapter_q_heads: 8,
            adapter_kv_heads: 1,
            head_dim: 256,
            mlp_rank: 1536,
            tap_layers: 4,
            tap_ring_window: DSTREAMER_DEFAULT_TAP_RING_WINDOW,
            gru_hidden: 1024,
            shortlist_vocab: 8192,
            has_anchor_proj: true,
            causal_block: true,
        }
    }

    pub fn qwen4_35b_a3b_ring5_k8() -> Self {
        Self {
            name: "qwen4-35b-a3b-ring5-k8".to_string(),
            n_adapter_layers: 5,
            hidden_dim: 2048,
            adapter_q_heads: 16,
            adapter_kv_heads: 1,
            head_dim: 256,
            mlp_rank: 3072,
            tap_layers: 5,
            tap_ring_window: DSTREAMER_DEFAULT_TAP_RING_WINDOW,
            gru_hidden: 1024,
            shortlist_vocab: 24576,
            has_anchor_proj: true,
            causal_block: true,
        }
    }

    pub fn muse_glimmer_1_5() -> Self {
        Self {
            name: "muse-glimmer-1.5".to_string(),
            n_adapter_layers: 5,
            hidden_dim: 2560,
            adapter_q_heads: 12,
            adapter_kv_heads: 1,
            head_dim: 256,
            mlp_rank: 2560,
            tap_layers: 5,
            tap_ring_window: DSTREAMER_DEFAULT_TAP_RING_WINDOW,
            gru_hidden: 1024,
            shortlist_vocab: 16384,
            has_anchor_proj: true,
            causal_block: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardStrategy {
    WidthSharded,
    HeightSharded,
    ReplicatedSmall,
    DramInterleaved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SramResidencyMode {
    AllL1Resident,
    HybridL1AdapterDramHead,
    DramInterleavedSpill,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorShardPlacement {
    pub name: String,
    pub strategy: ShardStrategy,
    pub total_bytes: u64,
    pub bytes_per_core: u64,
    pub l1_offset_per_core: Option<u64>,
    pub l1_resident: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CircularTapRingLayout {
    pub window_tokens: usize,
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub total_ring_bytes: u64,
    pub bytes_per_core: u64,
    pub l1_offset_per_core: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DStreamerSramPlan {
    pub profile_name: String,
    pub board: BlackholeBoard,
    pub chip_count: usize,
    pub active_tensix_cores: usize,
    pub weight_format: DStreamerWeightFormat,
    pub head_format: DStreamerWeightFormat,
    pub l1_bytes_per_core: u64,
    pub fw_stack_reserve_per_core: u64,
    pub cb_scratch_reserve_per_core: u64,
    pub usable_l1_bytes_per_core: u64,
    pub total_l1_capacity_bytes: u64,
    pub usable_l1_total_bytes: u64,
    pub tap_ring: CircularTapRingLayout,
    pub adapter_total_bytes: u64,
    pub tap_fc_total_bytes: u64,
    pub gru_total_bytes: u64,
    pub shortlist_head_total_bytes: u64,
    pub total_model_weight_bytes: u64,
    pub l1_weights_used_per_core: u64,
    pub l1_total_used_per_core: u64,
    pub l1_free_per_core: u64,
    pub l1_utilization_pct: f64,
    pub residency_mode: SramResidencyMode,
    pub zero_dram_weight_reads: bool,
    pub placements: Vec<TensorShardPlacement>,
}

impl DStreamerSramPlan {
    pub fn summary_line(&self) -> String {
        format!(
            "{} ({}/{}) on {}x {:?} ({} cores): weights={:.1} MB, tap_ring={:.2} KB/core, L1={:.1}% ({:?}, zero_dram_reads={})",
            self.profile_name,
            self.weight_format.label(),
            self.head_format.label(),
            self.chip_count,
            self.board,
            self.active_tensix_cores,
            self.total_model_weight_bytes as f64 / (1024.0 * 1024.0),
            self.tap_ring.bytes_per_core as f64 / 1024.0,
            self.l1_utilization_pct,
            self.residency_mode,
            self.zero_dram_weight_reads,
        )
    }
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    if align == 0 {
        return v;
    }
    ((v + align - 1) / align) * align
}

pub struct DStreamerSramPlanner;

impl DStreamerSramPlanner {
    pub fn plan(
        profile: &DStreamerModelProfile,
        board: BlackholeBoard,
        chip_count: usize,
        weight_format: DStreamerWeightFormat,
        head_format: DStreamerWeightFormat,
    ) -> DStreamerSramPlan {
        let chips = chip_count.max(1);
        let spec = board.spec();
        let active_cores = spec.total_tensix_cores * chips;
        let active_cores_u64 = active_cores as u64;
        let l1_per_core = spec.sram_bytes_per_core.max(BLACKHOLE_L1_BYTES_PER_CORE);
        let fw_res = BLACKHOLE_L1_FW_STACK_RESERVE;
        let cb_res = BLACKHOLE_L1_CB_SCRATCH_RESERVE;
        let usable_per_core = l1_per_core.saturating_sub(fw_res + cb_res);
        let total_l1_cap = l1_per_core * active_cores_u64;
        let usable_l1_total = usable_per_core * active_cores_u64;

        let ring_w = profile.tap_ring_window.max(1);
        let ring_layers = profile.n_adapter_layers.max(1);
        let ring_kv_heads = profile.adapter_kv_heads.max(1);
        let ring_raw_bytes = (ring_layers as u64)
            * (ring_w as u64)
            * (ring_kv_heads as u64)
            * (profile.head_dim as u64)
            * 2u64
            * 2u64;
        let ring_per_core = align_up(
            (ring_raw_bytes + active_cores_u64 - 1) / active_cores_u64,
            BLACKHOLE_L1_ALIGN_BYTES,
        );
        let tap_ring = CircularTapRingLayout {
            window_tokens: ring_w,
            n_layers: ring_layers,
            n_kv_heads: ring_kv_heads,
            head_dim: profile.head_dim,
            total_ring_bytes: ring_raw_bytes,
            bytes_per_core: ring_per_core,
            l1_offset_per_core: fw_res + cb_res,
        };

        let h = profile.hidden_dim;
        let q_dim = profile.adapter_q_heads * profile.head_dim;
        let kv_dim = profile.adapter_kv_heads * profile.head_dim;
        let mlp = profile.mlp_rank;

        let mut raw_tensors: Vec<(String, ShardStrategy, u64, bool)> = Vec::new();
        let mut adapter_total_bytes = 0u64;

        for li in 0..profile.n_adapter_layers {
            let specs = [
                (format!("adapter.{li}.q_proj"), ShardStrategy::WidthSharded, weight_format.bytes_for_matrix(q_dim, h)),
                (format!("adapter.{li}.k_proj"), ShardStrategy::WidthSharded, weight_format.bytes_for_matrix(kv_dim, h)),
                (format!("adapter.{li}.v_proj"), ShardStrategy::WidthSharded, weight_format.bytes_for_matrix(kv_dim, h)),
                (format!("adapter.{li}.o_proj"), ShardStrategy::HeightSharded, weight_format.bytes_for_matrix(h, q_dim)),
                (format!("adapter.{li}.gate_up_proj"), ShardStrategy::WidthSharded, weight_format.bytes_for_matrix(2 * mlp, h)),
                (format!("adapter.{li}.down_proj"), ShardStrategy::HeightSharded, weight_format.bytes_for_matrix(h, mlp)),
                (format!("adapter.{li}.norms"), ShardStrategy::ReplicatedSmall, (2 * h * 2) as u64),
            ];
            for (name, strat, sz) in specs {
                adapter_total_bytes += sz;
                raw_tensors.push((name, strat, sz, false));
            }
        }

        let mut tap_fc_total_bytes = 0u64;
        if profile.tap_layers > 0 {
            let sz = weight_format.bytes_for_matrix(h, profile.tap_layers * h);
            tap_fc_total_bytes += sz;
            raw_tensors.push(("tap_fc.weight".to_string(), ShardStrategy::HeightSharded, sz, false));
        }
        if profile.has_anchor_proj {
            let sz = weight_format.bytes_for_matrix(h, h);
            tap_fc_total_bytes += sz;
            raw_tensors.push(("anchor_proj.weight".to_string(), ShardStrategy::WidthSharded, sz, false));
        }

        let mut gru_total_bytes = 0u64;
        if profile.gru_hidden > 0 {
            let gh = profile.gru_hidden;
            let gru_specs = [
                ("gru.w_ih_slot".to_string(), ShardStrategy::WidthSharded, weight_format.bytes_for_matrix(3 * gh, h)),
                ("gru.w_ih_emb".to_string(), ShardStrategy::WidthSharded, weight_format.bytes_for_matrix(3 * gh, h)),
                ("gru.w_hh".to_string(), ShardStrategy::WidthSharded, weight_format.bytes_for_matrix(3 * gh, gh)),
                ("gru.to_logit".to_string(), ShardStrategy::HeightSharded, weight_format.bytes_for_matrix(h, gh)),
                ("gru.biases".to_string(), ShardStrategy::ReplicatedSmall, (6 * gh * 2) as u64),
            ];
            for (name, strat, sz) in gru_specs {
                gru_total_bytes += sz;
                raw_tensors.push((name, strat, sz, false));
            }
        }

        let shortlist_head_total_bytes = if profile.shortlist_vocab > 0 {
            let sz = head_format.bytes_for_matrix(profile.shortlist_vocab, h);
            raw_tensors.push(("shortlist_lm_head.weight".to_string(), ShardStrategy::WidthSharded, sz, true));
            sz
        } else {
            0
        };

        let total_model_weight_bytes =
            adapter_total_bytes + tap_fc_total_bytes + gru_total_bytes + shortlist_head_total_bytes;

        let calc_per_core = |strat: ShardStrategy, total: u64| -> u64 {
            match strat {
                ShardStrategy::ReplicatedSmall => align_up(total, BLACKHOLE_L1_ALIGN_BYTES),
                ShardStrategy::WidthSharded | ShardStrategy::HeightSharded => {
                    align_up((total + active_cores_u64 - 1) / active_cores_u64, BLACKHOLE_L1_ALIGN_BYTES)
                }
                ShardStrategy::DramInterleaved => 0,
            }
        };

        let budget_for_weights_per_core = usable_per_core.saturating_sub(ring_per_core);
        let core_only_per_core: u64 = raw_tensors
            .iter()
            .filter(|t| !t.3)
            .map(|t| calc_per_core(t.1, t.2))
            .sum();
        let head_per_core: u64 = raw_tensors
            .iter()
            .filter(|t| t.3)
            .map(|t| calc_per_core(t.1, t.2))
            .sum();

        let residency_mode = if core_only_per_core + head_per_core <= budget_for_weights_per_core {
            SramResidencyMode::AllL1Resident
        } else if core_only_per_core <= budget_for_weights_per_core {
            SramResidencyMode::HybridL1AdapterDramHead
        } else {
            SramResidencyMode::DramInterleavedSpill
        };

        let mut cursor = tap_ring.l1_offset_per_core + ring_per_core;
        let mut placements = Vec::with_capacity(raw_tensors.len());
        let mut l1_weights_used_per_core = 0u64;

        for (name, strat, sz, is_head) in raw_tensors {
            let place_in_l1 = match residency_mode {
                SramResidencyMode::AllL1Resident => true,
                SramResidencyMode::HybridL1AdapterDramHead => !is_head,
                SramResidencyMode::DramInterleavedSpill => false,
            };
            if place_in_l1 {
                let per_core = calc_per_core(strat, sz);
                placements.push(TensorShardPlacement {
                    name,
                    strategy: strat,
                    total_bytes: sz,
                    bytes_per_core: per_core,
                    l1_offset_per_core: Some(cursor),
                    l1_resident: true,
                });
                cursor += per_core;
                l1_weights_used_per_core += per_core;
            } else {
                placements.push(TensorShardPlacement {
                    name,
                    strategy: ShardStrategy::DramInterleaved,
                    total_bytes: sz,
                    bytes_per_core: 0,
                    l1_offset_per_core: None,
                    l1_resident: false,
                });
            }
        }

        let l1_total_used_per_core = fw_res + cb_res + ring_per_core + l1_weights_used_per_core;
        let l1_free_per_core = l1_per_core.saturating_sub(l1_total_used_per_core);
        let l1_utilization_pct = (l1_total_used_per_core as f64 / l1_per_core as f64) * 100.0;
        let zero_dram_weight_reads = residency_mode == SramResidencyMode::AllL1Resident;

        DStreamerSramPlan {
            profile_name: profile.name.clone(),
            board,
            chip_count: chips,
            active_tensix_cores: active_cores,
            weight_format,
            head_format,
            l1_bytes_per_core: l1_per_core,
            fw_stack_reserve_per_core: fw_res,
            cb_scratch_reserve_per_core: cb_res,
            usable_l1_bytes_per_core: usable_per_core,
            total_l1_capacity_bytes: total_l1_cap,
            usable_l1_total_bytes: usable_l1_total,
            tap_ring,
            adapter_total_bytes,
            tap_fc_total_bytes,
            gru_total_bytes,
            shortlist_head_total_bytes,
            total_model_weight_bytes,
            l1_weights_used_per_core,
            l1_total_used_per_core,
            l1_free_per_core,
            l1_utilization_pct,
            residency_mode,
            zero_dram_weight_reads,
            placements,
        }
    }
}

pub struct CircularTapRing {
    pub window: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub k_buf: Vec<u16>,
    pub v_buf: Vec<u16>,
    pub write_cursor: usize,
    pub valid_len: usize,
}

impl CircularTapRing {
    pub fn new(window: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        assert!(window > 0 && window.is_power_of_two(), "circular tap ring window must be power of two");
        let total = n_kv_heads * window * head_dim;
        Self {
            window,
            n_kv_heads,
            head_dim,
            k_buf: vec![0u16; total],
            v_buf: vec![0u16; total],
            write_cursor: 0,
            valid_len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.write_cursor = 0;
        self.valid_len = 0;
    }

    #[inline]
    pub fn ring_head(&self) -> usize {
        if self.valid_len < self.window {
            0
        } else {
            self.write_cursor
        }
    }

    pub fn push_token_f16(&mut self, k_tok_f16: &[u16], v_tok_f16: &[u16]) {
        assert_eq!(k_tok_f16.len(), self.n_kv_heads * self.head_dim);
        assert_eq!(v_tok_f16.len(), self.n_kv_heads * self.head_dim);
        let slot = self.write_cursor;
        for kh in 0..self.n_kv_heads {
            let dst_off = (kh * self.window + slot) * self.head_dim;
            let src_off = kh * self.head_dim;
            self.k_buf[dst_off..dst_off + self.head_dim]
                .copy_from_slice(&k_tok_f16[src_off..src_off + self.head_dim]);
            self.v_buf[dst_off..dst_off + self.head_dim]
                .copy_from_slice(&v_tok_f16[src_off..src_off + self.head_dim]);
        }
        self.write_cursor = (self.write_cursor + 1) & (self.window - 1);
        if self.valid_len < self.window {
            self.valid_len += 1;
        }
    }

    pub fn read_logical_slot(&self, kh: usize, logical_idx: usize) -> (&[u16], &[u16]) {
        let phys = (self.ring_head() + logical_idx) & (self.window - 1);
        let off = (kh * self.window + phys) * self.head_dim;
        (
            &self.k_buf[off..off + self.head_dim],
            &self.v_buf[off..off + self.head_dim],
        )
    }

    pub fn bytes_used(&self) -> usize {
        (self.k_buf.len() + self.v_buf.len()) * std::mem::size_of::<u16>()
    }
}
