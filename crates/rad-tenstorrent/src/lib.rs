pub mod device;
pub mod dstreamer_sram;
pub mod modalities;
pub mod muse_engine;
pub mod ops;
pub mod qwen4_engine;
pub mod tile;
pub mod tp2;

pub use device::{
    discover_devices, has_tt_metal_runtime, summarize_cluster, BlackholeBoard, BlackholeSpec,
    TenstorrentClusterSummary, TenstorrentDeviceInfo, BLACKHOLE_L1_BYTES_PER_CORE,
};
pub use dstreamer_sram::{
    CircularTapRing, CircularTapRingLayout, DStreamerModelProfile, DStreamerSramPlan,
    DStreamerSramPlanner, DStreamerWeightFormat, ShardStrategy, SramResidencyMode,
    TensorShardPlacement, BLACKHOLE_L1_CB_SCRATCH_RESERVE, BLACKHOLE_L1_FW_STACK_RESERVE,
    DSTREAMER_DEFAULT_TAP_RING_WINDOW,
};
pub use modalities::{
    apply_3d_rope_inplace, DecisionPoolMode, DitNormKind, ModalityKind, ModalityModelProfile,
    ModalitySramPlan, ModalitySramPlanner,
};
pub use muse_engine::{MuseDenseSlot, MuseVecSlot, TtMuseEngine};
pub use ops::{
    resident, BlackholeEngine, DualBlackholeMesh, L1WeightFormat, MoeWeightFormat, P300x2DualMesh,
    TQ3_CENTROIDS, TQ4_CENTROIDS,
};
pub use qwen4_engine::{BhDenseSlot, BhVecSlot, TtQwen4Engine};
pub use tile::{
    bf16_to_f32, decode_bfp4_tiles, decode_bfp8_tiles, encode_bfp4_tiles, encode_bfp8_tiles,
    encode_janght_rows, encode_q4_0_rows, f16_to_f32, f32_to_bf16, f32_to_f16, fwht_pow2_inplace,
    tilize_f32, untilize_f32, BFP4_TILE_BYTES, BFP8_TILE_BYTES, Q4_0_BLOCK_BYTES,
    Q4_0_BLOCK_ELEMS, Q8_0_BLOCK_BYTES, TILE_DIM, TILE_ELEMS,
};
pub use tp2::{
    probe_tp2_topology, Tp2Collectives, Tp2DraftSyncResult, Tp2LinkKind, Tp2Topology,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn board_specs_p150a_and_p300x2() {
        let p150a = BlackholeBoard::P150a.spec();
        assert_eq!(p150a.asic_count, 1);
        assert_eq!(p150a.total_tensix_cores, 140);
        assert_eq!(p150a.grid_x, 14);
        assert_eq!(p150a.grid_y, 10);
        assert_eq!(p150a.sram_bytes_per_core, 1_572_864);
        assert_eq!(p150a.sram_bytes, 210 * 1024 * 1024);
        assert_eq!(p150a.total_gddr6_bytes, 32 * 1024 * 1024 * 1024);

        let p300x2 = BlackholeBoard::P300x2.spec();
        assert_eq!(p300x2.asic_count, 2);
        assert_eq!(p300x2.total_tensix_cores, 240);
        assert_eq!(p300x2.sram_bytes, 360 * 1024 * 1024);
        assert_eq!(p300x2.total_gddr6_bytes, 64 * 1024 * 1024 * 1024);
        assert_eq!(BlackholeBoard::from_card_type("bh-p300x2"), BlackholeBoard::P300x2);
        assert_eq!(BlackholeBoard::from_card_type("p150a"), BlackholeBoard::P150a);
    }

    #[test]
    fn dual_p150a_64gb_cluster_summary() {
        let spec = BlackholeBoard::P150a.spec();
        let devs = vec![
            TenstorrentDeviceInfo {
                index: 0,
                dev_path: "/dev/tenstorrent/0".to_string(),
                pci_bdf: "0000:01:00.0".to_string(),
                board: BlackholeBoard::P150a,
                dram_used_bytes: 0,
                dram_total_bytes: spec.total_gddr6_bytes,
                l1_used_bytes: 0,
                fw_version: Some("19.18.0.0".to_string()),
                is_idle: false,
                spec: spec.clone(),
                aiclk_mhz: Some(1350),
                asic_temp_c: Some(48.0),
                power_w: Some(85.0),
                metalium_available: true,
            },
            TenstorrentDeviceInfo {
                index: 1,
                dev_path: "/dev/tenstorrent/1".to_string(),
                pci_bdf: "0000:02:00.0".to_string(),
                board: BlackholeBoard::P150a,
                dram_used_bytes: 0,
                dram_total_bytes: spec.total_gddr6_bytes,
                l1_used_bytes: 0,
                fw_version: Some("19.18.0.0".to_string()),
                is_idle: false,
                spec,
                aiclk_mhz: Some(1350),
                asic_temp_c: Some(49.0),
                power_w: Some(88.0),
                metalium_available: true,
            },
        ];
        let sum = summarize_cluster(&devs);
        assert_eq!(sum.card_count, 2);
        assert_eq!(sum.total_asics, 2);
        assert_eq!(sum.total_tensix_cores, 280);
        assert_eq!(sum.total_sram_bytes, 420 * 1024 * 1024);
        assert_eq!(sum.total_gddr6_bytes, 64 * 1024 * 1024 * 1024);
        assert!((sum.combined_bandwidth_gbs - 1024.0).abs() < 1e-6);
        assert!(sum.tp2_ready);
        assert!(sum.topology_label.contains("2x Tenstorrent Blackhole p150"));
        assert!(sum.topology_label.contains("420 MB L1 SRAM"));
    }

    #[test]
    fn four_face_tilize_untilize_exact_roundtrip() {
        let rows = 45;
        let cols = 70;
        let src: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.125 - 10.0).collect();
        let tiled = tilize_f32(&src, rows, cols);
        assert_eq!(tiled.len(), 2 * 3 * TILE_ELEMS);
        let back = untilize_f32(&tiled, rows, cols);
        assert_eq!(src, back);
    }

    #[test]
    fn bfp8_and_bfp4_quantization_accuracy() {
        let rows = 32;
        let cols = 64;
        let src: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.037).sin() * 1.5).collect();
        let enc8 = encode_bfp8_tiles(&src, rows, cols);
        assert_eq!(enc8.len(), 2 * BFP8_TILE_BYTES);
        let dec8 = decode_bfp8_tiles(&enc8, rows, cols);
        let max_err8 = src
            .iter()
            .zip(dec8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err8 < 0.03, "bfp8 max_err={max_err8}");

        let enc4 = encode_bfp4_tiles(&src, rows, cols);
        assert_eq!(enc4.len(), 2 * BFP4_TILE_BYTES);
        let dec4 = decode_bfp4_tiles(&enc4, rows, cols);
        let max_err4 = src
            .iter()
            .zip(dec4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err4 < 0.35, "bfp4 max_err={max_err4}");
    }

    #[test]
    fn p150a_bfp8_bfp4_matmul_and_dual_p150a_tp2_parity() {
        let m = 8;
        let k = 64;
        let n = 48;
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.11).cos() * 0.5).collect();
        let w: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.07).sin() * 0.5).collect();
        let mut ref_c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[i * k + p] * w[p * n + j];
                }
                ref_c[i * n + j] = acc;
            }
        }
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let w_bfp8 = encode_bfp8_tiles(&w, k, n);
        let got = eng.matmul_bfp8_tiled(&a, &w_bfp8, m, k, n, false);
        let max_err = ref_c.iter().zip(got.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 0.06, "p150a bfp8 gemm max_err={max_err}");

        let got_l1 = eng.l1_sharded_matmul(&a, &w_bfp8, m, k, n, false, L1WeightFormat::Bfp8);
        let max_err_l1 = ref_c.iter().zip(got_l1.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_err_l1 < 0.06, "p150a l1 sharded bfp8 gemm max_err={max_err_l1}");

        let w_bfp4 = encode_bfp4_tiles(&w, k, n);
        let got4 = eng.matmul_bfp4_tiled(&a, &w_bfp4, m, k, n, false);
        let max_err4 = ref_c.iter().zip(got4.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_err4 < 0.45, "p150a bfp4 gemm max_err={max_err4}");

        let mesh = DualBlackholeMesh::p150a_pair();
        assert_eq!(mesh.combined_gddr6_bytes(), 64 * 1024 * 1024 * 1024);
        assert_eq!(mesh.combined_tensix_cores(), 280);
        assert_eq!(mesh.combined_sram_bytes(), 420 * 1024 * 1024);
        let (w0, w1) = DualBlackholeMesh::shard_weight_rows_bfp8(&w, k, n);
        let got_tp2 = mesh.tp2_row_parallel_linear(&a, &w0, &w1, m, k, n);
        let tp2_err = ref_c.iter().zip(got_tp2.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(tp2_err < 0.06, "2x p150a tp2 row-parallel max_err={tp2_err}");

        let (wc0, wc1) = DualBlackholeMesh::shard_weight_columns_bfp8(&w, k, n);
        let (yc0, yc1) = mesh.tp2_column_parallel_linear(&a, &wc0, &wc1, m, k, n);
        let n_half = n / 2;
        let mut col_err = 0.0f32;
        for r in 0..m {
            for j in 0..n_half {
                col_err = col_err.max((ref_c[r * n + j] - yc0[r * n_half + j]).abs());
                col_err = col_err.max((ref_c[r * n + n_half + j] - yc1[r * n_half + j]).abs());
            }
        }
        assert!(col_err < 0.06, "2x p150a tp2 col-parallel max_err={col_err}");
    }

    #[test]
    fn dual_p150a_tp2_swiglu_mlp_end_to_end_parity() {
        let m = 4;
        let d_model = 32;
        let d_ff = 64;
        let x: Vec<f32> = (0..m * d_model).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
        let w_gate: Vec<f32> = (0..d_model * d_ff).map(|i| ((i as f32) * 0.05).cos() * 0.3).collect();
        let w_up: Vec<f32> = (0..d_model * d_ff).map(|i| ((i as f32) * 0.09).sin() * 0.3).collect();
        let w_down: Vec<f32> = (0..d_ff * d_model).map(|i| ((i as f32) * 0.07).cos() * 0.3).collect();

        let mut ref_g = vec![0.0f32; m * d_ff];
        let mut ref_u = vec![0.0f32; m * d_ff];
        for i in 0..m {
            for j in 0..d_ff {
                let mut sg = 0.0f32;
                let mut su = 0.0f32;
                for p in 0..d_model {
                    sg += x[i * d_model + p] * w_gate[p * d_ff + j];
                    su += x[i * d_model + p] * w_up[p * d_ff + j];
                }
                ref_g[i * d_ff + j] = sg;
                ref_u[i * d_ff + j] = su;
            }
        }
        let ref_act: Vec<f32> = ref_g.iter().zip(ref_u.iter()).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
        let mut ref_out = vec![0.0f32; m * d_model];
        for i in 0..m {
            for j in 0..d_model {
                let mut acc = 0.0f32;
                for p in 0..d_ff {
                    acc += ref_act[i * d_ff + p] * w_down[p * d_model + j];
                }
                ref_out[i * d_model + j] = acc;
            }
        }

        let mesh = DualBlackholeMesh::p150a_pair();
        let (wg0, wg1) = DualBlackholeMesh::shard_weight_columns_bfp8(&w_gate, d_model, d_ff);
        let (wu0, wu1) = DualBlackholeMesh::shard_weight_columns_bfp8(&w_up, d_model, d_ff);
        let (wd0, wd1) = DualBlackholeMesh::shard_weight_rows_bfp8(&w_down, d_ff, d_model);
        let got = mesh.tp2_swiglu_mlp(&x, &wg0, &wg1, &wu0, &wu1, &wd0, &wd1, m, d_model, d_ff);
        let max_err = ref_out.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 0.05, "2x p150a tp2 swiglu mlp max_err={max_err}");
    }

    #[test]
    fn rmsnorm_rope_sdpa_and_exl3_fwht16() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let mut x = vec![1.0f32, 2.0, -1.0, 0.5, 0.25, -0.75, 1.5, -2.0];
        let w = vec![1.0f32; 8];
        let cos = vec![1.0f32; 2];
        let sin = vec![0.0f32; 2];
        eng.rmsnorm_rope_tiled(&mut x, &w, Some(&cos), Some(&sin), 1, 8, 4, 1e-6);
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / 8.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4, "rms={rms}");

        let q = vec![0.5f32; 4 * 8];
        let k = vec![0.5f32; 4 * 8];
        let v: Vec<f32> = (0..4 * 8).map(|i| (i / 8) as f32).collect();
        let attn = eng.sdpa_tiled(&q, &k, &v, 4, 4, 8, true);
        assert!((attn[0] - 0.0).abs() < 1e-4);
        assert!((attn[3 * 8] - 1.5).abs() < 1e-4);

        let mut blk = [0.0f32; 16];
        blk[0] = 4.0;
        BlackholeEngine::fwht16_inplace(&mut blk);
        BlackholeEngine::fwht16_inplace(&mut blk);
        assert!((blk[0] - 4.0).abs() < 1e-5);
        assert!(blk[1..].iter().all(|v| v.abs() < 1e-5));

        let states: Vec<u16> = (0..32).map(|i| (i * 137) as u16).collect();
        let deq = eng.exl3_dequant_fwht16(&states, &[0.5, 0.5]);
        assert_eq!(deq.len(), 32);
        assert!(deq.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn p150a_and_dual_p150a_dstreamer_sram_residency_planner() {
        let p_qwen3 = DStreamerModelProfile::qwen3_4b_k4();
        let plan_q3_1x = DStreamerSramPlanner::plan(
            &p_qwen3,
            BlackholeBoard::P150a,
            1,
            DStreamerWeightFormat::Q4_0,
            DStreamerWeightFormat::Q4_0,
        );
        assert_eq!(plan_q3_1x.active_tensix_cores, 140);
        assert_eq!(plan_q3_1x.total_l1_capacity_bytes, 210 * 1024 * 1024);
        assert_eq!(plan_q3_1x.residency_mode, SramResidencyMode::AllL1Resident);
        assert!(plan_q3_1x.zero_dram_weight_reads);
        assert!(plan_q3_1x.l1_total_used_per_core <= plan_q3_1x.l1_bytes_per_core);

        let p_hybrid = DStreamerModelProfile::qwen4_35b_a3b_hybrid_k4();
        let plan_hyb_1x = DStreamerSramPlanner::plan(
            &p_hybrid,
            BlackholeBoard::P150a,
            1,
            DStreamerWeightFormat::Q4_0,
            DStreamerWeightFormat::Q4_0,
        );
        assert_eq!(plan_hyb_1x.residency_mode, SramResidencyMode::AllL1Resident);
        assert!(plan_hyb_1x.zero_dram_weight_reads);
        assert!(plan_hyb_1x.tap_ring.bytes_per_core <= 16_384);

        let p_ring5 = DStreamerModelProfile::qwen4_35b_a3b_ring5_k8();
        let plan_r5_q4_1x = DStreamerSramPlanner::plan(
            &p_ring5,
            BlackholeBoard::P150a,
            1,
            DStreamerWeightFormat::Q4_0,
            DStreamerWeightFormat::Q4_0,
        );
        assert_eq!(plan_r5_q4_1x.residency_mode, SramResidencyMode::AllL1Resident);
        assert!(plan_r5_q4_1x.zero_dram_weight_reads);
        assert_eq!(plan_r5_q4_1x.tap_ring.total_ring_bytes, 1_310_720);
        assert!(plan_r5_q4_1x.tap_ring.bytes_per_core <= 9_472);
        assert!(plan_r5_q4_1x.l1_utilization_pct < 100.0);

        let plan_r5_q8_1x = DStreamerSramPlanner::plan(
            &p_ring5,
            BlackholeBoard::P150a,
            1,
            DStreamerWeightFormat::Q8_0,
            DStreamerWeightFormat::Q8_0,
        );
        assert_ne!(plan_r5_q8_1x.residency_mode, SramResidencyMode::AllL1Resident);
        assert!(!plan_r5_q8_1x.zero_dram_weight_reads);

        let plan_r5_q8_2x = DStreamerSramPlanner::plan(
            &p_ring5,
            BlackholeBoard::P150a,
            2,
            DStreamerWeightFormat::Q8_0,
            DStreamerWeightFormat::Q8_0,
        );
        assert_eq!(plan_r5_q8_2x.active_tensix_cores, 280);
        assert_eq!(plan_r5_q8_2x.total_l1_capacity_bytes, 420 * 1024 * 1024);
        assert_eq!(plan_r5_q8_2x.residency_mode, SramResidencyMode::AllL1Resident);
        assert!(plan_r5_q8_2x.zero_dram_weight_reads);

        let p_glimmer = DStreamerModelProfile::muse_glimmer_1_5();
        let plan_glimmer_q4_1x = DStreamerSramPlanner::plan(
            &p_glimmer,
            BlackholeBoard::P150a,
            1,
            DStreamerWeightFormat::Bfp4,
            DStreamerWeightFormat::Bfp4,
        );
        assert_eq!(plan_glimmer_q4_1x.residency_mode, SramResidencyMode::AllL1Resident);
        let plan_glimmer_q8_2x = DStreamerSramPlanner::plan(
            &p_glimmer,
            BlackholeBoard::P150a,
            2,
            DStreamerWeightFormat::Bfp8,
            DStreamerWeightFormat::Bfp8,
        );
        assert_eq!(plan_glimmer_q8_2x.residency_mode, SramResidencyMode::AllL1Resident);
        assert!(plan_glimmer_q8_2x.zero_dram_weight_reads);

        let mut huge = p_glimmer.clone();
        huge.n_adapter_layers = 24;
        huge.mlp_rank = 16384;
        let plan_spill = DStreamerSramPlanner::plan(
            &huge,
            BlackholeBoard::P150a,
            1,
            DStreamerWeightFormat::Bf16,
            DStreamerWeightFormat::Bf16,
        );
        for plan in [&plan_q3_1x, &plan_hyb_1x, &plan_r5_q4_1x, &plan_r5_q8_1x, &plan_r5_q8_2x, &plan_glimmer_q4_1x, &plan_glimmer_q8_2x] {
            println!("{}", plan.summary_line());
        }
        assert_eq!(plan_spill.residency_mode, SramResidencyMode::DramInterleavedSpill);
        assert!(plan_spill.placements.iter().all(|p| !p.l1_resident));
    }

    #[test]
    fn dstreamer_attn_bidirectional_and_causal_d128_d256_and_circular_ring() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        for &dh in &[128usize, 256usize] {
            let n_head = 4usize;
            let n_head_kv = 2usize;
            let blk_len = 5usize;
            let kv_len = 12usize;
            let max_ctx = 32usize;
            let q: Vec<f32> = (0..blk_len * n_head * dh).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
            let k_blk: Vec<f32> = (0..blk_len * n_head_kv * dh).map(|i| ((i as f32) * 0.023).cos() * 0.4).collect();
            let v_blk: Vec<f32> = (0..blk_len * n_head_kv * dh).map(|i| ((i as f32) * 0.019).sin() * 0.6).collect();
            let mut k_cache = vec![0u16; n_head_kv * max_ctx * dh];
            let mut v_cache = vec![0u16; n_head_kv * max_ctx * dh];
            for kh in 0..n_head_kv {
                for pos in 0..kv_len {
                    for d in 0..dh {
                        let idx = (kh * max_ctx + pos) * dh + d;
                        k_cache[idx] = f32_to_f16(((idx as f32) * 0.013).sin() * 0.35);
                        v_cache[idx] = f32_to_f16(((idx as f32) * 0.017).cos() * 0.5);
                    }
                }
            }

            let out_bi = eng.dstreamer_attn_f16(
                &q, &k_blk, &v_blk, Some(&k_cache), Some(&v_cache),
                kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, 0, 0, 0,
            );
            let out_ca = eng.dstreamer_attn_f16(
                &q, &k_blk, &v_blk, Some(&k_cache), Some(&v_cache),
                kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, -1, 0, 0,
            );
            assert_eq!(out_bi.len(), blk_len * n_head * dh);
            assert_eq!(out_ca.len(), blk_len * n_head * dh);
            let last_off = (blk_len - 1) * n_head * dh;
            let last_diff = out_bi[last_off..]
                .iter()
                .zip(out_ca[last_off..].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(last_diff < 1e-6, "dh={dh} last token causal vs bidir diff={last_diff}");
            let first_diff = out_bi[..n_head * dh]
                .iter()
                .zip(out_ca[..n_head * dh].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(first_diff > 1e-4, "dh={dh} causal mask must differ at token 0");
        }

        let mut ring = CircularTapRing::new(256, 2, 128);
        let total_push = 300usize;
        let mut all_k = Vec::with_capacity(total_push);
        let mut all_v = Vec::with_capacity(total_push);
        for t in 0..total_push {
            let kt: Vec<u16> = (0..2 * 128).map(|i| f32_to_f16((((t * 257 + i) as f32) * 0.011).sin() * 0.4)).collect();
            let vt: Vec<u16> = (0..2 * 128).map(|i| f32_to_f16((((t * 131 + i) as f32) * 0.017).cos() * 0.5)).collect();
            ring.push_token_f16(&kt, &vt);
            all_k.push(kt);
            all_v.push(vt);
        }
        assert_eq!(ring.valid_len, 256);
        assert_eq!(ring.ring_head(), 300 % 256);

        let mut linear_k = vec![0u16; 2 * 256 * 128];
        let mut linear_v = vec![0u16; 2 * 256 * 128];
        for pos in 0..256 {
            let src_t = total_push - 256 + pos;
            for kh in 0..2 {
                let dst = (kh * 256 + pos) * 128;
                linear_k[dst..dst + 128].copy_from_slice(&all_k[src_t][kh * 128..(kh + 1) * 128]);
                linear_v[dst..dst + 128].copy_from_slice(&all_v[src_t][kh * 128..(kh + 1) * 128]);
            }
        }
        let q: Vec<f32> = (0..3 * 4 * 128).map(|i| ((i as f32) * 0.029).cos() * 0.3).collect();
        let kb: Vec<f32> = (0..3 * 2 * 128).map(|i| ((i as f32) * 0.021).sin() * 0.3).collect();
        let vb: Vec<f32> = (0..3 * 2 * 128).map(|i| ((i as f32) * 0.015).cos() * 0.5).collect();
        let o_ring = eng.dstreamer_attn_ring(&q, &kb, &vb, &ring, 3, 4, -257);
        let o_lin = eng.dstreamer_attn_f16(&q, &kb, &vb, Some(&linear_k), Some(&linear_v), 256, 3, 4, 2, 128, 256, -257, 0, 0);
        let max_ring_diff = o_ring.iter().zip(o_lin.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_ring_diff < 1e-6, "circular tap ring wrap mismatch={max_ring_diff}");
    }

    #[test]
    fn dstreamer_gru_swiglu_shortlist_and_eviction_parity() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let batch = 2usize;
        let gh = 16usize;
        let ih_slot: Vec<f32> = (0..batch * 3 * gh).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
        let ih_emb: Vec<f32> = (0..batch * 3 * gh).map(|i| ((i as f32) * 0.23).cos() * 0.4).collect();
        let hh: Vec<f32> = (0..batch * 3 * gh).map(|i| ((i as f32) * 0.11).sin() * 0.3).collect();
        let b_ih: Vec<f32> = (0..3 * gh).map(|i| (i as f32) * 0.01 - 0.2).collect();
        let b_hh: Vec<f32> = (0..3 * gh).map(|i| (i as f32) * -0.01 + 0.1).collect();
        let g_in: Vec<f32> = (0..batch * gh).map(|i| ((i as f32) * 0.07).cos() * 0.6).collect();

        let g_out = eng.dstreamer_gru_step_split(
            &ih_slot, &ih_emb, Some(&hh), Some(&b_ih), Some(&b_hh), Some(&g_in), batch, gh,
        );
        for t in 0..batch {
            for j in 0..gh {
                let ir = ih_slot[t * 3 * gh + j] + ih_emb[t * 3 * gh + j] + b_ih[j];
                let iz = ih_slot[t * 3 * gh + gh + j] + ih_emb[t * 3 * gh + gh + j] + b_ih[gh + j];
                let in_v = ih_slot[t * 3 * gh + 2 * gh + j] + ih_emb[t * 3 * gh + 2 * gh + j] + b_ih[2 * gh + j];
                let hr = b_hh[j] + hh[t * 3 * gh + j];
                let hz = b_hh[gh + j] + hh[t * 3 * gh + gh + j];
                let hn = b_hh[2 * gh + j] + hh[t * 3 * gh + 2 * gh + j];
                let r = 1.0 / (1.0 + (-(ir + hr)).exp());
                let z = 1.0 / (1.0 + (-(iz + hz)).exp());
                let n = (in_v + r * hn).tanh();
                let exp_g = (1.0 - z) * n + z * g_in[t * gh + j];
                assert!((g_out[t * gh + j] - exp_g).abs() < 1e-6);
            }
        }

        let gu: Vec<f32> = (0..2 * 16).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let sw = eng.dstreamer_swiglu_split(&gu, 2, 8);
        assert_eq!(sw.len(), 16);
        for j in 0..8 {
            let g = gu[j];
            let u = gu[8 + j];
            assert!((sw[j] - (g / (1.0 + (-g).exp())) * u).abs() < 1e-6);
        }

        let k_dim = 64usize;
        let vocab = 16usize;
        let mut w_f32 = vec![0.0f32; vocab * k_dim];
        for v in 0..vocab {
            for d in 0..k_dim {
                w_f32[v * k_dim + d] = if v == 7 { 0.5 } else if v == 3 { 0.3 } else { -0.1 };
            }
        }
        let w_q4 = encode_q4_0_rows(&w_f32, vocab, k_dim);
        let x = vec![0.25f32; k_dim];
        let cands = vec![0, 3, 5, 7, 11];
        let (ids, vals) = eng.dstreamer_shortlist_lm_head(Some(&w_q4), None, &x, &cands, 1, cands.len(), k_dim, 20.0);
        assert_eq!(ids[0], 7);
        assert_eq!(ids[1], 3);
        assert!(vals[0] > vals[1] && vals[0] <= 20.0);

        let ev = eng.dstreamer_eviction_score(&[0.6, 0.4, 0.1], &[0.2, 0.0, 2.0], 4.5);
        assert!((ev[0] - (0.6 * 4.5 / 1.2)).abs() < 1e-6);
        assert!((ev[1] - (0.4 * 4.5 / 1.0)).abs() < 1e-6);
        assert!(ev[0] > ev[1] && ev[1] > ev[2]);
    }

    #[test]
    fn qwen4_gdn_conv_silu_and_recur_norm_gate_parity() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let n_k_heads = 2usize;
        let n_v_heads = 4usize;
        let head_dim = 16usize;
        let d_conv = 4usize;
        let batch = 3usize;
        let conv_dim = n_k_heads * head_dim * 2 + n_v_heads * head_dim;
        let qkv: Vec<f32> = (0..batch * conv_dim).map(|i| ((i as f32) * 0.07).sin() * 0.4).collect();
        let conv_w: Vec<f32> = (0..conv_dim * d_conv).map(|i| ((i as f32) * 0.13).cos() * 0.25).collect();
        let mut conv_state = vec![0.0f32; conv_dim * (d_conv - 1)];

        let qkv_conv = eng.gdn_conv_silu(&qkv, &conv_w, &mut conv_state, conv_dim, d_conv, batch);
        assert_eq!(qkv_conv.len(), batch * conv_dim);
        let mut ref_state = vec![0.0f32; conv_dim * (d_conv - 1)];
        for t in 0..batch {
            for c in 0..conv_dim {
                let mut acc = 0.0f32;
                for k in 0..(d_conv - 1) {
                    acc += ref_state[c * (d_conv - 1) + k] * conv_w[c * d_conv + k];
                }
                acc += qkv[t * conv_dim + c] * conv_w[c * d_conv + (d_conv - 1)];
                for k in 0..(d_conv - 2) {
                    ref_state[c * (d_conv - 1) + k] = ref_state[c * (d_conv - 1) + k + 1];
                }
                ref_state[c * (d_conv - 1) + (d_conv - 2)] = qkv[t * conv_dim + c];
                let exp_v = acc / (1.0 + (-acc).exp());
                assert!((qkv_conv[t * conv_dim + c] - exp_v).abs() < 1e-5);
            }
        }

        let v_dim = n_v_heads * head_dim;
        let z: Vec<f32> = (0..batch * v_dim).map(|i| ((i as f32) * 0.09).cos() * 0.5).collect();
        let alpha = vec![0.1f32; batch * n_v_heads];
        let beta = vec![0.25f32; batch * n_v_heads];
        let ssm_a = vec![-0.5f32; n_v_heads];
        let ssm_dt = vec![0.2f32; n_v_heads];
        let ssm_norm = vec![1.0f32; head_dim];
        let mut ssm_state = vec![0.0f32; n_v_heads * head_dim * head_dim];

        let out = eng.gdn_recur_norm_gate(
            &qkv_conv, &z, &alpha, &beta, &ssm_a, &ssm_dt, &ssm_norm, &mut ssm_state,
            n_k_heads, n_v_heads, head_dim, batch, 1e-6,
        );
        assert_eq!(out.len(), batch * v_dim);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(ssm_state.iter().any(|&v| v.abs() > 1e-5));
    }

    #[test]
    fn moe_route_topk_and_q4_bfp4_janght_ffn_parity() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let n_exp = 4usize;
        let topk = 2usize;
        let batch = 2usize;
        let logits = vec![0.1, 2.0, -0.5, 1.2, 1.8, -0.2, 0.9, 0.4];
        let (itop, wtop) = eng.moe_route_topk(&logits, None, n_exp, topk, batch, 0, true, 1.0);
        assert_eq!(&itop[0..2], &[1, 3]);
        assert_eq!(&itop[2..4], &[0, 2]);
        assert!((wtop[0] + wtop[1] - 1.0).abs() < 1e-5);
        assert!((wtop[2] + wtop[3] - 1.0).abs() < 1e-5);

        let d_model = 32usize;
        let d_ff = 64usize;
        let x: Vec<f32> = (0..batch * d_model).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
        let wg_f32: Vec<f32> = (0..n_exp * d_ff * d_model).map(|i| ((i as f32) * 1.37).cos() * 0.25).collect();
        let wu_f32: Vec<f32> = (0..n_exp * d_ff * d_model).map(|i| ((i as f32) * 1.73).sin() * 0.25).collect();
        let wd_f32: Vec<f32> = (0..n_exp * d_model * d_ff).map(|i| ((i as f32) * 2.11).cos() * 0.25).collect();

        let mut ref_out = vec![0.0f32; batch * d_model];
        for t in 0..batch {
            for k in 0..topk {
                let ex = itop[t * topk + k] as usize;
                let wt = wtop[t * topk + k];
                let mut act = vec![0.0f32; d_ff];
                for j in 0..d_ff {
                    let mut gv = 0.0f32;
                    let mut uv = 0.0f32;
                    for p in 0..d_model {
                        let xv = x[t * d_model + p];
                        gv += wg_f32[(ex * d_ff + j) * d_model + p] * xv;
                        uv += wu_f32[(ex * d_ff + j) * d_model + p] * xv;
                    }
                    act[j] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                for j in 0..d_model {
                    let mut dv = 0.0f32;
                    for p in 0..d_ff {
                        dv += wd_f32[(ex * d_model + j) * d_ff + p] * act[p];
                    }
                    ref_out[t * d_model + j] += wt * dv;
                }
            }
        }

        let wg_q4 = encode_q4_0_rows(&wg_f32, n_exp * d_ff, d_model);
        let wu_q4 = encode_q4_0_rows(&wu_f32, n_exp * d_ff, d_model);
        let wd_q4 = encode_q4_0_rows(&wd_f32, n_exp * d_model, d_ff);
        let out_q4 = eng.moe_q4_ffn(&x, &wg_q4, &wu_q4, &wd_q4, &itop, &wtop, n_exp, topk, batch, d_model, d_ff, MoeWeightFormat::Q4_0);
        let err_q4 = ref_out.iter().zip(out_q4.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_q4 < 0.15, "moe q4_0 err={err_q4}");

        let mut wg_bfp4 = Vec::new();
        let mut wu_bfp4 = Vec::new();
        let mut wd_bfp4 = Vec::new();
        for ex in 0..n_exp {
            let mut wg_t = vec![0.0f32; d_model * d_ff];
            let mut wu_t = vec![0.0f32; d_model * d_ff];
            for j in 0..d_ff {
                for p in 0..d_model {
                    wg_t[p * d_ff + j] = wg_f32[(ex * d_ff + j) * d_model + p];
                    wu_t[p * d_ff + j] = wu_f32[(ex * d_ff + j) * d_model + p];
                }
            }
            let mut wd_t = vec![0.0f32; d_ff * d_model];
            for j in 0..d_model {
                for p in 0..d_ff {
                    wd_t[p * d_model + j] = wd_f32[(ex * d_model + j) * d_ff + p];
                }
            }
            wg_bfp4.extend_from_slice(&encode_bfp4_tiles(&wg_t, d_model, d_ff));
            wu_bfp4.extend_from_slice(&encode_bfp4_tiles(&wu_t, d_model, d_ff));
            wd_bfp4.extend_from_slice(&encode_bfp4_tiles(&wd_t, d_ff, d_model));
        }
        let out_bfp4 = eng.moe_q4_ffn(&x, &wg_bfp4, &wu_bfp4, &wd_bfp4, &itop, &wtop, n_exp, topk, batch, d_model, d_ff, MoeWeightFormat::Bfp4);
        let err_bfp4 = ref_out.iter().zip(out_bfp4.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_bfp4 < 0.30, "moe bfp4 err={err_bfp4}");

        let wg_jh = encode_janght_rows(&wg_f32, n_exp * d_ff, d_model);
        let wu_jh = encode_janght_rows(&wu_f32, n_exp * d_ff, d_model);
        let wd_jh = encode_janght_rows(&wd_f32, n_exp * d_model, d_ff);
        let out_jh = eng.moe_q4_ffn(&x, &wg_jh, &wu_jh, &wd_jh, &itop, &wtop, n_exp, topk, batch, d_model, d_ff, MoeWeightFormat::JangHt);
        let err_jh = ref_out.iter().zip(out_jh.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_jh < 0.15, "moe janght err={err_jh}");
    }

    #[test]
    fn turboquant_tq3_tq4_pack_unpack_and_paged_tree_attn_parity() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let n_tokens = 8usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let dh = 128usize;
        let k_raw: Vec<f32> = (0..n_tokens * n_head_kv * dh).map(|i| ((i as f32) * 0.043).sin() * 0.8).collect();
        let v_raw: Vec<f32> = (0..n_tokens * n_head_kv * dh).map(|i| ((i as f32) * 0.037).cos() * 0.8).collect();

        for &bits in &[3usize, 4usize] {
            let (ktq, vtq) = eng.tq_pack_kv(&k_raw, &v_raw, n_tokens, n_head_kv, dh, bits);
            let (ku, vu) = eng.tq_unpack_kv(&ktq, &vtq, n_tokens, n_head_kv, dh, bits);
            let k_mse = k_raw.iter().zip(ku.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / k_raw.len() as f32;
            let v_mse = v_raw.iter().zip(vu.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / v_raw.len() as f32;
            let tol = if bits == 4 { 0.01 } else { 0.03 };
            assert!(k_mse < tol, "tq{bits} k_mse={k_mse}");
            assert!(v_mse < tol, "tq{bits} v_mse={v_mse}");

            let q: Vec<f32> = (0..2 * n_head * dh).map(|i| ((i as f32) * 0.029).cos() * 0.5).collect();
            let kb: Vec<f32> = (0..2 * n_head_kv * dh).map(|i| ((i as f32) * 0.019).sin() * 0.5).collect();
            let vb: Vec<f32> = (0..2 * n_head_kv * dh).map(|i| ((i as f32) * 0.023).cos() * 0.5).collect();
            let out_ds_tq = eng.dstreamer_attn_tq(&q, &kb, &vb, Some(&ktq), Some(&vtq), n_tokens, 2, n_head, n_head_kv, dh, 64, -1, bits);
            assert_eq!(out_ds_tq.len(), 2 * n_head * dh);
            assert!(out_ds_tq.iter().all(|v| v.is_finite()));

            let page_table = vec![1i32, 0i32];
            let tree_mask = vec![1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0];
            let out_paged = eng.tq_paged_attn(
                &q, &ktq, &vtq, &page_table, Some(&tree_mask),
                2, n_tokens, 4, n_head, n_head_kv, dh, bits,
            );
            assert_eq!(out_paged.len(), 2 * n_head * dh);
            assert!(out_paged.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn muse_glimmer_swa_nope_gated_softcap_parity() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let seq_kv = 10usize;
        let seq_q = 2usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let dh = 32usize;
        let q: Vec<f32> = (0..seq_q * n_head * dh).map(|i| ((i as f32) * 0.09).sin() * 2.5).collect();
        let k: Vec<f32> = (0..seq_kv * n_head_kv * dh).map(|i| ((i as f32) * 0.07).cos() * 2.5).collect();
        let mut v = vec![0.0f32; seq_kv * n_head_kv * dh];
        for pos in 0..seq_kv {
            for kh in 0..n_head_kv {
                for d in 0..dh {
                    v[(pos * n_head_kv + kh) * dh + d] = (pos as f32) * 0.5;
                }
            }
        }
        let gate = vec![0.0f32; seq_q * n_head * dh];

        let out_swa = eng.swa_softcap_attn(&q, &k, &v, Some(&gate), seq_q, seq_kv, n_head, n_head_kv, dh, 3, false, 20.0);
        let out_global = eng.swa_softcap_attn(&q, &k, &v, Some(&gate), seq_q, seq_kv, n_head, n_head_kv, dh, 3, true, 20.0);
        let out_ungated = eng.swa_softcap_attn(&q, &k, &v, None, seq_q, seq_kv, n_head, n_head_kv, dh, 3, false, 20.0);

        for i in 0..out_swa.len() {
            assert!((out_swa[i] - 0.5 * out_ungated[i]).abs() < 1e-5);
        }
        let max_swa_vs_global = out_swa.iter().zip(out_global.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_swa_vs_global > 1e-3, "SWA window=3 must differ from global NoPE layer");
    }

    #[test]
    fn dual_p150a_tp2_collectives_and_dstreamer_l1_draft_sync() {
        let topo_eth = Tp2Topology::p150a_dual_eth(2);
        assert_eq!(topo_eth.combined_tensix_cores, 280);
        assert_eq!(topo_eth.combined_sram_bytes, 420 * 1024 * 1024);
        assert_eq!(topo_eth.combined_gddr6_bytes, 64 * 1024 * 1024 * 1024);
        assert!(topo_eth.estimated_draft_sync_us < 8.0, "sync_us={}", topo_eth.estimated_draft_sync_us);

        let topo_pcie = Tp2Topology::p150a_dual_pcie_p2p();
        assert!(topo_pcie.estimated_draft_sync_us < 8.0, "pcie sync_us={}", topo_pcie.estimated_draft_sync_us);

        let ccl = Tp2Collectives::new(topo_eth);
        let mut a0 = vec![1.0, 2.0, 3.0, 4.0];
        let mut a1 = vec![10.0, 20.0, 30.0, 40.0];
        ccl.all_reduce_sum(&mut a0, &mut a1);
        assert_eq!(a0, vec![11.0, 22.0, 33.0, 44.0]);
        assert_eq!(a1, a0);

        let (rs0, rs1) = ccl.reduce_scatter_sum(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(rs0, vec![6.0, 8.0]);
        assert_eq!(rs1, vec![10.0, 12.0]);

        let (ag0, ag1) = ccl.all_gather(&rs0, &rs1);
        assert_eq!(ag0, vec![6.0, 8.0, 10.0, 12.0]);
        assert_eq!(ag1, ag0);

        let bcast = ccl.broadcast_from_chip0(&[9.0, 8.0, 7.0]);
        assert_eq!(bcast, vec![9.0, 8.0, 7.0]);

        let mesh = DualBlackholeMesh::p150a_pair();
        let n_spec = 4usize;
        let hidden = 64usize;
        let vocab = 32usize;
        let x: Vec<f32> = (0..n_spec * hidden).map(|i| ((i as f32) * 0.09).sin() * 0.4).collect();
        let w: Vec<f32> = (0..hidden * vocab).map(|i| ((i as f32) * 0.07).cos() * 0.5).collect();
        let (w0, w1) = DualBlackholeMesh::shard_weight_rows_bfp8(&w, hidden, vocab);
        let (t0, t1) = mesh.tp2_dstreamer_l1_draft_step(&x, &w0, &w1, n_spec, hidden, vocab);
        assert_eq!(t0, t1);

        let w_full_bfp8 = encode_bfp8_tiles(&w, hidden, vocab);
        let ref_logits = mesh.chip0.matmul_bfp8_tiled(&x, &w_full_bfp8, n_spec, hidden, vocab, false);
        for s in 0..n_spec {
            let row = &ref_logits[s * vocab..(s + 1) * vocab];
            let best = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx as i32)
                .unwrap();
            assert_eq!(t0[s], best);
        }
    }

    #[test]
    fn image_dit_adaln_mrope_mmdit_ring_attn_and_vae_conv2d_parity() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let seq = 4usize;
        let dim = 32usize;
        let hd = 16usize;
        let x: Vec<f32> = (0..seq * dim).map(|i| ((i as f32) * 0.13).sin() * 1.2).collect();
        let shift: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.01 - 0.15).collect();
        let scale: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.02 - 0.2).collect();
        let gate = vec![0.5f32; dim];
        let res = vec![1.0f32; seq * dim];
        let cos = vec![1.0f32; seq * (hd / 2)];
        let sin = vec![0.0f32; seq * (hd / 2)];

        let out_ln = eng.dit_adaln_mrope(&x, Some(&shift), Some(&scale), Some(&gate), Some(&res), Some(&cos), Some(&sin), seq, dim, hd, DitNormKind::LayerNorm, 1e-6);
        for s in 0..seq {
            let row = &x[s * dim..(s + 1) * dim];
            let mean = row.iter().sum::<f32>() / dim as f32;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let inv = 1.0 / (var + 1e-6).sqrt();
            for i in 0..dim {
                let exp_v = 1.0 + 0.5 * ((row[i] - mean) * inv * (1.0 + scale[i]) + shift[i]);
                assert!((out_ln[s * dim + i] - exp_v).abs() < 1e-5);
            }
        }
        let out_rms = eng.dit_adaln_mrope(&x, Some(&shift), Some(&scale), None, None, None, None, seq, dim, hd, DitNormKind::RmsNorm, 1e-6);
        assert_eq!(out_rms.len(), seq * dim);
        assert!(out_rms.iter().all(|v| v.is_finite()));

        let seq_txt = 3usize;
        let seq_img = 6usize;
        let n_head = 2usize;
        let dh = 16usize;
        let qt: Vec<f32> = (0..seq_txt * n_head * dh).map(|i| ((i as f32) * 0.07).sin() * 0.4).collect();
        let kt: Vec<f32> = (0..seq_txt * n_head * dh).map(|i| ((i as f32) * 0.11).cos() * 0.4).collect();
        let vt: Vec<f32> = (0..seq_txt * n_head * dh).map(|i| ((i as f32) * 0.05).sin() * 0.6).collect();
        let qi: Vec<f32> = (0..seq_img * n_head * dh).map(|i| ((i as f32) * 0.09).cos() * 0.4).collect();
        let ki: Vec<f32> = (0..seq_img * n_head * dh).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
        let vi: Vec<f32> = (0..seq_img * n_head * dh).map(|i| ((i as f32) * 0.17).cos() * 0.6).collect();
        let (ot, oi) = eng.mm_dit_attn(&qt, &kt, &vt, &qi, &ki, &vi, seq_txt, seq_img, n_head, dh);

        let mesh = DualBlackholeMesh::p150a_pair();
        let (r0, r1) = mesh.tp2_ring_attn(&qt, &kt, &vt, &qi, &ki, &vi, seq_txt, seq_img, n_head, dh);
        let diff_txt = ot.iter().zip(r0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let diff_img = oi.iter().zip(r1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_txt < 1e-6 && diff_img < 1e-6);

        let c_in = 4usize;
        let h = 4usize;
        let w = 4usize;
        let img: Vec<f32> = (0..c_in * h * w).map(|i| ((i as f32) * 0.19).sin()).collect();
        let conv_w = vec![0.1f32; 2 * c_in * 3 * 3];
        let conv_b = vec![0.05f32; 2];
        let c2 = eng.vae_groupnorm_silu_conv2d(&img, None, None, &conv_w, Some(&conv_b), c_in, h, w, 2, 2, 3, 3, 1, 1, 1e-5, true);
        assert_eq!(c2.len(), 2 * h * w);
        assert!(c2.iter().all(|v| v.is_finite()));

        let up_near = eng.vae_upsample2d(&[1.0, 2.0, 3.0, 4.0], 1, 2, 2, false);
        assert_eq!(up_near.len(), 16);
        assert_eq!(up_near[0], 1.0);
        assert_eq!(up_near[1], 1.0);
        assert_eq!(up_near[15], 4.0);
        let up_bil = eng.vae_upsample2d(&[1.0, 2.0, 3.0, 4.0], 1, 2, 2, true);
        assert_eq!(up_bil.len(), 16);
        assert!((up_bil[5] - 2.0).abs() < 0.6 && up_bil.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn video_conv3d_vae_3d_rope_dit_and_tp2_ring_attn_parity() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let c_in = 2usize;
        let t_len = 3usize;
        let h = 3usize;
        let w = 3usize;
        let vid: Vec<f32> = (0..c_in * t_len * h * w).map(|i| ((i as f32) * 0.11).sin()).collect();
        let w3d = vec![0.1f32; 2 * c_in * 2 * 3 * 3];
        let out3d = eng.vae_conv3d_causal(&vid, None, None, &w3d, None, c_in, t_len, h, w, 1, 2, 2, 3, 3, 1, 1, 1e-5, true);
        assert_eq!(out3d.len(), 2 * t_len * h * w);
        assert!(out3d.iter().all(|v| v.is_finite()));

        let mut vid_future = vid.clone();
        for c in 0..c_in {
            for p in 0..(h * w) {
                vid_future[c * t_len * h * w + 2 * h * w + p] += 5.0;
            }
        }
        let out3d_no_gn_a = eng.vae_conv3d_causal(&vid, Some(&[1.0, 1.0]), None, &w3d, None, c_in, t_len, h, w, 1, 2, 2, 3, 3, 1, 1, 1e-5, false);
        let up3d = eng.vae_upsample3d(&vid, c_in, t_len, h, w, 2, 2);
        assert_eq!(up3d.len(), c_in * (t_len * 2) * (h * 2) * (w * 2));
        assert_eq!(up3d[0], vid[0]);
        assert!(out3d_no_gn_a.iter().all(|v| v.is_finite()));

        let n_head = 2usize;
        let dh = 12usize;
        let seq = 2 * 2 * 2;
        let q: Vec<f32> = (0..seq * n_head * dh).map(|i| ((i as f32) * 0.09).sin() * 0.4).collect();
        let k: Vec<f32> = (0..seq * n_head * dh).map(|i| ((i as f32) * 0.07).cos() * 0.4).collect();
        let v: Vec<f32> = (0..seq * n_head * dh).map(|i| ((i as f32) * 0.05).sin() * 0.5).collect();
        let full = eng.video_dit_3d_rope_attn(&q, &k, &v, 2, 2, 2, n_head, dh, 10000.0, 10000.0, 10000.0, false);
        let fact = eng.video_dit_3d_rope_attn(&q, &k, &v, 2, 2, 2, n_head, dh, 10000.0, 10000.0, 10000.0, true);
        assert_eq!(full.len(), q.len());
        assert_eq!(fact.len(), q.len());
        assert!(full.iter().all(|x| x.is_finite()) && fact.iter().all(|x| x.is_finite()));

        let half_elems = 4 * n_head * dh;
        let mesh = DualBlackholeMesh::p150a_pair();
        let (v0, v1) = mesh.tp2_video_ring_attn(
            &q[..half_elems], &k[..half_elems], &v[..half_elems],
            &q[half_elems..], &k[half_elems..], &v[half_elems..],
            1, 1, 4, n_head, dh,
        );
        let mut q_rot_none = vec![0.0f32; q.len()];
        let (o_a, o_b) = eng.mm_dit_attn(
            &q[..half_elems], &k[..half_elems], &v[..half_elems],
            &q[half_elems..], &k[half_elems..], &v[half_elems..],
            4, 4, n_head, dh,
        );
        q_rot_none[..half_elems].copy_from_slice(&o_a);
        q_rot_none[half_elems..].copy_from_slice(&o_b);
        let ring_err0 = v0.iter().zip(o_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let ring_err1 = v1.iter().zip(o_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(ring_err0 < 1e-6 && ring_err1 < 1e-6);
    }

    #[test]
    fn audio_conv1d_snake_codec_streaming_and_l1_sram_residency() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let x = vec![0.5f32, -0.25, 1.0, 0.0, -0.75, 0.3];
        let alpha = vec![2.0f32, 0.5];
        let beta = vec![4.0f32, 2.0];
        let sn = eng.audio_snake(&x, &alpha, None, 2, 3);
        let sb = eng.audio_snake(&x, &alpha, Some(&beta), 2, 3);
        for c in 0..2 {
            for t in 0..3 {
                let xv = x[c * 3 + t];
                let exp_sn = xv + (1.0 / alpha[c]) * (alpha[c] * xv).sin().powi(2);
                let exp_sb = xv + (1.0 / beta[c]) * (alpha[c] * xv).sin().powi(2);
                assert!((sn[c * 3 + t] - exp_sn).abs() < 1e-6);
                assert!((sb[c * 3 + t] - exp_sb).abs() < 1e-6);
            }
        }

        let c_in = 2usize;
        let c_out = 2usize;
        let ksz = 3usize;
        let dil = 2usize;
        let full_sig: Vec<f32> = (0..c_in * 8).map(|i| ((i as f32) * 0.21).sin()).collect();
        let w = vec![0.25f32; c_out * c_in * ksz];
        let b = vec![0.1f32; c_out];
        let batch_out = eng.audio_conv1d_causal(&full_sig, &w, Some(&b), None, c_in, c_out, 8, ksz, dil);

        let mut st = vec![0.0f32; c_in * (ksz - 1) * dil];
        let chunk0: Vec<f32> = (0..c_in).flat_map(|c| full_sig[c * 8..c * 8 + 4].iter().copied()).collect();
        let chunk1: Vec<f32> = (0..c_in).flat_map(|c| full_sig[c * 8 + 4..c * 8 + 8].iter().copied()).collect();
        let out0 = eng.audio_conv1d_causal(&chunk0, &w, Some(&b), Some(&mut st), c_in, c_out, 4, ksz, dil);
        let out1 = eng.audio_conv1d_causal(&chunk1, &w, Some(&b), Some(&mut st), c_in, c_out, 4, ksz, dil);
        for c in 0..c_out {
            for t in 0..4 {
                assert!((batch_out[c * 8 + t] - out0[c * 4 + t]).abs() < 1e-6);
                assert!((batch_out[c * 8 + 4 + t] - out1[c * 4 + t]).abs() < 1e-6);
            }
        }

        let wt = vec![0.5f32; c_in * c_out * 4];
        let up = eng.audio_conv_transpose1d(&chunk0, &wt, Some(&[0.0, 0.0]), c_in, c_out, 4, 4, 2);
        assert_eq!(up.len(), c_out * ((4 - 1) * 2 + 4));
        assert!(up.iter().all(|v| v.is_finite()));

        for prof in [
            ModalityModelProfile::dac_oobleck_44khz(),
            ModalityModelProfile::sophon_realtime_v2_codec(),
            ModalityModelProfile::fish_realtime_codec(),
        ] {
            let plan = ModalitySramPlanner::plan(&prof, BlackholeBoard::P150a, 1, DStreamerWeightFormat::Bfp8);
            println!("{}", plan.summary_line());
            assert_eq!(plan.residency_mode, SramResidencyMode::AllL1Resident);
            assert!(plan.zero_dram_weight_reads);
        }
    }

    #[test]
    fn sparse_3d_dit_sdf_flexicubes_and_decision_pooling_parity() {
        let eng = BlackholeEngine::new(BlackholeBoard::P150a);
        let n_active = 4usize;
        let n_head = 2usize;
        let dh = 12usize;
        let q: Vec<f32> = (0..n_active * n_head * dh).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
        let k: Vec<f32> = (0..n_active * n_head * dh).map(|i| ((i as f32) * 0.13).cos() * 0.4).collect();
        let v: Vec<f32> = (0..n_active * n_head * dh).map(|i| ((i as f32) * 0.07).sin() * 0.6).collect();
        let coords = vec![0, 0, 0, 1, 0, 0, 0, 1, 0, 3, 3, 3];
        let mask = vec![
            1, 1, 1, 0,
            1, 1, 0, 0,
            1, 0, 1, 0,
            0, 0, 0, 1,
        ];
        let sp = eng.sparse_3d_dit_attn(&q, &k, &v, &coords, Some(&mask), n_active, n_head, dh, 10000.0);
        let last_off = 3 * n_head * dh;
        for d in 0..(n_head * dh) {
            assert!((sp[last_off + d] - v[last_off + d]).abs() < 1e-5);
        }

        let gx = 4usize;
        let gy = 4usize;
        let gz = 4usize;
        let mut grid = vec![0.0f32; gx * gy * gz];
        for z in 0..gz {
            for y in 0..gy {
                for x in 0..gx {
                    grid[(z * gy + y) * gx + x] = 2.0 * x as f32 - 3.0 * y as f32 + 4.0 * z as f32 - 1.5;
                }
            }
        }
        let pts = vec![1.25f32, 2.5, 0.75, 0.5, 0.5, 2.0];
        let (sdf, grad) = eng.sdf_flexicubes_eval(&grid, &pts, gx, gy, gz, 2);
        let exp0 = 2.0 * 1.25 - 3.0 * 2.5 + 4.0 * 0.75 - 1.5;
        let exp1 = 2.0 * 0.5 - 3.0 * 0.5 + 4.0 * 2.0 - 1.5;
        assert!((sdf[0] - exp0).abs() < 1e-5);
        assert!((sdf[1] - exp1).abs() < 1e-5);
        assert!((grad[0] - 2.0).abs() < 1e-5 && (grad[1] + 3.0).abs() < 1e-5 && (grad[2] - 4.0).abs() < 1e-5);

        let seq = 5usize;
        let dim = n_head * dh;
        let qd: Vec<f32> = (0..seq * dim).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect();
        let kd: Vec<f32> = (0..seq * dim).map(|i| ((i as f32) * 0.09).cos() * 0.4).collect();
        let vd: Vec<f32> = (0..seq * dim).map(|i| ((i as f32) * 0.03).sin() * 0.6).collect();
        let amask = vec![1, 1, 1, 1, 0];
        let pquery = vec![0.25f32; dim];
        let cls_w: Vec<f32> = (0..3 * dim).map(|i| ((i as f32) * 0.07).cos() * 0.3).collect();
        let cls_b = vec![0.1f32, -0.2, 0.3];

        for mode in [DecisionPoolMode::Mean, DecisionPoolMode::Cls, DecisionPoolMode::AttentionPool] {
            let (pooled, logits) = eng.decision_bidir_pool_logits(
                &qd, &kd, &vd, Some(&amask), Some(&pquery), &cls_w, Some(&cls_b),
                seq, n_head, dh, mode, 3,
            );
            assert_eq!(pooled.len(), dim);
            assert_eq!(logits.len(), 3);
            for c in 0..3 {
                let mut ref_l = cls_b[c];
                for d in 0..dim {
                    ref_l += pooled[d] * cls_w[c * dim + d];
                }
                assert!((logits[c] - ref_l).abs() < 1e-5);
            }
        }

        for prof in [
            ModalityModelProfile::jev_router(),
            ModalityModelProfile::clef_2_encoder(),
            ModalityModelProfile::laya_verifier(),
            ModalityModelProfile::mirage_guard(),
            ModalityModelProfile::needle_3_reranker(),
        ] {
            let plan = ModalitySramPlanner::plan(&prof, BlackholeBoard::P150a, 1, DStreamerWeightFormat::Bfp8);
            println!("{}", plan.summary_line());
            assert_eq!(plan.residency_mode, SramResidencyMode::AllL1Resident);
            assert!(plan.zero_dram_weight_reads);
        }
        let needle_bf16_2x = ModalitySramPlanner::plan(
            &ModalityModelProfile::needle_3_reranker(),
            BlackholeBoard::P150a,
            2,
            DStreamerWeightFormat::Bf16,
        );
        println!("{}", needle_bf16_2x.summary_line());
        assert_eq!(needle_bf16_2x.residency_mode, SramResidencyMode::AllL1Resident);
        assert!(needle_bf16_2x.zero_dram_weight_reads);
    }

    #[test]
    fn muse_glimmer_engine_abi_and_memory_budget() {
        assert_eq!(MuseDenseSlot::LmHead as i32, 0);
        assert_eq!(MuseDenseSlot::AttnQ as i32, 10);
        assert_eq!(MuseDenseSlot::AttnGate as i32, 11);
        assert_eq!(MuseDenseSlot::AttnK as i32, 12);
        assert_eq!(MuseDenseSlot::AttnV as i32, 13);
        assert_eq!(MuseDenseSlot::AttnO as i32, 14);
        assert_eq!(MuseDenseSlot::FfnGate as i32, 20);
        assert_eq!(MuseDenseSlot::FfnUp as i32, 21);
        assert_eq!(MuseDenseSlot::FfnDown as i32, 22);
        assert_eq!(MuseVecSlot::OutNorm as i32, 0);
        assert_eq!(MuseVecSlot::AttnNorm as i32, 10);
        assert_eq!(MuseVecSlot::PostAttnNorm as i32, 11);
        assert_eq!(MuseVecSlot::FfnNorm as i32, 12);
        assert_eq!(MuseVecSlot::PostFfnNorm as i32, 13);
        assert_eq!(MuseVecSlot::QNorm as i32, 14);
        assert_eq!(MuseVecSlot::KNorm as i32, 15);

        let n_layers = 52u64;
        let hidden_t = 6656u64 / 32;
        let ff_t = 19968u64 / 32;
        let qkvg_t = (4096u64 + 4096 + 256 + 256) / 32;
        let o_in_t = 4096u64 / 32;
        let vocab_t = (202048u64 + 31) / 32;
        let layer_bfp4 = (hidden_t * qkvg_t + o_in_t * hidden_t + hidden_t * (2 * ff_t) + ff_t * hidden_t) * (BFP4_TILE_BYTES as u64);
        let lm_head_bfp4 = hidden_t * vocab_t * (BFP4_TILE_BYTES as u64);
        let total_weights_bfp4 = n_layers * layer_bfp4 + lm_head_bfp4;
        assert!(total_weights_bfp4 < 16u64 << 30, "bfp4 weights exceed 16 GiB: {total_weights_bfp4}");

        let swa_layers = (0..n_layers).filter(|l| (l % 4) != 3).count();
        let glob_layers = (0..n_layers).filter(|l| (l % 4) == 3).count();
        assert_eq!(swa_layers, 39);
        assert_eq!(glob_layers, 13);
        let swa_ring_bf16_bytes = (swa_layers as u64) * 2 * 64 * 2 * 4 * 2048;
        assert!(swa_ring_bf16_bytes <= 84 * 1024 * 1024);
    }
}
