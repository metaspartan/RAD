pub mod device;
pub mod ops;
pub mod tile;

pub use device::{
    discover_devices, has_tt_metal_runtime, summarize_cluster, BlackholeBoard, BlackholeSpec,
    TenstorrentClusterSummary, TenstorrentDeviceInfo,
};
pub use ops::{BlackholeEngine, DualBlackholeMesh, P300x2DualMesh};
pub use tile::{
    bf16_to_f32, decode_bfp4_tiles, decode_bfp8_tiles, encode_bfp4_tiles, encode_bfp8_tiles,
    f32_to_bf16, tilize_f32, untilize_f32, BFP4_TILE_BYTES, BFP8_TILE_BYTES, TILE_DIM, TILE_ELEMS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn board_specs_p150a_and_p300x2() {
        let p150a = BlackholeBoard::P150a.spec();
        assert_eq!(p150a.asic_count, 1);
        assert_eq!(p150a.total_tensix_cores, 120);
        assert_eq!(p150a.total_gddr6_bytes, 32 * 1024 * 1024 * 1024);

        let p300x2 = BlackholeBoard::P300x2.spec();
        assert_eq!(p300x2.asic_count, 2);
        assert_eq!(p300x2.total_tensix_cores, 240);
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
        assert_eq!(sum.total_tensix_cores, 240);
        assert_eq!(sum.total_gddr6_bytes, 64 * 1024 * 1024 * 1024);
        assert!((sum.combined_bandwidth_gbs - 1024.0).abs() < 1e-6);
        assert!(sum.tp2_ready);
        assert!(sum.topology_label.contains("2x Tenstorrent Blackhole p150"));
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

        let w_bfp4 = encode_bfp4_tiles(&w, k, n);
        let got4 = eng.matmul_bfp4_tiled(&a, &w_bfp4, m, k, n, false);
        let max_err4 = ref_c.iter().zip(got4.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_err4 < 0.45, "p150a bfp4 gemm max_err={max_err4}");

        let mesh = DualBlackholeMesh::p150a_pair();
        assert_eq!(mesh.combined_gddr6_bytes(), 64 * 1024 * 1024 * 1024);
        assert_eq!(mesh.combined_tensix_cores(), 240);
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
}
