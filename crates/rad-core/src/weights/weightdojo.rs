use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use crate::safetensors::ShardedSafetensors;
use crate::weights::dequant;
use crate::weights::exl3::{
    decode_exl3_matrix_f32, decode_state_i8, exl3_meta, fwht128_inplace, has_exl3, Exl3Codebook,
    EXL3_INT8_GRID_STEP, EXL3_INT8_MUL1, EXL3_STD_MCG, EXL3_STD_MUL1,
};
pub use crate::weights::weightdojo_fmt::{
    convert_model, ggml_type_name, inspect_any, parse_weight_format, verify_any_against_ref,
    UniversalInspectReport, WeightFormat,
};

#[derive(Debug, Clone)]
pub struct WeightDojoConfig {
    pub format: WeightFormat,
    pub expert_format: Option<WeightFormat>,
    pub dense_format: Option<WeightFormat>,
    pub head_format: Option<WeightFormat>,
    pub embd_format: Option<WeightFormat>,
    pub keep_names: bool,
    pub default_bits: f32,
    pub expert_bits: Option<f32>,
    pub dense_bits: Option<f32>,
    pub head_bits: Option<f32>,
    pub codebook: Exl3Codebook,
    pub adaptive_eb: bool,
    pub beam_width: usize,
    pub max_shard_bytes: usize,
    pub threads: usize,
    pub overlay_path: Option<PathBuf>,
    pub only_overlay: bool,
}

impl Default for WeightDojoConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 32);
        Self {
            format: WeightFormat::Exl3,
            expert_format: None,
            dense_format: None,
            head_format: None,
            embd_format: None,
            keep_names: false,
            default_bits: 4.0,
            expert_bits: None,
            dense_bits: None,
            head_bits: None,
            codebook: Exl3Codebook::Mcg(EXL3_STD_MCG),
            adaptive_eb: false,
            beam_width: 64,
            max_shard_bytes: 4_500_000_000,
            threads,
            overlay_path: None,
            only_overlay: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodedExl3Tensor {
    pub trellis: Vec<u8>,
    pub suh: Vec<u8>,
    pub svh: Vec<u8>,
    pub k: usize,
    pub n: usize,
    pub tile_u16: usize,
    pub halves: usize,
    pub codebook: Exl3Codebook,
    pub cosine: f64,
    pub rmse: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightDojoStats {
    pub tensors_quantized: usize,
    pub tensors_copied: usize,
    pub total_input_bytes: u64,
    pub total_output_bytes: u64,
    pub avg_bpw: f64,
    pub mean_cosine: f64,
    pub min_cosine: f64,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectReport {
    pub total_tensors: usize,
    pub total_bytes: u64,
    pub exl3_matrices: usize,
    pub dense_matrices: usize,
    pub categories: BTreeMap<String, (usize, u64)>,
    pub codebooks: BTreeMap<String, usize>,
    pub bpw_hist: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub matrices_checked: usize,
    pub mean_cosine: f64,
    pub min_cosine: f64,
    pub min_cosine_name: String,
    pub mean_snr_db: f64,
}

pub fn parse_codebook(s: &str) -> Result<Exl3Codebook> {
    match s.to_ascii_lowercase().as_str() {
        "mcg" => Ok(Exl3Codebook::Mcg(EXL3_STD_MCG)),
        "mul1" | "std" => Ok(Exl3Codebook::Mul1(EXL3_STD_MUL1)),
        "int8" | "i8" => Ok(Exl3Codebook::Int8),
        "3inst" | "threeinst" => Ok(Exl3Codebook::ThreeInst),
        other => Err(anyhow!("unsupported codebook '{other}' (expected mcg, mul1, int8, 3inst)")),
    }
}

pub fn codebook_name(cb: Exl3Codebook) -> &'static str {
    match cb {
        Exl3Codebook::Mcg(_) => "mcg",
        Exl3Codebook::Mul1(_) => "mul1",
        Exl3Codebook::Int8 => "int8",
        Exl3Codebook::ThreeInst => "3inst",
    }
}

pub fn bpw_to_halves(bpw: f32) -> Result<usize> {
    let h = (bpw * 2.0).round() as usize;
    match h {
        4 | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 16 => Ok(h),
        _ => Err(anyhow!("unsupported EXL3 bpw={bpw} (supported: 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0)")),
    }
}

#[inline]
fn decode_state_val(state: u32, cb: Exl3Codebook) -> f32 {
    match cb {
        Exl3Codebook::Int8 => (decode_state_i8(state) as f32) * EXL3_INT8_GRID_STEP,
        Exl3Codebook::Mul1(mult) => {
            let x = state.wrapping_mul(mult);
            let bs = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
            let k_scale = dequant::f16_to_f32(0x1EEE);
            let k_bias = dequant::f16_to_f32(0xC931);
            let v = (1024.0f32 + bs as f32).mul_add(k_scale, k_bias);
            dequant::f16_to_f32(dequant::f32_to_f16(v))
        }
        Exl3Codebook::Mcg(mult) => {
            let x = (state.wrapping_mul(mult) & 0x8FFF_8FFF) ^ 0x3B60_3B60;
            let lo = dequant::f16_to_f32((x & 0xFFFF) as u16);
            let hi = dequant::f16_to_f32((x >> 16) as u16);
            dequant::f16_to_f32(dequant::f32_to_f16(lo + hi))
        }
        Exl3Codebook::ThreeInst => {
            let x = (state.wrapping_mul(89_226_354).wrapping_add(64_248_484) & 0x8FFF_8FFF) ^ 0x3B60_3B60;
            let lo = dequant::f16_to_f32((x & 0xFFFF) as u16);
            let hi = dequant::f16_to_f32((x >> 16) as u16);
            dequant::f16_to_f32(dequant::f32_to_f16(lo + hi))
        }
    }
}

pub fn build_codebook_lut(cb: Exl3Codebook) -> (Vec<f32>, f32) {
    let mut lut = vec![0.0f32; 65536];
    let mut ss = 0.0f64;
    for s in 0..65536u32 {
        let v = decode_state_val(s, cb);
        lut[s as usize] = v;
        ss += (v as f64) * (v as f64);
    }
    let sigma = (ss / 65536.0).sqrt().max(1e-6) as f32;
    (lut, sigma)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fnv1a_64(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn deterministic_signs(seed: u64, len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let r = splitmix64(seed.wrapping_add(i as u64));
        out.push(if (r & 1) == 0 { 1.0f32 } else { -1.0f32 });
    }
    out
}

#[inline]
fn set_bit_msb(words: &mut [u32], bit_idx: usize, bit_val: u32) {
    if bit_val != 0 {
        words[bit_idx >> 5] |= 1u32 << (31 - (bit_idx & 31));
    }
}

fn encode_tile_viterbi(
    target: &[f32; 256],
    halves: usize,
    lut: &[f32],
    beam_width: usize,
    tile_words: &mut [u32],
    decoded_out: &mut [f32; 256],
) {
    let nbits = halves * 128;
    let mut ends = [0usize; 256];
    let mut deltas = [0usize; 256];
    let mut prev_e = 0usize;
    for t in 0..256 {
        let e = ((t + 1) * halves) / 2;
        ends[t] = e;
        deltas[t] = e - prev_e;
        prev_e = e;
    }

    let beam = beam_width.clamp(8, 1024);

    let mut s_init: u32 = 0;
    {
        let mut cur: Vec<(u32, f32)> = vec![(0u32, 0.0f32)];
        let mut nxt: Vec<(u32, f32)> = Vec::with_capacity(beam * 16);
        let warm_start = 240usize;
        for t in warm_start..256 {
            let d = deltas[t];
            let n_edges = 1usize << d;
            let tgt = target[t];
            nxt.clear();
            for &(st, cost) in &cur {
                let shifted = (st << d) & 0xFFFF;
                if n_edges <= 32 {
                    for e in 0..n_edges {
                        let ns = shifted | (e as u32);
                        let diff = lut[ns as usize] - tgt;
                        nxt.push((ns, cost + diff * diff));
                    }
                } else {
                    let mut best = [(0u32, f32::INFINITY); 8];
                    for e in 0..n_edges {
                        let ns = shifted | (e as u32);
                        let diff = lut[ns as usize] - tgt;
                        let c = cost + diff * diff;
                        if c < best[7].1 {
                            best[7] = (ns, c);
                            let mut k = 7;
                            while k > 0 && best[k].1 < best[k - 1].1 {
                                best.swap(k, k - 1);
                                k -= 1;
                            }
                        }
                    }
                    for &(ns, c) in &best {
                        if c.is_finite() {
                            nxt.push((ns, c));
                        }
                    }
                }
            }
            if nxt.len() > beam {
                nxt.select_nth_unstable_by(beam, |a, b| a.1.total_cmp(&b.1));
                nxt.truncate(beam);
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        if let Some(&(best_st, _)) = cur.iter().min_by(|a, b| a.1.total_cmp(&b.1)) {
            s_init = best_st;
        }
    }

    let mut bp_prev = vec![0u16; 256 * beam];
    let mut bp_edge = vec![0u16; 256 * beam];
    let mut cur_states: Vec<(u32, f32)> = vec![(s_init, 0.0f32)];
    let mut cand: Vec<(u32, f32, u16, u16)> = Vec::with_capacity(beam * 32);
    let mut seen_best: HashMap<u32, usize> = HashMap::with_capacity(beam * 4);

    for t in 0..256 {
        let d = deltas[t];
        let end_pos = ends[t];
        let start_pos = end_pos - d;
        let mut fix_mask: u32 = 0;
        let mut fix_val: u32 = 0;
        if end_pos > nbits - 16 {
            for b in 0..d {
                let pos = start_pos + b;
                if pos >= nbits - 16 {
                    let sbit = (s_init >> (nbits - 1 - pos)) & 1;
                    let ebit = d - 1 - b;
                    fix_mask |= 1u32 << ebit;
                    if sbit != 0 {
                        fix_val |= 1u32 << ebit;
                    }
                }
            }
        }
        let n_edges = 1usize << d;
        let tgt = target[t];
        cand.clear();
        for (pi, &(st, cost)) in cur_states.iter().enumerate() {
            let shifted = (st << d) & 0xFFFF;
            if n_edges <= 32 {
                for e in 0..n_edges {
                    let eu = e as u32;
                    if (eu & fix_mask) != fix_val {
                        continue;
                    }
                    let ns = shifted | eu;
                    let diff = lut[ns as usize] - tgt;
                    cand.push((ns, cost + diff * diff, pi as u16, e as u16));
                }
            } else {
                let mut top = [(0u32, f32::INFINITY, 0u16); 12];
                for e in 0..n_edges {
                    let eu = e as u32;
                    if (eu & fix_mask) != fix_val {
                        continue;
                    }
                    let ns = shifted | eu;
                    let diff = lut[ns as usize] - tgt;
                    let c = cost + diff * diff;
                    if c < top[11].1 {
                        top[11] = (ns, c, e as u16);
                        let mut k = 11;
                        while k > 0 && top[k].1 < top[k - 1].1 {
                            top.swap(k, k - 1);
                            k -= 1;
                        }
                    }
                }
                for &(ns, c, eu) in &top {
                    if c.is_finite() {
                        cand.push((ns, c, pi as u16, eu));
                    }
                }
            }
        }

        seen_best.clear();
        let mut dedup: Vec<(u32, f32, u16, u16)> = Vec::with_capacity(cand.len().min(beam * 4));
        for &(ns, c, pi, eu) in &cand {
            if let Some(&di) = seen_best.get(&ns) {
                if c < dedup[di].1 {
                    dedup[di] = (ns, c, pi, eu);
                }
            } else {
                let di = dedup.len();
                seen_best.insert(ns, di);
                dedup.push((ns, c, pi, eu));
            }
        }
        if dedup.len() > beam {
            dedup.select_nth_unstable_by(beam, |a, b| a.1.total_cmp(&b.1));
            dedup.truncate(beam);
        }
        cur_states.clear();
        let row_off = t * beam;
        for (idx, &(ns, c, pi, eu)) in dedup.iter().enumerate() {
            cur_states.push((ns, c));
            bp_prev[row_off + idx] = pi;
            bp_edge[row_off + idx] = eu;
        }
    }

    let mut best_idx = 0usize;
    let mut best_c = f32::INFINITY;
    for (idx, &(st, c)) in cur_states.iter().enumerate() {
        if st == s_init && c < best_c {
            best_c = c;
            best_idx = idx;
        }
    }
    if !best_c.is_finite() {
        for (idx, &(_, c)) in cur_states.iter().enumerate() {
            if c < best_c {
                best_c = c;
                best_idx = idx;
            }
        }
    }

    let mut edges = [0u16; 256];
    let mut idx = best_idx;
    for t in (0..256).rev() {
        let row_off = t * beam;
        edges[t] = bp_edge[row_off + idx];
        idx = bp_prev[row_off + idx] as usize;
    }

    tile_words.fill(0u32);
    let mut cur_st = s_init;
    for t in 0..256 {
        let d = deltas[t];
        let e = edges[t] as u32;
        let start_pos = ends[t] - d;
        for b in 0..d {
            let bit_val = (e >> (d - 1 - b)) & 1;
            set_bit_msb(tile_words, start_pos + b, bit_val);
        }
        cur_st = ((cur_st << d) | e) & 0xFFFF;
        decoded_out[t] = lut[cur_st as usize];
    }
}

pub fn quantize_matrix_exl3(
    w_f32: &[f32],
    n_out: usize,
    n_in: usize,
    bpw: f32,
    codebook: Exl3Codebook,
    beam_width: usize,
    name_seed: &str,
    threads: usize,
) -> Result<EncodedExl3Tensor> {
    if n_out % 128 != 0 || n_in % 128 != 0 {
        return Err(anyhow!(
            "EXL3 requires [N, K] multiples of 128, got [{n_out}, {n_in}] for {name_seed}"
        ));
    }
    if w_f32.len() != n_out * n_in {
        return Err(anyhow!("weight length mismatch for {name_seed}"));
    }
    let halves = bpw_to_halves(bpw)?;
    let tile_u16 = halves * 8;
    let tile_words_n = tile_u16 / 2;
    let tile_bytes = tile_u16 * 2;
    let k_tiles = n_in / 16;
    let n_tiles = n_out / 16;
    let n_chunks = n_out / 128;
    let k_blocks = n_in / 128;
    let is_i8 = codebook == Exl3Codebook::Int8;

    let (lut, sigma_cb) = build_codebook_lut(codebook);
    let seed = fnv1a_64(name_seed);
    let suh = deterministic_signs(seed ^ 0xA5A5_5A5A_1111_2222, n_in);
    let sv_signs = deterministic_signs(seed ^ 0x5A5A_A5A5_3333_4444, n_out);

    let mut svh = vec![0.0f32; n_out];
    for r in 0..n_out {
        let row = &w_f32[r * n_in..(r + 1) * n_in];
        let mut ss = 0.0f64;
        for &v in row {
            ss += (v as f64) * (v as f64);
        }
        let rms = (ss / (n_in as f64)).sqrt() as f32;
        let sc = (rms / sigma_cb).max(1e-6);
        svh[r] = sv_signs[r] * sc;
    }

    let mut trellis = vec![0u8; k_tiles * n_tiles * tile_bytes];
    let mut chunk_trellis: Vec<Vec<u8>> = vec![Vec::new(); n_chunks];
    let mut chunk_alphas = vec![1.0f32; n_chunks];
    let mut chunk_metrics = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); n_chunks];

    let n_thr = threads.clamp(1, n_chunks.max(1));
    let next_nb = AtomicUsize::new(0);
    let lut_ref = &lut;
    let suh_ref = &suh;
    let svh_ref = &svh;

    let results: Vec<(usize, Vec<u8>, f32, (f64, f64, f64, f64))> = std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(n_thr);
        for _ in 0..n_thr {
            let next_ref = &next_nb;
            handles.push(sc.spawn(move || {
                let mut local = Vec::new();
                let mut block = vec![0.0f32; 128 * n_in];
                let mut dec_block = vec![0.0f32; 128 * n_in];
                let mut col_buf = [0.0f32; 128];
                let mut tile_tgt = [0.0f32; 256];
                let mut tile_dec = [0.0f32; 256];
                let mut tile_words = vec![0u32; tile_words_n];

                loop {
                    let nb = next_ref.fetch_add(1, Ordering::Relaxed);
                    if nb >= n_chunks {
                        break;
                    }
                    let r0 = nb * 128;
                    for c in 0..128 {
                        let inv_sv = 1.0f32 / svh_ref[r0 + c];
                        let src = &w_f32[(r0 + c) * n_in..(r0 + c + 1) * n_in];
                        let dst = &mut block[c * n_in..(c + 1) * n_in];
                        for k in 0..n_in {
                            dst[k] = src[k] * inv_sv * suh_ref[k];
                        }
                    }
                    for k in 0..n_in {
                        for c in 0..128 {
                            col_buf[c] = block[c * n_in + k];
                        }
                        fwht128_inplace(&mut col_buf);
                        for c in 0..128 {
                            block[c * n_in + k] = col_buf[c];
                        }
                    }
                    for c in 0..128 {
                        let row = &mut block[c * n_in..(c + 1) * n_in];
                        for g in 0..k_blocks {
                            fwht128_inplace(&mut row[g * 128..(g + 1) * 128]);
                        }
                    }

                    let mut out_chunk = vec![0u8; k_tiles * 8 * tile_bytes];
                    for kt in 0..k_tiles {
                        let kb = kt * 16;
                        for dt in 0..8 {
                            let cb = dt * 16;
                            for t in 0..256 {
                                let lane = t >> 3;
                                let j = t & 7;
                                let (rk, cn) = if is_i8 {
                                    (8 * (lane >> 4) + j, lane & 15)
                                } else {
                                    (2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1), (lane >> 2) + 8 * (j >> 2))
                                };
                                tile_tgt[t] = block[(cb + cn) * n_in + (kb + rk)];
                            }
                            encode_tile_viterbi(
                                &tile_tgt,
                                halves,
                                lut_ref,
                                beam_width,
                                &mut tile_words,
                                &mut tile_dec,
                            );
                            let dst_off = (kt * 8 + dt) * tile_bytes;
                            for (wi, &w32) in tile_words.iter().enumerate() {
                                out_chunk[dst_off + wi * 4..dst_off + wi * 4 + 4]
                                    .copy_from_slice(&w32.to_le_bytes());
                            }
                            for t in 0..256 {
                                let lane = t >> 3;
                                let j = t & 7;
                                let (rk, cn) = if is_i8 {
                                    (8 * (lane >> 4) + j, lane & 15)
                                } else {
                                    (2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1), (lane >> 2) + 8 * (j >> 2))
                                };
                                dec_block[(cb + cn) * n_in + (kb + rk)] = tile_dec[t];
                            }
                        }
                    }

                    let mut dot_tq = 0.0f64;
                    let mut qq = 0.0f64;
                    let mut tt = 0.0f64;
                    for i in 0..block.len() {
                        let a = block[i] as f64;
                        let b = dec_block[i] as f64;
                        dot_tq += a * b;
                        qq += b * b;
                        tt += a * a;
                    }
                    let alpha = if qq > 1e-12 {
                        (dot_tq / qq).clamp(0.5, 2.0) as f32
                    } else {
                        1.0f32
                    };
                    let mut err2 = 0.0f64;
                    let af = alpha as f64;
                    for i in 0..block.len() {
                        let d = (block[i] as f64) - af * (dec_block[i] as f64);
                        err2 += d * d;
                    }
                    local.push((nb, out_chunk, alpha, (dot_tq * af, tt, qq * af * af, err2)));
                }
                local
            }));
        }
        let mut all = Vec::with_capacity(n_chunks);
        for h in handles {
            all.extend(h.join().unwrap());
        }
        all
    });

    for (nb, bytes, alpha, met) in results {
        chunk_trellis[nb] = bytes;
        chunk_alphas[nb] = alpha;
        chunk_metrics[nb] = met;
    }
    for nb in 0..n_chunks {
        let a = chunk_alphas[nb];
        for c in 0..128 {
            svh[nb * 128 + c] *= a;
        }
        let src = &chunk_trellis[nb];
        for kt in 0..k_tiles {
            let s_off = kt * 8 * tile_bytes;
            let d_off = (kt * n_tiles + nb * 8) * tile_bytes;
            trellis[d_off..d_off + 8 * tile_bytes].copy_from_slice(&src[s_off..s_off + 8 * tile_bytes]);
        }
    }

    let mut sum_dot = 0.0f64;
    let mut sum_tt = 0.0f64;
    let mut sum_qq = 0.0f64;
    let mut sum_err2 = 0.0f64;
    for &(d, t, q, e) in &chunk_metrics {
        sum_dot += d;
        sum_tt += t;
        sum_qq += q;
        sum_err2 += e;
    }
    let cosine = sum_dot / ((sum_tt * sum_qq).sqrt().max(1e-12));
    let rmse = (sum_err2 / ((n_out * n_in) as f64)).sqrt();

    let mut suh_f16 = Vec::with_capacity(n_in * 2);
    for v in suh {
        suh_f16.extend_from_slice(&dequant::f32_to_f16(v).to_le_bytes());
    }
    let mut svh_f16 = Vec::with_capacity(n_out * 2);
    for v in svh {
        svh_f16.extend_from_slice(&dequant::f32_to_f16(v).to_le_bytes());
    }

    Ok(EncodedExl3Tensor {
        trellis,
        suh: suh_f16,
        svh: svh_f16,
        k: n_in,
        n: n_out,
        tile_u16,
        halves,
        codebook,
        cosine,
        rmse,
    })
}

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    if exp == 15 && man == 7 {
        return 0.0;
    }
    let v = if exp == 0 {
        (man as f32) * (2.0f32).powi(-9)
    } else {
        (1.0f32 + (man as f32) / 8.0f32) * (2.0f32).powi((exp as i32) - 7)
    };
    if sign != 0 { -v } else { v }
}

fn fp8_e8m0_to_f32(e: u8) -> f32 {
    if e == 255 {
        return 0.0;
    }
    if e == 0 {
        return f32::from_bits(1);
    }
    f32::from_bits((e as u32) << 23)
}

pub(crate) fn decode_fp8_ue8m0_to_f32(w_bytes: &[u8], sc_bytes: &[u8], n: usize, k: usize) -> Vec<f32> {
    let kb = k / 32;
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        let sr = r / 32;
        for c in 0..k {
            let s = fp8_e8m0_to_f32(sc_bytes[sr * kb + (c / 32)]);
            out[r * k + c] = fp8_e4m3_to_f32(w_bytes[r * k + c]) * s;
        }
    }
    out
}

pub(crate) fn parse_layer_idx_pub(name: &str) -> Option<usize> {
    parse_layer_idx(name)
}

fn parse_layer_idx(name: &str) -> Option<usize> {
    for marker in [".layers.", "layers.", "blk."] {
        if let Some(p) = name.find(marker) {
            let rest = &name[p + marker.len()..];
            let num: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(v) = num.parse::<usize>() {
                return Some(v);
            }
        }
    }
    None
}

pub(crate) fn choose_tensor_bpw(name: &str, cfg: &WeightDojoConfig, max_layer: usize) -> f32 {
    let is_head = name.contains("lm_head") || name == "head.weight" || name.ends_with(".head.weight") || name == "head";
    let is_expert = name.contains(".experts.");
    let base = if is_head {
        cfg.head_bits.unwrap_or(8.0f32.max(cfg.default_bits))
    } else if is_expert {
        cfg.expert_bits.unwrap_or(cfg.default_bits)
    } else {
        cfg.dense_bits.unwrap_or(cfg.default_bits)
    };
    if !cfg.adaptive_eb {
        return base;
    }
    if let Some(l) = parse_layer_idx(name) {
        if l <= 1 || (max_layer >= 2 && l + 2 >= max_layer) {
            let bumped = if base <= 2.0 {
                2.5
            } else if base <= 2.5 {
                3.0
            } else if base <= 3.0 {
                4.0
            } else if base <= 4.0 {
                5.0
            } else {
                base
            };
            return bumped;
        }
    }
    base
}

pub(crate) fn is_quantizable_name_pub(name: &str) -> bool {
    is_quantizable_name(name)
}

fn is_quantizable_name(name: &str) -> bool {
    if name.contains("embed_tokens")
        || name.contains("norm")
        || name.contains("bias")
        || name.contains("router")
        || name.contains("gate.weight")
        || name.contains("gate_inp")
        || name.contains("e_score_correction")
        || name.contains("attn_sink")
        || name.contains("hc_")
        || name.contains("markov_head")
        || name.contains("vision.")
    {
        return false;
    }
    true
}

pub(crate) type ShardedWriterPub = ShardedWriter;

struct PendingTensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

pub(crate) struct ShardedWriter {
    out_dir: PathBuf,
    max_shard_bytes: usize,
    pending: Vec<PendingTensor>,
    pending_bytes: usize,
    shard_files: Vec<String>,
    weight_map: BTreeMap<String, String>,
    total_written_bytes: u64,
}

impl ShardedWriter {
    pub(crate) fn new(out_dir: &Path, max_shard_bytes: usize) -> Result<Self> {
        fs::create_dir_all(out_dir)?;
        Ok(Self {
            out_dir: out_dir.to_path_buf(),
            max_shard_bytes: max_shard_bytes.max(64 * 1024 * 1024),
            pending: Vec::new(),
            pending_bytes: 0,
            shard_files: Vec::new(),
            weight_map: BTreeMap::new(),
            total_written_bytes: 0,
        })
    }

    pub(crate) fn push(&mut self, name: String, dtype: String, shape: Vec<usize>, data: Vec<u8>) -> Result<()> {
        let len = data.len();
        if !self.pending.is_empty() && self.pending_bytes + len > self.max_shard_bytes {
            self.flush_shard()?;
        }
        self.pending_bytes += len;
        self.pending.push(PendingTensor { name, dtype, shape, data });
        Ok(())
    }

    fn flush_shard(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let idx = self.shard_files.len() + 1;
        let tmp_name = format!("model-{idx:05}-tmp.safetensors");
        let path = self.out_dir.join(&tmp_name);
        let mut hdr = Map::new();
        let mut meta = Map::new();
        meta.insert("format".to_string(), Value::String("pt".to_string()));
        hdr.insert("__metadata__".to_string(), Value::Object(meta));
        let mut off = 0usize;
        for t in &self.pending {
            let end = off + t.data.len();
            hdr.insert(
                t.name.clone(),
                json!({
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "data_offsets": [off, end]
                }),
            );
            self.weight_map.insert(t.name.clone(), tmp_name.clone());
            off = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr))?;
        while (hdr_bytes.len() & 7) != 0 {
            hdr_bytes.push(b' ');
        }
        let f = File::create(&path)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&hdr_bytes)?;
        for t in &self.pending {
            w.write_all(&t.data)?;
        }
        w.flush()?;
        self.total_written_bytes += off as u64;
        self.shard_files.push(tmp_name);
        self.pending.clear();
        self.pending_bytes = 0;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<u64> {
        self.flush_shard()?;
        let n_shards = self.shard_files.len();
        if n_shards == 1 {
            let src = self.out_dir.join(&self.shard_files[0]);
            let dst = self.out_dir.join("model.safetensors");
            fs::rename(&src, &dst)?;
            let mut final_map = Map::new();
            for k in self.weight_map.keys() {
                final_map.insert(k.clone(), Value::String("model.safetensors".to_string()));
            }
            let idx_json = json!({
                "metadata": { "total_size": self.total_written_bytes },
                "weight_map": Value::Object(final_map)
            });
            fs::write(
                self.out_dir.join("model.safetensors.index.json"),
                serde_json::to_vec_pretty(&idx_json)?,
            )?;
        } else {
            let mut rename_map: HashMap<String, String> = HashMap::new();
            for (i, tmp) in self.shard_files.iter().enumerate() {
                let final_name = format!("model-{:05}-of-{:05}.safetensors", i + 1, n_shards);
                fs::rename(self.out_dir.join(tmp), self.out_dir.join(&final_name))?;
                rename_map.insert(tmp.clone(), final_name);
            }
            let mut final_map = Map::new();
            for (k, tmp) in self.weight_map {
                let fname = rename_map.get(&tmp).cloned().unwrap_or(tmp);
                final_map.insert(k, Value::String(fname));
            }
            let idx_json = json!({
                "metadata": { "total_size": self.total_written_bytes },
                "weight_map": Value::Object(final_map)
            });
            fs::write(
                self.out_dir.join("model.safetensors.index.json"),
                serde_json::to_vec_pretty(&idx_json)?,
            )?;
        }
        Ok(self.total_written_bytes)
    }
}

pub(crate) fn emit_exl3_tensors_pub(writer: &mut ShardedWriter, prefix: &str, enc: EncodedExl3Tensor) -> Result<()> {
    emit_exl3_tensors(writer, prefix, enc)
}

fn emit_exl3_tensors(writer: &mut ShardedWriter, prefix: &str, enc: EncodedExl3Tensor) -> Result<()> {
    writer.push(
        format!("{prefix}.trellis"),
        "U16".to_string(),
        vec![enc.k / 16, enc.n / 16, enc.tile_u16],
        enc.trellis,
    )?;
    writer.push(format!("{prefix}.suh"), "F16".to_string(), vec![enc.k], enc.suh)?;
    writer.push(format!("{prefix}.svh"), "F16".to_string(), vec![enc.n], enc.svh)?;
    match enc.codebook {
        Exl3Codebook::Mcg(m) => {
            writer.push(
                format!("{prefix}.mcg"),
                "U32".to_string(),
                vec![],
                m.to_le_bytes().to_vec(),
            )?;
        }
        Exl3Codebook::Mul1(m) => {
            writer.push(
                format!("{prefix}.mul1"),
                "U32".to_string(),
                vec![],
                m.to_le_bytes().to_vec(),
            )?;
        }
        Exl3Codebook::Int8 => {
            writer.push(
                format!("{prefix}.mul1"),
                "U32".to_string(),
                vec![],
                EXL3_INT8_MUL1.to_le_bytes().to_vec(),
            )?;
        }
        Exl3Codebook::ThreeInst => {}
    }
    Ok(())
}

fn copy_aux_files(in_dir: &Path, out_dir: &Path, cfg: &WeightDojoConfig) -> Result<()> {
    if !in_dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(in_dir)? {
        let p = entry?.path();
        if !p.is_file() {
            continue;
        }
        let fname = match p.file_name().and_then(|s| s.to_str()) {
            Some(s) => s,
            None => continue,
        };
        if fname.ends_with(".safetensors") || fname == "model.safetensors.index.json" {
            continue;
        }
        let dst = out_dir.join(fname);
        if fname == "config.json" {
            if let Ok(text) = fs::read_to_string(&p) {
                if let Ok(mut v) = serde_json::from_str::<Value>(&text) {
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert(
                            "quantization_config".to_string(),
                            json!({
                                "quant_method": "exl3",
                                "version": "rad-weightdojo-1",
                                "codebook": codebook_name(cfg.codebook),
                                "out_scales": "always",
                                "bits": cfg.default_bits,
                                "expert_bits": cfg.expert_bits.unwrap_or(cfg.default_bits),
                                "dense_bits": cfg.dense_bits.unwrap_or(cfg.default_bits),
                                "head_bits": cfg.head_bits.unwrap_or(8.0f32.max(cfg.default_bits)),
                                "adaptive_eb": cfg.adaptive_eb
                            }),
                        );
                    }
                    fs::write(&dst, serde_json::to_vec_pretty(&v)?)?;
                    continue;
                }
            }
        }
        fs::copy(&p, &dst)?;
    }
    Ok(())
}

pub fn quantize_model_exl3(
    input_path: &Path,
    output_dir: &Path,
    cfg: &WeightDojoConfig,
) -> Result<WeightDojoStats> {
    let t0 = Instant::now();
    let st = ShardedSafetensors::open(input_path)?;
    let overlay_st = if let Some(ref ov) = cfg.overlay_path {
        Some(ShardedSafetensors::open(ov)?)
    } else {
        None
    };

    let mut all_names: Vec<String> = st.tensor_names().into_iter().map(|s| s.to_string()).collect();
    let mut overlay_names: HashSet<String> = HashSet::new();
    if let Some(ref ov) = overlay_st {
        for n in ov.tensor_names() {
            overlay_names.insert(n.to_string());
            if !st.has_tensor(n) {
                all_names.push(n.to_string());
            }
        }
    }
    all_names.sort();

    let mut max_layer = 0usize;
    for n in &all_names {
        if let Some(l) = parse_layer_idx(n) {
            if l + 1 > max_layer {
                max_layer = l + 1;
            }
        }
    }

    let mut exl3_prefixes: HashSet<String> = HashSet::new();
    for n in &all_names {
        if let Some(p) = n.strip_suffix(".trellis") {
            let has_pair = (st.has_tensor(&format!("{p}.suh")) && st.has_tensor(&format!("{p}.svh")))
                || overlay_st
                    .as_ref()
                    .map(|ov| ov.has_tensor(&format!("{p}.suh")) && ov.has_tensor(&format!("{p}.svh")))
                    .unwrap_or(false);
            if has_pair {
                exl3_prefixes.insert(p.to_string());
            }
        }
    }

    let mut consumed: HashSet<String> = HashSet::new();
    let mut writer = ShardedWriter::new(output_dir, cfg.max_shard_bytes)?;
    let mut tensors_quantized = 0usize;
    let mut tensors_copied = 0usize;
    let mut total_in_bytes = 0u64;
    let mut total_elems_q = 0u64;
    let mut total_bits_q = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut cos_min = 1.0f64;

    let mut sorted_exl3: Vec<String> = exl3_prefixes.iter().cloned().collect();
    sorted_exl3.sort();
    for p in &sorted_exl3 {
        let ov_touched = overlay_names.contains(&format!("{p}.trellis"))
            || overlay_names.contains(&format!("{p}.weight"));
        let sub_keys = [
            format!("{p}.trellis"),
            format!("{p}.suh"),
            format!("{p}.svh"),
            format!("{p}.mcg"),
            format!("{p}.mul1"),
        ];
        for k in &sub_keys {
            consumed.insert(k.clone());
        }
        if overlay_names.contains(&format!("{p}.weight")) {
            continue;
        }
        if cfg.only_overlay && !ov_touched {
            for k in &sub_keys {
                if let Ok((t, b)) = st.tensor_bytes(k) {
                    total_in_bytes += b.len() as u64;
                    writer.push(k.clone(), t.dtype.clone(), t.shape.clone(), b.to_vec())?;
                    tensors_copied += 1;
                }
            }
            continue;
        }
        let src_st = if overlay_st.as_ref().map(|o| has_exl3(o, p)).unwrap_or(false) {
            overlay_st.as_ref().unwrap()
        } else {
            &st
        };
        let meta = exl3_meta(src_st, p)?;
        let w_f32 = decode_exl3_matrix_f32(src_st, p)?;
        total_in_bytes += (meta.n_out * meta.n_in * 2) as u64;
        let bpw = choose_tensor_bpw(&format!("{p}.weight"), cfg, max_layer);
        let enc = quantize_matrix_exl3(
            &w_f32,
            meta.n_out,
            meta.n_in,
            bpw,
            cfg.codebook,
            cfg.beam_width,
            p,
            cfg.threads,
        )?;
        cos_sum += enc.cosine;
        if enc.cosine < cos_min {
            cos_min = enc.cosine;
        }
        total_elems_q += (meta.n_out * meta.n_in) as u64;
        total_bits_q += (meta.n_out * meta.n_in) as f64 * (enc.halves as f64 * 0.5);
        tensors_quantized += 1;
        emit_exl3_tensors(&mut writer, p, enc)?;
    }

    for name in &all_names {
        if consumed.contains(name) {
            continue;
        }
        let src_st = if overlay_names.contains(name) {
            overlay_st.as_ref().unwrap()
        } else {
            &st
        };
        let (t, bytes) = src_st.tensor_bytes(name)?;
        total_in_bytes += bytes.len() as u64;

        let is_fp8 = t.dtype == "F8_E4M3" && name.ends_with(".weight");
        let scale_name = name.strip_suffix(".weight").map(|p| format!("{p}.scale"));
        let has_fp8_scale = is_fp8
            && scale_name
                .as_ref()
                .map(|sn| src_st.has_tensor(sn))
                .unwrap_or(false);

        let can_quant = t.shape.len() == 2
            && (t.shape[0] % 128) == 0
            && (t.shape[1] % 128) == 0
            && name.ends_with(".weight")
            && is_quantizable_name(name)
            && matches!(t.dtype.as_str(), "BF16" | "F16" | "F32" | "F8_E4M3")
            && (!cfg.only_overlay || overlay_names.contains(name));

        if can_quant && (!is_fp8 || has_fp8_scale) {
            let n_out = t.shape[0];
            let n_in = t.shape[1];
            let prefix = name.strip_suffix(".weight").unwrap();
            let w_f32 = if is_fp8 {
                let sn = scale_name.unwrap();
                consumed.insert(sn.clone());
                let (_, sb) = src_st.tensor_bytes(&sn)?;
                decode_fp8_ue8m0_to_f32(bytes, sb, n_out, n_in)
            } else {
                dequant::decode_st_to_f32(&t.dtype, bytes)
            };
            let bpw = choose_tensor_bpw(name, cfg, max_layer);
            let enc = quantize_matrix_exl3(
                &w_f32,
                n_out,
                n_in,
                bpw,
                cfg.codebook,
                cfg.beam_width,
                prefix,
                cfg.threads,
            )?;
            cos_sum += enc.cosine;
            if enc.cosine < cos_min {
                cos_min = enc.cosine;
            }
            total_elems_q += (n_out * n_in) as u64;
            total_bits_q += (n_out * n_in) as f64 * (enc.halves as f64 * 0.5);
            tensors_quantized += 1;
            emit_exl3_tensors(&mut writer, prefix, enc)?;
            continue;
        }

        writer.push(name.clone(), t.dtype.clone(), t.shape.clone(), bytes.to_vec())?;
        tensors_copied += 1;
    }

    let total_out_bytes = writer.finish()?;
    copy_aux_files(input_path, output_dir, cfg)?;

    let avg_bpw = if total_elems_q > 0 {
        total_bits_q / (total_elems_q as f64)
    } else {
        0.0
    };
    let mean_cosine = if tensors_quantized > 0 {
        cos_sum / (tensors_quantized as f64)
    } else {
        1.0
    };

    Ok(WeightDojoStats {
        tensors_quantized,
        tensors_copied,
        total_input_bytes: total_in_bytes,
        total_output_bytes: total_out_bytes,
        avg_bpw,
        mean_cosine,
        min_cosine: if tensors_quantized > 0 { cos_min } else { 1.0 },
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

pub fn inspect_model(path: &Path) -> Result<InspectReport> {
    let st = ShardedSafetensors::open(path)?;
    let names: Vec<String> = st.tensor_names().into_iter().map(|s| s.to_string()).collect();
    let mut categories: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let mut codebooks: BTreeMap<String, usize> = BTreeMap::new();
    let mut bpw_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_bytes = 0u64;
    let mut exl3_matrices = 0usize;
    let mut dense_matrices = 0usize;

    for n in &names {
        let (t, b) = st.tensor_bytes(n)?;
        let sz = b.len() as u64;
        total_bytes += sz;
        let cat = if n.starts_with("mtp.") {
            "mtp"
        } else if n.starts_with("vision.") {
            "vision"
        } else if n.contains(".experts.") {
            "moe_routed"
        } else if n.contains(".shared_experts.") {
            "moe_shared"
        } else if n.contains("lm_head") || n.starts_with("head.") {
            "lm_head"
        } else if n.contains("embed") {
            "embed"
        } else {
            "dense_attn_norm"
        };
        let e = categories.entry(cat.to_string()).or_insert((0, 0));
        e.0 += 1;
        e.1 += sz;

        if let Some(p) = n.strip_suffix(".trellis") {
            if let Ok(m) = exl3_meta(&st, p) {
                exl3_matrices += 1;
                *codebooks.entry(codebook_name(m.codebook).to_string()).or_insert(0) += 1;
                let bpw = (m.tile_u16 as f32) / 16.0;
                *bpw_hist.entry(format!("{bpw:.2}bpw")).or_insert(0) += 1;
            }
        } else if t.shape.len() == 2 && n.ends_with(".weight") {
            dense_matrices += 1;
        }
    }

    Ok(InspectReport {
        total_tensors: names.len(),
        total_bytes,
        exl3_matrices,
        dense_matrices,
        categories,
        codebooks,
        bpw_hist,
    })
}

pub fn verify_exl3_against_ref(
    ref_path: &Path,
    quant_path: &Path,
    max_tensors: usize,
) -> Result<VerifyReport> {
    let ref_st = ShardedSafetensors::open(ref_path)?;
    let q_st = ShardedSafetensors::open(quant_path)?;
    let mut prefixes: Vec<String> = q_st
        .tensor_names()
        .into_iter()
        .filter_map(|n| n.strip_suffix(".trellis").map(|p| p.to_string()))
        .collect();
    prefixes.sort();

    let mut checked = 0usize;
    let mut cos_sum = 0.0f64;
    let mut min_cos = 1.0f64;
    let mut min_name = String::new();
    let mut snr_sum = 0.0f64;

    for p in prefixes {
        if max_tensors > 0 && checked >= max_tensors {
            break;
        }
        let wname = format!("{p}.weight");
        let ref_w = if ref_st.has_tensor(&wname) {
            let (t, b) = ref_st.tensor_bytes(&wname)?;
            if t.dtype == "F8_E4M3" && ref_st.has_tensor(&format!("{p}.scale")) {
                let (_, sb) = ref_st.tensor_bytes(&format!("{p}.scale"))?;
                decode_fp8_ue8m0_to_f32(b, sb, t.shape[0], t.shape[1])
            } else {
                dequant::decode_st_to_f32(&t.dtype, b)
            }
        } else if has_exl3(&ref_st, &p) {
            decode_exl3_matrix_f32(&ref_st, &p)?
        } else {
            continue;
        };
        let q_w = decode_exl3_matrix_f32(&q_st, &p)?;
        if ref_w.len() != q_w.len() {
            continue;
        }
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        let mut nq = 0.0f64;
        let mut err2 = 0.0f64;
        for (&a, &b) in ref_w.iter().zip(q_w.iter()) {
            let af = a as f64;
            let bf = b as f64;
            dot += af * bf;
            nr += af * af;
            nq += bf * bf;
            let d = af - bf;
            err2 += d * d;
        }
        let cos = dot / ((nr * nq).sqrt().max(1e-12));
        let snr = 10.0 * (nr / err2.max(1e-18)).log10();
        cos_sum += cos;
        snr_sum += snr;
        if cos < min_cos {
            min_cos = cos;
            min_name = p;
        }
        checked += 1;
    }

    Ok(VerifyReport {
        matrices_checked: checked,
        mean_cosine: if checked > 0 { cos_sum / checked as f64 } else { 0.0 },
        min_cosine: if checked > 0 { min_cos } else { 0.0 },
        min_cosine_name: min_name,
        mean_snr_db: if checked > 0 { snr_sum / checked as f64 } else { 0.0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_matrix(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(n * k);
        for i in 0..(n * k) {
            let r1 = splitmix64(seed.wrapping_add((i as u64) * 2));
            let r2 = splitmix64(seed.wrapping_add((i as u64) * 2 + 1));
            let u1 = ((r1 >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            let u2 = ((r2 >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            let g = ((-2.0 * u1.max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32;
            let row_scale = 0.02 + 0.01 * ((i / k) % 7) as f32;
            out.push(g * row_scale);
        }
        out
    }

    #[test]
    fn weightdojo_exl3_roundtrip_all_codebooks_and_half_bits() {
        let tmp = std::env::temp_dir().join(format!("rad_weightdojo_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let in_dir = tmp.join("in");
        fs::create_dir_all(&in_dir).unwrap();
        let n = 128usize;
        let k = 128usize;
        let w = make_synthetic_matrix(n, k, 1337);
        let mut w_bf16 = Vec::with_capacity(w.len() * 2);
        for &v in &w {
            w_bf16.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let mut sw = ShardedWriter::new(&in_dir, 128 * 1024 * 1024).unwrap();
        sw.push("model.layers.0.mlp.gate_proj.weight".to_string(), "BF16".to_string(), vec![n, k], w_bf16).unwrap();
        sw.finish().unwrap();

        for (cb, bpw, min_cos) in [
            (Exl3Codebook::Mcg(EXL3_STD_MCG), 2.5f32, 0.945f64),
            (Exl3Codebook::Mcg(EXL3_STD_MCG), 4.0f32, 0.990f64),
            (Exl3Codebook::Mul1(EXL3_STD_MUL1), 3.0f32, 0.970f64),
            (Exl3Codebook::Int8, 4.0f32, 0.985f64),
        ] {
            let out_dir = tmp.join(format!("out_{}_{}", codebook_name(cb), (bpw * 10.0) as u32));
            let cfg = WeightDojoConfig {
                default_bits: bpw,
                codebook: cb,
                beam_width: 32,
                threads: 2,
                ..Default::default()
            };
            let stats = quantize_model_exl3(&in_dir, &out_dir, &cfg).unwrap();
            assert_eq!(stats.tensors_quantized, 1);
            let vrep = verify_exl3_against_ref(&in_dir, &out_dir, 0).unwrap();
            assert_eq!(vrep.matrices_checked, 1);
            assert!(
                vrep.mean_cosine >= min_cos,
                "cb={:?} bpw={bpw} got cos={:.5} < {min_cos}",
                cb,
                vrep.mean_cosine
            );
            let irep = inspect_model(&out_dir).unwrap();
            assert_eq!(irep.exl3_matrices, 1);
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn weightdojo_fp8_ue8m0_and_overlay_repack() {
        let tmp = std::env::temp_dir().join(format!("rad_weightdojo_fp8_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let in_dir = tmp.join("in_fp8");
        let ov_dir = tmp.join("ov");
        let q_dir = tmp.join("q_exl3");
        let r_dir = tmp.join("repacked");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(&ov_dir).unwrap();
        let n = 128usize;
        let k = 128usize;
        let mut w_fp8 = vec![0u8; n * k];
        for i in 0..w_fp8.len() {
            w_fp8[i] = ((i * 37 + 11) % 55) as u8;
        }
        let sc = vec![127u8; (n / 32) * (k / 32)];
        let mut sw = ShardedWriter::new(&in_dir, 64 * 1024 * 1024).unwrap();
        sw.push("model.layers.0.self_attn.o_proj.weight".to_string(), "F8_E4M3".to_string(), vec![n, k], w_fp8).unwrap();
        sw.push("model.layers.0.self_attn.o_proj.scale".to_string(), "U8".to_string(), vec![n / 32, k / 32], sc).unwrap();
        sw.finish().unwrap();

        let cfg = WeightDojoConfig {
            default_bits: 4.0,
            codebook: Exl3Codebook::Mcg(EXL3_STD_MCG),
            beam_width: 32,
            threads: 2,
            ..Default::default()
        };
        let st = quantize_model_exl3(&in_dir, &q_dir, &cfg).unwrap();
        assert_eq!(st.tensors_quantized, 1);
        let vr = verify_exl3_against_ref(&in_dir, &q_dir, 0).unwrap();
        assert!(vr.mean_cosine > 0.985, "fp8->exl3 cos={}", vr.mean_cosine);

        let w_ov = make_synthetic_matrix(n, k, 999);
        let mut ov_bf16 = Vec::with_capacity(w_ov.len() * 2);
        for &v in &w_ov {
            ov_bf16.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let mut swo = ShardedWriter::new(&ov_dir, 64 * 1024 * 1024).unwrap();
        swo.push("model.layers.0.self_attn.o_proj.weight".to_string(), "BF16".to_string(), vec![n, k], ov_bf16).unwrap();
        swo.finish().unwrap();

        let cfg_ov = WeightDojoConfig {
            default_bits: 3.0,
            codebook: Exl3Codebook::Mcg(EXL3_STD_MCG),
            beam_width: 32,
            threads: 2,
            overlay_path: Some(ov_dir.join("model.safetensors")),
            only_overlay: true,
            ..Default::default()
        };
        let st2 = quantize_model_exl3(&q_dir, &r_dir, &cfg_ov).unwrap();
        assert_eq!(st2.tensors_quantized, 1);
        let vr2 = verify_exl3_against_ref(&ov_dir, &r_dir, 0).unwrap();
        assert!(vr2.mean_cosine > 0.965, "overlay repack cos={}", vr2.mean_cosine);
        let _ = fs::remove_dir_all(&tmp);
    }
}
