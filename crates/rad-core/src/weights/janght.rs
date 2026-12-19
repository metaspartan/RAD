use anyhow::{anyhow, Result};
use crate::weights::dequant;
use crate::weights::weightdojo_fmt::f32_to_fp8_e4m3;

pub const JANGT_MASK: u32 = 0x8fff_8fff;
pub const JANGT_ORB: u32 = 0x3000_3000;

#[derive(Debug, Clone, Copy)]
pub struct JangtRateInfo {
    pub bits_x2: u32,
    pub step_bits: u32,
    pub sh1: u32,
    pub sh2: u32,
    pub sh3: u32,
    pub mult: u32,
    pub mu0_bits: u32,
    pub mu1_bits: u32,
    pub inv_sd0_bits: u32,
    pub inv_sd1_bits: u32,
}

pub const JANGT_RATES: [JangtRateInfo; 5] = [
    JangtRateInfo {
        bits_x2: 2,
        step_bits: 8,
        sh1: 2,
        sh2: 4,
        sh3: 6,
        mult: 590_428_815,
        mu0_bits: 975_997_952,
        mu1_bits: 973_625_856,
        inv_sd0_bits: 1_066_498_029,
        inv_sd1_bits: 1_066_470_590,
    },
    JangtRateInfo {
        bits_x2: 3,
        step_bits: 12,
        sh1: 2,
        sh2: 6,
        sh3: 8,
        mult: 2_124_823_417,
        mu0_bits: 3_104_522_240,
        mu1_bits: 972_209_152,
        inv_sd0_bits: 1_066_498_020,
        inv_sd1_bits: 1_066_437_080,
    },
    JangtRateInfo {
        bits_x2: 4,
        step_bits: 16,
        sh1: 4,
        sh2: 8,
        sh3: 12,
        mult: 636_231_159,
        mu0_bits: 3_137_594_880,
        mu1_bits: 3_158_043_328,
        inv_sd0_bits: 1_066_498_050,
        inv_sd1_bits: 1_066_506_414,
    },
    JangtRateInfo {
        bits_x2: 5,
        step_bits: 20,
        sh1: 4,
        sh2: 10,
        sh3: 14,
        mult: 636_231_159,
        mu0_bits: 3_137_594_880,
        mu1_bits: 3_158_043_328,
        inv_sd0_bits: 1_066_498_050,
        inv_sd1_bits: 1_066_506_414,
    },
    JangtRateInfo {
        bits_x2: 6,
        step_bits: 24,
        sh1: 6,
        sh2: 12,
        sh3: 18,
        mult: 668_265_263,
        mu0_bits: 3_089_367_040,
        mu1_bits: 983_143_936,
        inv_sd0_bits: 1_066_498_020,
        inv_sd1_bits: 1_066_489_146,
    },
];

pub const JANGH_ALPHA: [f64; 5] = [
    0.0,
    0.0,
    0.892_999_999_999_999_9,
    0.471_249_999_999_999_95,
    0.240_5,
];

pub const JANGH_BETA: [f64; 5] = [
    0.0,
    0.0,
    0.050_65,
    0.011_599_999_999_999_997,
    0.002_100_000_000_000_002,
];

#[inline]
pub fn jangt_rate(bits_x2: u32) -> Result<&'static JangtRateInfo> {
    if (2..=6).contains(&bits_x2) {
        Ok(&JANGT_RATES[(bits_x2 - 2) as usize])
    } else {
        Err(anyhow!("unsupported JANGT bits_x2={bits_x2} (expected 2..=6)"))
    }
}

#[inline]
pub fn jangt_bit_offset(t: usize, bits_x2: u32) -> usize {
    let bx = bits_x2 as usize;
    t * bx - if (bx & 1) != 0 { t & 1 } else { 0 }
}

#[inline]
pub fn jangt_words_for_k(k: usize, bits_x2: u32) -> usize {
    let t_last = (k / 2).saturating_sub(1);
    let off = jangt_bit_offset(t_last, bits_x2);
    ((off + 12 + 31) / 32) + 1
}

pub fn jangt_infer_bits_x2(k: usize, words: usize) -> Option<u32> {
    for b2 in 2..=6u32 {
        if jangt_words_for_k(k, b2) == words {
            return Some(b2);
        }
    }
    None
}

pub fn jangh_levels(bits: u32) -> Result<Vec<f32>> {
    if !(2..=4).contains(&bits) {
        return Err(anyhow!("unsupported JANGH bits={bits} (expected 2, 3, or 4)"));
    }
    let n = 1usize << bits;
    let half = 0.5 * ((n - 1) as f64);
    let alpha = JANGH_ALPHA[bits as usize];
    let beta = JANGH_BETA[bits as usize];
    let mut out = Vec::with_capacity(n);
    for q in 0..n {
        let u = (q as f64) - half;
        out.push((u * (alpha + beta * u * u)) as f32);
    }
    Ok(out)
}

pub fn fwht_inplace(v: &mut [f32], blk: usize) {
    let inv = 1.0f32 / (blk as f32).sqrt();
    let mut base = 0usize;
    while base + blk <= v.len() {
        let mut len = 1usize;
        while len < blk {
            let step = len << 1;
            let mut i = 0usize;
            while i < blk {
                for j in 0..len {
                    let a = v[base + i + j];
                    let b = v[base + i + j + len];
                    v[base + i + j] = a + b;
                    v[base + i + j + len] = a - b;
                }
                i += step;
            }
            len <<= 1;
        }
        for i in 0..blk {
            v[base + i] *= inv;
        }
        base += blk;
    }
}

#[inline]
pub fn jangt_decode_pair(state12: u32, r: &JangtRateInfo) -> (f32, f32) {
    let pat = (state12.wrapping_mul(r.mult) & JANGT_MASK) | JANGT_ORB;
    let w0_raw = dequant::f16_to_f32((pat & 0xffff) as u16);
    let w1_raw = dequant::f16_to_f32((pat >> 16) as u16);
    let mu0 = f32::from_bits(r.mu0_bits);
    let mu1 = f32::from_bits(r.mu1_bits);
    let isd0 = f32::from_bits(r.inv_sd0_bits);
    let isd1 = f32::from_bits(r.inv_sd1_bits);
    ((w0_raw - mu0) * isd0, (w1_raw - mu1) * isd1)
}

pub fn build_jangt_lut(bits_x2: u32) -> Result<Vec<(f32, f32)>> {
    let r = jangt_rate(bits_x2)?;
    let mut lut = Vec::with_capacity(4096);
    for s in 0..4096u32 {
        lut.push(jangt_decode_pair(s, r));
    }
    Ok(lut)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn deterministic_su(seed: u64, k: usize) -> Vec<f32> {
    let mut su = Vec::with_capacity(k);
    for i in 0..k {
        su.push(if (splitmix64(seed.wrapping_add(i as u64)) & 1) == 0 { 1.0f32 } else { -1.0f32 });
    }
    su
}

fn jangt_step_delta(t: usize, bits_x2: u32) -> usize {
    if t == 0 {
        return 12;
    }
    jangt_bit_offset(t, bits_x2) - jangt_bit_offset(t - 1, bits_x2)
}

fn encode_jangt_row_viterbi(
    target: &[f32],
    bits_x2: u32,
    lut: &[(f32, f32)],
    beam_width: usize,
    out_words: &mut [u32],
) -> f32 {
    let k = target.len();
    let n_steps = k / 2;
    let beam = beam_width.clamp(8, 256);
    out_words.fill(0);

    let mut ss = 0.0f64;
    for &v in target {
        ss += (v as f64) * (v as f64);
    }
    let rms = (ss / (k.max(1) as f64)).sqrt() as f32;
    if rms <= 1e-12 {
        return 0.0f32;
    }
    let inv_rms = 1.0f32 / rms;

    let mut init_cands: Vec<(u32, f32)> = Vec::with_capacity(4096);
    let t0_0 = target[0] * inv_rms;
    let t0_1 = target[1] * inv_rms;
    for s in 0..4096u32 {
        let (a, b) = lut[s as usize];
        let d0 = a - t0_0;
        let d1 = b - t0_1;
        init_cands.push((s, d0 * d0 + d1 * d1));
    }
    if init_cands.len() > beam {
        init_cands.select_nth_unstable_by(beam, |a, b| a.1.total_cmp(&b.1));
        init_cands.truncate(beam);
    }

    let mut bp_prev = vec![0u16; n_steps * beam];
    let mut bp_newbits = vec![0u16; n_steps * beam];
    let mut cur_states = init_cands;
    let mut next_cands: Vec<(u32, f32, u16, u16)> = Vec::with_capacity(beam * 64);

    for t in 1..n_steps {
        let delta = jangt_step_delta(t, bits_x2);
        let n_edges = 1usize << delta;
        let shift_new = 12 - delta;
        let tgt0 = target[2 * t] * inv_rms;
        let tgt1 = target[2 * t + 1] * inv_rms;
        next_cands.clear();
        for (p_idx, &(st, cost)) in cur_states.iter().enumerate() {
            let base_st = st >> delta;
            for edge in 0..n_edges {
                let ns = base_st | ((edge as u32) << shift_new);
                let (a, b) = lut[ns as usize];
                let d0 = a - tgt0;
                let d1 = b - tgt1;
                next_cands.push((ns, cost + d0 * d0 + d1 * d1, p_idx as u16, edge as u16));
            }
        }
        if next_cands.len() > beam {
            next_cands.select_nth_unstable_by(beam, |a, b| a.1.total_cmp(&b.1));
            next_cands.truncate(beam);
        }
        cur_states.clear();
        let row_off = t * beam;
        for (ni, &(ns, nc, pi, ed)) in next_cands.iter().enumerate() {
            bp_prev[row_off + ni] = pi;
            bp_newbits[row_off + ni] = ed;
            cur_states.push((ns, nc));
        }
    }

    let mut best_idx = 0usize;
    let mut best_cost = f32::INFINITY;
    for (i, &(_, c)) in cur_states.iter().enumerate() {
        if c < best_cost {
            best_cost = c;
            best_idx = i;
        }
    }

    let mut edges = vec![0u16; n_steps];
    let mut idx = best_idx;
    for t in (1..n_steps).rev() {
        edges[t] = bp_newbits[t * beam + idx];
        idx = bp_prev[t * beam + idx] as usize;
    }

    let mut states = vec![0u32; n_steps];
    let mut st0_candidates: Vec<(u32, f32)> = Vec::with_capacity(4096);
    for s in 0..4096u32 {
        let (a, b) = lut[s as usize];
        let d0 = a - t0_0;
        let d1 = b - t0_1;
        st0_candidates.push((s, d0 * d0 + d1 * d1));
    }
    if st0_candidates.len() > beam {
        st0_candidates.select_nth_unstable_by(beam, |a, b| a.1.total_cmp(&b.1));
        st0_candidates.truncate(beam);
    }
    let st0 = st0_candidates[idx].0;

    let set_bits = |words: &mut [u32], bit_pos: usize, val: u32, nbits: usize| {
        for b in 0..nbits {
            if ((val >> b) & 1) != 0 {
                let p = bit_pos + b;
                words[p >> 5] |= 1u32 << (p & 31);
            }
        }
    };

    set_bits(out_words, 0, st0, 12);
    let mut cur_bit = 12usize;
    let mut st_cur = st0;
    states[0] = st0;
    for t in 1..n_steps {
        let delta = jangt_step_delta(t, bits_x2);
        let ed = edges[t] as u32;
        set_bits(out_words, cur_bit, ed, delta);
        cur_bit += delta;
        st_cur = (st_cur >> delta) | (ed << (12 - delta));
        states[t] = st_cur;
    }

    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for t in 0..n_steps {
        let (a, b) = lut[states[t] as usize];
        num += (target[2 * t] as f64) * (a as f64) + (target[2 * t + 1] as f64) * (b as f64);
        den += (a as f64) * (a as f64) + (b as f64) * (b as f64);
    }
    if den > 1e-12 {
        (num / den) as f32
    } else {
        rms
    }
}

#[derive(Debug, Clone)]
pub struct EncodedJangtMatrix {
    pub jt_packed: Vec<u8>,
    pub jt_scale: Vec<u8>,
    pub jt_su: Vec<u8>,
    pub jt_ocol: Vec<u8>,
    pub jt_wout: Vec<u8>,
    pub n: usize,
    pub k: usize,
    pub words: usize,
    pub bits_x2: u32,
    pub n_out: usize,
    pub cosine: f64,
}

pub fn quantize_matrix_jangt(
    w_nk: &[f32],
    n: usize,
    k: usize,
    bits_x2: u32,
    n_out: usize,
    beam_width: usize,
    seed: u64,
    threads: usize,
) -> Result<EncodedJangtMatrix> {
    if (k % 128) != 0 {
        return Err(anyhow!("JANGT requires k multiple of 128, got k={k}"));
    }
    if w_nk.len() != n * k {
        return Err(anyhow!("JANGT weight len {} != {}*{}", w_nk.len(), n, k));
    }
    let lut = build_jangt_lut(bits_x2)?;
    let words = jangt_words_for_k(k, bits_x2);
    let su = deterministic_su(seed, k);
    let actual_out = n_out.min(k / 16);

    let mut ocol = vec![-1i32; actual_out];
    let mut is_out = vec![false; k];
    if actual_out > 0 {
        let mut col_e: Vec<(usize, f64)> = (0..k)
            .map(|c| {
                let mut e = 0.0f64;
                for r in 0..n {
                    let v = w_nk[r * k + c] as f64;
                    e += v * v;
                }
                (c, e)
            })
            .collect();
        col_e.sort_by(|a, b| b.1.total_cmp(&a.1));
        for oj in 0..actual_out {
            let c = col_e[oj].0;
            ocol[oj] = c as i32;
            is_out[c] = true;
        }
    }

    let mut packed_u32 = vec![0u32; n * words];
    let mut scales_f32 = vec![0.0f32; n];
    let mut wout_f16 = vec![0u16; n * actual_out];

    let n_threads = threads.clamp(1, 32).min(n.max(1));
    let rows_per_t = (n + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        let mut p_rem = packed_u32.as_mut_slice();
        let mut sc_rem = scales_f32.as_mut_slice();
        let mut wo_rem = wout_f16.as_mut_slice();
        for t in 0..n_threads {
            let r0 = t * rows_per_t;
            if r0 >= n {
                break;
            }
            let cnt = (n - r0).min(rows_per_t);
            let (p_chunk, p_rest) = p_rem.split_at_mut(cnt * words);
            let (sc_chunk, sc_rest) = sc_rem.split_at_mut(cnt);
            let (wo_chunk, wo_rest) = wo_rem.split_at_mut(cnt * actual_out);
            p_rem = p_rest;
            sc_rem = sc_rest;
            wo_rem = wo_rest;
            let su_ref = &su;
            let is_out_ref = &is_out;
            let ocol_ref = &ocol;
            let lut_ref = &lut;
            s.spawn(move || {
                let mut row_rot = vec![0.0f32; k];
                for lr in 0..cnt {
                    let gr = r0 + lr;
                    let src = &w_nk[gr * k..(gr + 1) * k];
                    for oj in 0..actual_out {
                        let c = ocol_ref[oj] as usize;
                        wo_chunk[lr * actual_out + oj] = dequant::f32_to_f16(src[c]);
                    }
                    for c in 0..k {
                        row_rot[c] = if is_out_ref[c] { 0.0f32 } else { src[c] * su_ref[c] };
                    }
                    fwht_inplace(&mut row_rot, 128);
                    sc_chunk[lr] = encode_jangt_row_viterbi(
                        &row_rot,
                        bits_x2,
                        lut_ref,
                        beam_width,
                        &mut p_chunk[lr * words..(lr + 1) * words],
                    );
                }
            });
        }
    });

    let mut jt_packed = Vec::with_capacity(packed_u32.len() * 4);
    for w in &packed_u32 {
        jt_packed.extend_from_slice(&w.to_le_bytes());
    }
    let mut jt_scale = Vec::with_capacity(scales_f32.len() * 4);
    for sc in &scales_f32 {
        jt_scale.extend_from_slice(&sc.to_le_bytes());
    }
    let mut jt_su = Vec::with_capacity(su.len() * 4);
    for v in &su {
        jt_su.extend_from_slice(&v.to_le_bytes());
    }
    let mut jt_ocol = Vec::with_capacity(ocol.len() * 4);
    for c in &ocol {
        jt_ocol.extend_from_slice(&c.to_le_bytes());
    }
    let mut jt_wout = Vec::with_capacity(wout_f16.len() * 2);
    for h in &wout_f16 {
        jt_wout.extend_from_slice(&h.to_le_bytes());
    }

    let dq = decode_jangt_matrix_f32(
        &jt_packed,
        &jt_scale,
        &jt_su,
        None,
        if actual_out > 0 { Some(&jt_ocol) } else { None },
        if actual_out > 0 { Some(&jt_wout) } else { None },
        n,
        k,
        words,
        bits_x2,
        actual_out,
    )?;
    let cos = cosine_slice(w_nk, &dq);

    Ok(EncodedJangtMatrix {
        jt_packed,
        jt_scale,
        jt_su,
        jt_ocol,
        jt_wout,
        n,
        k,
        words,
        bits_x2,
        n_out: actual_out,
        cosine: cos,
    })
}

pub fn decode_jangt_matrix_f32(
    jt_packed: &[u8],
    jt_scale: &[u8],
    jt_su: &[u8],
    jt_cs: Option<&[u8]>,
    jt_ocol: Option<&[u8]>,
    jt_wout: Option<&[u8]>,
    n: usize,
    k: usize,
    words: usize,
    bits_x2: u32,
    n_out: usize,
) -> Result<Vec<f32>> {
    let r = jangt_rate(bits_x2)?;
    let su: Vec<f32> = jt_su
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if su.len() < k {
        return Err(anyhow!("jt_su too short: {} < {k}", su.len()));
    }
    let cs: Option<Vec<f32>> = jt_cs.map(|buf| {
        buf.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    });
    let ocol: Vec<i32> = match jt_ocol {
        Some(buf) if n_out > 0 => buf
            .chunks_exact(4)
            .take(n_out)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        _ => Vec::new(),
    };
    let mut is_out = vec![false; k];
    for &c in &ocol {
        if c >= 0 && (c as usize) < k {
            is_out[c as usize] = true;
        }
    }
    let mut out = vec![0.0f32; n * k];
    let n_steps = k / 2;
    let mut row_rot = vec![0.0f32; k];
    for row in 0..n {
        let sc = f32::from_le_bytes([
            jt_scale[row * 4],
            jt_scale[row * 4 + 1],
            jt_scale[row * 4 + 2],
            jt_scale[row * 4 + 3],
        ]);
        let p_base = row * words * 4;
        for t in 0..n_steps {
            let bit = jangt_bit_offset(t, bits_x2);
            let wi = bit >> 5;
            let sh = bit & 31;
            let w0 = u32::from_le_bytes([
                jt_packed[p_base + wi * 4],
                jt_packed[p_base + wi * 4 + 1],
                jt_packed[p_base + wi * 4 + 2],
                jt_packed[p_base + wi * 4 + 3],
            ]);
            let mut st = w0 >> sh;
            if sh + 12 > 32 && wi + 1 < words {
                let w1 = u32::from_le_bytes([
                    jt_packed[p_base + (wi + 1) * 4],
                    jt_packed[p_base + (wi + 1) * 4 + 1],
                    jt_packed[p_base + (wi + 1) * 4 + 2],
                    jt_packed[p_base + (wi + 1) * 4 + 3],
                ]);
                st |= w1 << (32 - sh);
            }
            let (a, b) = jangt_decode_pair(st & 4095, r);
            row_rot[2 * t] = a * sc;
            row_rot[2 * t + 1] = b * sc;
        }
        fwht_inplace(&mut row_rot, 128);
        let dst = &mut out[row * k..(row + 1) * k];
        for c in 0..k {
            if is_out[c] {
                dst[c] = 0.0f32;
            } else {
                let mult = su[c] * cs.as_ref().map(|v| v[c]).unwrap_or(1.0f32);
                dst[c] = row_rot[c] * mult;
            }
        }
        if let Some(wout) = jt_wout {
            for (oj, &col) in ocol.iter().enumerate() {
                if col >= 0 && (col as usize) < k {
                    let off = (row * n_out + oj) * 2;
                    let h = u16::from_le_bytes([wout[off], wout[off + 1]]);
                    dst[col as usize] += dequant::f16_to_f32(h);
                }
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct EncodedJanghMatrix {
    pub tq2_packed: Vec<u8>,
    pub tq2_scales: Vec<u8>,
    pub n: usize,
    pub k: usize,
    pub words: usize,
    pub bits: u32,
    pub cosine: f64,
}

pub fn quantize_matrix_jangh(
    w_nk: &[f32],
    n: usize,
    k: usize,
    bits: u32,
    threads: usize,
) -> Result<EncodedJanghMatrix> {
    if (k % 32) != 0 {
        return Err(anyhow!("JANGH requires k multiple of 32, got k={k}"));
    }
    if w_nk.len() != n * k {
        return Err(anyhow!("JANGH weight len {} != {}*{}", w_nk.len(), n, k));
    }
    let levels = jangh_levels(bits)?;
    let words = (k * (bits as usize)) / 32;
    let mut packed_u32 = vec![0u32; n * words];
    let mut scales_f16 = vec![0u16; n];
    let n_threads = threads.clamp(1, 32).min(n.max(1));
    let rows_per_t = (n + n_threads - 1) / n_threads;

    std::thread::scope(|s| {
        let mut p_rem = packed_u32.as_mut_slice();
        let mut sc_rem = scales_f16.as_mut_slice();
        for t in 0..n_threads {
            let r0 = t * rows_per_t;
            if r0 >= n {
                break;
            }
            let cnt = (n - r0).min(rows_per_t);
            let (p_chunk, p_rest) = p_rem.split_at_mut(cnt * words);
            let (sc_chunk, sc_rest) = sc_rem.split_at_mut(cnt);
            p_rem = p_rest;
            sc_rem = sc_rest;
            let lv_ref = &levels;
            s.spawn(move || {
                let mut row_rot = vec![0.0f32; k];
                let mut q_idx = vec![0u32; k];
                for lr in 0..cnt {
                    let gr = r0 + lr;
                    row_rot.copy_from_slice(&w_nk[gr * k..(gr + 1) * k]);
                    fwht_inplace(&mut row_rot, 32);
                    let mut ss = 0.0f64;
                    for &v in &row_rot {
                        ss += (v as f64) * (v as f64);
                    }
                    let mut sc = (ss / (k as f64)).sqrt() as f32;
                    if sc <= 1e-12 {
                        sc_chunk[lr] = 0;
                        continue;
                    }
                    for _ in 0..3 {
                        let inv = 1.0f32 / sc;
                        let mut num = 0.0f64;
                        let mut den = 0.0f64;
                        for c in 0..k {
                            let x = row_rot[c] * inv;
                            let mut best_q = 0u32;
                            let mut best_d = (x - lv_ref[0]).abs();
                            for (qi, &lv) in lv_ref.iter().enumerate().skip(1) {
                                let d = (x - lv).abs();
                                if d < best_d {
                                    best_d = d;
                                    best_q = qi as u32;
                                }
                            }
                            q_idx[c] = best_q;
                            let qv = lv_ref[best_q as usize] as f64;
                            num += (row_rot[c] as f64) * qv;
                            den += qv * qv;
                        }
                        if den > 1e-12 {
                            sc = (num / den) as f32;
                        }
                    }
                    let sc_h = dequant::f32_to_f16(sc);
                    let sc_q = dequant::f16_to_f32(sc_h);
                    sc_chunk[lr] = sc_h;
                    let inv = if sc_q.abs() > 1e-12 { 1.0f32 / sc_q } else { 0.0f32 };
                    let dst = &mut p_chunk[lr * words..(lr + 1) * words];
                    dst.fill(0);
                    for c in 0..k {
                        let x = row_rot[c] * inv;
                        let mut best_q = 0u32;
                        let mut best_d = (x - lv_ref[0]).abs();
                        for (qi, &lv) in lv_ref.iter().enumerate().skip(1) {
                            let d = (x - lv).abs();
                            if d < best_d {
                                best_d = d;
                                best_q = qi as u32;
                            }
                        }
                        let bit = c * (bits as usize);
                        let wi = bit >> 5;
                        let sh = bit & 31;
                        dst[wi] |= best_q << sh;
                        if sh + (bits as usize) > 32 && wi + 1 < words {
                            dst[wi + 1] |= best_q >> (32 - sh);
                        }
                    }
                }
            });
        }
    });

    let mut tq2_packed = Vec::with_capacity(packed_u32.len() * 4);
    for w in &packed_u32 {
        tq2_packed.extend_from_slice(&w.to_le_bytes());
    }
    let mut tq2_scales = Vec::with_capacity(scales_f16.len() * 2);
    for h in &scales_f16 {
        tq2_scales.extend_from_slice(&h.to_le_bytes());
    }

    let dq = decode_jangh_matrix_f32(&tq2_packed, &tq2_scales, n, k, bits)?;
    let cos = cosine_slice(w_nk, &dq);

    Ok(EncodedJanghMatrix {
        tq2_packed,
        tq2_scales,
        n,
        k,
        words,
        bits,
        cosine: cos,
    })
}

pub fn decode_jangh_matrix_f32(
    tq2_packed: &[u8],
    tq2_scales: &[u8],
    n: usize,
    k: usize,
    bits: u32,
) -> Result<Vec<f32>> {
    let levels = jangh_levels(bits)?;
    let words = (k * (bits as usize)) / 32;
    let mask = (1u32 << bits) - 1;
    let mut out = vec![0.0f32; n * k];
    let mut row_rot = vec![0.0f32; k];
    for row in 0..n {
        let sc = dequant::f16_to_f32(u16::from_le_bytes([
            tq2_scales[row * 2],
            tq2_scales[row * 2 + 1],
        ]));
        let p_base = row * words * 4;
        for c in 0..k {
            let bit = c * (bits as usize);
            let wi = bit >> 5;
            let sh = bit & 31;
            let w0 = u32::from_le_bytes([
                tq2_packed[p_base + wi * 4],
                tq2_packed[p_base + wi * 4 + 1],
                tq2_packed[p_base + wi * 4 + 2],
                tq2_packed[p_base + wi * 4 + 3],
            ]);
            let mut q = w0 >> sh;
            if sh + (bits as usize) > 32 && wi + 1 < words {
                let w1 = u32::from_le_bytes([
                    tq2_packed[p_base + (wi + 1) * 4],
                    tq2_packed[p_base + (wi + 1) * 4 + 1],
                    tq2_packed[p_base + (wi + 1) * 4 + 2],
                    tq2_packed[p_base + (wi + 1) * 4 + 3],
                ]);
                q |= w1 << (32 - sh);
            }
            row_rot[c] = levels[(q & mask) as usize] * sc;
        }
        fwht_inplace(&mut row_rot, 32);
        out[row * k..(row + 1) * k].copy_from_slice(&row_rot);
    }
    Ok(out)
}

pub fn quantize_matrix_affine_g64(
    w_nk: &[f32],
    n: usize,
    k: usize,
    bits: u32,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if bits != 6 && bits != 8 {
        return Err(anyhow!("JANGHT affine supports bits=6 or 8, got {bits}"));
    }
    if (k % 64) != 0 {
        return Err(anyhow!("JANGHT affine requires k multiple of 64, got {k}"));
    }
    let qmax = ((1u32 << bits) - 1) as f32;
    let row_words = (k * (bits as usize)) / 32;
    let groups = k / 64;
    let mut w_u32 = vec![0u32; n * row_words];
    let mut sc_bf16 = Vec::with_capacity(n * groups * 2);
    let mut bi_bf16 = Vec::with_capacity(n * groups * 2);

    for r in 0..n {
        let src = &w_nk[r * k..(r + 1) * k];
        let dst = &mut w_u32[r * row_words..(r + 1) * row_words];
        for g in 0..groups {
            let grp = &src[g * 64..(g + 1) * 64];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in grp {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let raw_sc = if mx > mn { (mx - mn) / qmax } else { 0.0f32 };
            let sh = dequant::f32_to_bf16(raw_sc);
            let bh = dequant::f32_to_bf16(mn);
            let sq = f32::from_bits((sh as u32) << 16);
            let bq = f32::from_bits((bh as u32) << 16);
            sc_bf16.extend_from_slice(&sh.to_le_bytes());
            bi_bf16.extend_from_slice(&bh.to_le_bytes());
            let inv = if sq > 0.0f32 { 1.0f32 / sq } else { 0.0f32 };
            for i in 0..64 {
                let col = g * 64 + i;
                let q = ((grp[i] - bq) * inv).round().clamp(0.0, qmax) as u32;
                let bit = col * (bits as usize);
                let wi = bit >> 5;
                let sh_b = bit & 31;
                dst[wi] |= q << sh_b;
                if sh_b + (bits as usize) > 32 && wi + 1 < row_words {
                    dst[wi + 1] |= q >> (32 - sh_b);
                }
            }
        }
    }

    let mut w_bytes = Vec::with_capacity(w_u32.len() * 4);
    for w in &w_u32 {
        w_bytes.extend_from_slice(&w.to_le_bytes());
    }
    Ok((w_bytes, sc_bf16, bi_bf16))
}

pub fn decode_affine_g64_to_f32(
    w_bytes: &[u8],
    sc_bf16: &[u8],
    bi_bf16: &[u8],
    n: usize,
    k: usize,
    bits: u32,
) -> Vec<f32> {
    let row_words = (k * (bits as usize)) / 32;
    let groups = k / 64;
    let mask = (1u32 << bits) - 1;
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        let w_base = r * row_words * 4;
        for g in 0..groups {
            let so = (r * groups + g) * 2;
            let s = f32::from_bits((u16::from_le_bytes([sc_bf16[so], sc_bf16[so + 1]]) as u32) << 16);
            let b = f32::from_bits((u16::from_le_bytes([bi_bf16[so], bi_bf16[so + 1]]) as u32) << 16);
            for i in 0..64 {
                let col = g * 64 + i;
                let bit = col * (bits as usize);
                let wi = bit >> 5;
                let sh = bit & 31;
                let w0 = u32::from_le_bytes([
                    w_bytes[w_base + wi * 4],
                    w_bytes[w_base + wi * 4 + 1],
                    w_bytes[w_base + wi * 4 + 2],
                    w_bytes[w_base + wi * 4 + 3],
                ]);
                let mut q = w0 >> sh;
                if sh + (bits as usize) > 32 && wi + 1 < row_words {
                    let w1 = u32::from_le_bytes([
                        w_bytes[w_base + (wi + 1) * 4],
                        w_bytes[w_base + (wi + 1) * 4 + 1],
                        w_bytes[w_base + (wi + 1) * 4 + 2],
                        w_bytes[w_base + (wi + 1) * 4 + 3],
                    ]);
                    q |= w1 << (32 - sh);
                }
                out[r * k + col] = ((q & mask) as f32).mul_add(s, b);
            }
        }
    }
    out
}

pub fn quantize_matrix_mxfp8_vec32(w_nk: &[f32], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if (k % 32) != 0 {
        return Err(anyhow!("MXFP8 VEC32 requires k multiple of 32, got k={k}"));
    }
    let nb_k = k / 32;
    let mut w_out = vec![0u8; n * k];
    let mut sc_out = vec![255u8; n * nb_k];
    for r in 0..n {
        for kb in 0..nb_k {
            let base = r * k + kb * 32;
            let mut amax = 0.0f32;
            for c in 0..32 {
                let a = w_nk[base + c].abs();
                if a > amax {
                    amax = a;
                }
            }
            if amax == 0.0f32 {
                sc_out[r * nb_k + kb] = 255u8;
                continue;
            }
            let needed = amax / 448.0f32;
            let nb = needed.to_bits();
            let mut e = ((nb >> 23) & 0xff) as i32;
            if (nb & 0x7fffff) != 0 {
                e += 1;
            }
            let ec = e.clamp(1, 254) as u8;
            let scale = f32::from_bits((ec as u32) << 23);
            let inv = 1.0f32 / scale;
            sc_out[r * nb_k + kb] = ec;
            for c in 0..32 {
                w_out[base + c] = f32_to_fp8_e4m3(w_nk[base + c] * inv);
            }
        }
    }
    Ok((w_out, sc_out))
}

pub fn decode_mxfp8_vec32_to_f32(w_e4m3: &[u8], sc_u8: &[u8], n: usize, k: usize) -> Vec<f32> {
    let nb_k = k / 32;
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        for kb in 0..nb_k {
            let ec = sc_u8[r * nb_k + kb];
            let scale = if ec == 255u8 {
                0.0f32
            } else if ec == 0u8 {
                f32::from_bits(0x0040_0000)
            } else {
                f32::from_bits((ec as u32) << 23)
            };
            let base = r * k + kb * 32;
            for c in 0..32 {
                out[base + c] = decode_e4m3(w_e4m3[base + c]) * scale;
            }
        }
    }
    out
}

#[inline]
fn decode_e4m3(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let man = b & 0x07;
    if exp == 15 && man == 7 {
        0.0f32
    } else if exp == 0 {
        sign * ((man as f32) / 8.0f32) * 0.015_625f32
    } else {
        sign * (1.0f32 + (man as f32) / 8.0f32) * 2.0f32.powi((exp as i32) - 7)
    }
}

#[inline]
fn cosine_slice(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / ((na * nb).sqrt().max(1e-12))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JanghtProjPlan {
    Jangt(u32),
    Jangh(u32),
    MxFp8,
    Affine(u32),
}

pub fn plan_janght_tensor(
    name: &str,
    layer_idx: Option<usize>,
    is_janght14: bool,
    default_bits: f32,
) -> JanghtProjPlan {
    let is_embed = name == "embed.weight" || name.contains("embed_tokens");
    let is_head = name == "head.weight" || name.ends_with("lm_head.weight") || name == "output.weight";
    let is_vision = name.starts_with("vision.") || name.starts_with("aligner.");
    if is_embed || is_head {
        return JanghtProjPlan::Affine(if is_janght14 { 6 } else { 8 });
    }
    if is_vision {
        return JanghtProjPlan::Affine(6);
    }
    let is_expert = name.contains(".experts.") || name.contains("_exps.");
    let is_down = name.contains("down_proj") || name.contains(".w2.");
    if is_expert {
        if is_janght14 {
            let l = layer_idx.unwrap_or(0);
            if is_down {
                if matches!(l, 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9 | 10 | 11) {
                    JanghtProjPlan::Jangh(2)
                } else if l <= 30 {
                    JanghtProjPlan::Jangt(3)
                } else {
                    JanghtProjPlan::Jangt(2)
                }
            } else if l <= 11 {
                JanghtProjPlan::Jangt(3)
            } else {
                JanghtProjPlan::Jangt(2)
            }
        } else {
            let l = layer_idx.unwrap_or(0);
            if is_down {
                if matches!(l, 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 20 | 24 | 25 | 26 | 28) {
                    JanghtProjPlan::Jangh(4)
                } else if matches!(l, 0 | 4 | 31) {
                    JanghtProjPlan::Jangh(3)
                } else if l == 39 {
                    JanghtProjPlan::Jangh(2)
                } else if matches!(l, 34 | 35) {
                    JanghtProjPlan::Jangt(5)
                } else if matches!(l, 37 | 38) {
                    JanghtProjPlan::Jangt(3)
                } else {
                    JanghtProjPlan::Jangt(6)
                }
            } else if matches!(l, 7..=14 | 16..=18 | 25 | 26) {
                JanghtProjPlan::Jangt(6)
            } else if l == 37 {
                JanghtProjPlan::Jangt(2)
            } else if matches!(l, 0 | 38) {
                JanghtProjPlan::Jangt(3)
            } else if l == 39 {
                JanghtProjPlan::Jangt(4)
            } else {
                let bx = ((default_bits * 2.0).round() as u32).clamp(2, 6);
                JanghtProjPlan::Jangt(bx.min(5))
            }
        }
    } else if name.contains("mlp.down_proj") || name.contains("mlp.gate_proj") || name.contains("mlp.up_proj") {
        if is_down {
            JanghtProjPlan::Jangh(if is_janght14 { 2 } else { 4 })
        } else {
            JanghtProjPlan::Jangt(if is_janght14 { 3 } else { 5 })
        }
    } else {
        JanghtProjPlan::MxFp8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_weights(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(n * k);
        let mut s = seed;
        for r in 0..n {
            for c in 0..k {
                s = splitmix64(s);
                let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
                let mut v = ((u - 0.5) * 2.0) as f32 * 0.05;
                if c == 7 || c == 73 {
                    v *= 4.0;
                }
                if r == 0 && c == 0 {
                    v += 0.01;
                }
                out.push(v);
            }
        }
        out
    }

    #[test]
    fn jangt_all_rates_roundtrip_accuracy() {
        let n = 32usize;
        let k = 256usize;
        let w = synth_weights(n, k, 991214);
        let min_cos = [(2u32, 0.72), (3u32, 0.84), (4u32, 0.90), (5u32, 0.94), (6u32, 0.96)];
        for (b2, thresh) in min_cos {
            let enc = quantize_matrix_jangt(&w, n, k, b2, 2, 16, 1214 + b2 as u64, 2).unwrap();
            assert_eq!(enc.words, jangt_words_for_k(k, b2));
            assert_eq!(jangt_infer_bits_x2(k, enc.words), Some(b2));
            assert!(
                enc.cosine >= thresh,
                "JANGT bits_x2={b2} cos={:.4} < {thresh}",
                enc.cosine
            );
        }
    }

    #[test]
    fn jangh_all_rates_roundtrip_accuracy() {
        let n = 32usize;
        let k = 256usize;
        let w = synth_weights(n, k, 771214);
        for (bits, thresh) in [(2u32, 0.92), (3u32, 0.975), (4u32, 0.993)] {
            let enc = quantize_matrix_jangh(&w, n, k, bits, 2).unwrap();
            assert!(
                enc.cosine >= thresh,
                "JANGH bits={bits} cos={:.4} < {thresh}",
                enc.cosine
            );
        }
    }

    #[test]
    fn affine6_affine8_and_mxfp8_roundtrip_accuracy() {
        let n = 32usize;
        let k = 256usize;
        let w = synth_weights(n, k, 551214);
        for (bits, thresh) in [(6u32, 0.999), (8u32, 0.9999)] {
            let (wq, sc, bi) = quantize_matrix_affine_g64(&w, n, k, bits).unwrap();
            let dq = decode_affine_g64_to_f32(&wq, &sc, &bi, n, k, bits);
            let cos = cosine_slice(&w, &dq);
            assert!(cos >= thresh, "affine{bits} cos={cos:.6} < {thresh}");
        }
        let (wm, sm) = quantize_matrix_mxfp8_vec32(&w, n, k).unwrap();
        let dqm = decode_mxfp8_vec32_to_f32(&wm, &sm, n, k);
        let cosm = cosine_slice(&w, &dqm);
        assert!(cosm >= 0.997, "mxfp8 cos={cosm:.6}");
    }
}
