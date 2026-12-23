use super::iq1_grid::IQ1S_GRID_U16;
use super::iq_grids::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
};

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub const FP4_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3ff;
        f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -24 {
        return sign;
    }
    if exp < -14 {
        let shift = (-14 - exp) as u32;
        let mant = (frac | 0x0080_0000) >> (shift + 13);
        return sign | (mant as u16);
    }
    let he = ((exp + 15) as u16) << 10;
    let hf = ((frac + 0x1000) >> 13) as u16;
    sign | he.wrapping_add(hf)
}

#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 15 && (b & 0x07) == 7 {
        return 0.0;
    }
    if exp == 0 {
        sign * (mant / 8.0) * (1.0 / 64.0)
    } else {
        sign * (1.0 + mant / 8.0) * (2.0f32).powi(exp - 7)
    }
}

#[inline]
pub fn quantize_32_to_q8_0(vals: &[f32; 32], dst: &mut [u8]) {
    let mut amax = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let d = amax / 127.0f32;
    let inv = if d > 0.0f32 { 1.0f32 / d } else { 0.0f32 };
    let dh = f32_to_f16(d).to_le_bytes();
    dst[0] = dh[0];
    dst[1] = dh[1];
    for i in 0..32 {
        let q = (vals[i] * inv).round().clamp(-127.0f32, 127.0f32) as i8;
        dst[2 + i] = q as u8;
    }
}

#[inline]
pub fn quantize_32_to_q4_0(vals: &[f32; 32], dst: &mut [u8]) {
    let mut amax = 0.0f32;
    let mut max_v = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > amax {
            amax = a;
            max_v = v;
        }
    }
    let d = max_v / -8.0f32;
    let inv = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
    let dh = f32_to_f16(d).to_le_bytes();
    dst[0] = dh[0];
    dst[1] = dh[1];
    for j in 0..16 {
        let q0 = ((vals[j] * inv + 8.5f32) as i32).clamp(0, 15) as u8;
        let q1 = ((vals[j + 16] * inv + 8.5f32) as i32).clamp(0, 15) as u8;
        dst[2 + j] = q0 | (q1 << 4);
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequant_block_to_f32(ggml_type: u32, blk: &[u8], out: &mut [f32]) {
    match ggml_type {
        0 => {
            out[0] = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        }
        1 => {
            out[0] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        }
        30 => {
            out[0] = bf16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        }
        43 => {
            out[0] = fp8_e4m3_to_f32(blk[0]);
        }
        2 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..18];
            for j in 0..16 {
                out[j] = d * (((qs[j] & 0x0f) as i32) - 8) as f32;
                out[j + 16] = d * (((qs[j] >> 4) as i32) - 8) as f32;
            }
        }
        3 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let qs = &blk[4..20];
            for j in 0..16 {
                out[j] = d * (qs[j] & 0x0f) as f32 + m;
                out[j + 16] = d * (qs[j] >> 4) as f32 + m;
            }
        }
        6 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            let qs = &blk[6..22];
            for j in 0..16 {
                let xh0 = (((qh >> j) & 1) << 4) as u8;
                let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                out[j] = d * ((((qs[j] & 0x0f) | xh0) as i32) - 16) as f32;
                out[j + 16] = d * ((((qs[j] >> 4) | xh1) as i32) - 16) as f32;
            }
        }
        7 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            let qs = &blk[8..24];
            for j in 0..16 {
                let xh0 = (((qh >> j) & 1) << 4) as u8;
                let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                out[j] = d * ((qs[j] & 0x0f) | xh0) as f32 + m;
                out[j + 16] = d * ((qs[j] >> 4) | xh1) as f32 + m;
            }
        }
        8 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32 {
                out[j] = d * (blk[2 + j] as i8) as f32;
            }
        }
        9 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32 {
                out[j] = d * (blk[4 + j] as i8) as f32;
            }
        }
        10 => {
            let sc = &blk[0..16];
            let qs = &blk[16..80];
            let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
            let mut is = 0usize;
            let mut oi = 0usize;
            for n in 0..2 {
                let q = &qs[n * 32..(n + 1) * 32];
                for shift in [0u8, 2, 4, 6] {
                    let s0 = sc[is];
                    let dl0 = d * (s0 & 0x0f) as f32;
                    let ml0 = dmin * (s0 >> 4) as f32;
                    is += 1;
                    for l in 0..16 {
                        out[oi] = dl0 * ((q[l] >> shift) & 3) as f32 - ml0;
                        oi += 1;
                    }
                    let s1 = sc[is];
                    let dl1 = d * (s1 & 0x0f) as f32;
                    let ml1 = dmin * (s1 >> 4) as f32;
                    is += 1;
                    for l in 0..16 {
                        out[oi] = dl1 * ((q[l + 16] >> shift) & 3) as f32 - ml1;
                        oi += 1;
                    }
                }
            }
        }
        11 => {
            let hm = &blk[0..32];
            let qs = &blk[32..96];
            let sc_raw = &blk[96..108];
            let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
            let a0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
            let a1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
            let a2 = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);
            let km1 = 0x0303_0303u32;
            let km2 = 0x0f0f_0f0fu32;
            let w0 = (a0 & km2) | (((a2 >> 0) & km1) << 4);
            let w1 = (a1 & km2) | (((a2 >> 2) & km1) << 4);
            let w2 = ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4);
            let w3 = ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4);
            let mut scales = [0i8; 16];
            for (wi, w) in [w0, w1, w2, w3].iter().enumerate() {
                let b = w.to_le_bytes();
                for j in 0..4 {
                    scales[wi * 4 + j] = (b[j] as i32 - 32) as i8;
                }
            }
            let mut is = 0usize;
            let mut oi = 0usize;
            let mut m: u8 = 1;
            for n in 0..2 {
                let q = &qs[n * 32..(n + 1) * 32];
                for shift in [0u8, 2, 4, 6] {
                    let dl0 = d_all * scales[is] as f32;
                    is += 1;
                    for l in 0..16 {
                        let qv = ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                        out[oi] = dl0 * qv as f32;
                        oi += 1;
                    }
                    let dl1 = d_all * scales[is] as f32;
                    is += 1;
                    for l in 0..16 {
                        let qv = ((q[l + 16] >> shift) & 3) as i32 - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                        out[oi] = dl1 * qv as f32;
                        oi += 1;
                    }
                    m <<= 1;
                }
            }
        }
        12 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let sc = &blk[4..16];
            let qs = &blk[16..144];
            for c in 0..4 {
                let is = c * 2;
                let (sc1, m1) = get_scale_min_k4(is, sc);
                let (sc2, m2) = get_scale_min_k4(is + 1, sc);
                let d1 = d * sc1 as f32;
                let min1 = dmin * m1 as f32;
                let d2 = d * sc2 as f32;
                let min2 = dmin * m2 as f32;
                let q = &qs[c * 32..(c + 1) * 32];
                let base = c * 64;
                for l in 0..32 {
                    out[base + l] = d1 * (q[l] & 0x0f) as f32 - min1;
                    out[base + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                }
            }
        }
        13 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let sc = &blk[4..16];
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for c in 0..4 {
                let is = c * 2;
                let (sc1, m1) = get_scale_min_k4(is, sc);
                let (sc2, m2) = get_scale_min_k4(is + 1, sc);
                let d1 = d * sc1 as f32;
                let min1 = dmin * m1 as f32;
                let d2 = d * sc2 as f32;
                let min2 = dmin * m2 as f32;
                let q = &qs[c * 32..(c + 1) * 32];
                let base = c * 64;
                for l in 0..32 {
                    let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                    let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                    out[base + l] = d1 * ((q[l] & 0x0f) + h1) as f32 - min1;
                    out[base + 32 + l] = d2 * ((q[l] >> 4) + h2) as f32 - min2;
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        14 => {
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let sc = &blk[192..208];
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            for half in 0..2 {
                let ql_h = &ql[half * 64..];
                let qh_h = &qh[half * 32..];
                let sc_h = &sc[half * 8..];
                let base = half * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql_h[l] & 0x0f) | (((qh_h[l] >> 0) & 3) << 4)) as i8) - 32;
                    let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i8) - 32;
                    let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8) - 32;
                    let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8) - 32;
                    out[base + l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
                    out[base + 32 + l] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
                    out[base + 64 + l] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
                    out[base + 96 + l] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
                }
            }
        }
        15 => {
            let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            let qs = &blk[4..260];
            for j in 0..256 {
                out[j] = d * (qs[j] as i8 as f32);
            }
        }
        16 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let mut oi = 0usize;
            for ib32 in 0..8 {
                let off = 2 + ib32 * 8;
                let a0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
                let a1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
                let aux8 = a0.to_le_bytes();
                let db = d * (0.5f32 + ((a1 >> 28) as f32)) * 0.25f32;
                for l in 0..4 {
                    let gbytes = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        out[oi + j] = db * (gbytes[j] as f32) * s;
                    }
                    oi += 8;
                }
            }
        }
        17 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..66];
            let scales = &blk[66..74];
            let mut oi = 0usize;
            for ib32 in 0..8 {
                let db0 = d * (0.5f32 + ((scales[ib32] & 0x0f) as f32)) * 0.25f32;
                let db1 = d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32;
                for l in 0..4 {
                    let q16 = u16::from_le_bytes([qs[(ib32 * 4 + l) * 2], qs[(ib32 * 4 + l) * 2 + 1]]);
                    let dl = if l < 2 { db0 } else { db1 };
                    let gbytes = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                    for j in 0..8 {
                        let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        out[oi + j] = dl * (gbytes[j] as f32) * s;
                    }
                    oi += 8;
                }
            }
        }
        18 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..66];
            let ss = &blk[66..98];
            let mut oi = 0usize;
            for ib32 in 0..8 {
                let aux32 = u32::from_le_bytes([ss[ib32 * 4], ss[ib32 * 4 + 1], ss[ib32 * 4 + 2], ss[ib32 * 4 + 3]]);
                let db = d * (0.5f32 + ((aux32 >> 28) as f32)) * 0.5f32;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize].to_le_bytes();
                    let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize].to_le_bytes();
                    for j in 0..4 {
                        let s0 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        let s1 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                        out[oi + j] = db * (g1[j] as f32) * s0;
                        out[oi + j + 4] = db * (g2[j] as f32) * s1;
                    }
                    oi += 8;
                }
            }
        }
        19 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..34];
            let qh = &blk[34..50];
            let mut oi = 0usize;
            for ib in 0..8 {
                let qhi = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
                let dl = d * (2 * ((qhi >> 12) & 7) + 1) as f32;
                let delta = if (qhi & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
                for l in 0..4 {
                    let idx = (qs[ib * 4 + l] as usize) | ((((qhi >> (3 * l)) & 7) as usize) << 8);
                    let p = IQ1S_GRID_U16[idx];
                    for j in 0..8 {
                        let g = (((p >> (2 * j)) & 3) as i32 - 1) as f32;
                        out[oi + j] = dl * (g + delta);
                    }
                    oi += 8;
                }
            }
        }
        20 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..18];
            for j in 0..16 {
                out[j] = d * KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32;
                out[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
        }
        21 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..66];
            let qh = &blk[66..74];
            let signs = &blk[74..106];
            let scales = &blk[106..110];
            let mut oi = 0usize;
            for ib in 0..4 {
                let db1 = d * (1 + 2 * ((scales[ib] & 0x0f) as i32)) as f32;
                let db2 = d * (1 + 2 * ((scales[ib] >> 4) as i32)) as f32;
                for half in 0..2 {
                    let db = if half == 0 { db1 } else { db2 };
                    let qh_b = qh[ib * 2 + half] as usize;
                    let qs_off = (ib * 2 + half) * 8;
                    let sg_off = (ib * 2 + half) * 4;
                    for l in 0..4 {
                        let i1 = (qs[qs_off + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                        let i2 = (qs[qs_off + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[i1].to_le_bytes();
                        let g2 = IQ3S_GRID[i2].to_le_bytes();
                        let sg = signs[sg_off + l];
                        for j in 0..4 {
                            let s0 = if (sg & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                            let s1 = if (sg & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                            out[oi + j] = db * (g1[j] as f32) * s0;
                            out[oi + j + 4] = db * (g2[j] as f32) * s1;
                        }
                        oi += 8;
                    }
                }
            }
        }
        22 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..34];
            let signs = &blk[34..66];
            let qh = &blk[66..74];
            let scales = &blk[74..82];
            let mut oi = 0usize;
            for ib32 in 0..8 {
                let db0 = d * (0.5f32 + ((scales[ib32] & 0x0f) as f32)) * 0.25f32;
                let db1 = d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32;
                for l in 0..4 {
                    let dl = if l < 2 { db0 } else { db1 };
                    let idx = (qs[ib32 * 4 + l] as usize) | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                    let gbytes = IQ2S_GRID[idx].to_le_bytes();
                    let sg = signs[ib32 * 4 + l];
                    for j in 0..8 {
                        let s = if (sg & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        out[oi + j] = dl * (gbytes[j] as f32) * s;
                    }
                    oi += 8;
                }
            }
        }
        23 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..136];
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f)
                    | (((scales_h >> (2 * ib)) & 3) << 4) as u8;
                let dl = d * (ls as i32 - 32) as f32;
                let q = &qs[ib * 16..(ib + 1) * 16];
                let base = ib * 32;
                for j in 0..16 {
                    out[base + j] = dl * KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32;
                    out[base + 16 + j] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                }
            }
        }
        29 => {
            let qs = &blk[0..32];
            let qh = &blk[32..48];
            let sc_b = &blk[48..56];
            let sc = [
                u16::from_le_bytes([sc_b[0], sc_b[1]]),
                u16::from_le_bytes([sc_b[2], sc_b[3]]),
                u16::from_le_bytes([sc_b[4], sc_b[5]]),
                u16::from_le_bytes([sc_b[6], sc_b[7]]),
            ];
            let scale_u16 = (sc[0] >> 12)
                | ((sc[1] >> 8) & 0x00f0)
                | ((sc[2] >> 4) & 0x0f00)
                | (sc[3] & 0xf000);
            let d = f16_to_f32(scale_u16);
            let mut oi = 0usize;
            for ib in 0..8 {
                let s_word = sc[ib / 2];
                let sh = 6 * (ib & 1);
                let dl1 = d * (2 * ((s_word >> sh) & 7) + 1) as f32;
                let dl2 = d * (2 * ((s_word >> (sh + 3)) & 7) + 1) as f32;
                let h0 = qh[ib * 2] as usize;
                let h1 = qh[ib * 2 + 1] as usize;
                let idxs = [
                    (qs[ib * 4] as usize) | ((h0 << 8) & 0x700),
                    (qs[ib * 4 + 1] as usize) | ((h0 << 4) & 0x700),
                    (qs[ib * 4 + 2] as usize) | ((h1 << 8) & 0x700),
                    (qs[ib * 4 + 3] as usize) | ((h1 << 4) & 0x700),
                ];
                let deltas = [
                    if (h0 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                    if (h0 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                    if (h1 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                    if (h1 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                ];
                for l in 0..4 {
                    let dl = if l < 2 { dl1 } else { dl2 };
                    let delta = deltas[l];
                    let p = IQ1S_GRID_U16[idxs[l]];
                    for j in 0..8 {
                        let g = (((p >> (2 * j)) & 3) as i32 - 1) as f32;
                        out[oi + j] = dl * (g + delta);
                    }
                    oi += 8;
                }
            }
        }
        34 => {
            const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
            let qs = &blk[0..48];
            let qh = &blk[48..52];
            let d = f16_to_f32(u16::from_le_bytes([blk[52], blk[53]]));
            let mut oi = 0usize;
            for n in 0..5 {
                for m in 0..32 {
                    let q = qs[m].wrapping_mul(POW3[n]);
                    let xi = (((q as u16) * 3) >> 8) as i32 - 1;
                    out[oi] = (xi as f32) * d;
                    oi += 1;
                }
            }
            for n in 0..5 {
                for m in 0..16 {
                    let q = qs[32 + m].wrapping_mul(POW3[n]);
                    let xi = (((q as u16) * 3) >> 8) as i32 - 1;
                    out[oi] = (xi as f32) * d;
                    oi += 1;
                }
            }
            for n in 0..4 {
                for j in 0..4 {
                    let q = qh[j].wrapping_mul(POW3[n]);
                    let xi = (((q as u16) * 3) >> 8) as i32 - 1;
                    out[oi] = (xi as f32) * d;
                    oi += 1;
                }
            }
        }
        35 => {
            let qs = &blk[0..64];
            let d = f16_to_f32(u16::from_le_bytes([blk[64], blk[65]]));
            let mut oi = 0usize;
            for j in [0usize, 32] {
                for l in 0..4 {
                    for m in 0..32 {
                        let q = ((qs[j + m] >> (l * 2)) & 3) as i32 - 1;
                        out[oi] = (q as f32) * d;
                        oi += 1;
                    }
                }
            }
        }
        39 => {
            let e = blk[0];
            let scale = if e == 0 {
                f32::from_bits(0x0040_0000)
            } else {
                f32::from_bits((e as u32) << 23)
            };
            let qs = &blk[1..17];
            for j in 0..16 {
                out[j] = scale * FP4_E2M1[(qs[j] & 0x0f) as usize];
                out[j + 16] = scale * FP4_E2M1[(qs[j] >> 4) as usize];
            }
        }
        40 => {
            let sc = &blk[0..4];
            let qs = &blk[4..36];
            for sb in 0..4 {
                let scale = fp8_e4m3_to_f32(sc[sb]);
                let q = &qs[sb * 8..(sb + 1) * 8];
                let base = sb * 16;
                for j in 0..8 {
                    out[base + j] = scale * FP4_E2M1[(q[j] & 0x0f) as usize];
                    out[base + 8 + j] = scale * FP4_E2M1[(q[j] >> 4) as usize];
                }
            }
        }
        41 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let neg_d = -d;
            let qs = &blk[2..18];
            for j in 0..128 {
                let bit = (qs[j >> 3] >> (j & 7)) & 1;
                out[j] = if bit != 0 { d } else { neg_d };
            }
        }
        42 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..18];
            for j in 0..64 {
                let q = ((qs[j >> 2] >> ((j & 3) * 2)) & 3) as i32 - 1;
                out[j] = (q as f32) * d;
            }
        }
        142 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..34];
            for j in 0..128 {
                let q = ((qs[j >> 2] >> ((j & 3) * 2)) & 3) as i32 - 1;
                out[j] = (q as f32) * d;
            }
        }
        143 => {
            let qs = &blk[0..24];
            let qh = &blk[24..26];
            let d = f16_to_f32(u16::from_le_bytes([blk[26], blk[27]]));
            let pow3: [u8; 6] = [1, 3, 9, 27, 81, 243];
            let stages: [usize; 3] = [32, 16, 8];
            let mut oi = 0usize;
            let mut j = 0usize;
            for &c in &stages {
                while j + c <= 24 {
                    for n in 0..5 {
                        for m in 0..c {
                            let q = qs[j + m].wrapping_mul(pow3[n]);
                            let xi = (((q as u16) * 3) >> 8) as i32;
                            out[oi] = ((xi - 1) as f32) * d;
                            oi += 1;
                        }
                    }
                    j += c;
                }
            }
            for n in 0..4 {
                for h in 0..2 {
                    let q = qh[h].wrapping_mul(pow3[n]);
                    let xi = (((q as u16) * 3) >> 8) as i32;
                    out[oi] = ((xi - 1) as f32) * d;
                    oi += 1;
                }
            }
        }
        144 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let neg_d = -d;
            let qs = &blk[2..10];
            for j in 0..64 {
                let bit = (qs[j >> 3] >> (j & 7)) & 1;
                out[j] = if bit != 0 { d } else { neg_d };
            }
        }
        145 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let qs = &blk[4..36];
            for j in 0..128 {
                let q = ((qs[j >> 2] >> ((j & 3) * 2)) & 3) as f32;
                out[j] = q * d + m;
            }
        }
        _ => panic!("unsupported ggml_type {ggml_type} for dequant"),
    }
}

pub fn dequant_gguf_to_f32(ggml_type: u32, src: &[u8], n_elems: usize) -> Vec<f32> {
    let (blk_elems, blk_bytes) = rad_gguf::ggml_type_block(ggml_type);
    let blk_elems = blk_elems as usize;
    let blk_bytes = blk_bytes as usize;
    let n_blks = src.len() / blk_bytes;
    let mut out = vec![0.0f32; n_blks * blk_elems];
    if n_blks <= 1024 {
        for i in 0..n_blks {
            dequant_block_to_f32(
                ggml_type,
                &src[i * blk_bytes..(i + 1) * blk_bytes],
                &mut out[i * blk_elems..(i + 1) * blk_elems],
            );
        }
    } else {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
            .max(1);
        let blks_per_t = (n_blks + n_threads - 1) / n_threads;
        std::thread::scope(|sc| {
            for (ti, dst_chunk) in out.chunks_mut(blks_per_t * blk_elems).enumerate() {
                let b0 = ti * blks_per_t;
                let cnt = dst_chunk.len() / blk_elems;
                let src_chunk = &src[b0 * blk_bytes..(b0 + cnt) * blk_bytes];
                sc.spawn(move || {
                    for i in 0..cnt {
                        dequant_block_to_f32(
                            ggml_type,
                            &src_chunk[i * blk_bytes..(i + 1) * blk_bytes],
                            &mut dst_chunk[i * blk_elems..(i + 1) * blk_elems],
                        );
                    }
                });
            }
        });
    }
    out.truncate(n_elems);
    out
}

pub fn convert_gguf_to_q8_0(ggml_type: u32, src: &[u8]) -> Vec<u8> {
    if ggml_type == 8 {
        return src.to_vec();
    }
    let (blk_elems, blk_bytes) = rad_gguf::ggml_type_block(ggml_type);
    let blk_elems = blk_elems as usize;
    let blk_bytes = blk_bytes as usize;
    let group_in_blks = if blk_elems < 32 { 32 / blk_elems } else { 1 };
    let in_chunk_bytes = blk_bytes * group_in_blks;
    let elems_per_chunk = blk_elems * group_in_blks;
    let q8_per_chunk = elems_per_chunk / 32;
    let out_chunk_bytes = q8_per_chunk * 34;
    let n_chunks = src.len() / in_chunk_bytes;
    let mut out = vec![0u8; n_chunks * out_chunk_bytes];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let chunks_per_t = (n_chunks + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(chunks_per_t * out_chunk_bytes).enumerate() {
            let c0 = ti * chunks_per_t;
            let cnt = dst_chunk.len() / out_chunk_bytes;
            let src_chunk = &src[c0 * in_chunk_bytes..(c0 + cnt) * in_chunk_bytes];
            sc.spawn(move || {
                let mut tmp = vec![0.0f32; elems_per_chunk];
                for i in 0..cnt {
                    let sb = &src_chunk[i * in_chunk_bytes..(i + 1) * in_chunk_bytes];
                    if group_in_blks == 1 {
                        dequant_block_to_f32(ggml_type, sb, &mut tmp);
                    } else {
                        for g in 0..group_in_blks {
                            dequant_block_to_f32(
                                ggml_type,
                                &sb[g * blk_bytes..(g + 1) * blk_bytes],
                                &mut tmp[g * blk_elems..(g + 1) * blk_elems],
                            );
                        }
                    }
                    let db = &mut dst_chunk[i * out_chunk_bytes..(i + 1) * out_chunk_bytes];
                    for q in 0..q8_per_chunk {
                        let arr: &[f32; 32] = tmp[q * 32..(q + 1) * 32].try_into().unwrap();
                        quantize_32_to_q8_0(arr, &mut db[q * 34..(q + 1) * 34]);
                    }
                }
            });
        }
    });
    out
}

pub fn convert_gguf_to_q4_0(ggml_type: u32, src: &[u8]) -> Vec<u8> {
    if ggml_type == 2 {
        return src.to_vec();
    }
    let (blk_elems, blk_bytes) = rad_gguf::ggml_type_block(ggml_type);
    let blk_elems = blk_elems as usize;
    let blk_bytes = blk_bytes as usize;
    let group_in_blks = if blk_elems < 32 { 32 / blk_elems } else { 1 };
    let in_chunk_bytes = blk_bytes * group_in_blks;
    let elems_per_chunk = blk_elems * group_in_blks;
    let q4_per_chunk = elems_per_chunk / 32;
    let out_chunk_bytes = q4_per_chunk * 18;
    let n_chunks = src.len() / in_chunk_bytes;
    let mut out = vec![0u8; n_chunks * out_chunk_bytes];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let chunks_per_t = (n_chunks + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(chunks_per_t * out_chunk_bytes).enumerate() {
            let c0 = ti * chunks_per_t;
            let cnt = dst_chunk.len() / out_chunk_bytes;
            let src_chunk = &src[c0 * in_chunk_bytes..(c0 + cnt) * in_chunk_bytes];
            sc.spawn(move || {
                let mut tmp = vec![0.0f32; elems_per_chunk];
                for i in 0..cnt {
                    let sb = &src_chunk[i * in_chunk_bytes..(i + 1) * in_chunk_bytes];
                    if group_in_blks == 1 {
                        dequant_block_to_f32(ggml_type, sb, &mut tmp);
                    } else {
                        for g in 0..group_in_blks {
                            dequant_block_to_f32(
                                ggml_type,
                                &sb[g * blk_bytes..(g + 1) * blk_bytes],
                                &mut tmp[g * blk_elems..(g + 1) * blk_elems],
                            );
                        }
                    }
                    let db = &mut dst_chunk[i * out_chunk_bytes..(i + 1) * out_chunk_bytes];
                    for q in 0..q4_per_chunk {
                        let arr: &[f32; 32] = tmp[q * 32..(q + 1) * 32].try_into().unwrap();
                        quantize_32_to_q4_0(arr, &mut db[q * 18..(q + 1) * 18]);
                    }
                }
            });
        }
    });
    out
}

pub fn decode_st_to_f32(dtype: &str, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        "F32" => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        "F16" => bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "BF16" => bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "F8_E4M3" => bytes.iter().map(|&b| fp8_e4m3_to_f32(b)).collect(),
        "I8" => bytes.iter().map(|&b| (b as i8) as f32).collect(),
        "U8" => bytes.iter().map(|&b| b as f32).collect(),
        other => panic!("unsupported safetensors dtype {other}"),
    }
}

pub fn convert_ternary_to_q2_0(ggml_type: u32, src: &[u8]) -> Vec<u8> {
    if ggml_type == 42 {
        return src.to_vec();
    }
    if ggml_type == 142 {
        let n_blks = src.len() / 34;
        let mut out = vec![0u8; n_blks * 36];
        for bi in 0..n_blks {
            let sb = &src[bi * 34..(bi + 1) * 34];
            let d0 = &mut out[bi * 36..bi * 36 + 18];
            d0[0] = sb[0];
            d0[1] = sb[1];
            d0[2..18].copy_from_slice(&sb[2..18]);
            let d1 = &mut out[bi * 36 + 18..bi * 36 + 36];
            d1[0] = sb[0];
            d1[1] = sb[1];
            d1[2..18].copy_from_slice(&sb[18..34]);
        }
        return out;
    }
    if ggml_type == 144 {
        let n_blks = src.len() / 10;
        let mut out = vec![0u8; n_blks * 18];
        for bi in 0..n_blks {
            let sb = &src[bi * 10..(bi + 1) * 10];
            let dst = &mut out[bi * 18..(bi + 1) * 18];
            dst[0] = sb[0];
            dst[1] = sb[1];
            for j in 0..64 {
                let bit = (sb[2 + (j >> 3)] >> (j & 7)) & 1;
                let code = if bit != 0 { 2u8 } else { 0u8 };
                dst[2 + (j >> 2)] |= code << ((j & 3) * 2);
            }
        }
        return out;
    }
    let (blk_elems, blk_bytes) = rad_gguf::ggml_type_block(ggml_type);
    let blk_elems = blk_elems as usize;
    let blk_bytes = blk_bytes as usize;
    let n_blks = src.len() / blk_bytes;
    let q2_per_blk = blk_elems / 64;
    let out_stride = q2_per_blk * 18;
    let mut out = vec![0u8; n_blks * out_stride];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let blks_per_t = (n_blks + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(blks_per_t * out_stride).enumerate() {
            let b0 = ti * blks_per_t;
            let cnt = dst_chunk.len() / out_stride;
            let src_chunk = &src[b0 * blk_bytes..(b0 + cnt) * blk_bytes];
            sc.spawn(move || {
                let mut tmp = vec![0.0f32; blk_elems];
                for bi in 0..cnt {
                    let sb = &src_chunk[bi * blk_bytes..(bi + 1) * blk_bytes];
                    let d_bits = match ggml_type {
                        34 => [sb[52], sb[53]],
                        143 => [sb[26], sb[27]],
                        _ => [sb[64], sb[65]],
                    };
                    let d = f16_to_f32(u16::from_le_bytes(d_bits));
                    let inv = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
                    dequant_block_to_f32(ggml_type, sb, &mut tmp);
                    for q in 0..q2_per_blk {
                        let dst = &mut dst_chunk[bi * out_stride + q * 18..bi * out_stride + (q + 1) * 18];
                        dst[0] = d_bits[0];
                        dst[1] = d_bits[1];
                        for j in 0..64 {
                            let t = (tmp[q * 64 + j] * inv).round().clamp(-1.0f32, 2.0f32) as i32;
                            let code = (t + 1) as u8;
                            dst[2 + (j >> 2)] |= (code & 3) << ((j & 3) * 2);
                        }
                    }
                }
            });
        }
    });
    out
}

pub fn dequant_mlx_affine_to_f32(
    w_bytes: &[u8],
    scales_f32: &[f32],
    biases_f32: &[f32],
    rows: usize,
    cols: usize,
    bits: usize,
    group_size: usize,
) -> Vec<f32> {
    let mask = ((1u32 << bits) - 1) as u32;
    let words_per_row = (cols * bits) / 32;
    let groups_per_row = cols / group_size.max(1);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let w_row = &w_bytes[r * words_per_row * 4..(r + 1) * words_per_row * 4];
        let s_row = &scales_f32[r * groups_per_row..(r + 1) * groups_per_row];
        let b_row = &biases_f32[r * groups_per_row..(r + 1) * groups_per_row];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let bit_pos = c * bits;
            let wi = bit_pos / 32;
            let bo = bit_pos % 32;
            let w0 = u32::from_le_bytes([
                w_row[wi * 4],
                w_row[wi * 4 + 1],
                w_row[wi * 4 + 2],
                w_row[wi * 4 + 3],
            ]);
            let q = if bo + bits <= 32 {
                (w0 >> bo) & mask
            } else {
                let w1 = u32::from_le_bytes([
                    w_row[(wi + 1) * 4],
                    w_row[(wi + 1) * 4 + 1],
                    w_row[(wi + 1) * 4 + 2],
                    w_row[(wi + 1) * 4 + 3],
                ]);
                ((w0 >> bo) | (w1 << (32 - bo))) & mask
            };
            let g = c / group_size.max(1);
            dst[c] = (q as f32) * s_row[g] + b_row[g];
        }
    }
    out
}

pub fn dequant_mlx_affine_to_q(
    w_bytes: &[u8],
    scales_f32: &[f32],
    biases_f32: &[f32],
    rows: usize,
    cols: usize,
    bits: usize,
    group_size: usize,
    to_q4: bool,
) -> Vec<u8> {
    let mask = ((1u32 << bits) - 1) as u32;
    let words_per_row = (cols * bits) / 32;
    let groups_per_row = cols / group_size;
    let blk_out = if to_q4 { 18usize } else { 34usize };
    let nblk_row = cols / 32;
    let row_out_bytes = nblk_row * blk_out;
    let mut out = vec![0u8; rows * row_out_bytes];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let rows_per_t = (rows + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(rows_per_t * row_out_bytes).enumerate() {
            let r0 = ti * rows_per_t;
            let r_cnt = dst_chunk.len() / row_out_bytes;
            sc.spawn(move || {
                let mut row_vals = vec![0.0f32; cols];
                for lr in 0..r_cnt {
                    let r = r0 + lr;
                    let w_row = &w_bytes[r * words_per_row * 4..(r + 1) * words_per_row * 4];
                    let s_row = &scales_f32[r * groups_per_row..(r + 1) * groups_per_row];
                    let b_row = &biases_f32[r * groups_per_row..(r + 1) * groups_per_row];
                    if bits == 4 && (group_size & 7) == 0 {
                        let wpg = group_size / 8;
                        for g in 0..groups_per_row {
                            let sc_v = s_row[g];
                            let bi_v = b_row[g];
                            let c0 = g * group_size;
                            let w0_idx = g * wpg;
                            for wj in 0..wpg {
                                let bo = (w0_idx + wj) * 4;
                                let w = u32::from_le_bytes([w_row[bo], w_row[bo + 1], w_row[bo + 2], w_row[bo + 3]]);
                                let dc = c0 + wj * 8;
                                row_vals[dc] = ((w & 0x0f) as f32) * sc_v + bi_v;
                                row_vals[dc + 1] = (((w >> 4) & 0x0f) as f32) * sc_v + bi_v;
                                row_vals[dc + 2] = (((w >> 8) & 0x0f) as f32) * sc_v + bi_v;
                                row_vals[dc + 3] = (((w >> 12) & 0x0f) as f32) * sc_v + bi_v;
                                row_vals[dc + 4] = (((w >> 16) & 0x0f) as f32) * sc_v + bi_v;
                                row_vals[dc + 5] = (((w >> 20) & 0x0f) as f32) * sc_v + bi_v;
                                row_vals[dc + 6] = (((w >> 24) & 0x0f) as f32) * sc_v + bi_v;
                                row_vals[dc + 7] = (((w >> 28) & 0x0f) as f32) * sc_v + bi_v;
                            }
                        }
                    } else if bits == 8 && (group_size & 3) == 0 {
                        for g in 0..groups_per_row {
                            let sc_v = s_row[g];
                            let bi_v = b_row[g];
                            let c0 = g * group_size;
                            for j in 0..group_size {
                                row_vals[c0 + j] = (w_row[c0 + j] as f32) * sc_v + bi_v;
                            }
                        }
                    } else {
                        for c in 0..cols {
                            let bit_pos = c * bits;
                            let wi = bit_pos >> 5;
                            let bo = bit_pos & 31;
                            let w0 = u32::from_le_bytes([
                                w_row[wi * 4],
                                w_row[wi * 4 + 1],
                                w_row[wi * 4 + 2],
                                w_row[wi * 4 + 3],
                            ]);
                            let q_bits = if bo + bits <= 32 {
                                (w0 >> bo) & mask
                            } else {
                                let w1 = u32::from_le_bytes([
                                    w_row[(wi + 1) * 4],
                                    w_row[(wi + 1) * 4 + 1],
                                    w_row[(wi + 1) * 4 + 2],
                                    w_row[(wi + 1) * 4 + 3],
                                ]);
                                ((w0 >> bo) | (w1 << (32 - bo))) & mask
                            };
                            let g = c / group_size;
                            row_vals[c] = (q_bits as f32) * s_row[g] + b_row[g];
                        }
                    }
                    let d_row = &mut dst_chunk[lr * row_out_bytes..(lr + 1) * row_out_bytes];
                    for b in 0..nblk_row {
                        let arr: &[f32; 32] = row_vals[b * 32..(b + 1) * 32].try_into().unwrap();
                        if to_q4 {
                            quantize_32_to_q4_0(arr, &mut d_row[b * 18..(b + 1) * 18]);
                        } else {
                            quantize_32_to_q8_0(arr, &mut d_row[b * 34..(b + 1) * 34]);
                        }
                    }
                }
            });
        }
    });
    out
}

pub fn dequant_fp8_block_to_f32(
    w_bytes: &[u8],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    blk_r: usize,
    blk_c: usize,
) -> Vec<f32> {
    let sc_cols = (cols + blk_c - 1) / blk_c;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let sr = r / blk_r;
        let w_row = &w_bytes[r * cols..(r + 1) * cols];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let sc = scale_inv[sr * sc_cols + c / blk_c];
            o_row[c] = fp8_e4m3_to_f32(w_row[c]) * sc;
        }
    }
    out
}

pub fn dequant_mxfp8_st_to_f32(w_bytes: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let nblk_row = cols / 32;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let w_row = &w_bytes[r * cols..(r + 1) * cols];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        let s_row = &scales[r * nblk_row..(r + 1) * nblk_row];
        for b in 0..nblk_row {
            let e = s_row[b];
            let sc = if e == 0 {
                f32::from_bits(0x0040_0000)
            } else {
                f32::from_bits((e as u32) << 23)
            };
            let base = b * 32;
            for j in 0..32 {
                o_row[base + j] = fp8_e4m3_to_f32(w_row[base + j]) * sc;
            }
        }
    }
    out
}

pub fn dequant_mxfp4_st_to_f32(blocks: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let nblk_row = cols / 32;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..nblk_row {
            let e = scales[r * nblk_row + b];
            let sc = if e == 0 {
                f32::from_bits(0x0040_0000)
            } else {
                f32::from_bits((e as u32) << 23)
            };
            let q = &blocks[(r * nblk_row + b) * 16..(r * nblk_row + b + 1) * 16];
            let base = r * cols + b * 32;
            for j in 0..16 {
                out[base + j * 2] = sc * FP4_E2M1[(q[j] & 0x0f) as usize];
                out[base + j * 2 + 1] = sc * FP4_E2M1[(q[j] >> 4) as usize];
            }
        }
    }
    out
}

pub fn dequant_nvfp4_st_to_f32(
    packed: &[u8],
    scale_fp8: &[u8],
    scale2: f32,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let nblk_row = cols / 16;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..nblk_row {
            let sc = fp8_e4m3_to_f32(scale_fp8[r * nblk_row + b]) * scale2;
            let q = &packed[(r * nblk_row + b) * 8..(r * nblk_row + b + 1) * 8];
            let base = r * cols + b * 16;
            for j in 0..8 {
                out[base + j * 2] = sc * FP4_E2M1[(q[j] & 0x0f) as usize];
                out[base + j * 2 + 1] = sc * FP4_E2M1[(q[j] >> 4) as usize];
            }
        }
    }
    out
}

pub fn dequant_fractional_q4_to_f32(
    packed: &[u8],
    scales: &[f32],
    offsets: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    is_min_additive: bool,
) -> Vec<f32> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let gs = group_size.max(2);
    let ng = cols / gs;
    let half_gs = gs / 2;
    let half_cols = cols / 2;
    let mut out = vec![0.0f32; rows * cols];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let rows_per_t = (rows + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(rows_per_t * cols).enumerate() {
            let r0 = ti * rows_per_t;
            let rc = dst_chunk.len() / cols;
            sc.spawn(move || {
                for dr in 0..rc {
                    let r = r0 + dr;
                    let prow = &packed[r * half_cols..(r + 1) * half_cols];
                    let orow = &mut dst_chunk[dr * cols..(dr + 1) * cols];
                    for g in 0..ng {
                        let s = scales[r * ng + g];
                        let o = offsets[r * ng + g];
                        let pblk = &prow[g * half_gs..(g + 1) * half_gs];
                        let base = g * gs;
                        if is_min_additive {
                            for j in 0..half_gs {
                                let b = pblk[j];
                                orow[base + j * 2] = ((b & 0x0f) as f32) * s + o;
                                orow[base + j * 2 + 1] = ((b >> 4) as f32) * s + o;
                            }
                        } else {
                            for j in 0..half_gs {
                                let b = pblk[j];
                                orow[base + j * 2] = (((b & 0x0f) as f32) + o) * s;
                                orow[base + j * 2 + 1] = (((b >> 4) as f32) + o) * s;
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

pub fn dequant_fractional_q4_to_q8_0(
    packed: &[u8],
    scales: &[f32],
    offsets: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    is_min_additive: bool,
    extra_scale: f32,
) -> Vec<u8> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let gs = group_size.max(2);
    let ng = cols / gs;
    let half_gs = gs / 2;
    let half_cols = cols / 2;
    let nblk_row = cols / 32;
    let row_q8 = nblk_row * 34;
    let mut out = vec![0u8; rows * row_q8];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let rows_per_t = (rows + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(rows_per_t * row_q8).enumerate() {
            let r0 = ti * rows_per_t;
            let rc = dst_chunk.len() / row_q8;
            sc.spawn(move || {
                let mut row_f = vec![0.0f32; cols];
                for dr in 0..rc {
                    let r = r0 + dr;
                    let prow = &packed[r * half_cols..(r + 1) * half_cols];
                    for g in 0..ng {
                        let s = scales[r * ng + g] * extra_scale;
                        let o = offsets[r * ng + g];
                        let pblk = &prow[g * half_gs..(g + 1) * half_gs];
                        let base = g * gs;
                        if is_min_additive {
                            let om = o * extra_scale;
                            for j in 0..half_gs {
                                let b = pblk[j];
                                row_f[base + j * 2] = ((b & 0x0f) as f32) * s + om;
                                row_f[base + j * 2 + 1] = ((b >> 4) as f32) * s + om;
                            }
                        } else {
                            for j in 0..half_gs {
                                let b = pblk[j];
                                row_f[base + j * 2] = (((b & 0x0f) as f32) + o) * s;
                                row_f[base + j * 2 + 1] = (((b >> 4) as f32) + o) * s;
                            }
                        }
                    }
                    let drow = &mut dst_chunk[dr * row_q8..(dr + 1) * row_q8];
                    for b in 0..nblk_row {
                        let arr: &[f32; 32] = row_f[b * 32..(b + 1) * 32].try_into().unwrap();
                        quantize_32_to_q8_0(arr, &mut drow[b * 34..(b + 1) * 34]);
                    }
                }
            });
        }
    });
    out
}

pub fn dequant_i8_block_to_f32(
    w_bytes: &[u8],
    scales: &[f32],
    zp: Option<(&[f32], usize, usize)>,
    rows: usize,
    cols: usize,
    blk_r: usize,
    blk_c: usize,
) -> Vec<f32> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let br = blk_r.max(1);
    let bc = blk_c.max(1);
    let sc_cols = (cols + bc - 1) / bc;
    let mut out = vec![0.0f32; rows * cols];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let rows_per_t = (rows + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(rows_per_t * cols).enumerate() {
            let r0 = ti * rows_per_t;
            let rc = dst_chunk.len() / cols;
            sc.spawn(move || {
                for dr in 0..rc {
                    let r = r0 + dr;
                    let sr = r / br;
                    let w_row = &w_bytes[r * cols..(r + 1) * cols];
                    let o_row = &mut dst_chunk[dr * cols..(dr + 1) * cols];
                    if let Some((zvals, z_br, z_bc)) = zp {
                        let zbr = z_br.max(1);
                        let zbc = z_bc.max(1);
                        let z_cols = (cols + zbc - 1) / zbc;
                        let zr = r / zbr;
                        for c in 0..cols {
                            let s = scales[sr * sc_cols + c / bc];
                            let z = zvals[zr * z_cols + c / zbc];
                            o_row[c] = ((w_row[c] as i8 as f32) - z) * s;
                        }
                    } else if bc >= cols {
                        let s = scales[sr * sc_cols];
                        for c in 0..cols {
                            o_row[c] = (w_row[c] as i8 as f32) * s;
                        }
                    } else {
                        for c in 0..cols {
                            let s = scales[sr * sc_cols + c / bc];
                            o_row[c] = (w_row[c] as i8 as f32) * s;
                        }
                    }
                }
            });
        }
    });
    out
}

pub fn pack_i8_gs32_to_q8_0(
    w_bytes: &[u8],
    sc_dtype: &str,
    sc_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Vec<u8> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let n_blocks = rows * (cols / 32);
    let mut out = vec![0u8; n_blocks * 34];
    if sc_dtype == "F16" {
        for b in 0..n_blocks {
            let dst = &mut out[b * 34..(b + 1) * 34];
            dst[0] = sc_bytes[b * 2];
            dst[1] = sc_bytes[b * 2 + 1];
            dst[2..34].copy_from_slice(&w_bytes[b * 32..(b + 1) * 32]);
        }
    } else {
        let sc = decode_st_to_f32(sc_dtype, sc_bytes);
        for b in 0..n_blocks {
            let dh = f32_to_f16(sc[b]).to_le_bytes();
            let dst = &mut out[b * 34..(b + 1) * 34];
            dst[0] = dh[0];
            dst[1] = dh[1];
            dst[2..34].copy_from_slice(&w_bytes[b * 32..(b + 1) * 32]);
        }
    }
    out
}

#[derive(Clone, Copy)]
pub enum CompressedZp<'a> {
    Symmetric(f32),
    Float(&'a [f32], usize, usize),
    PackedDim0(&'a [u8], usize),
    PackedDim1(&'a [u8], usize),
}

pub fn dequant_compressed_packed_to_f32(
    packed_bytes: &[u8],
    scales: &[f32],
    sc_rows: usize,
    sc_cols: usize,
    zp: CompressedZp<'_>,
    g_idx: Option<&[i32]>,
    rows: usize,
    cols: usize,
    bits: usize,
    group_size: usize,
) -> Vec<f32> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let b = bits.clamp(1, 8);
    let pack_factor = 32 / b;
    let mask = ((1u32 << b) - 1) as u32;
    let packed_cols = (cols + pack_factor - 1) / pack_factor;
    let ng = sc_cols.max(1);
    let gs = group_size.max(1);
    let mut out = vec![0.0f32; rows * cols];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let rows_per_t = (rows + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(rows_per_t * cols).enumerate() {
            let r0 = ti * rows_per_t;
            let rc = dst_chunk.len() / cols;
            sc.spawn(move || {
                for dr in 0..rc {
                    let r = r0 + dr;
                    let sr = if sc_rows <= 1 { 0 } else { r.min(sc_rows - 1) };
                    let srow = &scales[sr * ng..(sr + 1) * ng];
                    let prow = &packed_bytes[r * packed_cols * 4..(r + 1) * packed_cols * 4];
                    let orow = &mut dst_chunk[dr * cols..(dr + 1) * cols];
                    for c in 0..cols {
                        let wi = c / pack_factor;
                        let sh = (c % pack_factor) * b;
                        let bo = wi * 4;
                        let word = u32::from_le_bytes([prow[bo], prow[bo + 1], prow[bo + 2], prow[bo + 3]]);
                        let q = ((word >> sh) & mask) as f32;
                        let g = if let Some(gi) = g_idx {
                            (gi[c].max(0) as usize).min(ng - 1)
                        } else {
                            (c / gs).min(ng - 1)
                        };
                        let z = match zp {
                            CompressedZp::Symmetric(zv) => zv,
                            CompressedZp::Float(zvals, zr, zc) => {
                                let zri = if zr <= 1 { 0 } else { r.min(zr - 1) };
                                let zci = if zc <= 1 { 0 } else { g.min(zc - 1) };
                                zvals[zri * zc.max(1) + zci]
                            }
                            CompressedZp::PackedDim0(zb, z_ng) => {
                                let zri = r / pack_factor;
                                let zsh = (r % pack_factor) * b;
                                let zci = g.min(z_ng.max(1) - 1);
                                let zoff = (zri * z_ng.max(1) + zci) * 4;
                                let zw = u32::from_le_bytes([zb[zoff], zb[zoff + 1], zb[zoff + 2], zb[zoff + 3]]);
                                ((zw >> zsh) & mask) as f32
                            }
                            CompressedZp::PackedDim1(zb, z_pcols) => {
                                let zwi = g / pack_factor;
                                let zsh = (g % pack_factor) * b;
                                let zoff = (r * z_pcols + zwi) * 4;
                                let zw = u32::from_le_bytes([zb[zoff], zb[zoff + 1], zb[zoff + 2], zb[zoff + 3]]);
                                ((zw >> zsh) & mask) as f32
                            }
                        };
                        orow[c] = (q - z) * srow[g];
                    }
                }
            });
        }
    });
    out
}

pub fn dequant_autogptq_to_f32(
    qweight_bytes: &[u8],
    scales: &[f32],
    qzeros_bytes: Option<&[u8]>,
    g_idx: Option<&[i32]>,
    rows_out: usize,
    cols_in: usize,
    bits: usize,
    group_size: usize,
    zp_add: u32,
) -> Vec<f32> {
    if rows_out == 0 || cols_in == 0 {
        return Vec::new();
    }
    let b = bits.clamp(1, 8);
    let pack_factor = 32 / b;
    let mask = ((1u32 << b) - 1) as u32;
    let sym_zp = (1u32 << (b - 1)) as f32;
    let ng = (scales.len() / rows_out.max(1)).max(1);
    let gs = group_size.max(1);
    let z_cols = (rows_out + pack_factor - 1) / pack_factor;
    let mut out = vec![0.0f32; rows_out * cols_in];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let rows_per_t = (rows_out + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(rows_per_t * cols_in).enumerate() {
            let n0 = ti * rows_per_t;
            let nc = dst_chunk.len() / cols_in;
            sc.spawn(move || {
                for dn in 0..nc {
                    let n = n0 + dn;
                    let orow = &mut dst_chunk[dn * cols_in..(dn + 1) * cols_in];
                    for k in 0..cols_in {
                        let wi = k / pack_factor;
                        let sh = (k % pack_factor) * b;
                        let qoff = (wi * rows_out + n) * 4;
                        let qw = u32::from_le_bytes([
                            qweight_bytes[qoff],
                            qweight_bytes[qoff + 1],
                            qweight_bytes[qoff + 2],
                            qweight_bytes[qoff + 3],
                        ]);
                        let q = ((qw >> sh) & mask) as f32;
                        let g = if let Some(gi) = g_idx {
                            (gi[k].max(0) as usize).min(ng - 1)
                        } else {
                            (k / gs).min(ng - 1)
                        };
                        let z = if let Some(zb) = qzeros_bytes {
                            let zwi = n / pack_factor;
                            let zsh = (n % pack_factor) * b;
                            let zoff = (g * z_cols + zwi) * 4;
                            let zw = u32::from_le_bytes([zb[zoff], zb[zoff + 1], zb[zoff + 2], zb[zoff + 3]]);
                            (((zw >> zsh) & mask) + zp_add) as f32
                        } else {
                            sym_zp
                        };
                        orow[k] = (q - z) * scales[g * rows_out + n];
                    }
                }
            });
        }
    });
    out
}

pub fn dequant_autoawq_gemm_to_f32(
    qweight_bytes: &[u8],
    scales: &[f32],
    qzeros_bytes: Option<&[u8]>,
    rows_out: usize,
    cols_in: usize,
    bits: usize,
    group_size: usize,
) -> Vec<f32> {
    if rows_out == 0 || cols_in == 0 {
        return Vec::new();
    }
    const AWQ_INV_ORDER_4: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
    let b = bits.clamp(1, 8);
    let pack_factor = 32 / b;
    let mask = ((1u32 << b) - 1) as u32;
    let sym_zp = (1u32 << (b - 1)) as f32;
    let ng = (scales.len() / rows_out.max(1)).max(1);
    let gs = group_size.max(1);
    let p_cols = (rows_out + pack_factor - 1) / pack_factor;
    let mut out = vec![0.0f32; rows_out * cols_in];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let rows_per_t = (rows_out + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(rows_per_t * cols_in).enumerate() {
            let n0 = ti * rows_per_t;
            let nc = dst_chunk.len() / cols_in;
            sc.spawn(move || {
                for dn in 0..nc {
                    let n = n0 + dn;
                    let wi = n / pack_factor;
                    let lane = n % pack_factor;
                    let sh = if b == 4 { AWQ_INV_ORDER_4[lane] * 4 } else { lane * b };
                    let orow = &mut dst_chunk[dn * cols_in..(dn + 1) * cols_in];
                    for k in 0..cols_in {
                        let qoff = (k * p_cols + wi) * 4;
                        let qw = u32::from_le_bytes([
                            qweight_bytes[qoff],
                            qweight_bytes[qoff + 1],
                            qweight_bytes[qoff + 2],
                            qweight_bytes[qoff + 3],
                        ]);
                        let q = ((qw >> sh) & mask) as f32;
                        let g = (k / gs).min(ng - 1);
                        let z = if let Some(zb) = qzeros_bytes {
                            let zoff = (g * p_cols + wi) * 4;
                            let zw = u32::from_le_bytes([zb[zoff], zb[zoff + 1], zb[zoff + 2], zb[zoff + 3]]);
                            ((zw >> sh) & mask) as f32
                        } else {
                            sym_zp
                        };
                        orow[k] = (q - z) * scales[g * rows_out + n];
                    }
                }
            });
        }
    });
    out
}

pub fn fwht_pow2_inplace(x: &mut [f32]) {
    let n = x.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    let mut len = 1usize;
    while len < n {
        let step = len << 1;
        let mut i = 0usize;
        while i < n {
            for j in 0..len {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += step;
        }
        len <<= 1;
    }
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= inv_sqrt;
    }
}

pub fn scale_q8_0_in_place(q8: &mut [u8], factor: f32) {
    if (factor - 1.0).abs() <= 1e-7 {
        return;
    }
    for blk in q8.chunks_exact_mut(34) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * factor;
        let dh = f32_to_f16(d).to_le_bytes();
        blk[0] = dh[0];
        blk[1] = dh[1];
    }
}

pub fn quantize_f32_rows_to_q(vals: &[f32], to_q4: bool) -> Vec<u8> {
    let nblk = vals.len() / 32;
    let blk_out = if to_q4 { 18usize } else { 34usize };
    let mut out = vec![0u8; nblk * blk_out];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .max(1);
    let blks_per_t = (nblk + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(blks_per_t * blk_out).enumerate() {
            let b0 = ti * blks_per_t;
            let cnt = dst_chunk.len() / blk_out;
            let src_chunk = &vals[b0 * 32..(b0 + cnt) * 32];
            sc.spawn(move || {
                for i in 0..cnt {
                    let arr: &[f32; 32] = src_chunk[i * 32..(i + 1) * 32].try_into().unwrap();
                    if to_q4 {
                        quantize_32_to_q4_0(arr, &mut dst_chunk[i * 18..(i + 1) * 18]);
                    } else {
                        quantize_32_to_q8_0(arr, &mut dst_chunk[i * 34..(i + 1) * 34]);
                    }
                }
            });
        }
    });
    out
}

pub fn quantize_row_f32_to_q4_soa(vals: &[f32], dst_row: &mut [u8]) {
    let nblk = vals.len() / 32;
    let scales_off = nblk * 16;
    for b in 0..nblk {
        let slice = &vals[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > amax {
                amax = a;
                max_v = v;
            }
        }
        let d4 = max_v / -8.0f32;
        let inv = if d4 != 0.0f32 { 1.0f32 / d4 } else { 0.0f32 };
        let dh = f32_to_f16(d4).to_le_bytes();
        dst_row[scales_off + b * 2] = dh[0];
        dst_row[scales_off + b * 2 + 1] = dh[1];
        let dq = &mut dst_row[b * 16..(b + 1) * 16];
        for j in 0..16 {
            let q0 = ((slice[j] * inv + 8.5f32) as i32).clamp(0, 15) as u8;
            let q1 = ((slice[j + 16] * inv + 8.5f32) as i32).clamp(0, 15) as u8;
            dq[j] = q0 | (q1 << 4);
        }
    }
}

pub fn convert_gguf_to_q4_soa(ggml_type: u32, src: &[u8], n_out: usize, n_in: usize) -> Vec<u8> {
    let nblk = n_in / 32;
    let rbytes = nblk * 16 + ((nblk * 2 + 15) & !15);
    let (blk_elems, blk_bytes) = rad_gguf::ggml_type_block(ggml_type);
    let blk_elems = blk_elems as usize;
    let blk_bytes = blk_bytes as usize;
    let src_row_bytes = (n_in / blk_elems) * blk_bytes;
    let mut out = vec![0u8; n_out * rbytes];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(n_out.max(1));
    let rows_per_t = (n_out + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(rows_per_t * rbytes).enumerate() {
            let r0 = ti * rows_per_t;
            let cnt = dst_chunk.len() / rbytes;
            let src_chunk = &src[r0 * src_row_bytes..(r0 + cnt) * src_row_bytes];
            sc.spawn(move || {
                let mut row_f = vec![0.0f32; n_in];
                let blks_per_row = n_in / blk_elems;
                for ri in 0..cnt {
                    let srow = &src_chunk[ri * src_row_bytes..(ri + 1) * src_row_bytes];
                    for b in 0..blks_per_row {
                        dequant_block_to_f32(
                            ggml_type,
                            &srow[b * blk_bytes..(b + 1) * blk_bytes],
                            &mut row_f[b * blk_elems..(b + 1) * blk_elems],
                        );
                    }
                    quantize_row_f32_to_q4_soa(&row_f, &mut dst_chunk[ri * rbytes..(ri + 1) * rbytes]);
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq1_s_and_iq1_m_dequant_exact() {
        let mut blk_s = [0u8; 50];
        let d_bits = f32_to_f16(1.0f32).to_le_bytes();
        blk_s[0] = d_bits[0];
        blk_s[1] = d_bits[1];
        blk_s[34] = 0x00;
        blk_s[35] = 0x80;
        let mut out_s = [0.0f32; 256];
        dequant_block_to_f32(19, &blk_s, &mut out_s);
        for j in 0..8 {
            assert!((out_s[j] - (-1.125f32)).abs() < 1e-5, "iq1_s[{j}]={}", out_s[j]);
        }
        assert!((out_s[32] - (-0.875f32)).abs() < 1e-5, "iq1_s[32]={}", out_s[32]);

        let mut blk_m = [0u8; 56];
        let one_h = f32_to_f16(1.0f32);
        let sc0 = ((one_h & 0x000f) << 12) | 0;
        let sc1 = ((one_h & 0x00f0) << 8) | 0;
        let sc2 = ((one_h & 0x0f00) << 4) | 0;
        let sc3 = (one_h & 0xf000) | 0;
        for (k, w) in [sc0, sc1, sc2, sc3].iter().enumerate() {
            let b = w.to_le_bytes();
            blk_m[48 + k * 2] = b[0];
            blk_m[48 + k * 2 + 1] = b[1];
        }
        blk_m[32] = 0x08;
        let mut out_m = [0.0f32; 256];
        dequant_block_to_f32(29, &blk_m, &mut out_m);
        for j in 0..8 {
            assert!((out_m[j] - (-1.125f32)).abs() < 1e-5, "iq1_m[{j}]={}", out_m[j]);
        }
        for j in 8..16 {
            assert!((out_m[j] - (-0.875f32)).abs() < 1e-5, "iq1_m[{j}]={}", out_m[j]);
        }
    }
}
