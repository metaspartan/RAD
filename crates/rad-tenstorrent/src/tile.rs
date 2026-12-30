pub const TILE_DIM: usize = 32;
pub const FACE_DIM: usize = 16;
pub const TILE_ELEMS: usize = TILE_DIM * TILE_DIM;
pub const BFP8_TILE_BYTES: usize = 64 + TILE_ELEMS;
pub const BFP4_TILE_BYTES: usize = 64 + TILE_ELEMS / 2;
pub const Q4_0_BLOCK_ELEMS: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const Q8_0_BLOCK_BYTES: usize = 34;

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let mut bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    bits = bits.wrapping_add(0x7FFF + lsb);
    (bits >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = (x >> 16) & 0x8000u32;
    let exp = ((x >> 23) & 0xFFu32) as i32 - 127 + 15;
    let mant = x & 0x007F_FFFFu32;
    if exp <= 0 {
        if exp < -10 {
            return sign as u16;
        }
        let m = (mant | 0x0080_0000u32) >> (1 - exp);
        return (sign | ((m + 0x0000_1000u32) >> 13)) as u16;
    }
    if exp >= 31 {
        return (sign | 0x7C00u32) as u16;
    }
    (sign | ((exp as u32) << 10) | ((mant + 0x0000_1000u32) >> 13)) as u16
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000u16) as u32) << 16;
    let mut exp = ((h >> 10) & 0x1Fu16) as u32;
    let mut mant = (h & 0x03FFu16) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            exp = 1;
            while (mant & 0x0400u32) == 0 {
                mant <<= 1;
                exp = exp.wrapping_sub(1);
            }
            mant &= 0x03FFu32;
            sign | ((exp.wrapping_add(112)) << 23) | (mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000u32 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn div_ceil(a: usize, b: usize) -> usize {
    (a + b - 1) / b
}

pub fn fwht_pow2_inplace(v: &mut [f32]) {
    let n = v.len();
    debug_assert!(n.is_power_of_two());
    let mut len = 1usize;
    while len < n {
        let mut i = 0usize;
        while i < n {
            for j in 0..len {
                let a = v[i + j];
                let b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
            i += len << 1;
        }
        len <<= 1;
    }
    let inv = 1.0 / (n as f32).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

pub fn encode_q4_0_rows(src: &[f32], n_out: usize, n_in: usize) -> Vec<u8> {
    assert!(n_in % Q4_0_BLOCK_ELEMS == 0);
    let n_blk = n_in / Q4_0_BLOCK_ELEMS;
    let mut out = vec![0u8; n_out * n_blk * Q4_0_BLOCK_BYTES];
    for r in 0..n_out {
        let row = &src[r * n_in..(r + 1) * n_in];
        for b in 0..n_blk {
            let blk = &row[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            for &v in blk {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 7.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let dst = &mut out[(r * n_blk + b) * Q4_0_BLOCK_BYTES..(r * n_blk + b + 1) * Q4_0_BLOCK_BYTES];
            let dh = f32_to_f16(d);
            dst[0] = (dh & 0xFF) as u8;
            dst[1] = (dh >> 8) as u8;
            for j in 0..16 {
                let lo = ((blk[j] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                let hi = ((blk[j + 16] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                dst[2 + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
        }
    }
    out
}

pub fn encode_janght_rows(src: &[f32], n_out: usize, n_in: usize) -> Vec<u8> {
    assert!(n_in % Q4_0_BLOCK_ELEMS == 0);
    let mut rotated = src.to_vec();
    let n_blk = n_in / Q4_0_BLOCK_ELEMS;
    for r in 0..n_out {
        for b in 0..n_blk {
            let start = r * n_in + b * 32;
            fwht_pow2_inplace(&mut rotated[start..start + 32]);
        }
    }
    encode_q4_0_rows(&rotated, n_out, n_in)
}

pub fn tilize_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let rt = div_ceil(rows, TILE_DIM);
    let ct = div_ceil(cols, TILE_DIM);
    let mut out = vec![0.0f32; rt * ct * TILE_ELEMS];
    for tr in 0..rt {
        for tc in 0..ct {
            let tile_base = (tr * ct + tc) * TILE_ELEMS;
            for face in 0..4 {
                let fr = (face / 2) * FACE_DIM;
                let fc = (face % 2) * FACE_DIM;
                let face_base = tile_base + face * 256;
                for r in 0..FACE_DIM {
                    let gr = tr * TILE_DIM + fr + r;
                    if gr >= rows {
                        continue;
                    }
                    for c in 0..FACE_DIM {
                        let gc = tc * TILE_DIM + fc + c;
                        if gc < cols {
                            out[face_base + r * FACE_DIM + c] = src[gr * cols + gc];
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn untilize_f32(tiled: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let rt = div_ceil(rows, TILE_DIM);
    let ct = div_ceil(cols, TILE_DIM);
    let mut out = vec![0.0f32; rows * cols];
    for tr in 0..rt {
        for tc in 0..ct {
            let tile_base = (tr * ct + tc) * TILE_ELEMS;
            for face in 0..4 {
                let fr = (face / 2) * FACE_DIM;
                let fc = (face % 2) * FACE_DIM;
                let face_base = tile_base + face * 256;
                for r in 0..FACE_DIM {
                    let gr = tr * TILE_DIM + fr + r;
                    if gr >= rows {
                        continue;
                    }
                    for c in 0..FACE_DIM {
                        let gc = tc * TILE_DIM + fc + c;
                        if gc < cols {
                            out[gr * cols + gc] = tiled[face_base + r * FACE_DIM + c];
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn encode_bfp8_tiles(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let tiled = tilize_f32(src, rows, cols);
    let n_tiles = tiled.len() / TILE_ELEMS;
    let mut out = vec![0u8; n_tiles * BFP8_TILE_BYTES];
    for t in 0..n_tiles {
        let t_src = &tiled[t * TILE_ELEMS..(t + 1) * TILE_ELEMS];
        let t_dst = &mut out[t * BFP8_TILE_BYTES..(t + 1) * BFP8_TILE_BYTES];
        let (exps, mats) = t_dst.split_at_mut(64);
        for grp in 0..64 {
            let row = &t_src[grp * 16..(grp + 1) * 16];
            let mut max_abs = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                exps[grp] = 0;
                mats[grp * 16..(grp + 1) * 16].fill(0);
                continue;
            }
            let bits = max_abs.to_bits();
            let raw_exp = ((bits >> 23) & 0xFF) as i32;
            let mut shared_exp = raw_exp.clamp(1, 254);
            let mut scale = f32::from_bits((shared_exp as u32) << 23) / 64.0;
            if (max_abs / scale).round() > 127.0 && shared_exp < 254 {
                shared_exp += 1;
                scale = f32::from_bits((shared_exp as u32) << 23) / 64.0;
            }
            exps[grp] = shared_exp as u8;
            let inv_scale = 1.0 / scale;
            for i in 0..16 {
                let v = row[i];
                let sign = if v < 0.0 { 0x80u8 } else { 0x00u8 };
                let q = (v.abs() * inv_scale).round().clamp(0.0, 127.0) as u8;
                mats[grp * 16 + i] = sign | q;
            }
        }
    }
    out
}

pub fn decode_bfp8_tiles(encoded: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let rt = div_ceil(rows, TILE_DIM);
    let ct = div_ceil(cols, TILE_DIM);
    let n_tiles = rt * ct;
    let mut tiled = vec![0.0f32; n_tiles * TILE_ELEMS];
    for t in 0..n_tiles {
        let t_src = &encoded[t * BFP8_TILE_BYTES..(t + 1) * BFP8_TILE_BYTES];
        let exps = &t_src[..64];
        let mats = &t_src[64..];
        let t_dst = &mut tiled[t * TILE_ELEMS..(t + 1) * TILE_ELEMS];
        for grp in 0..64 {
            let e = exps[grp];
            if e == 0 {
                continue;
            }
            let scale = f32::from_bits((e as u32) << 23) / 64.0;
            for i in 0..16 {
                let q = mats[grp * 16 + i];
                let mag = (q & 0x7F) as f32 * scale;
                t_dst[grp * 16 + i] = if (q & 0x80) != 0 { -mag } else { mag };
            }
        }
    }
    untilize_f32(&tiled, rows, cols)
}

pub fn encode_bfp4_tiles(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let tiled = tilize_f32(src, rows, cols);
    let n_tiles = tiled.len() / TILE_ELEMS;
    let mut out = vec![0u8; n_tiles * BFP4_TILE_BYTES];
    for t in 0..n_tiles {
        let t_src = &tiled[t * TILE_ELEMS..(t + 1) * TILE_ELEMS];
        let t_dst = &mut out[t * BFP4_TILE_BYTES..(t + 1) * BFP4_TILE_BYTES];
        let (exps, mats) = t_dst.split_at_mut(64);
        for grp in 0..64 {
            let row = &t_src[grp * 16..(grp + 1) * 16];
            let mut max_abs = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                exps[grp] = 0;
                mats[grp * 8..(grp + 1) * 8].fill(0);
                continue;
            }
            let bits = max_abs.to_bits();
            let raw_exp = ((bits >> 23) & 0xFF) as i32;
            let mut shared_exp = raw_exp.clamp(1, 254);
            let mut scale = f32::from_bits((shared_exp as u32) << 23) / 4.0;
            if (max_abs / scale).round() > 7.0 && shared_exp < 254 {
                shared_exp += 1;
                scale = f32::from_bits((shared_exp as u32) << 23) / 4.0;
            }
            exps[grp] = shared_exp as u8;
            let inv_scale = 1.0 / scale;
            for pair in 0..8 {
                let v0 = row[pair * 2];
                let v1 = row[pair * 2 + 1];
                let n0 = (if v0 < 0.0 { 0x08u8 } else { 0u8 }) | (v0.abs() * inv_scale).round().clamp(0.0, 7.0) as u8;
                let n1 = (if v1 < 0.0 { 0x08u8 } else { 0u8 }) | (v1.abs() * inv_scale).round().clamp(0.0, 7.0) as u8;
                mats[grp * 8 + pair] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
            }
        }
    }
    out
}

pub fn decode_bfp4_tiles(encoded: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let rt = div_ceil(rows, TILE_DIM);
    let ct = div_ceil(cols, TILE_DIM);
    let n_tiles = rt * ct;
    let mut tiled = vec![0.0f32; n_tiles * TILE_ELEMS];
    for t in 0..n_tiles {
        let t_src = &encoded[t * BFP4_TILE_BYTES..(t + 1) * BFP4_TILE_BYTES];
        let exps = &t_src[..64];
        let mats = &t_src[64..];
        let t_dst = &mut tiled[t * TILE_ELEMS..(t + 1) * TILE_ELEMS];
        for grp in 0..64 {
            let e = exps[grp];
            if e == 0 {
                continue;
            }
            let scale = f32::from_bits((e as u32) << 23) / 4.0;
            for pair in 0..8 {
                let b = mats[grp * 8 + pair];
                let n0 = b & 0x0F;
                let n1 = (b >> 4) & 0x0F;
                let m0 = (n0 & 0x07) as f32 * scale;
                let m1 = (n1 & 0x07) as f32 * scale;
                t_dst[grp * 16 + pair * 2] = if (n0 & 0x08) != 0 { -m0 } else { m0 };
                t_dst[grp * 16 + pair * 2 + 1] = if (n1 & 0x08) != 0 { -m1 } else { m1 };
            }
        }
    }
    untilize_f32(&tiled, rows, cols)
}
