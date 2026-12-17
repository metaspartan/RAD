pub const TILE_DIM: usize = 32;
pub const FACE_DIM: usize = 16;
pub const TILE_ELEMS: usize = TILE_DIM * TILE_DIM;
pub const BFP8_TILE_BYTES: usize = 64 + TILE_ELEMS;
pub const BFP4_TILE_BYTES: usize = 64 + TILE_ELEMS / 2;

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
pub fn div_ceil(a: usize, b: usize) -> usize {
    (a + b - 1) / b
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
            let shared_exp = (raw_exp + 1).clamp(1, 254);
            exps[grp] = shared_exp as u8;
            let scale = f32::from_bits((shared_exp as u32) << 23) / 128.0;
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
            let scale = f32::from_bits((e as u32) << 23) / 128.0;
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
            let shared_exp = (raw_exp + 1).clamp(1, 254);
            exps[grp] = shared_exp as u8;
            let scale = f32::from_bits((shared_exp as u32) << 23) / 8.0;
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
            let scale = f32::from_bits((e as u32) << 23) / 8.0;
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
