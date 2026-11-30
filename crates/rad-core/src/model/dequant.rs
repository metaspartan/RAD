fn f16_to_f32(h: u16) -> f32 {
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
        let bits = sign | (((e + 127) as u32) << 23) | (f << 13);
        f32::from_bits(bits)
    } else if exp == 31 {
        let bits = sign | 0x7f80_0000 | (frac << 13);
        f32::from_bits(bits)
    } else {
        let bits = sign | ((exp + 112) << 23) | (frac << 13);
        f32::from_bits(bits)
    }
}

fn f32_to_f16(x: f32) -> u16 {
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
fn quantize_32_to_q8_0(vals: &[f32; 32], dst: &mut [u8]) {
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

fn dequant_block_q4_k(blk: &[u8], dst: &mut [u8]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let sc = &blk[4..16];
    let qs = &blk[16..144];
    let mut v0 = [0.0f32; 32];
    let mut v1 = [0.0f32; 32];
    for c in 0..4 {
        let is = c * 2;
        let (sc1, m1) = get_scale_min_k4(is, sc);
        let (sc2, m2) = get_scale_min_k4(is + 1, sc);
        let d1 = d * sc1 as f32;
        let min1 = dmin * m1 as f32;
        let d2 = d * sc2 as f32;
        let min2 = dmin * m2 as f32;
        let q = &qs[c * 32..(c + 1) * 32];
        for l in 0..32 {
            v0[l] = d1 * (q[l] & 0x0f) as f32 - min1;
            v1[l] = d2 * (q[l] >> 4) as f32 - min2;
        }
        quantize_32_to_q8_0(&v0, &mut dst[(is * 34)..((is + 1) * 34)]);
        quantize_32_to_q8_0(&v1, &mut dst[((is + 1) * 34)..((is + 2) * 34)]);
    }
}

fn dequant_block_q5_k(blk: &[u8], dst: &mut [u8]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let sc = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let mut u1 = 1u8;
    let mut u2 = 2u8;
    let mut v0 = [0.0f32; 32];
    let mut v1 = [0.0f32; 32];
    for c in 0..4 {
        let is = c * 2;
        let (sc1, m1) = get_scale_min_k4(is, sc);
        let (sc2, m2) = get_scale_min_k4(is + 1, sc);
        let d1 = d * sc1 as f32;
        let min1 = dmin * m1 as f32;
        let d2 = d * sc2 as f32;
        let min2 = dmin * m2 as f32;
        let q = &qs[c * 32..(c + 1) * 32];
        for l in 0..32 {
            let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
            let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
            v0[l] = d1 * ((q[l] & 0x0f) + h1) as f32 - min1;
            v1[l] = d2 * ((q[l] >> 4) + h2) as f32 - min2;
        }
        quantize_32_to_q8_0(&v0, &mut dst[(is * 34)..((is + 1) * 34)]);
        quantize_32_to_q8_0(&v1, &mut dst[((is + 1) * 34)..((is + 2) * 34)]);
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn dequant_block_q6_k(blk: &[u8], dst: &mut [u8]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
    let mut v = [[0.0f32; 32]; 4];
    for half in 0..2 {
        let ql_h = &ql[half * 64..];
        let qh_h = &qh[half * 32..];
        let sc_h = &sc[half * 8..];
        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql_h[l] & 0x0f) | (((qh_h[l] >> 0) & 3) << 4)) as i8) - 32;
            let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i8) - 32;
            let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8) - 32;
            let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8) - 32;
            v[0][l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
            v[1][l] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
            v[2][l] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
            v[3][l] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
        }
        let b0 = half * 4;
        for q in 0..4 {
            quantize_32_to_q8_0(&v[q], &mut dst[((b0 + q) * 34)..((b0 + q + 1) * 34)]);
        }
    }
}

fn dequant_block_q4_0(blk: &[u8], dst: &mut [u8]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let qs = &blk[2..18];
    let mut vals = [0.0f32; 32];
    for j in 0..16 {
        vals[j] = d * (((qs[j] & 0x0f) as i32) - 8) as f32;
        vals[j + 16] = d * (((qs[j] >> 4) as i32) - 8) as f32;
    }
    quantize_32_to_q8_0(&vals, dst);
}

fn dequant_block_q4_1(blk: &[u8], dst: &mut [u8]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let qs = &blk[4..20];
    let mut vals = [0.0f32; 32];
    for j in 0..16 {
        vals[j] = d * (qs[j] & 0x0f) as f32 + m;
        vals[j + 16] = d * (qs[j] >> 4) as f32 + m;
    }
    quantize_32_to_q8_0(&vals, dst);
}

fn dequant_block_f16(blk: &[u8], dst: &mut [u8]) {
    let mut vals = [0.0f32; 32];
    for j in 0..32 {
        vals[j] = f16_to_f32(u16::from_le_bytes([blk[j * 2], blk[j * 2 + 1]]));
    }
    quantize_32_to_q8_0(&vals, dst);
}

pub fn is_convertible_to_q8_0(ggml_type: u32) -> bool {
    matches!(ggml_type, 1 | 2 | 3 | 12 | 13 | 14)
}

pub fn convert_to_q8_0(ggml_type: u32, src: &[u8]) -> Vec<u8> {
    let (in_bsize, out_bsize): (usize, usize) = match ggml_type {
        1 => (64, 34),
        2 => (18, 34),
        3 => (20, 34),
        12 => (144, 8 * 34),
        13 => (176, 8 * 34),
        14 => (210, 8 * 34),
        _ => unreachable!(),
    };
    let n_blks = src.len() / in_bsize;
    let mut out = vec![0u8; n_blks * out_bsize];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).max(1);
    let blks_per_t = (n_blks + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        for (ti, dst_chunk) in out.chunks_mut(blks_per_t * out_bsize).enumerate() {
            let b0 = ti * blks_per_t;
            let cnt = dst_chunk.len() / out_bsize;
            let src_chunk = &src[b0 * in_bsize..(b0 + cnt) * in_bsize];
            sc.spawn(move || {
                for i in 0..cnt {
                    let sb = &src_chunk[i * in_bsize..(i + 1) * in_bsize];
                    let db = &mut dst_chunk[i * out_bsize..(i + 1) * out_bsize];
                    match ggml_type {
                        1 => dequant_block_f16(sb, db),
                        2 => dequant_block_q4_0(sb, db),
                        3 => dequant_block_q4_1(sb, db),
                        12 => dequant_block_q4_k(sb, db),
                        13 => dequant_block_q5_k(sb, db),
                        14 => dequant_block_q6_k(sb, db),
                        _ => unreachable!(),
                    }
                }
            });
        }
    });
    out
}
