use anyhow::{anyhow, Result};
use rad_hip::DevBuf;
use crate::safetensors::ShardedSafetensors;
use crate::weights::{
    convert_q8_host_to_gpu_q4, dequant, dev_alloc, dev_copy_from, upload_bytes, upload_f32,
    GpuLinear, LinearFormat,
};

pub const EXL3_INT8_MUL1: u32 = 0x00DC_D12D;
pub const EXL3_STD_MUL1: u32 = 0x83DC_D12D;
pub const EXL3_STD_MCG: u32 = 0xCBAC_1FED;
pub const EXL3_INT8_GRID_STEP: f32 = 4.0 * 887.0 / 131072.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exl3Codebook {
    Int8,
    Mul1(u32),
    Mcg(u32),
    ThreeInst,
}

#[derive(Debug, Clone, Copy)]
pub struct Exl3Meta {
    pub n_out: usize,
    pub n_in: usize,
    pub bits: usize,
    pub half_k: bool,
    pub tile_u16: usize,
    pub codebook: Exl3Codebook,
}

#[inline]
pub fn weight_prefix(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

pub fn has_exl3(st: &ShardedSafetensors, name: &str) -> bool {
    let p = weight_prefix(name);
    st.has_tensor(&format!("{p}.trellis"))
        && st.has_tensor(&format!("{p}.suh"))
        && st.has_tensor(&format!("{p}.svh"))
}

pub fn has_int8_w32(st: &ShardedSafetensors, name: &str) -> bool {
    let p = weight_prefix(name);
    st.has_tensor(&format!("{p}.int8_w32"))
        && st.has_tensor(&format!("{p}.int8_w32_scales"))
}

pub fn matrix_shape(st: &ShardedSafetensors, name: &str) -> Option<Vec<usize>> {
    let p = weight_prefix(name);
    if let Ok((t, _)) = st.tensor_bytes(&format!("{p}.trellis")) {
        if t.shape.len() == 3 && st.has_tensor(&format!("{p}.suh")) && st.has_tensor(&format!("{p}.svh")) {
            return Some(vec![t.shape[1] * 16, t.shape[0] * 16]);
        }
    }
    if let Ok((t, _)) = st.tensor_bytes(&format!("{p}.int8_w32")) {
        if t.shape.len() == 2 && st.has_tensor(&format!("{p}.int8_w32_scales")) {
            return Some(t.shape.clone());
        }
    }
    None
}

fn read_scalar_u32(st: &ShardedSafetensors, name: &str) -> Option<u32> {
    let (t, b) = st.tensor_bytes(name).ok()?;
    match t.dtype.as_str() {
        "U32" | "I32" if b.len() >= 4 => Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        "U64" | "I64" if b.len() >= 8 => Some(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as u32),
        "U16" | "I16" if b.len() >= 2 => Some(u16::from_le_bytes([b[0], b[1]]) as u32),
        _ => None,
    }
}

pub fn exl3_meta(st: &ShardedSafetensors, name: &str) -> Result<Exl3Meta> {
    let p = weight_prefix(name);
    let (t, _) = st.tensor_bytes(&format!("{p}.trellis"))?;
    if t.shape.len() != 3 {
        anyhow::bail!("exl3 trellis {name} expected 3D shape, got {:?}", t.shape);
    }
    let k_tiles = t.shape[0];
    let n_tiles = t.shape[1];
    let tile_u16 = t.shape[2];
    if tile_u16 < 16 || (tile_u16 & 7) != 0 {
        anyhow::bail!("unsupported exl3 tile_u16={tile_u16} for {name}");
    }
    let bits = tile_u16 / 16;
    let half_k = (tile_u16 % 16) == 8;
    let codebook = if let Some(m) = read_scalar_u32(st, &format!("{p}.mul1")) {
        if m == EXL3_INT8_MUL1 {
            Exl3Codebook::Int8
        } else {
            Exl3Codebook::Mul1(m)
        }
    } else if let Some(m) = read_scalar_u32(st, &format!("{p}.mcg")) {
        Exl3Codebook::Mcg(m)
    } else {
        Exl3Codebook::ThreeInst
    };
    Ok(Exl3Meta {
        n_out: n_tiles * 16,
        n_in: k_tiles * 16,
        bits,
        half_k,
        tile_u16,
        codebook,
    })
}

pub fn is_native_exl3_i8(st: &ShardedSafetensors, name: &str) -> bool {
    if !has_exl3(st, name) {
        return false;
    }
    match exl3_meta(st, name) {
        Ok(m) => {
            m.codebook == Exl3Codebook::Int8
                && !m.half_k
                && (2..=8).contains(&m.bits)
                && (m.n_in % 128) == 0
                && (m.n_out % 128) == 0
        }
        Err(_) => false,
    }
}

#[inline]
pub fn decode_state_i8(state: u32) -> i8 {
    let x = state.wrapping_mul(EXL3_INT8_MUL1);
    let b = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
    (((b as i32) - 509) >> 2) as i8
}

#[inline]
fn decode_state_f32(state: u32, cb: Exl3Codebook) -> f32 {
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

fn build_lut(cb: Exl3Codebook) -> Vec<f32> {
    let mut lut = vec![0.0f32; 65536];
    for s in 0..65536u32 {
        lut[s as usize] = decode_state_f32(s, cb);
    }
    lut
}

#[inline]
pub fn fwht128_inplace(x: &mut [f32]) {
    let mut len = 1usize;
    while len < 128 {
        let step = len << 1;
        let mut i = 0usize;
        while i < 128 {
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
    const INV_SQRT128: f32 = 0.08838834764831845;
    for v in x.iter_mut().take(128) {
        *v *= INV_SQRT128;
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], word_idx: usize) -> u32 {
    let o = word_idx * 4;
    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

fn decode_tile_to_block(
    tile_bytes: &[u8],
    meta: Exl3Meta,
    lut: &[f32],
    k_base: usize,
    c_base: usize,
    n_in: usize,
    out_chunk: &mut [f32],
) {
    let nwords = meta.tile_u16 / 2;
    let nbits = (meta.tile_u16 * 16) as u32;
    let is_i8 = meta.codebook == Exl3Codebook::Int8;
    let bits = meta.bits as u32;
    if !meta.half_k {
        for t in 0..256u32 {
            let p0 = ((t + 1) * bits + nbits - 16) % nbits;
            let wi = (p0 >> 5) as usize;
            let wi1 = if wi + 1 >= nwords { 0 } else { wi + 1 };
            let sh = 48u32 - (p0 & 31);
            let merged = ((read_u32_le(tile_bytes, wi) as u64) << 32) | (read_u32_le(tile_bytes, wi1) as u64);
            let st = ((merged >> sh) & 0xFFFF) as usize;
            let lane = (t >> 3) as usize;
            let j = (t & 7) as usize;
            let (rk, cn) = if is_i8 {
                (8 * (lane >> 4) + j, lane & 15)
            } else {
                (2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1), (lane >> 2) + 8 * (j >> 2))
            };
            out_chunk[(c_base + cn) * n_in + (k_base + rk)] = lut[st];
        }
    } else {
        let bits_x2 = (meta.bits * 2 + 1) as u32;
        for t in 0..256u32 {
            let end_b = ((t + 1) * bits_x2) / 2;
            let p0 = (end_b + nbits - 16) % nbits;
            let wi = (p0 >> 5) as usize;
            let wi1 = if wi + 1 >= nwords { 0 } else { wi + 1 };
            let sh = 48u32 - (p0 & 31);
            let merged = ((read_u32_le(tile_bytes, wi) as u64) << 32) | (read_u32_le(tile_bytes, wi1) as u64);
            let st = ((merged >> sh) & 0xFFFF) as usize;
            let lane = (t >> 3) as usize;
            let j = (t & 7) as usize;
            let (rk, cn) = if is_i8 {
                (8 * (lane >> 4) + j, lane & 15)
            } else {
                (2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1), (lane >> 2) + 8 * (j >> 2))
            };
            out_chunk[(c_base + cn) * n_in + (k_base + rk)] = lut[st];
        }
    }
}

fn decode_exl3_chunk_128(
    trellis_bytes: &[u8],
    suh: &[f32],
    svh: &[f32],
    meta: Exl3Meta,
    lut: &[f32],
    nb: usize,
    chunk_f32: &mut [f32],
    col_buf: &mut [f32; 128],
) {
    let n_in = meta.n_in;
    let k_tiles = n_in / 16;
    let n_tiles = meta.n_out / 16;
    let tile_bytes = meta.tile_u16 * 2;
    let rows_in_chunk = (meta.n_out - nb * 128).min(128);
    let dt_cnt = rows_in_chunk / 16;
    chunk_f32.fill(0.0f32);
    for kt in 0..k_tiles {
        for dt in 0..dt_cnt {
            let nt = nb * 8 + dt;
            let off = (kt * n_tiles + nt) * tile_bytes;
            decode_tile_to_block(
                &trellis_bytes[off..off + tile_bytes],
                meta,
                lut,
                kt * 16,
                dt * 16,
                n_in,
                chunk_f32,
            );
        }
    }
    let k_blocks = n_in / 128;
    for c in 0..rows_in_chunk {
        let row = &mut chunk_f32[c * n_in..(c + 1) * n_in];
        for g in 0..k_blocks {
            fwht128_inplace(&mut row[g * 128..(g + 1) * 128]);
        }
        for k in 0..n_in {
            row[k] *= suh[k];
        }
    }
    if rows_in_chunk == 128 {
        let svh_blk = &svh[nb * 128..(nb + 1) * 128];
        for k in 0..n_in {
            for c in 0..128 {
                col_buf[c] = chunk_f32[c * n_in + k];
            }
            fwht128_inplace(col_buf);
            for c in 0..128 {
                chunk_f32[c * n_in + k] = col_buf[c] * svh_blk[c];
            }
        }
    } else {
        for c in 0..rows_in_chunk {
            let s = svh[nb * 128 + c];
            let row = &mut chunk_f32[c * n_in..(c + 1) * n_in];
            for v in row.iter_mut() {
                *v *= s;
            }
        }
    }
}

pub fn decode_exl3_matrix_f32(st: &ShardedSafetensors, name: &str) -> Result<Vec<f32>> {
    let p = weight_prefix(name);
    let meta = exl3_meta(st, name)?;
    let (_, tr_bytes) = st.tensor_bytes(&format!("{p}.trellis"))?;
    let (su_t, su_b) = st.tensor_bytes(&format!("{p}.suh"))?;
    let (sv_t, sv_b) = st.tensor_bytes(&format!("{p}.svh"))?;
    let suh = dequant::decode_st_to_f32(&su_t.dtype, su_b);
    let svh = dequant::decode_st_to_f32(&sv_t.dtype, sv_b);
    let lut = build_lut(meta.codebook);
    let n_chunks = (meta.n_out + 127) / 128;
    let mut out = vec![0.0f32; meta.n_out * meta.n_in];
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).max(1);
    let chunks_per_t = (n_chunks + n_thr - 1) / n_thr;
    let stride_chunk = 128 * meta.n_in;
    std::thread::scope(|sc| {
        for (ti, slice) in out.chunks_mut(chunks_per_t * stride_chunk).enumerate() {
            let c0 = ti * chunks_per_t;
            let c_end = (c0 + chunks_per_t).min(n_chunks);
            let suh_r = &suh;
            let svh_r = &svh;
            let lut_r = &lut;
            sc.spawn(move || {
                let mut col_buf = [0.0f32; 128];
                let mut scratch = vec![0.0f32; stride_chunk];
                for nb in c0..c_end {
                    let rows = (meta.n_out - nb * 128).min(128);
                    let dst_off = (nb - c0) * stride_chunk;
                    if rows == 128 {
                        decode_exl3_chunk_128(
                            tr_bytes,
                            suh_r,
                            svh_r,
                            meta,
                            lut_r,
                            nb,
                            &mut slice[dst_off..dst_off + stride_chunk],
                            &mut col_buf,
                        );
                    } else {
                        decode_exl3_chunk_128(
                            tr_bytes,
                            suh_r,
                            svh_r,
                            meta,
                            lut_r,
                            nb,
                            &mut scratch,
                            &mut col_buf,
                        );
                        slice[dst_off..dst_off + rows * meta.n_in]
                            .copy_from_slice(&scratch[..rows * meta.n_in]);
                    }
                }
            });
        }
    });
    Ok(out)
}

pub fn decode_exl3_matrix_q8_0(st: &ShardedSafetensors, name: &str) -> Result<(Vec<u8>, usize, usize)> {
    let p = weight_prefix(name);
    let meta = exl3_meta(st, name)?;
    let (_, tr_bytes) = st.tensor_bytes(&format!("{p}.trellis"))?;
    let (su_t, su_b) = st.tensor_bytes(&format!("{p}.suh"))?;
    let (sv_t, sv_b) = st.tensor_bytes(&format!("{p}.svh"))?;
    let suh = dequant::decode_st_to_f32(&su_t.dtype, su_b);
    let svh = dequant::decode_st_to_f32(&sv_t.dtype, sv_b);
    let lut = build_lut(meta.codebook);
    let nblk = meta.n_in / 32;
    let row_q8 = nblk * 34;
    let mut out_q8 = vec![0u8; meta.n_out * row_q8];
    let n_chunks = (meta.n_out + 127) / 128;
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).max(1);
    let chunks_per_t = (n_chunks + n_thr - 1) / n_thr;
    let chunk_q8_bytes = 128 * row_q8;
    std::thread::scope(|sc| {
        for (ti, slice) in out_q8.chunks_mut(chunks_per_t * chunk_q8_bytes).enumerate() {
            let c0 = ti * chunks_per_t;
            let c_end = (c0 + chunks_per_t).min(n_chunks);
            let suh_r = &suh;
            let svh_r = &svh;
            let lut_r = &lut;
            sc.spawn(move || {
                let mut col_buf = [0.0f32; 128];
                let mut scratch = vec![0.0f32; 128 * meta.n_in];
                for nb in c0..c_end {
                    let rows = (meta.n_out - nb * 128).min(128);
                    decode_exl3_chunk_128(tr_bytes, suh_r, svh_r, meta, lut_r, nb, &mut scratch, &mut col_buf);
                    let dst_base = (nb - c0) * chunk_q8_bytes;
                    for r in 0..rows {
                        let row = &scratch[r * meta.n_in..(r + 1) * meta.n_in];
                        let dst = &mut slice[dst_base + r * row_q8..dst_base + (r + 1) * row_q8];
                        for b in 0..nblk {
                            let arr: &[f32; 32] = row[b * 32..(b + 1) * 32].try_into().unwrap();
                            dequant::quantize_32_to_q8_0(arr, &mut dst[b * 34..(b + 1) * 34]);
                        }
                    }
                }
            });
        }
    });
    Ok((out_q8, meta.n_out, meta.n_in))
}

fn ensure_f16_bytes(dtype: &str, bytes: &[u8]) -> Vec<u8> {
    if dtype == "F16" {
        return bytes.to_vec();
    }
    let vals = dequant::decode_st_to_f32(dtype, bytes);
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&dequant::f32_to_f16(v).to_le_bytes());
    }
    out
}

fn pack_trellis_nb_major(src: &[u8], k_tiles: usize, n_tiles: usize, tile_bytes: usize, dst: &mut [u8]) {
    let n_chunks = n_tiles / 8;
    let blk_bytes = 8 * tile_bytes;
    let src_k_stride = n_tiles * tile_bytes;
    let dst_nb_stride = k_tiles * blk_bytes;
    for nb in 0..n_chunks {
        let s_nb = nb * blk_bytes;
        let d_nb = nb * dst_nb_stride;
        for kt in 0..k_tiles {
            let s0 = kt * src_k_stride + s_nb;
            let d0 = d_nb + kt * blk_bytes;
            dst[d0..d0 + blk_bytes].copy_from_slice(&src[s0..s0 + blk_bytes]);
        }
    }
}

pub fn load_exl3_linear_gpu(
    st: &ShardedSafetensors,
    name: &str,
    bias: Option<DevBuf>,
    target_fmt: LinearFormat,
    allow_native: bool,
) -> Result<GpuLinear> {
    let p = weight_prefix(name);
    let meta = exl3_meta(st, name)?;
    let native_ok = allow_native
        && is_native_exl3_i8(st, name)
        && matches!(target_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
        && unsafe { crate::arch::ops_ext::rad_llm_exl3_i8_supported() != 0 };
    if native_ok {
        let (_, tr_b) = st.tensor_bytes(&format!("{p}.trellis"))?;
        let (su_t, su_b) = st.tensor_bytes(&format!("{p}.suh"))?;
        let (sv_t, sv_b) = st.tensor_bytes(&format!("{p}.svh"))?;
        let su_f16 = ensure_f16_bytes(&su_t.dtype, su_b);
        let sv_f16 = ensure_f16_bytes(&sv_t.dtype, sv_b);
        let mut packed = vec![0u8; tr_b.len() + su_f16.len() + sv_f16.len()];
        let tile_bytes = meta.tile_u16 * 2;
        pack_trellis_nb_major(tr_b, meta.n_in / 16, meta.n_out / 16, tile_bytes, &mut packed[..tr_b.len()]);
        packed[tr_b.len()..tr_b.len() + su_f16.len()].copy_from_slice(&su_f16);
        packed[tr_b.len() + su_f16.len()..].copy_from_slice(&sv_f16);
        return Ok(GpuLinear {
            w: upload_bytes(&packed)?,
            bias,
            fmt: LinearFormat::Exl3I8(meta.bits as u8),
            n_out: meta.n_out,
            n_in: meta.n_in,
            lora: Vec::new(),
        });
    }
    if target_fmt == LinearFormat::F32 || (meta.n_in & 31) != 0 {
        let vals = decode_exl3_matrix_f32(st, name)?;
        return Ok(GpuLinear {
            w: upload_f32(&vals)?,
            bias,
            fmt: LinearFormat::F32,
            n_out: meta.n_out,
            n_in: meta.n_in,
            lora: Vec::new(),
        });
    }
    if target_fmt == LinearFormat::Bf16 {
        let vals = decode_exl3_matrix_f32(st, name)?;
        let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
        let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
        return Ok(GpuLinear {
            w: upload_bytes(raw)?,
            bias,
            fmt: LinearFormat::Bf16,
            n_out: meta.n_out,
            n_in: meta.n_in,
            lora: Vec::new(),
        });
    }
    let (q8, n_out, n_in) = decode_exl3_matrix_q8_0(st, name)?;
    if target_fmt == LinearFormat::Q4_0 {
        Ok(GpuLinear {
            w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?,
            bias,
            fmt: LinearFormat::Q4_0,
            n_out,
            n_in,
            lora: Vec::new(),
        })
    } else {
        Ok(GpuLinear {
            w: upload_bytes(&q8)?,
            bias,
            fmt: LinearFormat::Q8_0,
            n_out,
            n_in,
            lora: Vec::new(),
        })
    }
}

pub fn load_int8_w32_q8_0(st: &ShardedSafetensors, name: &str) -> Result<(Vec<u8>, usize, usize)> {
    let p = weight_prefix(name);
    let (tq, qb) = st.tensor_bytes(&format!("{p}.int8_w32"))?;
    let (ts, sb) = st.tensor_bytes(&format!("{p}.int8_w32_scales"))?;
    if tq.shape.len() != 2 {
        anyhow::bail!("int8_w32 {name} expected 2D shape, got {:?}", tq.shape);
    }
    let n_out = tq.shape[0];
    let n_in = tq.shape[1];
    if (n_in & 31) != 0 {
        anyhow::bail!("int8_w32 {name} n_in={n_in} not multiple of 32");
    }
    let n_blocks = n_out * (n_in / 32);
    let sc_f16 = ensure_f16_bytes(&ts.dtype, sb);
    let mut q8 = vec![0u8; n_blocks * 34];
    for b in 0..n_blocks {
        let dst = &mut q8[b * 34..(b + 1) * 34];
        dst[0] = sc_f16[b * 2];
        dst[1] = sc_f16[b * 2 + 1];
        dst[2..34].copy_from_slice(&qb[b * 32..(b + 1) * 32]);
    }
    Ok((q8, n_out, n_in))
}

pub fn load_int8_w32_f32(st: &ShardedSafetensors, name: &str) -> Result<Vec<f32>> {
    let p = weight_prefix(name);
    let (tq, qb) = st.tensor_bytes(&format!("{p}.int8_w32"))?;
    let (ts, sb) = st.tensor_bytes(&format!("{p}.int8_w32_scales"))?;
    let n_out = tq.shape[0];
    let n_in = tq.shape[1];
    let scales = dequant::decode_st_to_f32(&ts.dtype, sb);
    let n_blocks = n_out * (n_in / 32);
    let mut out = vec![0.0f32; n_out * n_in];
    for b in 0..n_blocks {
        let s = scales[b];
        let src = &qb[b * 32..(b + 1) * 32];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for i in 0..32 {
            dst[i] = (src[i] as i8 as f32) * s;
        }
    }
    Ok(out)
}

pub fn load_int8_w32_linear_gpu(
    st: &ShardedSafetensors,
    name: &str,
    bias: Option<DevBuf>,
    target_fmt: LinearFormat,
) -> Result<GpuLinear> {
    if target_fmt == LinearFormat::F32 {
        let sh = matrix_shape(st, name).ok_or_else(|| anyhow!("missing int8_w32 shape {name}"))?;
        let vals = load_int8_w32_f32(st, name)?;
        return Ok(GpuLinear {
            w: upload_f32(&vals)?,
            bias,
            fmt: LinearFormat::F32,
            n_out: sh[0],
            n_in: sh[1],
            lora: Vec::new(),
        });
    }
    if target_fmt == LinearFormat::Bf16 {
        let sh = matrix_shape(st, name).ok_or_else(|| anyhow!("missing int8_w32 shape {name}"))?;
        let vals = load_int8_w32_f32(st, name)?;
        let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
        let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
        return Ok(GpuLinear {
            w: upload_bytes(raw)?,
            bias,
            fmt: LinearFormat::Bf16,
            n_out: sh[0],
            n_in: sh[1],
            lora: Vec::new(),
        });
    }
    let (q8, n_out, n_in) = load_int8_w32_q8_0(st, name)?;
    if target_fmt == LinearFormat::Q4_0 {
        Ok(GpuLinear {
            w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?,
            bias,
            fmt: LinearFormat::Q4_0,
            n_out,
            n_in,
            lora: Vec::new(),
        })
    } else {
        Ok(GpuLinear {
            w: upload_bytes(&q8)?,
            bias,
            fmt: LinearFormat::Q8_0,
            n_out,
            n_in,
            lora: Vec::new(),
        })
    }
}

pub fn load_experts_unfused_exl3_i8(
    st: &ShardedSafetensors,
    experts_prefix: &str,
    n_exp: usize,
) -> Result<(DevBuf, DevBuf, DevBuf, (i32, i32, i32), usize, usize, usize)> {
    let load_proj = |proj: &str| -> Result<(DevBuf, i32, usize, usize)> {
        let p0 = format!("{experts_prefix}.0.{proj}.weight");
        let m0 = exl3_meta(st, &p0)?;
        if m0.codebook != Exl3Codebook::Int8 || m0.half_k {
            anyhow::bail!("expert {p0} is not native EXL3-INT8");
        }
        let n_out = m0.n_out;
        let n_in = m0.n_in;
        let bits = m0.bits;
        let k_tiles = n_in / 16;
        let n_tiles = n_out / 16;
        let tile_bytes = m0.tile_u16 * 2;
        let tr_stride = k_tiles * n_tiles * tile_bytes;
        let su_stride = n_in * 2;
        let sv_stride = n_out * 2;
        let su_base = n_exp * tr_stride;
        let sv_base = su_base + n_exp * su_stride;
        let total = sv_base + n_exp * sv_stride;
        let mut host = vec![0u8; total];
        let mut tr_refs: Vec<(&[u8], &str, &[u8], &str, &[u8])> = Vec::with_capacity(n_exp);
        for ei in 0..n_exp {
            let pref = format!("{experts_prefix}.{ei}.{proj}");
            let (_, tr_b) = st.tensor_bytes(&format!("{pref}.trellis"))?;
            let (su_t, su_b) = st.tensor_bytes(&format!("{pref}.suh"))?;
            let (sv_t, sv_b) = st.tensor_bytes(&format!("{pref}.svh"))?;
            if tr_b.len() != tr_stride {
                anyhow::bail!("expert {pref} trellis len {} != {tr_stride}", tr_b.len());
            }
            tr_refs.push((tr_b, su_t.dtype.as_str(), su_b, sv_t.dtype.as_str(), sv_b));
        }
        let (tr_part, rest) = host.split_at_mut(su_base);
        let (su_part, sv_part) = rest.split_at_mut(n_exp * su_stride);
        let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).max(1);
        let exp_per_t = (n_exp + n_thr - 1) / n_thr;
        let refs_slice = &tr_refs;
        std::thread::scope(|sc| {
            for (ti, tr_chunk) in tr_part.chunks_mut(exp_per_t * tr_stride).enumerate() {
                let e0 = ti * exp_per_t;
                let e1 = (e0 + exp_per_t).min(n_exp);
                sc.spawn(move || {
                    for ei in e0..e1 {
                        let (tr_b, _, _, _, _) = refs_slice[ei];
                        let d0 = (ei - e0) * tr_stride;
                        pack_trellis_nb_major(tr_b, k_tiles, n_tiles, tile_bytes, &mut tr_chunk[d0..d0 + tr_stride]);
                    }
                });
            }
        });
        for ei in 0..n_exp {
            let (_, su_dt, su_b, sv_dt, sv_b) = tr_refs[ei];
            if su_dt == "F16" {
                su_part[ei * su_stride..(ei + 1) * su_stride].copy_from_slice(su_b);
            } else {
                let s = ensure_f16_bytes(su_dt, su_b);
                su_part[ei * su_stride..(ei + 1) * su_stride].copy_from_slice(&s);
            }
            if sv_dt == "F16" {
                sv_part[ei * sv_stride..(ei + 1) * sv_stride].copy_from_slice(sv_b);
            } else {
                let s = ensure_f16_bytes(sv_dt, sv_b);
                sv_part[ei * sv_stride..(ei + 1) * sv_stride].copy_from_slice(&s);
            }
        }
        let mut dev = dev_alloc(total.max(16))?;
        dev_copy_from(&mut dev, &host, None)?;
        Ok((dev, bits as i32, n_out, n_in))
    };
    let (wg, bg, n_ff, n_embd) = load_proj("gate_proj")?;
    let (wu, bu, _, _) = load_proj("up_proj")?;
    let (wd, bd, _, _) = load_proj("down_proj")?;
    Ok((wg, wu, wd, (bg, bu, bd), n_exp, n_ff, n_embd))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exl3_int8_codebook_signed_trick_exact() {
        for s in 0..65536u32 {
            let ref_q = decode_state_i8(s);
            let x = s.wrapping_mul(EXL3_INT8_MUL1);
            let b = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
            let fast_q = (((b + 515) >> 2) & 0xFF) as u8 as i8;
            assert_eq!(ref_q, fast_q, "mismatch at state {s}");
        }
    }

    #[test]
    fn fwht128_is_orthogonal_involution() {
        let mut x = [0.0f32; 128];
        for i in 0..128 {
            x[i] = ((i as f32) * 0.37).sin();
        }
        let orig = x;
        fwht128_inplace(&mut x);
        fwht128_inplace(&mut x);
        for i in 0..128 {
            assert!((x[i] - orig[i]).abs() < 1e-5, "idx {i}: {} vs {}", x[i], orig[i]);
        }
    }

    #[test]
    fn exl3_int8_dual_matmul_matches_reconstructed_weight() {
        let meta = Exl3Meta {
            n_out: 128,
            n_in: 128,
            bits: 4,
            half_k: false,
            tile_u16: 64,
            codebook: Exl3Codebook::Int8,
        };
        let mut trellis = vec![0u8; 8 * 8 * 128];
        for (i, b) in trellis.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xFF) as u8;
        }
        let mut suh = [0.0f32; 128];
        let mut svh = [0.0f32; 128];
        let mut x = [0.0f32; 128];
        for i in 0..128 {
            suh[i] = if (i * 7 + 3) % 2 == 0 { 1.0 } else { -1.0 };
            svh[i] = if (i * 5 + 1) % 2 == 0 { 1.0 } else { -1.0 };
            x[i] = ((i as f32) * 0.13 - 4.0).cos();
        }
        let lut = build_lut(Exl3Codebook::Int8);
        let mut w_full = vec![0.0f32; 128 * 128];
        let mut col_buf = [0.0f32; 128];
        decode_exl3_chunk_128(&trellis, &suh, &svh, meta, &lut, 0, &mut w_full, &mut col_buf);

        let mut y_ref = [0.0f32; 128];
        for n in 0..128 {
            let mut acc = 0.0f32;
            for k in 0..128 {
                acc += w_full[n * 128 + k] * x[k];
            }
            y_ref[n] = acc;
        }

        let mut xh = [0.0f32; 128];
        for k in 0..128 {
            xh[k] = x[k] * suh[k];
        }
        fwht128_inplace(&mut xh);

        let mut q_mat = vec![0.0f32; 128 * 128];
        for kt in 0..8 {
            for nt in 0..8 {
                let off = (kt * 8 + nt) * 128;
                decode_tile_to_block(&trellis[off..off + 128], meta, &lut, kt * 16, nt * 16, 128, &mut q_mat);
            }
        }
        let mut y_dual = [0.0f32; 128];
        for n in 0..128 {
            let mut acc = 0.0f32;
            for k in 0..128 {
                acc += q_mat[n * 128 + k] * xh[k];
            }
            y_dual[n] = acc;
        }
        fwht128_inplace(&mut y_dual);
        for n in 0..128 {
            y_dual[n] *= svh[n];
            assert!((y_ref[n] - y_dual[n]).abs() < 1e-4, "n={n}: {} vs {}", y_ref[n], y_dual[n]);
        }
    }
}
