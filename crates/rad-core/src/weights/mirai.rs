use anyhow::{anyhow, Result};
use rad_hip::DevBuf;
use std::collections::HashMap;
use crate::safetensors::ShardedSafetensors;
use crate::weights::{convert_q8_host_to_gpu_q4, dequant, dev_alloc, dev_copy_from, jang, q4_soa_row_bytes, upload_bytes, upload_f32, GpuLinear, LinearFormat};

const MEAN0: f32 = 1.5769348;
const MEAN1: f32 = 1.4910126;
const RMS: f32 = 19.183672;

#[inline]
pub fn fmix_hash(state: u32) -> u32 {
    let mut x = state.wrapping_mul(0xCFCCB83F).wrapping_add(0x584B4AA3);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EBCA6B);
    x ^ (x >> 16)
}

#[inline]
pub fn byte_level(b: u32) -> i32 {
    let pairs = (b & 3) + ((b >> 2) & 3) + ((b >> 4) & 3) + ((b >> 6) & 3);
    ((8 * pairs) + ((3 * (b & 15)) & 15)) as i32 - 54
}

#[inline]
pub fn tape_bytes(cols: usize, bits: usize) -> usize {
    (16 + (cols / 2 - 1) * bits + 7) / 8
}

pub struct MiraiRotation {
    pub signs: Vec<f32>,
    pub small_q: Vec<f32>,
    pub order: usize,
}

pub struct MiraiTrellisIndex {
    pub shapes: HashMap<String, [usize; 3]>,
    pub rotations: HashMap<usize, MiraiRotation>,
}

impl MiraiTrellisIndex {
    pub fn try_load(st: &ShardedSafetensors) -> Result<Option<Self>> {
        let metas = st.metadata_values("shapes");
        if metas.is_empty() {
            return Ok(None);
        }
        let mut shapes: HashMap<String, [usize; 3]> = HashMap::new();
        for m in metas {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(m) {
                if let Some(obj) = val.as_object() {
                    for (k, v) in obj {
                        if let Some(arr) = v.as_array() {
                            if arr.len() == 3 {
                                let e = arr[0].as_u64().unwrap_or(1) as usize;
                                let r = arr[1].as_u64().unwrap_or(0) as usize;
                                let c = arr[2].as_u64().unwrap_or(0) as usize;
                                shapes.insert(k.clone(), [e, r, c]);
                            }
                        }
                    }
                }
            }
        }
        if shapes.is_empty() {
            return Ok(None);
        }
        let mut rotations = HashMap::new();
        for name in st.tensor_names() {
            if let Some(suf) = name.strip_prefix("rotation.signs.") {
                if let Ok(cols) = suf.parse::<usize>() {
                    let (ts, bs) = st.tensor_bytes(name)?;
                    let signs = dequant::decode_st_to_f32(&ts.dtype, bs);
                    let q_name = format!("rotation.q.{cols}");
                    let (small_q, order) = if st.has_tensor(&q_name) {
                        let (tq, bq) = st.tensor_bytes(&q_name)?;
                        let qv = dequant::decode_st_to_f32(&tq.dtype, bq);
                        let ord = tq.shape.first().copied().unwrap_or(1).max(1);
                        (qv, ord)
                    } else {
                        (vec![1.0f32], 1usize)
                    };
                    rotations.insert(cols, MiraiRotation { signs, small_q, order });
                }
            }
        }
        Ok(Some(Self { shapes, rotations }))
    }

    pub fn has_matrix(&self, name: &str) -> bool {
        self.shapes.contains_key(name)
    }

    pub fn matrix_shape(&self, name: &str) -> Option<Vec<usize>> {
        let &[e, r, c] = self.shapes.get(name)?;
        if e == 1 {
            Some(vec![r, c])
        } else {
            Some(vec![e, r, c])
        }
    }
}

fn read_bits_vec(st: &ShardedSafetensors, name: &str) -> Result<Vec<usize>> {
    let (t, b) = st.tensor_bytes(&format!("{name}.bits"))?;
    match t.dtype.as_str() {
        "U8" => Ok(b.iter().map(|&x| x as usize).collect()),
        "I8" => Ok(b.iter().map(|&x| x as i8 as usize).collect()),
        "I32" => Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize).collect()),
        "I64" => Ok(b.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as usize).collect()),
        other => Err(anyhow!("unsupported mirai bits dtype {other} for {name}")),
    }
}

pub fn decode_mirai_row_f32(
    row_tape: &[u8],
    scale: f32,
    cols: usize,
    bits: usize,
    rot: &MiraiRotation,
    dst: &mut [f32],
) {
    let steps = cols / 2;
    let row_bytes = row_tape.len();
    let inv_rms = 1.0f32 / RMS;
    for t in 0..steps {
        let bit = t * bits;
        let byte = bit >> 3;
        let shift = bit & 7;
        let b0 = row_tape[byte] as u32;
        let b1 = row_tape[byte + 1] as u32;
        let b2 = if byte + 2 < row_bytes { row_tape[byte + 2] as u32 } else { 0 };
        let window = (b0 << 16) | (b1 << 8) | b2;
        let state = (window >> (8 - shift)) & 0xFFFF;
        let h = fmix_hash(state);
        dst[2 * t] = ((byte_level(h & 255) as f32 - MEAN0) * inv_rms) * scale;
        dst[2 * t + 1] = ((byte_level((h >> 8) & 255) as f32 - MEAN1) * inv_rms) * scale;
    }
    let order = rot.order;
    let width = cols / order;
    if order > 1 {
        let mut tmp = vec![0.0f32; order];
        for i in 0..width {
            for o in 0..order {
                tmp[o] = dst[i * order + o];
            }
            for c in 0..order {
                let mut acc = 0.0f32;
                for o in 0..order {
                    acc += tmp[o] * rot.small_q[o * order + c];
                }
                dst[i * order + c] = acc;
            }
        }
        let norm = 1.0f32 / (width as f32).sqrt();
        let mut stride = 1usize;
        while stride < width {
            let step = stride * 2;
            let mut base = 0usize;
            while base < width {
                for j in 0..stride {
                    for o in 0..order {
                        let lo = (base + j) * order + o;
                        let hi = (base + j + stride) * order + o;
                        let a = dst[lo];
                        let b = dst[hi];
                        dst[lo] = a + b;
                        dst[hi] = a - b;
                    }
                }
                base += step;
            }
            stride = step;
        }
        for i in 0..cols {
            dst[i] *= norm * rot.signs[i];
        }
    } else {
        let q0 = rot.small_q.first().copied().unwrap_or(1.0);
        jang::fwht_blocks_norm(dst, width);
        for i in 0..cols {
            dst[i] *= q0 * rot.signs[i];
        }
    }
}

pub fn decode_mirai_matrix_f32(st: &ShardedSafetensors, idx: &MiraiTrellisIndex, name: &str) -> Result<Vec<f32>> {
    let &[e, rows, cols] = idx.shapes.get(name).ok_or_else(|| anyhow!("missing mirai shape {name}"))?;
    let bits = read_bits_vec(st, name)?;
    let (ts, bs) = st.tensor_bytes(&format!("{name}.scales"))?;
    let scales = dequant::decode_st_to_f32(&ts.dtype, bs);
    let (_, tapes) = st.tensor_bytes(&format!("{name}.trellis"))?;
    let rot = idx.rotations.get(&cols).ok_or_else(|| anyhow!("missing mirai rotation for cols={cols}"))?;
    let total_rows = e * rows;
    let mut out = vec![0.0f32; total_rows * cols];
    let mut exp_offsets = Vec::with_capacity(e);
    let mut cur = 0usize;
    for ei in 0..e {
        exp_offsets.push(cur);
        cur += rows * tape_bytes(cols, bits[ei]);
    }
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).max(1);
    let rows_per_t = (total_rows + n_thr - 1) / n_thr;
    std::thread::scope(|sc| {
        for (ti, chunk) in out.chunks_mut(rows_per_t * cols).enumerate() {
            let r0 = ti * rows_per_t;
            let cnt = chunk.len() / cols;
            let bits_r = &bits;
            let offs_r = &exp_offsets;
            let scales_r = &scales;
            sc.spawn(move || {
                for lr in 0..cnt {
                    let gr = r0 + lr;
                    let ei = gr / rows;
                    let er = gr % rows;
                    let b = bits_r[ei];
                    let rb = tape_bytes(cols, b);
                    let toff = offs_r[ei] + er * rb;
                    decode_mirai_row_f32(&tapes[toff..toff + rb], scales_r[gr], cols, b, rot, &mut chunk[lr * cols..(lr + 1) * cols]);
                }
            });
        }
    });
    Ok(out)
}

pub fn load_mirai_linear_gpu(
    st: &ShardedSafetensors,
    idx: &MiraiTrellisIndex,
    name: &str,
    bias: Option<DevBuf>,
    target_fmt: LinearFormat,
) -> Result<GpuLinear> {
    let &[e, n_out, n_in] = idx.shapes.get(name).ok_or_else(|| anyhow!("missing mirai shape {name}"))?;
    if e != 1 {
        anyhow::bail!("load_mirai_linear_gpu expects E=1 for {name}, got {e}");
    }
    let bits = read_bits_vec(st, name)?[0];
    let (ts, bs) = st.tensor_bytes(&format!("{name}.scales"))?;
    let scales = dequant::decode_st_to_f32(&ts.dtype, bs);
    let (_, tapes) = st.tensor_bytes(&format!("{name}.trellis"))?;
    let rot = idx.rotations.get(&n_in).ok_or_else(|| anyhow!("missing mirai rotation for cols={n_in}"))?;
    let rb = tape_bytes(n_in, bits);
    if target_fmt == LinearFormat::F32 || (n_in & 31) != 0 {
        let f = decode_mirai_matrix_f32(st, idx, name)?;
        return Ok(GpuLinear { w: upload_f32(&f)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
    }
    let nblk = n_in / 32;
    let row_q8 = nblk * 34;
    let mut q8 = vec![0u8; n_out * row_q8];
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).max(1);
    let rows_per_t = (n_out + n_thr - 1) / n_thr;
    std::thread::scope(|sc| {
        for (ti, chunk) in q8.chunks_mut(rows_per_t * row_q8).enumerate() {
            let r0 = ti * rows_per_t;
            let cnt = chunk.len() / row_q8;
            let scales_r = &scales;
            sc.spawn(move || {
                let mut row_f = vec![0.0f32; n_in];
                for lr in 0..cnt {
                    let r = r0 + lr;
                    let toff = r * rb;
                    decode_mirai_row_f32(&tapes[toff..toff + rb], scales_r[r], n_in, bits, rot, &mut row_f);
                    let dst = &mut chunk[lr * row_q8..(lr + 1) * row_q8];
                    for b in 0..nblk {
                        let arr: &[f32; 32] = row_f[b * 32..(b + 1) * 32].try_into().unwrap();
                        dequant::quantize_32_to_q8_0(arr, &mut dst[b * 34..(b + 1) * 34]);
                    }
                }
            });
        }
    });
    if target_fmt == LinearFormat::Q4_0 {
        Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() })
    } else {
        Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
    }
}

pub fn load_mirai_experts_stacked_q4(
    st: &ShardedSafetensors,
    idx: &MiraiTrellisIndex,
    gate_up_name: &str,
    down_name: &str,
) -> Result<(DevBuf, DevBuf, DevBuf, usize, usize, usize)> {
    let &[n_exp, n_ff2, n_embd] = idx.shapes.get(gate_up_name).ok_or_else(|| anyhow!("missing mirai {gate_up_name}"))?;
    let &[n_exp_d, n_embd_d, n_ff_d] = idx.shapes.get(down_name).ok_or_else(|| anyhow!("missing mirai {down_name}"))?;
    let n_ff = n_ff2 / 2;
    if n_exp != n_exp_d || n_embd != n_embd_d || n_ff != n_ff_d || (n_embd & 31) != 0 || (n_ff & 31) != 0 {
        anyhow::bail!("mirai expert shape mismatch gu=[{n_exp},{n_ff2},{n_embd}] dn=[{n_exp_d},{n_embd_d},{n_ff_d}]");
    }
    let gu_bits = read_bits_vec(st, gate_up_name)?;
    let dn_bits = read_bits_vec(st, down_name)?;
    let (ts_gu, bs_gu) = st.tensor_bytes(&format!("{gate_up_name}.scales"))?;
    let (ts_dn, bs_dn) = st.tensor_bytes(&format!("{down_name}.scales"))?;
    let sc_gu = dequant::decode_st_to_f32(&ts_gu.dtype, bs_gu);
    let sc_dn = dequant::decode_st_to_f32(&ts_dn.dtype, bs_dn);
    let (_, tp_gu) = st.tensor_bytes(&format!("{gate_up_name}.trellis"))?;
    let (_, tp_dn) = st.tensor_bytes(&format!("{down_name}.trellis"))?;
    let rot_in = idx.rotations.get(&n_embd).ok_or_else(|| anyhow!("missing mirai rotation for cols={n_embd}"))?;
    let rot_dn = idx.rotations.get(&n_ff).ok_or_else(|| anyhow!("missing mirai rotation for cols={n_ff}"))?;

    let mut gu_offs = Vec::with_capacity(n_exp);
    let mut dn_offs = Vec::with_capacity(n_exp);
    let mut cur_g = 0usize;
    let mut cur_d = 0usize;
    for ei in 0..n_exp {
        gu_offs.push(cur_g);
        dn_offs.push(cur_d);
        cur_g += n_ff2 * tape_bytes(n_embd, gu_bits[ei]);
        cur_d += n_embd * tape_bytes(n_ff, dn_bits[ei]);
    }

    let nblk_in = n_embd / 32;
    let nblk_ff = n_ff / 32;
    let exp_q8_gu = n_ff * nblk_in * 34;
    let exp_q8_dn = n_embd * nblk_ff * 34;
    let exp_q4_gu = n_ff * q4_soa_row_bytes(nblk_in);
    let exp_q4_dn = n_embd * q4_soa_row_bytes(nblk_ff);
    let dst_g = dev_alloc((n_exp * exp_q4_gu).max(16))?;
    let dst_u = dev_alloc((n_exp * exp_q4_gu).max(16))?;
    let dst_d = dev_alloc((n_exp * exp_q4_dn).max(16))?;

    let chunk = 32usize.min(n_exp.max(1));
    let mut tmp_g = dev_alloc((chunk * exp_q8_gu).max(16))?;
    let mut tmp_u = dev_alloc((chunk * exp_q8_gu).max(16))?;
    let mut host_g = vec![0u8; chunk * exp_q8_gu];
    let mut host_u = vec![0u8; chunk * exp_q8_gu];
    let mut e0 = 0usize;
    while e0 < n_exp {
        let cnt = (n_exp - e0).min(chunk);
        let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(cnt).max(1);
        let per = (cnt + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            let mut rem_g = &mut host_g[..cnt * exp_q8_gu];
            let mut rem_u = &mut host_u[..cnt * exp_q8_gu];
            let mut cur_e = e0;
            let end_e = e0 + cnt;
            let bits_r = &gu_bits;
            let offs_r = &gu_offs;
            let sc_r = &sc_gu;
            while cur_e < end_e {
                let take = (end_e - cur_e).min(per);
                let (pg, rg) = rem_g.split_at_mut(take * exp_q8_gu);
                let (pu, ru) = rem_u.split_at_mut(take * exp_q8_gu);
                rem_g = rg;
                rem_u = ru;
                let start = cur_e;
                cur_e += take;
                sc.spawn(move || {
                    let mut row_f = vec![0.0f32; n_embd];
                    for i in 0..take {
                        let ei = start + i;
                        let b = bits_r[ei];
                        let rb = tape_bytes(n_embd, b);
                        let base_t = offs_r[ei];
                        let base_s = ei * n_ff2;
                        let dg = &mut pg[i * exp_q8_gu..(i + 1) * exp_q8_gu];
                        let du = &mut pu[i * exp_q8_gu..(i + 1) * exp_q8_gu];
                        for r in 0..n_ff {
                            let toff = base_t + r * rb;
                            decode_mirai_row_f32(&tp_gu[toff..toff + rb], sc_r[base_s + r], n_embd, b, rot_in, &mut row_f);
                            let rdst = &mut dg[r * nblk_in * 34..(r + 1) * nblk_in * 34];
                            for blk in 0..nblk_in {
                                let arr: &[f32; 32] = row_f[blk * 32..(blk + 1) * 32].try_into().unwrap();
                                dequant::quantize_32_to_q8_0(arr, &mut rdst[blk * 34..(blk + 1) * 34]);
                            }
                        }
                        for r in 0..n_ff {
                            let rr = n_ff + r;
                            let toff = base_t + rr * rb;
                            decode_mirai_row_f32(&tp_gu[toff..toff + rb], sc_r[base_s + rr], n_embd, b, rot_in, &mut row_f);
                            let rdst = &mut du[r * nblk_in * 34..(r + 1) * nblk_in * 34];
                            for blk in 0..nblk_in {
                                let arr: &[f32; 32] = row_f[blk * 32..(blk + 1) * 32].try_into().unwrap();
                                dequant::quantize_32_to_q8_0(arr, &mut rdst[blk * 34..(blk + 1) * 34]);
                            }
                        }
                    }
                });
            }
        });
        dev_copy_from(&mut tmp_g, &host_g[..cnt * exp_q8_gu], None)?;
        dev_copy_from(&mut tmp_u, &host_u[..cnt * exp_q8_gu], None)?;
        unsafe {
            let dg = (dst_g.ptr as *mut u8).add(e0 * exp_q4_gu);
            let du = (dst_u.ptr as *mut u8).add(e0 * exp_q4_gu);
            let rc1 = crate::ops::rad_q8_0_to_q4_0(std::ptr::null_mut(), tmp_g.ptr as *const u8, dg, cnt * n_ff, nblk_in as i32);
            let rc2 = crate::ops::rad_q8_0_to_q4_0(std::ptr::null_mut(), tmp_u.ptr as *const u8, du, cnt * n_ff, nblk_in as i32);
            if rc1 != 0 || rc2 != 0 {
                anyhow::bail!("mirai rad_q8_0_to_q4_0 gu failed rc={rc1}/{rc2}");
            }
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        e0 += cnt;
    }

    let mut tmp_d = dev_alloc((chunk * exp_q8_dn).max(16))?;
    let mut host_d = vec![0u8; chunk * exp_q8_dn];
    let mut e0 = 0usize;
    while e0 < n_exp {
        let cnt = (n_exp - e0).min(chunk);
        let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(cnt).max(1);
        let per = (cnt + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            let mut rem_d = &mut host_d[..cnt * exp_q8_dn];
            let mut cur_e = e0;
            let end_e = e0 + cnt;
            let bits_r = &dn_bits;
            let offs_r = &dn_offs;
            let sc_r = &sc_dn;
            while cur_e < end_e {
                let take = (end_e - cur_e).min(per);
                let (pd, rd) = rem_d.split_at_mut(take * exp_q8_dn);
                rem_d = rd;
                let start = cur_e;
                cur_e += take;
                sc.spawn(move || {
                    let mut row_f = vec![0.0f32; n_ff];
                    for i in 0..take {
                        let ei = start + i;
                        let b = bits_r[ei];
                        let rb = tape_bytes(n_ff, b);
                        let base_t = offs_r[ei];
                        let base_s = ei * n_embd;
                        let dd = &mut pd[i * exp_q8_dn..(i + 1) * exp_q8_dn];
                        for r in 0..n_embd {
                            let toff = base_t + r * rb;
                            decode_mirai_row_f32(&tp_dn[toff..toff + rb], sc_r[base_s + r], n_ff, b, rot_dn, &mut row_f);
                            let rdst = &mut dd[r * nblk_ff * 34..(r + 1) * nblk_ff * 34];
                            for blk in 0..nblk_ff {
                                let arr: &[f32; 32] = row_f[blk * 32..(blk + 1) * 32].try_into().unwrap();
                                dequant::quantize_32_to_q8_0(arr, &mut rdst[blk * 34..(blk + 1) * 34]);
                            }
                        }
                    }
                });
            }
        });
        dev_copy_from(&mut tmp_d, &host_d[..cnt * exp_q8_dn], None)?;
        unsafe {
            let dd = (dst_d.ptr as *mut u8).add(e0 * exp_q4_dn);
            let rc = crate::ops::rad_q8_0_to_q4_0(std::ptr::null_mut(), tmp_d.ptr as *const u8, dd, cnt * n_embd, nblk_ff as i32);
            if rc != 0 {
                anyhow::bail!("mirai rad_q8_0_to_q4_0 dn failed rc={rc}");
            }
            rad_hip::hipStreamSynchronize(std::ptr::null_mut());
        }
        e0 += cnt;
    }

    Ok((dst_g, dst_u, dst_d, n_exp, n_ff, n_embd))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirai_decode_matches_rotated_dot() {
        let cols = 64usize;
        let bits = 5usize;
        let rb = tape_bytes(cols, bits);
        let tape: Vec<u8> = (0..rb).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let signs: Vec<f32> = (0..cols).map(|i| if (i & 1) == 0 { 1.0 } else { -1.0 }).collect();
        let rot = MiraiRotation { signs: signs.clone(), small_q: vec![1.0], order: 1 };
        let scale = 0.37f32;
        let mut w_eff = vec![0.0f32; cols];
        decode_mirai_row_f32(&tape, scale, cols, bits, &rot, &mut w_eff);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.19).sin()).collect();
        let y_eff: f32 = (0..cols).map(|i| w_eff[i] * x[i]).sum();
        let mut xr: Vec<f32> = (0..cols).map(|i| x[i] * signs[i]).collect();
        jang::fwht_blocks_norm(&mut xr, cols);
        let mut w_rot = vec![0.0f32; cols];
        for t in 0..cols / 2 {
            let bit = t * bits;
            let byte = bit >> 3;
            let shift = bit & 7;
            let w = ((tape[byte] as u32) << 16)
                | ((tape[byte + 1] as u32) << 8)
                | (if byte + 2 < rb { tape[byte + 2] as u32 } else { 0 });
            let h = fmix_hash((w >> (8 - shift)) & 0xFFFF);
            w_rot[2 * t] = ((byte_level(h & 255) as f32 - MEAN0) / RMS) * scale;
            w_rot[2 * t + 1] = ((byte_level((h >> 8) & 255) as f32 - MEAN1) / RMS) * scale;
        }
        let y_ref: f32 = (0..cols).map(|i| w_rot[i] * xr[i]).sum();
        assert!((y_eff - y_ref).abs() < 1e-4, "y_eff={y_eff} y_ref={y_ref}");
    }
}
