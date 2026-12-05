use anyhow::{anyhow, Result};
use rad_hip::DevBuf;
use crate::weights::{dequant, dev_alloc, dev_copy_from, q4_soa_row_bytes, WeightSource};

const JANGT_MASK: u32 = 36863;
const JANGT_ORB: u32 = 12288;
const JANGT_L: usize = 12;
const JANGT_STATES: usize = 1 << JANGT_L;

pub fn jangh_cubic_params(bits: usize) -> Result<(f64, f64)> {
    match bits {
        2 => Ok((0.8929999999999999, 0.05065)),
        3 => Ok((0.47124999999999995, 0.011599999999999997)),
        4 => Ok((0.2405, 0.002100000000000002)),
        6 => Ok((0.10413533834586466, 0.0)),
        8 => Ok((0.030780075187969925, 0.0)),
        _ => Err(anyhow!("unsupported jangh bits {bits}")),
    }
}

pub fn jangh_codebook(bits: usize) -> Result<Vec<f32>> {
    let (a, b) = jangh_cubic_params(bits)?;
    let n = 1usize << bits;
    let half = (n - 1) as f64 * 0.5;
    let mut cb = Vec::with_capacity(n);
    for q in 0..n {
        let u = q as f64 - half;
        cb.push((u * (a + b * u * u)) as f32);
    }
    Ok(cb)
}

pub fn fwht_blocks_norm(vals: &mut [f32], blk: usize) {
    if blk <= 1 || (blk & (blk - 1)) != 0 {
        return;
    }
    let scale = 1.0f32 / (blk as f32).sqrt();
    for chunk in vals.chunks_exact_mut(blk) {
        let mut h = 1usize;
        while h < blk {
            let step = h * 2;
            let mut i = 0usize;
            while i < blk {
                for j in 0..h {
                    let a = chunk[i + j];
                    let b = chunk[i + j + h];
                    chunk[i + j] = a + b;
                    chunk[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

fn jangt_mult(kbits: f64) -> Result<u32> {
    if (kbits - 1.0).abs() < 1e-6 {
        Ok(590428815)
    } else if (kbits - 1.5).abs() < 1e-6 {
        Ok(2124823417)
    } else if (kbits - 2.0).abs() < 1e-6 {
        Ok(636231159)
    } else if (kbits - 2.5).abs() < 1e-6 {
        Ok(636231159)
    } else if (kbits - 3.0).abs() < 1e-6 {
        Ok(668265263)
    } else {
        Err(anyhow!("unsupported jangt kbits {kbits}"))
    }
}

fn jangt_kpat(kbits: f64) -> Result<(usize, usize)> {
    if (kbits - 1.0).abs() < 1e-6 {
        Ok((2, 2))
    } else if (kbits - 1.5).abs() < 1e-6 {
        Ok((4, 2))
    } else if (kbits - 2.0).abs() < 1e-6 {
        Ok((4, 4))
    } else if (kbits - 2.5).abs() < 1e-6 {
        Ok((6, 4))
    } else if (kbits - 3.0).abs() < 1e-6 {
        Ok((6, 6))
    } else {
        Err(anyhow!("unsupported jangt kpat {kbits}"))
    }
}

pub fn jangt_step_offsets(kbits: f64, steps: usize) -> Result<Vec<usize>> {
    let (p0, p1) = jangt_kpat(kbits)?;
    let mut offs = Vec::with_capacity(steps);
    let mut acc = 0usize;
    for t in 0..steps {
        if t > 0 {
            acc += if (t & 1) != 0 { p1 } else { p0 };
        }
        offs.push(acc);
    }
    Ok(offs)
}

pub fn jangt_code_table(kbits: f64) -> Result<(Vec<f32>, Vec<f32>)> {
    let mult = jangt_mult(kbits)? as u64;
    let m32 = (JANGT_MASK | (JANGT_MASK << 16)) as u64;
    let o32 = (JANGT_ORB | (JANGT_ORB << 16)) as u64;
    let mut raw0 = vec![0.0f32; JANGT_STATES];
    let mut raw1 = vec![0.0f32; JANGT_STATES];
    let mut sum0 = 0.0f64;
    let mut sum1 = 0.0f64;
    for s in 0..JANGT_STATES {
        let h = ((s as u64).wrapping_mul(mult)) & 0xFFFF_FFFF;
        let p = (h & m32) | o32;
        let lo = dequant::f16_to_f32((p & 0xFFFF) as u16);
        let hi = dequant::f16_to_f32((p >> 16) as u16);
        raw0[s] = lo;
        raw1[s] = hi;
        sum0 += lo as f64;
        sum1 += hi as f64;
    }
    let mu0 = sum0 / (JANGT_STATES as f64);
    let mu1 = sum1 / (JANGT_STATES as f64);
    let mut var0 = 0.0f64;
    let mut var1 = 0.0f64;
    for s in 0..JANGT_STATES {
        let d0 = raw0[s] as f64 - mu0;
        let d1 = raw1[s] as f64 - mu1;
        var0 += d0 * d0;
        var1 += d1 * d1;
    }
    let inv_sd0 = (1.0 / (var0 / (JANGT_STATES as f64)).sqrt()) as f32;
    let inv_sd1 = (1.0 / (var1 / (JANGT_STATES as f64)).sqrt()) as f32;
    let mu0_f = mu0 as f32;
    let mu1_f = mu1 as f32;
    let mut tab0 = vec![0.0f32; JANGT_STATES];
    let mut tab1 = vec![0.0f32; JANGT_STATES];
    for s in 0..JANGT_STATES {
        tab0[s] = (raw0[s] - mu0_f) * inv_sd0;
        tab1[s] = (raw1[s] - mu1_f) * inv_sd1;
    }
    Ok((tab0, tab1))
}

pub fn decode_jangh_rows_f32(
    packed: &[u8],
    scales_f32: &[f32],
    n_out: usize,
    n_in: usize,
    bits: usize,
    cb: &[f32],
    rotated_h32: bool,
) -> Vec<f32> {
    let words_per_row = (n_in * bits) / 32;
    let mask = (1u32 << bits) - 1;
    let mut out = vec![0.0f32; n_out * n_in];
    for r in 0..n_out {
        let w_row = &packed[r * words_per_row * 4..(r + 1) * words_per_row * 4];
        let sc = scales_f32[r];
        let dst = &mut out[r * n_in..(r + 1) * n_in];
        for c in 0..n_in {
            let bit_pos = c * bits;
            let wi = bit_pos >> 5;
            let bo = bit_pos & 31;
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
            dst[c] = cb[q as usize] * sc;
        }
        if rotated_h32 {
            fwht_blocks_norm(dst, 32);
        }
    }
    out
}

pub fn decode_jangt_rows_f32(
    packed: &[u8],
    words_per_row: usize,
    scales: &[f32],
    su: &[f32],
    cs: Option<&[f32]>,
    ocol: Option<&[i32]>,
    wout: Option<&[f32]>,
    n_out: usize,
    n_in: usize,
    offs: &[usize],
    tab0: &[f32],
    tab1: &[f32],
) -> Vec<f32> {
    let steps = n_in / 2;
    let mask = ((1u64 << JANGT_L) - 1) as u64;
    let mut su_m = vec![0.0f32; n_in];
    if let Some(csv) = cs {
        for c in 0..n_in {
            su_m[c] = su[c] * csv[c];
        }
    } else {
        su_m.copy_from_slice(&su[..n_in]);
    }
    let n_ocol = ocol.map(|o| o.len()).unwrap_or(0);
    if let Some(oc) = ocol {
        for &col in oc {
            if col >= 0 && (col as usize) < n_in {
                su_m[col as usize] = 0.0;
            }
        }
    }
    let mut out = vec![0.0f32; n_out * n_in];
    for r in 0..n_out {
        let w_row = &packed[r * words_per_row * 4..(r + 1) * words_per_row * 4];
        let sc = scales[r];
        let dst = &mut out[r * n_in..(r + 1) * n_in];
        for t in 0..steps {
            let bit = offs[t];
            let wi = bit >> 5;
            let sh = bit & 31;
            let w0 = u32::from_le_bytes([
                w_row[wi * 4],
                w_row[wi * 4 + 1],
                w_row[wi * 4 + 2],
                w_row[wi * 4 + 3],
            ]) as u64;
            let st = if sh == 0 {
                (w0 & mask) as usize
            } else {
                let w1 = if wi + 1 < words_per_row {
                    u32::from_le_bytes([
                        w_row[(wi + 1) * 4],
                        w_row[(wi + 1) * 4 + 1],
                        w_row[(wi + 1) * 4 + 2],
                        w_row[(wi + 1) * 4 + 3],
                    ]) as u64
                } else {
                    0u64
                };
                (((w0 >> sh) | (w1 << (32 - sh))) & mask) as usize
            };
            dst[2 * t] = tab0[st] * sc;
            dst[2 * t + 1] = tab1[st] * sc;
        }
        fwht_blocks_norm(dst, 128);
        for c in 0..n_in {
            dst[c] *= su_m[c];
        }
        if let (Some(oc), Some(wo)) = (ocol, wout) {
            let wr = &wo[r * n_ocol..(r + 1) * n_ocol];
            for j in 0..n_ocol {
                let col = oc[j];
                if col >= 0 && (col as usize) < n_in {
                    dst[col as usize] += wr[j];
                }
            }
        }
    }
    out
}

fn quant_rows_to_q8(vals: &[f32], n_out: usize, n_in: usize, dst: &mut [u8]) {
    let nblk = n_in / 32;
    let row_b = nblk * 34;
    for r in 0..n_out {
        let rv = &vals[r * n_in..(r + 1) * n_in];
        let rd = &mut dst[r * row_b..(r + 1) * row_b];
        for b in 0..nblk {
            let arr: &[f32; 32] = rv[b * 32..(b + 1) * 32].try_into().unwrap();
            dequant::quantize_32_to_q8_0(arr, &mut rd[b * 34..(b + 1) * 34]);
        }
    }
}

fn lookup_quant_entry<'a>(config: &'a serde_json::Value, prefix: &str) -> Option<&'a serde_json::Map<String, serde_json::Value>> {
    let q = config.get("quantization").or_else(|| config.get("quantization_config"))?;
    if let Some(m) = q.get(prefix).and_then(|v| v.as_object()) {
        return Some(m);
    }
    for cand in [
        prefix.strip_prefix("language_model.").map(|s| format!("model.{s}")),
        prefix.strip_prefix("model.language_model.").map(|s| format!("model.{s}")),
        prefix.strip_prefix("model.").map(|s| format!("language_model.{s}")),
        prefix.strip_prefix("language_model.").map(|s| s.to_string()),
    ] {
        if let Some(c) = cand {
            if let Some(m) = q.get(&c).and_then(|v| v.as_object()) {
                return Some(m);
            }
        }
    }
    None
}

fn infer_jangt_kbits(words_per_row: usize, n_in: usize) -> f64 {
    let steps = n_in / 2;
    for &k in &[1.0f64, 1.5, 2.0, 2.5, 3.0] {
        if let Ok(offs) = jangt_step_offsets(k, steps) {
            let bits = offs[steps - 1] + JANGT_L;
            let w = (bits + 31) / 32 + 1;
            if w == words_per_row {
                return k;
            }
        }
    }
    2.0
}

fn load_one_janght_proj_q4(
    src: &WeightSource,
    prefix: &str,
    expected_n_in: Option<usize>,
) -> Result<(DevBuf, usize, usize, usize)> {
    let WeightSource::Safetensors { st, config, .. } = src else {
        anyhow::bail!("janght requires safetensors");
    };
    let jt_pk = format!("{prefix}.jt_packed");
    let tq_pk = format!("{prefix}.tq2_packed");
    let mlx_w = format!("{prefix}.weight");

    if st.has_tensor(&jt_pk) {
        let (tp, bp) = st.tensor_bytes(&jt_pk)?;
        let (ts, bs) = st.tensor_bytes(&format!("{prefix}.jt_scale"))?;
        let (tsu, bsu) = st.tensor_bytes(&format!("{prefix}.jt_su"))?;
        let n_exp = tp.shape[0];
        let n_out = tp.shape[1];
        let w_cols = tp.shape[2];
        let n_in = tsu.shape[0];
        if (n_in & 31) != 0 {
            anyhow::bail!("jangt {prefix} n_in={n_in} not divisible by 32");
        }
        let kbits = lookup_quant_entry(config, prefix)
            .and_then(|m| m.get("kbits"))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| infer_jangt_kbits(w_cols, n_in));
        let (tab0, tab1) = jangt_code_table(kbits)?;
        let offs = jangt_step_offsets(kbits, n_in / 2)?;
        let scales_all = dequant::decode_st_to_f32(&ts.dtype, bs);
        let su_all = dequant::decode_st_to_f32(&tsu.dtype, bsu);
        let cs_all = if st.has_tensor(&format!("{prefix}.jt_cs")) {
            let (tc, bc) = st.tensor_bytes(&format!("{prefix}.jt_cs"))?;
            Some(dequant::decode_st_to_f32(&tc.dtype, bc))
        } else {
            None
        };
        let (ocol_all, wout_all, n_ocol) = if st.has_tensor(&format!("{prefix}.jt_ocol"))
            && st.has_tensor(&format!("{prefix}.jt_wout"))
        {
            let (toc, boc) = st.tensor_bytes(&format!("{prefix}.jt_ocol"))?;
            let (two, bwo) = st.tensor_bytes(&format!("{prefix}.jt_wout"))?;
            let oc: Vec<i32> = match toc.dtype.as_str() {
                "I32" => boc
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                "I64" => boc
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as i32)
                    .collect(),
                _ => Vec::new(),
            };
            let wo = dequant::decode_st_to_f32(&two.dtype, bwo);
            let no = toc.shape.last().copied().unwrap_or(0);
            (Some(oc), Some(wo), no)
        } else {
            (None, None, 0)
        };

        let exp_p_bytes = n_out * w_cols * 4;
        let nblk = n_in / 32;
        let exp_q8_bytes = n_out * nblk * 34;
        let exp_q4_bytes = n_out * q4_soa_row_bytes(nblk);
        let dst = dev_alloc((n_exp * exp_q4_bytes).max(16))?;
        let chunk = 32usize.min(n_exp.max(1));
        let mut tmp_q8 = dev_alloc((chunk * exp_q8_bytes).max(16))?;
        let mut host_q8 = vec![0u8; chunk * exp_q8_bytes];
        let mut e0 = 0usize;
        while e0 < n_exp {
            let cnt = (n_exp - e0).min(chunk);
            let active = &mut host_q8[..cnt * exp_q8_bytes];
            let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(cnt).max(1);
            let per = (cnt + n_thr - 1) / n_thr;
            std::thread::scope(|sc| {
                let mut rem = active;
                let mut cur_e = e0;
                let end_e = e0 + cnt;
                let tab0_r = &tab0;
                let tab1_r = &tab1;
                let offs_r = &offs;
                let sc_r = &scales_all;
                let su_r = &su_all;
                let cs_r = cs_all.as_deref();
                let oc_r = ocol_all.as_deref();
                let wo_r = wout_all.as_deref();
                while cur_e < end_e {
                    let take = (end_e - cur_e).min(per);
                    let (part, rest) = rem.split_at_mut(take * exp_q8_bytes);
                    rem = rest;
                    let start = cur_e;
                    cur_e += take;
                    sc.spawn(move || {
                        for i in 0..take {
                            let ei = start + i;
                            let p_sl = &bp[ei * exp_p_bytes..(ei + 1) * exp_p_bytes];
                            let s_sl = &sc_r[ei * n_out..(ei + 1) * n_out];
                            let c_sl = cs_r.map(|c| &c[ei * n_in..(ei + 1) * n_in]);
                            let o_sl = oc_r.filter(|_| n_ocol > 0).map(|o| &o[ei * n_ocol..(ei + 1) * n_ocol]);
                            let w_sl = wo_r.filter(|_| n_ocol > 0).map(|w| &w[ei * n_out * n_ocol..(ei + 1) * n_out * n_ocol]);
                            let f = decode_jangt_rows_f32(
                                p_sl,
                                w_cols,
                                s_sl,
                                su_r,
                                c_sl,
                                o_sl,
                                w_sl,
                                n_out,
                                n_in,
                                offs_r,
                                tab0_r,
                                tab1_r,
                            );
                            quant_rows_to_q8(&f, n_out, n_in, &mut part[i * exp_q8_bytes..(i + 1) * exp_q8_bytes]);
                        }
                    });
                }
            });
            dev_copy_from(&mut tmp_q8, &host_q8[..cnt * exp_q8_bytes], None)?;
            unsafe {
                let dp = (dst.ptr as *mut u8).add(e0 * exp_q4_bytes);
                let rc = crate::ops::rad_q8_0_to_q4_0(
                    std::ptr::null_mut(),
                    tmp_q8.ptr as *const u8,
                    dp,
                    cnt * n_out,
                    nblk as i32,
                );
                if rc != 0 {
                    anyhow::bail!("rad_q8_0_to_q4_0 failed for {prefix} rc={rc}");
                }
                rad_hip::hipStreamSynchronize(std::ptr::null_mut());
            }
            e0 += cnt;
        }
        return Ok((dst, n_exp, n_out, n_in));
    }

    if st.has_tensor(&tq_pk) {
        let (tp, bp) = st.tensor_bytes(&tq_pk)?;
        let (ts, bs) = st.tensor_bytes(&format!("{prefix}.tq2_scales"))?;
        let n_exp = tp.shape[0];
        let n_out = tp.shape[1];
        let w_cols = tp.shape[2];
        let entry = lookup_quant_entry(config, prefix);
        let bits = entry
            .and_then(|m| m.get("bits"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                if let Some(kin) = expected_n_in {
                    ((w_cols * 32) / kin.max(1)).max(2)
                } else {
                    2
                }
            });
        let rotation = entry
            .and_then(|m| m.get("rotation"))
            .and_then(|v| v.as_str())
            .or_else(|| config.get("jangtq").and_then(|j| j.get("rotation")).and_then(|v| v.as_str()))
            .unwrap_or("hadamard32");
        let rot_h32 = rotation == "hadamard32";
        let n_in = (w_cols * 32) / bits.max(1);
        if (n_in & 31) != 0 {
            anyhow::bail!("jangh {prefix} n_in={n_in} not divisible by 32");
        }
        let cb = jangh_codebook(bits)?;
        let scales_all = dequant::decode_st_to_f32(&ts.dtype, bs);
        let exp_p_bytes = n_out * w_cols * 4;
        let nblk = n_in / 32;
        let exp_q8_bytes = n_out * nblk * 34;
        let exp_q4_bytes = n_out * q4_soa_row_bytes(nblk);
        let dst = dev_alloc((n_exp * exp_q4_bytes).max(16))?;
        let chunk = 32usize.min(n_exp.max(1));
        let mut tmp_q8 = dev_alloc((chunk * exp_q8_bytes).max(16))?;
        let mut host_q8 = vec![0u8; chunk * exp_q8_bytes];
        let mut e0 = 0usize;
        while e0 < n_exp {
            let cnt = (n_exp - e0).min(chunk);
            let active = &mut host_q8[..cnt * exp_q8_bytes];
            let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(cnt).max(1);
            let per = (cnt + n_thr - 1) / n_thr;
            std::thread::scope(|sc| {
                let mut rem = active;
                let mut cur_e = e0;
                let end_e = e0 + cnt;
                let cb_r = &cb;
                let sc_r = &scales_all;
                while cur_e < end_e {
                    let take = (end_e - cur_e).min(per);
                    let (part, rest) = rem.split_at_mut(take * exp_q8_bytes);
                    rem = rest;
                    let start = cur_e;
                    cur_e += take;
                    sc.spawn(move || {
                        for i in 0..take {
                            let ei = start + i;
                            let p_sl = &bp[ei * exp_p_bytes..(ei + 1) * exp_p_bytes];
                            let s_sl = &sc_r[ei * n_out..(ei + 1) * n_out];
                            let f = decode_jangh_rows_f32(p_sl, s_sl, n_out, n_in, bits, cb_r, rot_h32);
                            quant_rows_to_q8(&f, n_out, n_in, &mut part[i * exp_q8_bytes..(i + 1) * exp_q8_bytes]);
                        }
                    });
                }
            });
            dev_copy_from(&mut tmp_q8, &host_q8[..cnt * exp_q8_bytes], None)?;
            unsafe {
                let dp = (dst.ptr as *mut u8).add(e0 * exp_q4_bytes);
                let rc = crate::ops::rad_q8_0_to_q4_0(
                    std::ptr::null_mut(),
                    tmp_q8.ptr as *const u8,
                    dp,
                    cnt * n_out,
                    nblk as i32,
                );
                if rc != 0 {
                    anyhow::bail!("rad_q8_0_to_q4_0 failed for {prefix} rc={rc}");
                }
                rad_hip::hipStreamSynchronize(std::ptr::null_mut());
            }
            e0 += cnt;
        }
        return Ok((dst, n_exp, n_out, n_in));
    }

    if st.has_tensor(&mlx_w) {
        return src.load_safetensors_mlx_switch_one_q4(prefix);
    }

    Err(anyhow!("missing janght/jangh/mlx expert tensors for {prefix}"))
}

pub fn load_janght_switch_moe_q4(
    src: &WeightSource,
    gate_prefix: &str,
    up_prefix: &str,
    down_prefix: &str,
) -> Result<(DevBuf, DevBuf, DevBuf, usize, usize, usize)> {
    let (dst_g, n_exp, n_ff, n_embd) = load_one_janght_proj_q4(src, gate_prefix, None)?;
    let (dst_u, _, _, _) = load_one_janght_proj_q4(src, up_prefix, Some(n_embd))?;
    let (dst_d, _, _, _) = load_one_janght_proj_q4(src, down_prefix, Some(n_ff))?;
    Ok((dst_g, dst_u, dst_d, n_exp, n_ff, n_embd))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_self_inverse() {
        let orig: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.137).sin()).collect();
        let mut v = orig.clone();
        fwht_blocks_norm(&mut v, 32);
        fwht_blocks_norm(&mut v, 32);
        for i in 0..128 {
            assert!((v[i] - orig[i]).abs() < 1e-5, "h32 mismatch at {i}");
        }
        let mut v128 = orig.clone();
        fwht_blocks_norm(&mut v128, 128);
        fwht_blocks_norm(&mut v128, 128);
        for i in 0..128 {
            assert!((v128[i] - orig[i]).abs() < 1e-5, "h128 mismatch at {i}");
        }
    }

    #[test]
    fn jangt_code_stats_normalized_and_linear_equiv() {
        for &k in &[1.0f64, 1.5, 2.0, 2.5, 3.0] {
            let (t0, t1) = jangt_code_table(k).unwrap();
            let m0: f32 = t0.iter().sum::<f32>() / (t0.len() as f32);
            let m1: f32 = t1.iter().sum::<f32>() / (t1.len() as f32);
            let v0: f32 = t0.iter().map(|&x| x * x).sum::<f32>() / (t0.len() as f32);
            let v1: f32 = t1.iter().map(|&x| x * x).sum::<f32>() / (t1.len() as f32);
            assert!(m0.abs() < 1e-5 && m1.abs() < 1e-5);
            assert!((v0 - 1.0).abs() < 1e-4 && (v1 - 1.0).abs() < 1e-4);
        }
        let n_in = 128usize;
        let offs = jangt_step_offsets(2.0, n_in / 2).unwrap();
        let (tab0, tab1) = jangt_code_table(2.0).unwrap();
        let w_cols = (offs[n_in / 2 - 1] + JANGT_L + 31) / 32 + 1;
        let words: Vec<u32> = (0..w_cols).map(|i| (i as u32).wrapping_mul(0x9e3779b9) ^ 0x5a5a5a5a).collect();
        let packed: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let su: Vec<f32> = (0..n_in).map(|i| if (i % 3) == 0 { -1.0 } else { 1.0 }).collect();
        let scale = [0.42f32];
        let ocol = [5i32, 77i32];
        let wout = [1.25f32, -0.75f32];
        let w_eff = decode_jangt_rows_f32(&packed, w_cols, &scale, &su, None, Some(&ocol), Some(&wout), 1, n_in, &offs, &tab0, &tab1);
        let x: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.23).cos()).collect();
        let y_eff: f32 = (0..n_in).map(|i| w_eff[i] * x[i]).sum();
        let mut xr = x.clone();
        for i in 0..n_in {
            xr[i] *= if i == 5 || i == 77 { 0.0 } else { su[i] };
        }
        fwht_blocks_norm(&mut xr, 128);
        let mut w_rot = vec![0.0f32; n_in];
        for t in 0..n_in / 2 {
            let bit = offs[t];
            let wi = bit >> 5;
            let sh = bit & 31;
            let w0 = words[wi] as u64;
            let w1 = words[wi + 1] as u64;
            let st = (if sh == 0 { w0 } else { (w0 >> sh) | (w1 << (32 - sh)) } & 0xFFF) as usize;
            w_rot[2 * t] = tab0[st] * scale[0];
            w_rot[2 * t + 1] = tab1[st] * scale[0];
        }
        let y_ref: f32 = (0..n_in).map(|i| w_rot[i] * xr[i]).sum::<f32>() + wout[0] * x[5] + wout[1] * x[77];
        assert!((y_eff - y_ref).abs() < 1e-4, "y_eff={y_eff} y_ref={y_ref}");
    }
}
