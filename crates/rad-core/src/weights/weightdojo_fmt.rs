use anyhow::{anyhow, Result};
use rad_gguf::{GgufFile, Value as GgufVal};
use serde_json::{json, Value as JsonVal};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use crate::safetensors::ShardedSafetensors;
use crate::weights::dequant::{self, FP4_E2M1, KVALUES_IQ4NL};
use crate::weights::exl3::{decode_exl3_matrix_f32, exl3_meta, has_exl3};
use crate::weights::janght::{
    decode_affine_g64_to_f32, decode_jangh_matrix_f32, decode_jangt_matrix_f32,
    decode_mxfp8_vec32_to_f32, jangt_infer_bits_x2, plan_janght_tensor,
    quantize_matrix_affine_g64, quantize_matrix_jangh, quantize_matrix_jangt,
    quantize_matrix_mxfp8_vec32, JanghtProjPlan,
};
use crate::weights::weightdojo::{
    choose_tensor_bpw, codebook_name, decode_fp8_ue8m0_to_f32, emit_exl3_tensors_pub,
    is_quantizable_name_pub, parse_layer_idx_pub, quantize_matrix_exl3, ShardedWriterPub,
    WeightDojoConfig, WeightDojoStats,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Exl3,
    GgufQ8_0,
    GgufQ4_0,
    GgufQ4K,
    GgufQ4KM,
    GgufQ5K,
    GgufQ5KM,
    GgufQ6K,
    GgufQ2K,
    GgufIq4Nl,
    GgufF16,
    GgufBf16,
    GgufF32,
    Fp8Ue8m0,
    Nvfp4,
    Mlx4,
    Mlx8,
    StBf16,
    StF16,
    Janght30,
    Janght14,
    Jangt,
    Jangh,
}

impl WeightFormat {
    pub fn is_gguf(self) -> bool {
        matches!(
            self,
            Self::GgufQ8_0
                | Self::GgufQ4_0
                | Self::GgufQ4K
                | Self::GgufQ4KM
                | Self::GgufQ5K
                | Self::GgufQ5KM
                | Self::GgufQ6K
                | Self::GgufQ2K
                | Self::GgufIq4Nl
                | Self::GgufF16
                | Self::GgufBf16
                | Self::GgufF32
        )
    }

    pub fn ggml_type(self) -> Option<u32> {
        match self {
            Self::GgufF32 => Some(0),
            Self::GgufF16 => Some(1),
            Self::GgufQ4_0 => Some(2),
            Self::GgufQ8_0 => Some(8),
            Self::GgufQ2K => Some(10),
            Self::GgufQ4K | Self::GgufQ4KM => Some(12),
            Self::GgufQ5K | Self::GgufQ5KM => Some(13),
            Self::GgufQ6K => Some(14),
            Self::GgufIq4Nl => Some(20),
            Self::GgufBf16 => Some(30),
            _ => None,
        }
    }

    pub fn gguf_file_type(self) -> u32 {
        match self {
            Self::GgufF32 => 0,
            Self::GgufF16 => 1,
            Self::GgufQ4_0 => 2,
            Self::GgufQ8_0 => 7,
            Self::GgufQ2K => 10,
            Self::GgufQ4K | Self::GgufQ4KM => 15,
            Self::GgufQ5K | Self::GgufQ5KM => 17,
            Self::GgufQ6K => 18,
            Self::GgufIq4Nl => 25,
            Self::GgufBf16 => 32,
            _ => 0,
        }
    }

    pub fn avg_bpw_est(self) -> f64 {
        match self {
            Self::Exl3 => 4.0,
            Self::GgufQ8_0 => 8.5,
            Self::GgufQ4_0 | Self::GgufIq4Nl | Self::GgufQ4K | Self::GgufQ4KM => 4.5,
            Self::GgufQ5K | Self::GgufQ5KM => 5.5,
            Self::GgufQ6K => 6.5625,
            Self::GgufQ2K => 2.625,
            Self::GgufF16 | Self::GgufBf16 | Self::StBf16 | Self::StF16 => 16.0,
            Self::GgufF32 => 32.0,
            Self::Fp8Ue8m0 => 8.0078125,
            Self::Nvfp4 => 4.5,
            Self::Mlx4 => 4.5,
            Self::Mlx8 => 8.5,
            Self::Janght30 => 2.965,
            Self::Janght14 => 1.430,
            Self::Jangt => 2.5,
            Self::Jangh => 3.0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Exl3 => "exl3",
            Self::GgufQ8_0 => "q8_0",
            Self::GgufQ4_0 => "q4_0",
            Self::GgufQ4K => "q4_k",
            Self::GgufQ4KM => "q4_k_m",
            Self::GgufQ5K => "q5_k",
            Self::GgufQ5KM => "q5_k_m",
            Self::GgufQ6K => "q6_k",
            Self::GgufQ2K => "q2_k",
            Self::GgufIq4Nl => "iq4_nl",
            Self::GgufF16 => "f16",
            Self::GgufBf16 => "bf16",
            Self::GgufF32 => "f32",
            Self::Fp8Ue8m0 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::Mlx4 => "mlx4",
            Self::Mlx8 => "mlx8",
            Self::StBf16 => "st_bf16",
            Self::StF16 => "st_f16",
            Self::Janght30 => "janght3.0",
            Self::Janght14 => "janght1.4",
            Self::Jangt => "jangt",
            Self::Jangh => "jangh",
        }
    }
}

pub fn parse_weight_format(s: &str) -> Result<WeightFormat> {
    match s.to_ascii_lowercase().replace('-', "_").as_str() {
        "exl3" => Ok(WeightFormat::Exl3),
        "q8" | "q8_0" | "gguf_q8_0" => Ok(WeightFormat::GgufQ8_0),
        "q4" | "q4_0" | "gguf_q4_0" => Ok(WeightFormat::GgufQ4_0),
        "q4_k" | "q4k" | "q4_k_s" | "gguf_q4_k" => Ok(WeightFormat::GgufQ4K),
        "q4_k_m" | "q4km" | "gguf_q4_k_m" => Ok(WeightFormat::GgufQ4KM),
        "q5_k" | "q5k" | "q5_k_s" | "gguf_q5_k" => Ok(WeightFormat::GgufQ5K),
        "q5_k_m" | "q5km" | "gguf_q5_k_m" => Ok(WeightFormat::GgufQ5KM),
        "q6_k" | "q6k" | "gguf_q6_k" => Ok(WeightFormat::GgufQ6K),
        "q2_k" | "q2k" | "gguf_q2_k" => Ok(WeightFormat::GgufQ2K),
        "iq4_nl" | "iq4nl" | "gguf_iq4_nl" => Ok(WeightFormat::GgufIq4Nl),
        "f16" | "fp16" | "gguf_f16" => Ok(WeightFormat::GgufF16),
        "bf16" | "gguf_bf16" => Ok(WeightFormat::GgufBf16),
        "f32" | "fp32" | "gguf_f32" => Ok(WeightFormat::GgufF32),
        "fp8" | "fp8_ue8m0" | "e4m3" => Ok(WeightFormat::Fp8Ue8m0),
        "nvfp4" | "fp4" | "mxfp4" => Ok(WeightFormat::Nvfp4),
        "mlx4" | "mlx_q4" | "mlx_4bit" => Ok(WeightFormat::Mlx4),
        "mlx8" | "mlx_q8" | "mlx_8bit" => Ok(WeightFormat::Mlx8),
        "st_bf16" | "safetensors_bf16" | "dequant_bf16" => Ok(WeightFormat::StBf16),
        "st_f16" | "safetensors_f16" | "dequant_f16" => Ok(WeightFormat::StF16),
        "janght" | "janght3" | "janght30" | "janght3_0" | "janght3.0" => Ok(WeightFormat::Janght30),
        "janght14" | "janght1_4" | "janght1.4" => Ok(WeightFormat::Janght14),
        "jangt" | "jt" => Ok(WeightFormat::Jangt),
        "jangh" | "jh" => Ok(WeightFormat::Jangh),
        other => Err(anyhow!(
            "unsupported format '{other}' (expected: exl3, janght3.0, janght1.4, jangt, jangh, q8_0, q4_0, q4_k, q4_k_m, q5_k, q5_k_m, q6_k, q2_k, iq4_nl, f16, bf16, f32, fp8, nvfp4, mlx4, mlx8, st_bf16, st_f16)"
        )),
    }
}

pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        29 => "IQ1_M",
        30 => "BF16",
        39 => "MXFP4",
        43 => "FP8_E4M3",
        _ => "UNKNOWN",
    }
}

#[inline]
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let sign: u8 = if v.is_sign_negative() { 0x80 } else { 0 };
    let a = v.abs().min(448.0f32);
    if a < 0.0009765625f32 {
        return sign;
    }
    if a < 0.015625f32 {
        let m = (a * 512.0f32).round().clamp(0.0, 7.0) as u8;
        return sign | m;
    }
    let bits = a.to_bits();
    let exp_unbiased = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    let mut e = exp_unbiased + 7;
    let mut m = ((frac + (1 << 19)) >> 20) as i32;
    if m >= 8 {
        m = 0;
        e += 1;
    }
    if e >= 15 {
        if m >= 7 {
            return sign | (15 << 3) | 6;
        }
        return sign | (15 << 3) | (m as u8);
    }
    if e <= 0 {
        let sm = (a * 512.0f32).round().clamp(0.0, 7.0) as u8;
        return sign | sm;
    }
    sign | ((e as u8) << 3) | (m as u8)
}

#[inline]
fn nearest_iq4_nl_idx(x: f32) -> u8 {
    let mut best = 0u8;
    let mut best_d = (x - KVALUES_IQ4NL[0] as f32).abs();
    for i in 1..16 {
        let d = (x - KVALUES_IQ4NL[i] as f32).abs();
        if d < best_d {
            best_d = d;
            best = i as u8;
        }
    }
    best
}

pub fn quantize_32_to_iq4_nl(vals: &[f32; 32], dst: &mut [u8]) {
    let mut amax = 0.0f32;
    let mut max_v = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > amax {
            amax = a;
            max_v = v;
        }
    }
    if amax == 0.0f32 {
        dst[..18].fill(0);
        return;
    }
    let mut d = max_v / -127.0f32;
    for _ in 0..2 {
        let inv = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for &v in vals {
            let idx = nearest_iq4_nl_idx(v * inv);
            let q = KVALUES_IQ4NL[idx as usize] as f32;
            num += v * q;
            den += q * q;
        }
        if den > 0.0f32 {
            d = num / den;
        }
    }
    let dh = dequant::f32_to_f16(d);
    let d_q = dequant::f16_to_f32(dh);
    let inv = if d_q != 0.0f32 { 1.0f32 / d_q } else { 0.0f32 };
    let db = dh.to_le_bytes();
    dst[0] = db[0];
    dst[1] = db[1];
    for j in 0..16 {
        let q0 = nearest_iq4_nl_idx(vals[j] * inv);
        let q1 = nearest_iq4_nl_idx(vals[j + 16] * inv);
        dst[2 + j] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
    }
}

fn pack_scale_min_k4(scales: &[u8; 8], mins: &[u8; 8], dst: &mut [u8]) {
    for j in 0..4 {
        dst[j] = (scales[j] & 63) | ((scales[j + 4] >> 4) << 6);
        dst[j + 4] = (mins[j] & 63) | ((mins[j + 4] >> 4) << 6);
        dst[j + 8] = (scales[j + 4] & 0x0f) | ((mins[j + 4] & 0x0f) << 4);
    }
}

fn fit_subblock_affine(xs: &[f32], qmax: f32) -> (f32, f32) {
    let mut mn = 0.0f32;
    let mut mx = 0.0f32;
    for &v in xs {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    let scale = if mx > mn { (mx - mn) / qmax } else { 0.0f32 };
    let min_pos = (-mn).max(0.0f32);
    (scale, min_pos)
}

pub fn quantize_256_to_q4_k(vals: &[f32; 256], dst: &mut [u8]) {
    let mut sc_f = [0.0f32; 8];
    let mut mn_f = [0.0f32; 8];
    let mut max_sc = 0.0f32;
    let mut max_mn = 0.0f32;
    for sb in 0..8 {
        let (s, m) = fit_subblock_affine(&vals[sb * 32..(sb + 1) * 32], 15.0f32);
        sc_f[sb] = s;
        mn_f[sb] = m;
        if s > max_sc {
            max_sc = s;
        }
        if m > max_mn {
            max_mn = m;
        }
    }
    let d_raw = max_sc / 63.0f32;
    let dmin_raw = max_mn / 63.0f32;
    let dh = dequant::f32_to_f16(d_raw);
    let dmh = dequant::f32_to_f16(dmin_raw);
    let d = dequant::f16_to_f32(dh);
    let dmin = dequant::f16_to_f32(dmh);
    dst[0..2].copy_from_slice(&dh.to_le_bytes());
    dst[2..4].copy_from_slice(&dmh.to_le_bytes());

    let mut sc_u = [0u8; 8];
    let mut mn_u = [0u8; 8];
    for sb in 0..8 {
        sc_u[sb] = if d > 0.0f32 {
            (sc_f[sb] / d).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        mn_u[sb] = if dmin > 0.0f32 {
            (mn_f[sb] / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }
    pack_scale_min_k4(&sc_u, &mn_u, &mut dst[4..16]);

    let qs = &mut dst[16..144];
    for c in 0..4 {
        let is = c * 2;
        let d1 = d * sc_u[is] as f32;
        let m1 = dmin * mn_u[is] as f32;
        let inv1 = if d1 > 0.0f32 { 1.0f32 / d1 } else { 0.0f32 };
        let d2 = d * sc_u[is + 1] as f32;
        let m2 = dmin * mn_u[is + 1] as f32;
        let inv2 = if d2 > 0.0f32 { 1.0f32 / d2 } else { 0.0f32 };
        let base = c * 64;
        for l in 0..32 {
            let q1 = ((vals[base + l] + m1) * inv1).round().clamp(0.0, 15.0) as u8;
            let q2 = ((vals[base + 32 + l] + m2) * inv2).round().clamp(0.0, 15.0) as u8;
            qs[c * 32 + l] = q1 | (q2 << 4);
        }
    }
}

pub fn quantize_256_to_q5_k(vals: &[f32; 256], dst: &mut [u8]) {
    let mut sc_f = [0.0f32; 8];
    let mut mn_f = [0.0f32; 8];
    let mut max_sc = 0.0f32;
    let mut max_mn = 0.0f32;
    for sb in 0..8 {
        let (s, m) = fit_subblock_affine(&vals[sb * 32..(sb + 1) * 32], 31.0f32);
        sc_f[sb] = s;
        mn_f[sb] = m;
        if s > max_sc {
            max_sc = s;
        }
        if m > max_mn {
            max_mn = m;
        }
    }
    let dh = dequant::f32_to_f16(max_sc / 63.0f32);
    let dmh = dequant::f32_to_f16(max_mn / 63.0f32);
    let d = dequant::f16_to_f32(dh);
    let dmin = dequant::f16_to_f32(dmh);
    dst[0..2].copy_from_slice(&dh.to_le_bytes());
    dst[2..4].copy_from_slice(&dmh.to_le_bytes());

    let mut sc_u = [0u8; 8];
    let mut mn_u = [0u8; 8];
    for sb in 0..8 {
        sc_u[sb] = if d > 0.0f32 {
            (sc_f[sb] / d).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        mn_u[sb] = if dmin > 0.0f32 {
            (mn_f[sb] / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }
    pack_scale_min_k4(&sc_u, &mn_u, &mut dst[4..16]);

    dst[16..48].fill(0);
    let mut u1 = 1u8;
    let mut u2 = 2u8;
    for c in 0..4 {
        let is = c * 2;
        let d1 = d * sc_u[is] as f32;
        let m1 = dmin * mn_u[is] as f32;
        let inv1 = if d1 > 0.0f32 { 1.0f32 / d1 } else { 0.0f32 };
        let d2 = d * sc_u[is + 1] as f32;
        let m2 = dmin * mn_u[is + 1] as f32;
        let inv2 = if d2 > 0.0f32 { 1.0f32 / d2 } else { 0.0f32 };
        let base = c * 64;
        for l in 0..32 {
            let q1 = ((vals[base + l] + m1) * inv1).round().clamp(0.0, 31.0) as u8;
            let q2 = ((vals[base + 32 + l] + m2) * inv2).round().clamp(0.0, 31.0) as u8;
            if q1 >= 16 {
                dst[16 + l] |= u1;
            }
            if q2 >= 16 {
                dst[16 + l] |= u2;
            }
            dst[48 + c * 32 + l] = (q1 & 0x0f) | ((q2 & 0x0f) << 4);
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

pub fn quantize_256_to_q6_k(vals: &[f32; 256], dst: &mut [u8]) {
    let mut sub_scales = [0.0f32; 16];
    let mut max_abs_s = 0.0f32;
    for ib in 0..16 {
        let mut amax = 0.0f32;
        let mut max_v = 0.0f32;
        for j in 0..16 {
            let v = vals[ib * 16 + j];
            let a = v.abs();
            if a > amax {
                amax = a;
                max_v = v;
            }
        }
        let s = max_v / -32.0f32;
        sub_scales[ib] = s;
        if s.abs() > max_abs_s {
            max_abs_s = s.abs();
        }
    }
    let dh = dequant::f32_to_f16(max_abs_s / 127.0f32);
    let d = dequant::f16_to_f32(dh);
    dst[0..208].fill(0);
    dst[208..210].copy_from_slice(&dh.to_le_bytes());

    let mut q_all = [32u8; 256];
    for ib in 0..16 {
        let sc_i8 = if d > 0.0f32 {
            (sub_scales[ib] / d).round().clamp(-127.0, 127.0) as i8
        } else {
            0i8
        };
        dst[192 + ib] = sc_i8 as u8;
        let dl = d * (sc_i8 as f32);
        let inv = if dl != 0.0f32 { 1.0f32 / dl } else { 0.0f32 };
        for j in 0..16 {
            let q = ((vals[ib * 16 + j] * inv).round().clamp(-32.0, 31.0) as i32 + 32) as u8;
            q_all[ib * 16 + j] = q;
        }
    }

    for half in 0..2 {
        let ql_off = half * 64;
        let qh_off = 128 + half * 32;
        let base = half * 128;
        for l in 0..32 {
            let q1 = q_all[base + l];
            let q2 = q_all[base + 32 + l];
            let q3 = q_all[base + 64 + l];
            let q4 = q_all[base + 96 + l];
            dst[ql_off + l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4);
            dst[ql_off + 32 + l] = (q2 & 0x0f) | ((q4 & 0x0f) << 4);
            dst[qh_off + l] = ((q1 >> 4) & 3)
                | (((q2 >> 4) & 3) << 2)
                | (((q3 >> 4) & 3) << 4)
                | (((q4 >> 4) & 3) << 6);
        }
    }
}

pub fn quantize_256_to_q2_k(vals: &[f32; 256], dst: &mut [u8]) {
    let mut sc_f = [0.0f32; 16];
    let mut mn_f = [0.0f32; 16];
    let mut max_sc = 0.0f32;
    let mut max_mn = 0.0f32;
    for ib in 0..16 {
        let (s, m) = fit_subblock_affine(&vals[ib * 16..(ib + 1) * 16], 3.0f32);
        sc_f[ib] = s;
        mn_f[ib] = m;
        if s > max_sc {
            max_sc = s;
        }
        if m > max_mn {
            max_mn = m;
        }
    }
    let dh = dequant::f32_to_f16(max_sc / 15.0f32);
    let dmh = dequant::f32_to_f16(max_mn / 15.0f32);
    let d = dequant::f16_to_f32(dh);
    let dmin = dequant::f16_to_f32(dmh);
    dst[0..80].fill(0);
    dst[80..82].copy_from_slice(&dh.to_le_bytes());
    dst[82..84].copy_from_slice(&dmh.to_le_bytes());

    let mut q_all = [0u8; 256];
    for ib in 0..16 {
        let s_u = if d > 0.0f32 {
            (sc_f[ib] / d).round().clamp(0.0, 15.0) as u8
        } else {
            0
        };
        let m_u = if dmin > 0.0f32 {
            (mn_f[ib] / dmin).round().clamp(0.0, 15.0) as u8
        } else {
            0
        };
        dst[ib] = (s_u & 0x0f) | (m_u << 4);
        let dl = d * s_u as f32;
        let ml = dmin * m_u as f32;
        let inv = if dl > 0.0f32 { 1.0f32 / dl } else { 0.0f32 };
        for j in 0..16 {
            q_all[ib * 16 + j] = ((vals[ib * 16 + j] + ml) * inv).round().clamp(0.0, 3.0) as u8;
        }
    }

    let qs = &mut dst[16..80];
    let mut oi = 0usize;
    for n in 0..2 {
        for shift in [0u8, 2, 4, 6] {
            for l in 0..16 {
                qs[n * 32 + l] |= (q_all[oi] & 3) << shift;
                oi += 1;
            }
            for l in 0..16 {
                qs[n * 32 + 16 + l] |= (q_all[oi] & 3) << shift;
                oi += 1;
            }
        }
    }
}

pub fn quantize_slice_ggml(data: &[f32], ggml_type: u32, threads: usize) -> Result<Vec<u8>> {
    let n = data.len();
    match ggml_type {
        0 => {
            let mut out = Vec::with_capacity(n * 4);
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        1 => {
            let mut out = Vec::with_capacity(n * 2);
            for &v in data {
                out.extend_from_slice(&dequant::f32_to_f16(v).to_le_bytes());
            }
            Ok(out)
        }
        30 => {
            let mut out = Vec::with_capacity(n * 2);
            for &v in data {
                out.extend_from_slice(&dequant::f32_to_bf16(v).to_le_bytes());
            }
            Ok(out)
        }
        2 | 8 | 20 => {
            if n % 32 != 0 {
                return Err(anyhow!("ggml type {ggml_type} requires length multiple of 32, got {n}"));
            }
            let bs = if ggml_type == 8 { 34usize } else { 18usize };
            let nb = n / 32;
            let mut out = vec![0u8; nb * bs];
            let nt = threads.clamp(1, 32).min(nb.max(1));
            let chunk = (nb + nt - 1) / nt;
            std::thread::scope(|sc| {
                for (ti, out_ch) in out.chunks_mut(chunk * bs).enumerate() {
                    let b0 = ti * chunk;
                    let cnt = out_ch.len() / bs;
                    sc.spawn(move || {
                        for i in 0..cnt {
                            let s0 = (b0 + i) * 32;
                            let arr: &[f32; 32] = data[s0..s0 + 32].try_into().unwrap();
                            let dst = &mut out_ch[i * bs..(i + 1) * bs];
                            match ggml_type {
                                8 => dequant::quantize_32_to_q8_0(arr, dst),
                                2 => dequant::quantize_32_to_q4_0(arr, dst),
                                20 => quantize_32_to_iq4_nl(arr, dst),
                                _ => {}
                            }
                        }
                    });
                }
            });
            Ok(out)
        }
        10 | 12 | 13 | 14 => {
            if n % 256 != 0 {
                return Err(anyhow!("ggml type {ggml_type} requires length multiple of 256, got {n}"));
            }
            let bs = match ggml_type {
                10 => 84usize,
                12 => 144usize,
                13 => 176usize,
                14 => 210usize,
                _ => unreachable!(),
            };
            let nb = n / 256;
            let mut out = vec![0u8; nb * bs];
            let nt = threads.clamp(1, 32).min(nb.max(1));
            let chunk = (nb + nt - 1) / nt;
            std::thread::scope(|sc| {
                for (ti, out_ch) in out.chunks_mut(chunk * bs).enumerate() {
                    let b0 = ti * chunk;
                    let cnt = out_ch.len() / bs;
                    sc.spawn(move || {
                        for i in 0..cnt {
                            let s0 = (b0 + i) * 256;
                            let arr: &[f32; 256] = data[s0..s0 + 256].try_into().unwrap();
                            let dst = &mut out_ch[i * bs..(i + 1) * bs];
                            match ggml_type {
                                10 => quantize_256_to_q2_k(arr, dst),
                                12 => quantize_256_to_q4_k(arr, dst),
                                13 => quantize_256_to_q5_k(arr, dst),
                                14 => quantize_256_to_q6_k(arr, dst),
                                _ => {}
                            }
                        }
                    });
                }
            });
            Ok(out)
        }
        other => Err(anyhow!("unsupported ggml quantization target type {other}")),
    }
}

pub fn quantize_matrix_fp8_ue8m0(w: &[f32], n_out: usize, n_in: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if n_out % 32 != 0 || n_in % 32 != 0 {
        return Err(anyhow!("fp8_ue8m0 requires dims multiple of 32, got {n_out}x{n_in}"));
    }
    let rb = n_out / 32;
    let cb = n_in / 32;
    let mut w_q = vec![0u8; n_out * n_in];
    let mut scales = vec![0u8; rb * cb];
    for br in 0..rb {
        for bc in 0..cb {
            let mut amax = 0.0f32;
            for r in (br * 32)..((br + 1) * 32) {
                let row = &w[r * n_in + bc * 32..r * n_in + (bc + 1) * 32];
                for &v in row {
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
            }
            let e = if amax <= 0.0f32 {
                255u8
            } else {
                let needed = (amax / 448.0f32).log2().ceil() as i32 + 127;
                needed.clamp(1, 254) as u8
            };
            scales[br * cb + bc] = e;
            let inv = if e == 255 {
                0.0f32
            } else {
                1.0f32 / f32::from_bits((e as u32) << 23)
            };
            for r in (br * 32)..((br + 1) * 32) {
                for c in (bc * 32)..((bc + 1) * 32) {
                    w_q[r * n_in + c] = f32_to_fp8_e4m3(w[r * n_in + c] * inv);
                }
            }
        }
    }
    Ok((w_q, scales))
}

#[inline]
fn nearest_fp4_e2m1(v: f32) -> u8 {
    let sign_bit = if v.is_sign_negative() { 8u8 } else { 0u8 };
    let a = v.abs();
    let idx = if a < 0.25 {
        0u8
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign_bit | idx
}

pub fn quantize_matrix_nvfp4(w: &[f32], n_out: usize, n_in: usize) -> Result<(Vec<u8>, Vec<u8>, f32)> {
    if n_in % 16 != 0 {
        return Err(anyhow!("nvfp4 requires n_in multiple of 16, got {n_in}"));
    }
    let mut g_amax = 0.0f32;
    for &v in w {
        let a = v.abs();
        if a > g_amax {
            g_amax = a;
        }
    }
    let global_scale = if g_amax > 0.0f32 {
        g_amax / (6.0f32 * 448.0f32)
    } else {
        1.0f32
    };
    let n_groups = n_in / 16;
    let mut packed = vec![0u8; n_out * (n_in / 2)];
    let mut scales = vec![0u8; n_out * n_groups];
    for r in 0..n_out {
        for g in 0..n_groups {
            let base = r * n_in + g * 16;
            let mut amax = 0.0f32;
            for j in 0..16 {
                let a = w[base + j].abs();
                if a > amax {
                    amax = a;
                }
            }
            let sc_raw = amax / (6.0f32 * global_scale);
            let sc_b = f32_to_fp8_e4m3(sc_raw);
            scales[r * n_groups + g] = sc_b;
            let eff = global_scale * dequant::fp8_e4m3_to_f32(sc_b);
            let inv = if eff > 0.0f32 { 1.0f32 / eff } else { 0.0f32 };
            let pbase = r * (n_in / 2) + g * 8;
            for j in 0..8 {
                let q0 = nearest_fp4_e2m1(w[base + j * 2] * inv);
                let q1 = nearest_fp4_e2m1(w[base + j * 2 + 1] * inv);
                packed[pbase + j] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
            }
        }
    }
    Ok((packed, scales, global_scale))
}

pub fn decode_nvfp4_to_f32(packed: &[u8], scales: &[u8], global_scale: f32, n_out: usize, n_in: usize) -> Vec<f32> {
    let n_groups = n_in / 16;
    let mut out = vec![0.0f32; n_out * n_in];
    for r in 0..n_out {
        for g in 0..n_groups {
            let sc = global_scale * dequant::fp8_e4m3_to_f32(scales[r * n_groups + g]);
            let pbase = r * (n_in / 2) + g * 8;
            let obase = r * n_in + g * 16;
            for j in 0..8 {
                let b = packed[pbase + j];
                out[obase + j * 2] = FP4_E2M1[(b & 0x0f) as usize] * sc;
                out[obase + j * 2 + 1] = FP4_E2M1[(b >> 4) as usize] * sc;
            }
        }
    }
    out
}

pub fn quantize_matrix_mlx(w: &[f32], n_out: usize, n_in: usize, bits: usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let gs = 64usize;
    if n_in % gs != 0 {
        return Err(anyhow!("mlx q{bits} requires n_in multiple of {gs}, got {n_in}"));
    }
    if bits != 4 && bits != 8 {
        return Err(anyhow!("mlx quantization supports bits=4 or 8, got {bits}"));
    }
    let n_groups = n_in / gs;
    let per_u32 = 32 / bits;
    let qmax = ((1u32 << bits) - 1) as f32;
    let u32_per_row = n_in / per_u32;
    let mut packed = vec![0u8; n_out * u32_per_row * 4];
    let mut scales = vec![0u8; n_out * n_groups * 2];
    let mut biases = vec![0u8; n_out * n_groups * 2];
    for r in 0..n_out {
        for g in 0..n_groups {
            let base = r * n_in + g * gs;
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for j in 0..gs {
                let v = w[base + j];
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let bh = dequant::f32_to_f16(mn);
            let bias = dequant::f16_to_f32(bh);
            let sc_raw = if mx > bias { (mx - bias) / qmax } else { 0.0f32 };
            let sh = dequant::f32_to_f16(sc_raw);
            let sc = dequant::f16_to_f32(sh);
            let inv = if sc > 0.0f32 { 1.0f32 / sc } else { 0.0f32 };
            let sb_off = (r * n_groups + g) * 2;
            scales[sb_off..sb_off + 2].copy_from_slice(&sh.to_le_bytes());
            biases[sb_off..sb_off + 2].copy_from_slice(&bh.to_le_bytes());
            let w_per_g = gs / per_u32;
            for wi in 0..w_per_g {
                let mut word = 0u32;
                for k in 0..per_u32 {
                    let v = w[base + wi * per_u32 + k];
                    let q = ((v - bias) * inv).round().clamp(0.0, qmax) as u32;
                    word |= q << (k * bits);
                }
                let poff = (r * u32_per_row + g * w_per_g + wi) * 4;
                packed[poff..poff + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    }
    Ok((packed, scales, biases))
}

pub fn decode_mlx_to_f32(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    n_out: usize,
    n_in: usize,
    bits: usize,
    gs: usize,
) -> Vec<f32> {
    let n_groups = n_in / gs;
    let per_u32 = 32 / bits;
    let mask = (1u32 << bits) - 1;
    let u32_per_row = n_in / per_u32;
    let mut out = vec![0.0f32; n_out * n_in];
    for r in 0..n_out {
        for g in 0..n_groups {
            let sb_off = (r * n_groups + g) * 2;
            let sc = dequant::f16_to_f32(u16::from_le_bytes([scales[sb_off], scales[sb_off + 1]]));
            let bi = dequant::f16_to_f32(u16::from_le_bytes([biases[sb_off], biases[sb_off + 1]]));
            let w_per_g = gs / per_u32;
            for wi in 0..w_per_g {
                let poff = (r * u32_per_row + g * w_per_g + wi) * 4;
                let word = u32::from_le_bytes([packed[poff], packed[poff + 1], packed[poff + 2], packed[poff + 3]]);
                for k in 0..per_u32 {
                    let q = ((word >> (k * bits)) & mask) as f32;
                    out[r * n_in + g * gs + wi * per_u32 + k] = q * sc + bi;
                }
            }
        }
    }
    out
}

pub struct GgufTensorOut {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub data: Vec<u8>,
}

fn gguf_val_type(v: &GgufVal) -> u32 {
    match v {
        GgufVal::U8(_) => 0,
        GgufVal::I8(_) => 1,
        GgufVal::U16(_) => 2,
        GgufVal::I16(_) => 3,
        GgufVal::U32(_) => 4,
        GgufVal::I32(_) => 5,
        GgufVal::F32(_) => 6,
        GgufVal::Bool(_) => 7,
        GgufVal::Str(_) => 8,
        GgufVal::Arr(_) => 9,
        GgufVal::U64(_) => 10,
        GgufVal::I64(_) => 11,
        GgufVal::F64(_) => 12,
    }
}

fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> Result<()> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())?;
    w.write_all(b)?;
    Ok(())
}

fn write_gguf_val_body<W: Write>(w: &mut W, v: &GgufVal) -> Result<()> {
    match v {
        GgufVal::U8(x) => w.write_all(&[*x])?,
        GgufVal::I8(x) => w.write_all(&[*x as u8])?,
        GgufVal::U16(x) => w.write_all(&x.to_le_bytes())?,
        GgufVal::I16(x) => w.write_all(&x.to_le_bytes())?,
        GgufVal::U32(x) => w.write_all(&x.to_le_bytes())?,
        GgufVal::I32(x) => w.write_all(&x.to_le_bytes())?,
        GgufVal::F32(x) => w.write_all(&x.to_le_bytes())?,
        GgufVal::Bool(x) => w.write_all(&[if *x { 1 } else { 0 }])?,
        GgufVal::Str(s) => write_gguf_str(w, s)?,
        GgufVal::U64(x) => w.write_all(&x.to_le_bytes())?,
        GgufVal::I64(x) => w.write_all(&x.to_le_bytes())?,
        GgufVal::F64(x) => w.write_all(&x.to_le_bytes())?,
        GgufVal::Arr(arr) => {
            let elem_ty = arr.first().map(gguf_val_type).unwrap_or(4);
            w.write_all(&elem_ty.to_le_bytes())?;
            w.write_all(&(arr.len() as u64).to_le_bytes())?;
            for item in arr {
                write_gguf_val_body(w, item)?;
            }
        }
    }
    Ok(())
}

pub fn write_gguf_file(path: &Path, kv: &BTreeMap<String, GgufVal>, tensors: &[GgufTensorOut]) -> Result<u64> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let align: usize = 32;
    let mut header = Vec::with_capacity(1024 * 1024);
    header.write_all(b"GGUF")?;
    header.write_all(&3u32.to_le_bytes())?;
    header.write_all(&(tensors.len() as u64).to_le_bytes())?;
    header.write_all(&(kv.len() as u64).to_le_bytes())?;
    for (k, v) in kv {
        write_gguf_str(&mut header, k)?;
        header.write_all(&gguf_val_type(v).to_le_bytes())?;
        write_gguf_val_body(&mut header, v)?;
    }

    let mut rel_off: u64 = 0;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        offsets.push(rel_off);
        write_gguf_str(&mut header, &t.name)?;
        header.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for &d in &t.dims {
            header.write_all(&d.to_le_bytes())?;
        }
        header.write_all(&t.ggml_type.to_le_bytes())?;
        header.write_all(&rel_off.to_le_bytes())?;
        let padded = (t.data.len() as u64 + align as u64 - 1) & !(align as u64 - 1);
        rel_off += padded;
    }

    let pad_hdr = (align - (header.len() % align)) % align;
    header.resize(header.len() + pad_hdr, 0u8);

    let f = File::create(path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
    w.write_all(&header)?;
    let zeros = [0u8; 32];
    for t in tensors {
        w.write_all(&t.data)?;
        let rem = t.data.len() % align;
        if rem != 0 {
            w.write_all(&zeros[..align - rem])?;
        }
    }
    w.flush()?;
    Ok(header.len() as u64 + rel_off)
}

fn is_gguf_path(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext.eq_ignore_ascii_case("gguf") {
            return Some(path.to_path_buf());
        }
        return None;
    }
    if path.is_dir() {
        let mut has_st = false;
        let mut ggufs = Vec::new();
        if let Ok(rd) = fs::read_dir(path) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file() {
                    let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
                    if ext.eq_ignore_ascii_case("safetensors") {
                        has_st = true;
                    } else if ext.eq_ignore_ascii_case("gguf") {
                        ggufs.push(p);
                    }
                }
            }
        }
        if !has_st && !ggufs.is_empty() {
            ggufs.sort();
            return Some(ggufs.remove(0));
        }
    }
    None
}

fn hf_name_to_gguf(name: &str) -> String {
    match name {
        "model.embed_tokens.weight" | "embed_tokens.weight" | "tok_embeddings.weight" => {
            return "token_embd.weight".to_string();
        }
        "model.norm.weight" | "norm.weight" => {
            return "output_norm.weight".to_string();
        }
        "lm_head.weight" | "head.weight" => {
            return "output.weight".to_string();
        }
        _ => {}
    }
    if let Some(rest) = name
        .strip_prefix("model.layers.")
        .or_else(|| name.strip_prefix("layers."))
    {
        if let Some(dot) = rest.find('.') {
            let lidx = &rest[..dot];
            let tail = &rest[dot + 1..];
            let mapped = match tail {
                "input_layernorm.weight" => "attn_norm.weight",
                "post_attention_layernorm.weight" => "ffn_norm.weight",
                "self_attn.q_proj.weight" => "attn_q.weight",
                "self_attn.q_proj.bias" => "attn_q.bias",
                "self_attn.k_proj.weight" => "attn_k.weight",
                "self_attn.k_proj.bias" => "attn_k.bias",
                "self_attn.v_proj.weight" => "attn_v.weight",
                "self_attn.v_proj.bias" => "attn_v.bias",
                "self_attn.o_proj.weight" => "attn_output.weight",
                "self_attn.q_norm.weight" => "attn_q_norm.weight",
                "self_attn.k_norm.weight" => "attn_k_norm.weight",
                "mlp.gate_proj.weight" => "ffn_gate.weight",
                "mlp.up_proj.weight" => "ffn_up.weight",
                "mlp.down_proj.weight" => "ffn_down.weight",
                "mlp.gate.weight" => "ffn_gate_inp.weight",
                _ => tail,
            };
            return format!("blk.{lidx}.{mapped}");
        }
    }
    name.to_string()
}

fn gguf_name_to_hf(name: &str) -> String {
    match name {
        "token_embd.weight" => return "model.embed_tokens.weight".to_string(),
        "output_norm.weight" => return "model.norm.weight".to_string(),
        "output.weight" => return "lm_head.weight".to_string(),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some(dot) = rest.find('.') {
            let lidx = &rest[..dot];
            let tail = &rest[dot + 1..];
            let mapped = match tail {
                "attn_norm.weight" => "input_layernorm.weight",
                "ffn_norm.weight" => "post_attention_layernorm.weight",
                "attn_q.weight" => "self_attn.q_proj.weight",
                "attn_q.bias" => "self_attn.q_proj.bias",
                "attn_k.weight" => "self_attn.k_proj.weight",
                "attn_k.bias" => "self_attn.k_proj.bias",
                "attn_v.weight" => "self_attn.v_proj.weight",
                "attn_v.bias" => "self_attn.v_proj.bias",
                "attn_output.weight" => "self_attn.o_proj.weight",
                "attn_q_norm.weight" => "self_attn.q_norm.weight",
                "attn_k_norm.weight" => "self_attn.k_norm.weight",
                "ffn_gate.weight" => "mlp.gate_proj.weight",
                "ffn_up.weight" => "mlp.up_proj.weight",
                "ffn_down.weight" => "mlp.down_proj.weight",
                "ffn_gate_inp.weight" => "mlp.gate.weight",
                _ => tail,
            };
            return format!("model.layers.{lidx}.{mapped}");
        }
    }
    name.to_string()
}

fn build_gguf_kv_from_hf(in_dir: &Path, fmt: WeightFormat) -> BTreeMap<String, GgufVal> {
    let mut kv = BTreeMap::new();
    kv.insert("general.quantization_version".to_string(), GgufVal::U32(2));
    kv.insert("general.file_type".to_string(), GgufVal::U32(fmt.gguf_file_type()));
    kv.insert("general.alignment".to_string(), GgufVal::U32(32));
    let mut arch = "llama".to_string();
    let cfg_path = if in_dir.is_dir() {
        in_dir.join("config.json")
    } else {
        in_dir.parent().unwrap_or(in_dir).join("config.json")
    };
    if let Ok(txt) = fs::read_to_string(&cfg_path) {
        if let Ok(v) = serde_json::from_str::<JsonVal>(&txt) {
            let tc = v.get("text_config").unwrap_or(&v);
            if let Some(mt) = tc.get("model_type").or_else(|| v.get("model_type")).and_then(|x| x.as_str()) {
                arch = match mt {
                    "qwen2" | "qwen2_moe" => "qwen2".to_string(),
                    "qwen3" | "qwen3_moe" | "qwen3_next" => mt.to_string(),
                    "qwen4" | "qwen4_moe" => "qwen4".to_string(),
                    "deepseek_v3" | "deepseek_v4" => "deepseek2".to_string(),
                    "gemma2" | "gemma3" | "gemma4" => mt.to_string(),
                    other => other.to_string(),
                };
            }
            kv.insert("general.architecture".to_string(), GgufVal::Str(arch.clone()));
            if let Some(n) = tc.get("num_hidden_layers").and_then(|x| x.as_u64()) {
                kv.insert(format!("{arch}.block_count"), GgufVal::U32(n as u32));
            }
            if let Some(n) = tc.get("hidden_size").and_then(|x| x.as_u64()) {
                kv.insert(format!("{arch}.embedding_length"), GgufVal::U32(n as u32));
            }
            if let Some(n) = tc.get("intermediate_size").and_then(|x| x.as_u64()) {
                kv.insert(format!("{arch}.feed_forward_length"), GgufVal::U32(n as u32));
            }
            if let Some(n) = tc.get("num_attention_heads").and_then(|x| x.as_u64()) {
                kv.insert(format!("{arch}.attention.head_count"), GgufVal::U32(n as u32));
            }
            if let Some(n) = tc.get("num_key_value_heads").and_then(|x| x.as_u64()) {
                kv.insert(format!("{arch}.attention.head_count_kv"), GgufVal::U32(n as u32));
            }
            if let Some(n) = tc.get("max_position_embeddings").and_then(|x| x.as_u64()) {
                kv.insert(format!("{arch}.context_length"), GgufVal::U32(n as u32));
            }
            if let Some(f) = tc.get("rms_norm_eps").and_then(|x| x.as_f64()) {
                kv.insert(format!("{arch}.attention.layer_norm_rms_epsilon"), GgufVal::F32(f as f32));
            }
            if let Some(f) = tc.get("rope_theta").and_then(|x| x.as_f64()) {
                kv.insert(format!("{arch}.rope.freq_base"), GgufVal::F32(f as f32));
            }
            if let Some(n) = tc.get("num_experts").or_else(|| tc.get("n_routed_experts")).and_then(|x| x.as_u64()) {
                kv.insert(format!("{arch}.expert_count"), GgufVal::U32(n as u32));
            }
            if let Some(n) = tc.get("num_experts_per_tok").and_then(|x| x.as_u64()) {
                kv.insert(format!("{arch}.expert_used_count"), GgufVal::U32(n as u32));
            }
            if let Some(n) = tc.get("bos_token_id").or_else(|| v.get("bos_token_id")).and_then(|x| x.as_u64()) {
                kv.insert("tokenizer.ggml.bos_token_id".to_string(), GgufVal::U32(n as u32));
            }
            if let Some(n) = tc.get("eos_token_id").or_else(|| v.get("eos_token_id")).and_then(|x| x.as_u64()) {
                kv.insert("tokenizer.ggml.eos_token_id".to_string(), GgufVal::U32(n as u32));
            }
        }
    } else {
        kv.insert("general.architecture".to_string(), GgufVal::Str(arch));
    }

    let tok_path = if in_dir.is_dir() {
        in_dir.join("tokenizer.json")
    } else {
        in_dir.parent().unwrap_or(in_dir).join("tokenizer.json")
    };
    if let Ok(txt) = fs::read_to_string(&tok_path) {
        if let Ok(v) = serde_json::from_str::<JsonVal>(&txt) {
            if let Some(vocab) = v.get("model").and_then(|m| m.get("vocab")).and_then(|x| x.as_object()) {
                let mut pairs: Vec<(u64, String)> = vocab
                    .iter()
                    .filter_map(|(tok, id)| id.as_u64().map(|i| (i, tok.clone())))
                    .collect();
                if let Some(added) = v.get("added_tokens").and_then(|x| x.as_array()) {
                    for a in added {
                        if let (Some(id), Some(c)) = (
                            a.get("id").and_then(|x| x.as_u64()),
                            a.get("content").and_then(|x| x.as_str()),
                        ) {
                            pairs.push((id, c.to_string()));
                        }
                    }
                }
                pairs.sort_by_key(|(i, _)| *i);
                pairs.dedup_by_key(|(i, _)| *i);
                let max_id = pairs.last().map(|(i, _)| *i as usize).unwrap_or(0);
                if !pairs.is_empty() && max_id < 512_000 {
                    let mut tokens = vec![GgufVal::Str(String::new()); max_id + 1];
                    for (id, tok) in pairs {
                        tokens[id as usize] = GgufVal::Str(tok);
                    }
                    kv.insert("tokenizer.ggml.model".to_string(), GgufVal::Str("gpt2".to_string()));
                    kv.insert("tokenizer.ggml.tokens".to_string(), GgufVal::Arr(tokens));
                }
            }
            if let Some(merges) = v.get("model").and_then(|m| m.get("merges")).and_then(|x| x.as_array()) {
                let mut mlist = Vec::with_capacity(merges.len());
                for m in merges {
                    if let Some(s) = m.as_str() {
                        mlist.push(GgufVal::Str(s.to_string()));
                    } else if let Some(a) = m.as_array() {
                        if a.len() == 2 {
                            if let (Some(p0), Some(p1)) = (a[0].as_str(), a[1].as_str()) {
                                mlist.push(GgufVal::Str(format!("{p0} {p1}")));
                            }
                        }
                    }
                }
                if !mlist.is_empty() {
                    kv.insert("tokenizer.ggml.merges".to_string(), GgufVal::Arr(mlist));
                }
            }
        }
    }
    kv
}

fn choose_ggml_type_for_tensor(
    name: &str,
    shape: &[usize],
    cfg: &WeightDojoConfig,
    max_layer: usize,
) -> u32 {
    if shape.len() < 2 {
        return 0;
    }
    let inner = *shape.last().unwrap_or(&0);
    if !is_quantizable_name_pub(name)
        && !name.contains("token_embd")
        && !name.contains("embed_tokens")
        && name != "output.weight"
        && name != "lm_head.weight"
    {
        return 0;
    }
    let is_head = name == "output.weight" || name.ends_with("lm_head.weight") || name == "head.weight";
    let is_embd = name == "token_embd.weight" || name.contains("embed_tokens");
    let is_exp = name.contains(".experts.") || name.contains("_exps.");

    let base_fmt = if is_head {
        cfg.head_format.unwrap_or(match cfg.format {
            WeightFormat::GgufQ4KM | WeightFormat::GgufQ5KM | WeightFormat::GgufQ4K | WeightFormat::GgufQ5K | WeightFormat::GgufQ2K => WeightFormat::GgufQ6K,
            other => other,
        })
    } else if is_embd {
        cfg.embd_format.unwrap_or(match cfg.format {
            WeightFormat::GgufQ2K => WeightFormat::GgufQ6K,
            WeightFormat::GgufQ4KM | WeightFormat::GgufQ5KM => WeightFormat::GgufQ6K,
            other => other,
        })
    } else if is_exp {
        cfg.expert_format.unwrap_or(cfg.format)
    } else {
        cfg.dense_format.unwrap_or(cfg.format)
    };

    let mut chosen = base_fmt.ggml_type().unwrap_or(8);

    if matches!(cfg.format, WeightFormat::GgufQ4KM | WeightFormat::GgufQ5KM)
        && cfg.dense_format.is_none()
        && cfg.expert_format.is_none()
        && !is_head
        && !is_embd
    {
        let layer = parse_layer_idx_pub(name);
        let is_edge = layer.map(|l| l == 0 || (max_layer > 2 && l + 1 >= max_layer)).unwrap_or(false);
        let is_v_or_down = name.contains("attn_v.")
            || name.contains("v_proj.")
            || name.contains("ffn_down.")
            || name.contains("down_proj.");
        if is_edge || is_v_or_down {
            chosen = 14;
        }
    }

    if matches!(chosen, 10 | 12 | 13 | 14) && (inner % 256) != 0 {
        if (inner % 32) == 0 {
            chosen = 8;
        } else {
            chosen = 1;
        }
    } else if matches!(chosen, 2 | 8 | 20) && (inner % 32) != 0 {
        chosen = 1;
    }
    chosen
}

fn infer_jangh_bits_k(words: usize, st: &ShardedSafetensors, prefix: &str) -> (u32, usize) {
    let bits_name = format!("{prefix}.tq2_bits");
    if st.has_tensor(&bits_name) {
        if let Ok((_, b)) = st.tensor_bytes(&bits_name) {
            if b.len() >= 4 {
                let bits = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if (2..=4).contains(&bits) {
                    return (bits, (words * 32) / (bits as usize));
                }
            }
        }
    }
    for k_cand in [2304usize, 1152, 5120, 4096, 2048, 1024, 512, 256] {
        for bits in [4u32, 3, 2] {
            if (k_cand * (bits as usize)) == words * 32 {
                return (bits, k_cand);
            }
        }
    }
    if (words * 32) % 4 == 0 {
        (4, (words * 32) / 4)
    } else if (words * 32) % 3 == 0 {
        (3, (words * 32) / 3)
    } else {
        (2, (words * 32) / 2)
    }
}

pub fn decode_any_st_tensor_f32(
    st: &ShardedSafetensors,
    name: &str,
) -> Result<(Vec<usize>, Vec<f32>, Vec<String>)> {
    if let Some(prefix) = name.strip_suffix(".jt_packed") {
        let (tp, pb) = st.tensor_bytes(name)?;
        let sc_name = format!("{prefix}.jt_scale");
        let su_name = format!("{prefix}.jt_su");
        let cs_name = format!("{prefix}.jt_cs");
        let oc_name = format!("{prefix}.jt_ocol");
        let wo_name = format!("{prefix}.jt_wout");
        if st.has_tensor(&sc_name) && st.has_tensor(&su_name) {
            let (_, scb) = st.tensor_bytes(&sc_name)?;
            let (ts_su, sub) = st.tensor_bytes(&su_name)?;
            let k = ts_su.shape[0];
            let csb = if st.has_tensor(&cs_name) {
                Some(st.tensor_bytes(&cs_name)?.1)
            } else {
                None
            };
            let ocb = if st.has_tensor(&oc_name) {
                Some(st.tensor_bytes(&oc_name)?.1)
            } else {
                None
            };
            let wob = if st.has_tensor(&wo_name) {
                Some(st.tensor_bytes(&wo_name)?.1)
            } else {
                None
            };
            let mut consumed = vec![name.to_string(), sc_name, su_name];
            if csb.is_some() {
                consumed.push(cs_name);
            }
            if ocb.is_some() {
                consumed.push(oc_name);
            }
            if wob.is_some() {
                consumed.push(wo_name);
            }
            if tp.shape.len() == 2 {
                let n = tp.shape[0];
                let words = tp.shape[1];
                let bits_x2 = jangt_infer_bits_x2(k, words)
                    .ok_or_else(|| anyhow!("cannot infer JANGT bits_x2 for {name} k={k} words={words}"))?;
                let n_out = ocb.map(|b| b.len() / 4).unwrap_or(0);
                let w = decode_jangt_matrix_f32(pb, scb, sub, csb, ocb, wob, n, k, words, bits_x2, n_out)?;
                return Ok((vec![n, k], w, consumed));
            } else if tp.shape.len() == 3 {
                let e_cnt = tp.shape[0];
                let n = tp.shape[1];
                let words = tp.shape[2];
                let bits_x2 = jangt_infer_bits_x2(k, words)
                    .ok_or_else(|| anyhow!("cannot infer JANGT bits_x2 for {name} k={k} words={words}"))?;
                let n_out = ocb.map(|b| b.len() / (4 * e_cnt.max(1))).unwrap_or(0);
                let mut all = Vec::with_capacity(e_cnt * n * k);
                for e in 0..e_cnt {
                    let p_sl = &pb[e * n * words * 4..(e + 1) * n * words * 4];
                    let s_sl = &scb[e * n * 4..(e + 1) * n * 4];
                    let c_sl = csb.map(|b| &b[e * k * 4..(e + 1) * k * 4]);
                    let o_sl = ocb.map(|b| &b[e * n_out * 4..(e + 1) * n_out * 4]);
                    let w_sl = wob.map(|b| &b[e * n * n_out * 2..(e + 1) * n * n_out * 2]);
                    let mut m = decode_jangt_matrix_f32(p_sl, s_sl, sub, c_sl, o_sl, w_sl, n, k, words, bits_x2, n_out)?;
                    all.append(&mut m);
                }
                return Ok((vec![e_cnt, n, k], all, consumed));
            }
        }
    }
    if let Some(prefix) = name.strip_suffix(".tq2_packed") {
        let (tp, pb) = st.tensor_bytes(name)?;
        let sc_name = format!("{prefix}.tq2_scales");
        if st.has_tensor(&sc_name) {
            let (_, scb) = st.tensor_bytes(&sc_name)?;
            let consumed = vec![name.to_string(), sc_name];
            if tp.shape.len() == 2 {
                let n = tp.shape[0];
                let words = tp.shape[1];
                let (bits, k) = infer_jangh_bits_k(words, st, prefix);
                let w = decode_jangh_matrix_f32(pb, scb, n, k, bits)?;
                return Ok((vec![n, k], w, consumed));
            } else if tp.shape.len() == 3 {
                let e_cnt = tp.shape[0];
                let n = tp.shape[1];
                let words = tp.shape[2];
                let (bits, k) = infer_jangh_bits_k(words, st, prefix);
                let mut all = Vec::with_capacity(e_cnt * n * k);
                for e in 0..e_cnt {
                    let p_sl = &pb[e * n * words * 4..(e + 1) * n * words * 4];
                    let s_sl = &scb[e * n * 2..(e + 1) * n * 2];
                    let mut m = decode_jangh_matrix_f32(p_sl, s_sl, n, k, bits)?;
                    all.append(&mut m);
                }
                return Ok((vec![e_cnt, n, k], all, consumed));
            }
        }
    }
    if let Some(prefix) = name.strip_suffix(".trellis") {
        if has_exl3(st, prefix) {
            let m = exl3_meta(st, prefix)?;
            let w = decode_exl3_matrix_f32(st, prefix)?;
            let consumed = vec![
                format!("{prefix}.trellis"),
                format!("{prefix}.suh"),
                format!("{prefix}.svh"),
                format!("{prefix}.mcg"),
                format!("{prefix}.mul1"),
            ];
            return Ok((vec![m.n_out, m.n_in], w, consumed));
        }
    }
    let (t, bytes) = st.tensor_bytes(name)?;
    if let Some(prefix) = name.strip_suffix(".weight") {
        if (t.dtype == "F8_E4M3" || t.dtype == "U8" || t.dtype == "U32") && t.shape.len() == 2 {
            let sns = format!("{prefix}.scales");
            let bns = format!("{prefix}.biases");
            if st.has_tensor(&sns) && !st.has_tensor(&bns) {
                let (sm, sb) = st.tensor_bytes(&sns)?;
                let k = sm.shape[1] * 32;
                let w_match = if t.dtype == "U32" { t.shape[1] * 4 == k } else { t.shape[1] == k };
                if sm.shape.len() == 2 && sm.shape[0] == t.shape[0] && w_match {
                    let w = decode_mxfp8_vec32_to_f32(bytes, sb, t.shape[0], k);
                    return Ok((vec![t.shape[0], k], w, vec![name.to_string(), sns]));
                }
            }
        }
        if t.dtype == "F8_E4M3" && t.shape.len() == 2 {
            let sn = format!("{prefix}.scale");
            let sni = format!("{prefix}.weight_scale_inv");
            if st.has_tensor(&sn) {
                let (_, sb) = st.tensor_bytes(&sn)?;
                let w = decode_fp8_ue8m0_to_f32(bytes, sb, t.shape[0], t.shape[1]);
                return Ok((t.shape.clone(), w, vec![name.to_string(), sn]));
            }
            if st.has_tensor(&sni) {
                let (_, sb) = st.tensor_bytes(&sni)?;
                let w = decode_fp8_ue8m0_to_f32(bytes, sb, t.shape[0], t.shape[1]);
                return Ok((t.shape.clone(), w, vec![name.to_string(), sni]));
            }
        }
        if t.dtype == "U8" && t.shape.len() == 2 {
            let sn = format!("{prefix}.weight_scale");
            let gn = format!("{prefix}.weight_scale_2");
            if st.has_tensor(&sn) {
                let (_, sb) = st.tensor_bytes(&sn)?;
                let gs = if st.has_tensor(&gn) {
                    let (_, gb) = st.tensor_bytes(&gn)?;
                    if gb.len() >= 4 {
                        f32::from_le_bytes([gb[0], gb[1], gb[2], gb[3]])
                    } else {
                        1.0f32
                    }
                } else {
                    1.0f32
                };
                let n_out = t.shape[0];
                let n_in = t.shape[1] * 2;
                let w = decode_nvfp4_to_f32(bytes, sb, gs, n_out, n_in);
                return Ok((vec![n_out, n_in], w, vec![name.to_string(), sn, gn]));
            }
        }
        if t.dtype == "U32" && t.shape.len() == 2 {
            let sn = format!("{prefix}.scales");
            let bn = format!("{prefix}.biases");
            if st.has_tensor(&sn) && st.has_tensor(&bn) {
                let (st_sc, sb) = st.tensor_bytes(&sn)?;
                let (_, bb) = st.tensor_bytes(&bn)?;
                let n_out = t.shape[0];
                let n_groups = st_sc.shape[1];
                let u32_cols = t.shape[1];
                if st_sc.dtype == "BF16" && (u32_cols * 32) == n_groups * 64 * 6 {
                    let n_in = n_groups * 64;
                    let w = decode_affine_g64_to_f32(bytes, sb, bb, n_out, n_in, 6);
                    return Ok((vec![n_out, n_in], w, vec![name.to_string(), sn, bn]));
                }
                if st_sc.dtype == "BF16" && (u32_cols * 32) == n_groups * 64 * 8 {
                    let n_in = n_groups * 64;
                    let w = decode_affine_g64_to_f32(bytes, sb, bb, n_out, n_in, 8);
                    return Ok((vec![n_out, n_in], w, vec![name.to_string(), sn, bn]));
                }
                let (bits, gs) = if (u32_cols * 8) == n_groups * 64 {
                    (4usize, 64usize)
                } else if (u32_cols * 4) == n_groups * 64 {
                    (8usize, 64usize)
                } else if (u32_cols * 8) == n_groups * 32 {
                    (4usize, 32usize)
                } else {
                    (8usize, (u32_cols * 4) / n_groups.max(1))
                };
                let n_in = n_groups * gs;
                let w = decode_mlx_to_f32(bytes, sb, bb, n_out, n_in, bits, gs);
                return Ok((vec![n_out, n_in], w, vec![name.to_string(), sn, bn]));
            }
        }
    }
    let w = dequant::decode_st_to_f32(&t.dtype, bytes);
    Ok((t.shape.clone(), w, vec![name.to_string()]))
}

struct LogicalTensor {
    name: String,
    shape: Vec<usize>,
    in_bytes: u64,
    data_f32: Vec<f32>,
}

fn load_source_tensors(
    input_path: &Path,
    overlay_path: Option<&Path>,
) -> Result<(Vec<LogicalTensor>, Option<BTreeMap<String, GgufVal>>, bool)> {
    if let Some(gguf_path) = is_gguf_path(input_path) {
        let g = GgufFile::open(&gguf_path)?;
        let mut kv = BTreeMap::new();
        for (k, v) in &g.kv {
            kv.insert(k.clone(), v.clone());
        }
        let mut names: Vec<String> = g.tensors.keys().cloned().collect();
        names.sort();
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            let ti = &g.tensors[&name];
            let raw = g.tensor_bytes(&name).ok_or_else(|| anyhow!("missing gguf tensor {name}"))?;
            let nd = ti.n_dims as usize;
            let mut shape = Vec::with_capacity(nd);
            for i in (0..nd).rev() {
                shape.push(ti.dims[i] as usize);
            }
            let total_elems: usize = shape.iter().product();
            let f32_buf = dequant::dequant_gguf_to_f32(ti.ggml_type, raw, total_elems);
            out.push(LogicalTensor {
                name,
                shape,
                in_bytes: raw.len() as u64,
                data_f32: f32_buf,
            });
        }
        return Ok((out, Some(kv), true));
    }

    let st = ShardedSafetensors::open(input_path)?;
    let overlay_st = if let Some(ov) = overlay_path {
        Some(ShardedSafetensors::open(ov)?)
    } else {
        None
    };
    let mut all_names: Vec<String> = st.tensor_names().into_iter().map(|s| s.to_string()).collect();
    let mut ov_set: HashSet<String> = HashSet::new();
    if let Some(ref ov) = overlay_st {
        for n in ov.tensor_names() {
            ov_set.insert(n.to_string());
            if !st.has_tensor(n) {
                all_names.push(n.to_string());
            }
        }
    }
    all_names.sort();

    let mut consumed: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for n in &all_names {
        if consumed.contains(n) {
            continue;
        }
        if n.ends_with(".suh")
            || n.ends_with(".svh")
            || n.ends_with(".mcg")
            || n.ends_with(".mul1")
            || n.ends_with(".weight_scale")
            || n.ends_with(".weight_scale_2")
            || n.ends_with(".scales")
            || n.ends_with(".biases")
            || n.ends_with(".jt_scale")
            || n.ends_with(".jt_su")
            || n.ends_with(".jt_cs")
            || n.ends_with(".jt_ocol")
            || n.ends_with(".jt_wout")
            || n.ends_with(".tq2_scales")
            || n.ends_with(".tq2_bits")
        {
            continue;
        }
        if let Some(p) = n.strip_suffix(".scale") {
            if st.has_tensor(&format!("{p}.weight")) || ov_set.contains(&format!("{p}.weight")) {
                continue;
            }
        }
        let src = if ov_set.contains(n) {
            overlay_st.as_ref().unwrap()
        } else {
            &st
        };
        let in_b = src.tensor_bytes(n).map(|(_, b)| b.len() as u64).unwrap_or(0);
        let (shape, data_f32, used) = decode_any_st_tensor_f32(src, n)?;
        for u in used {
            consumed.insert(u);
        }
        let logical_name = if let Some(p) = n.strip_suffix(".trellis") {
            format!("{p}.weight")
        } else if let Some(p) = n.strip_suffix(".jt_packed") {
            format!("{p}.weight")
        } else if let Some(p) = n.strip_suffix(".tq2_packed") {
            format!("{p}.weight")
        } else {
            n.clone()
        };
        out.push(LogicalTensor {
            name: logical_name,
            shape,
            in_bytes: in_b,
            data_f32,
        });
    }
    Ok((out, None, false))
}

fn cosine_f32(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut err2 = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let d = xf - yf;
        err2 += d * d;
    }
    let cos = dot / ((na * nb).sqrt().max(1e-12));
    let snr = 10.0 * (na / err2.max(1e-18)).log10();
    (cos, snr)
}

fn copy_aux_non_weight_files(in_dir: &Path, out_dir: &Path, extra_quant_cfg: Option<(&str, JsonVal)>) -> Result<()> {
    if !in_dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(in_dir)? {
        let p = entry?.path();
        if !p.is_file() {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.ends_with(".safetensors")
            || fname.ends_with(".gguf")
            || fname == "model.safetensors.index.json"
        {
            continue;
        }
        let dst = out_dir.join(fname);
        if fname == "config.json" {
            if let (Ok(text), Some((key, qval))) = (fs::read_to_string(&p), extra_quant_cfg.as_ref()) {
                if let Ok(mut v) = serde_json::from_str::<JsonVal>(&text) {
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert(key.to_string(), qval.clone());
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

pub fn convert_model(
    input_path: &Path,
    output_path: &Path,
    cfg: &WeightDojoConfig,
) -> Result<WeightDojoStats> {
    if cfg.format == WeightFormat::Exl3 && is_gguf_path(input_path).is_none() {
        return crate::weights::weightdojo::quantize_model_exl3(input_path, output_path, cfg);
    }

    let t0 = Instant::now();
    let (tensors, src_kv, src_is_gguf) = load_source_tensors(input_path, cfg.overlay_path.as_deref())?;
    let mut max_layer = 0usize;
    for t in &tensors {
        if let Some(l) = parse_layer_idx_pub(&t.name) {
            if l + 1 > max_layer {
                max_layer = l + 1;
            }
        }
    }

    if cfg.format.is_gguf() {
        let mut kv = if let Some(k) = src_kv {
            k
        } else {
            build_gguf_kv_from_hf(input_path, cfg.format)
        };
        kv.insert("general.quantization_version".to_string(), GgufVal::U32(2));
        kv.insert("general.file_type".to_string(), GgufVal::U32(cfg.format.gguf_file_type()));
        kv.insert("general.alignment".to_string(), GgufVal::U32(32));

        let mut gguf_tensors = Vec::with_capacity(tensors.len());
        let mut total_in = 0u64;
        let mut q_cnt = 0usize;
        let mut c_cnt = 0usize;
        let mut elems_q = 0u64;
        let mut bits_q = 0.0f64;
        let mut cos_sum = 0.0f64;
        let mut cos_min = 1.0f64;

        for t in &tensors {
            total_in += t.in_bytes;
            let out_name = if src_is_gguf || cfg.keep_names {
                t.name.clone()
            } else {
                hf_name_to_gguf(&t.name)
            };
            let gtype = choose_ggml_type_for_tensor(&out_name, &t.shape, cfg, max_layer);
            let qbytes = quantize_slice_ggml(&t.data_f32, gtype, cfg.threads)?;
            let ggml_dims: Vec<u64> = t.shape.iter().rev().map(|&d| d as u64).collect();
            if gtype != 0 && gtype != 1 && gtype != 30 {
                let dq = dequant::dequant_gguf_to_f32(gtype, &qbytes, t.data_f32.len());
                let (cos, _) = cosine_f32(&t.data_f32, &dq);
                cos_sum += cos;
                if cos < cos_min {
                    cos_min = cos;
                }
                elems_q += t.data_f32.len() as u64;
                bits_q += (qbytes.len() as f64) * 8.0;
                q_cnt += 1;
            } else {
                c_cnt += 1;
            }
            gguf_tensors.push(GgufTensorOut {
                name: out_name,
                dims: ggml_dims,
                ggml_type: gtype,
                data: qbytes,
            });
        }

        let out_file = if output_path.extension().and_then(|s| s.to_str()).map(|e| e.eq_ignore_ascii_case("gguf")).unwrap_or(false) {
            output_path.to_path_buf()
        } else {
            fs::create_dir_all(output_path)?;
            output_path.join(format!("model-{}.gguf", cfg.format.name()))
        };
        let total_out = write_gguf_file(&out_file, &kv, &gguf_tensors)?;
        return Ok(WeightDojoStats {
            tensors_quantized: q_cnt,
            tensors_copied: c_cnt,
            total_input_bytes: total_in,
            total_output_bytes: total_out,
            avg_bpw: if elems_q > 0 { bits_q / elems_q as f64 } else { cfg.format.avg_bpw_est() },
            mean_cosine: if q_cnt > 0 { cos_sum / q_cnt as f64 } else { 1.0 },
            min_cosine: if q_cnt > 0 { cos_min } else { 1.0 },
            elapsed_secs: t0.elapsed().as_secs_f64(),
        });
    }

    let mut writer = ShardedWriterPub::new(output_path, cfg.max_shard_bytes)?;
    let mut total_in = 0u64;
    let mut q_cnt = 0usize;
    let mut c_cnt = 0usize;
    let mut elems_q = 0u64;
    let mut bits_q = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut cos_min = 1.0f64;

    for t in &tensors {
        total_in += t.in_bytes;
        let out_name = if !src_is_gguf || cfg.keep_names {
            t.name.clone()
        } else {
            gguf_name_to_hf(&t.name)
        };
        let is_2d = t.shape.len() == 2;
        let quantizable = is_2d && is_quantizable_name_pub(&out_name) && out_name.ends_with(".weight");

        match cfg.format {
            WeightFormat::Exl3 => {
                if quantizable && (t.shape[0] % 128) == 0 && (t.shape[1] % 128) == 0 {
                    let prefix = out_name.strip_suffix(".weight").unwrap();
                    let bpw = choose_tensor_bpw(&out_name, cfg, max_layer);
                    let enc = quantize_matrix_exl3(
                        &t.data_f32,
                        t.shape[0],
                        t.shape[1],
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
                    elems_q += (t.shape[0] * t.shape[1]) as u64;
                    bits_q += (t.shape[0] * t.shape[1]) as f64 * (enc.halves as f64 * 0.5);
                    q_cnt += 1;
                    emit_exl3_tensors_pub(&mut writer, prefix, enc)?;
                } else {
                    let b = quantize_slice_ggml(&t.data_f32, 30, cfg.threads)?;
                    writer.push(out_name, "BF16".to_string(), t.shape.clone(), b)?;
                    c_cnt += 1;
                }
            }
            WeightFormat::Fp8Ue8m0 => {
                if quantizable && (t.shape[0] % 32) == 0 && (t.shape[1] % 32) == 0 {
                    let prefix = out_name.strip_suffix(".weight").unwrap();
                    let (wq, sc) = quantize_matrix_fp8_ue8m0(&t.data_f32, t.shape[0], t.shape[1])?;
                    let dq = decode_fp8_ue8m0_to_f32(&wq, &sc, t.shape[0], t.shape[1]);
                    let (cos, _) = cosine_f32(&t.data_f32, &dq);
                    cos_sum += cos;
                    if cos < cos_min {
                        cos_min = cos;
                    }
                    elems_q += t.data_f32.len() as u64;
                    bits_q += ((wq.len() + sc.len()) as f64) * 8.0;
                    q_cnt += 1;
                    writer.push(out_name.clone(), "F8_E4M3".to_string(), t.shape.clone(), wq)?;
                    writer.push(
                        format!("{prefix}.scale"),
                        "U8".to_string(),
                        vec![t.shape[0] / 32, t.shape[1] / 32],
                        sc,
                    )?;
                } else {
                    let b = quantize_slice_ggml(&t.data_f32, 30, cfg.threads)?;
                    writer.push(out_name, "BF16".to_string(), t.shape.clone(), b)?;
                    c_cnt += 1;
                }
            }
            WeightFormat::Nvfp4 => {
                if quantizable && (t.shape[1] % 16) == 0 {
                    let prefix = out_name.strip_suffix(".weight").unwrap();
                    let (wq, sc, gs) = quantize_matrix_nvfp4(&t.data_f32, t.shape[0], t.shape[1])?;
                    let dq = decode_nvfp4_to_f32(&wq, &sc, gs, t.shape[0], t.shape[1]);
                    let (cos, _) = cosine_f32(&t.data_f32, &dq);
                    cos_sum += cos;
                    if cos < cos_min {
                        cos_min = cos;
                    }
                    elems_q += t.data_f32.len() as u64;
                    bits_q += ((wq.len() + sc.len() + 4) as f64) * 8.0;
                    q_cnt += 1;
                    writer.push(out_name.clone(), "U8".to_string(), vec![t.shape[0], t.shape[1] / 2], wq)?;
                    writer.push(
                        format!("{prefix}.weight_scale"),
                        "F8_E4M3".to_string(),
                        vec![t.shape[0], t.shape[1] / 16],
                        sc,
                    )?;
                    writer.push(
                        format!("{prefix}.weight_scale_2"),
                        "F32".to_string(),
                        vec![1],
                        gs.to_le_bytes().to_vec(),
                    )?;
                } else {
                    let b = quantize_slice_ggml(&t.data_f32, 30, cfg.threads)?;
                    writer.push(out_name, "BF16".to_string(), t.shape.clone(), b)?;
                    c_cnt += 1;
                }
            }
            WeightFormat::Mlx4 | WeightFormat::Mlx8 => {
                let bits = if cfg.format == WeightFormat::Mlx4 { 4 } else { 8 };
                if quantizable && (t.shape[1] % 64) == 0 {
                    let prefix = out_name.strip_suffix(".weight").unwrap();
                    let (wq, sc, bi) = quantize_matrix_mlx(&t.data_f32, t.shape[0], t.shape[1], bits)?;
                    let dq = decode_mlx_to_f32(&wq, &sc, &bi, t.shape[0], t.shape[1], bits, 64);
                    let (cos, _) = cosine_f32(&t.data_f32, &dq);
                    cos_sum += cos;
                    if cos < cos_min {
                        cos_min = cos;
                    }
                    elems_q += t.data_f32.len() as u64;
                    bits_q += ((wq.len() + sc.len() + bi.len()) as f64) * 8.0;
                    q_cnt += 1;
                    let per_u32 = 32 / bits;
                    writer.push(out_name.clone(), "U32".to_string(), vec![t.shape[0], t.shape[1] / per_u32], wq)?;
                    writer.push(format!("{prefix}.scales"), "F16".to_string(), vec![t.shape[0], t.shape[1] / 64], sc)?;
                    writer.push(format!("{prefix}.biases"), "F16".to_string(), vec![t.shape[0], t.shape[1] / 64], bi)?;
                } else {
                    let b = quantize_slice_ggml(&t.data_f32, 1, cfg.threads)?;
                    writer.push(out_name, "F16".to_string(), t.shape.clone(), b)?;
                    c_cnt += 1;
                }
            }
            WeightFormat::Janght30 | WeightFormat::Janght14 | WeightFormat::Jangt | WeightFormat::Jangh => {
                let is_3d = t.shape.len() == 3;
                let can_q = (is_2d || is_3d) && out_name.ends_with(".weight") && (
                    is_quantizable_name_pub(&out_name)
                        || out_name == "embed.weight"
                        || out_name.contains("embed_tokens")
                        || out_name == "head.weight"
                        || out_name.ends_with("lm_head.weight")
                );
                if can_q {
                    let prefix = out_name.strip_suffix(".weight").unwrap();
                    let layer_idx = parse_layer_idx_pub(&out_name);
                    let plan = match cfg.format {
                        WeightFormat::Janght30 => plan_janght_tensor(&out_name, layer_idx, false, cfg.default_bits),
                        WeightFormat::Janght14 => plan_janght_tensor(&out_name, layer_idx, true, cfg.default_bits),
                        WeightFormat::Jangt => {
                            let b2 = ((cfg.default_bits * 2.0).round() as u32).clamp(2, 6);
                            JanghtProjPlan::Jangt(b2)
                        }
                        WeightFormat::Jangh => {
                            let b = (cfg.default_bits.round() as u32).clamp(2, 4);
                            JanghtProjPlan::Jangh(b)
                        }
                        _ => unreachable!(),
                    };
                    let (n_rows, k_cols) = if is_2d {
                        (t.shape[0], t.shape[1])
                    } else {
                        (t.shape[0] * t.shape[1], t.shape[2])
                    };
                    match plan {
                        JanghtProjPlan::Jangt(b2) if (k_cols % 128) == 0 && is_2d => {
                            let seed = prefix.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                                (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
                            });
                            let n_out = if k_cols >= 256 { 4 } else { 0 };
                            let enc = quantize_matrix_jangt(
                                &t.data_f32,
                                n_rows,
                                k_cols,
                                b2,
                                n_out,
                                cfg.beam_width.min(64),
                                seed,
                                cfg.threads,
                            )?;
                            cos_sum += enc.cosine;
                            if enc.cosine < cos_min {
                                cos_min = enc.cosine;
                            }
                            elems_q += (n_rows * k_cols) as u64;
                            let bytes_tot = enc.jt_packed.len()
                                + enc.jt_scale.len()
                                + enc.jt_su.len()
                                + enc.jt_ocol.len()
                                + enc.jt_wout.len();
                            bits_q += (bytes_tot as f64) * 8.0;
                            q_cnt += 1;
                            writer.push(format!("{prefix}.jt_packed"), "U32".to_string(), vec![n_rows, enc.words], enc.jt_packed)?;
                            writer.push(format!("{prefix}.jt_scale"), "F32".to_string(), vec![n_rows], enc.jt_scale)?;
                            writer.push(format!("{prefix}.jt_su"), "F32".to_string(), vec![k_cols], enc.jt_su)?;
                            if enc.n_out > 0 {
                                writer.push(format!("{prefix}.jt_ocol"), "I32".to_string(), vec![enc.n_out], enc.jt_ocol)?;
                                writer.push(format!("{prefix}.jt_wout"), "F16".to_string(), vec![n_rows, enc.n_out], enc.jt_wout)?;
                            }
                        }
                        JanghtProjPlan::Jangh(bits) if (k_cols % 32) == 0 && is_2d => {
                            let enc = quantize_matrix_jangh(&t.data_f32, n_rows, k_cols, bits, cfg.threads)?;
                            cos_sum += enc.cosine;
                            if enc.cosine < cos_min {
                                cos_min = enc.cosine;
                            }
                            elems_q += (n_rows * k_cols) as u64;
                            bits_q += ((enc.tq2_packed.len() + enc.tq2_scales.len()) as f64) * 8.0;
                            q_cnt += 1;
                            writer.push(format!("{prefix}.tq2_packed"), "U32".to_string(), vec![n_rows, enc.words], enc.tq2_packed)?;
                            writer.push(format!("{prefix}.tq2_scales"), "F16".to_string(), vec![n_rows], enc.tq2_scales)?;
                            writer.push(format!("{prefix}.tq2_bits"), "U32".to_string(), vec![1], bits.to_le_bytes().to_vec())?;
                        }
                        JanghtProjPlan::Affine(bits) if (k_cols % 64) == 0 && is_2d => {
                            let (wq, sc, bi) = quantize_matrix_affine_g64(&t.data_f32, n_rows, k_cols, bits)?;
                            let dq = decode_affine_g64_to_f32(&wq, &sc, &bi, n_rows, k_cols, bits);
                            let (cos, _) = cosine_f32(&t.data_f32, &dq);
                            cos_sum += cos;
                            if cos < cos_min {
                                cos_min = cos;
                            }
                            elems_q += (n_rows * k_cols) as u64;
                            bits_q += ((wq.len() + sc.len() + bi.len()) as f64) * 8.0;
                            q_cnt += 1;
                            let row_words = (k_cols * (bits as usize)) / 32;
                            writer.push(out_name.clone(), "U32".to_string(), vec![n_rows, row_words], wq)?;
                            writer.push(format!("{prefix}.scales"), "BF16".to_string(), vec![n_rows, k_cols / 64], sc)?;
                            writer.push(format!("{prefix}.biases"), "BF16".to_string(), vec![n_rows, k_cols / 64], bi)?;
                        }
                        JanghtProjPlan::MxFp8 if (k_cols % 32) == 0 && is_2d => {
                            let (wq, sc) = quantize_matrix_mxfp8_vec32(&t.data_f32, n_rows, k_cols)?;
                            let dq = decode_mxfp8_vec32_to_f32(&wq, &sc, n_rows, k_cols);
                            let (cos, _) = cosine_f32(&t.data_f32, &dq);
                            cos_sum += cos;
                            if cos < cos_min {
                                cos_min = cos;
                            }
                            elems_q += (n_rows * k_cols) as u64;
                            bits_q += ((wq.len() + sc.len()) as f64) * 8.0;
                            q_cnt += 1;
                            writer.push(out_name.clone(), "F8_E4M3".to_string(), vec![n_rows, k_cols], wq)?;
                            writer.push(format!("{prefix}.scales"), "U8".to_string(), vec![n_rows, k_cols / 32], sc)?;
                        }
                        _ => {
                            let b = quantize_slice_ggml(&t.data_f32, 30, cfg.threads)?;
                            writer.push(out_name, "BF16".to_string(), t.shape.clone(), b)?;
                            c_cnt += 1;
                        }
                    }
                } else {
                    let b = quantize_slice_ggml(&t.data_f32, 30, cfg.threads)?;
                    writer.push(out_name, "BF16".to_string(), t.shape.clone(), b)?;
                    c_cnt += 1;
                }
            }
            WeightFormat::StBf16 | WeightFormat::StF16 => {
                let (gt, dt) = if cfg.format == WeightFormat::StBf16 {
                    (30u32, "BF16")
                } else {
                    (1u32, "F16")
                };
                let b = quantize_slice_ggml(&t.data_f32, gt, cfg.threads)?;
                writer.push(out_name, dt.to_string(), t.shape.clone(), b)?;
                c_cnt += 1;
            }
            _ => unreachable!(),
        }
    }

    let total_out = writer.finish()?;
    let extra_cfg = match cfg.format {
        WeightFormat::Exl3 => Some((
            "quantization_config",
            json!({
                "quant_method": "exl3",
                "version": "rad-weightdojo-1",
                "codebook": codebook_name(cfg.codebook),
                "bits": cfg.default_bits
            }),
        )),
        WeightFormat::Fp8Ue8m0 => Some((
            "quantization_config",
            json!({
                "quant_method": "fp8",
                "fmt": "e4m3",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0"
            }),
        )),
        WeightFormat::Nvfp4 => Some((
            "quantization_config",
            json!({
                "quant_method": "nvfp4",
                "group_size": 16
            }),
        )),
        WeightFormat::Mlx4 => Some(("quantization", json!({ "group_size": 64, "bits": 4 }))),
        WeightFormat::Mlx8 => Some(("quantization", json!({ "group_size": 64, "bits": 8 }))),
        WeightFormat::Janght30 => Some((
            "quantization_config",
            json!({
                "quant_method": "janght",
                "format": "jangtq2",
                "format_version": 2,
                "format_name": "JANGHT",
                "profile": "janght3.0",
                "bpw": 2.965
            }),
        )),
        WeightFormat::Janght14 => Some((
            "quantization_config",
            json!({
                "quant_method": "janght",
                "format": "jangtq2",
                "format_version": 2,
                "format_name": "JANGHT",
                "profile": "janght1.4",
                "bpw": 1.430
            }),
        )),
        WeightFormat::Jangt => Some((
            "quantization_config",
            json!({
                "quant_method": "jangt",
                "format": "jangtq2",
                "format_version": 2,
                "bits": cfg.default_bits
            }),
        )),
        WeightFormat::Jangh => Some((
            "quantization_config",
            json!({
                "quant_method": "jangh",
                "format": "jangtq2",
                "format_version": 2,
                "bits": cfg.default_bits
            }),
        )),
        _ => None,
    };
    copy_aux_non_weight_files(input_path, output_path, extra_cfg)?;
    if matches!(
        cfg.format,
        WeightFormat::Janght30 | WeightFormat::Janght14 | WeightFormat::Jangt | WeightFormat::Jangh
    ) {
        let jang_cfg = json!({
            "format": "jangtq2",
            "format_version": 2,
            "format_name": "JANGHT",
            "profile": cfg.format.name(),
            "bpw": if elems_q > 0 { bits_q / elems_q as f64 } else { cfg.format.avg_bpw_est() },
            "generator": "rad-weightdojo"
        });
        fs::write(output_path.join("jang_config.json"), serde_json::to_vec_pretty(&jang_cfg)?)?;
    }

    Ok(WeightDojoStats {
        tensors_quantized: q_cnt,
        tensors_copied: c_cnt,
        total_input_bytes: total_in,
        total_output_bytes: total_out,
        avg_bpw: if elems_q > 0 { bits_q / elems_q as f64 } else { cfg.format.avg_bpw_est() },
        mean_cosine: if q_cnt > 0 { cos_sum / q_cnt as f64 } else { 1.0 },
        min_cosine: if q_cnt > 0 { cos_min } else { 1.0 },
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

pub struct UniversalInspectReport {
    pub container: String,
    pub architecture: String,
    pub total_tensors: usize,
    pub total_bytes: u64,
    pub dtype_hist: BTreeMap<String, usize>,
    pub categories: BTreeMap<String, (usize, u64)>,
    pub exl3_matrices: usize,
    pub codebooks: BTreeMap<String, usize>,
    pub bpw_hist: BTreeMap<String, usize>,
}

pub fn inspect_any(path: &Path) -> Result<UniversalInspectReport> {
    if let Some(gp) = is_gguf_path(path) {
        let g = GgufFile::open(&gp)?;
        let arch = g.kv_str("general.architecture").unwrap_or("unknown").to_string();
        let mut dtype_hist: BTreeMap<String, usize> = BTreeMap::new();
        let mut categories: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        let mut total_bytes = 0u64;
        for (name, ti) in &g.tensors {
            total_bytes += ti.size;
            *dtype_hist.entry(ggml_type_name(ti.ggml_type).to_string()).or_insert(0) += 1;
            let cat = if name.contains("_exps.") || name.contains(".experts.") {
                "moe_routed"
            } else if name.contains("_shexp.") || name.contains("shared_experts") {
                "moe_shared"
            } else if name == "output.weight" || name.contains("lm_head") {
                "lm_head"
            } else if name == "token_embd.weight" || name.contains("embed") {
                "embed"
            } else {
                "dense_attn_norm"
            };
            let e = categories.entry(cat.to_string()).or_insert((0, 0));
            e.0 += 1;
            e.1 += ti.size;
        }
        return Ok(UniversalInspectReport {
            container: format!("GGUF v{} ({} shard(s))", g.version, g.shard_count()),
            architecture: arch,
            total_tensors: g.tensors.len(),
            total_bytes,
            dtype_hist,
            categories,
            exl3_matrices: 0,
            codebooks: BTreeMap::new(),
            bpw_hist: BTreeMap::new(),
        });
    }

    let st = ShardedSafetensors::open(path)?;
    let names: Vec<String> = st.tensor_names().into_iter().map(|s| s.to_string()).collect();
    let mut dtype_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut categories: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let mut codebooks: BTreeMap<String, usize> = BTreeMap::new();
    let mut bpw_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_bytes = 0u64;
    let mut exl3_matrices = 0usize;
    for n in &names {
        let (t, b) = st.tensor_bytes(n)?;
        let sz = b.len() as u64;
        total_bytes += sz;
        *dtype_hist.entry(t.dtype.clone()).or_insert(0) += 1;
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
        } else if let Some(p) = n.strip_suffix(".jt_packed") {
            exl3_matrices += 1;
            *codebooks.entry("jangt".to_string()).or_insert(0) += 1;
            if let Ok((su_t, _)) = st.tensor_bytes(&format!("{p}.jt_su")) {
                let k = su_t.shape[0];
                let words = *t.shape.last().unwrap_or(&0);
                if let Some(b2) = jangt_infer_bits_x2(k, words) {
                    *bpw_hist.entry(format!("jt{:.1}", b2 as f32 * 0.5)).or_insert(0) += 1;
                }
            }
        } else if n.ends_with(".tq2_packed") {
            exl3_matrices += 1;
            *codebooks.entry("jangh".to_string()).or_insert(0) += 1;
            *bpw_hist.entry("jangh".to_string()).or_insert(0) += 1;
        }
    }
    let arch = fs::read_to_string(st.dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<JsonVal>(&s).ok())
        .and_then(|v| v.get("model_type").and_then(|x| x.as_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| "safetensors".to_string());
    Ok(UniversalInspectReport {
        container: "Safetensors".to_string(),
        architecture: arch,
        total_tensors: names.len(),
        total_bytes,
        dtype_hist,
        categories,
        exl3_matrices,
        codebooks,
        bpw_hist,
    })
}

pub fn verify_any_against_ref(
    ref_path: &Path,
    quant_path: &Path,
    max_tensors: usize,
) -> Result<crate::weights::weightdojo::VerifyReport> {
    let (ref_tensors, _, _) = load_source_tensors(ref_path, None)?;
    let (q_tensors, _, _) = load_source_tensors(quant_path, None)?;
    let mut ref_map: HashMap<String, &LogicalTensor> = HashMap::with_capacity(ref_tensors.len() * 2);
    for t in &ref_tensors {
        ref_map.insert(t.name.clone(), t);
        ref_map.insert(hf_name_to_gguf(&t.name), t);
        ref_map.insert(gguf_name_to_hf(&t.name), t);
    }

    let mut checked = 0usize;
    let mut cos_sum = 0.0f64;
    let mut min_cos = 1.0f64;
    let mut min_name = String::new();
    let mut snr_sum = 0.0f64;

    for qt in &q_tensors {
        if qt.shape.len() < 2 {
            continue;
        }
        if max_tensors > 0 && checked >= max_tensors {
            break;
        }
        let Some(rt) = ref_map
            .get(&qt.name)
            .or_else(|| ref_map.get(&hf_name_to_gguf(&qt.name)))
            .or_else(|| ref_map.get(&gguf_name_to_hf(&qt.name)))
        else {
            continue;
        };
        if rt.data_f32.len() != qt.data_f32.len() {
            continue;
        }
        let (cos, snr) = cosine_f32(&rt.data_f32, &qt.data_f32);
        cos_sum += cos;
        snr_sum += snr;
        if cos < min_cos {
            min_cos = cos;
            min_name = qt.name.clone();
        }
        checked += 1;
    }

    Ok(crate::weights::weightdojo::VerifyReport {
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

    fn synth_matrix(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(n * k);
        let mut x = seed;
        for i in 0..(n * k) {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
            let v = ((u - 0.5) * 2.0) as f32 * (0.04 + 0.01 * ((i / k) % 5) as f32);
            out.push(v);
        }
        out
    }

    #[test]
    fn weightdojo_all_formats_roundtrip_and_cross_container() {
        let tmp = std::env::temp_dir().join(format!("rad_weightdojo_allfmt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let in_dir = tmp.join("in_hf");
        fs::create_dir_all(&in_dir).unwrap();
        let n = 128usize;
        let k = 256usize;
        let w = synth_matrix(n, k, 4242);
        let mut w_bf16 = Vec::with_capacity(w.len() * 2);
        for &v in &w {
            w_bf16.extend_from_slice(&dequant::f32_to_bf16(v).to_le_bytes());
        }
        let norm_f32: Vec<u8> = (0..k).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let mut sw = ShardedWriterPub::new(&in_dir, 64 * 1024 * 1024).unwrap();
        sw.push("model.layers.0.mlp.gate_proj.weight".to_string(), "BF16".to_string(), vec![n, k], w_bf16).unwrap();
        sw.push("model.layers.0.input_layernorm.weight".to_string(), "F32".to_string(), vec![k], norm_f32).unwrap();
        sw.finish().unwrap();
        fs::write(
            in_dir.join("config.json"),
            r#"{"model_type":"qwen3","num_hidden_layers":1,"hidden_size":256,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2}"#,
        )
        .unwrap();

        let cases = [
            (WeightFormat::GgufQ8_0, 0.9995),
            (WeightFormat::GgufQ6K, 0.9980),
            (WeightFormat::GgufQ5K, 0.9950),
            (WeightFormat::GgufQ4K, 0.9900),
            (WeightFormat::GgufQ4KM, 0.9900),
            (WeightFormat::GgufQ4_0, 0.9850),
            (WeightFormat::GgufIq4Nl, 0.9850),
            (WeightFormat::GgufQ2K, 0.9400),
            (WeightFormat::GgufF16, 0.9999),
            (WeightFormat::GgufBf16, 0.9999),
            (WeightFormat::Fp8Ue8m0, 0.9950),
            (WeightFormat::Nvfp4, 0.9750),
            (WeightFormat::Mlx4, 0.9900),
            (WeightFormat::Mlx8, 0.9995),
            (WeightFormat::StBf16, 0.9999),
            (WeightFormat::StF16, 0.9999),
            (WeightFormat::Janght30, 0.9400),
            (WeightFormat::Janght14, 0.8400),
            (WeightFormat::Jangt, 0.9400),
            (WeightFormat::Jangh, 0.9900),
        ];

        for (fmt, min_cos) in cases {
            let out_p = if fmt.is_gguf() {
                tmp.join(format!("out_{}.gguf", fmt.name()))
            } else {
                tmp.join(format!("out_{}", fmt.name()))
            };
            let cfg = WeightDojoConfig {
                format: fmt,
                default_bits: match fmt {
                    WeightFormat::Jangt => 2.5,
                    WeightFormat::Jangh => 4.0,
                    _ => 4.0,
                },
                beam_width: 16,
                threads: 2,
                ..Default::default()
            };
            let st = convert_model(&in_dir, &out_p, &cfg).unwrap();
            assert!(st.total_output_bytes > 0);
            let irep = inspect_any(&out_p).unwrap();
            assert!(irep.total_tensors >= 2);
            let vrep = verify_any_against_ref(&in_dir, &out_p, 0).unwrap();
            assert_eq!(vrep.matrices_checked, 1, "fmt={:?}", fmt);
            assert!(
                vrep.mean_cosine >= min_cos,
                "fmt={:?} cos={:.6} < {min_cos}",
                fmt,
                vrep.mean_cosine
            );
        }

        let gguf_q8 = tmp.join("out_q8_0.gguf");
        let gguf_q4k = tmp.join("requant_q4_k.gguf");
        let cfg_rq = WeightDojoConfig {
            format: WeightFormat::GgufQ4K,
            threads: 2,
            ..Default::default()
        };
        let _ = convert_model(&gguf_q8, &gguf_q4k, &cfg_rq).unwrap();
        let vr_rq = verify_any_against_ref(&in_dir, &gguf_q4k, 0).unwrap();
        assert!(vr_rq.mean_cosine >= 0.990, "gguf->gguf cos={}", vr_rq.mean_cosine);

        let exl3_from_gguf = tmp.join("exl3_from_gguf");
        let cfg_ge = WeightDojoConfig {
            format: WeightFormat::Exl3,
            default_bits: 4.0,
            beam_width: 16,
            threads: 2,
            ..Default::default()
        };
        let _ = convert_model(&gguf_q8, &exl3_from_gguf, &cfg_ge).unwrap();
        let vr_ge = verify_any_against_ref(&in_dir, &exl3_from_gguf, 0).unwrap();
        assert!(vr_ge.mean_cosine >= 0.985, "gguf->exl3 cos={}", vr_ge.mean_cosine);

        let _ = fs::remove_dir_all(&tmp);
    }
}
