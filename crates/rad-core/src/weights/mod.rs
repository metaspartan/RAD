pub mod dequant;
pub mod gpu_linear;
pub mod iq_grids;

use anyhow::{anyhow, Result};
use rad_gguf::GgufFile;
use rad_hip::{DevBuf, HipFail};
use std::path::{Path, PathBuf};
use crate::safetensors::ShardedSafetensors;
pub use gpu_linear::{GpuLinear, LinearFormat};

pub enum WeightSource {
    Gguf(GgufFile, PathBuf),
    Safetensors {
        st: ShardedSafetensors,
        config: serde_json::Value,
        mlx_bits: usize,
        mlx_group_size: usize,
    },
}

impl WeightSource {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_filtered(path, None)
    }

    pub fn open_filtered(path: &Path, key_substr: Option<&str>) -> Result<Self> {
        if path.is_file() {
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext.eq_ignore_ascii_case("gguf") {
                let g = GgufFile::open(path)?;
                return Ok(Self::Gguf(g, path.to_path_buf()));
            }
        } else if path.is_dir() {
            let mut has_st = false;
            let mut ggufs: Vec<PathBuf> = Vec::new();
            if let Ok(rd) = std::fs::read_dir(path) {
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
                let g = GgufFile::open(&ggufs[0])?;
                return Ok(Self::Gguf(g, ggufs[0].clone()));
            }
        }
        let st = ShardedSafetensors::open_filtered(path, key_substr)?;
        let cfg_path = st.dir.join("config.json");
        let config = if cfg_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&cfg_path)?).unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::Value::Null
        };
        let q_obj = config
            .get("quantization")
            .or_else(|| config.get("quantization_config"));
        let mlx_bits = q_obj
            .and_then(|q| q.get("bits"))
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;
        let mlx_group_size = q_obj
            .and_then(|q| q.get("group_size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        Ok(Self::Safetensors { st, config, mlx_bits, mlx_group_size })
    }

    pub fn is_gguf(&self) -> bool {
        matches!(self, Self::Gguf(_, _))
    }

    pub fn base_dir(&self) -> &Path {
        match self {
            Self::Gguf(_, p) => p.parent().unwrap_or(Path::new(".")),
            Self::Safetensors { st, .. } => &st.dir,
        }
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        match self {
            Self::Gguf(g, _) => g.has_tensor(name),
            Self::Safetensors { st, .. } => st.has_tensor(name),
        }
    }

    pub fn first_existing<'a>(&self, candidates: &[&'a str]) -> Option<&'a str> {
        candidates.iter().copied().find(|n| self.has_tensor(n))
    }

    pub fn mlx_quant_for(&self, weight_name: &str) -> (usize, usize) {
        match self {
            Self::Safetensors { config, mlx_bits, mlx_group_size, .. } => {
                let prefix = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
                let q_obj = config
                    .get("quantization")
                    .or_else(|| config.get("quantization_config"));
                if let Some(sub) = q_obj.and_then(|q| q.get(prefix)).and_then(|v| v.as_object()) {
                    let b = sub.get("bits").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(*mlx_bits);
                    let g = sub.get("group_size").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(*mlx_group_size);
                    return (b.max(1), g.max(1));
                }
                ((*mlx_bits).max(1), (*mlx_group_size).max(1))
            }
            Self::Gguf(_, _) => (4, 64),
        }
    }

    pub fn tensor_shape(&self, name: &str) -> Result<Vec<usize>> {
        match self {
            Self::Gguf(g, _) => {
                let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing gguf tensor {name}"))?;
                let mut dims = Vec::with_capacity(t.n_dims as usize);
                for d in (0..t.n_dims as usize).rev() {
                    dims.push(t.dims[d] as usize);
                }
                Ok(dims)
            }
            Self::Safetensors { st, .. } => {
                let (t, _) = st.tensor_bytes(name)?;
                let mut shape = t.shape.clone();
                if t.dtype == "U32" && shape.len() >= 2 {
                    let prefix = name.strip_suffix(".weight").unwrap_or(name);
                    if st.has_tensor(&format!("{prefix}.scales")) {
                        let (bits, _) = self.mlx_quant_for(name);
                        let last = shape.len() - 1;
                        shape[last] = (shape[last] * 32) / bits.max(1);
                    }
                }
                Ok(shape)
            }
        }
    }

    pub fn load_f32(&self, name: &str) -> Result<Vec<f32>> {
        match self {
            Self::Gguf(g, _) => {
                let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing gguf tensor {name}"))?;
                let bytes = g.tensor_bytes(name).ok_or_else(|| anyhow!("missing gguf bytes {name}"))?;
                let n_elems: usize = t.dims[..t.n_dims as usize].iter().map(|&x| x as usize).product();
                Ok(dequant::dequant_gguf_to_f32(t.ggml_type, bytes, n_elems))
            }
            Self::Safetensors { st, .. } => {
                let (t, bytes) = st.tensor_bytes(name)?;
                let prefix = name.strip_suffix(".weight").unwrap_or(name);
                let scales_key = format!("{prefix}.scales");
                let biases_key = format!("{prefix}.biases");
                if t.dtype == "U32" && t.shape.len() == 2 && st.has_tensor(&scales_key) && st.has_tensor(&biases_key) {
                    let (st_sc, sc_b) = st.tensor_bytes(&scales_key)?;
                    let (st_bi, bi_b) = st.tensor_bytes(&biases_key)?;
                    let scales = dequant::decode_st_to_f32(&st_sc.dtype, sc_b);
                    let biases = dequant::decode_st_to_f32(&st_bi.dtype, bi_b);
                    let (bits, def_gs) = self.mlx_quant_for(name);
                    let rows = t.shape[0];
                    let cols = (t.shape[1] * 32) / bits.max(1);
                    let s_cols = st_sc.shape.last().copied().unwrap_or(0);
                    let gs = if s_cols > 0 { cols / s_cols } else { def_gs };
                    return Ok(dequant::dequant_mlx_affine_to_f32(bytes, &scales, &biases, rows, cols, bits, gs));
                }
                Ok(dequant::decode_st_to_f32(&t.dtype, bytes))
            }
        }
    }

    pub fn load_i64(&self, name: &str) -> Result<Vec<i64>> {
        match self {
            Self::Safetensors { st, .. } => {
                let (t, bytes) = st.tensor_bytes(name)?;
                match t.dtype.as_str() {
                    "I64" => Ok(bytes
                        .chunks_exact(8)
                        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                        .collect()),
                    "I32" => Ok(bytes
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
                        .collect()),
                    _ => anyhow::bail!("unsupported integer dtype {} for {name}", t.dtype),
                }
            }
            Self::Gguf(_, _) => anyhow::bail!("load_i64 requires safetensors"),
        }
    }

    pub fn load_f32_first(&self, candidates: &[&str]) -> Result<Vec<f32>> {
        let name = self
            .first_existing(candidates)
            .ok_or_else(|| anyhow!("none of {:?} found in weights", candidates))?;
        self.load_f32(name)
    }

    pub fn load_f32_dev(&self, name: &str) -> Result<DevBuf> {
        let vals = self.load_f32(name)?;
        upload_f32(&vals)
    }

    pub fn load_f32_dev_first(&self, candidates: &[&str]) -> Result<DevBuf> {
        let vals = self.load_f32_first(candidates)?;
        upload_f32(&vals)
    }

    pub fn load_f32_dev_slice(&self, name: &str, range: std::ops::Range<usize>) -> Result<DevBuf> {
        let vals = self.load_f32(name)?;
        if range.end > vals.len() || range.start >= range.end {
            anyhow::bail!("f32 slice {:?} out of bounds for {} (len={})", range, name, vals.len());
        }
        upload_f32(&vals[range])
    }

    pub fn load_linear_gpu_sliced(
        &self,
        weight_name: &str,
        bias_name: Option<&str>,
        target_fmt: LinearFormat,
        row_ranges: Option<&[std::ops::Range<usize>]>,
        col_range: Option<std::ops::Range<usize>>,
        keep_bias: bool,
    ) -> Result<GpuLinear> {
        if row_ranges.is_none() && col_range.is_none() {
            return self.load_linear_gpu(weight_name, if keep_bias { bias_name } else { None }, target_fmt);
        }
        let shape = self.tensor_shape(weight_name)?;
        if shape.len() < 2 {
            anyhow::bail!("expected 2D weight for {weight_name}, got {:?}", shape);
        }
        let full_out = shape[0];
        let full_in = shape[1];
        let r_ranges: Vec<std::ops::Range<usize>> = match row_ranges {
            Some(rr) => rr.to_vec(),
            None => vec![0..full_out],
        };
        let c_range = col_range.unwrap_or(0..full_in);
        let n_out: usize = r_ranges.iter().map(|r| r.len()).sum();
        let n_in = c_range.len();
        if n_out == 0 || n_in == 0 || c_range.end > full_in {
            anyhow::bail!("invalid slice rows={:?} cols={:?} for {} ({}x{})", r_ranges, c_range, weight_name, full_out, full_in);
        }
        let bias = if keep_bias {
            match bias_name {
                Some(bn) if self.has_tensor(bn) => {
                    let bvals = self.load_f32(bn)?;
                    if row_ranges.is_some() {
                        let mut sb = Vec::with_capacity(n_out);
                        for r in &r_ranges {
                            sb.extend_from_slice(&bvals[r.clone()]);
                        }
                        Some(upload_f32(&sb)?)
                    } else {
                        Some(upload_f32(&bvals)?)
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        let can_q32 = (n_in % 32) == 0 && (c_range.start % 32) == 0;
        let can_q64 = (n_in % 64) == 0 && (c_range.start % 64) == 0;
        match self {
            Self::Gguf(g, _) => {
                let t = g
                    .tensors
                    .get(weight_name)
                    .ok_or_else(|| anyhow!("missing gguf weight {weight_name}"))?;
                let bytes = g
                    .tensor_bytes(weight_name)
                    .ok_or_else(|| anyhow!("missing gguf bytes {weight_name}"))?;
                if !can_q32 || target_fmt == LinearFormat::F32 {
                    let full = dequant::dequant_gguf_to_f32(t.ggml_type, bytes, full_in * full_out);
                    let mut out = Vec::with_capacity(n_out * n_in);
                    for rr in &r_ranges {
                        for r in rr.clone() {
                            let off = r * full_in;
                            out.extend_from_slice(&full[off + c_range.start..off + c_range.end]);
                        }
                    }
                    return Ok(GpuLinear { w: upload_f32(&out)?, bias, fmt: LinearFormat::F32, n_out, n_in });
                }
                if matches!(target_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && matches!(t.ggml_type, 34 | 35 | 42 | 142 | 143 | 144)
                    && can_q64
                {
                    let q2 = dequant::convert_ternary_to_q2_0(t.ggml_type, bytes);
                    let row_b = (full_in / 64) * 18;
                    let cb0 = (c_range.start / 64) * 18;
                    let cb1 = (c_range.end / 64) * 18;
                    let mut sliced = Vec::with_capacity(n_out * (cb1 - cb0));
                    for rr in &r_ranges {
                        for r in rr.clone() {
                            let off = r * row_b;
                            sliced.extend_from_slice(&q2[off + cb0..off + cb1]);
                        }
                    }
                    return Ok(GpuLinear { w: upload_bytes(&sliced)?, bias, fmt: LinearFormat::Q2_0, n_out, n_in });
                }
                let q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                let row_b = (full_in / 32) * 34;
                let cb0 = (c_range.start / 32) * 34;
                let cb1 = (c_range.end / 32) * 34;
                let mut sliced = Vec::with_capacity(n_out * (cb1 - cb0));
                for rr in &r_ranges {
                    for r in rr.clone() {
                        let off = r * row_b;
                        sliced.extend_from_slice(&q8[off + cb0..off + cb1]);
                    }
                }
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&sliced, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&sliced)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in })
                }
            }
            Self::Safetensors { .. } => {
                let full = self.load_f32(weight_name)?;
                let mut out = Vec::with_capacity(n_out * n_in);
                for rr in &r_ranges {
                    for r in rr.clone() {
                        let off = r * full_in;
                        out.extend_from_slice(&full[off + c_range.start..off + c_range.end]);
                    }
                }
                if !can_q32 || target_fmt == LinearFormat::F32 {
                    return Ok(GpuLinear { w: upload_f32(&out)?, bias, fmt: LinearFormat::F32, n_out, n_in });
                }
                let q8 = dequant::quantize_f32_rows_to_q(&out, false);
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in })
                }
            }
        }
    }

    pub fn load_linear_gpu(
        &self,
        weight_name: &str,
        bias_name: Option<&str>,
        target_fmt: LinearFormat,
    ) -> Result<GpuLinear> {
        let bias = match bias_name {
            Some(bn) if self.has_tensor(bn) => Some(self.load_f32_dev(bn)?),
            _ => None,
        };
        match self {
            Self::Gguf(g, _) => {
                let t = g
                    .tensors
                    .get(weight_name)
                    .ok_or_else(|| anyhow!("missing gguf weight {weight_name}"))?;
                let bytes = g
                    .tensor_bytes(weight_name)
                    .ok_or_else(|| anyhow!("missing gguf bytes {weight_name}"))?;
                let n_in = t.dims[0] as usize;
                let n_out = t.dims[1] as usize;
                let can_q = (n_in % 32) == 0;
                let (fmt, buf) = if !can_q || target_fmt == LinearFormat::F32 {
                    let f = dequant::dequant_gguf_to_f32(t.ggml_type, bytes, n_in * n_out);
                    (LinearFormat::F32, upload_f32(&f)?)
                } else if target_fmt == LinearFormat::Bf16 && t.ggml_type == 30 {
                    (LinearFormat::Bf16, upload_bytes(bytes)?)
                } else if matches!(target_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) && t.ggml_type == 41 && (n_in % 128) == 0 {
                    (LinearFormat::Q1_0, upload_bytes(bytes)?)
                } else if matches!(target_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                    && matches!(t.ggml_type, 34 | 35 | 42 | 142 | 143 | 144)
                    && (n_in % 64) == 0
                {
                    let q2 = dequant::convert_ternary_to_q2_0(t.ggml_type, bytes);
                    (LinearFormat::Q2_0, upload_bytes(&q2)?)
                } else if target_fmt == LinearFormat::Q4_0 {
                    let q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                    (LinearFormat::Q4_0, convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?)
                } else {
                    let q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                    (LinearFormat::Q8_0, upload_bytes(&q8)?)
                };
                Ok(GpuLinear { w: buf, bias, fmt, n_out, n_in })
            }
            Self::Safetensors { st, .. } => {
                let (t, bytes) = st.tensor_bytes(weight_name)?;
                let prefix = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
                let scales_key = format!("{prefix}.scales");
                let biases_key = format!("{prefix}.biases");
                let fp8_scale_key = if st.has_tensor(&format!("{prefix}.weight_scale_inv")) {
                    Some(format!("{prefix}.weight_scale_inv"))
                } else if st.has_tensor(&format!("{prefix}.scale_inv")) {
                    Some(format!("{prefix}.scale_inv"))
                } else {
                    None
                };
                if t.dtype == "F8_E4M3" {
                    if let Some(sk) = fp8_scale_key {
                        let (st_sc, sc_b) = st.tensor_bytes(&sk)?;
                        let sc = dequant::decode_st_to_f32(&st_sc.dtype, sc_b);
                        let n_out = t.shape[0];
                        let n_in = t.shape[1];
                        let sr = if st_sc.shape.len() >= 2 && st_sc.shape[0] > 0 { st_sc.shape[0] } else { 1 };
                        let sc_c = if st_sc.shape.len() >= 2 && st_sc.shape[1] > 0 { st_sc.shape[1] } else { 1 };
                        let blk_r = (n_out + sr - 1) / sr;
                        let blk_c = (n_in + sc_c - 1) / sc_c;
                        let vals = dequant::dequant_fp8_block_to_f32(bytes, &sc, n_out, n_in, blk_r, blk_c);
                        if target_fmt == LinearFormat::F32 || (n_in % 32) != 0 {
                            return Ok(GpuLinear { w: upload_f32(&vals)?, bias, fmt: LinearFormat::F32, n_out, n_in });
                        }
                        let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                        if target_fmt == LinearFormat::Q4_0 {
                            return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in });
                        }
                        return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in });
                    }
                }
                let nv_s1 = format!("{prefix}.weight_scale");
                let nv_s2 = format!("{prefix}.weight_scale_2");
                if t.dtype == "U8" && st.has_tensor(&nv_s1) && st.has_tensor(&nv_s2) {
                    let (_, s1_b) = st.tensor_bytes(&nv_s1)?;
                    let (s2_t, s2_b) = st.tensor_bytes(&nv_s2)?;
                    let s2 = dequant::decode_st_to_f32(&s2_t.dtype, s2_b).first().copied().unwrap_or(1.0);
                    let n_out = t.shape[0];
                    let n_in = t.shape[1] * 2;
                    let vals = dequant::dequant_nvfp4_st_to_f32(bytes, s1_b, s2, n_out, n_in);
                    let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in });
                }
                if t.dtype == "U8" && st.has_tensor(&scales_key) && !st.has_tensor(&biases_key) {
                    let (_, sc_b) = st.tensor_bytes(&scales_key)?;
                    let n_out = t.shape[0];
                    let n_in = t.shape[1] * 2;
                    let vals = dequant::dequant_mxfp4_st_to_f32(bytes, sc_b, n_out, n_in);
                    let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in });
                }
                if t.dtype == "U32" && st.has_tensor(&scales_key) && st.has_tensor(&biases_key) {
                    let (st_sc, sc_b) = st.tensor_bytes(&scales_key)?;
                    let (st_bi, bi_b) = st.tensor_bytes(&biases_key)?;
                    let scales = dequant::decode_st_to_f32(&st_sc.dtype, sc_b);
                    let biases = dequant::decode_st_to_f32(&st_bi.dtype, bi_b);
                    let n_out = t.shape[0];
                    let w_cols = t.shape[1];
                    let s_cols = st_sc.shape[1];
                    let (bits, def_gs) = self.mlx_quant_for(weight_name);
                    let n_in = (w_cols * 32) / bits.max(1);
                    let group_size = if s_cols > 0 { n_in / s_cols } else { def_gs };
                    if target_fmt == LinearFormat::F32 || (n_in % 32) != 0 {
                        let vals = dequant::dequant_mlx_affine_to_f32(bytes, &scales, &biases, n_out, n_in, bits, group_size);
                        return Ok(GpuLinear { w: upload_f32(&vals)?, bias, fmt: LinearFormat::F32, n_out, n_in });
                    }
                    let q8 = dequant::dequant_mlx_affine_to_q(
                        bytes,
                        &scales,
                        &biases,
                        n_out,
                        n_in,
                        bits,
                        group_size,
                        false,
                    );
                    if target_fmt == LinearFormat::Q4_0 {
                        let buf = convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?;
                        return Ok(GpuLinear { w: buf, bias, fmt: LinearFormat::Q4_0, n_out, n_in });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in });
                }
                let n_out = t.shape[0];
                let n_in = t.shape[1];
                let can_q = (n_in % 32) == 0;
                if target_fmt == LinearFormat::Bf16 && t.dtype == "BF16" {
                    return Ok(GpuLinear {
                        w: upload_bytes(bytes)?,
                        bias,
                        fmt: LinearFormat::Bf16,
                        n_out,
                        n_in,
                    });
                }
                if target_fmt == LinearFormat::F32 || !can_q {
                    let vals = dequant::decode_st_to_f32(&t.dtype, bytes);
                    return Ok(GpuLinear {
                        w: upload_f32(&vals)?,
                        bias,
                        fmt: LinearFormat::F32,
                        n_out,
                        n_in,
                    });
                }
                if t.dtype == "BF16" && target_fmt == LinearFormat::Q4_0 {
                    let buf = convert_bf16_host_to_gpu_q4(bytes, n_out, n_in)?;
                    return Ok(GpuLinear { w: buf, bias, fmt: LinearFormat::Q4_0, n_out, n_in });
                }
                let vals = dequant::decode_st_to_f32(&t.dtype, bytes);
                let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                if target_fmt == LinearFormat::Q4_0 {
                    let buf = convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?;
                    return Ok(GpuLinear { w: buf, bias, fmt: LinearFormat::Q4_0, n_out, n_in });
                }
                Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in })
            }
        }
    }

    pub fn load_linear_first_of(
        &self,
        weight_candidates: &[&str],
        bias_candidates: &[&str],
        target_fmt: LinearFormat,
    ) -> Result<GpuLinear> {
        let wn = self
            .first_existing(weight_candidates)
            .ok_or_else(|| anyhow!("none of {:?} found in weights", weight_candidates))?;
        let bn = self.first_existing(bias_candidates);
        self.load_linear_gpu(wn, bn, target_fmt)
    }

    pub fn load_linear_gpu_concat_padded(
        &self,
        weight_names: &[&str],
        target_fmt: LinearFormat,
        pad_align: usize,
    ) -> Result<GpuLinear> {
        if weight_names.is_empty() {
            anyhow::bail!("load_linear_gpu_concat_padded requires at least one tensor");
        }
        let mut n_out = 0usize;
        let mut n_in = 0usize;
        for &wn in weight_names {
            let sh = self.tensor_shape(wn)?;
            if sh.len() < 2 {
                anyhow::bail!("tensor {wn} rank < 2");
            }
            if n_in == 0 {
                n_in = sh[1];
            } else if sh[1] != n_in {
                anyhow::bail!("concat mismatch for {wn}: {} != {n_in}", sh[1]);
            }
            n_out += sh[0];
        }
        let align = pad_align.max(1);
        let n_pad = n_out.div_ceil(align) * align;
        let can_q = (n_in % 32) == 0;
        match self {
            Self::Gguf(g, _) => {
                if !can_q || target_fmt == LinearFormat::F32 {
                    let mut all = Vec::with_capacity(n_pad * n_in);
                    for &wn in weight_names {
                        all.extend_from_slice(&self.load_f32(wn)?);
                    }
                    all.resize(n_pad * n_in, 0.0f32);
                    return Ok(GpuLinear { w: upload_f32(&all)?, bias: None, fmt: LinearFormat::F32, n_out: n_pad, n_in });
                }
                let row_q8 = (n_in / 32) * 34;
                let mut all_q8 = Vec::with_capacity(n_pad * row_q8);
                for &wn in weight_names {
                    let t = g.tensors.get(wn).ok_or_else(|| anyhow!("missing gguf weight {wn}"))?;
                    let bytes = g.tensor_bytes(wn).ok_or_else(|| anyhow!("missing gguf bytes {wn}"))?;
                    all_q8.extend_from_slice(&dequant::convert_gguf_to_q8_0(t.ggml_type, bytes));
                }
                all_q8.resize(n_pad * row_q8, 0u8);
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&all_q8, n_pad, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out: n_pad, n_in })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&all_q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: n_pad, n_in })
                }
            }
            Self::Safetensors { st, .. } => {
                let all_bf16 = weight_names.iter().all(|&wn| st.tensor_bytes(wn).map(|(t, _)| t.dtype == "BF16").unwrap_or(false));
                if all_bf16 && can_q && target_fmt == LinearFormat::Q4_0 {
                    let mut raw = Vec::with_capacity(n_pad * n_in * 2);
                    for &wn in weight_names {
                        let (_, bytes) = st.tensor_bytes(wn)?;
                        raw.extend_from_slice(bytes);
                    }
                    raw.resize(n_pad * n_in * 2, 0u8);
                    let buf = convert_bf16_host_to_gpu_q4(&raw, n_pad, n_in)?;
                    return Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out: n_pad, n_in });
                }
                let mut all = Vec::with_capacity(n_pad * n_in);
                for &wn in weight_names {
                    all.extend_from_slice(&self.load_f32(wn)?);
                }
                all.resize(n_pad * n_in, 0.0f32);
                if !can_q || target_fmt == LinearFormat::F32 {
                    return Ok(GpuLinear { w: upload_f32(&all)?, bias: None, fmt: LinearFormat::F32, n_out: n_pad, n_in });
                }
                let q8 = dequant::quantize_f32_rows_to_q(&all, false);
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_pad, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out: n_pad, n_in })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: n_pad, n_in })
                }
            }
        }
    }

    pub fn load_linear_gpu_concat(
        &self,
        weight_names: &[&str],
        target_fmt: LinearFormat,
    ) -> Result<GpuLinear> {
        if weight_names.is_empty() {
            anyhow::bail!("load_linear_gpu_concat requires at least one tensor");
        }
        if weight_names.len() == 1 {
            return self.load_linear_gpu(weight_names[0], None, target_fmt);
        }
        let mut n_out = 0usize;
        let mut n_in = 0usize;
        for &wn in weight_names {
            let sh = self.tensor_shape(wn)?;
            if sh.len() < 2 {
                anyhow::bail!("tensor {wn} rank < 2");
            }
            if n_in == 0 {
                n_in = sh[1];
            } else if sh[1] != n_in {
                anyhow::bail!("concat mismatch for {wn}: {} != {n_in}", sh[1]);
            }
            n_out += sh[0];
        }
        let can_q = (n_in % 32) == 0;
        match self {
            Self::Gguf(g, _) => {
                if !can_q || target_fmt == LinearFormat::F32 {
                    let mut all = Vec::with_capacity(n_out * n_in);
                    for &wn in weight_names {
                        all.extend_from_slice(&self.load_f32(wn)?);
                    }
                    return Ok(GpuLinear { w: upload_f32(&all)?, bias: None, fmt: LinearFormat::F32, n_out, n_in });
                }
                let mut all_q8 = Vec::with_capacity(n_out * (n_in / 32) * 34);
                for &wn in weight_names {
                    let t = g.tensors.get(wn).ok_or_else(|| anyhow!("missing gguf weight {wn}"))?;
                    let bytes = g.tensor_bytes(wn).ok_or_else(|| anyhow!("missing gguf bytes {wn}"))?;
                    all_q8.extend_from_slice(&dequant::convert_gguf_to_q8_0(t.ggml_type, bytes));
                }
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&all_q8, n_out, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&all_q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out, n_in })
                }
            }
            Self::Safetensors { st, .. } => {
                let all_bf16 = weight_names.iter().all(|&wn| st.tensor_bytes(wn).map(|(t, _)| t.dtype == "BF16").unwrap_or(false));
                if all_bf16 && can_q && target_fmt == LinearFormat::Q4_0 {
                    let mut raw = Vec::with_capacity(n_out * n_in * 2);
                    for &wn in weight_names {
                        let (_, bytes) = st.tensor_bytes(wn)?;
                        raw.extend_from_slice(bytes);
                    }
                    let buf = convert_bf16_host_to_gpu_q4(&raw, n_out, n_in)?;
                    return Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in });
                }
                let mut all = Vec::with_capacity(n_out * n_in);
                for &wn in weight_names {
                    all.extend_from_slice(&self.load_f32(wn)?);
                }
                if !can_q || target_fmt == LinearFormat::F32 {
                    return Ok(GpuLinear { w: upload_f32(&all)?, bias: None, fmt: LinearFormat::F32, n_out, n_in });
                }
                let q8 = dequant::quantize_f32_rows_to_q(&all, false);
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out, n_in })
                }
            }
        }
    }

    pub fn load_linear_swapped_halves(
        &self,
        weight_name: &str,
        target_fmt: LinearFormat,
    ) -> Result<GpuLinear> {
        let shape = self.tensor_shape(weight_name)?;
        let n_out = shape[0];
        let n_in = shape[1];
        let mut vals = self.load_f32(weight_name)?;
        let half = n_out / 2;
        let half_elems = half * n_in;
        let mut swapped = vec![0.0f32; vals.len()];
        swapped[..half_elems].copy_from_slice(&vals[half_elems..]);
        swapped[half_elems..].copy_from_slice(&vals[..half_elems]);
        vals = swapped;
        let can_q = (n_in % 32) == 0;
        if target_fmt == LinearFormat::F32 || !can_q {
            return Ok(GpuLinear { w: upload_f32(&vals)?, bias: None, fmt: LinearFormat::F32, n_out, n_in });
        }
        if target_fmt == LinearFormat::Bf16 {
            let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
            let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
            return Ok(GpuLinear { w: upload_bytes(raw)?, bias: None, fmt: LinearFormat::Bf16, n_out, n_in });
        }
        let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
        if target_fmt == LinearFormat::Q4_0 {
            let buf = convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?;
            return Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in });
        }
        Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out, n_in })
    }

    pub fn load_gguf_experts_3d(&self, weight_name: &str, target_fmt: LinearFormat) -> Result<Vec<GpuLinear>> {
        match self {
            Self::Gguf(g, _) => {
                let t = g.tensors.get(weight_name).ok_or_else(|| anyhow!("missing gguf tensor {weight_name}"))?;
                let bytes = g.tensor_bytes(weight_name).ok_or_else(|| anyhow!("missing gguf bytes {weight_name}"))?;
                if t.n_dims < 3 {
                    anyhow::bail!("expected 3D expert tensor for {weight_name}, got {}D", t.n_dims);
                }
                let n_in = t.dims[0] as usize;
                let n_out = t.dims[1] as usize;
                let n_exp = t.dims[2] as usize;
                let (blk_e, blk_b) = rad_gguf::ggml_type_block(t.ggml_type);
                let exp_bytes = (n_in * n_out / blk_e as usize) * blk_b as usize;
                let mut out = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let slice = &bytes[e * exp_bytes..(e + 1) * exp_bytes];
                    let (fmt, w) = if target_fmt == LinearFormat::Q4_0 && t.ggml_type == 41 && (n_in % 128) == 0 {
                        (LinearFormat::Q1_0, upload_bytes(slice)?)
                    } else if target_fmt == LinearFormat::Q4_0
                        && matches!(t.ggml_type, 34 | 35 | 42 | 142 | 143 | 144)
                        && (n_in % 64) == 0
                    {
                        let q2 = dequant::convert_ternary_to_q2_0(t.ggml_type, slice);
                        (LinearFormat::Q2_0, upload_bytes(&q2)?)
                    } else {
                        let q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, slice);
                        if target_fmt == LinearFormat::Q4_0 && (n_in % 32) == 0 {
                            (LinearFormat::Q4_0, convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?)
                        } else {
                            (LinearFormat::Q8_0, upload_bytes(&q8)?)
                        }
                    };
                    out.push(GpuLinear { w, bias: None, fmt, n_out, n_in });
                }
                Ok(out)
            }
            Self::Safetensors { .. } => anyhow::bail!("load_gguf_experts_3d requires gguf"),
        }
    }

    pub fn load_gguf_experts_stacked(&self, weight_name: &str) -> Result<(DevBuf, usize, usize, usize)> {
        match self {
            Self::Gguf(g, _) => {
                let t = g.tensors.get(weight_name).ok_or_else(|| anyhow!("missing gguf tensor {weight_name}"))?;
                let bytes = g.tensor_bytes(weight_name).ok_or_else(|| anyhow!("missing gguf bytes {weight_name}"))?;
                if t.n_dims < 3 {
                    anyhow::bail!("expected 3D expert tensor for {weight_name}, got {}D", t.n_dims);
                }
                let n_in = t.dims[0] as usize;
                let n_out = t.dims[1] as usize;
                let n_exp = t.dims[2] as usize;
                if (n_in & 31) != 0 {
                    anyhow::bail!("stacked expert weight {weight_name} n_in={n_in} not divisible by 32");
                }
                let (blk_e, blk_b) = rad_gguf::ggml_type_block(t.ggml_type);
                let exp_src_bytes = (n_in * n_out / blk_e as usize) * blk_b as usize;
                let nblk = n_in / 32;
                let exp_q8_bytes = n_out * nblk * 34;
                let exp_q4_bytes = n_out * q4_soa_row_bytes(nblk);
                let dst = dev_alloc((n_exp * exp_q4_bytes).max(16))?;
                let chunk_exp = 32usize.min(n_exp.max(1));
                let mut tmp_q8 = dev_alloc((chunk_exp * exp_q8_bytes).max(16))?;
                let mut host_q8 = vec![0u8; chunk_exp * exp_q8_bytes];
                let ggml_ty = t.ggml_type;
                let mut e0 = 0usize;
                while e0 < n_exp {
                    let cnt = (n_exp - e0).min(chunk_exp);
                    let active_host = &mut host_q8[..cnt * exp_q8_bytes];
                    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(cnt);
                    let per = (cnt + n_thr - 1) / n_thr;
                    std::thread::scope(|sc| {
                        let mut rem = active_host;
                        let mut cur_e = e0;
                        let end_e = e0 + cnt;
                        while cur_e < end_e {
                            let take = (end_e - cur_e).min(per);
                            let (part, rest) = rem.split_at_mut(take * exp_q8_bytes);
                            rem = rest;
                            let start = cur_e;
                            cur_e += take;
                            sc.spawn(move || {
                                for i in 0..take {
                                    let ei = start + i;
                                    let sl = &bytes[ei * exp_src_bytes..(ei + 1) * exp_src_bytes];
                                    let q8 = dequant::convert_gguf_to_q8_0(ggml_ty, sl);
                                    part[i * exp_q8_bytes..(i + 1) * exp_q8_bytes].copy_from_slice(&q8);
                                }
                            });
                        }
                    });
                    dev_copy_from(&mut tmp_q8, &host_q8[..cnt * exp_q8_bytes], None)?;
                    unsafe {
                        let dst_ptr = (dst.ptr as *mut u8).add(e0 * exp_q4_bytes);
                        let rc = crate::ops::rad_q8_0_to_q4_0(
                            std::ptr::null_mut(),
                            tmp_q8.ptr as *const u8,
                            dst_ptr,
                            cnt * n_out,
                            nblk as i32,
                        );
                        if rc != 0 {
                            anyhow::bail!("rad_q8_0_to_q4_0 failed rc={rc}");
                        }
                        rad_hip::hipStreamSynchronize(std::ptr::null_mut());
                    }
                    e0 += cnt;
                }
                Ok((dst, n_exp, n_out, n_in))
            }
            Self::Safetensors { .. } => anyhow::bail!("load_gguf_experts_stacked requires gguf"),
        }
    }

    pub fn load_safetensors_mlx_switch_moe_q4(
        &self,
        gate_prefix: &str,
        up_prefix: &str,
        down_prefix: &str,
    ) -> Result<(DevBuf, DevBuf, DevBuf, usize, usize, usize)> {
        let Self::Safetensors { st, .. } = self else {
            anyhow::bail!("load_safetensors_mlx_switch_moe_q4 requires safetensors");
        };
        let load_one = |prefix: &str| -> Result<(DevBuf, usize, usize, usize)> {
            let wn = format!("{prefix}.weight");
            let sn = format!("{prefix}.scales");
            let bn = format!("{prefix}.biases");
            let (tw, bw) = st.tensor_bytes(&wn)?;
            let (ts, bs) = st.tensor_bytes(&sn)?;
            let (tb, bb) = st.tensor_bytes(&bn)?;
            if tw.shape.len() != 3 || tw.dtype != "U32" {
                anyhow::bail!("expected 3D U32 MLX switch weight for {wn}, got {:?} {}", tw.shape, tw.dtype);
            }
            let n_exp = tw.shape[0];
            let n_out = tw.shape[1];
            let w_cols = tw.shape[2];
            let s_cols = ts.shape[2];
            let (bits, def_gs) = self.mlx_quant_for(&wn);
            let n_in = (w_cols * 32) / bits.max(1);
            let gs = if s_cols > 0 { n_in / s_cols } else { def_gs };
            if (n_in & 31) != 0 {
                anyhow::bail!("MLX switch MoE {wn} n_in={n_in} not divisible by 32");
            }
            let scales_all = dequant::decode_st_to_f32(&ts.dtype, bs);
            let biases_all = dequant::decode_st_to_f32(&tb.dtype, bb);
            let exp_w_bytes = n_out * w_cols * 4;
            let exp_s_elems = n_out * s_cols;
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
                for i in 0..cnt {
                    let ei = e0 + i;
                    let w_sl = &bw[ei * exp_w_bytes..(ei + 1) * exp_w_bytes];
                    let s_sl = &scales_all[ei * exp_s_elems..(ei + 1) * exp_s_elems];
                    let b_sl = &biases_all[ei * exp_s_elems..(ei + 1) * exp_s_elems];
                    let q8 = dequant::dequant_mlx_affine_to_q(w_sl, s_sl, b_sl, n_out, n_in, bits, gs, false);
                    host_q8[i * exp_q8_bytes..(i + 1) * exp_q8_bytes].copy_from_slice(&q8);
                }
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
                        anyhow::bail!("rad_q8_0_to_q4_0 failed for {wn} rc={rc}");
                    }
                    rad_hip::hipStreamSynchronize(std::ptr::null_mut());
                }
                e0 += cnt;
            }
            Ok((dst, n_exp, n_out, n_in))
        };
        let (dst_g, n_exp, n_ff, n_embd) = load_one(gate_prefix)?;
        let (dst_u, _, _, _) = load_one(up_prefix)?;
        let (dst_d, _, _, _) = load_one(down_prefix)?;
        Ok((dst_g, dst_u, dst_d, n_exp, n_ff, n_embd))
    }

    pub fn load_safetensors_experts_stacked_q4(
        &self,
        gate_up_name: &str,
        down_name: &str,
    ) -> Result<(DevBuf, DevBuf, DevBuf, usize, usize, usize)> {
        let Self::Safetensors { st, .. } = self else {
            anyhow::bail!("load_safetensors_experts_stacked_q4 requires safetensors");
        };
        let (t_gu, b_gu) = st.tensor_bytes(gate_up_name)?;
        let (t_dn, b_dn) = st.tensor_bytes(down_name)?;
        if t_gu.shape.len() != 3 || t_dn.shape.len() != 3 {
            anyhow::bail!("expected 3D expert tensors, got {:?} and {:?}", t_gu.shape, t_dn.shape);
        }
        let n_exp = t_gu.shape[0];
        let n_ff2 = t_gu.shape[1];
        let n_embd = t_gu.shape[2];
        let n_ff = n_ff2 / 2;
        if (n_embd & 31) != 0 || (n_ff & 31) != 0 || t_dn.shape != [n_exp, n_embd, n_ff] {
            anyhow::bail!("invalid stacked MoE shapes gu={:?} dn={:?}", t_gu.shape, t_dn.shape);
        }
        if t_gu.dtype != "BF16" || t_dn.dtype != "BF16" {
            anyhow::bail!("stacked safetensors MoE expects BF16, got {} / {}", t_gu.dtype, t_dn.dtype);
        }
        let nblk_in = n_embd / 32;
        let nblk_ff = n_ff / 32;
        let exp_q4_gu_bytes = n_ff * q4_soa_row_bytes(nblk_in);
        let exp_q4_dn_bytes = n_embd * q4_soa_row_bytes(nblk_ff);
        let dst_g = dev_alloc((n_exp * exp_q4_gu_bytes).max(16))?;
        let dst_u = dev_alloc((n_exp * exp_q4_gu_bytes).max(16))?;
        let dst_d = dev_alloc((n_exp * exp_q4_dn_bytes).max(16))?;

        let chunk = 32usize.min(n_exp.max(1));
        let exp_bf16_half = n_ff * n_embd * 2;
        let mut tmp_g = dev_alloc((chunk * exp_bf16_half).max(16))?;
        let mut tmp_u = dev_alloc((chunk * exp_bf16_half).max(16))?;
        let mut host_g = vec![0u8; chunk * exp_bf16_half];
        let mut host_u = vec![0u8; chunk * exp_bf16_half];
        let mut e0 = 0usize;
        while e0 < n_exp {
            let cnt = (n_exp - e0).min(chunk);
            for i in 0..cnt {
                let ei = e0 + i;
                let base = ei * 2 * exp_bf16_half;
                host_g[i * exp_bf16_half..(i + 1) * exp_bf16_half].copy_from_slice(&b_gu[base..base + exp_bf16_half]);
                host_u[i * exp_bf16_half..(i + 1) * exp_bf16_half].copy_from_slice(&b_gu[base + exp_bf16_half..base + 2 * exp_bf16_half]);
            }
            dev_copy_from(&mut tmp_g, &host_g[..cnt * exp_bf16_half], None)?;
            dev_copy_from(&mut tmp_u, &host_u[..cnt * exp_bf16_half], None)?;
            unsafe {
                let dg = (dst_g.ptr as *mut u8).add(e0 * exp_q4_gu_bytes);
                let du = (dst_u.ptr as *mut u8).add(e0 * exp_q4_gu_bytes);
                let rc1 = crate::ops::rad_bf16_to_q4_0(std::ptr::null_mut(), tmp_g.ptr as *const u16, dg, cnt * n_ff, nblk_in as i32);
                let rc2 = crate::ops::rad_bf16_to_q4_0(std::ptr::null_mut(), tmp_u.ptr as *const u16, du, cnt * n_ff, nblk_in as i32);
                if rc1 != 0 || rc2 != 0 {
                    anyhow::bail!("rad_bf16_to_q4_0 gu failed rc={rc1}/{rc2}");
                }
                rad_hip::hipStreamSynchronize(std::ptr::null_mut());
            }
            e0 += cnt;
        }

        let exp_bf16_dn = n_embd * n_ff * 2;
        let mut tmp_d = dev_alloc((chunk * exp_bf16_dn).max(16))?;
        let mut e0 = 0usize;
        while e0 < n_exp {
            let cnt = (n_exp - e0).min(chunk);
            let off = e0 * exp_bf16_dn;
            dev_copy_from(&mut tmp_d, &b_dn[off..off + cnt * exp_bf16_dn], None)?;
            unsafe {
                let dd = (dst_d.ptr as *mut u8).add(e0 * exp_q4_dn_bytes);
                let rc = crate::ops::rad_bf16_to_q4_0(std::ptr::null_mut(), tmp_d.ptr as *const u16, dd, cnt * n_embd, nblk_ff as i32);
                if rc != 0 {
                    anyhow::bail!("rad_bf16_to_q4_0 dn failed rc={rc}");
                }
                rad_hip::hipStreamSynchronize(std::ptr::null_mut());
            }
            e0 += cnt;
        }
        Ok((dst_g, dst_u, dst_d, n_exp, n_ff, n_embd))
    }
}

pub fn q4_soa_row_bytes(nblk: usize) -> usize {
    nblk * 16 + ((nblk * 2 + 15) & !15)
}

pub fn dev_alloc(bytes: usize) -> Result<DevBuf> {
    Ok(DevBuf::new(bytes.max(4)).map_err(HipFail)?)
}

pub fn dev_copy_from(buf: &mut DevBuf, host: &[u8], stream: Option<rad_hip::HipStream>) -> Result<()> {
    Ok(buf.copy_from(host, stream).map_err(HipFail)?)
}

pub fn dev_copy_to_host(buf: &DevBuf, out: &mut [u8]) -> Result<()> {
    Ok(buf.copy_to_host(out).map_err(HipFail)?)
}

pub fn convert_q8_host_to_gpu_q4(q8_bytes: &[u8], n_out: usize, n_in: usize) -> Result<DevBuf> {
    let nblk = n_in / 32;
    let src_dev = upload_bytes(q8_bytes)?;
    let dst_bytes = n_out * q4_soa_row_bytes(nblk);
    let dst = dev_alloc(dst_bytes.max(16))?;
    unsafe {
        let rc = crate::ops::rad_q8_0_to_q4_0(
            std::ptr::null_mut(),
            src_dev.ptr as *const u8,
            dst.ptr as *mut u8,
            n_out,
            nblk as i32,
        );
        if rc != 0 {
            anyhow::bail!("rad_q8_0_to_q4_0 failed rc={rc}");
        }
        rad_hip::hipStreamSynchronize(std::ptr::null_mut());
    }
    Ok(dst)
}

pub fn convert_bf16_host_to_gpu_q4(bf16_bytes: &[u8], n_out: usize, n_in: usize) -> Result<DevBuf> {
    let nblk = n_in / 32;
    let src_dev = upload_bytes(bf16_bytes)?;
    let dst_bytes = n_out * q4_soa_row_bytes(nblk);
    let dst = dev_alloc(dst_bytes.max(16))?;
    unsafe {
        let rc = crate::ops::rad_bf16_to_q4_0(
            std::ptr::null_mut(),
            src_dev.ptr as *const u16,
            dst.ptr as *mut u8,
            n_out,
            nblk as i32,
        );
        if rc != 0 {
            anyhow::bail!("rad_bf16_to_q4_0 failed rc={rc}");
        }
        rad_hip::hipStreamSynchronize(std::ptr::null_mut());
    }
    Ok(dst)
}

pub fn upload_bytes(bytes: &[u8]) -> Result<DevBuf> {
    let mut b = dev_alloc(bytes.len().max(4))?;
    if !bytes.is_empty() {
        dev_copy_from(&mut b, bytes, None)?;
    }
    Ok(b)
}

pub fn upload_f32(vals: &[f32]) -> Result<DevBuf> {
    let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    upload_bytes(raw)
}
