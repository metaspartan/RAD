pub mod dequant;
pub mod dit_lora;
pub mod exl3;
pub mod gguf_lora;
pub mod gpu_linear;
pub mod iq1_grid;
pub mod iq_grids;
pub mod jang;
pub mod janght;
pub mod mirai;
pub mod ssd_stream;
pub mod tfq;
pub mod weightdojo;
pub mod weightdojo_fmt;

use anyhow::{anyhow, Result};
use rad_gguf::GgufFile;
use rad_hip::{DevBuf, HipFail};
use std::path::{Path, PathBuf};
use crate::safetensors::ShardedSafetensors;
pub use dit_lora::LoraStack;
pub use gguf_lora::GgufLora;
pub use gpu_linear::{GpuLinear, GpuLoraAdapter, LinearFormat};

#[cfg(target_os = "macos")]
extern "C" {
    fn rad_mtl_set_flux_f16_out_disable(v: i32);
}

fn upload_lora_adapters(pairs: Vec<dit_lora::LoraPairF32>) -> Result<Vec<GpuLoraAdapter>> {
    let mut out = Vec::with_capacity(pairs.len());
    for p in pairs {
        out.push(GpuLoraAdapter {
            a: upload_f32(&p.a)?,
            b: upload_f32(&p.b)?,
            rank: p.rank,
        });
    }
    #[cfg(target_os = "macos")]
    if !out.is_empty() {
        unsafe { rad_mtl_set_flux_f16_out_disable(1); }
    }
    Ok(out)
}

pub enum WeightSource {
    Gguf(GgufFile, PathBuf, Option<LoraStack>),
    Safetensors {
        st: ShardedSafetensors,
        config: serde_json::Value,
        jang_config: serde_json::Value,
        mirai: Option<mirai::MiraiTrellisIndex>,
        tfq: Option<tfq::TfqIndex>,
        mlx_bits: usize,
        mlx_group_size: usize,
        lora: Option<LoraStack>,
    },
}

impl WeightSource {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_filtered_with_lora(path, None, None)
    }

    pub fn open_with_lora(path: &Path, lora: Option<&Path>) -> Result<Self> {
        Self::open_filtered_with_lora(path, None, lora)
    }

    pub fn open_with_lora_spec(path: &Path, lora_spec: Option<&str>) -> Result<Self> {
        let lora_opt = match lora_spec {
            Some(s) if !s.trim().is_empty() => Some(LoraStack::open_spec(s)?),
            _ => None,
        };
        Self::open_filtered_with_stack(path, None, lora_opt)
    }

    pub fn open_filtered(path: &Path, key_substr: Option<&str>) -> Result<Self> {
        Self::open_filtered_with_lora(path, key_substr, None)
    }

    pub fn open_filtered_with_lora(path: &Path, key_substr: Option<&str>, gguf_lora: Option<&Path>) -> Result<Self> {
        let lora_opt = match gguf_lora {
            Some(lp) if !lp.as_os_str().is_empty() => Some(LoraStack::open_path(lp)?),
            _ => None,
        };
        Self::open_filtered_with_stack(path, key_substr, lora_opt)
    }

    fn open_filtered_with_stack(path: &Path, key_substr: Option<&str>, lora_opt: Option<LoraStack>) -> Result<Self> {
        if path.is_file() {
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext.eq_ignore_ascii_case("gguf") {
                let g = GgufFile::open(path)?;
                return Ok(Self::Gguf(g, path.to_path_buf(), lora_opt));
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
                            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                            if !fname.contains("mmproj") && !fname.contains("lora") {
                                ggufs.push(p);
                            }
                        }
                    }
                }
            }
            if !has_st && !ggufs.is_empty() {
                ggufs.sort();
                let g = GgufFile::open(&ggufs[0])?;
                return Ok(Self::Gguf(g, ggufs[0].clone(), lora_opt));
            }
        }
        let st = ShardedSafetensors::open_filtered(path, key_substr)?;
        let cfg_path = st.dir.join("config.json");
        let params_path = st.dir.join("params.json");
        let config = if cfg_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&cfg_path)?).unwrap_or(serde_json::Value::Null)
        } else if params_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&params_path)?).unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::Value::Null
        };
        let jang_path = st.dir.join("jang_config.json");
        let jang_config = if jang_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&jang_path)?).unwrap_or(serde_json::Value::Null)
        } else {
            config
                .get("jang_config")
                .or_else(|| config.get("jang"))
                .cloned()
                .unwrap_or(serde_json::Value::Null)
        };
        let mirai = mirai::MiraiTrellisIndex::try_load(&st)?;
        let tfq = tfq::TfqIndex::try_load(&st.dir)?;
        let q_obj = config
            .get("quantization")
            .or_else(|| config.get("quantization_config"))
            .or_else(|| config.get("text_config").and_then(|tc| tc.get("quantization").or_else(|| tc.get("quantization_config"))));
        let mlx_bits = q_obj
            .and_then(|q| q.get("bits"))
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;
        let mlx_group_size = q_obj
            .and_then(|q| q.get("group_size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        Ok(Self::Safetensors { st, config, jang_config, mirai, tfq, mlx_bits, mlx_group_size, lora: lora_opt })
    }

    pub fn tfq_index(&self) -> Option<&tfq::TfqIndex> {
        match self {
            Self::Safetensors { tfq, .. } => tfq.as_ref(),
            Self::Gguf(_, _, _) => None,
        }
    }

    pub fn is_gguf(&self) -> bool {
        matches!(self, Self::Gguf(_, _, _))
    }

    pub fn base_dir(&self) -> &Path {
        match self {
            Self::Gguf(_, p, _) => p.parent().unwrap_or(Path::new(".")),
            Self::Safetensors { st, .. } => &st.dir,
        }
    }

    pub fn file_name_hint(&self) -> Option<&str> {
        match self {
            Self::Gguf(_, p, _) => p.file_name().and_then(|s| s.to_str()),
            Self::Safetensors { st, .. } => st.dir.file_name().and_then(|s| s.to_str()),
        }
    }

    pub fn jang_norm_plus1_applied(&self) -> bool {
        match self {
            Self::Safetensors { jang_config, .. } => jang_config
                .get("norm_convention")
                .and_then(|v| v.as_str())
                .map(|s| s.trim() == "runtime_plus1_applied")
                .unwrap_or(false),
            Self::Gguf(_, _, _) => false,
        }
    }

    fn gguf_nvfp4_scale(g: &GgufFile, weight_name: &str, ggml_type: u32) -> f32 {
        if ggml_type != 40 {
            return 1.0;
        }
        let prefix = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
        let sk = format!("{prefix}.scale");
        if let (Some(st), Some(sb)) = (g.tensors.get(&sk), g.tensor_bytes(&sk)) {
            let v = dequant::dequant_gguf_to_f32(st.ggml_type, sb, 1);
            if let Some(&s) = v.first() {
                if s.is_finite() && s != 0.0 {
                    return s;
                }
            }
        }
        1.0
    }

    fn has_packed_q4_st(st: &ShardedSafetensors, name: &str) -> bool {
        let Some(prefix) = name.strip_suffix(".weight") else {
            return false;
        };
        st.has_tensor(&format!("{prefix}.weight_packed"))
            && st.has_tensor(&format!("{prefix}.weight_scale"))
            && (st.has_tensor(&format!("{prefix}.weight_offset")) || st.has_tensor(&format!("{prefix}.weight_min")))
    }

    fn decode_packed_q4_st(st: &ShardedSafetensors, name: &str) -> Result<(Vec<f32>, usize, usize)> {
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let (tp, pb) = st.tensor_bytes(&format!("{prefix}.weight_packed"))?;
        let (ts, sb) = st.tensor_bytes(&format!("{prefix}.weight_scale"))?;
        let (is_min, to, ob) = if st.has_tensor(&format!("{prefix}.weight_offset")) {
            let (t, b) = st.tensor_bytes(&format!("{prefix}.weight_offset"))?;
            (false, t, b)
        } else {
            let (t, b) = st.tensor_bytes(&format!("{prefix}.weight_min"))?;
            (true, t, b)
        };
        let rows = tp.shape[0];
        let cols = tp.shape[1] * 2;
        let ng = ts.shape.last().copied().unwrap_or(1).max(1);
        let gs = cols / ng;
        let scales = dequant::decode_st_to_f32(&ts.dtype, sb);
        let offsets = dequant::decode_st_to_f32(&to.dtype, ob);
        let vals = dequant::dequant_fractional_q4_to_f32(pb, &scales, &offsets, rows, cols, gs, is_min);
        Ok((vals, rows, cols))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        match self {
            Self::Gguf(g, _, _) => g.has_tensor(name),
            Self::Safetensors { st, mirai, .. } => {
                st.has_tensor(name)
                    || Self::has_packed_q4_st(st, name)
                    || mirai.as_ref().map(|m| m.has_matrix(name)).unwrap_or(false)
                    || exl3::has_exl3(st, name)
                    || exl3::has_int8_w32(st, name)
            }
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
                    .or_else(|| config.get("quantization_config"))
                    .or_else(|| config.get("text_config").and_then(|tc| tc.get("quantization").or_else(|| tc.get("quantization_config"))));
                let try_key = |k: &str| -> Option<(usize, usize)> {
                    let sub = q_obj?.get(k)?.as_object()?;
                    let b = sub.get("bits").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(*mlx_bits);
                    let g = sub.get("group_size").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(*mlx_group_size);
                    Some((b.max(1), g.max(1)))
                };
                if let Some(res) = try_key(prefix) {
                    return res;
                }
                for cand in [
                    prefix.strip_prefix("language_model.").map(|s| format!("model.{s}")),
                    prefix.strip_prefix("model.language_model.").map(|s| format!("model.{s}")),
                    prefix.strip_prefix("model.").map(|s| format!("language_model.{s}")),
                    prefix.strip_prefix("language_model.").map(|s| s.to_string()),
                ] {
                    if let Some(c) = cand {
                        if let Some(res) = try_key(&c) {
                            return res;
                        }
                    }
                }
                ((*mlx_bits).max(1), (*mlx_group_size).max(1))
            }
            Self::Gguf(_, _, _) => (4, 64),
        }
    }

    pub fn tensor_shape(&self, name: &str) -> Result<Vec<usize>> {
        match self {
            Self::Gguf(g, _, _) => {
                let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing gguf tensor {name}"))?;
                let mut nd = (t.n_dims as usize).max(1).min(t.dims.len());
                while nd > 1 && t.dims[nd - 1] == 1 {
                    nd -= 1;
                }
                let mut dims = Vec::with_capacity(nd);
                for d in (0..nd).rev() {
                    dims.push(t.dims[d] as usize);
                }
                Ok(dims)
            }
            Self::Safetensors { st, mirai, .. } => {
                if !st.has_tensor(name) {
                    if Self::has_packed_q4_st(st, name) {
                        let prefix = name.strip_suffix(".weight").unwrap_or(name);
                        let (tp, _) = st.tensor_bytes(&format!("{prefix}.weight_packed"))?;
                        let mut sh = tp.shape.clone();
                        if let Some(last) = sh.last_mut() {
                            *last *= 2;
                        }
                        return Ok(sh);
                    }
                    if let Some(m) = mirai {
                        if let Some(sh) = m.matrix_shape(name) {
                            return Ok(sh);
                        }
                    }
                    if let Some(sh) = exl3::matrix_shape(st, name) {
                        return Ok(sh);
                    }
                }
                let (t, _) = st.tensor_bytes(name)?;
                let mut shape = t.shape.clone();
                if t.dtype == "U32" && shape.len() >= 2 {
                    let prefix = name.strip_suffix(".weight").unwrap_or(name);
                    if st.has_tensor(&format!("{prefix}.scales")) {
                        let (bits, _) = self.mlx_quant_for(name);
                        let last = shape.len() - 1;
                        shape[last] = (shape[last] * 32) / bits.max(1);
                    }
                } else if t.dtype == "U8" && shape.len() >= 2 {
                    let prefix = name.strip_suffix(".weight").unwrap_or(name);
                    if st.has_tensor(&format!("{prefix}.weight_scale"))
                        || st.has_tensor(&format!("{prefix}.scales"))
                        || st.has_tensor(&format!("{prefix}.qscale_weight"))
                    {
                        let last = shape.len() - 1;
                        shape[last] *= 2;
                    }
                }
                Ok(shape)
            }
        }
    }

    pub fn load_f32(&self, name: &str) -> Result<Vec<f32>> {
        match self {
            Self::Gguf(g, _, lora) => {
                let t = g.tensors.get(name).ok_or_else(|| anyhow!("missing gguf tensor {name}"))?;
                let bytes = g.tensor_bytes(name).ok_or_else(|| anyhow!("missing gguf bytes {name}"))?;
                let n_elems: usize = t.dims[..t.n_dims as usize].iter().map(|&x| x as usize).product();
                let mut out = dequant::dequant_gguf_to_f32(t.ggml_type, bytes, n_elems);
                let nv_sc = Self::gguf_nvfp4_scale(g, name, t.ggml_type);
                if (nv_sc - 1.0).abs() > 1e-7 {
                    for v in &mut out {
                        *v *= nv_sc;
                    }
                }
                if let Some(lr) = lora {
                    let mut nd = (t.n_dims as usize).max(1).min(t.dims.len());
                    while nd > 1 && t.dims[nd - 1] == 1 {
                        nd -= 1;
                    }
                    if nd == 2 && lr.has_match(name) {
                        lr.apply_2d(name, &mut out, t.dims[1] as usize, t.dims[0] as usize)?;
                    } else {
                        lr.apply_1d(name, &mut out)?;
                    }
                }
                Ok(out)
            }
            Self::Safetensors { st, mirai, lora, .. } => {
                if !st.has_tensor(name) {
                    if Self::has_packed_q4_st(st, name) {
                        let (vals, _, _) = Self::decode_packed_q4_st(st, name)?;
                        return Ok(vals);
                    }
                    if let Some(m) = mirai {
                        if m.has_matrix(name) {
                            return mirai::decode_mirai_matrix_f32(st, m, name);
                        }
                    }
                    if exl3::has_exl3(st, name) {
                        return exl3::decode_exl3_matrix_f32(st, name);
                    }
                    if exl3::has_int8_w32(st, name) {
                        return exl3::load_int8_w32_f32(st, name);
                    }
                }
                let (t, bytes) = st.tensor_bytes(name)?;
                let prefix = name.strip_suffix(".weight").unwrap_or(name);
                let scales_key = format!("{prefix}.scales");
                let biases_key = format!("{prefix}.biases");
                let mut out = if t.dtype == "U32" && t.shape.len() == 2 && st.has_tensor(&scales_key) && st.has_tensor(&biases_key) {
                    let (st_sc, sc_b) = st.tensor_bytes(&scales_key)?;
                    let (st_bi, bi_b) = st.tensor_bytes(&biases_key)?;
                    let scales = dequant::decode_st_to_f32(&st_sc.dtype, sc_b);
                    let biases = dequant::decode_st_to_f32(&st_bi.dtype, bi_b);
                    let (bits, def_gs) = self.mlx_quant_for(name);
                    let rows = t.shape[0];
                    let cols = (t.shape[1] * 32) / bits.max(1);
                    let s_cols = st_sc.shape.last().copied().unwrap_or(0);
                    let gs = if s_cols > 0 { cols / s_cols } else { def_gs };
                    dequant::dequant_mlx_affine_to_f32(bytes, &scales, &biases, rows, cols, bits, gs)
                } else if t.dtype == "U8" && t.shape.len() == 2 && st.has_tensor(&format!("{prefix}.weight_scale")) && st.has_tensor(&format!("{prefix}.weight_scale_2")) {
                    let (_, s1_b) = st.tensor_bytes(&format!("{prefix}.weight_scale"))?;
                    let (s2_t, s2_b) = st.tensor_bytes(&format!("{prefix}.weight_scale_2"))?;
                    let s2 = dequant::decode_st_to_f32(&s2_t.dtype, s2_b).first().copied().unwrap_or(1.0);
                    dequant::dequant_nvfp4_st_to_f32(bytes, s1_b, s2, t.shape[0], t.shape[1] * 2)
                } else if t.dtype == "U8" && t.shape.len() == 2 && st.has_tensor(&format!("{prefix}.qscale_weight")) {
                    let (_, sc_b) = st.tensor_bytes(&format!("{prefix}.qscale_weight"))?;
                    dequant::dequant_mxfp4_st_to_f32(bytes, sc_b, t.shape[0], t.shape[1] * 2)
                } else if (t.dtype == "I8" || t.dtype == "F8_E4M3") && t.shape.len() == 2 && (st.has_tensor(&format!("{prefix}.weight_scale")) || st.has_tensor(&format!("{prefix}.scale_weight")) || st.has_tensor(&format!("{prefix}.qscale_weight"))) {
                    let sk = if st.has_tensor(&format!("{prefix}.weight_scale")) {
                        format!("{prefix}.weight_scale")
                    } else if st.has_tensor(&format!("{prefix}.scale_weight")) {
                        format!("{prefix}.scale_weight")
                    } else {
                        format!("{prefix}.qscale_weight")
                    };
                    let (sc_t, sc_b) = st.tensor_bytes(&sk)?;
                    let n_out = t.shape[0];
                    let n_in = t.shape[1];
                    if t.dtype == "F8_E4M3" && (sc_t.dtype == "U8" || sc_t.dtype == "F8_E8M0") && (n_in % 32) == 0 && sc_b.len() == n_out * (n_in / 32) {
                        dequant::dequant_mxfp8_st_to_f32(bytes, sc_b, n_out, n_in)
                    } else {
                        let sc = dequant::decode_st_to_f32(&sc_t.dtype, sc_b);
                        if t.dtype == "F8_E4M3" && sc_t.shape.len() == 2 && sc_t.shape[0] > 0 && sc_t.shape[1] > 0 && sc.len() > 1 && sc.len() != n_out && sc.len() != n_in {
                            let blk_r = (n_out + sc_t.shape[0] - 1) / sc_t.shape[0];
                            let blk_c = (n_in + sc_t.shape[1] - 1) / sc_t.shape[1];
                            dequant::dequant_fp8_block_to_f32(bytes, &sc, n_out, n_in, blk_r, blk_c)
                        } else {
                            let mut raw = dequant::decode_st_to_f32(&t.dtype, bytes);
                            if sc.len() == 1 {
                                let s0 = sc[0];
                                for v in &mut raw { *v *= s0; }
                            } else if sc.len() == n_out {
                                for r in 0..n_out {
                                    let sr = sc[r];
                                    let row = &mut raw[r * n_in..(r + 1) * n_in];
                                    for v in row { *v *= sr; }
                                }
                            } else if sc.len() == n_in {
                                for r in 0..n_out {
                                    let row = &mut raw[r * n_in..(r + 1) * n_in];
                                    for c in 0..n_in { row[c] *= sc[c]; }
                                }
                            }
                            let cq_key = format!("{prefix}.comfy_quant");
                            if st.has_tensor(&cq_key) {
                                if let Ok((_, cq_b)) = st.tensor_bytes(&cq_key) {
                                    if let Ok(meta) = serde_json::from_slice::<serde_json::Value>(cq_b) {
                                        if meta.get("convrot").and_then(|v| v.as_bool()).unwrap_or(false) {
                                            let gs = meta.get("convrot_groupsize").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
                                            apply_convrot_hadamard_rows(&mut raw, n_out, n_in, gs);
                                        }
                                    }
                                }
                            }
                            raw
                        }
                    }
                } else {
                    dequant::decode_st_to_f32(&t.dtype, bytes)
                };
                if let Some(lr) = lora {
                    if t.shape.len() >= 2 && lr.has_match(name) {
                        let n_out = t.shape[0];
                        let n_in: usize = t.shape[1..].iter().product();
                        if n_out * n_in == out.len() {
                            lr.apply_2d(name, &mut out, n_out, n_in)?;
                        }
                    } else if t.shape.len() == 1 {
                        lr.apply_1d(name, &mut out)?;
                    }
                }
                Ok(out)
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
            Self::Gguf(_, _, _) => anyhow::bail!("load_i64 requires safetensors"),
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
            Self::Gguf(g, _, lora) => {
                let t = g
                    .tensors
                    .get(weight_name)
                    .ok_or_else(|| anyhow!("missing gguf weight {weight_name}"))?;
                let bytes = g
                    .tensor_bytes(weight_name)
                    .ok_or_else(|| anyhow!("missing gguf bytes {weight_name}"))?;
                let has_lora = lora.as_ref().map(|l| l.has_match(weight_name)).unwrap_or(false);
                if has_lora || !can_q32 || target_fmt == LinearFormat::F32 {
                    let mut full = dequant::dequant_gguf_to_f32(t.ggml_type, bytes, full_in * full_out);
                    if let Some(lr) = lora {
                        if has_lora {
                            lr.apply_2d(weight_name, &mut full, full_out, full_in)?;
                        }
                    }
                    let mut out = Vec::with_capacity(n_out * n_in);
                    for rr in &r_ranges {
                        for r in rr.clone() {
                            let off = r * full_in;
                            out.extend_from_slice(&full[off + c_range.start..off + c_range.end]);
                        }
                    }
                    if !can_q32 || target_fmt == LinearFormat::F32 {
                        return Ok(GpuLinear { w: upload_f32(&out)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
                    }
                    let q8 = dequant::quantize_f32_rows_to_q(&out, false);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() });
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
                    return Ok(GpuLinear { w: upload_bytes(&sliced)?, bias, fmt: LinearFormat::Q2_0, n_out, n_in, lora: Vec::new() });
                }
                let nv_sc = Self::gguf_nvfp4_scale(g, weight_name, t.ggml_type);
                let mut q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                dequant::scale_q8_0_in_place(&mut q8, nv_sc);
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
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&sliced, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&sliced)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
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
                    return Ok(GpuLinear { w: upload_f32(&out)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
                }
                let q8 = dequant::quantize_f32_rows_to_q(&out, false);
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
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
            Self::Gguf(g, _, lora) => {
                let t = g
                    .tensors
                    .get(weight_name)
                    .ok_or_else(|| anyhow!("missing gguf weight {weight_name}"))?;
                let bytes = g
                    .tensor_bytes(weight_name)
                    .ok_or_else(|| anyhow!("missing gguf bytes {weight_name}"))?;
                let mut nd = (t.n_dims as usize).max(1).min(t.dims.len());
                while nd > 1 && t.dims[nd - 1] == 1 {
                    nd -= 1;
                }
                let n_out = if nd >= 2 { t.dims[nd - 1] as usize } else { 1 };
                let n_in: usize = if nd >= 2 {
                    t.dims[..nd - 1].iter().map(|&x| x as usize).product()
                } else {
                    t.dims[0] as usize
                };
                let can_q = (n_in % 32) == 0;
                let mut runtime_lora: Vec<GpuLoraAdapter> = Vec::new();
                if let Some(lr) = lora {
                    if lr.has_match(weight_name) {
                        let use_runtime = can_q && target_fmt != LinearFormat::F32 && !lr.has_diff(weight_name);
                        if use_runtime {
                            if let Some(pairs) = lr.extract_pairs(weight_name, n_out, n_in)? {
                                runtime_lora = upload_lora_adapters(pairs)?;
                            } else {
                                let mut f = dequant::dequant_gguf_to_f32(t.ggml_type, bytes, n_in * n_out);
                                lr.apply_2d(weight_name, &mut f, n_out, n_in)?;
                                let q8 = dequant::quantize_f32_rows_to_q(&f, false);
                                if target_fmt == LinearFormat::Q4_0 {
                                    return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() });
                                }
                                return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() });
                            }
                        } else {
                            let mut f = dequant::dequant_gguf_to_f32(t.ggml_type, bytes, n_in * n_out);
                            if !can_q || target_fmt == LinearFormat::F32 {
                                lr.apply_2d(weight_name, &mut f, n_out, n_in)?;
                                return Ok(GpuLinear { w: upload_f32(&f)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
                            }
                            lr.apply_diff_only(weight_name, &mut f)?;
                            let adapters = if let Some(pairs) = lr.extract_pairs(weight_name, n_out, n_in)? {
                                upload_lora_adapters(pairs)?
                            } else {
                                lr.apply_2d(weight_name, &mut f, n_out, n_in)?;
                                Vec::new()
                            };
                            let q8 = dequant::quantize_f32_rows_to_q(&f, false);
                            if target_fmt == LinearFormat::Q4_0 {
                                return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: adapters });
                            }
                            return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: adapters });
                        }
                    }
                }
                let nv_sc = Self::gguf_nvfp4_scale(g, weight_name, t.ggml_type);
                let (fmt, buf) = if !can_q || target_fmt == LinearFormat::F32 {
                    let mut f = dequant::dequant_gguf_to_f32(t.ggml_type, bytes, n_in * n_out);
                    if (nv_sc - 1.0).abs() > 1e-7 {
                        for v in &mut f {
                            *v *= nv_sc;
                        }
                    }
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
                    let mut q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                    dequant::scale_q8_0_in_place(&mut q8, nv_sc);
                    (LinearFormat::Q4_0, convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?)
                } else {
                    let mut q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                    dequant::scale_q8_0_in_place(&mut q8, nv_sc);
                    (LinearFormat::Q8_0, upload_bytes(&q8)?)
                };
                Ok(GpuLinear { w: buf, bias, fmt, n_out, n_in, lora: runtime_lora })
            }
            Self::Safetensors { st, mirai, lora, .. } => {
                let sh_st = self.tensor_shape(weight_name)?;
                let st_out = sh_st.first().copied().unwrap_or(1);
                let st_in: usize = if sh_st.len() >= 2 { sh_st[1..].iter().product() } else { 1 };
                let has_lora = lora.as_ref().map(|l| l.has_match(weight_name)).unwrap_or(false);
                let has_diff = lora.as_ref().map(|l| l.has_diff(weight_name)).unwrap_or(false);
                let use_runtime_st = has_lora && !has_diff && (st_in % 32) == 0 && !matches!(target_fmt, LinearFormat::F32 | LinearFormat::Bf16);
                let runtime_lora = if use_runtime_st {
                    if let Some(lr) = lora {
                        if let Some(pairs) = lr.extract_pairs(weight_name, st_out, st_in)? {
                            upload_lora_adapters(pairs)?
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                let merge_lora_f32 = has_lora && runtime_lora.is_empty();
                if !st.has_tensor(weight_name) {
                    if Self::has_packed_q4_st(st, weight_name) {
                        let (vals, n_out, n_in) = Self::decode_packed_q4_st(st, weight_name)?;
                        let can_q = (n_in % 32) == 0;
                        if target_fmt == LinearFormat::F32 || !can_q {
                            return Ok(GpuLinear { w: upload_f32(&vals)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: runtime_lora });
                        }
                        if target_fmt == LinearFormat::Bf16 {
                            let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
                            let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
                            return Ok(GpuLinear { w: upload_bytes(raw)?, bias, fmt: LinearFormat::Bf16, n_out, n_in, lora: runtime_lora });
                        }
                        let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                        if target_fmt == LinearFormat::Q4_0 {
                            return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                        }
                        return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: runtime_lora });
                    }
                    if let Some(m) = mirai {
                        if m.has_matrix(weight_name) {
                            return Ok(mirai::load_mirai_linear_gpu(st, m, weight_name, bias, target_fmt)?.with_lora(runtime_lora));
                        }
                    }
                    if exl3::has_exl3(st, weight_name) {
                        let allow_native = !(weight_name.ends_with("lm_head.weight")
                            || weight_name.ends_with("output.weight")
                            || weight_name.ends_with("embed_tokens.weight"));
                        return Ok(exl3::load_exl3_linear_gpu(st, weight_name, bias, target_fmt, allow_native)?.with_lora(runtime_lora));
                    }
                    if exl3::has_int8_w32(st, weight_name) {
                        return Ok(exl3::load_int8_w32_linear_gpu(st, weight_name, bias, target_fmt)?.with_lora(runtime_lora));
                    }
                }
                let (t, bytes) = st.tensor_bytes(weight_name)?;
                let prefix = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
                let has_comfy_scale = st.has_tensor(&format!("{prefix}.weight_scale"))
                    || st.has_tensor(&format!("{prefix}.scale_weight"))
                    || st.has_tensor(&format!("{prefix}.qscale_weight"));
                if merge_lora_f32 || ((t.dtype == "I8" || t.dtype == "F8_E4M3") && t.shape.len() == 2 && has_comfy_scale && !st.has_tensor(&format!("{prefix}.weight_scale_2"))) {
                    let sh = self.tensor_shape(weight_name)?;
                    let n_out = sh[0];
                    let n_in: usize = sh[1..].iter().product();
                    let mut vals = self.load_f32(weight_name)?;
                    let mut extra_lora = runtime_lora;
                    if !extra_lora.is_empty() {
                        if let Some(lr) = lora {
                            let mut no_lora_vals = dequant::decode_st_to_f32(&t.dtype, bytes);
                            if (t.dtype == "I8" || t.dtype == "F8_E4M3") && t.shape.len() == 2 && has_comfy_scale {
                                let _ = lr;
                                extra_lora.clear();
                            } else {
                                let _ = &mut no_lora_vals;
                            }
                        }
                    }
                    let _ = &mut vals;
                    let can_q = (n_in % 32) == 0;
                    if target_fmt == LinearFormat::F32 || !can_q {
                        return Ok(GpuLinear { w: upload_f32(&vals)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: extra_lora });
                    }
                    if target_fmt == LinearFormat::Bf16 {
                        let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
                        let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
                        return Ok(GpuLinear { w: upload_bytes(raw)?, bias, fmt: LinearFormat::Bf16, n_out, n_in, lora: extra_lora });
                    }
                    let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: extra_lora });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: extra_lora });
                }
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
                            return Ok(GpuLinear { w: upload_f32(&vals)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: runtime_lora });
                        }
                        let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                        if target_fmt == LinearFormat::Q4_0 {
                            return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                        }
                        return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: runtime_lora });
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
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: runtime_lora });
                }
                let qscale_key = format!("{prefix}.qscale_weight");
                if t.dtype == "U8" && st.has_tensor(&qscale_key) {
                    let (_, sc_b) = st.tensor_bytes(&qscale_key)?;
                    let n_out = t.shape[0];
                    let n_in = t.shape[1] * 2;
                    let vals = dequant::dequant_mxfp4_st_to_f32(bytes, sc_b, n_out, n_in);
                    let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: runtime_lora });
                }
                if t.dtype == "U8" && st.has_tensor(&scales_key) && !st.has_tensor(&biases_key) {
                    let (st_sc, sc_b) = st.tensor_bytes(&scales_key)?;
                    let n_out = t.shape[0];
                    let n_in = t.shape[1] * 2;
                    let vals = if st_sc.dtype == "F8_E4M3" {
                        dequant::dequant_nvfp4_st_to_f32(bytes, sc_b, 1.0, n_out, n_in)
                    } else {
                        dequant::dequant_mxfp4_st_to_f32(bytes, sc_b, n_out, n_in)
                    };
                    let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: runtime_lora });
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
                        return Ok(GpuLinear { w: upload_f32(&vals)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: runtime_lora });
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
                        return Ok(GpuLinear { w: buf, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: runtime_lora });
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
                        lora: runtime_lora,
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
                        lora: runtime_lora,
                    });
                }
                if t.dtype == "BF16" && target_fmt == LinearFormat::Q4_0 {
                    let buf = convert_bf16_host_to_gpu_q4(bytes, n_out, n_in)?;
                    return Ok(GpuLinear { w: buf, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                }
                let vals = dequant::decode_st_to_f32(&t.dtype, bytes);
                let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                if target_fmt == LinearFormat::Q4_0 {
                    let buf = convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?;
                    return Ok(GpuLinear { w: buf, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                }
                Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: runtime_lora })
            }
        }
    }

    pub fn load_linear_gpu_scaled(
        &self,
        weight_name: &str,
        bias_name: Option<&str>,
        target_fmt: LinearFormat,
        scale: f32,
    ) -> Result<GpuLinear> {
        if (scale - 1.0).abs() <= 1e-7 {
            return self.load_linear_gpu(weight_name, bias_name, target_fmt);
        }
        let bias = match bias_name {
            Some(bn) if self.has_tensor(bn) => {
                let mut b = self.load_f32(bn)?;
                for v in &mut b {
                    *v *= scale;
                }
                Some(upload_f32(&b)?)
            }
            _ => None,
        };
        let sh = self.tensor_shape(weight_name)?;
        let n_out = sh.first().copied().unwrap_or(1);
        let n_in: usize = if sh.len() >= 2 { sh[1..].iter().product() } else { 1 };
        let can_q = (n_in % 32) == 0;
        if let Self::Gguf(g, _, lora) = self {
            let has_lora = lora.as_ref().map(|l| l.has_match(weight_name)).unwrap_or(false);
            if !has_lora && can_q && matches!(target_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                let t = g.tensors.get(weight_name).ok_or_else(|| anyhow!("missing gguf weight {weight_name}"))?;
                let bytes = g.tensor_bytes(weight_name).ok_or_else(|| anyhow!("missing gguf bytes {weight_name}"))?;
                let nv_sc = Self::gguf_nvfp4_scale(g, weight_name, t.ggml_type);
                let mut q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                dequant::scale_q8_0_in_place(&mut q8, nv_sc * scale);
                if target_fmt == LinearFormat::Q4_0 {
                    return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() });
                }
                return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() });
            }
        }
        let mut vals = self.load_f32(weight_name)?;
        for v in &mut vals {
            *v *= scale;
        }
        if target_fmt == LinearFormat::F32 || !can_q {
            return Ok(GpuLinear { w: upload_f32(&vals)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
        }
        if target_fmt == LinearFormat::Bf16 {
            let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
            let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
            return Ok(GpuLinear { w: upload_bytes(raw)?, bias, fmt: LinearFormat::Bf16, n_out, n_in, lora: Vec::new() });
        }
        let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
        if target_fmt == LinearFormat::Q4_0 {
            return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() });
        }
        Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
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

    pub fn load_linear_row_perm(
        &self,
        weight_name: &str,
        bias_name: Option<&str>,
        target_fmt: LinearFormat,
        rows: &[usize],
    ) -> Result<GpuLinear> {
        let shape = self.tensor_shape(weight_name)?;
        if shape.len() < 2 {
            anyhow::bail!("expected 2D weight for {weight_name}, got {:?}", shape);
        }
        let full_out = shape[0];
        let n_in: usize = shape[1..].iter().product();
        let n_out = rows.len();
        if n_out == 0 || rows.iter().any(|&r| r >= full_out) {
            anyhow::bail!("invalid row_perm len={n_out} for {weight_name} ({full_out}x{n_in})");
        }
        let bias = match bias_name {
            Some(bn) if self.has_tensor(bn) => {
                let bvals = self.load_f32(bn)?;
                let mut sb = Vec::with_capacity(n_out);
                for &r in rows {
                    sb.push(bvals[r]);
                }
                Some(upload_f32(&sb)?)
            }
            _ => None,
        };
        let can_q = (n_in % 32) == 0;
        if !can_q || target_fmt == LinearFormat::F32 {
            let full = self.load_f32(weight_name)?;
            let mut out = Vec::with_capacity(n_out * n_in);
            for &r in rows {
                out.extend_from_slice(&full[r * n_in..(r + 1) * n_in]);
            }
            return Ok(GpuLinear { w: upload_f32(&out)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
        }
        let row_q8_bytes = (n_in / 32) * 34;
        let mut q8 = vec![0u8; n_out * row_q8_bytes];
        match self {
            Self::Gguf(g, _, lora) => {
                let t = g.tensors.get(weight_name).ok_or_else(|| anyhow!("missing gguf weight {weight_name}"))?;
                let bytes = g.tensor_bytes(weight_name).ok_or_else(|| anyhow!("missing gguf bytes {weight_name}"))?;
                let has_lora = lora.as_ref().map(|l| l.has_match(weight_name)).unwrap_or(false);
                if has_lora {
                    let mut full = dequant::dequant_gguf_to_f32(t.ggml_type, bytes, n_in * full_out);
                    if let Some(lr) = lora {
                        lr.apply_2d(weight_name, &mut full, full_out, n_in)?;
                    }
                    let mut perm_f32 = Vec::with_capacity(n_out * n_in);
                    for &r in rows {
                        perm_f32.extend_from_slice(&full[r * n_in..(r + 1) * n_in]);
                    }
                    q8 = dequant::quantize_f32_rows_to_q(&perm_f32, false);
                } else {
                    let nv_sc = Self::gguf_nvfp4_scale(g, weight_name, t.ggml_type);
                    let mut full_q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                    dequant::scale_q8_0_in_place(&mut full_q8, nv_sc);
                    for (di, &r) in rows.iter().enumerate() {
                        let src = &full_q8[r * row_q8_bytes..(r + 1) * row_q8_bytes];
                        q8[di * row_q8_bytes..(di + 1) * row_q8_bytes].copy_from_slice(src);
                    }
                }
            }
            Self::Safetensors { .. } => {
                let full = self.load_f32(weight_name)?;
                let mut perm_f32 = Vec::with_capacity(n_out * n_in);
                for &r in rows {
                    perm_f32.extend_from_slice(&full[r * n_in..(r + 1) * n_in]);
                }
                q8 = dequant::quantize_f32_rows_to_q(&perm_f32, false);
            }
        }
        if target_fmt == LinearFormat::Q4_0 {
            let buf = convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?;
            return Ok(GpuLinear { w: buf, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() });
        }
        Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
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
            Self::Gguf(g, _, lora) => {
                let any_lora = lora.as_ref().map(|l| weight_names.iter().any(|&wn| l.has_match(wn))).unwrap_or(false);
                if any_lora || !can_q || target_fmt == LinearFormat::F32 {
                    let mut all = Vec::with_capacity(n_pad * n_in);
                    for &wn in weight_names {
                        all.extend_from_slice(&self.load_f32(wn)?);
                    }
                    all.resize(n_pad * n_in, 0.0f32);
                    if !can_q || target_fmt == LinearFormat::F32 {
                        return Ok(GpuLinear { w: upload_f32(&all)?, bias: None, fmt: LinearFormat::F32, n_out: n_pad, n_in, lora: Vec::new() });
                    }
                    let q8 = dequant::quantize_f32_rows_to_q(&all, false);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_pad, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out: n_pad, n_in, lora: Vec::new() });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: n_pad, n_in, lora: Vec::new() });
                }
                let row_q8 = (n_in / 32) * 34;
                let mut all_q8 = Vec::with_capacity(n_pad * row_q8);
                for &wn in weight_names {
                    let t = g.tensors.get(wn).ok_or_else(|| anyhow!("missing gguf weight {wn}"))?;
                    let bytes = g.tensor_bytes(wn).ok_or_else(|| anyhow!("missing gguf bytes {wn}"))?;
                    let nv_sc = Self::gguf_nvfp4_scale(g, wn, t.ggml_type);
                    let mut part_q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                    dequant::scale_q8_0_in_place(&mut part_q8, nv_sc);
                    all_q8.extend_from_slice(&part_q8);
                }
                all_q8.resize(n_pad * row_q8, 0u8);
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&all_q8, n_pad, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out: n_pad, n_in, lora: Vec::new() })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&all_q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: n_pad, n_in, lora: Vec::new() })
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
                    return Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out: n_pad, n_in, lora: Vec::new() });
                }
                let mut all = Vec::with_capacity(n_pad * n_in);
                for &wn in weight_names {
                    all.extend_from_slice(&self.load_f32(wn)?);
                }
                all.resize(n_pad * n_in, 0.0f32);
                if !can_q || target_fmt == LinearFormat::F32 {
                    return Ok(GpuLinear { w: upload_f32(&all)?, bias: None, fmt: LinearFormat::F32, n_out: n_pad, n_in, lora: Vec::new() });
                }
                let q8 = dequant::quantize_f32_rows_to_q(&all, false);
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_pad, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out: n_pad, n_in, lora: Vec::new() })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: n_pad, n_in, lora: Vec::new() })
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
            Self::Gguf(g, _, lora) => {
                let any_lora = lora.as_ref().map(|l| weight_names.iter().any(|&wn| l.has_match(wn))).unwrap_or(false);
                if any_lora || !can_q || target_fmt == LinearFormat::F32 {
                    let mut all = Vec::with_capacity(n_out * n_in);
                    for &wn in weight_names {
                        all.extend_from_slice(&self.load_f32(wn)?);
                    }
                    if !can_q || target_fmt == LinearFormat::F32 {
                        return Ok(GpuLinear { w: upload_f32(&all)?, bias: None, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
                    }
                    let q8 = dequant::quantize_f32_rows_to_q(&all, false);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() });
                }
                let mut all_q8 = Vec::with_capacity(n_out * (n_in / 32) * 34);
                for &wn in weight_names {
                    let t = g.tensors.get(wn).ok_or_else(|| anyhow!("missing gguf weight {wn}"))?;
                    let bytes = g.tensor_bytes(wn).ok_or_else(|| anyhow!("missing gguf bytes {wn}"))?;
                    let nv_sc = Self::gguf_nvfp4_scale(g, wn, t.ggml_type);
                    let mut part_q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                    dequant::scale_q8_0_in_place(&mut part_q8, nv_sc);
                    all_q8.extend_from_slice(&part_q8);
                }
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&all_q8, n_out, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&all_q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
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
                    return Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() });
                }
                let mut all = Vec::with_capacity(n_out * n_in);
                for &wn in weight_names {
                    all.extend_from_slice(&self.load_f32(wn)?);
                }
                if !can_q || target_fmt == LinearFormat::F32 {
                    return Ok(GpuLinear { w: upload_f32(&all)?, bias: None, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
                }
                let q8 = dequant::quantize_f32_rows_to_q(&all, false);
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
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
            return Ok(GpuLinear { w: upload_f32(&vals)?, bias: None, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
        }
        if target_fmt == LinearFormat::Bf16 {
            let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
            let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
            return Ok(GpuLinear { w: upload_bytes(raw)?, bias: None, fmt: LinearFormat::Bf16, n_out, n_in, lora: Vec::new() });
        }
        let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
        if target_fmt == LinearFormat::Q4_0 {
            let buf = convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?;
            return Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() });
        }
        Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
    }

    pub fn load_linear_gpu_row_range(
        &self,
        weight_name: &str,
        row_start: usize,
        row_count: usize,
        target_fmt: LinearFormat,
    ) -> Result<GpuLinear> {
        let shape = self.tensor_shape(weight_name)?;
        if shape.len() < 2 {
            anyhow::bail!("tensor {weight_name} rank < 2");
        }
        let total_out = shape[0];
        let n_in = shape[1];
        if row_start + row_count > total_out {
            anyhow::bail!("row range {}..{} out of bounds for {} ({}x{})", row_start, row_start + row_count, weight_name, total_out, n_in);
        }
        let can_q = (n_in % 32) == 0;
        if let Self::Gguf(g, _, lora) = self {
            let has_lora = lora.as_ref().map(|l| l.has_match(weight_name)).unwrap_or(false);
            if !has_lora && can_q && target_fmt != LinearFormat::F32 && target_fmt != LinearFormat::Bf16 {
                let t = g.tensors.get(weight_name).ok_or_else(|| anyhow!("missing gguf weight {weight_name}"))?;
                let bytes = g.tensor_bytes(weight_name).ok_or_else(|| anyhow!("missing gguf bytes {weight_name}"))?;
                let (blk_e, blk_b) = rad_gguf::ggml_type_block(t.ggml_type);
                let row_bytes = (n_in.div_ceil(blk_e as usize)) * (blk_b as usize);
                let slice = &bytes[row_start * row_bytes..(row_start + row_count) * row_bytes];
                let q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, slice);
                if target_fmt == LinearFormat::Q4_0 {
                    let buf = convert_q8_host_to_gpu_q4(&q8, row_count, n_in)?;
                    return Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out: row_count, n_in, lora: Vec::new() });
                }
                return Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: row_count, n_in, lora: Vec::new() });
            }
        }
        let all = self.load_f32(weight_name)?;
        let vals = &all[row_start * n_in..(row_start + row_count) * n_in];
        if !can_q || target_fmt == LinearFormat::F32 {
            return Ok(GpuLinear { w: upload_f32(vals)?, bias: None, fmt: LinearFormat::F32, n_out: row_count, n_in, lora: Vec::new() });
        }
        if target_fmt == LinearFormat::Bf16 {
            let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
            let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
            return Ok(GpuLinear { w: upload_bytes(raw)?, bias: None, fmt: LinearFormat::Bf16, n_out: row_count, n_in, lora: Vec::new() });
        }
        let q8 = dequant::quantize_f32_rows_to_q(vals, false);
        if target_fmt == LinearFormat::Q4_0 {
            let buf = convert_q8_host_to_gpu_q4(&q8, row_count, n_in)?;
            return Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out: row_count, n_in, lora: Vec::new() });
        }
        Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: row_count, n_in, lora: Vec::new() })
    }

    pub fn load_gguf_experts_3d(&self, weight_name: &str, target_fmt: LinearFormat) -> Result<Vec<GpuLinear>> {
        match self {
            Self::Gguf(g, _, lora) => {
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
                let gg_lora = lora.as_ref().and_then(|l| l.first_gguf());
                let lora_meta = match gg_lora {
                    Some(lr) => lr.expert_slice_meta(weight_name, n_exp, n_out, n_in)?,
                    None => None,
                };
                let mut out = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let slice = &bytes[e * exp_bytes..(e + 1) * exp_bytes];
                    let (fmt, w) = if let (Some(lr), Some(ref lm)) = (gg_lora, &lora_meta) {
                        let mut f = dequant::dequant_gguf_to_f32(t.ggml_type, slice, n_in * n_out);
                        lr.apply_expert_3d(lm, e, &mut f, n_out, n_in);
                        let q8 = dequant::quantize_f32_rows_to_q(&f, false);
                        if target_fmt == LinearFormat::Q4_0 && (n_in % 32) == 0 {
                            (LinearFormat::Q4_0, convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?)
                        } else {
                            (LinearFormat::Q8_0, upload_bytes(&q8)?)
                        }
                    } else if target_fmt == LinearFormat::Q4_0 && t.ggml_type == 41 && (n_in % 128) == 0 {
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
                    out.push(GpuLinear { w, bias: None, fmt, n_out, n_in, lora: Vec::new() });
                }
                Ok(out)
            }
            Self::Safetensors { .. } => anyhow::bail!("load_gguf_experts_3d requires gguf"),
        }
    }

    pub fn load_gguf_experts_stacked(&self, weight_name: &str) -> Result<(DevBuf, usize, usize, usize)> {
        match self {
            Self::Gguf(g, _, lora) => {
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
                let gg_lora = lora.as_ref().and_then(|l| l.first_gguf());
                let lora_meta = match gg_lora {
                    Some(lr) => lr.expert_slice_meta(weight_name, n_exp, n_out, n_in)?,
                    None => None,
                };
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
                    let lr_ref = gg_lora;
                    let lm_ref = lora_meta.as_ref();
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
                                    let q8 = if let (Some(lr), Some(lm)) = (lr_ref, lm_ref) {
                                        let mut f = dequant::dequant_gguf_to_f32(ggml_ty, sl, n_in * n_out);
                                        lr.apply_expert_3d(lm, ei, &mut f, n_out, n_in);
                                        dequant::quantize_f32_rows_to_q(&f, false)
                                    } else {
                                        dequant::convert_gguf_to_q8_0(ggml_ty, sl)
                                    };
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

    pub fn try_load_gguf_experts_raw(&self, weight_name: &str) -> Result<Option<(DevBuf, usize, usize, usize, u32)>> {
        match self {
            Self::Gguf(g, _, lora) => {
                if lora.is_some() {
                    return Ok(None);
                }
                let t = match g.tensors.get(weight_name) {
                    Some(v) => v,
                    None => return Ok(None),
                };
                if t.n_dims < 3 {
                    return Ok(None);
                }
                let ok_ty = matches!(t.ggml_type, 10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 21 | 22 | 23 | 29);
                if !ok_ty {
                    return Ok(None);
                }
                let n_in = t.dims[0] as usize;
                let n_out = t.dims[1] as usize;
                let n_exp = t.dims[2] as usize;
                if (n_in & 255) != 0 || n_in > 4096 {
                    return Ok(None);
                }
                let (blk_e, blk_b) = rad_gguf::ggml_type_block(t.ggml_type);
                let total_bytes = (n_in * n_out / blk_e as usize) * blk_b as usize * n_exp;
                let bytes = match g.tensor_bytes(weight_name) {
                    Some(b) if b.len() >= total_bytes => b,
                    _ => return Ok(None),
                };
                let dst = dev_alloc(total_bytes.max(16))?;
                let chunk = 64usize << 20;
                let mut off = 0usize;
                while off < total_bytes {
                    let take = (total_bytes - off).min(chunk);
                    unsafe {
                        let rc = rad_hip::hipMemcpy(
                            (dst.ptr as *mut u8).add(off) as *mut core::ffi::c_void,
                            bytes[off..].as_ptr() as *const core::ffi::c_void,
                            take,
                            rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                        );
                        if rc != rad_hip::HIP_SUCCESS {
                            anyhow::bail!("raw gguf expert upload failed rc={rc}");
                        }
                    }
                    off += take;
                }
                Ok(Some((dst, n_exp, n_out, n_in, t.ggml_type)))
            }
            Self::Safetensors { .. } => Ok(None),
        }
    }

    pub fn load_safetensors_mlx_switch_one_q4(&self, prefix: &str) -> Result<(DevBuf, usize, usize, usize)> {
        let Self::Safetensors { st, .. } = self else {
            anyhow::bail!("load_safetensors_mlx_switch_one_q4 requires safetensors");
        };
        let wn = format!("{prefix}.weight");
        let sn = format!("{prefix}.scales");
        let bn = format!("{prefix}.biases");
        let (tw, bw) = st.tensor_bytes(&wn)?;
        let (ts, bs) = st.tensor_bytes(&sn)?;
        if tw.shape.len() != 3 {
            anyhow::bail!("expected 3D MLX switch weight for {wn}, got {:?} {}", tw.shape, tw.dtype);
        }
        if tw.dtype == "U8" && !st.has_tensor(&bn) {
            let n_exp = tw.shape[0];
            let n_out = tw.shape[1];
            let n_in = tw.shape[2] * 2;
            if (n_in & 31) != 0 {
                anyhow::bail!("MLX FP4 switch MoE {wn} n_in={n_in} not divisible by 32");
            }
            let is_nv = ts.dtype == "F8_E4M3";
            let exp_w_bytes = n_out * tw.shape[2];
            let exp_s_bytes = n_out * ts.shape[2];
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
                    while cur_e < end_e {
                        let take = (end_e - cur_e).min(per);
                        let (part, rest) = rem.split_at_mut(take * exp_q8_bytes);
                        rem = rest;
                        let start = cur_e;
                        cur_e += take;
                        sc.spawn(move || {
                            for i in 0..take {
                                let ei = start + i;
                                let w_sl = &bw[ei * exp_w_bytes..(ei + 1) * exp_w_bytes];
                                let s_sl = &bs[ei * exp_s_bytes..(ei + 1) * exp_s_bytes];
                                let f = if is_nv {
                                    dequant::dequant_nvfp4_st_to_f32(w_sl, s_sl, 1.0, n_out, n_in)
                                } else {
                                    dequant::dequant_mxfp4_st_to_f32(w_sl, s_sl, n_out, n_in)
                                };
                                let q8 = dequant::quantize_f32_rows_to_q(&f, false);
                                part[i * exp_q8_bytes..(i + 1) * exp_q8_bytes].copy_from_slice(&q8);
                            }
                        });
                    }
                });
                dev_copy_from(&mut tmp_q8, &host_q8[..cnt * exp_q8_bytes], None)?;
                unsafe {
                    let dp = (dst.ptr as *mut u8).add(e0 * exp_q4_bytes);
                    let rc = crate::ops::rad_q8_0_to_q4_0(std::ptr::null_mut(), tmp_q8.ptr as *const u8, dp, cnt * n_out, nblk as i32);
                    if rc != 0 {
                        anyhow::bail!("rad_q8_0_to_q4_0 failed for {wn} rc={rc}");
                    }
                    rad_hip::hipStreamSynchronize(std::ptr::null_mut());
                }
                e0 += cnt;
            }
            return Ok((dst, n_exp, n_out, n_in));
        }
        let (tb, bb) = st.tensor_bytes(&bn)?;
        if tw.dtype != "U32" {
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
            let active = &mut host_q8[..cnt * exp_q8_bytes];
            let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(cnt).max(1);
            let per = (cnt + n_thr - 1) / n_thr;
            std::thread::scope(|sc| {
                let mut rem = active;
                let mut cur_e = e0;
                let end_e = e0 + cnt;
                let sc_r = &scales_all;
                let bi_r = &biases_all;
                while cur_e < end_e {
                    let take = (end_e - cur_e).min(per);
                    let (part, rest) = rem.split_at_mut(take * exp_q8_bytes);
                    rem = rest;
                    let start = cur_e;
                    cur_e += take;
                    sc.spawn(move || {
                        for i in 0..take {
                            let ei = start + i;
                            let w_sl = &bw[ei * exp_w_bytes..(ei + 1) * exp_w_bytes];
                            let s_sl = &sc_r[ei * exp_s_elems..(ei + 1) * exp_s_elems];
                            let b_sl = &bi_r[ei * exp_s_elems..(ei + 1) * exp_s_elems];
                            let q8 = dequant::dequant_mlx_affine_to_q(w_sl, s_sl, b_sl, n_out, n_in, bits, gs, false);
                            part[i * exp_q8_bytes..(i + 1) * exp_q8_bytes].copy_from_slice(&q8);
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
                    anyhow::bail!("rad_q8_0_to_q4_0 failed for {wn} rc={rc}");
                }
                rad_hip::hipStreamSynchronize(std::ptr::null_mut());
            }
            e0 += cnt;
        }
        Ok((dst, n_exp, n_out, n_in))
    }

    pub fn load_safetensors_mlx_switch_moe_q4(
        &self,
        gate_prefix: &str,
        up_prefix: &str,
        down_prefix: &str,
    ) -> Result<(DevBuf, DevBuf, DevBuf, usize, usize, usize)> {
        let (dst_g, n_exp, n_ff, n_embd) = self.load_safetensors_mlx_switch_one_q4(gate_prefix)?;
        let (dst_u, _, _, _) = self.load_safetensors_mlx_switch_one_q4(up_prefix)?;
        let (dst_d, _, _, _) = self.load_safetensors_mlx_switch_one_q4(down_prefix)?;
        Ok((dst_g, dst_u, dst_d, n_exp, n_ff, n_embd))
    }

    pub fn load_safetensors_experts_unfused_q4(
        &self,
        experts_prefix: &str,
        n_exp: usize,
    ) -> Result<(DevBuf, DevBuf, DevBuf, usize, usize, usize)> {
        let Self::Safetensors { st, .. } = self else {
            anyhow::bail!("load_safetensors_experts_unfused_q4 requires safetensors");
        };
        let load_proj = |proj: &str| -> Result<(DevBuf, usize, usize)> {
            let first_name = format!("{experts_prefix}.0.{proj}.weight");
            let sh = self.tensor_shape(&first_name)?;
            let n_out = sh[0];
            let n_in = sh[1];
            if (n_in & 31) != 0 {
                anyhow::bail!("unfused expert {first_name} n_in={n_in} not divisible by 32");
            }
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
                    while cur_e < end_e {
                        let take = (end_e - cur_e).min(per);
                        let (part, rest) = rem.split_at_mut(take * exp_q8_bytes);
                        rem = rest;
                        let start = cur_e;
                        cur_e += take;
                        sc.spawn(move || -> Result<()> {
                            for i in 0..take {
                                let ei = start + i;
                                let pref = format!("{experts_prefix}.{ei}.{proj}");
                                let wn = format!("{pref}.weight");
                                let q8 = if !st.has_tensor(&wn) && exl3::has_exl3(st, &wn) {
                                    exl3::decode_exl3_matrix_q8_0(st, &wn)?.0
                                } else {
                                    let (t, bytes) = st.tensor_bytes(&wn)?;
                                    if t.dtype == "U8" && st.has_tensor(&format!("{pref}.weight_scale")) && st.has_tensor(&format!("{pref}.weight_scale_2")) {
                                        let (_, s1_b) = st.tensor_bytes(&format!("{pref}.weight_scale"))?;
                                        let (s2_t, s2_b) = st.tensor_bytes(&format!("{pref}.weight_scale_2"))?;
                                        let s2 = dequant::decode_st_to_f32(&s2_t.dtype, s2_b).first().copied().unwrap_or(1.0);
                                        let f = dequant::dequant_nvfp4_st_to_f32(bytes, s1_b, s2, n_out, n_in);
                                        dequant::quantize_f32_rows_to_q(&f, false)
                                    } else if t.dtype == "F8_E4M3" && st.has_tensor(&format!("{pref}.weight_scale_inv")) {
                                        let (st_sc, sc_b) = st.tensor_bytes(&format!("{pref}.weight_scale_inv"))?;
                                        let sc_v = dequant::decode_st_to_f32(&st_sc.dtype, sc_b);
                                        let sr = st_sc.shape.first().copied().unwrap_or(1).max(1);
                                        let sc_c = st_sc.shape.get(1).copied().unwrap_or(1).max(1);
                                        let blk_r = (n_out + sr - 1) / sr;
                                        let blk_c = (n_in + sc_c - 1) / sc_c;
                                        let f = dequant::dequant_fp8_block_to_f32(bytes, &sc_v, n_out, n_in, blk_r, blk_c);
                                        dequant::quantize_f32_rows_to_q(&f, false)
                                    } else if t.dtype == "U32" && st.has_tensor(&format!("{pref}.scales")) && st.has_tensor(&format!("{pref}.biases")) {
                                        let (ts, bs) = st.tensor_bytes(&format!("{pref}.scales"))?;
                                        let (tb, bb) = st.tensor_bytes(&format!("{pref}.biases"))?;
                                        let sc_v = dequant::decode_st_to_f32(&ts.dtype, bs);
                                        let bi_v = dequant::decode_st_to_f32(&tb.dtype, bb);
                                        let (bits, def_gs) = self.mlx_quant_for(&wn);
                                        let s_cols = ts.shape.last().copied().unwrap_or(0);
                                        let gs = if s_cols > 0 { n_in / s_cols } else { def_gs };
                                        dequant::dequant_mlx_affine_to_q(bytes, &sc_v, &bi_v, n_out, n_in, bits, gs, false)
                                    } else {
                                        let f = dequant::decode_st_to_f32(&t.dtype, bytes);
                                        dequant::quantize_f32_rows_to_q(&f, false)
                                    }
                                };
                                part[i * exp_q8_bytes..(i + 1) * exp_q8_bytes].copy_from_slice(&q8);
                            }
                            Ok(())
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
                        anyhow::bail!("rad_q8_0_to_q4_0 unfused failed for {experts_prefix}.{proj} rc={rc}");
                    }
                    rad_hip::hipStreamSynchronize(std::ptr::null_mut());
                }
                e0 += cnt;
            }
            Ok((dst, n_out, n_in))
        };
        let (dst_g, n_ff, n_embd) = load_proj("gate_proj")?;
        let (dst_u, _, _) = load_proj("up_proj")?;
        let (dst_d, _, _) = load_proj("down_proj")?;
        Ok((dst_g, dst_u, dst_d, n_exp, n_ff, n_embd))
    }

    pub fn load_safetensors_experts_unfused_exl3_i8(
        &self,
        experts_prefix: &str,
        n_exp: usize,
    ) -> Result<(DevBuf, DevBuf, DevBuf, (i32, i32, i32), usize, usize, usize)> {
        let Self::Safetensors { st, .. } = self else {
            anyhow::bail!("load_safetensors_experts_unfused_exl3_i8 requires safetensors");
        };
        exl3::load_experts_unfused_exl3_i8(st, experts_prefix, n_exp)
    }

    pub fn is_native_exl3_i8_weight(&self, name: &str) -> bool {
        match self {
            Self::Safetensors { st, .. } => exl3::is_native_exl3_i8(st, name),
            Self::Gguf(_, _, _) => false,
        }
    }

    pub fn load_safetensors_experts_unfused_nvfp4(
        &self,
        experts_prefix: &str,
        n_exp: usize,
    ) -> Result<(DevBuf, DevBuf, DevBuf, DevBuf, DevBuf, DevBuf, usize, usize, usize)> {
        self.load_safetensors_experts_unfused_nvfp4_range(experts_prefix, 0, n_exp)
    }

    pub fn load_safetensors_experts_unfused_nvfp4_range(
        &self,
        experts_prefix: &str,
        exp_start: usize,
        exp_count: usize,
    ) -> Result<(DevBuf, DevBuf, DevBuf, DevBuf, DevBuf, DevBuf, usize, usize, usize)> {
        let st = match self {
            Self::Safetensors { st, .. } => st,
            _ => anyhow::bail!("load_safetensors_experts_unfused_nvfp4 requires safetensors"),
        };
        let n_exp = exp_count;
        let load_proj = |proj: &str| -> Result<(DevBuf, DevBuf, usize, usize)> {
            let p0 = format!("{experts_prefix}.{exp_start}.{proj}");
            let (t0, _) = st.tensor_bytes(&format!("{p0}.weight"))?;
            let n_out = t0.shape[0];
            let n_in = t0.shape[1] * 2;
            let q_row = n_in / 2;
            let s_row = n_in / 16;
            let rbytes = q_row + ((s_row + 15) & !15);
            let ebytes = n_out * rbytes;
            let mut host_w = vec![0u8; n_exp * ebytes];
            let mut host_s2 = vec![1.0f32; n_exp];
            let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(n_exp).max(1);
            let per = (n_exp + n_thr - 1) / n_thr;
            std::thread::scope(|sc| {
                let mut rem_w = host_w.as_mut_slice();
                let mut rem_s2 = host_s2.as_mut_slice();
                let mut cur = 0usize;
                while cur < n_exp {
                    let take = (n_exp - cur).min(per);
                    let (pw, rw) = rem_w.split_at_mut(take * ebytes);
                    let (ps, rs) = rem_s2.split_at_mut(take);
                    rem_w = rw;
                    rem_s2 = rs;
                    let start = cur;
                    cur += take;
                    sc.spawn(move || -> Result<()> {
                        for i in 0..take {
                            let ei = exp_start + start + i;
                            let pref = format!("{experts_prefix}.{ei}.{proj}");
                            let (_, wb) = st.tensor_bytes(&format!("{pref}.weight"))?;
                            let (_, s1b) = st.tensor_bytes(&format!("{pref}.weight_scale"))?;
                            let (s2t, s2b) = st.tensor_bytes(&format!("{pref}.weight_scale_2"))?;
                            ps[i] = dequant::decode_st_to_f32(&s2t.dtype, s2b).first().copied().unwrap_or(1.0);
                            let dst_e = &mut pw[i * ebytes..(i + 1) * ebytes];
                            for r in 0..n_out {
                                let dr = &mut dst_e[r * rbytes..(r + 1) * rbytes];
                                dr[..q_row].copy_from_slice(&wb[r * q_row..(r + 1) * q_row]);
                                dr[q_row..q_row + s_row].copy_from_slice(&s1b[r * s_row..(r + 1) * s_row]);
                            }
                        }
                        Ok(())
                    });
                }
            });
            let mut dst = dev_alloc((n_exp * ebytes).max(16))?;
            dev_copy_from(&mut dst, &host_w, None)?;
            let dst_s2 = upload_f32(&host_s2)?;
            Ok((dst, dst_s2, n_out, n_in))
        };
        let (dg, sg, n_ff, n_embd) = load_proj("gate_proj")?;
        let (du, su, _, _) = load_proj("up_proj")?;
        let (dd, sd, _, _) = load_proj("down_proj")?;
        Ok((dg, du, dd, sg, su, sd, n_exp, n_ff, n_embd))
    }

    pub fn load_safetensors_experts_stacked_q4(
        &self,
        gate_up_name: &str,
        down_name: &str,
    ) -> Result<(DevBuf, DevBuf, DevBuf, usize, usize, usize)> {
        let Self::Safetensors { st, mirai, .. } = self else {
            anyhow::bail!("load_safetensors_experts_stacked_q4 requires safetensors");
        };
        if !st.has_tensor(gate_up_name) {
            if let Some(m) = mirai {
                if m.has_matrix(gate_up_name) && m.has_matrix(down_name) {
                    return mirai::load_mirai_experts_stacked_q4(st, m, gate_up_name, down_name);
                }
            }
        }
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

fn apply_convrot_hadamard_rows(data: &mut [f32], n_out: usize, n_in: usize, group_size: usize) {
    if group_size < 4 || !group_size.is_power_of_two() || (group_size.trailing_zeros() & 1) != 0 || (n_in % group_size) != 0 || data.len() < n_out * n_in {
        return;
    }
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).max(1);
    let rows_per = (n_out + n_thr - 1) / n_thr;
    std::thread::scope(|sc| {
        for chunk in data[..n_out * n_in].chunks_mut(rows_per * n_in) {
            sc.spawn(move || {
                for row in chunk.chunks_exact_mut(n_in) {
                    for grp in row.chunks_exact_mut(group_size) {
                        let mut stride = 1usize;
                        while stride < group_size {
                            let step = stride * 4;
                            let mut i = 0usize;
                            while i < group_size {
                                for j in 0..stride {
                                    let p = i + j;
                                    let a = grp[p];
                                    let b = grp[p + stride];
                                    let c = grp[p + 2 * stride];
                                    let d = grp[p + 3 * stride];
                                    let s = a + b + c + d;
                                    grp[p] = 0.5 * (s - 2.0 * d);
                                    grp[p + stride] = 0.5 * (s - 2.0 * c);
                                    grp[p + 2 * stride] = 0.5 * (s - 2.0 * b);
                                    grp[p + 3 * stride] = 0.5 * (s - 2.0 * a);
                                }
                                i += step;
                            }
                            stride = step;
                        }
                    }
                }
            });
        }
    });
}
