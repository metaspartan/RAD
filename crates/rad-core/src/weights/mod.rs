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
pub mod radfile;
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

#[derive(Clone)]
pub struct GenesisRotation {
    pub bloque: usize,
    pub signos: Vec<f32>,
    pub had_entrada: Vec<(String, usize)>,
    pub bloque_down: usize,
    pub post_gain_before_rotation: bool,
    pub cabeza_nativa: bool,
}

impl GenesisRotation {
    pub fn from_config(config: &serde_json::Value) -> Option<Self> {
        let gr = config.get("genesis_rotacion")?;
        let bloque = gr.get("bloque").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
        if bloque == 0 || !bloque.is_power_of_two() {
            return None;
        }
        let signos: Vec<f32> = gr
            .get("signos")
            .and_then(|v| v.as_array())?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        if signos.is_empty() || (signos.len() % bloque) != 0 {
            return None;
        }
        let mut had_entrada = Vec::new();
        if let Some(obj) = gr.get("had_entrada").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(b) = v.as_u64() {
                    let bs = b as usize;
                    if bs > 1 && bs.is_power_of_two() {
                        had_entrada.push((k.clone(), bs));
                    }
                }
            }
        }
        let bloque_down = gr.get("bloque_down").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let post_gain_before_rotation = gr
            .get("post_gain_before_rotation")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let cabeza_nativa = gr
            .get("cabeza")
            .and_then(|v| v.as_str())
            .map(|s| s == "nativa")
            .unwrap_or(false);
        Some(Self {
            bloque,
            signos,
            had_entrada,
            bloque_down,
            post_gain_before_rotation,
            cabeza_nativa,
        })
    }

    fn unrotate_rows(&self, data: &mut [f32], n_out: usize, n_in: usize) {
        let width = self.signos.len();
        if width == 0 || (n_in % width) != 0 || data.len() < n_out * n_in {
            return;
        }
        let bloque = self.bloque;
        let signos = &self.signos;
        let n_thr = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
            .max(1);
        let rows_per = (n_out + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            for chunk in data[..n_out * n_in].chunks_mut(rows_per * n_in) {
                sc.spawn(move || {
                    for row in chunk.chunks_exact_mut(n_in) {
                        for seg in row.chunks_exact_mut(width) {
                            for blk in seg.chunks_exact_mut(bloque) {
                                dequant::fwht_pow2_inplace(blk);
                            }
                            for (v, &s) in seg.iter_mut().zip(signos.iter()) {
                                *v *= s;
                            }
                        }
                    }
                });
            }
        });
    }

    fn hadamard_rows(data: &mut [f32], n_out: usize, n_in: usize, block: usize) {
        if block <= 1 || !block.is_power_of_two() || (n_in % block) != 0 || data.len() < n_out * n_in {
            return;
        }
        let n_thr = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
            .max(1);
        let rows_per = (n_out + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            for chunk in data[..n_out * n_in].chunks_mut(rows_per * n_in) {
                sc.spawn(move || {
                    for row in chunk.chunks_exact_mut(n_in) {
                        for blk in row.chunks_exact_mut(block) {
                            dequant::fwht_pow2_inplace(blk);
                        }
                    }
                });
            }
        });
    }

    fn unrotate_cols(&self, data: &mut [f32], n_out: usize, n_in: usize) {
        let width = self.signos.len();
        if width == 0 || n_out != width || data.len() < n_out * n_in {
            return;
        }
        let bloque = self.bloque;
        let signos = &self.signos;
        let mut col = vec![0.0f32; n_out];
        for c in 0..n_in {
            for r in 0..n_out {
                col[r] = data[r * n_in + c];
            }
            for blk in col.chunks_exact_mut(bloque) {
                dequant::fwht_pow2_inplace(blk);
            }
            for r in 0..n_out {
                data[r * n_in + c] = col[r] * signos[r];
            }
        }
    }

    pub fn apply_to_weight(&self, name: &str, data: &mut [f32], n_out: usize, n_in: usize) {
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        if prefix.ends_with("embed_tokens") {
            self.unrotate_rows(data, n_out, n_in);
            return;
        }
        if prefix == "fc" {
            self.unrotate_rows(data, n_out, n_in);
            return;
        }
        if prefix.ends_with("lm_head") || prefix == "output" {
            if !self.cabeza_nativa {
                self.unrotate_rows(data, n_out, n_in);
            }
            return;
        }
        if prefix.ends_with("vision_projection") || prefix.ends_with("visual.merger.linear_fc2") {
            self.unrotate_cols(data, n_out, n_in);
            return;
        }
        if prefix.contains("vision_tower") || prefix.contains("vision_adapter") {
            return;
        }
        let leaf = prefix.rsplit('.').next().unwrap_or(prefix);
        let mut handled_row_had = false;
        for (pat, blk) in &self.had_entrada {
            if prefix.ends_with(pat.as_str()) {
                Self::hadamard_rows(data, n_out, n_in, *blk);
                handled_row_had = true;
                break;
            }
        }
        if leaf == "down_proj" {
            if self.bloque_down > 1 && self.bloque_down.is_power_of_two() {
                Self::hadamard_rows(data, n_out, n_in, self.bloque_down);
            }
            if !self.post_gain_before_rotation {
                self.unrotate_cols(data, n_out, n_in);
            }
            return;
        }
        if leaf == "o_proj" || leaf == "out_proj" || handled_row_had {
            if !self.post_gain_before_rotation {
                self.unrotate_cols(data, n_out, n_in);
            }
            return;
        }
        if matches!(
            leaf,
            "q_proj" | "k_proj" | "v_proj" | "gate_proj" | "up_proj" | "in_proj_qkv" | "in_proj_z" | "in_proj_a" | "in_proj_b"
        ) {
            self.unrotate_rows(data, n_out, n_in);
        }
    }
}

pub enum WeightSource {
    Gguf(GgufFile, PathBuf, Option<LoraStack>),
    Rad(radfile::RadFile, PathBuf, Option<LoraStack>),
    Safetensors {
        st: ShardedSafetensors,
        config: serde_json::Value,
        jang_config: serde_json::Value,
        mirai: Option<mirai::MiraiTrellisIndex>,
        tfq: Option<tfq::TfqIndex>,
        genesis_rot: Option<GenesisRotation>,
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
            if ext.eq_ignore_ascii_case("rad") || radfile::is_rad_file(path) {
                let r = radfile::RadFile::open(path)?;
                return Ok(Self::Rad(r, path.to_path_buf(), lora_opt));
            }
        } else if path.is_dir() {
            let mut has_st = false;
            let mut ggufs: Vec<PathBuf> = Vec::new();
            let mut rads: Vec<PathBuf> = Vec::new();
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
                        } else if ext.eq_ignore_ascii_case("rad") {
                            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                            if !fname.contains("mmproj") && !fname.contains("lora") {
                                rads.push(p);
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
            if !has_st && !rads.is_empty() {
                rads.sort();
                let r = radfile::RadFile::open(&rads[0])?;
                return Ok(Self::Rad(r, rads[0].clone(), lora_opt));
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
        let genesis_rot = GenesisRotation::from_config(&config);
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
        Ok(Self::Safetensors { st, config, jang_config, mirai, tfq, genesis_rot, mlx_bits, mlx_group_size, lora: lora_opt })
    }

    pub fn tfq_index(&self) -> Option<&tfq::TfqIndex> {
        match self {
            Self::Safetensors { tfq, .. } => tfq.as_ref(),
            Self::Gguf(_, _, _) | Self::Rad(_, _, _) => None,
        }
    }

    pub fn is_gguf(&self) -> bool {
        matches!(self, Self::Gguf(_, _, _) | Self::Rad(_, _, _))
    }

    pub fn is_rad(&self) -> bool {
        matches!(self, Self::Rad(_, _, _))
    }

    pub fn as_rad(&self) -> Option<&radfile::RadFile> {
        match self {
            Self::Rad(r, _, _) => Some(r),
            _ => None,
        }
    }

    pub fn base_dir(&self) -> &Path {
        match self {
            Self::Gguf(_, p, _) | Self::Rad(_, p, _) => p.parent().unwrap_or(Path::new(".")),
            Self::Safetensors { st, .. } => &st.dir,
        }
    }

    pub fn file_name_hint(&self) -> Option<&str> {
        match self {
            Self::Gguf(_, p, _) | Self::Rad(_, p, _) => p.file_name().and_then(|s| s.to_str()),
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
            Self::Gguf(_, _, _) | Self::Rad(_, _, _) => false,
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
        let pk = format!("{prefix}.weight_packed");
        let Ok((tp, _)) = st.tensor_bytes(&pk) else {
            return false;
        };
        tp.dtype == "U8"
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

    fn decode_packed_q4_st_q8_0(st: &ShardedSafetensors, name: &str, extra_scale: f32) -> Result<(Vec<u8>, usize, usize)> {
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
        let q8 = dequant::dequant_fractional_q4_to_q8_0(pb, &scales, &offsets, rows, cols, gs, is_min, extra_scale);
        Ok((q8, rows, cols))
    }

    fn quant_cfg_obj(config: &serde_json::Value) -> Option<&serde_json::Value> {
        config
            .get("quantization_config")
            .or_else(|| config.get("quantization"))
            .or_else(|| {
                config
                    .get("text_config")
                    .and_then(|tc| tc.get("quantization_config").or_else(|| tc.get("quantization")))
            })
    }

    fn compressed_default_bits_gs(config: &serde_json::Value) -> (usize, usize) {
        let Some(q) = Self::quant_cfg_obj(config) else {
            return (4, 128);
        };
        if let Some(cgs) = q.get("config_groups").and_then(|v| v.as_object()) {
            for grp in cgs.values() {
                if let Some(w) = grp.get("weights").and_then(|v| v.as_object()) {
                    let bits = w.get("num_bits").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
                    let gs = w.get("group_size").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
                    return (bits.clamp(1, 8), gs.max(1));
                }
            }
        }
        let bits = q.get("bits").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
        let gs = q.get("group_size").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        (bits.clamp(1, 8), gs.max(1))
    }

    fn read_st_i64_vec(st: &ShardedSafetensors, name: &str) -> Result<Vec<i64>> {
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
            "U32" => Ok(bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
                .collect()),
            other => anyhow::bail!("unsupported integer dtype {other} for {name}"),
        }
    }

    fn read_st_i32_vec(st: &ShardedSafetensors, name: &str) -> Result<Vec<i32>> {
        let (t, bytes) = st.tensor_bytes(name)?;
        match t.dtype.as_str() {
            "I32" => Ok(bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            "I64" => Ok(bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as i32)
                .collect()),
            "U32" => Ok(bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i32)
                .collect()),
            other => anyhow::bail!("unsupported index dtype {other} for {name}"),
        }
    }

    fn has_compressed_packed_st(st: &ShardedSafetensors, name: &str) -> bool {
        let Some(prefix) = name.strip_suffix(".weight") else {
            return false;
        };
        let pk = format!("{prefix}.weight_packed");
        let Ok((tp, _)) = st.tensor_bytes(&pk) else {
            return false;
        };
        (tp.dtype == "I32" || tp.dtype == "U32")
            && tp.shape.len() == 2
            && st.has_tensor(&format!("{prefix}.weight_scale"))
    }

    fn compressed_packed_meta(
        st: &ShardedSafetensors,
        config: &serde_json::Value,
        name: &str,
    ) -> Result<(usize, usize, usize)> {
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let (tp, _) = st.tensor_bytes(&format!("{prefix}.weight_packed"))?;
        let shape_key = format!("{prefix}.weight_shape");
        if st.has_tensor(&shape_key) {
            let sv = Self::read_st_i64_vec(st, &shape_key)?;
            if sv.len() >= 2 && sv[0] > 0 && sv[1] > 0 {
                let rows = sv[0] as usize;
                let cols = sv[1] as usize;
                let pcols = tp.shape[1].max(1);
                let pf = ((cols + pcols - 1) / pcols).clamp(1, 32);
                let bits = (32 / pf).clamp(1, 8);
                return Ok((rows, cols, bits));
            }
        }
        let (def_bits, _) = Self::compressed_default_bits_gs(config);
        let pf = (32 / def_bits.max(1)).max(1);
        Ok((tp.shape[0], tp.shape[1] * pf, def_bits))
    }

    fn decode_compressed_packed_st(
        st: &ShardedSafetensors,
        config: &serde_json::Value,
        name: &str,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let (_, pb) = st.tensor_bytes(&format!("{prefix}.weight_packed"))?;
        let (ts, sb) = st.tensor_bytes(&format!("{prefix}.weight_scale"))?;
        let (rows, cols, bits) = Self::compressed_packed_meta(st, config, name)?;
        let (_, def_gs) = Self::compressed_default_bits_gs(config);
        let scales = dequant::decode_st_to_f32(&ts.dtype, sb);
        let (sc_rows, sc_cols) = if ts.shape.len() >= 2 {
            (ts.shape[0].max(1), ts.shape[1].max(1))
        } else if ts.shape.len() == 1 {
            if ts.shape[0] == rows {
                (rows, 1)
            } else {
                (1, ts.shape[0].max(1))
            }
        } else {
            (1, 1)
        };
        let gs = if sc_cols > 1 {
            (cols + sc_cols - 1) / sc_cols
        } else if sc_cols == 1 {
            cols.max(1)
        } else {
            def_gs
        };
        let g_idx_vec = if st.has_tensor(&format!("{prefix}.weight_g_idx")) {
            Some(Self::read_st_i32_vec(st, &format!("{prefix}.weight_g_idx"))?)
        } else if st.has_tensor(&format!("{prefix}.g_idx")) {
            Some(Self::read_st_i32_vec(st, &format!("{prefix}.g_idx"))?)
        } else {
            None
        };
        let pack_factor = 32 / bits.max(1);
        let zp_key = format!("{prefix}.weight_zero_point");
        let zp_f32_holder: Vec<f32>;
        let zp = if st.has_tensor(&zp_key) {
            let (tz, zb) = st.tensor_bytes(&zp_key)?;
            if tz.dtype == "I32" || tz.dtype == "U32" {
                if tz.shape.len() == 2 && tz.shape[0] == rows && tz.shape[1] == sc_cols {
                    zp_f32_holder = Self::read_st_i32_vec(st, &zp_key)?.into_iter().map(|v| v as f32).collect();
                    dequant::CompressedZp::Float(&zp_f32_holder, rows, sc_cols)
                } else if tz.shape.len() == 2
                    && tz.shape[1] == sc_cols
                    && tz.shape[0] < rows
                    && tz.shape[0] * pack_factor >= rows
                {
                    dequant::CompressedZp::PackedDim0(zb, sc_cols)
                } else if tz.shape.len() == 2
                    && tz.shape[0] == rows
                    && tz.shape[1] < sc_cols
                    && tz.shape[1] * pack_factor >= sc_cols
                {
                    dequant::CompressedZp::PackedDim1(zb, tz.shape[1])
                } else if tz.shape.len() == 1 && tz.shape[0] < rows && tz.shape[0] * pack_factor >= rows {
                    dequant::CompressedZp::PackedDim0(zb, 1)
                } else {
                    zp_f32_holder = Self::read_st_i32_vec(st, &zp_key)?.into_iter().map(|v| v as f32).collect();
                    let zr = tz.shape.first().copied().unwrap_or(1).max(1);
                    let zc = tz.shape.get(1).copied().unwrap_or(1).max(1);
                    dequant::CompressedZp::Float(&zp_f32_holder, zr, zc)
                }
            } else {
                zp_f32_holder = dequant::decode_st_to_f32(&tz.dtype, zb);
                let (zr, zc) = if tz.shape.len() >= 2 {
                    (tz.shape[0].max(1), tz.shape[1].max(1))
                } else if tz.shape.len() == 1 && tz.shape[0] == rows {
                    (rows, 1)
                } else {
                    (1, tz.shape.first().copied().unwrap_or(1).max(1))
                };
                dequant::CompressedZp::Float(&zp_f32_holder, zr, zc)
            }
        } else {
            dequant::CompressedZp::Symmetric((1u32 << (bits - 1)) as f32)
        };
        let vals = dequant::dequant_compressed_packed_to_f32(
            pb,
            &scales,
            sc_rows,
            sc_cols,
            zp,
            g_idx_vec.as_deref(),
            rows,
            cols,
            bits,
            gs,
        );
        Ok((vals, rows, cols))
    }

    fn has_gptq_awq_st(st: &ShardedSafetensors, name: &str) -> bool {
        let Some(prefix) = name.strip_suffix(".weight") else {
            return false;
        };
        let qk = format!("{prefix}.qweight");
        let Ok((tq, _)) = st.tensor_bytes(&qk) else {
            return false;
        };
        (tq.dtype == "I32" || tq.dtype == "U32")
            && tq.shape.len() == 2
            && st.has_tensor(&format!("{prefix}.scales"))
    }

    fn gptq_awq_meta(
        st: &ShardedSafetensors,
        config: &serde_json::Value,
        name: &str,
    ) -> Result<(usize, usize, usize, usize, u8, u32)> {
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let (tq, _) = st.tensor_bytes(&format!("{prefix}.qweight"))?;
        let (ts, _) = st.tensor_bytes(&format!("{prefix}.scales"))?;
        let q = Self::quant_cfg_obj(config);
        let qm = q
            .and_then(|o| o.get("quant_method"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ver = q
            .and_then(|o| o.get("version"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ckpt_fmt = q
            .and_then(|o| o.get("checkpoint_format"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let bits = q.and_then(|o| o.get("bits")).and_then(|v| v.as_u64()).unwrap_or(4).clamp(1, 8) as usize;
        let def_gs = q.and_then(|o| o.get("group_size")).and_then(|v| v.as_u64()).unwrap_or(128).max(1) as usize;
        let pack_factor = 32 / bits;
        let is_gemv = qm == "awq" && ver == "gemv";
        let is_awq_gemm = !is_gemv
            && (qm == "awq"
                || (ts.shape.len() == 2 && tq.shape[1] * pack_factor == ts.shape[1]));
        if is_gemv {
            let n_out = tq.shape[0];
            let n_in = tq.shape[1] * pack_factor;
            let ng = ts.shape.get(1).copied().unwrap_or(1).max(1);
            let gs = (n_in + ng - 1) / ng;
            Ok((n_out, n_in, bits, gs, 2, 0))
        } else if is_awq_gemm {
            let n_in = tq.shape[0];
            let n_out = tq.shape[1] * pack_factor;
            let ng = ts.shape.first().copied().unwrap_or(1).max(1);
            let gs = if ng > 0 { (n_in + ng - 1) / ng } else { def_gs };
            Ok((n_out, n_in, bits, gs, 1, 0))
        } else {
            let n_in = tq.shape[0] * pack_factor;
            let n_out = tq.shape[1];
            let ng = ts.shape.first().copied().unwrap_or(1).max(1);
            let gs = if ng > 0 { (n_in + ng - 1) / ng } else { def_gs };
            let zp_add = if ckpt_fmt == "gptq_v2" || ckpt_fmt == "gptq-v2" { 0u32 } else { 1u32 };
            Ok((n_out, n_in, bits, gs, 0, zp_add))
        }
    }

    fn decode_gptq_awq_st(
        st: &ShardedSafetensors,
        config: &serde_json::Value,
        name: &str,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let (_, qb) = st.tensor_bytes(&format!("{prefix}.qweight"))?;
        let (ts, sb) = st.tensor_bytes(&format!("{prefix}.scales"))?;
        let scales = dequant::decode_st_to_f32(&ts.dtype, sb);
        let (n_out, n_in, bits, gs, mode, zp_add) = Self::gptq_awq_meta(st, config, name)?;
        let qz_key = format!("{prefix}.qzeros");
        let qzeros = if st.has_tensor(&qz_key) {
            Some(st.tensor_bytes(&qz_key)?.1)
        } else {
            None
        };
        let vals = if mode == 1 {
            dequant::dequant_autoawq_gemm_to_f32(qb, &scales, qzeros, n_out, n_in, bits, gs)
        } else if mode == 2 {
            let sc_cols = ts.shape.get(1).copied().unwrap_or(1).max(1);
            let zp = if let Some(zb) = qzeros {
                let (tz, _) = st.tensor_bytes(&qz_key)?;
                dequant::CompressedZp::PackedDim1(zb, tz.shape.get(1).copied().unwrap_or(1))
            } else {
                dequant::CompressedZp::Symmetric((1u32 << (bits - 1)) as f32)
            };
            dequant::dequant_compressed_packed_to_f32(qb, &scales, n_out, sc_cols, zp, None, n_out, n_in, bits, gs)
        } else {
            let g_idx = if st.has_tensor(&format!("{prefix}.g_idx")) {
                Some(Self::read_st_i32_vec(st, &format!("{prefix}.g_idx"))?)
            } else {
                None
            };
            dequant::dequant_autogptq_to_f32(qb, &scales, qzeros, g_idx.as_deref(), n_out, n_in, bits, gs, zp_add)
        };
        Ok((vals, n_out, n_in))
    }

    fn resolve_2d_scale_blocks(
        sc_shape: &[usize],
        sc_len: usize,
        n_out: usize,
        n_in: usize,
    ) -> Option<(usize, usize)> {
        if sc_len == 1 {
            return Some((n_out.max(1), n_in.max(1)));
        }
        if sc_shape.len() == 2 && sc_shape[0] > 0 && sc_shape[1] > 0 {
            let sr = sc_shape[0];
            let sc_c = sc_shape[1];
            if sr * sc_c == sc_len {
                let blk_r = (n_out + sr - 1) / sr;
                let blk_c = (n_in + sc_c - 1) / sc_c;
                return Some((blk_r.max(1), blk_c.max(1)));
            }
        }
        if sc_len == n_out {
            return Some((1, n_in.max(1)));
        }
        if sc_len == n_in {
            return Some((n_out.max(1), 1));
        }
        None
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        match self {
            Self::Gguf(g, _, _) => g.has_tensor(name),
            Self::Rad(r, _, _) => r.has_tensor(name),
            Self::Safetensors { st, mirai, .. } => {
                st.has_tensor(name)
                    || Self::has_packed_q4_st(st, name)
                    || Self::has_compressed_packed_st(st, name)
                    || Self::has_gptq_awq_st(st, name)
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
            Self::Gguf(_, _, _) | Self::Rad(_, _, _) => (4, 64),
        }
    }

    pub fn tensor_shape(&self, name: &str) -> Result<Vec<usize>> {
        match self {
            Self::Rad(r, _, _) => r.tensor_shape(name),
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
            Self::Safetensors { st, config, mirai, .. } => {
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
                    if Self::has_compressed_packed_st(st, name) {
                        let (r, c, _) = Self::compressed_packed_meta(st, config, name)?;
                        return Ok(vec![r, c]);
                    }
                    if Self::has_gptq_awq_st(st, name) {
                        let (r, c, _, _, _, _) = Self::gptq_awq_meta(st, config, name)?;
                        return Ok(vec![r, c]);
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
            Self::Rad(r, _, lora) => {
                let mut out = r.load_f32(name)?;
                if let Some(lr) = lora {
                    let sh = r.tensor_shape(name)?;
                    if sh.len() == 2 && lr.has_match(name) {
                        lr.apply_2d(name, &mut out, sh[0], sh[1])?;
                    } else {
                        lr.apply_1d(name, &mut out)?;
                    }
                }
                Ok(out)
            }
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
            Self::Safetensors { st, config, mirai, genesis_rot, lora, .. } => {
                let (mut out, shape_hint) = if !st.has_tensor(name) {
                    if Self::has_packed_q4_st(st, name) {
                        let (vals, r, c) = Self::decode_packed_q4_st(st, name)?;
                        (vals, vec![r, c])
                    } else if Self::has_compressed_packed_st(st, name) {
                        let (vals, r, c) = Self::decode_compressed_packed_st(st, config, name)?;
                        (vals, vec![r, c])
                    } else if Self::has_gptq_awq_st(st, name) {
                        let (vals, r, c) = Self::decode_gptq_awq_st(st, config, name)?;
                        (vals, vec![r, c])
                    } else if mirai.as_ref().map(|m| m.has_matrix(name)).unwrap_or(false) {
                        let m = mirai.as_ref().unwrap();
                        let sh = m.matrix_shape(name).unwrap_or_default();
                        (mirai::decode_mirai_matrix_f32(st, m, name)?, sh)
                    } else if exl3::has_exl3(st, name) {
                        let sh = exl3::matrix_shape(st, name).unwrap_or_default();
                        (exl3::decode_exl3_matrix_f32(st, name)?, sh)
                    } else if exl3::has_int8_w32(st, name) {
                        let sh = exl3::matrix_shape(st, name).unwrap_or_default();
                        (exl3::load_int8_w32_f32(st, name)?, sh)
                    } else {
                        anyhow::bail!("missing tensor {name}");
                    }
                } else {
                    let (t, bytes) = st.tensor_bytes(name)?;
                    let prefix = name.strip_suffix(".weight").unwrap_or(name);
                    let scales_key = format!("{prefix}.scales");
                    let biases_key = format!("{prefix}.biases");
                    let mut sh_eff = t.shape.clone();
                    let decoded = if t.dtype == "U32" && t.shape.len() == 2 && st.has_tensor(&scales_key) && st.has_tensor(&biases_key) {
                        let (st_sc, sc_b) = st.tensor_bytes(&scales_key)?;
                        let (st_bi, bi_b) = st.tensor_bytes(&biases_key)?;
                        let scales = dequant::decode_st_to_f32(&st_sc.dtype, sc_b);
                        let biases = dequant::decode_st_to_f32(&st_bi.dtype, bi_b);
                        let (bits, def_gs) = self.mlx_quant_for(name);
                        let rows = t.shape[0];
                        let cols = (t.shape[1] * 32) / bits.max(1);
                        sh_eff = vec![rows, cols];
                        let s_cols = st_sc.shape.last().copied().unwrap_or(0);
                        let gs = if s_cols > 0 { cols / s_cols } else { def_gs };
                        dequant::dequant_mlx_affine_to_f32(bytes, &scales, &biases, rows, cols, bits, gs)
                    } else if t.dtype == "U8" && t.shape.len() == 2 && st.has_tensor(&format!("{prefix}.weight_scale")) && st.has_tensor(&format!("{prefix}.weight_scale_2")) {
                        let (_, s1_b) = st.tensor_bytes(&format!("{prefix}.weight_scale"))?;
                        let (s2_t, s2_b) = st.tensor_bytes(&format!("{prefix}.weight_scale_2"))?;
                        let s2 = dequant::decode_st_to_f32(&s2_t.dtype, s2_b).first().copied().unwrap_or(1.0);
                        sh_eff = vec![t.shape[0], t.shape[1] * 2];
                        dequant::dequant_nvfp4_st_to_f32(bytes, s1_b, s2, t.shape[0], t.shape[1] * 2)
                    } else if t.dtype == "U8" && t.shape.len() == 2 && st.has_tensor(&format!("{prefix}.qscale_weight")) {
                        let (_, sc_b) = st.tensor_bytes(&format!("{prefix}.qscale_weight"))?;
                        sh_eff = vec![t.shape[0], t.shape[1] * 2];
                        dequant::dequant_mxfp4_st_to_f32(bytes, sc_b, t.shape[0], t.shape[1] * 2)
                    } else if (t.dtype == "I8" || t.dtype == "F8_E4M3") && t.shape.len() == 2 && (st.has_tensor(&format!("{prefix}.weight_scale")) || st.has_tensor(&format!("{prefix}.scale_weight")) || st.has_tensor(&format!("{prefix}.qscale_weight")) || st.has_tensor(&format!("{prefix}.weight_scale_inv")) || st.has_tensor(&format!("{prefix}.scale_inv"))) {
                        let sk = if st.has_tensor(&format!("{prefix}.weight_scale")) {
                            format!("{prefix}.weight_scale")
                        } else if st.has_tensor(&format!("{prefix}.scale_weight")) {
                            format!("{prefix}.scale_weight")
                        } else if st.has_tensor(&format!("{prefix}.qscale_weight")) {
                            format!("{prefix}.qscale_weight")
                        } else if st.has_tensor(&format!("{prefix}.weight_scale_inv")) {
                            format!("{prefix}.weight_scale_inv")
                        } else {
                            format!("{prefix}.scale_inv")
                        };
                        let (sc_t, sc_b) = st.tensor_bytes(&sk)?;
                        let n_out = t.shape[0];
                        let n_in = t.shape[1];
                        let mut raw = if t.dtype == "F8_E4M3" && (sc_t.dtype == "U8" || sc_t.dtype == "F8_E8M0") && (n_in % 32) == 0 && sc_b.len() == n_out * (n_in / 32) {
                            dequant::dequant_mxfp8_st_to_f32(bytes, sc_b, n_out, n_in)
                        } else {
                            let sc = dequant::decode_st_to_f32(&sc_t.dtype, sc_b);
                            let blk = Self::resolve_2d_scale_blocks(&sc_t.shape, sc.len(), n_out, n_in);
                            if t.dtype == "I8" {
                                let zp_key = format!("{prefix}.weight_zero_point");
                                let zp_holder: Vec<f32>;
                                let zp_opt = if st.has_tensor(&zp_key) {
                                    let (zt, zb) = st.tensor_bytes(&zp_key)?;
                                    zp_holder = dequant::decode_st_to_f32(&zt.dtype, zb);
                                    Self::resolve_2d_scale_blocks(&zt.shape, zp_holder.len(), n_out, n_in)
                                        .map(|(zbr, zbc)| (zp_holder.as_slice(), zbr, zbc))
                                } else {
                                    None
                                };
                                if let Some((blk_r, blk_c)) = blk {
                                    dequant::dequant_i8_block_to_f32(bytes, &sc, zp_opt, n_out, n_in, blk_r, blk_c)
                                } else {
                                    dequant::decode_st_to_f32(&t.dtype, bytes)
                                }
                            } else if let Some((blk_r, blk_c)) = blk {
                                dequant::dequant_fp8_block_to_f32(bytes, &sc, n_out, n_in, blk_r, blk_c)
                            } else {
                                dequant::decode_st_to_f32(&t.dtype, bytes)
                            }
                        };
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
                    } else {
                        dequant::decode_st_to_f32(&t.dtype, bytes)
                    };
                    (decoded, sh_eff)
                };
                if let Some(gr) = genesis_rot {
                    if shape_hint.len() >= 2 {
                        let n_out = shape_hint[0];
                        let n_in: usize = shape_hint[1..].iter().product();
                        gr.apply_to_weight(name, &mut out, n_out, n_in);
                    }
                }
                if let Some(lr) = lora {
                    if shape_hint.len() >= 2 && lr.has_match(name) {
                        let n_out = shape_hint[0];
                        let n_in: usize = shape_hint[1..].iter().product();
                        if n_out * n_in == out.len() {
                            lr.apply_2d(name, &mut out, n_out, n_in)?;
                        }
                    } else if shape_hint.len() == 1 {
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
            Self::Rad(r, _, _) => r.load_i64(name),
            Self::Gguf(_, _, _) => anyhow::bail!("load_i64 requires safetensors or rad"),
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
                let l1_mode = rad_tenstorrent::resident::is_l1_sram_mode();
                let min_tt_params = if l1_mode { 262_144 } else { 1_048_576 };
                if rad_tenstorrent::resident::tt_resident_active()
                    && !rad_tenstorrent::resident::tt_suppress_legacy_upload()
                    && n_out >= 32
                    && n_in >= 64
                    && n_out * n_in >= min_tt_params
                    && matches!(target_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                {
                    let uploaded = if l1_mode {
                        rad_tenstorrent::resident::upload_linear_l1_q8_0(&sliced, n_out, n_in, true)
                    } else {
                        rad_tenstorrent::resident::upload_linear_q8_0(&sliced, n_out, n_in, false)
                    };
                    if let Some(h) = uploaded {
                        return Ok(GpuLinear { w: dev_alloc(16)?, bias, fmt: LinearFormat::TtResident(h), n_out, n_in, lora: Vec::new() });
                    }
                }
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&sliced, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&sliced)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
                }
            }
            Self::Rad(r, _, lora) => {
                let has_lora = lora.as_ref().map(|l| l.has_match(weight_name)).unwrap_or(false);
                let out = if !has_lora && c_range.start == 0 && c_range.end == full_in {
                    let mut buf = Vec::with_capacity(n_out * n_in);
                    for rr in &r_ranges {
                        buf.extend_from_slice(&r.load_rows_f32(weight_name, rr.start, rr.len())?);
                    }
                    buf
                } else {
                    let full = self.load_f32(weight_name)?;
                    let mut buf = Vec::with_capacity(n_out * n_in);
                    for rr in &r_ranges {
                        for row_i in rr.clone() {
                            let off = row_i * full_in;
                            buf.extend_from_slice(&full[off + c_range.start..off + c_range.end]);
                        }
                    }
                    buf
                };
                if !can_q32 || target_fmt == LinearFormat::F32 {
                    return Ok(GpuLinear { w: upload_f32(&out)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: Vec::new() });
                }
                if target_fmt == LinearFormat::Bf16 {
                    let bf: Vec<u16> = out.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
                    let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
                    return Ok(GpuLinear { w: upload_bytes(raw)?, bias, fmt: LinearFormat::Bf16, n_out, n_in, lora: Vec::new() });
                }
                let q8 = dequant::quantize_f32_rows_to_q(&out, false);
                if target_fmt == LinearFormat::Q4_0 {
                    Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() })
                } else {
                    Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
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
            Self::Rad(r, _, _) => {
                let sh = r.tensor_shape(weight_name)?;
                let n_out = sh.first().copied().unwrap_or(1);
                let n_in: usize = if sh.len() >= 2 { sh[1..].iter().product() } else { 1 };
                let can_q = (n_in % 32) == 0;
                let vals = self.load_f32(weight_name)?;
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
                    let buf = convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?;
                    return Ok(GpuLinear { w: buf, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: Vec::new() });
                }
                Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: Vec::new() })
            }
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
                let is_embed_w = weight_name.contains("embd") || weight_name.contains("embed_tokens") || weight_name.contains("tok_embeddings");
                let l1_mode = rad_tenstorrent::resident::is_l1_sram_mode();
                let min_tt_params = if l1_mode { 262_144 } else { 1_048_576 };
                if rad_tenstorrent::resident::tt_resident_active()
                    && !rad_tenstorrent::resident::tt_suppress_legacy_upload()
                    && !is_embed_w
                    && can_q
                    && n_out >= 32
                    && n_in >= 64
                    && n_out * n_in >= min_tt_params
                    && matches!(target_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0)
                {
                    let mut q8 = dequant::convert_gguf_to_q8_0(t.ggml_type, bytes);
                    dequant::scale_q8_0_in_place(&mut q8, nv_sc);
                    let uploaded = if l1_mode {
                        rad_tenstorrent::resident::upload_linear_l1_q8_0(&q8, n_out, n_in, true)
                    } else {
                        let is_lm_head = weight_name == "output.weight" || weight_name == "lm_head.weight";
                        let use_bfp4 = is_lm_head && std::env::var("RAD_TT_LM_HEAD_BFP4").map(|v| v == "1").unwrap_or(false);
                        rad_tenstorrent::resident::upload_linear_q8_0(&q8, n_out, n_in, use_bfp4)
                    };
                    if let Some(h) = uploaded {
                        return Ok(GpuLinear {
                            w: dev_alloc(16)?,
                            bias,
                            fmt: LinearFormat::TtResident(h),
                            n_out,
                            n_in,
                            lora: runtime_lora,
                        });
                    }
                }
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
            Self::Safetensors { st, config, mirai, genesis_rot, lora, .. } => {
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
                let has_gen_rot = genesis_rot.is_some();
                if !st.has_tensor(weight_name) {
                    if Self::has_packed_q4_st(st, weight_name) {
                        let can_q = (st_in % 32) == 0;
                        if can_q && !merge_lora_f32 && !has_gen_rot && matches!(target_fmt, LinearFormat::Q8_0 | LinearFormat::Q4_0) {
                            let (q8, n_out, n_in) = Self::decode_packed_q4_st_q8_0(st, weight_name, 1.0)?;
                            if target_fmt == LinearFormat::Q4_0 {
                                return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                            }
                            return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: runtime_lora });
                        }
                        let vals = self.load_f32(weight_name)?;
                        let n_out = st_out;
                        let n_in = st_in;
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
                    if Self::has_compressed_packed_st(st, weight_name) || Self::has_gptq_awq_st(st, weight_name) {
                        let vals = self.load_f32(weight_name)?;
                        let n_out = st_out;
                        let n_in = st_in;
                        let can_q = (n_in % 32) == 0;
                        let out_lora = if merge_lora_f32 { Vec::new() } else { runtime_lora };
                        if target_fmt == LinearFormat::F32 || !can_q {
                            return Ok(GpuLinear { w: upload_f32(&vals)?, bias, fmt: LinearFormat::F32, n_out, n_in, lora: out_lora });
                        }
                        if target_fmt == LinearFormat::Bf16 {
                            let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
                            let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
                            return Ok(GpuLinear { w: upload_bytes(raw)?, bias, fmt: LinearFormat::Bf16, n_out, n_in, lora: out_lora });
                        }
                        let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
                        if target_fmt == LinearFormat::Q4_0 {
                            return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: out_lora });
                        }
                        return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: out_lora });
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
                let _ = config;
                let (t, bytes) = st.tensor_bytes(weight_name)?;
                let prefix = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
                let has_comfy_scale = st.has_tensor(&format!("{prefix}.weight_scale"))
                    || st.has_tensor(&format!("{prefix}.scale_weight"))
                    || st.has_tensor(&format!("{prefix}.qscale_weight"));
                if t.dtype == "I8"
                    && t.shape.len() == 2
                    && !has_lora
                    && !has_gen_rot
                    && !st.has_tensor(&format!("{prefix}.comfy_quant"))
                    && !st.has_tensor(&format!("{prefix}.weight_zero_point"))
                    && st.has_tensor(&format!("{prefix}.weight_scale"))
                    && matches!(target_fmt, LinearFormat::Q8_0 | LinearFormat::Q4_0)
                {
                    let n_out = t.shape[0];
                    let n_in = t.shape[1];
                    if (n_in % 32) == 0 {
                        let (sc_t, sc_b) = st.tensor_bytes(&format!("{prefix}.weight_scale"))?;
                        if sc_t.shape.len() == 2 && sc_t.shape[0] == n_out && sc_t.shape[1] == n_in / 32 {
                            let q8 = dequant::pack_i8_gs32_to_q8_0(bytes, &sc_t.dtype, sc_b, n_out, n_in);
                            if target_fmt == LinearFormat::Q4_0 {
                                return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_out, n_in)?, bias, fmt: LinearFormat::Q4_0, n_out, n_in, lora: runtime_lora });
                            }
                            return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out, n_in, lora: runtime_lora });
                        }
                    }
                }
                if merge_lora_f32 || has_gen_rot || ((t.dtype == "I8" || t.dtype == "F8_E4M3") && t.shape.len() == 2 && has_comfy_scale && !st.has_tensor(&format!("{prefix}.weight_scale_2"))) {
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
        if let Self::Safetensors { st, genesis_rot, lora, .. } = self {
            let has_lora = lora.as_ref().map(|l| l.has_match(weight_name)).unwrap_or(false);
            if !has_lora && genesis_rot.is_none() && can_q && matches!(target_fmt, LinearFormat::Q4_0 | LinearFormat::Q8_0) {
                if !st.has_tensor(weight_name) && Self::has_packed_q4_st(st, weight_name) {
                    let (q8, n_o, n_i) = Self::decode_packed_q4_st_q8_0(st, weight_name, scale)?;
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_o, n_i)?, bias, fmt: LinearFormat::Q4_0, n_out: n_o, n_in: n_i, lora: Vec::new() });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out: n_o, n_in: n_i, lora: Vec::new() });
                }
                if !st.has_tensor(weight_name) && exl3::has_exl3(st, weight_name) {
                    let (mut q8, n_o, n_i) = exl3::decode_exl3_matrix_q8_0(st, weight_name)?;
                    dequant::scale_q8_0_in_place(&mut q8, scale);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_o, n_i)?, bias, fmt: LinearFormat::Q4_0, n_out: n_o, n_in: n_i, lora: Vec::new() });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out: n_o, n_in: n_i, lora: Vec::new() });
                }
                if !st.has_tensor(weight_name) && exl3::has_int8_w32(st, weight_name) {
                    let (mut q8, n_o, n_i) = exl3::load_int8_w32_q8_0(st, weight_name)?;
                    dequant::scale_q8_0_in_place(&mut q8, scale);
                    if target_fmt == LinearFormat::Q4_0 {
                        return Ok(GpuLinear { w: convert_q8_host_to_gpu_q4(&q8, n_o, n_i)?, bias, fmt: LinearFormat::Q4_0, n_out: n_o, n_in: n_i, lora: Vec::new() });
                    }
                    return Ok(GpuLinear { w: upload_bytes(&q8)?, bias, fmt: LinearFormat::Q8_0, n_out: n_o, n_in: n_i, lora: Vec::new() });
                }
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
            Self::Safetensors { .. } | Self::Rad(_, _, _) => {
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
            Self::Rad(_, _, _) => {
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
            Self::Rad(_, _, _) => {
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
        if let Self::Rad(r, _, None) = self {
            let vals = r.load_rows_f32(weight_name, row_start, row_count)?;
            if !can_q || target_fmt == LinearFormat::F32 {
                return Ok(GpuLinear { w: upload_f32(&vals)?, bias: None, fmt: LinearFormat::F32, n_out: row_count, n_in, lora: Vec::new() });
            }
            if target_fmt == LinearFormat::Bf16 {
                let bf: Vec<u16> = vals.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
                let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
                return Ok(GpuLinear { w: upload_bytes(raw)?, bias: None, fmt: LinearFormat::Bf16, n_out: row_count, n_in, lora: Vec::new() });
            }
            let q8 = dequant::quantize_f32_rows_to_q(&vals, false);
            if target_fmt == LinearFormat::Q4_0 {
                let buf = convert_q8_host_to_gpu_q4(&q8, row_count, n_in)?;
                return Ok(GpuLinear { w: buf, bias: None, fmt: LinearFormat::Q4_0, n_out: row_count, n_in, lora: Vec::new() });
            }
            return Ok(GpuLinear { w: upload_bytes(&q8)?, bias: None, fmt: LinearFormat::Q8_0, n_out: row_count, n_in, lora: Vec::new() });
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
            Self::Rad(r, _, _) => {
                let (layer, n_exp, n_out, n_in, mode) = r
                    .expert_stack_info(weight_name)
                    .ok_or_else(|| anyhow!("missing rad experts for {weight_name}"))?;
                let can_q = (n_in % 32) == 0;
                let mut out = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let f = r.load_expert_f32(layer, e, mode)?;
                    let (fmt, w) = if target_fmt == LinearFormat::F32 || !can_q {
                        (LinearFormat::F32, upload_f32(&f)?)
                    } else if target_fmt == LinearFormat::Bf16 {
                        let bf: Vec<u16> = f.iter().map(|&v| dequant::f32_to_bf16(v)).collect();
                        let raw = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
                        (LinearFormat::Bf16, upload_bytes(raw)?)
                    } else {
                        let q8 = dequant::quantize_f32_rows_to_q(&f, false);
                        if target_fmt == LinearFormat::Q4_0 {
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
            Self::Rad(r, _, _) => {
                let (layer, n_exp, n_out, n_in, mode) = r
                    .expert_stack_info(weight_name)
                    .ok_or_else(|| anyhow!("missing rad experts for {weight_name}"))?;
                if (n_in & 31) != 0 {
                    anyhow::bail!("stacked rad expert weight {weight_name} n_in={n_in} not divisible by 32");
                }
                let nblk = n_in / 32;
                let exp_q8_bytes = n_out * nblk * 34;
                let exp_q4_bytes = n_out * q4_soa_row_bytes(nblk);
                let dst = dev_alloc((n_exp * exp_q4_bytes).max(16))?;
                let chunk_exp = 32usize.min(n_exp.max(1));
                let mut tmp_q8 = dev_alloc((chunk_exp * exp_q8_bytes).max(16))?;
                let mut host_q8 = vec![0u8; chunk_exp * exp_q8_bytes];
                let mut e0 = 0usize;
                while e0 < n_exp {
                    let cnt = (n_exp - e0).min(chunk_exp);
                    let active_host = &mut host_q8[..cnt * exp_q8_bytes];
                    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8).min(cnt);
                    let per = (cnt + n_thr - 1) / n_thr;
                    std::thread::scope(|sc| {
                        let mut handles = Vec::new();
                        let mut rem = active_host;
                        let mut cur_e = e0;
                        let end_e = e0 + cnt;
                        while cur_e < end_e {
                            let take = (end_e - cur_e).min(per);
                            let (part, rest) = rem.split_at_mut(take * exp_q8_bytes);
                            rem = rest;
                            let start = cur_e;
                            cur_e += take;
                            handles.push(sc.spawn(move || -> Result<()> {
                                for i in 0..take {
                                    let ei = start + i;
                                    let f = r.load_expert_f32(layer, ei, mode)?;
                                    let q8 = dequant::quantize_f32_rows_to_q(&f, false);
                                    part[i * exp_q8_bytes..(i + 1) * exp_q8_bytes].copy_from_slice(&q8);
                                }
                                Ok(())
                            }));
                        }
                        for h in handles {
                            h.join().map_err(|_| anyhow!("rad expert worker panicked"))??;
                        }
                        Ok::<(), anyhow::Error>(())
                    })?;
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
            Self::Safetensors { .. } | Self::Rad(_, _, _) => Ok(None),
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
            Self::Gguf(_, _, _) | Self::Rad(_, _, _) => false,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = offset;
            let end = start + bytes.len();
            offset = end;
            payload.extend_from_slice(bytes);
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_string(), serde_json::json!(dtype));
            entry.insert("shape".to_string(), serde_json::json!(shape));
            entry.insert("data_offsets".to_string(), serde_json::json!([start, end]));
            header.insert((*name).to_string(), serde_json::Value::Object(entry));
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&payload);
        std::fs::write(path, out).unwrap();
    }

    fn f16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&dequant::f32_to_f16(v).to_le_bytes());
        }
        out
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&dequant::f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn i64_bytes(vals: &[i64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "rad_wt_test_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn fractional_q4_and_int4_affine_exact() {
        let dir = make_temp_dir("frac_q4");
        let rows = 2usize;
        let cols = 512usize;
        let gs = 256usize;
        let ng = cols / gs;
        let mut packed = vec![0u8; rows * (cols / 2)];
        let mut scales = Vec::new();
        let mut offsets = Vec::new();
        let mut expected = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..ng {
                let s = dequant::f16_to_f32(dequant::f32_to_f16(0.125 * (1 + r * ng + g) as f32));
                let o = dequant::f16_to_f32(dequant::f32_to_f16(-7.25 + 0.5 * (r + g) as f32));
                scales.push(s);
                offsets.push(o);
                for j in 0..(gs / 2) {
                    let q0 = ((r * 3 + g * 5 + j) & 15) as u8;
                    let q1 = ((r * 7 + g * 2 + j + 4) & 15) as u8;
                    packed[r * (cols / 2) + g * (gs / 2) + j] = q0 | (q1 << 4);
                    expected[r * cols + g * gs + j * 2] = (q0 as f32 + o) * s;
                    expected[r * cols + g * gs + j * 2 + 1] = (q1 as f32 + o) * s;
                }
            }
        }

        let v_rows = 2usize;
        let v_cols = 64usize;
        let v_gs = 32usize;
        let v_ng = v_cols / v_gs;
        let mut v_packed = vec![0u8; v_rows * (v_cols / 2)];
        let mut v_scales = Vec::new();
        let mut v_mins = Vec::new();
        let mut v_expected = vec![0.0f32; v_rows * v_cols];
        for r in 0..v_rows {
            for g in 0..v_ng {
                let s = dequant::f16_to_f32(dequant::f32_to_f16(0.0625 * (1 + r + g) as f32));
                let m = dequant::f16_to_f32(dequant::f32_to_f16(-0.5 - 0.25 * r as f32));
                v_scales.push(s);
                v_mins.push(m);
                for j in 0..(v_gs / 2) {
                    let q0 = ((r + g * 3 + j) & 15) as u8;
                    let q1 = ((r * 2 + g + j + 5) & 15) as u8;
                    v_packed[r * (v_cols / 2) + g * (v_gs / 2) + j] = q0 | (q1 << 4);
                    v_expected[r * v_cols + g * v_gs + j * 2] = (q0 as f32) * s + m;
                    v_expected[r * v_cols + g * v_gs + j * 2 + 1] = (q1 as f32) * s + m;
                }
            }
        }

        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.language_model.embed_tokens.weight_packed", "U8", vec![rows, cols / 2], packed.clone()),
                ("model.language_model.embed_tokens.weight_scale", "F16", vec![rows, ng], f16_bytes(&scales)),
                ("model.language_model.embed_tokens.weight_offset", "F16", vec![rows, ng], f16_bytes(&offsets)),
                ("model.vision_tower.layers.0.attn.q_proj.weight_packed", "U8", vec![v_rows, v_cols / 2], v_packed),
                ("model.vision_tower.layers.0.attn.q_proj.weight_scale", "F16", vec![v_rows, v_ng], f16_bytes(&v_scales)),
                ("model.vision_tower.layers.0.attn.q_proj.weight_min", "F16", vec![v_rows, v_ng], f16_bytes(&v_mins)),
            ],
        );

        let src = WeightSource::open(&dir).unwrap();
        assert!(src.has_tensor("model.language_model.embed_tokens.weight"));
        assert_eq!(src.tensor_shape("model.language_model.embed_tokens.weight").unwrap(), vec![rows, cols]);
        let got = src.load_f32("model.language_model.embed_tokens.weight").unwrap();
        for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!((a - b).abs() < 1e-6, "frac_q4 mismatch at {i}: {a} vs {b}");
        }

        let q8 = dequant::dequant_fractional_q4_to_q8_0(&packed, &scales, &offsets, rows, cols, gs, false, 0.5);
        let q8_deq = dequant::dequant_gguf_to_f32(8, &q8, rows * cols);
        for (i, (&a, &b)) in q8_deq.iter().zip(expected.iter()).enumerate() {
            assert!((a - b * 0.5).abs() < 0.05, "frac_q4 q8 mismatch at {i}: {a} vs {}", b * 0.5);
        }

        assert!(src.has_tensor("model.vision_tower.layers.0.attn.q_proj.weight"));
        assert_eq!(src.tensor_shape("model.vision_tower.layers.0.attn.q_proj.weight").unwrap(), vec![v_rows, v_cols]);
        let v_got = src.load_f32("model.vision_tower.layers.0.attn.q_proj.weight").unwrap();
        for (i, (&a, &b)) in v_got.iter().zip(v_expected.iter()).enumerate() {
            assert!((a - b).abs() < 1e-6, "int4_affine mismatch at {i}: {a} vs {b}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn int8_symmetric_gs32_and_w8a8_per_channel_exact() {
        let dir = make_temp_dir("int8_sym");
        let rows = 3usize;
        let cols = 64usize;
        let ng = cols / 32;
        let mut w_i8 = vec![0u8; rows * cols];
        let mut sc_gs32 = Vec::new();
        let mut exp_gs32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..ng {
                let s = dequant::f16_to_f32(dequant::f32_to_f16(0.03125 * (1 + r * ng + g) as f32));
                sc_gs32.push(s);
                for j in 0..32 {
                    let q = (((r * 19 + g * 7 + j * 5) % 251) as i32 - 125) as i8;
                    w_i8[r * cols + g * 32 + j] = q as u8;
                    exp_gs32[r * cols + g * 32 + j] = (q as f32) * s;
                }
            }
        }

        let mut sc_chan = Vec::new();
        let mut exp_chan = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let s = dequant::bf16_to_f32(dequant::f32_to_bf16(0.02 * (r + 1) as f32));
            sc_chan.push(s);
            for c in 0..cols {
                let q = w_i8[r * cols + c] as i8;
                exp_chan[r * cols + c] = (q as f32) * s;
            }
        }

        let sc_gs32_f16 = f16_bytes(&sc_gs32);
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("vision.v_proj.weight", "I8", vec![rows, cols], w_i8.clone()),
                ("vision.v_proj.weight_scale", "F16", vec![rows, ng], sc_gs32_f16.clone()),
                ("lm.q_proj.weight", "I8", vec![rows, cols], w_i8.clone()),
                ("lm.q_proj.weight_scale", "BF16", vec![rows, 1], bf16_bytes(&sc_chan)),
                ("lm.q_proj.input_scale", "BF16", vec![1], bf16_bytes(&[0.01])),
            ],
        );

        let src = WeightSource::open(&dir).unwrap();
        let got_gs32 = src.load_f32("vision.v_proj.weight").unwrap();
        for (i, (&a, &b)) in got_gs32.iter().zip(exp_gs32.iter()).enumerate() {
            assert!((a - b).abs() < 1e-6, "int8_gs32 mismatch at {i}: {a} vs {b}");
        }

        let q8 = dequant::pack_i8_gs32_to_q8_0(&w_i8, "F16", &sc_gs32_f16, rows, cols);
        let q8_deq = dequant::dequant_gguf_to_f32(8, &q8, rows * cols);
        for (i, (&a, &b)) in q8_deq.iter().zip(exp_gs32.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "q8_0 pack not bit-exact at {i}: {a} vs {b}");
        }

        let got_chan = src.load_f32("lm.q_proj.weight").unwrap();
        for (i, (&a, &b)) in got_chan.iter().zip(exp_chan.iter()).enumerate() {
            assert!((a - b).abs() < 1e-6, "w8a8 mismatch at {i}: {a} vs {b}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compressed_tensors_pack_quantized_sym_asym_gidx_and_int8() {
        let dir = make_temp_dir("comp_pack");
        let rows = 8usize;
        let cols = 256usize;
        let gs = 128usize;
        let ng = cols / gs;

        let mut packed_sym = vec![0i32; rows * (cols / 8)];
        let mut sc_sym = Vec::new();
        let mut exp_sym = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..ng {
                sc_sym.push(dequant::f16_to_f32(dequant::f32_to_f16(0.1 * (1 + r + g) as f32)));
            }
            for c in 0..cols {
                let q = ((r * 3 + c * 5) & 15) as u32;
                packed_sym[r * (cols / 8) + c / 8] |= (q << ((c % 8) * 4)) as i32;
                let g = c / gs;
                exp_sym[r * cols + c] = (q as f32 - 8.0) * sc_sym[r * ng + g];
            }
        }

        let mut g_idx = vec![0i32; cols];
        for c in 0..cols {
            g_idx[c] = ((c % 2) as i32) % (ng as i32);
        }
        let mut zp_dim0 = vec![0i32; (rows / 8) * ng];
        let mut exp_asym = vec![0.0f32; rows * cols];
        let mut z_table = vec![0u32; rows * ng];
        for r in 0..rows {
            for g in 0..ng {
                let zv = ((r + g * 3 + 5) & 15) as u32;
                z_table[r * ng + g] = zv;
                zp_dim0[(r / 8) * ng + g] |= (zv << ((r % 8) * 4)) as i32;
            }
            for c in 0..cols {
                let q = ((r * 3 + c * 5) & 15) as u32;
                let g = g_idx[c] as usize;
                exp_asym[r * cols + c] = (q as f32 - z_table[r * ng + g] as f32) * sc_sym[r * ng + g];
            }
        }

        let mut packed_i8 = vec![0i32; rows * (cols / 4)];
        let mut exp_i8 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let q = ((r * 17 + c * 11) & 255) as u32;
                packed_i8[r * (cols / 4) + c / 4] |= (q << ((c % 4) * 8)) as i32;
                let g = c / gs;
                exp_i8[r * cols + c] = (q as f32 - 128.0) * sc_sym[r * ng + g];
            }
        }

        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("sym.weight_packed", "I32", vec![rows, cols / 8], i32_bytes(&packed_sym)),
                ("sym.weight_scale", "F16", vec![rows, ng], f16_bytes(&sc_sym)),
                ("sym.weight_shape", "I64", vec![2], i64_bytes(&[rows as i64, cols as i64])),
                ("asym.weight_packed", "I32", vec![rows, cols / 8], i32_bytes(&packed_sym)),
                ("asym.weight_scale", "F16", vec![rows, ng], f16_bytes(&sc_sym)),
                ("asym.weight_shape", "I64", vec![2], i64_bytes(&[rows as i64, cols as i64])),
                ("asym.weight_zero_point", "I32", vec![rows / 8, ng], i32_bytes(&zp_dim0)),
                ("asym.g_idx", "I32", vec![cols], i32_bytes(&g_idx)),
                ("p8.weight_packed", "I32", vec![rows, cols / 4], i32_bytes(&packed_i8)),
                ("p8.weight_scale", "F16", vec![rows, ng], f16_bytes(&sc_sym)),
                ("p8.weight_shape", "I64", vec![2], i64_bytes(&[rows as i64, cols as i64])),
            ],
        );

        let src = WeightSource::open(&dir).unwrap();
        assert!(src.has_tensor("sym.weight"));
        assert_eq!(src.tensor_shape("sym.weight").unwrap(), vec![rows, cols]);
        let got_sym = src.load_f32("sym.weight").unwrap();
        for (i, (&a, &b)) in got_sym.iter().zip(exp_sym.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "sym mismatch at {i}: {a} vs {b}");
        }

        let got_asym = src.load_f32("asym.weight").unwrap();
        for (i, (&a, &b)) in got_asym.iter().zip(exp_asym.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "asym+gidx mismatch at {i}: {a} vs {b}");
        }

        assert_eq!(src.tensor_shape("p8.weight").unwrap(), vec![rows, cols]);
        let got_i8 = src.load_f32("p8.weight").unwrap();
        for (i, (&a, &b)) in got_i8.iter().zip(exp_i8.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "pack8 mismatch at {i}: {a} vs {b}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn autogptq_and_autoawq_gemm_dequant_exact() {
        let n_out = 16usize;
        let n_in = 64usize;
        let gs = 32usize;
        let ng = n_in / gs;

        let mut g_idx = vec![0i32; n_in];
        for k in 0..n_in {
            g_idx[k] = (k % ng) as i32;
        }
        let mut scales = vec![0.0f32; ng * n_out];
        let mut qzeros = vec![0i32; ng * (n_out / 8)];
        let mut z_raw = vec![0u32; ng * n_out];
        for g in 0..ng {
            for n in 0..n_out {
                scales[g * n_out + n] = dequant::f16_to_f32(dequant::f32_to_f16(0.05 * (1 + g + (n % 5)) as f32));
                let zr = ((g * 3 + n + 4) & 15) as u32;
                z_raw[g * n_out + n] = zr;
                qzeros[g * (n_out / 8) + n / 8] |= (zr << ((n % 8) * 4)) as i32;
            }
        }
        let mut qweight = vec![0i32; (n_in / 8) * n_out];
        let mut exp_gptq = vec![0.0f32; n_out * n_in];
        for n in 0..n_out {
            for k in 0..n_in {
                let q = ((n * 5 + k * 3) & 15) as u32;
                qweight[(k / 8) * n_out + n] |= (q << ((k % 8) * 4)) as i32;
                let g = g_idx[k] as usize;
                exp_gptq[n * n_in + k] = (q as f32 - (z_raw[g * n_out + n] + 1) as f32) * scales[g * n_out + n];
            }
        }

        let dir_g = make_temp_dir("autogptq");
        std::fs::write(
            dir_g.join("config.json"),
            r#"{"quantization_config":{"quant_method":"gptq","bits":4,"group_size":32}}"#,
        )
        .unwrap();
        write_safetensors(
            &dir_g.join("model.safetensors"),
            &[
                ("proj.qweight", "I32", vec![n_in / 8, n_out], i32_bytes(&qweight)),
                ("proj.scales", "F16", vec![ng, n_out], f16_bytes(&scales)),
                ("proj.qzeros", "I32", vec![ng, n_out / 8], i32_bytes(&qzeros)),
                ("proj.g_idx", "I32", vec![n_in], i32_bytes(&g_idx)),
            ],
        );
        let src_g = WeightSource::open(&dir_g).unwrap();
        assert!(src_g.has_tensor("proj.weight"));
        assert_eq!(src_g.tensor_shape("proj.weight").unwrap(), vec![n_out, n_in]);
        let got_g = src_g.load_f32("proj.weight").unwrap();
        for (i, (&a, &b)) in got_g.iter().zip(exp_gptq.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "gptq mismatch at {i}: {a} vs {b}");
        }
        let _ = std::fs::remove_dir_all(&dir_g);

        const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
        let mut awq_qw = vec![0i32; n_in * (n_out / 8)];
        let mut awq_qz = vec![0i32; ng * (n_out / 8)];
        let mut exp_awq = vec![0.0f32; n_out * n_in];
        for g in 0..ng {
            for blk in 0..(n_out / 8) {
                let mut w = 0u32;
                for slot in 0..8 {
                    let n = blk * 8 + AWQ_ORDER[slot];
                    w |= z_raw[g * n_out + n] << (slot * 4);
                }
                awq_qz[g * (n_out / 8) + blk] = w as i32;
            }
        }
        for k in 0..n_in {
            let g = k / gs;
            for blk in 0..(n_out / 8) {
                let mut w = 0u32;
                for slot in 0..8 {
                    let n = blk * 8 + AWQ_ORDER[slot];
                    let q = ((n * 7 + k * 11) & 15) as u32;
                    w |= q << (slot * 4);
                    exp_awq[n * n_in + k] = (q as f32 - z_raw[g * n_out + n] as f32) * scales[g * n_out + n];
                }
                awq_qw[k * (n_out / 8) + blk] = w as i32;
            }
        }
        let dir_a = make_temp_dir("autoawq");
        std::fs::write(
            dir_a.join("config.json"),
            r#"{"quantization_config":{"quant_method":"awq","bits":4,"group_size":32,"version":"gemm"}}"#,
        )
        .unwrap();
        write_safetensors(
            &dir_a.join("model.safetensors"),
            &[
                ("proj.qweight", "I32", vec![n_in, n_out / 8], i32_bytes(&awq_qw)),
                ("proj.scales", "F16", vec![ng, n_out], f16_bytes(&scales)),
                ("proj.qzeros", "I32", vec![ng, n_out / 8], i32_bytes(&awq_qz)),
            ],
        );
        let src_a = WeightSource::open(&dir_a).unwrap();
        assert!(src_a.has_tensor("proj.weight"));
        assert_eq!(src_a.tensor_shape("proj.weight").unwrap(), vec![n_out, n_in]);
        let got_a = src_a.load_f32("proj.weight").unwrap();
        for (i, (&a, &b)) in got_a.iter().zip(exp_awq.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "awq mismatch at {i}: {a} vs {b}");
        }
        let _ = std::fs::remove_dir_all(&dir_a);
    }

    #[test]
    fn genesis_rotacion_unrotates_glimmer_weights_exact() {
        let dir = make_temp_dir("genesis_rot");
        let width = 32usize;
        let bloque = 16usize;
        let signos: Vec<i32> = (0..width).map(|i| if (i * 7 + 3) % 2 == 0 { 1 } else { -1 }).collect();
        let rotate_vec = |v: &[f32]| -> Vec<f32> {
            let mut out: Vec<f32> = v.iter().enumerate().map(|(i, &x)| x * (signos[i] as f32)).collect();
            for blk in out.chunks_exact_mut(bloque) {
                dequant::fwht_pow2_inplace(blk);
            }
            out
        };

        let mut emb_orig = vec![0.0f32; 4 * width];
        let mut emb_rot = vec![0.0f32; 4 * width];
        for r in 0..4 {
            for c in 0..width {
                emb_orig[r * width + c] = ((r * width + c) as f32 * 0.17).sin();
            }
            let rot = rotate_vec(&emb_orig[r * width..(r + 1) * width]);
            emb_rot[r * width..(r + 1) * width].copy_from_slice(&rot);
        }

        let mut o_orig = vec![0.0f32; width * 16];
        let mut o_rot = vec![0.0f32; width * 16];
        for r in 0..width {
            for c in 0..16 {
                o_orig[r * 16 + c] = ((r * 13 + c) as f32 * 0.23).cos();
            }
            let mut row = o_orig[r * 16..(r + 1) * 16].to_vec();
            for blk in row.chunks_exact_mut(8) {
                dequant::fwht_pow2_inplace(blk);
            }
            o_rot[r * 16..(r + 1) * 16].copy_from_slice(&row);
        }

        let mut vp_orig = vec![0.0f32; width * 8];
        let mut vp_rot = vec![0.0f32; width * 8];
        for r in 0..width {
            for c in 0..8 {
                vp_orig[r * 8 + c] = ((r * 5 + c * 11) as f32 * 0.11).sin();
            }
        }
        for c in 0..8 {
            let col: Vec<f32> = (0..width).map(|r| vp_orig[r * 8 + c]).collect();
            let col_r = rotate_vec(&col);
            for r in 0..width {
                vp_rot[r * 8 + c] = col_r[r];
            }
        }

        let mut lm_orig = vec![0.0f32; 4 * width];
        for i in 0..lm_orig.len() {
            lm_orig[i] = (i as f32 * 0.09).cos();
        }

        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };

        let mut had_map = BTreeMap::new();
        had_map.insert("self_attn.o_proj", 8);
        let cfg = serde_json::json!({
            "genesis_rotacion": {
                "version": "glimmer-h512-v1",
                "bloque": bloque,
                "signos": signos,
                "had_entrada": had_map,
                "bloque_down": 16,
                "post_gain_before_rotation": true,
                "cabeza": "nativa"
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_string(&cfg).unwrap()).unwrap();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.language_model.embed_tokens.weight", "F32", vec![4, width], f32_bytes(&emb_rot)),
                ("model.language_model.layers.0.self_attn.o_proj.weight", "F32", vec![width, 16], f32_bytes(&o_rot)),
                ("model.vision_projection.weight", "F32", vec![width, 8], f32_bytes(&vp_rot)),
                ("lm_head.weight", "F32", vec![4, width], f32_bytes(&lm_orig)),
            ],
        );

        let src = WeightSource::open(&dir).unwrap();
        let got_emb = src.load_f32("model.language_model.embed_tokens.weight").unwrap();
        for (i, (&a, &b)) in got_emb.iter().zip(emb_orig.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "emb unrot mismatch at {i}: {a} vs {b}");
        }
        let got_o = src.load_f32("model.language_model.layers.0.self_attn.o_proj.weight").unwrap();
        for (i, (&a, &b)) in got_o.iter().zip(o_orig.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "o_proj unrot mismatch at {i}: {a} vs {b}");
        }
        let got_vp = src.load_f32("model.vision_projection.weight").unwrap();
        for (i, (&a, &b)) in got_vp.iter().zip(vp_orig.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "vp unrot mismatch at {i}: {a} vs {b}");
        }
        let got_lm = src.load_f32("lm_head.weight").unwrap();
        for (i, (&a, &b)) in got_lm.iter().zip(lm_orig.iter()).enumerate() {
            assert!((a - b).abs() < 1e-6, "native lm_head altered at {i}: {a} vs {b}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_glimmer_int4_config_detects_packed_embed_and_lm_head() {
        let dir = make_temp_dir("glimmer_cfg");
        let cfg = serde_json::json!({
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "num_hidden_layers": 4,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 1024,
                "sliding_window": 2048,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
                "output_multiplier": 0.25,
                "qk_scale_factor": 3.87,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "tie_word_embeddings": false
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_string(&cfg).unwrap()).unwrap();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.language_model.embed_tokens.weight_packed", "U8", vec![1024, 128], vec![0u8; 1024 * 128]),
                ("model.language_model.embed_tokens.weight_scale", "F16", vec![1024, 1], f16_bytes(&vec![1.0; 1024])),
                ("model.language_model.embed_tokens.weight_offset", "F16", vec![1024, 1], f16_bytes(&vec![0.0; 1024])),
                ("lm_head.weight_packed", "U8", vec![1024, 128], vec![0u8; 1024 * 128]),
                ("lm_head.weight_scale", "F16", vec![1024, 1], f16_bytes(&vec![1.0; 1024])),
                ("lm_head.weight_offset", "F16", vec![1024, 1], f16_bytes(&vec![0.0; 1024])),
                ("model.language_model.layers.0.pre_feedforward_layernorm.weight", "BF16", vec![256], bf16_bytes(&vec![0.0; 256])),
                ("model.language_model.layers.0.post_feedforward_layernorm.weight", "BF16", vec![256], bf16_bytes(&vec![0.0; 256])),
            ],
        );
        let src = WeightSource::open(&dir).unwrap();
        let detected = crate::arch::config::LlmConfig::detect(&src).unwrap();
        assert_eq!(detected.arch, crate::arch::config::ArchKind::MuseGlimmer);
        assert_eq!(detected.weight_prefix, "model.language_model.");
        assert_eq!(detected.layer_prefix, "model.language_model.layers.");
        assert!(detected.has_qk_norm);
        assert!(detected.has_post_attn_norm);
        assert!(detected.has_post_ffn_norm);
        assert!(detected.embed_rms_norm);
        assert!(!detected.tie_word_embeddings);
        assert_eq!(detected.layer_is_swa, vec![true, true, true, false]);
        assert_eq!(detected.layer_no_rope, vec![false, false, false, true]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
