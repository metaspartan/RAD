use anyhow::{anyhow, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use crate::safetensors::ShardedSafetensors;
use crate::weights::{dequant, GgufLora};

pub struct LoraPairF32 {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub rank: usize,
}

pub enum LoraLayer {
    Gguf(GgufLora, f32),
    Safetensors(SafetensorsLora, f32),
}

pub struct SafetensorsLora {
    st: ShardedSafetensors,
    pairs: HashMap<String, StLoraPair>,
    diffs: HashMap<String, String>,
}

struct StLoraPair {
    a_key: String,
    b_key: String,
    alpha_key: Option<String>,
}

pub struct LoraStack {
    layers: Vec<LoraLayer>,
}

fn strip_known_prefix(name: &str) -> &str {
    for p in [
        "base_model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "language_model.model.",
        "model.",
    ] {
        if let Some(rest) = name.strip_prefix(p) {
            return rest;
        }
    }
    name
}

fn normalize_module_key(raw: &str) -> String {
    let s = strip_known_prefix(raw);
    let s = s.strip_suffix(".weight").unwrap_or(s);
    s.to_string()
}

fn expand_aliases(base: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(8);
    let norm = normalize_module_key(base);
    out.push(norm.clone());
    if norm.contains("transformer_blocks.") {
        out.push(norm.replace("transformer_blocks.", "blocks."));
    } else if norm.contains("blocks.") {
        out.push(norm.replace("blocks.", "transformer_blocks."));
    }
    if norm.contains("attn1.to_out.0") {
        out.push(norm.replace("attn1.to_out.0", "self_attn.o"));
    } else if norm.contains("self_attn.o") {
        out.push(norm.replace("self_attn.o", "attn1.to_out.0"));
    }
    if norm.contains("attn2.to_out.0") {
        out.push(norm.replace("attn2.to_out.0", "cross_attn.o"));
    } else if norm.contains("cross_attn.o") {
        out.push(norm.replace("cross_attn.o", "attn2.to_out.0"));
    }
    for (a, b) in [
        ("attn1.to_q", "self_attn.q"),
        ("attn1.to_k", "self_attn.k"),
        ("attn1.to_v", "self_attn.v"),
        ("attn2.to_q", "cross_attn.q"),
        ("attn2.to_k", "cross_attn.k"),
        ("attn2.to_v", "cross_attn.v"),
        ("ff.net.0.proj", "ffn.0"),
        ("ff.net.2", "ffn.2"),
        ("ffn.net.0.proj", "ffn.0"),
        ("ffn.net.2", "ffn.2"),
        ("attn.to_q", "attn.wq"),
        ("attn.to_k", "attn.wk"),
        ("attn.to_v", "attn.wv"),
        ("attn.to_out.0", "attn.wo"),
        ("attn.to_gate", "attn.gate"),
        ("ff.gate", "mlp.gate"),
        ("ff.up", "mlp.up"),
        ("ff.down", "mlp.down"),
    ] {
        if norm.contains(a) {
            let v = norm.replace(a, b);
            out.push(v.replace("transformer_blocks.", "blocks."));
            out.push(v);
        } else if norm.contains(b) {
            let v = norm.replace(b, a);
            out.push(v.replace("blocks.", "transformer_blocks."));
            out.push(v);
        }
    }
    if norm.contains("_mot_gen") {
        out.push(norm.replace("_mot_gen", ""));
    }
    if norm.contains("mlp_mot_gen.") {
        out.push(norm.replace("mlp_mot_gen.", "mlp."));
    }
    out.sort();
    out.dedup();
    out
}

impl SafetensorsLora {
    pub fn open(path: &Path) -> Result<Self> {
        let st = ShardedSafetensors::open(path)?;
        let mut a_map: HashMap<String, String> = HashMap::new();
        let mut b_map: HashMap<String, String> = HashMap::new();
        let mut alpha_map: HashMap<String, String> = HashMap::new();
        let mut diffs: HashMap<String, String> = HashMap::new();
        for name in st.tensor_names() {
            if let Some(base) = name
                .strip_suffix(".lora_A.weight")
                .or_else(|| name.strip_suffix(".lora_down.weight"))
                .or_else(|| name.strip_suffix(".lora_A.default.weight"))
            {
                a_map.insert(normalize_module_key(base), name.to_string());
            } else if let Some(base) = name
                .strip_suffix(".lora_B.weight")
                .or_else(|| name.strip_suffix(".lora_up.weight"))
                .or_else(|| name.strip_suffix(".lora_B.default.weight"))
            {
                b_map.insert(normalize_module_key(base), name.to_string());
            } else if let Some(base) = name.strip_suffix(".alpha") {
                alpha_map.insert(normalize_module_key(base), name.to_string());
            } else if let Some(base) = name.strip_suffix(".diff") {
                diffs.insert(format!("{}.weight", normalize_module_key(base)), name.to_string());
            } else if let Some(base) = name.strip_suffix(".diff_b") {
                diffs.insert(format!("{}.bias", normalize_module_key(base)), name.to_string());
            } else if let Some(base) = name.strip_suffix(".diff_m") {
                diffs.insert(format!("{}.modulation", normalize_module_key(base)), name.to_string());
            }
        }
        let mut pairs = HashMap::new();
        for (k, a_key) in a_map {
            if let Some(b_key) = b_map.remove(&k) {
                let alpha_key = alpha_map.remove(&k);
                pairs.insert(k, StLoraPair { a_key, b_key, alpha_key });
            }
        }
        Ok(Self { st, pairs, diffs })
    }

    fn find_pair(&self, weight_name: &str) -> Option<&StLoraPair> {
        for cand in expand_aliases(weight_name) {
            if let Some(p) = self.pairs.get(&cand) {
                return Some(p);
            }
        }
        None
    }

    fn find_diff(&self, tensor_name: &str) -> Option<&str> {
        let suf = if tensor_name.ends_with(".bias") {
            ".bias"
        } else if tensor_name.ends_with(".modulation") {
            ".modulation"
        } else {
            ".weight"
        };
        let stripped = tensor_name.strip_suffix(suf).unwrap_or(tensor_name);
        for cand in expand_aliases(stripped) {
            let key = format!("{cand}{suf}");
            if let Some(d) = self.diffs.get(&key) {
                return Some(d.as_str());
            }
        }
        None
    }

    pub fn has_match(&self, weight_name: &str) -> bool {
        self.find_pair(weight_name).is_some() || self.find_diff(weight_name).is_some()
    }

    pub fn has_diff(&self, weight_name: &str) -> bool {
        self.find_diff(weight_name).is_some()
    }

    pub fn apply_diff_only(&self, weight_name: &str, w_f32: &mut [f32], strength: f32) -> Result<()> {
        if let Some(dk) = self.find_diff(weight_name) {
            let (dt, db) = self.st.tensor_bytes(dk)?;
            let dv = dequant::decode_st_to_f32(&dt.dtype, db);
            if dv.len() == w_f32.len() {
                for (w, d) in w_f32.iter_mut().zip(dv.iter()) {
                    *w += strength * *d;
                }
            }
        }
        Ok(())
    }

    pub fn extract_pair(&self, weight_name: &str, n_out: usize, n_in: usize, strength: f32) -> Result<Option<LoraPairF32>> {
        let Some(pair) = self.find_pair(weight_name) else {
            return Ok(None);
        };
        let (ta, ba) = self.st.tensor_bytes(&pair.a_key)?;
        let (tb, bb) = self.st.tensor_bytes(&pair.b_key)?;
        if ta.shape.len() < 2 || tb.shape.len() < 2 {
            return Ok(None);
        }
        let rank = ta.shape[0];
        let a_in: usize = ta.shape[1..].iter().product();
        let b_out = tb.shape[0];
        let b_r: usize = tb.shape[1..].iter().product();
        if rank == 0 || b_r != rank || b_out != n_out || a_in != n_in {
            return Ok(None);
        }
        let alpha = if let Some(ref ak) = pair.alpha_key {
            if let Ok((at, ab)) = self.st.tensor_bytes(ak) {
                dequant::decode_st_to_f32(&at.dtype, ab).first().copied().unwrap_or(rank as f32)
            } else {
                rank as f32
            }
        } else {
            rank as f32
        };
        let scale = strength * alpha / (rank as f32);
        let s_a = scale.abs().sqrt();
        let s_b = if scale < 0.0 { -s_a } else { s_a };
        let mut a_vals = dequant::decode_st_to_f32(&ta.dtype, ba);
        let mut b_vals = dequant::decode_st_to_f32(&tb.dtype, bb);
        if (s_a - 1.0).abs() > 1e-7 {
            for v in &mut a_vals {
                *v *= s_a;
            }
        }
        if (s_b - 1.0).abs() > 1e-7 {
            for v in &mut b_vals {
                *v *= s_b;
            }
        }
        Ok(Some(LoraPairF32 { a: a_vals, b: b_vals, rank }))
    }

    pub fn apply_2d(&self, weight_name: &str, w_f32: &mut [f32], n_out: usize, n_in: usize, strength: f32) -> Result<()> {
        if let Some(dk) = self.find_diff(weight_name) {
            let (dt, db) = self.st.tensor_bytes(dk)?;
            let dv = dequant::decode_st_to_f32(&dt.dtype, db);
            if dv.len() == w_f32.len() {
                for (w, d) in w_f32.iter_mut().zip(dv.iter()) {
                    *w += strength * *d;
                }
            }
        }
        let Some(pair) = self.find_pair(weight_name) else {
            return Ok(());
        };
        let (ta, ba) = self.st.tensor_bytes(&pair.a_key)?;
        let (tb, bb) = self.st.tensor_bytes(&pair.b_key)?;
        if ta.shape.len() < 2 || tb.shape.len() < 2 {
            return Ok(());
        }
        let rank = ta.shape[0];
        let a_in: usize = ta.shape[1..].iter().product();
        let b_out = tb.shape[0];
        let b_r: usize = tb.shape[1..].iter().product();
        if rank == 0 || b_r != rank || b_out != n_out || a_in != n_in {
            return Ok(());
        }
        let alpha = if let Some(ref ak) = pair.alpha_key {
            if let Ok((at, ab)) = self.st.tensor_bytes(ak) {
                dequant::decode_st_to_f32(&at.dtype, ab).first().copied().unwrap_or(rank as f32)
            } else {
                rank as f32
            }
        } else {
            rank as f32
        };
        let scale = strength * alpha / (rank as f32);
        let a_vals = dequant::decode_st_to_f32(&ta.dtype, ba);
        let b_vals = dequant::decode_st_to_f32(&tb.dtype, bb);
        let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).max(1);
        let rows_per_t = (n_out + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            for (ti, dst_chunk) in w_f32.chunks_mut(rows_per_t * n_in).enumerate() {
                let r0 = ti * rows_per_t;
                let cnt = dst_chunk.len() / n_in;
                let a_r = &a_vals;
                let b_r = &b_vals;
                sc.spawn(move || {
                    for lr in 0..cnt {
                        let r = r0 + lr;
                        let dst = &mut dst_chunk[lr * n_in..(lr + 1) * n_in];
                        for k in 0..rank {
                            let bk = b_r[r * rank + k] * scale;
                            if bk == 0.0 {
                                continue;
                            }
                            let ak = &a_r[k * n_in..(k + 1) * n_in];
                            for c in 0..n_in {
                                dst[c] += bk * ak[c];
                            }
                        }
                    }
                });
            }
        });
        Ok(())
    }

    pub fn apply_1d(&self, tensor_name: &str, v_f32: &mut [f32], strength: f32) -> Result<()> {
        if let Some(dk) = self.find_diff(tensor_name) {
            let (dt, db) = self.st.tensor_bytes(dk)?;
            let dv = dequant::decode_st_to_f32(&dt.dtype, db);
            if dv.len() == v_f32.len() {
                for (w, d) in v_f32.iter_mut().zip(dv.iter()) {
                    *w += strength * *d;
                }
            }
        }
        Ok(())
    }
}

pub fn parse_lora_spec(spec: &str) -> Vec<(PathBuf, f32)> {
    let mut out = Vec::new();
    for raw in spec.split(',') {
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        if let Some(idx) = s.rfind(':') {
            let tail = &s[idx + 1..];
            if idx > 1 {
                if let Ok(scale) = tail.parse::<f32>() {
                    out.push((PathBuf::from(&s[..idx]), scale));
                    continue;
                }
            }
        }
        out.push((PathBuf::from(s), 1.0f32));
    }
    out
}

impl LoraStack {
    pub fn open_spec(spec: &str) -> Result<Self> {
        let items = parse_lora_spec(spec);
        let mut layers = Vec::with_capacity(items.len());
        for (p, scale) in items {
            if !p.exists() {
                return Err(anyhow!("LoRA path not found: {}", p.display()));
            }
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if p.is_file() && ext.eq_ignore_ascii_case("gguf") {
                layers.push(LoraLayer::Gguf(GgufLora::open(&p)?, scale));
            } else {
                layers.push(LoraLayer::Safetensors(SafetensorsLora::open(&p)?, scale));
            }
        }
        Ok(Self { layers })
    }

    pub fn open_path(path: &Path) -> Result<Self> {
        Self::open_spec(&path.to_string_lossy())
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn has_match(&self, weight_name: &str) -> bool {
        self.layers.iter().any(|l| match l {
            LoraLayer::Gguf(g, _) => g.has_pair(weight_name),
            LoraLayer::Safetensors(s, _) => s.has_match(weight_name),
        })
    }

    pub fn has_diff(&self, weight_name: &str) -> bool {
        self.layers.iter().any(|l| match l {
            LoraLayer::Gguf(_, _) => false,
            LoraLayer::Safetensors(s, _) => s.has_diff(weight_name),
        })
    }

    pub fn apply_diff_only(&self, weight_name: &str, w_f32: &mut [f32]) -> Result<()> {
        for l in &self.layers {
            if let LoraLayer::Safetensors(s, sc) = l {
                s.apply_diff_only(weight_name, w_f32, *sc)?;
            }
        }
        Ok(())
    }

    pub fn extract_pairs(&self, weight_name: &str, n_out: usize, n_in: usize) -> Result<Option<Vec<LoraPairF32>>> {
        let mut out = Vec::new();
        for l in &self.layers {
            match l {
                LoraLayer::Gguf(g, _) => {
                    if g.has_pair(weight_name) {
                        return Ok(None);
                    }
                }
                LoraLayer::Safetensors(s, sc) => {
                    if let Some(p) = s.extract_pair(weight_name, n_out, n_in, *sc)? {
                        out.push(p);
                    }
                }
            }
        }
        Ok(Some(out))
    }

    pub fn apply_2d(&self, weight_name: &str, w_f32: &mut [f32], n_out: usize, n_in: usize) -> Result<()> {
        for l in &self.layers {
            match l {
                LoraLayer::Gguf(g, sc) => {
                    if g.has_pair(weight_name) {
                        if (*sc - 1.0).abs() < 1e-6 {
                            g.apply_2d(weight_name, w_f32, n_out, n_in)?;
                        } else {
                            let mut tmp = vec![0.0f32; w_f32.len()];
                            g.apply_2d(weight_name, &mut tmp, n_out, n_in)?;
                            for (w, d) in w_f32.iter_mut().zip(tmp.iter()) {
                                *w += *sc * *d;
                            }
                        }
                    }
                }
                LoraLayer::Safetensors(s, sc) => {
                    s.apply_2d(weight_name, w_f32, n_out, n_in, *sc)?;
                }
            }
        }
        Ok(())
    }

    pub fn apply_1d(&self, tensor_name: &str, v_f32: &mut [f32]) -> Result<()> {
        for l in &self.layers {
            if let LoraLayer::Safetensors(s, sc) = l {
                s.apply_1d(tensor_name, v_f32, *sc)?;
            }
        }
        Ok(())
    }

    pub fn first_gguf(&self) -> Option<&GgufLora> {
        self.layers.iter().find_map(|l| match l {
            LoraLayer::Gguf(g, _) => Some(g),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_windows_and_unix_lora_specs() {
        let s = parse_lora_spec("C:\\models\\a.safetensors:0.75,/tmp/b.safetensors");
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].0, PathBuf::from("C:\\models\\a.safetensors"));
        assert!((s[0].1 - 0.75).abs() < 1e-6);
        assert_eq!(s[1].0, PathBuf::from("/tmp/b.safetensors"));
        assert!((s[1].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn alias_expansion_maps_diffusers_and_comfy() {
        let a = expand_aliases("transformer.transformer_blocks.0.attn1.to_q.weight");
        assert!(a.contains(&"blocks.0.self_attn.q".to_string()));
        let b = expand_aliases("language_model.model.layers.3.self_attn.q_proj_mot_gen.weight");
        assert!(b.contains(&"layers.3.self_attn.q_proj".to_string()));
        let c = expand_aliases("transformer_blocks.2.ffn.net.0.proj.weight");
        assert!(c.contains(&"blocks.2.ffn.0".to_string()));
        let d = expand_aliases("transformer_blocks.2.ffn.net.2.weight");
        assert!(d.contains(&"blocks.2.ffn.2".to_string()));
    }

    #[test]
    fn safetensors_diff_m_and_diff_b_apply_cleanly() {
        let dir = std::env::temp_dir().join(format!("rad_lora_diff_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test_wan_lora.safetensors");
        let vals_m: [f32; 4] = [0.25, -0.5, 1.0, 2.0];
        let vals_b: [f32; 4] = [0.1, 0.2, 0.3, 0.4];
        let mut raw = Vec::new();
        for v in vals_m { raw.extend_from_slice(&v.to_le_bytes()); }
        for v in vals_b { raw.extend_from_slice(&v.to_le_bytes()); }
        let header = r#"{"diffusion_model.blocks.0.diff_m":{"dtype":"F32","shape":[1,4],"data_offsets":[0,16]},"diffusion_model.blocks.0.self_attn.q.diff_b":{"dtype":"F32","shape":[4],"data_offsets":[16,32]}}"#;
        let hb = header.as_bytes();
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hb);
        file_bytes.extend_from_slice(&raw);
        std::fs::write(&path, &file_bytes).unwrap();
        let lora = SafetensorsLora::open(&path).unwrap();
        assert!(lora.has_match("blocks.0.modulation"));
        assert!(lora.has_match("blocks.0.self_attn.q.bias"));
        let mut m = vec![1.0f32; 4];
        lora.apply_1d("blocks.0.modulation", &mut m, 0.5).unwrap();
        assert!((m[0] - 1.125).abs() < 1e-6);
        assert!((m[1] - 0.75).abs() < 1e-6);
        let mut b = vec![0.0f32; 4];
        lora.apply_1d("blocks.0.self_attn.q.bias", &mut b, 1.0).unwrap();
        assert!((b[3] - 0.4).abs() < 1e-6);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn runtime_lora_pair_preserves_sub_q8_delta() {
        let dir = std::env::temp_dir().join(format!("rad_lora_pair_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test_sub_q8_lora.safetensors");
        let a_vals: [f32; 8] = [0.002, -0.003, 0.001, 0.004, -0.002, 0.005, -0.001, 0.002];
        let b_vals: [f32; 6] = [0.003, -0.002, 0.004, 0.001, -0.003, 0.002];
        let mut raw = Vec::new();
        for v in a_vals { raw.extend_from_slice(&v.to_le_bytes()); }
        for v in b_vals { raw.extend_from_slice(&v.to_le_bytes()); }
        let header = r#"{"diffusion_model.blocks.0.self_attn.q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"diffusion_model.blocks.0.self_attn.q.lora_up.weight":{"dtype":"F32","shape":[3,2],"data_offsets":[32,56]}}"#;
        let hb = header.as_bytes();
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hb);
        file_bytes.extend_from_slice(&raw);
        std::fs::write(&path, &file_bytes).unwrap();
        let lora = SafetensorsLora::open(&path).unwrap();
        let pair = lora.extract_pair("blocks.0.self_attn.q.weight", 3, 4, 0.75).unwrap().unwrap();
        assert_eq!(pair.rank, 2);
        let mut merged = vec![0.0f32; 12];
        lora.apply_2d("blocks.0.self_attn.q.weight", &mut merged, 3, 4, 0.75).unwrap();
        for r in 0..3 {
            for c in 0..4 {
                let mut acc = 0.0f32;
                for k in 0..2 {
                    acc += pair.b[r * 2 + k] * pair.a[k * 4 + c];
                }
                assert!((acc - merged[r * 4 + c]).abs() < 1e-8);
            }
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
