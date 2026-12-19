use anyhow::{anyhow, Result};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

struct ShardFile {
    mmap: Mmap,
    data_base: usize,
    tensors: HashMap<String, TensorMeta>,
}

pub struct SafetensorsIndex {
    model_dir: PathBuf,
    weight_map: HashMap<String, String>,
    overlaid: HashSet<String>,
    shards: HashMap<String, ShardFile>,
}

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

impl SafetensorsIndex {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(model_dir.join("model.safetensors.index.json"))?;
        let idx: IndexJson = serde_json::from_str(&raw)?;
        let mut s = Self {
            model_dir: model_dir.to_path_buf(),
            weight_map: idx.weight_map,
            overlaid: HashSet::new(),
            shards: HashMap::new(),
        };
        let dspark_path = model_dir.join("dspark").join("dspark.safetensors");
        if dspark_path.is_file() {
            let _ = s.add_extra_file(&dspark_path, "__dspark__");
        }
        let engram_aux_path = model_dir.join("engram").join("engram_aux.safetensors");
        if engram_aux_path.is_file() {
            let _ = s.add_extra_file(&engram_aux_path, "__engram_aux__");
        }
        Ok(s)
    }

    fn add_extra_file(&mut self, file_path: &Path, key: &str) -> Result<usize> {
        let shard = Self::load_shard_path(file_path)?;
        let mut cnt = 0usize;
        for name in shard.tensors.keys() {
            self.weight_map.entry(name.clone()).or_insert_with(|| key.to_string());
            cnt += 1;
        }
        self.shards.insert(key.to_string(), shard);
        Ok(cnt)
    }

    pub fn is_janght(&self) -> bool {
        self.contains("layers.0.ffn.experts.gate_proj.jt_packed")
            || self.contains("layers.0.ffn.experts.down_proj.tq2_packed")
            || self.contains("layers.0.ffn.experts.down_proj.jt_packed")
    }

    #[allow(dead_code)]
    pub fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.weight_map.len()
    }

    pub fn evict_non_aux_shards(&mut self) {
        self.shards.retain(|k, _| k.starts_with("__"));
    }

    pub fn tensor_names(&self) -> Vec<String> {
        self.weight_map.keys().cloned().collect()
    }

    pub fn get_meta(&mut self, name: &str) -> Option<TensorMeta> {
        let shard_name = self.weight_map.get(name)?.clone();
        let shard = self.ensure_shard(&shard_name).ok()?;
        shard.tensors.get(name).cloned()
    }

    fn load_shard_path(path: &Path) -> Result<ShardFile> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(anyhow!("corrupt safetensors shard {}", path.display()));
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let hdr_end = 8 + hdr_len;
        if hdr_end > mmap.len() {
            return Err(anyhow!("safetensors header out of bounds in {}", path.display()));
        }
        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&mmap[8..hdr_end])?;
        let mut tensors = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            if let Ok(meta) = serde_json::from_value::<TensorMeta>(v) {
                tensors.insert(k, meta);
            }
        }
        Ok(ShardFile {
            mmap,
            data_base: hdr_end,
            tensors,
        })
    }

    pub fn add_overlay(&mut self, path: &Path) -> Result<usize> {
        let file_path = if path.is_dir() {
            let preferred = path.join("exl3_wo_b_l10_35_mia29.safetensors");
            if preferred.is_file() {
                preferred
            } else {
                let mut found = Vec::new();
                for entry in std::fs::read_dir(path)? {
                    let p = entry?.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                        found.push(p);
                    }
                }
                found.sort();
                if found.len() == 1 {
                    found.remove(0)
                } else {
                    return Err(anyhow!("specify exact overlay .safetensors file in {}", path.display()));
                }
            }
        } else {
            path.to_path_buf()
        };
        let shard = Self::load_shard_path(&file_path)?;
        let key = format!("__overlay__{}", self.shards.len());
        let mut n_over = 0usize;
        for name in shard.tensors.keys() {
            self.weight_map.insert(name.clone(), key.clone());
            self.overlaid.insert(name.clone());
            n_over += 1;
        }
        self.shards.insert(key, shard);
        Ok(n_over)
    }

    fn ensure_shard(&mut self, shard_name: &str) -> Result<&ShardFile> {
        if !self.shards.contains_key(shard_name) {
            let shard = Self::load_shard_path(&self.model_dir.join(shard_name))?;
            self.shards.insert(shard_name.to_string(), shard);
        }
        Ok(self.shards.get(shard_name).unwrap())
    }

    pub fn get_tensor(&mut self, name: &str) -> Result<(TensorMeta, &[u8])> {
        let shard_name = self
            .weight_map
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor {name}"))?
            .clone();
        let shard = self.ensure_shard(&shard_name)?;
        let meta = shard
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor {name} missing in shard {shard_name}"))?
            .clone();
        let start = shard.data_base + meta.data_offsets[0];
        let end = shard.data_base + meta.data_offsets[1];
        Ok((meta, &shard.mmap[start..end]))
    }

    pub fn is_overlaid(&self, name: &str) -> bool {
        self.overlaid.contains(name)
    }

    pub fn is_fp8_linear(&mut self, prefix: &str) -> bool {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.scale");
        if !self.contains(&wname) || !self.contains(&sname) {
            return false;
        }
        if !self.is_overlaid(&wname) && self.contains(&format!("{prefix}.trellis")) {
            return false;
        }
        self.get_tensor(&wname).map(|(m, _)| m.dtype == "F8_E4M3").unwrap_or(false)
    }

    pub fn is_fp4_linear(&mut self, prefix: &str) -> bool {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.scale");
        if !self.contains(&wname) || !self.contains(&sname) {
            return false;
        }
        if !self.is_overlaid(&wname) && self.contains(&format!("{prefix}.trellis")) {
            return false;
        }
        self.get_tensor(&wname).map(|(m, _)| m.dtype == "I8" || m.dtype == "U8").unwrap_or(false)
    }

    pub fn is_mxfp8_vec32(&mut self, prefix: &str) -> bool {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.scales");
        let bname = format!("{prefix}.biases");
        if !self.contains(&wname) || !self.contains(&sname) || self.contains(&bname) {
            return false;
        }
        let Some(wm) = self.get_meta(&wname) else {
            return false;
        };
        let Some(sm) = self.get_meta(&sname) else {
            return false;
        };
        if wm.shape.len() != 2 || sm.shape.len() != 2 || sm.shape[0] != wm.shape[0] {
            return false;
        }
        let k = sm.shape[1] * 32;
        match wm.dtype.as_str() {
            "F8_E4M3" | "U8" => wm.shape[1] == k,
            "U32" => wm.shape[1] * 4 == k,
            _ => false,
        }
    }

    pub fn is_affine_g64(&mut self, prefix: &str) -> bool {
        let wname = format!("{prefix}.weight");
        let sname = format!("{prefix}.scales");
        let bname = format!("{prefix}.biases");
        if !self.contains(&wname) || !self.contains(&sname) || !self.contains(&bname) {
            return false;
        }
        self.get_tensor(&wname)
            .map(|(m, _)| m.shape.len() == 2 && m.dtype == "U32")
            .unwrap_or(false)
    }

    pub fn is_dense_f16_linear(&mut self, prefix: &str) -> bool {
        let wname = format!("{prefix}.weight");
        if !self.contains(&wname)
            || self.contains(&format!("{prefix}.scale"))
            || self.contains(&format!("{prefix}.scales"))
            || self.contains(&format!("{prefix}.trellis"))
        {
            return false;
        }
        self.get_tensor(&wname)
            .map(|(m, _)| m.shape.len() == 2 && matches!(m.dtype.as_str(), "F16" | "BF16" | "F32"))
            .unwrap_or(false)
    }

    pub fn exl3_shape_and_bits(&mut self, prefix: &str) -> Result<(usize, usize, usize)> {
        let (meta, _) = self.get_tensor(&format!("{prefix}.trellis"))?;
        if meta.shape.len() != 3 {
            return Err(anyhow!("unexpected trellis shape {:?} for {prefix}", meta.shape));
        }
        let k = meta.shape[0] * 16;
        let n = meta.shape[1] * 16;
        let tile_u16 = meta.shape[2];
        if tile_u16 < 16 || (tile_u16 % 8) != 0 {
            return Err(anyhow!("unexpected trellis tile_u16={tile_u16} for {prefix}"));
        }
        let halves = tile_u16 / 8;
        let bits_code = if self.contains(&format!("{prefix}.mcg")) {
            200 + halves
        } else if (halves & 1) == 1 {
            100 + halves
        } else {
            halves / 2
        };
        Ok((k, n, bits_code))
    }
}
