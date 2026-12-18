use anyhow::{anyhow, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub struct StTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

pub struct SafetensorsFile {
    mmap: Mmap,
    data_offset: usize,
    pub path: PathBuf,
    pub tensors: HashMap<String, StTensor>,
    pub metadata: HashMap<String, String>,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let mmap = unsafe { Mmap::map(&f)? };
        if mmap.len() < 8 {
            return Err(anyhow!("safetensors too short"));
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_offset = 8 + hdr_len;
        if data_offset > mmap.len() {
            return Err(anyhow!("invalid safetensors header length"));
        }
        let val: serde_json::Value = serde_json::from_slice(&mmap[8..data_offset])?;
        let obj = val.as_object().ok_or_else(|| anyhow!("header not object"))?;
        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                if let Some(mobj) = v.as_object() {
                    for (mk, mv) in mobj {
                        if let Some(ms) = mv.as_str() {
                            metadata.insert(mk.clone(), ms.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype = v["dtype"].as_str().unwrap_or("").to_string();
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| anyhow!("missing shape for {k}"))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = v["data_offsets"]
                .as_array()
                .ok_or_else(|| anyhow!("missing offsets for {k}"))?;
            let start = offs[0].as_u64().unwrap_or(0) as usize;
            let end = offs[1].as_u64().unwrap_or(0) as usize;
            tensors.insert(k.clone(), StTensor { dtype, shape, start, end });
        }
        Ok(Self { mmap, data_offset, path: path.to_path_buf(), tensors, metadata })
    }

    pub fn tensor_file_loc(&self, name: &str) -> Result<(&Path, usize, &StTensor)> {
        let t = self.tensors.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        Ok((&self.path, self.data_offset + t.start, t))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&StTensor, &[u8])> {
        let t = self.tensors.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        let s = self.data_offset + t.start;
        let e = self.data_offset + t.end;
        Ok((t, &self.mmap[s..e]))
    }
}

pub struct ShardedSafetensors {
    shards: Vec<SafetensorsFile>,
    index: HashMap<String, usize>,
    pub dir: PathBuf,
}

impl ShardedSafetensors {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_filtered(path, None)
    }

    pub fn open_filtered(path: &Path, key_substr: Option<&str>) -> Result<Self> {
        if path.is_file() {
            let sf = SafetensorsFile::open(path)?;
            let mut index = HashMap::with_capacity(sf.tensors.len());
            for k in sf.tensors.keys() {
                index.insert(k.clone(), 0);
            }
            let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
            return Ok(Self { shards: vec![sf], index, dir });
        }
        if !path.is_dir() {
            return Err(anyhow!("safetensors path does not exist: {}", path.display()));
        }
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        for idx_name in &["model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"] {
            let idx_path = path.join(idx_name);
            if idx_path.is_file() {
                let raw = std::fs::read_to_string(&idx_path)?;
                let val: serde_json::Value = serde_json::from_str(&raw)?;
                if let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) {
                    let mut uniq: Vec<String> = wm
                        .iter()
                        .filter(|(k, _)| key_substr.map(|sub| k.contains(sub)).unwrap_or(true))
                        .filter_map(|(_, v)| v.as_str().map(|s| s.to_string()))
                        .collect();
                    uniq.sort();
                    uniq.dedup();
                    for u in uniq {
                        let cand = path.join(&u);
                        if cand.is_file() || key_substr.is_none() {
                            shard_paths.push(cand);
                        }
                    }
                }
                break;
            }
        }
        let trellis_idx = path.join("trellis.safetensors.index.json");
        if trellis_idx.is_file() {
            let raw = std::fs::read_to_string(&trellis_idx)?;
            let val: serde_json::Value = serde_json::from_str(&raw)?;
            if let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) {
                let mut uniq: Vec<String> = wm
                    .iter()
                    .filter(|(k, _)| key_substr.map(|sub| k.contains(sub) || k.starts_with("rotation.")).unwrap_or(true))
                    .filter_map(|(_, v)| v.as_str().map(|s| s.to_string()))
                    .collect();
                uniq.sort();
                uniq.dedup();
                for u in uniq {
                    let cand = path.join(&u);
                    if (cand.is_file() || key_substr.is_none()) && !shard_paths.contains(&cand) {
                        shard_paths.push(cand);
                    }
                }
            }
        }
        if shard_paths.is_empty() {
            for single in &["model.safetensors", "diffusion_pytorch_model.safetensors", "ae.safetensors"] {
                let p = path.join(single);
                if p.is_file() {
                    shard_paths.push(p);
                    break;
                }
            }
        }
        if shard_paths.is_empty() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(path)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                .collect();
            entries.sort();
            shard_paths = entries;
        }
        if !shard_paths.is_empty() && key_substr.map(|sub| sub.contains("ngram") || sub.contains("engram")).unwrap_or(true) {
            if let Ok(rd) = std::fs::read_dir(path) {
                let mut extras: Vec<PathBuf> = rd
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.is_file()
                            && p.extension().and_then(|s| s.to_str()) == Some("safetensors")
                            && p.file_name()
                                .and_then(|s| s.to_str())
                                .map(|n| {
                                    let l = n.to_ascii_lowercase();
                                    l.contains("ngram") || l.contains("engram")
                                })
                                .unwrap_or(false)
                    })
                    .collect();
                extras.sort();
                for ex in extras {
                    if !shard_paths.contains(&ex) {
                        shard_paths.push(ex);
                    }
                }
            }
        }
        if shard_paths.is_empty() {
            return Err(anyhow!("no .safetensors files found in {}", path.display()));
        }
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut index = HashMap::new();
        for sp in shard_paths {
            let sf = SafetensorsFile::open(&sp)?;
            let si = shards.len();
            for k in sf.tensors.keys() {
                index.insert(k.clone(), si);
            }
            shards.push(sf);
        }
        Ok(Self { shards, index, dir: path.to_path_buf() })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&StTensor, &[u8])> {
        let &si = self.index.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        self.shards[si].tensor_bytes(name)
    }

    pub fn tensor_file_loc(&self, name: &str) -> Result<(&Path, usize, &StTensor)> {
        let &si = self.index.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        self.shards[si].tensor_file_loc(name)
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.index.keys().map(|s| s.as_str()).collect()
    }

    pub fn metadata_values(&self, key: &str) -> Vec<&str> {
        self.shards
            .iter()
            .filter_map(|s| s.metadata.get(key).map(|v| v.as_str()))
            .collect()
    }
}
