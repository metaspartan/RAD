use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: [u64; 8],
    pub ggml_type: u32,
    pub offset: u64,
    pub size: u64,
    pub shard_idx: usize,
}

pub struct GgufFile {
    mmaps: Vec<Mmap>,
    shard_paths: Vec<std::path::PathBuf>,
    pub kv: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    pub version: u32,
}

fn parse_single_shard(
    p: &Path,
    shard_idx: usize,
    kv: &mut HashMap<String, Value>,
    tensors: &mut HashMap<String, TensorInfo>,
    keep_kv: bool,
) -> std::io::Result<(Mmap, u32)> {
    let f = File::open(p)?;
    let mmap = unsafe { Mmap::map(&f)? };
    let mut c = Cursor { b: &mmap[..], pos: 0 };
    let mut magic = [0u8; 4];
    c.read_into(&mut magic);
    assert_eq!(magic, GGUF_MAGIC, "not a gguf file");
    let version = c.u32();
    assert!(version >= 2 && version <= 3, "unsupported gguf v{version}");
    let n_tensors = c.u64();
    let n_kv = c.u64();
    let mut local_align = 32usize;
    for _ in 0..n_kv {
        let key = c.string();
        let val = c.value();
        if key == "general.alignment" {
            local_align = match val {
                Value::U32(v) => v as usize,
                Value::U64(v) => v as usize,
                Value::I32(v) => v as usize,
                _ => 32,
            };
        }
        if keep_kv {
            kv.insert(key, val);
        } else {
            kv.entry(key).or_insert(val);
        }
    }
    let mut raw_tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = c.string();
        let n_dims = c.u32();
        let mut dims = [1u64; 8];
        for i in 0..n_dims as usize {
            let v = c.u64();
            if i < dims.len() {
                dims[i] = v;
            }
        }
        let ggml_type = c.u32();
        let rel_offset = c.u64();
        let tsize = tensor_byte_size(ggml_type, &dims[..(n_dims as usize).min(dims.len())]);
        raw_tensors.push((name, n_dims, dims, ggml_type, rel_offset, tsize));
    }
    let data_start = c.align(local_align) as u64;
    for (name, n_dims, dims, ggml_type, rel_offset, size) in raw_tensors {
        tensors.insert(
            name.clone(),
            TensorInfo {
                name,
                n_dims,
                dims,
                ggml_type,
                offset: data_start + rel_offset,
                size,
                shard_idx,
            },
        );
    }
    Ok((mmap, version))
}

fn discover_ngram_companion(first_path: &Path) -> Option<std::path::PathBuf> {
    if let Ok(env_p) = std::env::var("RAD_NGRAM_PATH") {
        let p = std::path::PathBuf::from(env_p.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let parent = first_path.parent().unwrap_or_else(|| Path::new("."));
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    for dir in [parent.join("ngram"), parent.to_path_buf(), parent.parent().map(|p| p.join("ngram")).unwrap_or_default()] {
        if dir.as_os_str().is_empty() || !dir.is_dir() {
            continue;
        }
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if !p.is_file() || p == first_path {
                    continue;
                }
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                if (fname.ends_with(".gguf") || fname.ends_with(".gguf_file"))
                    && (fname.contains("ngram") || fname.contains("engram") || fname.contains("ple"))
                {
                    cands.push(p);
                }
            }
        }
    }
    if cands.is_empty() {
        return None;
    }
    cands.sort_by_key(|p| {
        let s = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        let rank = if s.contains("bf16") { 0usize } else if s.contains("q8_0") { 1usize } else { 2usize };
        (rank, s)
    });
    cands.into_iter().next()
}

fn discover_split_shards(p: &Path, split_count: usize) -> Vec<std::path::PathBuf> {
    let fname = match p.file_name().and_then(|s| s.to_str()) {
        Some(s) => s,
        None => return vec![p.to_path_buf()],
    };
    let parent = p.parent().unwrap_or_else(|| Path::new("."));
    let stem = match fname.strip_suffix(".gguf") {
        Some(s) => s,
        None => return vec![p.to_path_buf()],
    };
    if let Some(of_pos) = stem.rfind("-of-") {
        let left = &stem[..of_pos];
        let total_str = &stem[of_pos + 4..];
        if let Some(dash_pos) = left.rfind('-') {
            let prefix = &left[..dash_pos];
            let idx_str = &left[dash_pos + 1..];
            let width = idx_str.len().max(5);
            if let Ok(total) = total_str.parse::<usize>() {
                let count = split_count.max(total);
                let mut paths = Vec::with_capacity(count);
                for i in 1..=count {
                    let cand = parent.join(format!("{prefix}-{i:0width$}-of-{count:0width$}.gguf"));
                    if cand.exists() {
                        paths.push(cand);
                    }
                }
                if paths.len() == count {
                    return paths;
                }
                if count == 2 && paths.len() == 1 {
                    if let Some(ng) = discover_ngram_companion(&paths[0]) {
                        paths.push(ng);
                        return paths;
                    }
                }
            }
        }
    }
    if split_count == 2 {
        if let Some(ng) = discover_ngram_companion(p) {
            return vec![p.to_path_buf(), ng];
        }
    }
    vec![p.to_path_buf()]
}

impl GgufFile {
    pub fn open(p: &Path) -> std::io::Result<Self> {
        let mut kv = HashMap::new();
        let mut tensors = HashMap::new();
        let initial_shards = discover_split_shards(p, 1);
        let first_path = &initial_shards[0];
        let (first_mmap, version) = parse_single_shard(first_path, 0, &mut kv, &mut tensors, true)?;
        let split_count = match kv.get("split.count") {
            Some(Value::U16(v)) => *v as usize,
            Some(Value::U32(v)) => *v as usize,
            Some(Value::U64(v)) => *v as usize,
            Some(Value::I32(v)) => (*v).max(1) as usize,
            _ => initial_shards.len(),
        };
        let mut shards = if split_count > 1 {
            discover_split_shards(first_path, split_count)
        } else {
            vec![first_path.clone()]
        };
        if shards.len() == 1 {
            let needs_companion = kv.keys().any(|k| k.contains(".ple.") || k.contains(".engram."))
                && !tensors.keys().any(|k| k.contains("ngram") || k.contains("engram_table"));
            if needs_companion {
                if let Some(ng) = discover_ngram_companion(first_path) {
                    shards.push(ng);
                }
            }
        }
        let mut mmaps = Vec::with_capacity(shards.len());
        mmaps.push(first_mmap);
        for (idx, sp) in shards.iter().enumerate().skip(1) {
            let (m, _) = parse_single_shard(sp, idx, &mut kv, &mut tensors, false)?;
            mmaps.push(m);
        }
        Ok(Self { mmaps, shard_paths: shards, kv, tensors, version })
    }

    pub fn shard_count(&self) -> usize {
        self.mmaps.len()
    }

    pub fn shard_paths(&self) -> &[std::path::PathBuf] {
        &self.shard_paths
    }

    pub fn tensor_shard_path(&self, name: &str) -> Option<&Path> {
        let t = self.tensors.get(name)?;
        self.shard_paths.get(t.shard_idx).map(|p| p.as_path())
    }

    pub fn tensor_file_loc(&self, name: &str) -> Option<(&Path, u64, u64, u32)> {
        let t = self.tensors.get(name)?;
        let p = self.shard_paths.get(t.shard_idx)?.as_path();
        Some((p, t.offset, t.size, t.ggml_type))
    }

    pub fn kv_u64_arr(&self, k: &str) -> Option<Vec<u64>> {
        match self.kv.get(k)? {
            Value::Arr(a) => Some(
                a.iter()
                    .filter_map(|v| match v {
                        Value::U64(x) => Some(*x),
                        Value::I64(x) => Some(*x as u64),
                        Value::U32(x) => Some(*x as u64),
                        Value::I32(x) => Some(*x as u64),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensors.get(name)?;
        let m = self.mmaps.get(t.shard_idx)?;
        Some(&m[t.offset as usize..(t.offset + t.size) as usize])
    }

    pub fn kv_u64(&self, k: &str) -> Option<u64> {
        match self.kv.get(k)? {
            Value::U64(v) => Some(*v),
            Value::U32(v) => Some(*v as u64),
            Value::I32(v) => Some(*v as u64),
            Value::I64(v) => Some(*v as u64),
            _ => None,
        }
    }

    pub fn kv_f32(&self, k: &str) -> Option<f32> {
        match self.kv.get(k)? {
            Value::F32(v) => Some(*v),
            Value::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn kv_str(&self, k: &str) -> Option<&str> {
        match self.kv.get(k)? {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn kv_bool(&self, k: &str) -> Option<bool> {
        match self.kv.get(k)? {
            Value::Bool(b) => Some(*b),
            Value::U8(v) => Some(*v != 0),
            Value::U32(v) => Some(*v != 0),
            Value::I32(v) => Some(*v != 0),
            _ => None,
        }
    }

    pub fn kv_u32_arr(&self, k: &str) -> Option<Vec<u32>> {
        match self.kv.get(k)? {
            Value::Arr(a) => Some(
                a.iter()
                    .filter_map(|v| match v {
                        Value::U32(x) => Some(*x),
                        Value::I32(x) => Some(*x as u32),
                        Value::U64(x) => Some(*x as u32),
                        Value::I64(x) => Some(*x as u32),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn kv_i32_arr(&self, k: &str) -> Option<Vec<i32>> {
        match self.kv.get(k)? {
            Value::Arr(a) => Some(
                a.iter()
                    .filter_map(|v| match v {
                        Value::I32(x) => Some(*x),
                        Value::U32(x) => Some(*x as i32),
                        Value::I8(x) => Some(*x as i32),
                        Value::U8(x) => Some(*x as i32),
                        Value::I64(x) => Some(*x as i32),
                        Value::U64(x) => Some(*x as i32),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn kv_str_arr(&self, k: &str) -> Option<Vec<String>> {
        match self.kv.get(k)? {
            Value::Arr(a) => Some(
                a.iter()
                    .filter_map(|v| match v {
                        Value::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn kv_bool_arr(&self, k: &str) -> Option<Vec<bool>> {
        match self.kv.get(k)? {
            Value::Arr(a) => Some(
                a.iter()
                    .map(|v| match v {
                        Value::Bool(b) => *b,
                        Value::U8(x) => *x != 0,
                        Value::I32(x) => *x != 0,
                        Value::U32(x) => *x != 0,
                        _ => false,
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn kv_f32_arr(&self, k: &str) -> Option<Vec<f32>> {
        match self.kv.get(k)? {
            Value::Arr(a) => Some(
                a.iter()
                    .filter_map(|v| match v {
                        Value::F32(x) => Some(*x),
                        Value::F64(x) => Some(*x as f32),
                        Value::I32(x) => Some(*x as f32),
                        Value::U32(x) => Some(*x as f32),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        }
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
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        41 => "Q1_0",
        42 => "Q2_0",
        43 => "F8_E4M3",
        142 => "PQ2_0",
        143 => "PTQ1_0",
        144 => "PQ1_0",
        145 => "PQ2_0M",
        _ => "UNKNOWN",
    }
}

pub fn ggml_type_block(t: u32) -> (u64, u64) {
    match t {
        0 => (1, 4),
        1 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        25 => (1, 2),
        26 => (1, 4),
        27 => (1, 8),
        28 => (1, 8),
        29 => (256, 56),
        30 => (1, 2),
        34 => (256, 54),
        35 => (256, 66),
        39 => (32, 17),
        40 => (64, 36),
        41 => (128, 18),
        42 => (64, 18),
        43 => (1, 1),
        142 => (128, 34),
        143 => (128, 28),
        144 => (64, 10),
        145 => (128, 36),
        _ => panic!("unsupported ggml_type {t}"),
    }
}

fn tensor_byte_size(t: u32, dims: &[u64]) -> u64 {
    let (block, bsize) = ggml_type_block(t);
    if dims.is_empty() {
        return 0;
    }
    let row_blocks = dims[0].div_ceil(block);
    let rows: u64 = dims[1..].iter().product();
    row_blocks * bsize * rows
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_into(&mut self, out: &mut [u8]) {
        out.copy_from_slice(&self.b[self.pos..self.pos + out.len()]);
        self.pos += out.len();
    }
    fn u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.read_into(&mut b);
        u32::from_le_bytes(b)
    }
    fn u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.read_into(&mut b);
        u64::from_le_bytes(b)
    }
    fn string(&mut self) -> String {
        let n = self.u64() as usize;
        let s = String::from_utf8_lossy(&self.b[self.pos..self.pos + n]).into_owned();
        self.pos += n;
        s
    }
    fn align(&mut self, a: usize) -> usize {
        self.pos = (self.pos + a - 1) & !(a - 1);
        self.pos
    }
    fn value(&mut self) -> Value {
        let t = self.u32();
        self.value_of_type(t)
    }
    fn value_of_type(&mut self, t: u32) -> Value {
        match t {
            0 => Value::U8({ let mut b = [0; 1]; self.read_into(&mut b); b[0] }),
            1 => Value::I8({ let mut b = [0; 1]; self.read_into(&mut b); b[0] as i8 }),
            2 => Value::U16({ let mut b = [0; 2]; self.read_into(&mut b); u16::from_le_bytes(b) }),
            3 => Value::I16({ let mut b = [0; 2]; self.read_into(&mut b); i16::from_le_bytes(b) }),
            4 => Value::U32(self.u32()),
            5 => Value::I32(self.u32() as i32),
            6 => Value::F32(f32::from_bits(self.u32())),
            7 => Value::Bool({ let mut b = [0; 1]; self.read_into(&mut b); b[0] != 0 }),
            8 => Value::Str(self.string()),
            9 => {
                let et = self.u32();
                let n = self.u64() as usize;
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.value_of_type(et));
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()),
            11 => Value::I64(self.u64() as i64),
            12 => Value::F64(f64::from_bits(self.u64())),
            _ => panic!("unknown gguf kv type {t} pos={}", self.pos),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip_minimal() {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC);
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        let key = b"inkling.test";
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key);
        b.extend_from_slice(&8u32.to_le_bytes());
        let val = b"inkling2_loop";
        b.extend_from_slice(&(val.len() as u64).to_le_bytes());
        b.extend_from_slice(val);
        while b.len() % 32 != 0 {
            b.push(0);
        }
        let dir = std::env::temp_dir().join("rad_gguf_test.gguf");
        std::fs::write(&dir, &b).unwrap();
        let g = GgufFile::open(&dir).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.kv_str("inkling.test"), Some("inkling2_loop"));
        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn tensor_5d_header_roundtrip() {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC);
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        let name = b"patch_embedding.weight";
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&5u32.to_le_bytes());
        for d in [2u64, 2, 1, 4, 8] {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend_from_slice(&vec![0u8; 2 * 2 * 1 * 4 * 8 * 4]);
        let dir = std::env::temp_dir().join("rad_gguf_5d_test.gguf");
        std::fs::write(&dir, &b).unwrap();
        let g = GgufFile::open(&dir).unwrap();
        let t = g.tensors.get("patch_embedding.weight").unwrap();
        assert_eq!(t.n_dims, 5);
        assert_eq!(&t.dims[..5], &[2, 2, 1, 4, 8]);
        assert_eq!(t.size, 128 * 4);
        std::fs::remove_file(&dir).ok();
    }
}
