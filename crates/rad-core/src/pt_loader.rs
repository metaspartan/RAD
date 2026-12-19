use anyhow::{anyhow, bail, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtDtype {
    F32,
    F16,
    Bf16,
    F64,
    I64,
    I32,
    I16,
    U8,
}

impl PtDtype {
    pub fn elem_size(self) -> usize {
        match self {
            PtDtype::F32 | PtDtype::I32 => 4,
            PtDtype::F16 | PtDtype::Bf16 | PtDtype::I16 => 2,
            PtDtype::F64 | PtDtype::I64 => 8,
            PtDtype::U8 => 1,
        }
    }

    fn from_storage_name(name: &str) -> Option<Self> {
        match name {
            "FloatStorage" => Some(PtDtype::F32),
            "HalfStorage" => Some(PtDtype::F16),
            "BFloat16Storage" => Some(PtDtype::Bf16),
            "DoubleStorage" => Some(PtDtype::F64),
            "LongStorage" => Some(PtDtype::I64),
            "IntStorage" => Some(PtDtype::I32),
            "ShortStorage" => Some(PtDtype::I16),
            "ByteStorage" | "CharStorage" | "BoolStorage" => Some(PtDtype::U8),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PtTensor {
    pub name: String,
    pub dtype: PtDtype,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub storage_offset: usize,
    pub data_offset: usize,
    pub data_len: usize,
}

#[derive(Debug, Clone)]
struct ZipEntry {
    data_offset: usize,
    size: usize,
    method: u16,
}

pub struct PtArchive {
    mmap: Mmap,
    pub tensors: HashMap<String, PtTensor>,
    pub metadata: serde_json::Value,
}

fn read_u16_le(b: &[u8], off: usize) -> Result<u16> {
    if off + 2 > b.len() {
        bail!("unexpected EOF reading u16 at {off}");
    }
    Ok(u16::from_le_bytes([b[off], b[off + 1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Result<u32> {
    if off + 4 > b.len() {
        bail!("unexpected EOF reading u32 at {off}");
    }
    Ok(u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]))
}

fn read_u64_le(b: &[u8], off: usize) -> Result<u64> {
    if off + 8 > b.len() {
        bail!("unexpected EOF reading u64 at {off}");
    }
    Ok(u64::from_le_bytes([
        b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6], b[off + 7],
    ]))
}

fn parse_zip_entries(buf: &[u8]) -> Result<HashMap<String, ZipEntry>> {
    if buf.len() < 22 {
        bail!("file too small to be a PyTorch zip archive");
    }
    let search_start = buf.len().saturating_sub(65557);
    let mut eocd_pos = None;
    let mut p = buf.len() - 22;
    loop {
        if buf[p] == 0x50 && buf[p + 1] == 0x4b && buf[p + 2] == 0x05 && buf[p + 3] == 0x06 {
            eocd_pos = Some(p);
            break;
        }
        if p == search_start {
            break;
        }
        p -= 1;
    }
    let eocd = eocd_pos.ok_or_else(|| anyhow!("missing ZIP EOCD signature in .pt archive"))?;
    let mut cd_entries = read_u16_le(buf, eocd + 10)? as u64;
    let mut cd_offset = read_u32_le(buf, eocd + 16)? as u64;

    if (cd_entries == 0xFFFF || cd_offset == 0xFFFF_FFFF) && eocd >= 20 {
        let loc = eocd - 20;
        if buf[loc..loc + 4] == [0x50, 0x4b, 0x06, 0x07] {
            let z64_off = read_u64_le(buf, loc + 8)? as usize;
            if z64_off + 56 <= buf.len() && buf[z64_off..z64_off + 4] == [0x50, 0x4b, 0x06, 0x06] {
                cd_entries = read_u64_le(buf, z64_off + 32)?;
                cd_offset = read_u64_le(buf, z64_off + 48)?;
            }
        }
    }

    let mut entries = HashMap::new();
    let mut off = cd_offset as usize;
    for _ in 0..cd_entries {
        if off + 46 > buf.len() || buf[off..off + 4] != [0x50, 0x4b, 0x01, 0x02] {
            bail!("corrupt ZIP central directory entry at {off}");
        }
        let method = read_u16_le(buf, off + 10)?;
        let comp_sz_32 = read_u32_le(buf, off + 20)? as u64;
        let uncomp_sz_32 = read_u32_le(buf, off + 24)? as u64;
        let name_len = read_u16_le(buf, off + 28)? as usize;
        let extra_len = read_u16_le(buf, off + 30)? as usize;
        let comment_len = read_u16_le(buf, off + 32)? as usize;
        let local_hdr_32 = read_u32_le(buf, off + 42)? as u64;

        let name_start = off + 46;
        let extra_start = name_start + name_len;
        let next_off = extra_start + extra_len + comment_len;
        if next_off > buf.len() {
            bail!("ZIP entry extends past EOF");
        }
        let name = String::from_utf8_lossy(&buf[name_start..name_start + name_len]).into_owned();

        let mut size = uncomp_sz_32;
        let mut local_hdr = local_hdr_32;
        if uncomp_sz_32 == 0xFFFF_FFFF || comp_sz_32 == 0xFFFF_FFFF || local_hdr_32 == 0xFFFF_FFFF {
            let mut ep = extra_start;
            let extra_end = extra_start + extra_len;
            while ep + 4 <= extra_end {
                let tag = read_u16_le(buf, ep)?;
                let sz = read_u16_le(buf, ep + 2)? as usize;
                let mut cur = ep + 4;
                if tag == 0x0001 {
                    if uncomp_sz_32 == 0xFFFF_FFFF && cur + 8 <= ep + 4 + sz {
                        size = read_u64_le(buf, cur)?;
                        cur += 8;
                    }
                    if comp_sz_32 == 0xFFFF_FFFF && cur + 8 <= ep + 4 + sz {
                        cur += 8;
                    }
                    if local_hdr_32 == 0xFFFF_FFFF && cur + 8 <= ep + 4 + sz {
                        local_hdr = read_u64_le(buf, cur)?;
                    }
                    break;
                }
                ep += 4 + sz;
            }
        }

        let lh = local_hdr as usize;
        if lh + 30 > buf.len() || buf[lh..lh + 4] != [0x50, 0x4b, 0x03, 0x04] {
            bail!("corrupt ZIP local header for {name} at {lh}");
        }
        let l_name_len = read_u16_le(buf, lh + 26)? as usize;
        let l_extra_len = read_u16_le(buf, lh + 28)? as usize;
        let data_offset = lh + 30 + l_name_len + l_extra_len;
        let size_usize = size as usize;
        if data_offset + size_usize > buf.len() {
            bail!("ZIP payload for {name} extends past EOF");
        }
        entries.insert(name, ZipEntry { data_offset, size: size_usize, method });
        off = next_off;
    }
    Ok(entries)
}

#[derive(Debug, Clone)]
enum PklVal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes,
    Tuple(Vec<PklVal>),
    List(Vec<PklVal>),
    Dict(Vec<(String, PklVal)>),
    Global(String, String),
    Storage {
        dtype: PtDtype,
        key: String,
    },
    Tensor {
        dtype: PtDtype,
        storage_key: String,
        storage_offset: usize,
        shape: Vec<usize>,
        strides: Vec<usize>,
    },
    Mark,
}

impl PklVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            PklVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            PklVal::Int(v) => Some(*v),
            PklVal::Bool(b) => Some(if *b { 1 } else { 0 }),
            _ => None,
        }
    }

    fn to_json(&self) -> serde_json::Value {
        match self {
            PklVal::None => serde_json::Value::Null,
            PklVal::Bool(b) => serde_json::Value::Bool(*b),
            PklVal::Int(i) => serde_json::Value::Number((*i).into()),
            PklVal::Float(f) => serde_json::Number::from_f64(*f)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
            PklVal::Str(s) => serde_json::Value::String(s.clone()),
            PklVal::Tuple(v) | PklVal::List(v) => {
                serde_json::Value::Array(v.iter().map(|x| x.to_json()).collect())
            }
            PklVal::Dict(pairs) => {
                let mut map = serde_json::Map::new();
                for (k, v) in pairs {
                    if !matches!(v, PklVal::Tensor { .. } | PklVal::Storage { .. }) {
                        map.insert(k.clone(), v.to_json());
                    }
                }
                serde_json::Value::Object(map)
            }
            _ => serde_json::Value::Null,
        }
    }
}

struct PickleVm<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<PklVal>,
    memo: HashMap<u32, PklVal>,
    next_memo: u32,
}

impl<'a> PickleVm<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            stack: Vec::with_capacity(256),
            memo: HashMap::new(),
            next_memo: 0,
        }
    }

    fn read_u8(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            bail!("pickle EOF");
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            bail!("pickle EOF reading {n} bytes at {}", self.pos);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_line(&mut self) -> Result<String> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            bail!("pickle unterminated line");
        }
        let s = String::from_utf8_lossy(&self.data[start..self.pos]).trim_end_matches('\r').to_string();
        self.pos += 1;
        Ok(s)
    }

    fn pop(&mut self) -> Result<PklVal> {
        self.stack.pop().ok_or_else(|| anyhow!("pickle stack underflow"))
    }

    fn pop_mark(&mut self) -> Result<Vec<PklVal>> {
        let mut items = Vec::new();
        while let Some(v) = self.stack.pop() {
            if matches!(v, PklVal::Mark) {
                items.reverse();
                return Ok(items);
            }
            items.push(v);
        }
        bail!("pickle missing MARK on stack");
    }

    fn parse_usize_seq(v: &PklVal) -> Vec<usize> {
        match v {
            PklVal::Tuple(items) | PklVal::List(items) => {
                items.iter().filter_map(|x| x.as_i64().map(|n| n.max(0) as usize)).collect()
            }
            _ => Vec::new(),
        }
    }

    fn eval_reduce(&self, func: PklVal, args: PklVal) -> Result<PklVal> {
        let arg_items = match args {
            PklVal::Tuple(v) => v,
            other => vec![other],
        };
        match func {
            PklVal::Global(ref module, ref name) => {
                if module == "collections" && name == "OrderedDict" {
                    let mut pairs = Vec::new();
                    if let Some(PklVal::List(entries) | PklVal::Tuple(entries)) = arg_items.first() {
                        for ent in entries {
                            if let PklVal::Tuple(kv) | PklVal::List(kv) = ent {
                                if kv.len() == 2 {
                                    let k = kv[0].as_str().map(|s| s.to_string()).unwrap_or_else(|| format!("{:?}", kv[0]));
                                    pairs.push((k, kv[1].clone()));
                                }
                            }
                        }
                    }
                    return Ok(PklVal::Dict(pairs));
                }
                if (name == "_rebuild_tensor_v2" || name == "_rebuild_tensor" || name == "_rebuild_tensor_v3")
                    && arg_items.len() >= 4
                {
                    if let PklVal::Storage { dtype, ref key, .. } = arg_items[0] {
                        let storage_offset = arg_items[1].as_i64().unwrap_or(0).max(0) as usize;
                        let shape = Self::parse_usize_seq(&arg_items[2]);
                        let strides = Self::parse_usize_seq(&arg_items[3]);
                        return Ok(PklVal::Tensor {
                            dtype,
                            storage_key: key.clone(),
                            storage_offset,
                            shape,
                            strides,
                        });
                    }
                }
                if name == "rebuild_tensor_v2" && arg_items.len() >= 4 {
                    if let PklVal::Storage { dtype, ref key, .. } = arg_items[0] {
                        let storage_offset = arg_items[1].as_i64().unwrap_or(0).max(0) as usize;
                        let shape = Self::parse_usize_seq(&arg_items[2]);
                        let strides = Self::parse_usize_seq(&arg_items[3]);
                        return Ok(PklVal::Tensor {
                            dtype,
                            storage_key: key.clone(),
                            storage_offset,
                            shape,
                            strides,
                        });
                    }
                }
                Ok(PklVal::None)
            }
            _ => Ok(PklVal::None),
        }
    }

    fn eval_persid(&self, pid: PklVal) -> Result<PklVal> {
        let items = match pid {
            PklVal::Tuple(v) => v,
            other => return Ok(other),
        };
        if items.len() >= 5 && items[0].as_str() == Some("storage") {
            let dtype = match &items[1] {
                PklVal::Global(_, name) => PtDtype::from_storage_name(name)
                    .ok_or_else(|| anyhow!("unsupported PyTorch storage dtype {name}"))?,
                _ => bail!("invalid PyTorch storage type in BINPERSID"),
            };
            let key = items[2]
                .as_str()
                .ok_or_else(|| anyhow!("invalid storage key in BINPERSID"))?
                .to_string();
            let _num_elems = items[4].as_i64().unwrap_or(0).max(0) as usize;
            return Ok(PklVal::Storage { dtype, key });
        }
        Ok(PklVal::Tuple(items))
    }

    fn run(&mut self) -> Result<PklVal> {
        loop {
            let op = self.read_u8()?;
            match op {
                0x80 => {
                    let _proto = self.read_u8()?;
                }
                0x95 => {
                    let _frame_len = self.read_exact(8)?;
                }
                b'.' => {
                    return self.pop();
                }
                b'(' => {
                    self.stack.push(PklVal::Mark);
                }
                b'0' => {
                    let _ = self.pop()?;
                }
                b'1' => {
                    let _ = self.pop_mark()?;
                }
                b'2' => {
                    let top = self.stack.last().cloned().ok_or_else(|| anyhow!("DUP on empty stack"))?;
                    self.stack.push(top);
                }
                b'}' => {
                    self.stack.push(PklVal::Dict(Vec::new()));
                }
                b']' => {
                    self.stack.push(PklVal::List(Vec::new()));
                }
                b')' => {
                    self.stack.push(PklVal::Tuple(Vec::new()));
                }
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(PklVal::Tuple(items));
                }
                0x85 => {
                    let a = self.pop()?;
                    self.stack.push(PklVal::Tuple(vec![a]));
                }
                0x86 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(PklVal::Tuple(vec![a, b]));
                }
                0x87 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(PklVal::Tuple(vec![a, b, c]));
                }
                b'l' => {
                    let items = self.pop_mark()?;
                    self.stack.push(PklVal::List(items));
                }
                b'd' => {
                    let items = self.pop_mark()?;
                    let mut pairs = Vec::with_capacity(items.len() / 2);
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        let ks = k.as_str().map(|s| s.to_string()).unwrap_or_else(|| format!("{k:?}"));
                        pairs.push((ks, v));
                    }
                    self.stack.push(PklVal::Dict(pairs));
                }
                b'a' => {
                    let val = self.pop()?;
                    let top = self.stack.last_mut().ok_or_else(|| anyhow!("APPEND empty stack"))?;
                    if let PklVal::List(v) = top {
                        v.push(val);
                    }
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    let top = self.stack.last_mut().ok_or_else(|| anyhow!("APPENDS empty stack"))?;
                    if let PklVal::List(v) = top {
                        v.extend(items);
                    }
                }
                b's' => {
                    let val = self.pop()?;
                    let key = self.pop()?;
                    let ks = key.as_str().map(|s| s.to_string()).unwrap_or_else(|| format!("{key:?}"));
                    let top = self.stack.last_mut().ok_or_else(|| anyhow!("SETITEM empty stack"))?;
                    if let PklVal::Dict(pairs) = top {
                        if let Some(ex) = pairs.iter_mut().find(|(k, _)| k == &ks) {
                            ex.1 = val;
                        } else {
                            pairs.push((ks, val));
                        }
                    }
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    let top = self.stack.last_mut().ok_or_else(|| anyhow!("SETITEMS empty stack"))?;
                    if let PklVal::Dict(pairs) = top {
                        let mut it = items.into_iter();
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            let ks = k.as_str().map(|s| s.to_string()).unwrap_or_else(|| format!("{k:?}"));
                            if let Some(ex) = pairs.iter_mut().find(|(ek, _)| ek == &ks) {
                                ex.1 = v;
                            } else {
                                pairs.push((ks, v));
                            }
                        }
                    }
                }
                b'q' => {
                    let idx = self.read_u8()? as u32;
                    let top = self.stack.last().cloned().ok_or_else(|| anyhow!("BINPUT empty stack"))?;
                    self.memo.insert(idx, top);
                }
                b'r' => {
                    let b = self.read_exact(4)?;
                    let idx = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    let top = self.stack.last().cloned().ok_or_else(|| anyhow!("LONG_BINPUT empty stack"))?;
                    self.memo.insert(idx, top);
                }
                0x94 => {
                    let idx = self.next_memo;
                    self.next_memo += 1;
                    let top = self.stack.last().cloned().ok_or_else(|| anyhow!("MEMOIZE empty stack"))?;
                    self.memo.insert(idx, top);
                }
                b'h' => {
                    let idx = self.read_u8()? as u32;
                    let v = self.memo.get(&idx).cloned().ok_or_else(|| anyhow!("missing memo {idx}"))?;
                    self.stack.push(v);
                }
                b'j' => {
                    let b = self.read_exact(4)?;
                    let idx = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    let v = self.memo.get(&idx).cloned().ok_or_else(|| anyhow!("missing memo {idx}"))?;
                    self.stack.push(v);
                }
                b'K' => {
                    let v = self.read_u8()? as i64;
                    self.stack.push(PklVal::Int(v));
                }
                b'M' => {
                    let b = self.read_exact(2)?;
                    let v = u16::from_le_bytes([b[0], b[1]]) as i64;
                    self.stack.push(PklVal::Int(v));
                }
                b'J' => {
                    let b = self.read_exact(4)?;
                    let v = i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64;
                    self.stack.push(PklVal::Int(v));
                }
                0x8a => {
                    let n = self.read_u8()? as usize;
                    let b = self.read_exact(n)?;
                    let v = decode_signed_le(b);
                    self.stack.push(PklVal::Int(v));
                }
                0x8b => {
                    let nb = self.read_exact(4)?;
                    let n = i32::from_le_bytes([nb[0], nb[1], nb[2], nb[3]]).max(0) as usize;
                    let b = self.read_exact(n)?;
                    let v = decode_signed_le(b);
                    self.stack.push(PklVal::Int(v));
                }
                b'I' => {
                    let line = self.read_line()?;
                    if line == "01" {
                        self.stack.push(PklVal::Bool(true));
                    } else if line == "00" {
                        self.stack.push(PklVal::Bool(false));
                    } else {
                        self.stack.push(PklVal::Int(line.parse::<i64>().unwrap_or(0)));
                    }
                }
                b'G' => {
                    let b = self.read_exact(8)?;
                    let v = f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    self.stack.push(PklVal::Float(v));
                }
                b'N' => {
                    self.stack.push(PklVal::None);
                }
                0x88 => {
                    self.stack.push(PklVal::Bool(true));
                }
                0x89 => {
                    self.stack.push(PklVal::Bool(false));
                }
                b'X' => {
                    let nb = self.read_exact(4)?;
                    let n = u32::from_le_bytes([nb[0], nb[1], nb[2], nb[3]]) as usize;
                    let b = self.read_exact(n)?;
                    self.stack.push(PklVal::Str(String::from_utf8_lossy(b).into_owned()));
                }
                0x8c => {
                    let n = self.read_u8()? as usize;
                    let b = self.read_exact(n)?;
                    self.stack.push(PklVal::Str(String::from_utf8_lossy(b).into_owned()));
                }
                0x8d => {
                    let nb = self.read_exact(8)?;
                    let n = u64::from_le_bytes([nb[0], nb[1], nb[2], nb[3], nb[4], nb[5], nb[6], nb[7]]) as usize;
                    let b = self.read_exact(n)?;
                    self.stack.push(PklVal::Str(String::from_utf8_lossy(b).into_owned()));
                }
                b'T' => {
                    let nb = self.read_exact(4)?;
                    let n = u32::from_le_bytes([nb[0], nb[1], nb[2], nb[3]]) as usize;
                    let b = self.read_exact(n)?;
                    self.stack.push(PklVal::Str(String::from_utf8_lossy(b).into_owned()));
                }
                b'U' => {
                    let n = self.read_u8()? as usize;
                    let b = self.read_exact(n)?;
                    self.stack.push(PklVal::Str(String::from_utf8_lossy(b).into_owned()));
                }
                b'B' => {
                    let nb = self.read_exact(4)?;
                    let n = u32::from_le_bytes([nb[0], nb[1], nb[2], nb[3]]) as usize;
                    let _ = self.read_exact(n)?;
                    self.stack.push(PklVal::Bytes);
                }
                b'C' => {
                    let n = self.read_u8()? as usize;
                    let _ = self.read_exact(n)?;
                    self.stack.push(PklVal::Bytes);
                }
                0x8e => {
                    let nb = self.read_exact(8)?;
                    let n = u64::from_le_bytes([nb[0], nb[1], nb[2], nb[3], nb[4], nb[5], nb[6], nb[7]]) as usize;
                    let _ = self.read_exact(n)?;
                    self.stack.push(PklVal::Bytes);
                }
                b'c' => {
                    let module = self.read_line()?;
                    let name = self.read_line()?;
                    self.stack.push(PklVal::Global(module, name));
                }
                0x93 => {
                    let name = self.pop()?.as_str().unwrap_or("").to_string();
                    let module = self.pop()?.as_str().unwrap_or("").to_string();
                    self.stack.push(PklVal::Global(module, name));
                }
                b'R' => {
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let res = self.eval_reduce(func, args)?;
                    self.stack.push(res);
                }
                0x81 => {
                    let args = self.pop()?;
                    let cls = self.pop()?;
                    let res = self.eval_reduce(cls, args)?;
                    self.stack.push(res);
                }
                0x92 => {
                    let _kwargs = self.pop()?;
                    let args = self.pop()?;
                    let cls = self.pop()?;
                    let res = self.eval_reduce(cls, args)?;
                    self.stack.push(res);
                }
                b'b' => {
                    let _state = self.pop()?;
                }
                b'Q' => {
                    let pid = self.pop()?;
                    let res = self.eval_persid(pid)?;
                    self.stack.push(res);
                }
                b'P' => {
                    let s = self.read_line()?;
                    self.stack.push(PklVal::Str(s));
                }
                other => {
                    bail!("unsupported pickle opcode 0x{other:02x} at pos {}", self.pos - 1);
                }
            }
        }
    }
}

fn decode_signed_le(b: &[u8]) -> i64 {
    if b.is_empty() {
        return 0;
    }
    let neg = (b[b.len() - 1] & 0x80) != 0;
    let mut acc: u64 = if neg { u64::MAX } else { 0 };
    for (i, &byte) in b.iter().enumerate().take(8) {
        acc &= !(0xFFu64 << (i * 8));
        acc |= (byte as u64) << (i * 8);
    }
    acc as i64
}

fn collect_tensors(
    val: &PklVal,
    prefix: &str,
    data_prefix: &str,
    entries: &HashMap<String, ZipEntry>,
    out: &mut HashMap<String, PtTensor>,
) -> Result<()> {
    match val {
        PklVal::Tensor {
            dtype,
            storage_key,
            storage_offset,
            shape,
            strides,
        } => {
            let zip_key = format!("{data_prefix}data/{storage_key}");
            let ze = entries
                .get(&zip_key)
                .or_else(|| {
                    entries
                        .iter()
                        .find(|(k, _)| k.ends_with(&format!("/data/{storage_key}")))
                        .map(|(_, v)| v)
                })
                .ok_or_else(|| anyhow!("missing storage entry {zip_key} for tensor {prefix}"))?;
            if ze.method != 0 {
                bail!("compressed ZIP entry {zip_key} (method={}) not supported", ze.method);
            }
            let elem_sz = dtype.elem_size();
            let byte_off = storage_offset * elem_sz;
            if byte_off > ze.size {
                bail!("storage_offset out of range for tensor {prefix}");
            }
            out.insert(
                prefix.to_string(),
                PtTensor {
                    name: prefix.to_string(),
                    dtype: *dtype,
                    shape: shape.clone(),
                    strides: strides.clone(),
                    storage_offset: *storage_offset,
                    data_offset: ze.data_offset + byte_off,
                    data_len: ze.size - byte_off,
                },
            );
        }
        PklVal::Dict(pairs) => {
            for (k, v) in pairs {
                let next_prefix = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                collect_tensors(v, &next_prefix, data_prefix, entries, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

pub fn f16_to_f32_scalar(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut mm = m;
            let mut ee: i32 = -14;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            mm &= 0x3FF;
            (s << 31) | (((ee + 127) as u32) << 23) | (mm << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7F80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub fn bf16_to_f32_scalar(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn f32_to_bf16_scalar(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

impl PtArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let mmap = unsafe { Mmap::map(&f)? };
        let entries = parse_zip_entries(&mmap)?;
        let (pkl_name, pkl_entry) = entries
            .iter()
            .find(|(k, _)| k.ends_with("/data.pkl") || k.as_str() == "data.pkl")
            .ok_or_else(|| anyhow!("missing data.pkl in PyTorch archive {}", path.display()))?;
        if pkl_entry.method != 0 {
            bail!("compressed data.pkl not supported in {}", path.display());
        }
        let data_prefix = if let Some(idx) = pkl_name.rfind("data.pkl") {
            &pkl_name[..idx]
        } else {
            ""
        };
        let pkl_bytes = &mmap[pkl_entry.data_offset..pkl_entry.data_offset + pkl_entry.size];
        let mut vm = PickleVm::new(pkl_bytes);
        let root = vm.run()?;
        let metadata = root.to_json();
        let mut tensors = HashMap::new();
        collect_tensors(&root, "", data_prefix, &entries, &mut tensors)?;
        Ok(Self { mmap, tensors, metadata })
    }

    pub fn get(&self, name: &str) -> Option<&PtTensor> {
        self.tensors
            .get(name)
            .or_else(|| self.tensors.get(&format!("adapter.{name}")))
            .or_else(|| self.tensors.get(&format!("state_dict.{name}")))
    }

    pub fn tensor_bytes<'a>(&'a self, t: &PtTensor) -> Result<&'a [u8]> {
        let n_elems: usize = t.shape.iter().product();
        let need = n_elems * t.dtype.elem_size();
        if need > t.data_len || t.data_offset + need > self.mmap.len() {
            bail!("tensor {} byte range exceeds archive storage", t.name);
        }
        Ok(&self.mmap[t.data_offset..t.data_offset + need])
    }

    pub fn is_contiguous(t: &PtTensor) -> bool {
        if t.strides.len() != t.shape.len() {
            return true;
        }
        let mut expected = 1usize;
        for (&dim, &stride) in t.shape.iter().rev().zip(t.strides.iter().rev()) {
            if dim > 1 && stride != expected {
                return false;
            }
            expected *= dim.max(1);
        }
        true
    }

    fn read_elem_f32(&self, t: &PtTensor, elem_idx: usize) -> f32 {
        let off = t.data_offset + elem_idx * t.dtype.elem_size();
        let b = &self.mmap[off..off + t.dtype.elem_size()];
        match t.dtype {
            PtDtype::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            PtDtype::Bf16 => bf16_to_f32_scalar(u16::from_le_bytes([b[0], b[1]])),
            PtDtype::F16 => f16_to_f32_scalar(u16::from_le_bytes([b[0], b[1]])),
            PtDtype::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
            PtDtype::I64 => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
            PtDtype::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            PtDtype::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
            PtDtype::U8 => b[0] as f32,
        }
    }

    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let t = self.get(name).ok_or_else(|| anyhow!("missing tensor {name} in .pt archive"))?;
        let n_elems: usize = t.shape.iter().product();
        let mut out = vec![0.0f32; n_elems];
        if Self::is_contiguous(t) {
            let bytes = self.tensor_bytes(t)?;
            match t.dtype {
                PtDtype::F32 => {
                    for i in 0..n_elems {
                        let o = i * 4;
                        out[i] = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
                    }
                }
                PtDtype::Bf16 => {
                    for i in 0..n_elems {
                        let o = i * 2;
                        out[i] = bf16_to_f32_scalar(u16::from_le_bytes([bytes[o], bytes[o + 1]]));
                    }
                }
                PtDtype::F16 => {
                    for i in 0..n_elems {
                        let o = i * 2;
                        out[i] = f16_to_f32_scalar(u16::from_le_bytes([bytes[o], bytes[o + 1]]));
                    }
                }
                _ => {
                    for i in 0..n_elems {
                        out[i] = self.read_elem_f32(t, i);
                    }
                }
            }
        } else {
            let rank = t.shape.len();
            let mut idx = vec![0usize; rank];
            for flat in 0..n_elems {
                let mut elem_off = 0usize;
                for d in 0..rank {
                    elem_off += idx[d] * t.strides[d];
                }
                out[flat] = self.read_elem_f32(t, elem_off);
                for d in (0..rank).rev() {
                    idx[d] += 1;
                    if idx[d] < t.shape[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
        }
        Ok((t.shape.clone(), out))
    }

    pub fn load_bf16(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>)> {
        let t = self.get(name).ok_or_else(|| anyhow!("missing tensor {name} in .pt archive"))?;
        if t.dtype == PtDtype::Bf16 && Self::is_contiguous(t) {
            let bytes = self.tensor_bytes(t)?;
            let n_elems: usize = t.shape.iter().product();
            let mut out = vec![0u16; n_elems];
            for i in 0..n_elems {
                out[i] = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            }
            return Ok((t.shape.clone(), out));
        }
        let (shape, f32s) = self.load_f32(name)?;
        let out: Vec<u16> = f32s.into_iter().map(f32_to_bf16_scalar).collect();
        Ok((shape, out))
    }
}

pub fn write_safetensors_bf16(path: &Path, tensors: &[(&str, &[usize], &[f32])]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut header = serde_json::Map::new();
    let mut cur_off = 0usize;
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(tensors.len());
    for &(name, shape, data) in tensors {
        let n_elems: usize = shape.iter().product();
        if n_elems != data.len() {
            bail!("tensor {name} shape {shape:?} mismatches data len {}", data.len());
        }
        let mut bytes = Vec::with_capacity(n_elems * 2);
        for &v in data {
            bytes.extend_from_slice(&f32_to_bf16_scalar(v).to_le_bytes());
        }
        let end_off = cur_off + bytes.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [cur_off, end_off],
            }),
        );
        cur_off = end_off;
        payloads.push(bytes);
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut f = File::create(path)?;
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    for p in payloads {
        f.write_all(&p)?;
    }
    f.flush()?;
    Ok(())
}

pub fn write_safetensors_f32(path: &Path, tensors: &[(&str, &[usize], &[f32])]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut header = serde_json::Map::new();
    let mut cur_off = 0usize;
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(tensors.len());
    for &(name, shape, data) in tensors {
        let n_elems: usize = shape.iter().product();
        if n_elems != data.len() {
            bail!("tensor {name} shape {shape:?} mismatches data len {}", data.len());
        }
        let mut bytes = Vec::with_capacity(n_elems * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let end_off = cur_off + bytes.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [cur_off, end_off],
            }),
        );
        cur_off = end_off;
        payloads.push(bytes);
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut f = File::create(path)?;
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    for p in payloads {
        f.write_all(&p)?;
    }
    f.flush()?;
    Ok(())
}
