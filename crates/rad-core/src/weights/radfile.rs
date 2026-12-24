use anyhow::{anyhow, bail, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use tokenizers::decoders::byte_fallback::ByteFallback as ByteFallbackDecoder;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::decoders::fuse::Fuse as FuseDecoder;
use tokenizers::decoders::metaspace::Metaspace as MetaspaceDecoder;
use tokenizers::decoders::sequence::Sequence as DecoderSequence;
use tokenizers::decoders::strip::Strip as StripDecoder;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::bpe::{Vocab as BpeVocab, BPE};
use tokenizers::models::unigram::Unigram;
use tokenizers::models::wordpiece::WordPiece;
use tokenizers::models::ModelWrapper;
use tokenizers::normalizers::prepend::Prepend as PrependNormalizer;
use tokenizers::normalizers::replace::Replace as ReplaceNormalizer;
use tokenizers::normalizers::strip::Strip as StripNormalizer;
use tokenizers::normalizers::unicode::{NFC, NFD, NFKC, NFKD};
use tokenizers::normalizers::utils::Lowercase;
use tokenizers::normalizers::{NormalizerWrapper, Sequence as NormalizerSequence};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::digits::Digits;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::punctuation::Punctuation;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

use super::dequant;

pub const RAD_MAGIC: u32 = 0x3144_4152;
pub const RAD_FORMAT_VER: u32 = 2;
pub const RAD_MAX_RANK: usize = 6;
pub const RAD_MAX_PLANES: usize = 8;

pub const RAD_KV_INT: u32 = 1;
pub const RAD_KV_STR: u32 = 2;
pub const RAD_KV_F64: u32 = 100;

pub const RAD_PLANE_TILED: u32 = 0;
pub const RAD_PLANE_TABLE: u32 = 1;

pub const RAD_F32: u32 = 1;
pub const RAD_F16: u32 = 2;
pub const RAD_BF16: u32 = 3;
pub const RAD_F8E4M3: u32 = 4;
pub const RAD_F8E5M2: u32 = 5;
pub const RAD_I8: u32 = 8;
pub const RAD_U8: u32 = 9;
pub const RAD_I16: u32 = 10;
pub const RAD_I32: u32 = 11;
pub const RAD_I64: u32 = 12;
pub const RAD_U32: u32 = 13;
pub const RAD_BOOL: u32 = 14;
pub const RAD_I4: u32 = 16;
pub const RAD_I2: u32 = 17;
pub const RAD_FP4E2M1: u32 = 18;
pub const RAD_U4: u32 = 19;
pub const RAD_U2: u32 = 20;
pub const RAD_E8M0: u32 = 21;
pub const RAD_U1: u32 = 22;
pub const RAD_I3: u32 = 23;
pub const RAD_U3: u32 = 24;
pub const RAD_I5: u32 = 25;
pub const RAD_U5: u32 = 26;
pub const RAD_I6: u32 = 27;
pub const RAD_U6: u32 = 28;
pub const RAD_I7: u32 = 29;
pub const RAD_U7: u32 = 30;
pub const RAD_U9: u32 = 31;
pub const RAD_U10: u32 = 32;
pub const RAD_U11: u32 = 33;
pub const RAD_U12: u32 = 34;
pub const RAD_FP6E2M3: u32 = 35;
pub const RAD_FP6E3M2: u32 = 36;
pub const RAD_U16: u32 = 37;
pub const RAD_I4R: u32 = 38;
pub const RAD_I6R: u32 = 39;

pub const RAD_TOK_BPE: u32 = 1;
pub const RAD_TOK_UNIGRAM: u32 = 2;
pub const RAD_TOK_WORDPIECE: u32 = 3;
pub const RAD_TOK_RWKV: u32 = 4;

pub const RAD_VOCAB_IGNORE_MERGES: u64 = 1;

pub const RAD_TT_NORMAL: u8 = 1;
pub const RAD_TT_UNKNOWN: u8 = 2;
pub const RAD_TT_CONTROL: u8 = 3;
pub const RAD_TT_USER_DEFINED: u8 = 4;
pub const RAD_TT_BYTE: u8 = 6;

pub const RAD_NORM_NFC: u32 = 1;
pub const RAD_NORM_NFKC: u32 = 2;
pub const RAD_NORM_NFD: u32 = 3;
pub const RAD_NORM_NFKD: u32 = 4;
pub const RAD_NORM_LOWERCASE: u32 = 5;
pub const RAD_NORM_STRIP: u32 = 6;
pub const RAD_NORM_REPLACE: u32 = 7;
pub const RAD_NORM_PREPEND: u32 = 8;
pub const RAD_NORM_PRECOMPILED: u32 = 9;
pub const RAD_PRE_BYTELEVEL: u32 = 32;
pub const RAD_PRE_SPLIT: u32 = 33;
pub const RAD_PRE_METASPACE: u32 = 34;
pub const RAD_PRE_WHITESPACE: u32 = 35;
pub const RAD_PRE_PUNCTUATION: u32 = 36;
pub const RAD_PRE_DIGITS: u32 = 37;
pub const RAD_PRE_BYTE_FALLBACK: u32 = 38;
pub const RAD_PRE_END_OF_WORD: u32 = 39;
pub const RAD_PRE_ADDED_NORMALIZED: u32 = 40;
pub const RAD_PRE_DIGIT_GROUPS3: u32 = 41;
pub const RAD_DEC_BYTELEVEL: u32 = 64;
pub const RAD_DEC_METASPACE: u32 = 65;
pub const RAD_DEC_REPLACE: u32 = 66;
pub const RAD_DEC_STRIP: u32 = 67;
pub const RAD_DEC_FUSE: u32 = 68;
pub const RAD_DEC_BYTE_FALLBACK: u32 = 69;

const HEADER_BYTES: usize = 248;
const KV_BYTES: usize = 24;
const ENTRY_BYTES: usize = 136;
const PLANE_BYTES: usize = 16;
const ENC_PLANE_BYTES: usize = 64;
const ENC_BYTES: usize = 568;
const PROFILE_BYTES: usize = 16;
const VOCAB_HEADER_BYTES: usize = 128;
const VOCAB_STEP_BYTES: usize = 32;

pub fn dtype_bits(dt: u32) -> usize {
    match dt {
        RAD_U1 => 1,
        RAD_I2 | RAD_U2 => 2,
        RAD_I3 | RAD_U3 => 3,
        RAD_I4 | RAD_U4 | RAD_FP4E2M1 => 4,
        RAD_I5 | RAD_U5 => 5,
        RAD_I6 | RAD_U6 | RAD_FP6E2M3 | RAD_FP6E3M2 => 6,
        RAD_I7 | RAD_U7 => 7,
        RAD_F8E4M3 | RAD_F8E5M2 | RAD_I8 | RAD_U8 | RAD_BOOL | RAD_E8M0 | RAD_I4R | RAD_I6R => 8,
        RAD_U9 => 9,
        RAD_U10 => 10,
        RAD_U11 => 11,
        RAD_U12 => 12,
        RAD_F16 | RAD_BF16 | RAD_I16 | RAD_U16 => 16,
        RAD_F32 | RAD_I32 | RAD_U32 => 32,
        RAD_I64 => 64,
        _ => 0,
    }
}

pub fn is_rad_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let mut buf = [0u8; 8];
    if f.read_exact(&mut buf).is_err() {
        return false;
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let ver = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    magic == RAD_MAGIC && ver == RAD_FORMAT_VER
}

#[derive(Debug, Clone)]
pub enum RadKvValue {
    Int(i64),
    Str(String),
    F64(f64),
}

#[derive(Debug, Clone)]
pub struct RadHeaderInfo {
    pub version: u32,
    pub file_bytes: u64,
    pub arch_id: String,
    pub model_name: String,
    pub quant: String,
    pub recipe: String,
    pub created_by: String,
    pub data_off: u64,
    pub data_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct RadEncPlane {
    pub role: String,
    pub dtype: u32,
    pub kind: u32,
    pub block: [i64; 2],
    pub extent: [i64; 2],
}

#[derive(Debug, Clone)]
pub struct RadEncoding {
    pub scheme: String,
    pub transform: String,
    pub planes: Vec<RadEncPlane>,
}

impl RadEncoding {
    pub fn find_plane(&self, role: &str) -> Option<usize> {
        self.planes.iter().position(|p| p.role == role)
    }

    pub fn find_level(&self, base: &str, level: usize) -> Option<usize> {
        if level == 0 {
            self.find_plane(base)
        } else {
            let key = format!("{base}.{level}");
            self.find_plane(&key)
        }
    }

    pub fn code_width(&self) -> usize {
        self.find_plane("codes")
            .map(|i| self.planes[i].block[1].max(1) as usize)
            .unwrap_or(1)
    }
}

#[derive(Debug, Clone)]
pub struct RadEntry {
    pub name: String,
    pub quantizer: String,
    pub options: String,
    pub enc: u32,
    pub rank: u32,
    pub shape: Vec<usize>,
    pub layer: i32,
    pub expert: i32,
    pub slot: i32,
    pub planes: Vec<(u64, u64)>,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct RadProfile {
    pub layer: i32,
    pub expert: i32,
    pub share: f32,
}

#[derive(Debug, Clone)]
pub struct RadVocabStep {
    pub kind: u32,
    pub flags: u32,
    pub arg0: String,
    pub arg1: String,
    pub iarg: i64,
}

#[derive(Debug, Clone)]
pub struct RadVocab {
    pub kind: u32,
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub types: Vec<u8>,
    pub merges: Vec<(u32, u32)>,
    pub steps: Vec<RadVocabStep>,
    pub bos: i32,
    pub eos: i32,
    pub eot: i32,
    pub pad_id: i32,
    pub unk: i32,
    pub sep: i32,
    pub add_bos: bool,
    pub add_eos: bool,
    pub chat_template: Option<String>,
    pub flags: u64,
}

#[derive(Debug, Clone)]
pub struct RadTokenizerInfo {
    pub kind: u32,
    pub n_tokens: usize,
    pub bos: i32,
    pub eos: i32,
    pub eot: i32,
    pub pad_id: i32,
    pub unk: i32,
    pub sep: i32,
    pub add_bos: bool,
    pub add_eos: bool,
    pub chat_template: Option<String>,
    pub ignore_merges: bool,
}

#[derive(Debug, Clone)]
pub struct RadDraftMeta {
    pub arch: String,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: i32,
    pub has_draft_head: bool,
    pub has_fc: bool,
}

#[derive(Debug, Clone)]
pub struct RadVisionMeta {
    pub arch: String,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_heads: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    pub image_size: usize,
    pub deepstack_visual_indexes: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct RadPleTableInfo {
    pub layer: usize,
    pub tensor_name: String,
    pub rows: usize,
    pub head_dim: usize,
    pub dtype: u32,
    pub data_offset: u64,
    pub data_bytes: u64,
    pub scale_offset: Option<u64>,
    pub scale_bytes: Option<u64>,
    pub scale_dtype: Option<u32>,
    pub scale_value: f32,
    pub is_bf16: bool,
    pub ngram_size: usize,
    pub ple_dim: usize,
    pub conv_kernel: usize,
    pub dilation: usize,
    pub eos_id: i32,
}

enum RadBacking {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl RadBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

pub struct RadFile {
    backing: Arc<RadBacking>,
    pub header: RadHeaderInfo,
    pub kv: HashMap<String, RadKvValue>,
    pub encodings: Vec<RadEncoding>,
    pub entries: Vec<RadEntry>,
    pub entry_index: HashMap<String, usize>,
    pub profiles: Vec<RadProfile>,
    pub vocab: Option<RadVocab>,
    pub aux_vocab: Option<RadVocab>,
}

enum ResolvedTensor<'a> {
    Direct {
        entry: &'a RadEntry,
        post_add: f32,
        neg_exp: bool,
    },
    RowSlice {
        entry: &'a RadEntry,
        row_start: usize,
        row_count: usize,
    },
    VirtualConst {
        shape: Vec<usize>,
        value: f32,
    },
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn read_i64_le(b: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn read_f32_le(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_cstr_fixed(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

fn read_stroff(str_blob: &[u8], off: u64) -> Result<String> {
    if off == 0 {
        return Ok(String::new());
    }
    let idx = usize::try_from(off).map_err(|_| anyhow!("rad stroff overflow: {off}"))?;
    if idx >= str_blob.len() {
        bail!("rad stroff {off} out of bounds (str_bytes={})", str_blob.len());
    }
    let rel_end = str_blob[idx..]
        .iter()
        .position(|&c| c == 0)
        .ok_or_else(|| anyhow!("unterminated rad string at stroff {off}"))?;
    Ok(String::from_utf8_lossy(&str_blob[idx..idx + rel_end]).into_owned())
}

fn check_section(file_len: u64, off: u64, bytes: u64, label: &str) -> Result<(usize, usize)> {
    if bytes == 0 {
        return Ok((0, 0));
    }
    let end = off
        .checked_add(bytes)
        .ok_or_else(|| anyhow!("rad section {label} overflow: off={off} bytes={bytes}"))?;
    if end > file_len {
        bail!("rad section {label} out of bounds: off={off} bytes={bytes} file_len={file_len}");
    }
    let s = usize::try_from(off).map_err(|_| anyhow!("rad section {label} offset overflow"))?;
    let e = usize::try_from(end).map_err(|_| anyhow!("rad section {label} end overflow"))?;
    Ok((s, e))
}

fn parse_vocab(raw: &[u8], file_len: u64, off: u64, bytes: u64, str_blob: &[u8]) -> Result<RadVocab> {
    if bytes < VOCAB_HEADER_BYTES as u64 {
        bail!("rad vocab section too small: {bytes}");
    }
    let (vs, _) = check_section(file_len, off, bytes, "vocab")?;
    let kind = read_u32_le(raw, vs);
    let n_tokens = read_u32_le(raw, vs + 4) as usize;
    let n_merges = read_u32_le(raw, vs + 8) as usize;
    let n_steps = read_u32_le(raw, vs + 12) as usize;
    let tok_text_off = read_u64_le(raw, vs + 16);
    let tok_score_off = read_u64_le(raw, vs + 24);
    let tok_type_off = read_u64_le(raw, vs + 32);
    let merge_off = read_u64_le(raw, vs + 40);
    let step_off = read_u64_le(raw, vs + 48);
    let bos = read_i32_le(raw, vs + 56);
    let eos = read_i32_le(raw, vs + 60);
    let eot = read_i32_le(raw, vs + 64);
    let pad_id = read_i32_le(raw, vs + 68);
    let unk = read_i32_le(raw, vs + 72);
    let sep = read_i32_le(raw, vs + 76);
    let add_bos = read_u32_le(raw, vs + 80) != 0;
    let add_eos = read_u32_le(raw, vs + 84) != 0;
    let chat_tmpl_off = read_u64_le(raw, vs + 88);
    let flags = read_u64_le(raw, vs + 96);

    let mut tokens = Vec::with_capacity(n_tokens);
    if n_tokens > 0 {
        let tb = (n_tokens as u64)
            .checked_mul(8)
            .ok_or_else(|| anyhow!("vocab tok_text size overflow"))?;
        let (ts, _) = check_section(file_len, tok_text_off, tb, "vocab.tok_text")?;
        for i in 0..n_tokens {
            let so = read_u64_le(raw, ts + i * 8);
            tokens.push(read_stroff(str_blob, so)?);
        }
    }

    let mut scores = Vec::new();
    if tok_score_off != 0 && n_tokens > 0 {
        let sb = (n_tokens as u64)
            .checked_mul(4)
            .ok_or_else(|| anyhow!("vocab tok_score size overflow"))?;
        let (ss, _) = check_section(file_len, tok_score_off, sb, "vocab.tok_score")?;
        scores.reserve(n_tokens);
        for i in 0..n_tokens {
            scores.push(read_f32_le(raw, ss + i * 4));
        }
    }

    let mut types = Vec::new();
    if tok_type_off != 0 && n_tokens > 0 {
        let (ys, ye) = check_section(file_len, tok_type_off, n_tokens as u64, "vocab.tok_type")?;
        types.extend_from_slice(&raw[ys..ye]);
    }

    let mut merges = Vec::with_capacity(n_merges);
    if n_merges > 0 {
        let mb = (n_merges as u64)
            .checked_mul(8)
            .ok_or_else(|| anyhow!("vocab merge size overflow"))?;
        let (ms, _) = check_section(file_len, merge_off, mb, "vocab.merges")?;
        for i in 0..n_merges {
            let a = read_u32_le(raw, ms + i * 8);
            let b = read_u32_le(raw, ms + i * 8 + 4);
            merges.push((a, b));
        }
    }

    let mut steps = Vec::with_capacity(n_steps);
    if n_steps > 0 {
        let sb = (n_steps as u64)
            .checked_mul(VOCAB_STEP_BYTES as u64)
            .ok_or_else(|| anyhow!("vocab step size overflow"))?;
        let (ss, _) = check_section(file_len, step_off, sb, "vocab.steps")?;
        for i in 0..n_steps {
            let base = ss + i * VOCAB_STEP_BYTES;
            let skind = read_u32_le(raw, base);
            let sflags = read_u32_le(raw, base + 4);
            let arg0 = read_stroff(str_blob, read_u64_le(raw, base + 8))?;
            let arg1 = read_stroff(str_blob, read_u64_le(raw, base + 16))?;
            let iarg = read_i64_le(raw, base + 24);
            steps.push(RadVocabStep {
                kind: skind,
                flags: sflags,
                arg0,
                arg1,
                iarg,
            });
        }
    }

    let chat_template = if chat_tmpl_off != 0 {
        let s = read_stroff(str_blob, chat_tmpl_off)?;
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    } else {
        None
    };

    Ok(RadVocab {
        kind,
        tokens,
        scores,
        types,
        merges,
        steps,
        bos,
        eos,
        eot,
        pad_id,
        unk,
        sep,
        add_bos,
        add_eos,
        chat_template,
        flags,
    })
}

fn plane_dims(ep: &RadEncPlane, rows: usize, cols: usize) -> Result<(usize, usize)> {
    if ep.kind == RAD_PLANE_TABLE {
        let pr = usize::try_from(ep.extent[0]).map_err(|_| anyhow!("negative table rows"))?;
        let pc = usize::try_from(ep.extent[1]).map_err(|_| anyhow!("negative table cols"))?;
        return Ok((pr, pc));
    }
    let br = ep.block[0];
    let bc = ep.block[1];
    if br < 0 || bc < 0 {
        bail!("negative tiled block [{br}, {bc}]");
    }
    let pr = if br == 0 {
        1
    } else {
        rows.div_ceil(br as usize)
    };
    let pc = if bc == 0 {
        1
    } else {
        cols.div_ceil(bc as usize)
    };
    Ok((pr, pc))
}

fn plane_expected_bytes(ep: &RadEncPlane, rows: usize, cols: usize) -> Result<u64> {
    let bits = dtype_bits(ep.dtype);
    if bits == 0 {
        bail!("unknown rad dtype {}", ep.dtype);
    }
    let (pr, pc) = plane_dims(ep, rows, cols)?;
    let row_bits = (pc as u64)
        .checked_mul(bits as u64)
        .ok_or_else(|| anyhow!("plane row_bits overflow"))?;
    let row_bytes = row_bits.div_ceil(8);
    (pr as u64)
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("plane bytes overflow"))
}

fn logical_rows_cols(shape: &[usize]) -> (usize, usize) {
    match shape.len() {
        0 => (1, 1),
        1 => (1, shape[0]),
        _ => {
            let cols = *shape.last().unwrap();
            let rows = shape[..shape.len() - 1].iter().copied().product();
            (rows, cols)
        }
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16_rtne(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    let rounding = 0x7FFFu32 + ((u >> 16) & 1);
    (u.wrapping_add(rounding) >> 16) as u16
}

#[inline]
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let s = (b >> 7) & 1;
    let e = (b >> 3) & 0xF;
    let m = b & 0x7;
    if e == 15 && m == 7 {
        return f32::NAN;
    }
    let mag = if e == 0 {
        (m as f32) * (1.0f32 / 512.0f32)
    } else {
        let exp = (e as i32) - 7;
        let mant = 1.0f32 + (m as f32) * 0.125f32;
        mant * f32::from_bits(((exp + 127) as u32) << 23)
    };
    if s != 0 { -mag } else { mag }
}

#[inline]
fn fp8_e5m2_to_f32(b: u8) -> f32 {
    dequant::f16_to_f32((b as u16) << 8)
}

#[inline]
fn e8m0_to_f32(b: u8) -> f32 {
    if b == 0xFF {
        f32::NAN
    } else if b == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((b as u32) << 23)
    }
}

#[inline]
fn fp4_e2m1_to_f32(code: u32) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(code & 7) as usize];
    if (code & 8) != 0 { -v } else { v }
}

#[inline]
fn fp6_e2m3_to_f32(code: u32) -> f32 {
    let s = (code >> 5) & 1;
    let e = (code >> 3) & 3;
    let m = code & 7;
    let mag = if e == 0 {
        (m as f32) * 0.125f32
    } else {
        let exp = (e as i32) - 1;
        (1.0f32 + (m as f32) * 0.125f32) * f32::from_bits(((exp + 127) as u32) << 23)
    };
    if s != 0 { -mag } else { mag }
}

#[inline]
fn fp6_e3m2_to_f32(code: u32) -> f32 {
    let s = (code >> 5) & 1;
    let e = (code >> 2) & 7;
    let m = code & 3;
    let mag = if e == 0 {
        (m as f32) * 0.0625f32
    } else {
        let exp = (e as i32) - 3;
        (1.0f32 + (m as f32) * 0.25f32) * f32::from_bits(((exp + 127) as u32) << 23)
    };
    if s != 0 { -mag } else { mag }
}

#[inline]
fn sign_extend_bits(v: u32, bits: usize) -> i32 {
    let half = 1u32 << (bits - 1);
    ((v ^ half) as i32) - (half as i32)
}

#[inline]
fn read_packed_bits(row: &[u8], c: usize, bits: usize) -> u32 {
    let bit = c * bits;
    let byte_idx = bit >> 3;
    let shift = bit & 7;
    let mut raw = row[byte_idx] as u32;
    if shift + bits > 8 && byte_idx + 1 < row.len() {
        raw |= (row[byte_idx + 1] as u32) << 8;
    }
    if shift + bits > 16 && byte_idx + 2 < row.len() {
        raw |= (row[byte_idx + 2] as u32) << 16;
    }
    (raw >> shift) & ((1u32 << bits) - 1)
}

struct PlaneView<'a> {
    data: &'a [u8],
    dtype: u32,
    bits: usize,
    pr: usize,
    pc: usize,
    row_bytes: usize,
    block: [i64; 2],
}

impl<'a> PlaneView<'a> {
    fn new(raw: &'a [u8], ep: &RadEncPlane, off: u64, bytes: u64, rows: usize, cols: usize) -> Result<Self> {
        let bits = dtype_bits(ep.dtype);
        if bits == 0 {
            bail!("unsupported rad dtype {}", ep.dtype);
        }
        let (pr, pc) = plane_dims(ep, rows, cols)?;
        let row_bytes = (pc * bits).div_ceil(8);
        let need = (pr as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| anyhow!("plane byte size overflow"))?;
        if bytes < need {
            bail!("plane {} too short: have {bytes}, need {need}", ep.role);
        }
        let s = usize::try_from(off).map_err(|_| anyhow!("plane offset overflow"))?;
        let e = s
            .checked_add(need as usize)
            .ok_or_else(|| anyhow!("plane end overflow"))?;
        if e > raw.len() {
            bail!("plane {} exceeds file bounds", ep.role);
        }
        Ok(Self {
            data: &raw[s..e],
            dtype: ep.dtype,
            bits,
            pr,
            pc,
            row_bytes,
            block: ep.block,
        })
    }

    #[inline]
    fn row_slice(&self, r: usize) -> &'a [u8] {
        let s = r * self.row_bytes;
        &self.data[s..s + self.row_bytes]
    }

    #[inline]
    fn at_f32(&self, r: usize, c: usize) -> f32 {
        let row = self.row_slice(r);
        match self.dtype {
            RAD_F32 => read_f32_le(row, c * 4),
            RAD_F16 => dequant::f16_to_f32(u16::from_le_bytes([row[c * 2], row[c * 2 + 1]])),
            RAD_BF16 => bf16_to_f32(u16::from_le_bytes([row[c * 2], row[c * 2 + 1]])),
            RAD_F8E4M3 => fp8_e4m3_to_f32(row[c]),
            RAD_F8E5M2 => fp8_e5m2_to_f32(row[c]),
            RAD_E8M0 => e8m0_to_f32(row[c]),
            RAD_I8 | RAD_I4R | RAD_I6R => (row[c] as i8) as f32,
            RAD_U8 | RAD_BOOL => row[c] as f32,
            RAD_I16 => i16::from_le_bytes([row[c * 2], row[c * 2 + 1]]) as f32,
            RAD_U16 => u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]) as f32,
            RAD_I32 => read_i32_le(row, c * 4) as f32,
            RAD_U32 => read_u32_le(row, c * 4) as f32,
            RAD_I64 => read_i64_le(row, c * 8) as f32,
            RAD_FP4E2M1 => fp4_e2m1_to_f32(read_packed_bits(row, c, 4)),
            RAD_FP6E2M3 => fp6_e2m3_to_f32(read_packed_bits(row, c, 6)),
            RAD_FP6E3M2 => fp6_e3m2_to_f32(read_packed_bits(row, c, 6)),
            RAD_I2 | RAD_I3 | RAD_I4 | RAD_I5 | RAD_I6 | RAD_I7 => {
                sign_extend_bits(read_packed_bits(row, c, self.bits), self.bits) as f32
            }
            RAD_U1 | RAD_U2 | RAD_U3 | RAD_U4 | RAD_U5 | RAD_U6 | RAD_U7 | RAD_U9 | RAD_U10
            | RAD_U11 | RAD_U12 => read_packed_bits(row, c, self.bits) as f32,
            _ => 0.0,
        }
    }

    #[inline]
    fn at_u32(&self, r: usize, c: usize) -> u32 {
        let row = self.row_slice(r);
        match self.dtype {
            RAD_U8 | RAD_BOOL => row[c] as u32,
            RAD_U16 => u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]) as u32,
            RAD_U32 => read_u32_le(row, c * 4),
            RAD_I32 => read_i32_le(row, c * 4) as u32,
            _ if self.bits <= 12 => read_packed_bits(row, c, self.bits),
            _ => self.at_f32(r, c) as u32,
        }
    }

    #[inline]
    fn at_i32(&self, r: usize, c: usize) -> i32 {
        let row = self.row_slice(r);
        match self.dtype {
            RAD_I8 | RAD_I4R | RAD_I6R => (row[c] as i8) as i32,
            RAD_U8 | RAD_BOOL => row[c] as i32,
            RAD_I16 => i16::from_le_bytes([row[c * 2], row[c * 2 + 1]]) as i32,
            RAD_U16 => u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]) as i32,
            RAD_I32 => read_i32_le(row, c * 4),
            RAD_U32 => read_u32_le(row, c * 4) as i32,
            RAD_I2 | RAD_I3 | RAD_I4 | RAD_I5 | RAD_I6 | RAD_I7 => {
                sign_extend_bits(read_packed_bits(row, c, self.bits), self.bits)
            }
            _ if self.bits <= 12 => read_packed_bits(row, c, self.bits) as i32,
            _ => self.at_f32(r, c) as i32,
        }
    }

    #[inline]
    fn cover_f32(&self, r: usize, c: usize) -> f32 {
        let rr = if self.block[0] > 0 {
            r / (self.block[0] as usize)
        } else {
            0
        };
        let cc = if self.block[1] > 0 {
            c / (self.block[1] as usize)
        } else {
            0
        };
        self.at_f32(rr, cc)
    }

    fn decode_row_f32(&self, r: usize, out: &mut [f32]) {
        let n = out.len();
        let row = self.row_slice(r);
        match self.dtype {
            RAD_F32 => {
                for c in 0..n {
                    out[c] = read_f32_le(row, c * 4);
                }
            }
            RAD_BF16 => {
                for c in 0..n {
                    out[c] = bf16_to_f32(u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]));
                }
            }
            RAD_F16 => {
                for c in 0..n {
                    out[c] = dequant::f16_to_f32(u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]));
                }
            }
            RAD_F8E4M3 => {
                for c in 0..n {
                    out[c] = fp8_e4m3_to_f32(row[c]);
                }
            }
            RAD_F8E5M2 => {
                for c in 0..n {
                    out[c] = fp8_e5m2_to_f32(row[c]);
                }
            }
            RAD_E8M0 => {
                for c in 0..n {
                    out[c] = e8m0_to_f32(row[c]);
                }
            }
            RAD_I8 | RAD_I4R | RAD_I6R => {
                for c in 0..n {
                    out[c] = (row[c] as i8) as f32;
                }
            }
            RAD_U8 | RAD_BOOL => {
                for c in 0..n {
                    out[c] = row[c] as f32;
                }
            }
            RAD_I4 => {
                let mut c = 0;
                while c + 1 < n {
                    let b = row[c >> 1];
                    out[c] = sign_extend_bits((b & 0xF) as u32, 4) as f32;
                    out[c + 1] = sign_extend_bits((b >> 4) as u32, 4) as f32;
                    c += 2;
                }
                if c < n {
                    let b = row[c >> 1];
                    out[c] = sign_extend_bits((b & 0xF) as u32, 4) as f32;
                }
            }
            RAD_U4 => {
                let mut c = 0;
                while c + 1 < n {
                    let b = row[c >> 1];
                    out[c] = (b & 0xF) as f32;
                    out[c + 1] = (b >> 4) as f32;
                    c += 2;
                }
                if c < n {
                    out[c] = (row[c >> 1] & 0xF) as f32;
                }
            }
            RAD_FP4E2M1 => {
                let mut c = 0;
                while c + 1 < n {
                    let b = row[c >> 1];
                    out[c] = fp4_e2m1_to_f32((b & 0xF) as u32);
                    out[c + 1] = fp4_e2m1_to_f32((b >> 4) as u32);
                    c += 2;
                }
                if c < n {
                    out[c] = fp4_e2m1_to_f32((row[c >> 1] & 0xF) as u32);
                }
            }
            RAD_U2 => {
                let mut c = 0;
                while c < n {
                    let b = row[c >> 2];
                    let sh = (c & 3) * 2;
                    out[c] = ((b >> sh) & 3) as f32;
                    c += 1;
                }
            }
            RAD_I2 => {
                let mut c = 0;
                while c < n {
                    let b = row[c >> 2];
                    let sh = (c & 3) * 2;
                    out[c] = sign_extend_bits(((b >> sh) & 3) as u32, 2) as f32;
                    c += 1;
                }
            }
            _ => {
                for c in 0..n {
                    out[c] = self.at_f32(r, c);
                }
            }
        }
    }

    fn decode_row_u32(&self, r: usize, out: &mut [u32]) {
        let n = out.len();
        let row = self.row_slice(r);
        match self.bits {
            1 => {
                for c in 0..n {
                    out[c] = ((row[c >> 3] >> (c & 7)) & 1) as u32;
                }
            }
            2 => {
                for c in 0..n {
                    out[c] = ((row[c >> 2] >> ((c & 3) * 2)) & 3) as u32;
                }
            }
            4 => {
                let mut c = 0;
                while c + 1 < n {
                    let b = row[c >> 1];
                    out[c] = (b & 0xF) as u32;
                    out[c + 1] = (b >> 4) as u32;
                    c += 2;
                }
                if c < n {
                    out[c] = (row[c >> 1] & 0xF) as u32;
                }
            }
            8 => {
                for c in 0..n {
                    out[c] = row[c] as u32;
                }
            }
            _ => {
                for c in 0..n {
                    out[c] = self.at_u32(r, c);
                }
            }
        }
    }
}

pub fn fwht_unnormalized_inplace(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in 0..h {
                let a = x[i + j];
                let b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
}

fn parse_fwht_width(transform: &str) -> usize {
    if let Some(rest) = transform.strip_prefix("fwht") {
        if let Ok(w) = rest.parse::<usize>() {
            if w >= 2 && w.is_power_of_two() {
                return w;
            }
        }
    }
    0
}

#[inline]
fn rb_round(v: f32, rt: f32, fused: bool) -> f32 {
    if fused {
        v.mul_add(rt, 12_582_912.0f32) - 12_582_912.0f32
    } else {
        (v * rt).round_ties_even()
    }
}

fn apply_givens_inverse(
    pairs: &PlaneView<'_>,
    angle: &PlaneView<'_>,
    scale: Option<&PlaneView<'_>>,
    part: Option<&PlaneView<'_>>,
    r: usize,
    row: &mut [f32],
) -> Result<()> {
    let cols = row.len();
    let p_count = if let Some(pt) = part {
        pt.pc.max(1)
    } else {
        1
    };
    if pairs.pr % p_count != 0 || angle.pr != pairs.pr || pairs.pc != cols || angle.pc != cols / 2 {
        bail!(
            "invalid givens plane shapes: pairs={}x{} angle={}x{} cols={cols} parts={p_count}",
            pairs.pr,
            pairs.pc,
            angle.pr,
            angle.pc
        );
    }
    let stages = pairs.pr / p_count;
    let mut part_idx = 0usize;
    if let Some(pt) = part {
        let mut acc = 0usize;
        for p in 0..p_count {
            let cnt = pt.at_i32(0, p).max(0) as usize;
            if r < acc + cnt {
                part_idx = p;
                break;
            }
            acc += cnt;
            part_idx = p;
        }
    }
    let mut work: Vec<f64> = row.iter().map(|&v| v as f64).collect();
    let base = part_idx * stages;
    for s in (0..stages).rev() {
        let pr = base + s;
        for j in 0..(cols / 2) {
            let a = pairs.at_i32(pr, 2 * j) as usize;
            let b = pairs.at_i32(pr, 2 * j + 1) as usize;
            if a >= cols || b >= cols {
                bail!("givens pair ({a}, {b}) out of bounds for cols={cols}");
            }
            let ang = angle.at_f32(pr, j) as f64;
            let (sn, cs) = ang.sin_cos();
            let x = work[a];
            let y = work[b];
            work[a] = cs * x - sn * y;
            work[b] = sn * x + cs * y;
        }
    }
    if let Some(sc) = scale {
        if sc.pr <= part_idx || sc.pc != cols {
            bail!("givens scale plane shape mismatch");
        }
        for k in 0..cols {
            let s = sc.at_f32(part_idx, k) as f64;
            work[k] /= s;
        }
    }
    for k in 0..cols {
        row[k] = work[k] as f32;
    }
    Ok(())
}

fn parse_blk_tensor(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let layer = rest[..dot].parse::<usize>().ok()?;
    Some((layer, &rest[dot + 1..]))
}

impl RadFile {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).map_err(|e| anyhow!("open {}: {e}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f).map_err(|e| anyhow!("mmap {}: {e}", path.display()))? };
        Self::from_backing(Arc::new(RadBacking::Mmap(mmap)))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(Arc::new(RadBacking::Owned(bytes)))
    }

    fn from_backing(backing: Arc<RadBacking>) -> Result<Self> {
        let raw = backing.as_slice();
        let file_len = raw.len() as u64;
        if raw.len() < HEADER_BYTES {
            bail!("rad file too short for header ({} bytes)", raw.len());
        }
        let magic = read_u32_le(raw, 0);
        if magic != RAD_MAGIC {
            bail!("invalid rad magic 0x{magic:08x}, expected 0x{RAD_MAGIC:08x}");
        }
        let version = read_u32_le(raw, 4);
        if version != RAD_FORMAT_VER {
            bail!("unsupported rad format version {version}, expected {RAD_FORMAT_VER}");
        }
        let file_bytes = read_u64_le(raw, 8);
        if file_bytes > file_len {
            bail!("rad file truncated: header claims {file_bytes} bytes, actual {file_len}");
        }
        let bound_len = file_bytes.max(HEADER_BYTES as u64);

        let arch_id_off = read_u64_le(raw, 16);
        let model_name_off = read_u64_le(raw, 24);
        let quant_off = read_u64_le(raw, 32);
        let recipe_off = read_u64_le(raw, 40);
        let created_by_off = read_u64_le(raw, 48);

        let str_off = read_u64_le(raw, 56);
        let str_bytes = read_u64_le(raw, 64);
        let meta_off = read_u64_le(raw, 72);
        let meta_count = read_u64_le(raw, 80);
        let dir_off = read_u64_le(raw, 88);
        let dir_count = read_u64_le(raw, 96);
        let plane_off = read_u64_le(raw, 104);
        let plane_count = read_u64_le(raw, 112);
        let enc_off = read_u64_le(raw, 120);
        let enc_count = read_u64_le(raw, 128);
        let vocab_off = read_u64_le(raw, 136);
        let vocab_bytes = read_u64_le(raw, 144);
        let prof_off = read_u64_le(raw, 152);
        let prof_count = read_u64_le(raw, 160);
        let data_off = read_u64_le(raw, 168);
        let data_bytes = read_u64_le(raw, 176);
        let aux_vocab_off = read_u64_le(raw, 184);
        let aux_vocab_bytes = read_u64_le(raw, 192);

        if str_bytes == 0 {
            bail!("rad string table is empty");
        }
        let (ss, se) = check_section(bound_len, str_off, str_bytes, "str")?;
        let str_blob = &raw[ss..se];
        if *str_blob.last().unwrap_or(&1) != 0 {
            bail!("rad string table is not NUL-terminated");
        }
        let _ = check_section(bound_len, data_off, data_bytes, "data")?;

        let header = RadHeaderInfo {
            version,
            file_bytes,
            arch_id: read_stroff(str_blob, arch_id_off)?,
            model_name: read_stroff(str_blob, model_name_off)?,
            quant: read_stroff(str_blob, quant_off)?,
            recipe: read_stroff(str_blob, recipe_off)?,
            created_by: read_stroff(str_blob, created_by_off)?,
            data_off,
            data_bytes,
        };

        let mut kv = HashMap::with_capacity(meta_count as usize);
        if meta_count > 0 {
            let mb = meta_count
                .checked_mul(KV_BYTES as u64)
                .ok_or_else(|| anyhow!("meta section overflow"))?;
            let (ms, _) = check_section(bound_len, meta_off, mb, "meta")?;
            for i in 0..(meta_count as usize) {
                let base = ms + i * KV_BYTES;
                let k = read_stroff(str_blob, read_u64_le(raw, base))?;
                let ty = read_u32_le(raw, base + 8);
                let v = read_u64_le(raw, base + 16);
                let val = match ty {
                    RAD_KV_INT => RadKvValue::Int(v as i64),
                    RAD_KV_STR => RadKvValue::Str(read_stroff(str_blob, v)?),
                    RAD_KV_F64 => RadKvValue::F64(f64::from_bits(v)),
                    other => bail!("unsupported rad kv type {other} for key {k}"),
                };
                kv.insert(k, val);
            }
        }

        let mut encodings = Vec::with_capacity(enc_count as usize);
        if enc_count > 0 {
            let eb = enc_count
                .checked_mul(ENC_BYTES as u64)
                .ok_or_else(|| anyhow!("enc section overflow"))?;
            let (es, _) = check_section(bound_len, enc_off, eb, "enc")?;
            for i in 0..(enc_count as usize) {
                let base = es + i * ENC_BYTES;
                let scheme = read_cstr_fixed(&raw[base..base + 24]);
                let transform = read_cstr_fixed(&raw[base + 24..base + 48]);
                let n_planes = read_i32_le(raw, base + 48);
                if n_planes < 0 || (n_planes as usize) > RAD_MAX_PLANES {
                    bail!("invalid encoding plane count {n_planes} in encoding {i}");
                }
                let mut planes = Vec::with_capacity(n_planes as usize);
                for p in 0..(n_planes as usize) {
                    let pb = base + 56 + p * ENC_PLANE_BYTES;
                    let role = read_cstr_fixed(&raw[pb..pb + 24]);
                    let dtype = read_u32_le(raw, pb + 24);
                    let kind = read_u32_le(raw, pb + 28);
                    let b0 = read_i64_le(raw, pb + 32);
                    let b1 = read_i64_le(raw, pb + 40);
                    let e0 = read_i64_le(raw, pb + 48);
                    let e1 = read_i64_le(raw, pb + 56);
                    planes.push(RadEncPlane {
                        role,
                        dtype,
                        kind,
                        block: [b0, b1],
                        extent: [e0, e1],
                    });
                }
                encodings.push(RadEncoding {
                    scheme,
                    transform,
                    planes,
                });
            }
        }

        let mut raw_planes = Vec::with_capacity(plane_count as usize);
        if plane_count > 0 {
            let pb = plane_count
                .checked_mul(PLANE_BYTES as u64)
                .ok_or_else(|| anyhow!("plane section overflow"))?;
            let (ps, _) = check_section(bound_len, plane_off, pb, "plane")?;
            for i in 0..(plane_count as usize) {
                let base = ps + i * PLANE_BYTES;
                let poff = read_u64_le(raw, base);
                let pbytes = read_u64_le(raw, base + 8);
                let _ = check_section(bound_len, poff, pbytes, "plane_data")?;
                raw_planes.push((poff, pbytes));
            }
        }

        let mut entries = Vec::with_capacity(dir_count as usize);
        let mut entry_index = HashMap::with_capacity(dir_count as usize);
        if dir_count > 0 {
            let db = dir_count
                .checked_mul(ENTRY_BYTES as u64)
                .ok_or_else(|| anyhow!("dir section overflow"))?;
            let (ds, _) = check_section(bound_len, dir_off, db, "dir")?;
            for i in 0..(dir_count as usize) {
                let base = ds + i * ENTRY_BYTES;
                let name = read_stroff(str_blob, read_u64_le(raw, base))?;
                let quantizer = read_stroff(str_blob, read_u64_le(raw, base + 8))?;
                let options = read_stroff(str_blob, read_u64_le(raw, base + 16))?;
                let enc = read_u32_le(raw, base + 24);
                let rank = read_u32_le(raw, base + 28);
                if (rank as usize) > RAD_MAX_RANK {
                    bail!("invalid rank {rank} for rad entry {name}");
                }
                if (enc as usize) >= encodings.len() {
                    bail!("encoding index {enc} out of bounds for rad entry {name}");
                }
                let mut shape = Vec::with_capacity(rank as usize);
                for d in 0..(rank as usize) {
                    let dim = read_i64_le(raw, base + 32 + d * 8);
                    if dim < 0 {
                        bail!("negative dim {dim} in rad entry {name}");
                    }
                    shape.push(dim as usize);
                }
                let layer = read_i32_le(raw, base + 80);
                let expert = read_i32_le(raw, base + 84);
                let slot = read_i32_le(raw, base + 88);
                let n_planes = read_u32_le(raw, base + 92) as usize;
                let plane_first = read_u64_le(raw, base + 96) as usize;
                let offset = read_u64_le(raw, base + 104);
                let bytes = read_u64_le(raw, base + 112);

                let enc_def = &encodings[enc as usize];
                if n_planes != enc_def.planes.len() {
                    bail!(
                        "entry {name} plane count {n_planes} != encoding plane count {}",
                        enc_def.planes.len()
                    );
                }
                let plane_end = plane_first
                    .checked_add(n_planes)
                    .ok_or_else(|| anyhow!("plane_first overflow for {name}"))?;
                if plane_end > raw_planes.len() {
                    bail!("entry {name} plane slice {plane_first}..{plane_end} exceeds plane table");
                }
                let eplanes = raw_planes[plane_first..plane_end].to_vec();
                let (rows, cols) = logical_rows_cols(&shape);
                for (pi, ep) in enc_def.planes.iter().enumerate() {
                    let expect = plane_expected_bytes(ep, rows, cols)?;
                    if eplanes[pi].1 < expect {
                        bail!(
                            "entry {name} plane {} byte length {} < expected {expect}",
                            ep.role,
                            eplanes[pi].1
                        );
                    }
                }
                entry_index.insert(name.clone(), entries.len());
                entries.push(RadEntry {
                    name,
                    quantizer,
                    options,
                    enc,
                    rank,
                    shape,
                    layer,
                    expert,
                    slot,
                    planes: eplanes,
                    offset,
                    bytes,
                });
            }
        }

        let mut profiles = Vec::with_capacity(prof_count as usize);
        if prof_count > 0 {
            let pb = prof_count
                .checked_mul(PROFILE_BYTES as u64)
                .ok_or_else(|| anyhow!("profile section overflow"))?;
            let (ps, _) = check_section(bound_len, prof_off, pb, "prof")?;
            for i in 0..(prof_count as usize) {
                let base = ps + i * PROFILE_BYTES;
                profiles.push(RadProfile {
                    layer: read_i32_le(raw, base),
                    expert: read_i32_le(raw, base + 4),
                    share: read_f32_le(raw, base + 8),
                });
            }
        }

        let vocab = if vocab_bytes > 0 {
            Some(parse_vocab(raw, bound_len, vocab_off, vocab_bytes, str_blob)?)
        } else {
            None
        };
        let aux_vocab = if aux_vocab_bytes > 0 {
            Some(parse_vocab(raw, bound_len, aux_vocab_off, aux_vocab_bytes, str_blob)?)
        } else {
            None
        };

        Ok(Self {
            backing,
            header,
            kv,
            encodings,
            entries,
            entry_index,
            profiles,
            vocab,
            aux_vocab,
        })
    }

    pub fn raw_bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    pub fn file_len(&self) -> usize {
        self.backing.len()
    }

    pub fn kv_int(&self, key: &str) -> Option<i64> {
        match self.kv.get(key) {
            Some(RadKvValue::Int(v)) => Some(*v),
            Some(RadKvValue::F64(v)) => Some(*v as i64),
            Some(RadKvValue::Str(s)) => s.trim().parse::<i64>().ok(),
            None => None,
        }
    }

    pub fn kv_u64(&self, key: &str) -> Option<u64> {
        self.kv_int(key).and_then(|v| if v >= 0 { Some(v as u64) } else { None })
    }

    pub fn kv_f64(&self, key: &str) -> Option<f64> {
        match self.kv.get(key) {
            Some(RadKvValue::F64(v)) => Some(*v),
            Some(RadKvValue::Int(v)) => Some(*v as f64),
            Some(RadKvValue::Str(s)) => s.trim().parse::<f64>().ok(),
            None => None,
        }
    }

    pub fn kv_f32(&self, key: &str) -> Option<f32> {
        self.kv_f64(key).map(|v| v as f32)
    }

    pub fn kv_bool(&self, key: &str) -> Option<bool> {
        match self.kv.get(key) {
            Some(RadKvValue::Int(v)) => Some(*v != 0),
            Some(RadKvValue::Str(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" => Some(true),
                "0" | "false" | "no" => Some(false),
                _ => None,
            },
            Some(RadKvValue::F64(v)) => Some(*v != 0.0),
            None => None,
        }
    }

    pub fn kv_str(&self, key: &str) -> Option<&str> {
        match self.kv.get(key) {
            Some(RadKvValue::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn kv_int_first(&self, keys: &[&str]) -> Option<i64> {
        keys.iter().find_map(|k| self.kv_int(k))
    }

    pub fn kv_f64_first(&self, keys: &[&str]) -> Option<f64> {
        keys.iter().find_map(|k| self.kv_f64(k))
    }

    pub fn kv_str_first(&self, keys: &[&str]) -> Option<&str> {
        keys.iter().find_map(|k| self.kv_str(k))
    }

    pub fn kv_bool_first(&self, keys: &[&str]) -> Option<bool> {
        keys.iter().find_map(|k| self.kv_bool(k))
    }

    pub fn kv_int_list(&self, keys: &[&str]) -> Vec<i64> {
        for &k in keys {
            if let Some(s) = self.kv_str(k) {
                let parsed: Vec<i64> = s
                    .trim()
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|p| !p.is_empty())
                    .filter_map(|p| p.trim_matches('"').parse::<i64>().ok())
                    .collect();
                if !parsed.is_empty() {
                    return parsed;
                }
            } else if let Some(v) = self.kv_int(k) {
                return vec![v];
            }
        }
        Vec::new()
    }

    pub fn kv_str_list(&self, keys: &[&str]) -> Vec<String> {
        for &k in keys {
            if let Some(s) = self.kv_str(k) {
                let trimmed = s.trim();
                if trimmed.starts_with('[') && trimmed.ends_with(']') {
                    if let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed) {
                        if !arr.is_empty() {
                            return arr;
                        }
                    }
                }
                let parts: Vec<String> = trimmed
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .split(',')
                    .map(|p| p.trim().trim_matches('"').trim_matches('\'').to_string())
                    .filter(|p| !p.is_empty())
                    .collect();
                if !parts.is_empty() {
                    return parts;
                }
            }
        }
        Vec::new()
    }

    pub fn entry(&self, name: &str) -> Option<&RadEntry> {
        self.entry_index.get(name).map(|&i| &self.entries[i])
    }

    pub fn has_raw_tensor(&self, name: &str) -> bool {
        self.entry_index.contains_key(name)
    }

    pub fn arch_id_lower(&self) -> String {
        self.header.arch_id.trim().to_ascii_lowercase()
    }

    pub fn is_museglimmer(&self) -> bool {
        let a = self.arch_id_lower();
        a == "museglimmer" || a == "muse_glimmer" || a == "muse-glimmer" || a.starts_with("museglimmer")
    }

    pub fn is_qwen4exp(&self) -> bool {
        let a = self.arch_id_lower();
        a == "qwen4exp" || a == "qwen4_exp" || a == "qwen4_moe" || a == "qwen4moe" || a == "qwen4exp_fp8"
    }

    fn qwen4_gguf_source(&self) -> bool {
        self.kv_bool_first(&["qwen4exp.gguf_source", "gguf_source"]).unwrap_or(false)
    }

    fn layer_norm_offset_for(&self, leaf: &str) -> f32 {
        if self.is_museglimmer() {
            if matches!(
                leaf,
                "attn_norm.weight"
                    | "attn_post.weight"
                    | "post_attention_norm.weight"
                    | "ffn_norm.weight"
                    | "ffn_post.weight"
                    | "post_ffw_norm.weight"
            ) {
                return 1.0;
            }
            return 0.0;
        }
        if self.is_qwen4exp() && !self.qwen4_gguf_source() {
            if matches!(
                leaf,
                "attn_q_norm.weight"
                    | "attn_k_norm.weight"
                    | "attn_hc_norm.weight"
                    | "ffn_hc_norm.weight"
                    | "hc_attn_norm.weight"
                    | "hc_ffn_norm.weight"
                    | "qsa_q_norm.weight"
                    | "qsa_k_norm.weight"
                    | "indexer.q_norm.weight"
                    | "indexer.k_norm.weight"
                    | "ple_norm_key.weight"
                    | "ple_norm_query.weight"
                    | "ple_norm_conv.weight"
            ) {
                return 1.0;
            }
        }
        0.0
    }

    fn resolve_tensor<'a>(&'a self, name: &str) -> Option<ResolvedTensor<'a>> {
        if let Some(e) = self.entry(name) {
            let add = parse_blk_tensor(name)
                .map(|(_, leaf)| self.layer_norm_offset_for(leaf))
                .unwrap_or(0.0);
            return Some(ResolvedTensor::Direct {
                entry: e,
                post_add: add,
                neg_exp: false,
            });
        }
        if name == "output_hc_norm.weight" || name == "hc_out_norm.weight" {
            let alt = if name == "output_hc_norm.weight" {
                "hc_out_norm.weight"
            } else {
                "output_hc_norm.weight"
            };
            if let Some(e) = self.entry(alt) {
                let add = if self.is_qwen4exp() && !self.qwen4_gguf_source() {
                    1.0
                } else {
                    0.0
                };
                return Some(ResolvedTensor::Direct {
                    entry: e,
                    post_add: add,
                    neg_exp: false,
                });
            }
        }
        if let Some((l, leaf)) = parse_blk_tensor(name) {
            match leaf {
                "ffn_gate.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ffn_gate_up.weight")) {
                        if e.shape.len() >= 2 && (e.shape[0] % 2) == 0 {
                            let half = e.shape[0] / 2;
                            return Some(ResolvedTensor::RowSlice {
                                entry: e,
                                row_start: 0,
                                row_count: half,
                            });
                        }
                    }
                }
                "ffn_up.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ffn_gate_up.weight")) {
                        if e.shape.len() >= 2 && (e.shape[0] % 2) == 0 {
                            let half = e.shape[0] / 2;
                            return Some(ResolvedTensor::RowSlice {
                                entry: e,
                                row_start: half,
                                row_count: half,
                            });
                        }
                    }
                }
                "ffn_gate_shexp.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ffn_gate_up_shexp.weight")) {
                        if e.shape.len() >= 2 && (e.shape[0] % 2) == 0 {
                            let half = e.shape[0] / 2;
                            return Some(ResolvedTensor::RowSlice {
                                entry: e,
                                row_start: 0,
                                row_count: half,
                            });
                        }
                    }
                }
                "ffn_up_shexp.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ffn_gate_up_shexp.weight")) {
                        if e.shape.len() >= 2 && (e.shape[0] % 2) == 0 {
                            let half = e.shape[0] / 2;
                            return Some(ResolvedTensor::RowSlice {
                                entry: e,
                                row_start: half,
                                row_count: half,
                            });
                        }
                    }
                }
                "attn_q.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.attn_qg.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: 0.0,
                            neg_exp: false,
                        });
                    }
                }
                "post_attention_norm.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.attn_post.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: self.layer_norm_offset_for("attn_post.weight"),
                            neg_exp: false,
                        });
                    }
                }
                "attn_post.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.post_attention_norm.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: self.layer_norm_offset_for("post_attention_norm.weight"),
                            neg_exp: false,
                        });
                    }
                }
                "post_ffw_norm.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ffn_post.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: self.layer_norm_offset_for("ffn_post.weight"),
                            neg_exp: false,
                        });
                    }
                }
                "ffn_post.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.post_ffw_norm.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: self.layer_norm_offset_for("post_ffw_norm.weight"),
                            neg_exp: false,
                        });
                    }
                }
                "attn_q_norm.weight" if self.is_museglimmer() => {
                    let hd = self
                        .kv_int_first(&["head_dim", "text_config.head_dim"])
                        .unwrap_or(128) as usize;
                    let qk_sf = self
                        .kv_f64_first(&["qk_scale_factor", "text_config.qk_scale_factor"])
                        .unwrap_or(1.0) as f32;
                    return Some(ResolvedTensor::VirtualConst {
                        shape: vec![hd],
                        value: qk_sf,
                    });
                }
                "attn_k_norm.weight" if self.is_museglimmer() => {
                    let hd = self
                        .kv_int_first(&["head_dim", "text_config.head_dim"])
                        .unwrap_or(128) as usize;
                    return Some(ResolvedTensor::VirtualConst {
                        shape: vec![hd],
                        value: 1.0,
                    });
                }
                "hc_attn_norm.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.attn_hc_norm.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: self.layer_norm_offset_for("attn_hc_norm.weight"),
                            neg_exp: false,
                        });
                    }
                }
                "hc_attn_down.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.attn_hc_down.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: 0.0,
                            neg_exp: false,
                        });
                    }
                }
                "hc_attn_up.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.attn_hc_up.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: 0.0,
                            neg_exp: false,
                        });
                    }
                }
                "hc_attn_inject.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.attn_hc_inject.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: 0.0,
                            neg_exp: false,
                        });
                    }
                }
                "hc_ffn_norm.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ffn_hc_norm.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: self.layer_norm_offset_for("ffn_hc_norm.weight"),
                            neg_exp: false,
                        });
                    }
                }
                "hc_ffn_down.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ffn_hc_down.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: 0.0,
                            neg_exp: false,
                        });
                    }
                }
                "hc_ffn_up.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ffn_hc_up.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: 0.0,
                            neg_exp: false,
                        });
                    }
                }
                "hc_ffn_inject.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ffn_hc_inject.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: 0.0,
                            neg_exp: false,
                        });
                    }
                }
                "ssm_a" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ssm_a_log")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: 0.0,
                            neg_exp: true,
                        });
                    }
                }
                "ssm_alpha.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ssm_ab.weight")) {
                        if e.shape.len() >= 2 && (e.shape[0] % 2) == 0 {
                            let half = e.shape[0] / 2;
                            return Some(ResolvedTensor::RowSlice {
                                entry: e,
                                row_start: 0,
                                row_count: half,
                            });
                        }
                    }
                }
                "ssm_beta.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ssm_ab.weight")) {
                        if e.shape.len() >= 2 && (e.shape[0] % 2) == 0 {
                            let half = e.shape[0] / 2;
                            return Some(ResolvedTensor::RowSlice {
                                entry: e,
                                row_start: half,
                                row_count: half,
                            });
                        }
                    }
                }
                "attn_qkv.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ssm_inz.weight")) {
                        if e.shape.len() >= 2 {
                            let conv_dim = self
                                .entry(&format!("blk.{l}.ssm_conv1d.weight"))
                                .and_then(|c| c.shape.first().copied())
                                .unwrap_or(0);
                            if conv_dim > 0 && conv_dim < e.shape[0] {
                                return Some(ResolvedTensor::RowSlice {
                                    entry: e,
                                    row_start: 0,
                                    row_count: conv_dim,
                                });
                            }
                        }
                    }
                }
                "attn_gate.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.ssm_inz.weight")) {
                        if e.shape.len() >= 2 {
                            let conv_dim = self
                                .entry(&format!("blk.{l}.ssm_conv1d.weight"))
                                .and_then(|c| c.shape.first().copied())
                                .unwrap_or(0);
                            if conv_dim > 0 && conv_dim < e.shape[0] {
                                return Some(ResolvedTensor::RowSlice {
                                    entry: e,
                                    row_start: conv_dim,
                                    row_count: e.shape[0] - conv_dim,
                                });
                            }
                        }
                    }
                }
                "indexer.q_norm.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.qsa_q_norm.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: self.layer_norm_offset_for("qsa_q_norm.weight"),
                            neg_exp: false,
                        });
                    }
                }
                "indexer.k_norm.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.qsa_k_norm.weight")) {
                        return Some(ResolvedTensor::Direct {
                            entry: e,
                            post_add: self.layer_norm_offset_for("qsa_k_norm.weight"),
                            neg_exp: false,
                        });
                    }
                }
                "indexer.q_proj.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.qsa_qk.weight")) {
                        if e.shape.len() >= 2 {
                            let k_dim = self
                                .entry(&format!("blk.{l}.qsa_k_norm.weight"))
                                .and_then(|k| k.shape.first().copied())
                                .unwrap_or(0);
                            if k_dim > 0 && k_dim < e.shape[0] {
                                return Some(ResolvedTensor::RowSlice {
                                    entry: e,
                                    row_start: 0,
                                    row_count: e.shape[0] - k_dim,
                                });
                            }
                        }
                    }
                }
                "indexer.k_proj.weight" => {
                    if let Some(e) = self.entry(&format!("blk.{l}.qsa_qk.weight")) {
                        if e.shape.len() >= 2 {
                            let k_dim = self
                                .entry(&format!("blk.{l}.qsa_k_norm.weight"))
                                .and_then(|k| k.shape.first().copied())
                                .unwrap_or(0);
                            if k_dim > 0 && k_dim < e.shape[0] {
                                return Some(ResolvedTensor::RowSlice {
                                    entry: e,
                                    row_start: e.shape[0] - k_dim,
                                    row_count: k_dim,
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }

    pub fn expert_stack_info(&self, weight_name: &str) -> Option<(usize, usize, usize, usize, u8)> {
        let (l, leaf) = parse_blk_tensor(weight_name)?;
        let mode: u8 = match leaf {
            "ffn_gate_exps.weight" => 0,
            "ffn_up_exps.weight" => 1,
            "ffn_down_exps.weight" => 2,
            "ffn_gate_up_exps.weight" => 3,
            _ => return None,
        };
        let n_exp_meta = self
            .kv_int_first(&["n_expert", "text_config.num_experts", "num_experts", "qwen4exp.n_expert"])
            .unwrap_or(0) as usize;
        let first_name = match mode {
            0 | 1 | 3 => {
                let gu = format!("blk.{l}.ffn_gate_up_exps.0.weight");
                if self.has_raw_tensor(&gu) {
                    gu
                } else if mode == 0 && self.has_raw_tensor(&format!("blk.{l}.ffn_gate_exps.0.weight")) {
                    format!("blk.{l}.ffn_gate_exps.0.weight")
                } else if mode == 1 && self.has_raw_tensor(&format!("blk.{l}.ffn_up_exps.0.weight")) {
                    format!("blk.{l}.ffn_up_exps.0.weight")
                } else {
                    return None;
                }
            }
            2 => {
                let dn = format!("blk.{l}.ffn_down_exps.0.weight");
                if self.has_raw_tensor(&dn) {
                    dn
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let e0 = self.entry(&first_name)?;
        if e0.shape.len() < 2 {
            return None;
        }
        let stem = if first_name.contains("ffn_gate_up_exps.") {
            format!("blk.{l}.ffn_gate_up_exps.")
        } else if first_name.contains("ffn_gate_exps.") {
            format!("blk.{l}.ffn_gate_exps.")
        } else if first_name.contains("ffn_up_exps.") {
            format!("blk.{l}.ffn_up_exps.")
        } else {
            format!("blk.{l}.ffn_down_exps.")
        };
        let n_exp = if n_exp_meta > 0 && self.has_raw_tensor(&format!("{stem}{}.weight", n_exp_meta - 1)) {
            n_exp_meta
        } else {
            let mut c = 0usize;
            while self.has_raw_tensor(&format!("{stem}{c}.weight")) {
                c += 1;
            }
            c
        };
        if n_exp == 0 {
            return None;
        }
        let is_fused_gu = first_name.contains("ffn_gate_up_exps.");
        let n_out = if is_fused_gu && (mode == 0 || mode == 1) {
            e0.shape[0] / 2
        } else {
            e0.shape[0]
        };
        let n_in = e0.shape[1];
        Some((l, n_exp, n_out, n_in, mode))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.resolve_tensor(name).is_some() || self.expert_stack_info(name).is_some()
    }

    pub fn tensor_shape(&self, name: &str) -> Result<Vec<usize>> {
        if let Some(res) = self.resolve_tensor(name) {
            return match res {
                ResolvedTensor::Direct { entry, .. } => Ok(entry.shape.clone()),
                ResolvedTensor::RowSlice { entry, row_count, .. } => {
                    let mut sh = entry.shape.clone();
                    if !sh.is_empty() {
                        sh[0] = row_count;
                    }
                    Ok(sh)
                }
                ResolvedTensor::VirtualConst { shape, .. } => Ok(shape),
            };
        }
        if let Some((_, n_exp, n_out, n_in, _)) = self.expert_stack_info(name) {
            return Ok(vec![n_exp, n_out, n_in]);
        }
        bail!("missing rad tensor {name}")
    }

    pub fn decode_entry_rows_f32(&self, entry: &RadEntry, row_start: usize, row_count: usize) -> Result<Vec<f32>> {
        let (total_rows, cols) = logical_rows_cols(&entry.shape);
        if row_start.checked_add(row_count).map(|e| e > total_rows).unwrap_or(true) {
            bail!(
                "rad row slice {}..{} out of bounds for {} ({total_rows}x{cols})",
                row_start,
                row_start + row_count,
                entry.name
            );
        }
        if row_count == 0 || cols == 0 {
            return Ok(Vec::new());
        }
        let enc = &self.encodings[entry.enc as usize];
        let raw = self.raw_bytes();
        let mut pviews = Vec::with_capacity(enc.planes.len());
        for (pi, ep) in enc.planes.iter().enumerate() {
            let (poff, pbytes) = entry.planes[pi];
            pviews.push(PlaneView::new(raw, ep, poff, pbytes, total_rows, cols)?);
        }
        let mut out = vec![0.0f32; row_count * cols];
        match enc.scheme.as_str() {
            "plain" => {
                let ci = enc
                    .find_plane("codes")
                    .ok_or_else(|| anyhow!("plain encoding missing codes plane in {}", entry.name))?;
                let codes = &pviews[ci];
                decode_rows_parallel(row_count, cols, &mut out, |i, dst| {
                    codes.decode_row_f32(row_start + i, dst);
                })?;
            }
            "affine" => {
                decode_affine_rows(enc, &pviews, cols, row_start, row_count, &mut out)?;
            }
            "trellis" => {
                decode_trellis_rows(enc, &pviews, total_rows, cols, row_start, row_count, &mut out)?;
            }
            "m2xfp4" => {
                decode_m2xfp4_rows(enc, &pviews, cols, row_start, row_count, &mut out)?;
            }
            other => bail!("unsupported rad encoding scheme '{other}' in {}", entry.name),
        }
        Ok(out)
    }

    pub fn decode_entry_f32(&self, entry: &RadEntry) -> Result<Vec<f32>> {
        let (rows, _) = logical_rows_cols(&entry.shape);
        self.decode_entry_rows_f32(entry, 0, rows)
    }

    pub fn load_f32(&self, name: &str) -> Result<Vec<f32>> {
        let res = self
            .resolve_tensor(name)
            .ok_or_else(|| anyhow!("missing rad tensor {name}"))?;
        match res {
            ResolvedTensor::Direct {
                entry,
                post_add,
                neg_exp,
            } => {
                let mut v = self.decode_entry_f32(entry)?;
                if neg_exp {
                    for x in &mut v {
                        *x = -x.exp();
                    }
                }
                if post_add != 0.0 {
                    for x in &mut v {
                        *x += post_add;
                    }
                }
                Ok(v)
            }
            ResolvedTensor::RowSlice {
                entry,
                row_start,
                row_count,
            } => self.decode_entry_rows_f32(entry, row_start, row_count),
            ResolvedTensor::VirtualConst { shape, value } => {
                let n: usize = shape.iter().copied().product();
                Ok(vec![value; n])
            }
        }
    }

    pub fn load_rows_f32(&self, name: &str, row_start: usize, row_count: usize) -> Result<Vec<f32>> {
        let res = self
            .resolve_tensor(name)
            .ok_or_else(|| anyhow!("missing rad tensor {name}"))?;
        match res {
            ResolvedTensor::Direct {
                entry,
                post_add,
                neg_exp,
            } => {
                let mut v = self.decode_entry_rows_f32(entry, row_start, row_count)?;
                if neg_exp {
                    for x in &mut v {
                        *x = -x.exp();
                    }
                }
                if post_add != 0.0 {
                    for x in &mut v {
                        *x += post_add;
                    }
                }
                Ok(v)
            }
            ResolvedTensor::RowSlice {
                entry,
                row_start: base_start,
                row_count: base_count,
            } => {
                if row_start + row_count > base_count {
                    bail!(
                        "rad row slice {}..{} exceeds virtual slice len {base_count} for {name}",
                        row_start,
                        row_start + row_count
                    );
                }
                self.decode_entry_rows_f32(entry, base_start + row_start, row_count)
            }
            ResolvedTensor::VirtualConst { shape, value } => {
                let (_, cols) = logical_rows_cols(&shape);
                Ok(vec![value; row_count * cols])
            }
        }
    }

    pub fn load_bf16(&self, name: &str) -> Result<Vec<u16>> {
        let f = self.load_f32(name)?;
        Ok(f.into_iter().map(f32_to_bf16_rtne).collect())
    }

    pub fn load_f16(&self, name: &str) -> Result<Vec<u16>> {
        let f = self.load_f32(name)?;
        Ok(f.into_iter().map(dequant::f32_to_f16).collect())
    }

    pub fn load_q8_0(&self, name: &str) -> Result<(Vec<u8>, usize, usize)> {
        let sh = self.tensor_shape(name)?;
        let (n_out, n_in) = logical_rows_cols(&sh);
        if (n_in % 32) != 0 {
            bail!("rad load_q8_0 requires n_in divisible by 32, got {n_in} for {name}");
        }
        let f = self.load_f32(name)?;
        let q8 = dequant::quantize_f32_rows_to_q(&f, false);
        Ok((q8, n_out, n_in))
    }

    pub fn load_rows_q8_0(&self, name: &str, row_start: usize, row_count: usize) -> Result<Vec<u8>> {
        let f = self.load_rows_f32(name, row_start, row_count)?;
        Ok(dequant::quantize_f32_rows_to_q(&f, false))
    }

    pub fn load_i64(&self, name: &str) -> Result<Vec<i64>> {
        let entry = self
            .entry(name)
            .ok_or_else(|| anyhow!("missing rad integer tensor {name}"))?;
        let enc = &self.encodings[entry.enc as usize];
        if enc.scheme != "plain" {
            bail!("load_i64 requires plain encoding, got {} for {name}", enc.scheme);
        }
        let ci = enc
            .find_plane("codes")
            .ok_or_else(|| anyhow!("missing codes plane for {name}"))?;
        let ep = &enc.planes[ci];
        let (poff, pbytes) = entry.planes[ci];
        let (rows, cols) = logical_rows_cols(&entry.shape);
        let pv = PlaneView::new(self.raw_bytes(), ep, poff, pbytes, rows, cols)?;
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let row = pv.row_slice(r);
            match ep.dtype {
                RAD_I64 => {
                    for c in 0..cols {
                        out.push(read_i64_le(row, c * 8));
                    }
                }
                RAD_I32 => {
                    for c in 0..cols {
                        out.push(read_i32_le(row, c * 4) as i64);
                    }
                }
                RAD_U32 => {
                    for c in 0..cols {
                        out.push(read_u32_le(row, c * 4) as i64);
                    }
                }
                other => bail!("unsupported rad integer dtype {other} for {name}"),
            }
        }
        Ok(out)
    }

    pub fn load_expert_f32(&self, layer: usize, expert: usize, mode: u8) -> Result<Vec<f32>> {
        match mode {
            0 => {
                let gu = format!("blk.{layer}.ffn_gate_up_exps.{expert}.weight");
                if let Some(e) = self.entry(&gu) {
                    let half = e.shape[0] / 2;
                    return self.decode_entry_rows_f32(e, 0, half);
                }
                self.load_f32(&format!("blk.{layer}.ffn_gate_exps.{expert}.weight"))
            }
            1 => {
                let gu = format!("blk.{layer}.ffn_gate_up_exps.{expert}.weight");
                if let Some(e) = self.entry(&gu) {
                    let half = e.shape[0] / 2;
                    return self.decode_entry_rows_f32(e, half, half);
                }
                self.load_f32(&format!("blk.{layer}.ffn_up_exps.{expert}.weight"))
            }
            2 => self.load_f32(&format!("blk.{layer}.ffn_down_exps.{expert}.weight")),
            3 => self.load_f32(&format!("blk.{layer}.ffn_gate_up_exps.{expert}.weight")),
            _ => bail!("invalid expert mode {mode}"),
        }
    }

    pub fn has_dflash(&self) -> bool {
        self.entries.iter().any(|e| e.name.starts_with("dflash."))
    }

    pub fn draft_meta(&self) -> Option<RadDraftMeta> {
        if !self.has_dflash() {
            return None;
        }
        let arch = self
            .kv_str_first(&["draft.architectures", "draft.model_type", "draft.arch"])
            .unwrap_or("dflash2")
            .to_string();
        let n_layers = self
            .kv_int_first(&["draft.num_hidden_layers", "draft.n_layers"])
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                let mut mx = 0usize;
                for e in &self.entries {
                    if let Some(rest) = e.name.strip_prefix("dflash.blk.") {
                        if let Some(dot) = rest.find('.') {
                            if let Ok(idx) = rest[..dot].parse::<usize>() {
                                mx = mx.max(idx + 1);
                            }
                        }
                    }
                }
                mx
            });
        let n_embd = self
            .kv_int_first(&["draft.hidden_size", "draft.n_embd", "n_embd"])
            .unwrap_or(0) as usize;
        let n_head = self
            .kv_int_first(&["draft.num_attention_heads", "draft.n_head", "n_head"])
            .unwrap_or(0) as usize;
        let n_head_kv = self
            .kv_int_first(&["draft.num_key_value_heads", "draft.n_head_kv", "n_head_kv"])
            .unwrap_or(n_head as i64) as usize;
        let head_dim = self
            .kv_int_first(&["draft.head_dim", "head_dim"])
            .map(|v| v as usize)
            .unwrap_or_else(|| if n_head > 0 { n_embd / n_head } else { 0 });
        let n_ff = self
            .kv_int_first(&["draft.intermediate_size", "draft.n_ff", "n_ff"])
            .unwrap_or(0) as usize;
        let block_size = self
            .kv_int_first(&[
                "draft.block_size",
                "draft.dflash_config.block_size",
                "draft.num_draft_tokens",
            ])
            .unwrap_or(16) as usize;
        let target_layer_ids = self
            .kv_int_list(&[
                "draft.dflash_config.target_layer_ids",
                "draft.target_layer_ids",
            ])
            .into_iter()
            .filter_map(|v| usize::try_from(v).ok())
            .collect();
        let mask_token_id = self
            .kv_int_first(&["draft.dflash_config.mask_token_id", "draft.mask_token_id"])
            .unwrap_or(-1) as i32;
        Some(RadDraftMeta {
            arch,
            n_layers,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            block_size,
            target_layer_ids,
            mask_token_id,
            has_draft_head: self.has_raw_tensor("dflash.draft_head.weight"),
            has_fc: self.has_raw_tensor("dflash.fc.weight"),
        })
    }

    pub fn has_vision(&self) -> bool {
        self.entries.iter().any(|e| e.name.starts_with("v."))
    }

    pub fn vision_meta(&self) -> Option<RadVisionMeta> {
        if !self.has_vision() {
            return None;
        }
        let arch = self
            .kv_str_first(&["vision_config.model_type", "vision_config.arch"])
            .unwrap_or(self.header.arch_id.as_str())
            .to_string();
        let n_layers = self
            .kv_int_first(&[
                "vision_config.depth",
                "vision_config.num_hidden_layers",
                "vision_config.n_layers",
            ])
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                let mut mx = 0usize;
                for e in &self.entries {
                    if let Some(rest) = e.name.strip_prefix("v.blk.") {
                        if let Some(dot) = rest.find('.') {
                            if let Ok(idx) = rest[..dot].parse::<usize>() {
                                mx = mx.max(idx + 1);
                            }
                        }
                    }
                }
                mx
            });
        let hidden_size = self
            .kv_int_first(&["vision_config.hidden_size", "vision_config.embed_dim"])
            .unwrap_or(0) as usize;
        let intermediate_size = self
            .kv_int_first(&["vision_config.intermediate_size", "vision_config.mlp_dim"])
            .unwrap_or(0) as usize;
        let n_heads = self
            .kv_int_first(&["vision_config.num_heads", "vision_config.num_attention_heads"])
            .unwrap_or(0) as usize;
        let patch_size = self
            .kv_int_first(&["vision_config.patch_size"])
            .unwrap_or(14) as usize;
        let spatial_merge_size = self
            .kv_int_first(&["vision_config.spatial_merge_size", "vision_config.pooling_kernel_size"])
            .unwrap_or(2) as usize;
        let temporal_patch_size = self
            .kv_int_first(&["vision_config.temporal_patch_size"])
            .unwrap_or(1) as usize;
        let out_hidden_size = self
            .kv_int_first(&["vision_config.out_hidden_size", "n_embd", "text_config.hidden_size"])
            .unwrap_or(0) as usize;
        let image_size = self
            .kv_int_first(&["vision_config.image_size"])
            .unwrap_or(0) as usize;
        let deepstack_visual_indexes = self
            .kv_int_list(&["vision_config.deepstack_visual_indexes"])
            .into_iter()
            .filter_map(|v| usize::try_from(v).ok())
            .collect();
        Some(RadVisionMeta {
            arch,
            n_layers,
            hidden_size,
            intermediate_size,
            n_heads,
            patch_size,
            spatial_merge_size,
            temporal_patch_size,
            out_hidden_size,
            image_size,
            deepstack_visual_indexes,
        })
    }

    pub fn has_ple(&self) -> bool {
        self.entries
            .iter()
            .any(|e| e.name.contains(".ple_ngram.weight") || e.name == "per_layer_token_embd.weight")
    }

    pub fn ple_table_info(&self) -> Option<RadPleTableInfo> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.name.ends_with(".ple_ngram.weight") || e.name == "per_layer_token_embd.weight")?;
        let layer = parse_blk_tensor(&entry.name).map(|(l, _)| l).unwrap_or(0);
        let enc = &self.encodings[entry.enc as usize];
        let ci = enc.find_plane("codes")?;
        let ep_codes = &enc.planes[ci];
        let (data_offset, data_bytes) = entry.planes[ci];
        let (rows, head_dim) = logical_rows_cols(&entry.shape);
        let is_bf16 = enc.scheme == "plain" && ep_codes.dtype == RAD_BF16;
        let (scale_offset, scale_bytes, scale_dtype, scale_value) = if let Some(si) = enc.find_plane("scale") {
            let ep_s = &enc.planes[si];
            let (so, sb) = entry.planes[si];
            let val = PlaneView::new(self.raw_bytes(), ep_s, so, sb, rows, head_dim)
                .map(|pv| pv.at_f32(0, 0))
                .unwrap_or(1.0);
            (Some(so), Some(sb), Some(ep_s.dtype), val)
        } else {
            (None, None, None, 1.0)
        };
        let ngram_size = self
            .kv_int_first(&[
                "qwen4exp.ple_ngram",
                "ple_ngram",
                "text_config.ple_ngram_size",
                "ple_ngram_size",
            ])
            .unwrap_or(3) as usize;
        let ple_dim = self
            .kv_int_first(&[
                "qwen4exp.ple_embed_dim",
                "ple_embed_dim",
                "text_config.ple_dim",
                "ple_dim",
            ])
            .unwrap_or(0) as usize;
        let conv_kernel = self
            .kv_int_first(&[
                "qwen4exp.ple_conv_width",
                "ple_conv_width",
                "text_config.ple_conv_kernel",
            ])
            .unwrap_or(4) as usize;
        let dilation = self
            .kv_int_first(&["qwen4exp.ple_dilation", "ple_dilation"])
            .unwrap_or(1) as usize;
        let eos_id = self
            .kv_int_first(&["qwen4exp.ple_eos", "ple_eos"])
            .or_else(|| self.vocab.as_ref().map(|v| v.eos as i64))
            .unwrap_or(0) as i32;
        Some(RadPleTableInfo {
            layer,
            tensor_name: entry.name.clone(),
            rows,
            head_dim,
            dtype: ep_codes.dtype,
            data_offset,
            data_bytes,
            scale_offset,
            scale_bytes,
            scale_dtype,
            scale_value,
            is_bf16,
            ngram_size,
            ple_dim,
            conv_kernel,
            dilation,
            eos_id,
        })
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.vocab
            .as_ref()
            .and_then(|v| v.chat_template.as_deref())
            .or_else(|| self.kv_str_first(&["chat_template", "tokenizer.chat_template"]))
    }

    pub fn tokenizer_info(&self) -> Option<RadTokenizerInfo> {
        let v = self.vocab.as_ref()?;
        Some(RadTokenizerInfo {
            kind: v.kind,
            n_tokens: v.tokens.len(),
            bos: v.bos,
            eos: v.eos,
            eot: v.eot,
            pad_id: v.pad_id,
            unk: v.unk,
            sep: v.sep,
            add_bos: v.add_bos,
            add_eos: v.add_eos,
            chat_template: v.chat_template.clone(),
            ignore_merges: (v.flags & RAD_VOCAB_IGNORE_MERGES) != 0,
        })
    }
}

fn decode_rows_parallel<F>(row_count: usize, cols: usize, out: &mut [f32], f: F) -> Result<()>
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let n_thr = if row_count >= 64 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
            .min(row_count / 16)
            .max(1)
    } else {
        1
    };
    if n_thr <= 1 {
        for i in 0..row_count {
            f(i, &mut out[i * cols..(i + 1) * cols]);
        }
        return Ok(());
    }
    let per = row_count.div_ceil(n_thr);
    std::thread::scope(|sc| {
        let mut rem = out;
        let mut r0 = 0usize;
        while r0 < row_count {
            let take = (row_count - r0).min(per);
            let (part, rest) = rem.split_at_mut(take * cols);
            rem = rest;
            let base = r0;
            r0 += take;
            let f_ref = &f;
            sc.spawn(move || {
                for j in 0..take {
                    f_ref(base + j, &mut part[j * cols..(j + 1) * cols]);
                }
            });
        }
    });
    Ok(())
}

fn decode_rows_parallel_fallible<F>(row_count: usize, cols: usize, out: &mut [f32], f: F) -> Result<()>
where
    F: Fn(usize, &mut [f32]) -> Result<()> + Sync,
{
    let n_thr = if row_count >= 64 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
            .min(row_count / 16)
            .max(1)
    } else {
        1
    };
    if n_thr <= 1 {
        for i in 0..row_count {
            f(i, &mut out[i * cols..(i + 1) * cols])?;
        }
        return Ok(());
    }
    let per = row_count.div_ceil(n_thr);
    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        let mut rem = out;
        let mut r0 = 0usize;
        while r0 < row_count {
            let take = (row_count - r0).min(per);
            let (part, rest) = rem.split_at_mut(take * cols);
            rem = rest;
            let base = r0;
            r0 += take;
            let f_ref = &f;
            handles.push(sc.spawn(move || -> Result<()> {
                for j in 0..take {
                    f_ref(base + j, &mut part[j * cols..(j + 1) * cols])?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow!("rad decode worker panicked"))??;
        }
        Ok(())
    })
}

fn decode_affine_rows(
    enc: &RadEncoding,
    pviews: &[PlaneView<'_>],
    cols: usize,
    row_start: usize,
    row_count: usize,
    out: &mut [f32],
) -> Result<()> {
    let ci = enc
        .find_plane("codes")
        .ok_or_else(|| anyhow!("affine encoding missing codes plane"))?;
    let codes = &pviews[ci];
    let grid = enc.find_plane("grid").map(|i| &pviews[i]);
    let table = enc.find_plane("table").map(|i| &pviews[i]);
    let signs = enc.find_plane("signs").map(|i| &pviews[i]);
    let zero = enc.find_plane("zero").map(|i| &pviews[i]);

    let mut scales: Vec<&PlaneView<'_>> = Vec::new();
    let mut lv = 0usize;
    while let Some(si) = enc.find_level("scale", lv) {
        scales.push(&pviews[si]);
        lv += 1;
    }
    let mut mins: Vec<&PlaneView<'_>> = Vec::new();
    let mut mlv = 0usize;
    while let Some(mi) = enc.find_level("min", mlv) {
        mins.push(&pviews[mi]);
        mlv += 1;
    }

    let v_width = enc.code_width();
    let fw = parse_fwht_width(&enc.transform);
    let is_perm = enc.transform == "perm";
    let is_givens = enc.transform == "givens";
    let perm_view = if is_perm {
        let pi = enc
            .find_plane("t.perm")
            .ok_or_else(|| anyhow!("perm transform missing t.perm plane"))?;
        Some(&pviews[pi])
    } else {
        None
    };
    let giv_pairs = if is_givens {
        Some(&pviews[enc.find_plane("t.pairs").ok_or_else(|| anyhow!("givens missing t.pairs"))?])
    } else {
        None
    };
    let giv_angle = if is_givens {
        Some(&pviews[enc.find_plane("t.angle").ok_or_else(|| anyhow!("givens missing t.angle"))?])
    } else {
        None
    };
    let giv_scale = if is_givens {
        enc.find_plane("t.scale").map(|i| &pviews[i])
    } else {
        None
    };
    let giv_part = if is_givens {
        enc.find_plane("t.part").map(|i| &pviews[i])
    } else {
        None
    };

    let direct = v_width <= 1 && table.is_none() && signs.is_none() && zero.is_none() && mins.is_empty() && scales.len() <= 1;

    decode_rows_parallel_fallible(row_count, cols, out, |i, dst| {
        let r = row_start + i;
        if direct {
            codes.decode_row_f32(r, dst);
            if let Some(s) = scales.first() {
                let bc = if s.block[1] > 0 { s.block[1] as usize } else { cols };
                let sr = if s.block[0] > 0 { r / (s.block[0] as usize) } else { 0 };
                let mut c0 = 0usize;
                while c0 < cols {
                    let sc_col = if s.block[1] > 0 { c0 / bc } else { 0 };
                    let k = s.at_f32(sr, sc_col);
                    let c1 = (c0 + bc).min(cols);
                    for c in c0..c1 {
                        dst[c] *= k;
                    }
                    c0 = c1;
                }
            }
        } else {
            for c in 0..cols {
                let mut q = if v_width > 1 {
                    let gv = grid.ok_or_else(|| anyhow!("affine v_width={v_width} missing grid plane"))?;
                    let code = codes.at_i32(r, c / v_width);
                    if code < 0 || (code as usize) >= gv.pr {
                        bail!("row {r}: code {code} out of grid bounds {}", gv.pr);
                    }
                    gv.at_f32(code as usize, c % v_width)
                } else if let Some(tv) = table {
                    let code = codes.at_i32(r, c);
                    if code < 0 || (code as usize) >= tv.pc {
                        bail!("row {r}: code {code} out of table bounds {}", tv.pc);
                    }
                    tv.at_f32(0, code as usize)
                } else {
                    codes.at_f32(r, c)
                };
                if let Some(sg) = signs {
                    if sg.cover_f32(r, c) != 0.0 {
                        q = -q;
                    }
                }
                if let Some(zr) = zero {
                    q -= zr.cover_f32(r, c);
                }
                for s in &scales {
                    q *= s.cover_f32(r, c);
                }
                if !mins.is_empty() {
                    let mut m = 1.0f32;
                    for mp in &mins {
                        m *= mp.cover_f32(r, c);
                    }
                    q -= m;
                }
                dst[c] = q;
            }
        }
        if fw > 0 {
            let mut g = 0usize;
            while g + fw <= cols {
                fwht_unnormalized_inplace(&mut dst[g..g + fw]);
                g += fw;
            }
        } else if let Some(pm) = perm_view {
            let mut tmp = vec![0.0f32; cols];
            for c in 0..cols {
                let to = pm.at_i32(0, c);
                if to < 0 || (to as usize) >= cols {
                    bail!("perm sends column {c} to {to}");
                }
                tmp[to as usize] = dst[c];
            }
            dst.copy_from_slice(&tmp);
        } else if is_givens {
            apply_givens_inverse(
                giv_pairs.unwrap(),
                giv_angle.unwrap(),
                giv_scale,
                giv_part,
                r,
                dst,
            )?;
        }
        Ok(())
    })
}

fn decode_trellis_rows(
    enc: &RadEncoding,
    pviews: &[PlaneView<'_>],
    total_rows: usize,
    cols: usize,
    row_start: usize,
    row_count: usize,
    out: &mut [f32],
) -> Result<()> {
    let ci = enc
        .find_plane("codes")
        .ok_or_else(|| anyhow!("trellis encoding missing codes plane"))?;
    let si = enc
        .find_plane("scale")
        .ok_or_else(|| anyhow!("trellis encoding missing scale plane"))?;
    let ti = enc
        .find_plane("trellis")
        .ok_or_else(|| anyhow!("trellis encoding missing trellis plane"))?;
    let codes = &pviews[ci];
    let scale0 = &pviews[si];
    let scale1 = enc.find_level("scale", 1).map(|i| &pviews[i]);
    let scale_col = enc.find_plane("scale.col").map(|i| &pviews[i]);
    let trellis_ep = &enc.planes[ti];
    let trellis_pv = &pviews[ti];
    let mad_pv = enc.find_plane("trellis.mad").map(|i| &pviews[i]);

    let bits = codes.bits;
    if bits == 0 || bits > 8 {
        bail!("trellis unsupported code bit width {bits}");
    }
    let t_run = trellis_ep.block[0].max(1) as usize;
    let rb = trellis_ep.block[1].max(1) as usize;
    let n_states = trellis_ep.extent[0] as usize;
    if n_states == 0 || !n_states.is_power_of_two() {
        bail!("trellis state count {n_states} is not a power of two");
    }
    let l_bits = n_states.trailing_zeros() as usize;
    let mask = n_states - 1;
    let c_seam = l_bits.div_ceil(bits);
    let has_mad = mad_pv.is_some();

    let mut lut = vec![0.0f32; n_states];
    if let Some(mp) = mad_pv {
        let a = mp.at_u32(0, 0) & 0x00FF_FFFF;
        let b = mp.at_u32(1, 0);
        for st in 0..n_states {
            let h = (((st as u32) & 0x00FF_FFFF).wrapping_mul(a).wrapping_add(b)) & 0x3F3F_3F3F;
            let sum = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF);
            lut[st] = (sum as i32 - 126) as f32;
        }
    } else {
        for st in 0..n_states {
            lut[st] = trellis_pv.at_i32(st, 0) as f32;
        }
    }

    let s_bc = if scale0.block[1] > 0 {
        scale0.block[1] as usize
    } else {
        cols
    };
    let n_sblk = cols.div_ceil(s_bc);
    let col_blk = scale_col
        .map(|sc| if sc.block[1] > 0 { sc.block[1] as usize } else { cols })
        .unwrap_or(cols);
    let scale_col_vals: Option<Vec<f32>> = scale_col.map(|sc| {
        let mut v = Vec::with_capacity(sc.pc);
        for c in 0..sc.pc {
            v.push(sc.at_f32(0, c));
        }
        v
    });
    let fw = parse_fwht_width(&enc.transform);

    let block_scale = |r: usize, jb: usize| -> f32 {
        let sr = if scale0.block[0] > 0 {
            r / (scale0.block[0] as usize)
        } else {
            0
        };
        let sc = if scale0.block[1] > 0 { jb } else { 0 };
        let l1 = scale0.at_f32(sr, sc);
        if let Some(s1) = scale1 {
            let s2 = s1.cover_f32(r, jb * s_bc);
            bf16_to_f32(f32_to_bf16_rtne(l1 * s2))
        } else {
            l1
        }
    };

    let row_end = row_start + row_count;
    let first_run = row_start / t_run;
    let last_run = (row_end - 1) / t_run;
    let total_runs = last_run - first_run + 1;

    let decode_run_into = |run_idx: usize, dst_slice: &mut [f32], slice_row_base: usize| {
        let r0 = run_idx * t_run;
        let r1 = (r0 + t_run).min(total_rows);
        let mut state = vec![0usize; cols];
        let mut row_codes = vec![0u32; cols];
        let seam_start = r1.saturating_sub(c_seam).max(r0);
        for sr in seam_start..r1 {
            codes.decode_row_u32(sr, &mut row_codes);
            for j in 0..cols {
                state[j] = ((state[j] << bits) | (row_codes[j] as usize)) & mask;
            }
        }
        let mut bmax = if rb > 1 { vec![0.0f32; n_sblk] } else { Vec::new() };
        for r in r0..r1 {
            codes.decode_row_u32(r, &mut row_codes);
            for j in 0..cols {
                state[j] = ((state[j] << bits) | (row_codes[j] as usize)) & mask;
            }
            if rb > 1 && (r % rb) == 0 {
                let b_end = (r + rb).min(total_rows);
                for jb in 0..n_sblk {
                    let mut m = 0.0f32;
                    for rr in r..b_end {
                        let sr_val = block_scale(rr, jb).abs();
                        if sr_val > m {
                            m = sr_val;
                        }
                    }
                    bmax[jb] = m;
                }
            }
            if r < row_start || r >= row_end {
                continue;
            }
            let local_r = r - slice_row_base;
            let o = &mut dst_slice[local_r * cols..(local_r + 1) * cols];
            if rb > 1 {
                for jb in 0..n_sblk {
                    let c0 = jb * s_bc;
                    let c1 = (c0 + s_bc).min(cols);
                    let bm = bmax[jb];
                    if bm > 0.0 {
                        let sr_val = block_scale(r, jb);
                        let rt = sr_val / bm;
                        for j in c0..c1 {
                            o[j] = rb_round(lut[state[j]], rt, has_mad) * bm;
                        }
                    } else {
                        for j in c0..c1 {
                            o[j] = 0.0;
                        }
                    }
                }
            } else if let Some(ref cf) = scale_col_vals {
                for jb in 0..n_sblk {
                    let c0 = jb * s_bc;
                    let c1 = (c0 + s_bc).min(cols);
                    let sr_val = block_scale(r, jb);
                    for j in c0..c1 {
                        let c_sc = cf[j / col_blk];
                        o[j] = lut[state[j]] * (sr_val * c_sc);
                    }
                }
            } else {
                for jb in 0..n_sblk {
                    let c0 = jb * s_bc;
                    let c1 = (c0 + s_bc).min(cols);
                    let sr_val = block_scale(r, jb);
                    for j in c0..c1 {
                        o[j] = lut[state[j]] * sr_val;
                    }
                }
            }
            if fw > 0 {
                let mut g = 0usize;
                while g + fw <= cols {
                    fwht_unnormalized_inplace(&mut o[g..g + fw]);
                    g += fw;
                }
            }
        }
    };

    let n_thr = if total_runs >= 2 && row_count >= 64 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
            .min(total_runs)
            .max(1)
    } else {
        1
    };

    if n_thr <= 1 {
        for run_idx in first_run..=last_run {
            decode_run_into(run_idx, out, row_start);
        }
        return Ok(());
    }

    let runs_per = total_runs.div_ceil(n_thr);
    std::thread::scope(|sc| {
        let mut rem = out;
        let mut cur_run = first_run;
        let mut cur_row = row_start;
        while cur_run <= last_run {
            let end_run = (cur_run + runs_per - 1).min(last_run);
            let next_row = ((end_run + 1) * t_run).min(row_end);
            let take_rows = next_row - cur_row;
            let (part, rest) = rem.split_at_mut(take_rows * cols);
            rem = rest;
            let r_lo = cur_run;
            let r_hi = end_run;
            let base_row = cur_row;
            cur_run = end_run + 1;
            cur_row = next_row;
            let decode_ref = &decode_run_into;
            sc.spawn(move || {
                for run_idx in r_lo..=r_hi {
                    decode_ref(run_idx, part, base_row);
                }
            });
        }
    });
    Ok(())
}

fn decode_m2xfp4_rows(
    enc: &RadEncoding,
    pviews: &[PlaneView<'_>],
    cols: usize,
    row_start: usize,
    row_count: usize,
    out: &mut [f32],
) -> Result<()> {
    let ci = enc
        .find_plane("codes")
        .ok_or_else(|| anyhow!("m2xfp4 encoding missing codes plane"))?;
    let si = enc
        .find_plane("scale")
        .ok_or_else(|| anyhow!("m2xfp4 encoding missing scale plane"))?;
    let mi = enc
        .find_plane("meta")
        .ok_or_else(|| anyhow!("m2xfp4 encoding missing meta plane"))?;
    let codes = &pviews[ci];
    let scale = &pviews[si];
    let meta = &pviews[mi];
    decode_rows_parallel(row_count, cols, out, |i, dst| {
        let r = row_start + i;
        codes.decode_row_f32(r, dst);
        let sc_row = scale.row_slice(r);
        let mt_row = meta.row_slice(r);
        for j in 0..cols {
            let b = j >> 5;
            let q = (j & 31) >> 3;
            let k = ((mt_row[b] >> (2 * q)) & 3) as f32;
            let sc = e8m0_to_f32(sc_row[b]);
            dst[j] *= sc * (1.0f32 + 0.25f32 * k);
        }
    })
}

fn map_split_behavior(iarg: i64) -> SplitDelimiterBehavior {
    match iarg {
        0 => SplitDelimiterBehavior::Removed,
        1 => SplitDelimiterBehavior::Isolated,
        2 => SplitDelimiterBehavior::MergedWithPrevious,
        3 => SplitDelimiterBehavior::MergedWithNext,
        4 => SplitDelimiterBehavior::Contiguous,
        _ => SplitDelimiterBehavior::Isolated,
    }
}

fn map_prepend_scheme(iarg: i64) -> PrependScheme {
    match iarg {
        0 => PrependScheme::Never,
        1 => PrependScheme::First,
        2 => PrependScheme::Always,
        _ => PrependScheme::Always,
    }
}

pub fn load_tokenizer_from_radfile(rad: &RadFile) -> Result<Tokenizer> {
    let v = rad
        .vocab
        .as_ref()
        .ok_or_else(|| anyhow!("rad file contains no embedded tokenizer vocab"))?;
    if v.tokens.is_empty() {
        bail!("rad embedded tokenizer vocab has 0 tokens");
    }

    let unk_tok = if v.unk >= 0 && (v.unk as usize) < v.tokens.len() {
        Some(v.tokens[v.unk as usize].clone())
    } else {
        None
    };

    let mut end_of_word_suffix: Option<String> = None;
    let mut byte_fallback = false;
    for st in &v.steps {
        if st.kind == RAD_PRE_END_OF_WORD && !st.arg0.is_empty() {
            end_of_word_suffix = Some(st.arg0.clone());
        } else if st.kind == RAD_PRE_BYTE_FALLBACK || st.kind == RAD_DEC_BYTE_FALLBACK {
            byte_fallback = true;
        }
    }

    let model: ModelWrapper = match v.kind {
        RAD_TOK_BPE => {
            let mut vocab = BpeVocab::with_capacity(v.tokens.len());
            for (idx, tok) in v.tokens.iter().enumerate() {
                vocab.insert(tok.clone(), idx as u32);
            }
            let mut merges: Vec<(String, String)> = Vec::with_capacity(v.merges.len());
            for &(a, b) in &v.merges {
                let ta = v
                    .tokens
                    .get(a as usize)
                    .ok_or_else(|| anyhow!("rad vocab merge id {a} out of bounds"))?;
                let tb = v
                    .tokens
                    .get(b as usize)
                    .ok_or_else(|| anyhow!("rad vocab merge id {b} out of bounds"))?;
                merges.push((ta.clone(), tb.clone()));
            }
            let mut builder = BPE::builder().vocab_and_merges(vocab, merges);
            if (v.flags & RAD_VOCAB_IGNORE_MERGES) != 0 {
                builder = builder.ignore_merges(true);
            }
            if byte_fallback {
                builder = builder.byte_fallback(true);
            }
            if let Some(ref eow) = end_of_word_suffix {
                builder = builder.end_of_word_suffix(eow.clone());
            }
            if let Some(ref unk) = unk_tok {
                builder = builder.unk_token(unk.clone());
            }
            ModelWrapper::BPE(builder.build().map_err(|e| anyhow!("rad bpe build failed: {e}"))?)
        }
        RAD_TOK_UNIGRAM => {
            let mut pieces = Vec::with_capacity(v.tokens.len());
            for (i, tok) in v.tokens.iter().enumerate() {
                let sc = v.scores.get(i).copied().unwrap_or(0.0) as f64;
                pieces.push((tok.clone(), sc));
            }
            let unk_id = if v.unk >= 0 && (v.unk as usize) < v.tokens.len() {
                Some(v.unk as usize)
            } else {
                Some(0)
            };
            ModelWrapper::Unigram(
                Unigram::from(pieces, unk_id, byte_fallback)
                    .map_err(|e| anyhow!("rad unigram build failed: {e}"))?,
            )
        }
        RAD_TOK_WORDPIECE => {
            let mut vocab = BpeVocab::with_capacity(v.tokens.len());
            for (idx, tok) in v.tokens.iter().enumerate() {
                vocab.insert(tok.clone(), idx as u32);
            }
            let mut builder = WordPiece::builder().vocab(vocab);
            if let Some(ref unk) = unk_tok {
                builder = builder.unk_token(unk.clone());
            }
            ModelWrapper::WordPiece(
                builder
                    .build()
                    .map_err(|e| anyhow!("rad wordpiece build failed: {e}"))?,
            )
        }
        other => bail!("unsupported rad tokenizer kind {other}"),
    };

    let mut tok = Tokenizer::new(model);

    let mut norms: Vec<NormalizerWrapper> = Vec::new();
    let mut pretoks: Vec<PreTokenizerWrapper> = Vec::new();
    let mut decs: Vec<DecoderWrapper> = Vec::new();
    let mut normalized_added: Vec<AddedToken> = Vec::new();

    for st in &v.steps {
        match st.kind {
            RAD_NORM_NFC => norms.push(NormalizerWrapper::NFC(NFC)),
            RAD_NORM_NFKC => norms.push(NormalizerWrapper::NFKC(NFKC)),
            RAD_NORM_NFD => norms.push(NormalizerWrapper::NFD(NFD)),
            RAD_NORM_NFKD => norms.push(NormalizerWrapper::NFKD(NFKD)),
            RAD_NORM_LOWERCASE => norms.push(NormalizerWrapper::Lowercase(Lowercase)),
            RAD_NORM_STRIP => {
                let left = (st.flags & 1) != 0;
                let right = (st.flags & 2) != 0;
                norms.push(NormalizerWrapper::StripNormalizer(StripNormalizer::new(left, right)));
            }
            RAD_NORM_REPLACE => {
                if let Ok(rep) = ReplaceNormalizer::new(st.arg0.clone(), st.arg1.clone()) {
                    norms.push(NormalizerWrapper::Replace(rep));
                }
            }
            RAD_NORM_PREPEND => {
                norms.push(NormalizerWrapper::Prepend(PrependNormalizer::new(st.arg0.clone())));
            }
            RAD_PRE_BYTELEVEL => {
                let add_prefix = (st.flags & 1) != 0;
                let use_regex = (st.flags & 2) != 0;
                pretoks.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
                    add_prefix,
                    true,
                    use_regex,
                )));
            }
            RAD_PRE_SPLIT => {
                let invert = (st.flags & 1) != 0;
                let behav = map_split_behavior(st.iarg);
                let pat = if (st.flags & 2) != 0 {
                    SplitPattern::String(st.arg0.clone())
                } else {
                    SplitPattern::Regex(st.arg0.clone())
                };
                if let Ok(sp) = Split::new(pat, behav, invert) {
                    pretoks.push(PreTokenizerWrapper::Split(sp));
                }
            }
            RAD_PRE_DIGIT_GROUPS3 => {
                let invert = (st.flags & 1) != 0;
                let behav = map_split_behavior(st.iarg);
                let combined = if st.arg0.is_empty() {
                    "\\p{N}{1,3}".to_string()
                } else {
                    format!("{}|\\p{{N}}{{1,3}}", st.arg0)
                };
                if let Ok(sp) = Split::new(SplitPattern::Regex(combined), behav, invert) {
                    pretoks.push(PreTokenizerWrapper::Split(sp));
                }
            }
            RAD_PRE_METASPACE => {
                let rep = st.arg0.chars().next().unwrap_or('\u{2581}');
                let scheme = map_prepend_scheme(st.iarg);
                let split = (st.flags & 1) != 0;
                pretoks.push(PreTokenizerWrapper::Metaspace(Metaspace::new(rep, scheme, split)));
            }
            RAD_PRE_WHITESPACE => {
                pretoks.push(PreTokenizerWrapper::Whitespace(Whitespace));
            }
            RAD_PRE_PUNCTUATION => {
                pretoks.push(PreTokenizerWrapper::Punctuation(Punctuation::new(
                    map_split_behavior(st.iarg),
                )));
            }
            RAD_PRE_DIGITS => {
                let individual = (st.flags & 1) != 0;
                pretoks.push(PreTokenizerWrapper::Digits(Digits::new(individual)));
            }
            RAD_PRE_ADDED_NORMALIZED => {
                if !st.arg0.is_empty() {
                    normalized_added.push(AddedToken::from(st.arg0.clone(), false).normalized(true));
                }
            }
            RAD_DEC_BYTELEVEL => {
                let add_prefix = (st.flags & 1) != 0;
                let use_regex = (st.flags & 2) != 0;
                decs.push(DecoderWrapper::ByteLevel(ByteLevelDecoder::new(
                    add_prefix,
                    true,
                    use_regex,
                )));
            }
            RAD_DEC_METASPACE => {
                let rep = st.arg0.chars().next().unwrap_or('\u{2581}');
                let scheme = map_prepend_scheme(st.iarg);
                let split = (st.flags & 1) != 0;
                decs.push(DecoderWrapper::Metaspace(MetaspaceDecoder::new(rep, scheme, split)));
            }
            RAD_DEC_REPLACE => {
                if let Ok(rep) = ReplaceNormalizer::new(st.arg0.clone(), st.arg1.clone()) {
                    decs.push(DecoderWrapper::Replace(rep));
                }
            }
            RAD_DEC_STRIP => {
                let ch = st.arg0.chars().next().unwrap_or(' ');
                let left = (st.iarg & 0xFFFF) as usize;
                let right = ((st.iarg >> 16) & 0xFFFF) as usize;
                decs.push(DecoderWrapper::Strip(StripDecoder::new(ch, left, right)));
            }
            RAD_DEC_FUSE => {
                decs.push(DecoderWrapper::Fuse(FuseDecoder::new()));
            }
            RAD_DEC_BYTE_FALLBACK => {
                decs.push(DecoderWrapper::ByteFallback(ByteFallbackDecoder::new()));
            }
            _ => {}
        }
    }

    if !norms.is_empty() {
        let w = if norms.len() == 1 {
            norms.pop().unwrap()
        } else {
            NormalizerWrapper::Sequence(NormalizerSequence::new(norms))
        };
        tok.with_normalizer(Some(w));
    }

    if !pretoks.is_empty() {
        let w = if pretoks.len() == 1 {
            pretoks.pop().unwrap()
        } else {
            PreTokenizerWrapper::Sequence(PreTokSequence::new(pretoks))
        };
        tok.with_pre_tokenizer(Some(w));
    } else if v.kind == RAD_TOK_BPE {
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
    }

    if !decs.is_empty() {
        let w = if decs.len() == 1 {
            decs.pop().unwrap()
        } else {
            DecoderWrapper::Sequence(DecoderSequence::new(decs))
        };
        tok.with_decoder(Some(w));
    } else if v.kind == RAD_TOK_BPE {
        tok.with_decoder(Some(ByteLevelDecoder::new(false, true, true)));
    }

    let mut special_tokens: Vec<AddedToken> = Vec::new();
    let mut user_tokens: Vec<AddedToken> = Vec::new();
    let mut seen_special = std::collections::HashSet::new();

    for (idx, &ty) in v.types.iter().enumerate() {
        if let Some(t) = v.tokens.get(idx) {
            if t.is_empty() {
                continue;
            }
            if ty == RAD_TT_CONTROL {
                if seen_special.insert(t.clone()) {
                    special_tokens.push(AddedToken::from(t.clone(), true));
                }
            } else if ty == RAD_TT_USER_DEFINED {
                if seen_special.insert(t.clone()) {
                    user_tokens.push(AddedToken::from(t.clone(), false));
                }
            }
        }
    }
    for sid in [v.bos, v.eos, v.eot, v.pad_id, v.unk, v.sep] {
        if sid >= 0 && (sid as usize) < v.tokens.len() {
            let t = &v.tokens[sid as usize];
            if !t.is_empty() && seen_special.insert(t.clone()) {
                special_tokens.push(AddedToken::from(t.clone(), true));
            }
        }
    }
    if !special_tokens.is_empty() {
        tok.add_special_tokens(&special_tokens);
    }
    if !user_tokens.is_empty() {
        tok.add_tokens(&user_tokens);
    }
    if !normalized_added.is_empty() {
        tok.add_tokens(&normalized_added);
    }

    Ok(tok)
}

pub fn load_tokenizer_from_rad(path: &Path) -> Result<Tokenizer> {
    let rad = RadFile::open(path)?;
    load_tokenizer_from_radfile(&rad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::config::{ArchKind, LlmConfig};

    struct TestRadBuilder {
        arch_id: String,
        model_name: String,
        quant: String,
        recipe: String,
        created_by: String,
        kvs: Vec<(String, RadKvValue)>,
        encodings: Vec<RadEncoding>,
        tensors: Vec<(String, u32, Vec<usize>, Vec<Vec<u8>>)>,
        vocab: Option<RadVocab>,
        table_at_end: bool,
    }

    impl TestRadBuilder {
        fn new(arch_id: &str) -> Self {
            Self {
                arch_id: arch_id.to_string(),
                model_name: "test-model".to_string(),
                quant: "test".to_string(),
                recipe: "test-recipe".to_string(),
                created_by: "unit-test".to_string(),
                kvs: Vec::new(),
                encodings: Vec::new(),
                tensors: Vec::new(),
                vocab: None,
                table_at_end: false,
            }
        }

        fn kv_int(&mut self, k: &str, v: i64) -> &mut Self {
            self.kvs.push((k.to_string(), RadKvValue::Int(v)));
            self
        }

        fn kv_str(&mut self, k: &str, v: &str) -> &mut Self {
            self.kvs.push((k.to_string(), RadKvValue::Str(v.to_string())));
            self
        }

        fn kv_f64(&mut self, k: &str, v: f64) -> &mut Self {
            self.kvs.push((k.to_string(), RadKvValue::F64(v)));
            self
        }

        fn add_enc(&mut self, enc: RadEncoding) -> u32 {
            let idx = self.encodings.len() as u32;
            self.encodings.push(enc);
            idx
        }

        fn add_tensor(&mut self, name: &str, enc: u32, shape: Vec<usize>, planes: Vec<Vec<u8>>) {
            self.tensors.push((name.to_string(), enc, shape, planes));
        }

        fn build(&self) -> Vec<u8> {
            let mut str_blob: Vec<u8> = vec![0u8];
            let mut intern = |s: &str| -> u64 {
                if s.is_empty() {
                    return 0;
                }
                let off = str_blob.len() as u64;
                str_blob.extend_from_slice(s.as_bytes());
                str_blob.push(0);
                off
            };

            let arch_off = intern(&self.arch_id);
            let name_off = intern(&self.model_name);
            let quant_off = intern(&self.quant);
            let recipe_off = intern(&self.recipe);
            let created_off = intern(&self.created_by);

            let mut kv_bytes = Vec::new();
            for (k, v) in &self.kvs {
                let ko = intern(k);
                kv_bytes.extend_from_slice(&ko.to_le_bytes());
                match v {
                    RadKvValue::Int(x) => {
                        kv_bytes.extend_from_slice(&RAD_KV_INT.to_le_bytes());
                        kv_bytes.extend_from_slice(&0u32.to_le_bytes());
                        kv_bytes.extend_from_slice(&(*x as u64).to_le_bytes());
                    }
                    RadKvValue::Str(s) => {
                        let so = intern(s);
                        kv_bytes.extend_from_slice(&RAD_KV_STR.to_le_bytes());
                        kv_bytes.extend_from_slice(&0u32.to_le_bytes());
                        kv_bytes.extend_from_slice(&so.to_le_bytes());
                    }
                    RadKvValue::F64(f) => {
                        kv_bytes.extend_from_slice(&RAD_KV_F64.to_le_bytes());
                        kv_bytes.extend_from_slice(&0u32.to_le_bytes());
                        kv_bytes.extend_from_slice(&f.to_bits().to_le_bytes());
                    }
                }
            }

            let mut enc_bytes = Vec::new();
            for e in &self.encodings {
                let mut sb = [0u8; 24];
                sb[..e.scheme.len().min(23)].copy_from_slice(&e.scheme.as_bytes()[..e.scheme.len().min(23)]);
                let mut tb = [0u8; 24];
                tb[..e.transform.len().min(23)].copy_from_slice(&e.transform.as_bytes()[..e.transform.len().min(23)]);
                enc_bytes.extend_from_slice(&sb);
                enc_bytes.extend_from_slice(&tb);
                enc_bytes.extend_from_slice(&(e.planes.len() as i32).to_le_bytes());
                enc_bytes.extend_from_slice(&0i32.to_le_bytes());
                for p in 0..RAD_MAX_PLANES {
                    if let Some(ep) = e.planes.get(p) {
                        let mut rb = [0u8; 24];
                        rb[..ep.role.len().min(23)].copy_from_slice(&ep.role.as_bytes()[..ep.role.len().min(23)]);
                        enc_bytes.extend_from_slice(&rb);
                        enc_bytes.extend_from_slice(&ep.dtype.to_le_bytes());
                        enc_bytes.extend_from_slice(&ep.kind.to_le_bytes());
                        enc_bytes.extend_from_slice(&ep.block[0].to_le_bytes());
                        enc_bytes.extend_from_slice(&ep.block[1].to_le_bytes());
                        enc_bytes.extend_from_slice(&ep.extent[0].to_le_bytes());
                        enc_bytes.extend_from_slice(&ep.extent[1].to_le_bytes());
                    } else {
                        enc_bytes.extend_from_slice(&[0u8; ENC_PLANE_BYTES]);
                    }
                }
            }

            let mut entry_name_offs = Vec::new();
            for (nm, _, _, _) in &self.tensors {
                entry_name_offs.push(intern(nm));
            }

            let vocab_strings = self.vocab.as_ref().map(|v| {
                let tok_offs: Vec<u64> = v.tokens.iter().map(|t| intern(t)).collect();
                let step_offs: Vec<(u64, u64)> = v
                    .steps
                    .iter()
                    .map(|s| (intern(&s.arg0), intern(&s.arg1)))
                    .collect();
                let tmpl_off = v.chat_template.as_deref().map(&mut intern).unwrap_or(0);
                (tok_offs, step_offs, tmpl_off)
            });

            let mut out = vec![0u8; HEADER_BYTES];
            let align_up = |buf: &mut Vec<u8>, a: usize| {
                while buf.len() % a != 0 {
                    buf.push(0);
                }
            };

            let write_vocab = |buf: &mut Vec<u8>, v: &RadVocab, vs: &(Vec<u64>, Vec<(u64, u64)>, u64)| -> (u64, u64) {
                align_up(buf, 8);
                let v_off = buf.len() as u64;
                buf.extend_from_slice(&[0u8; VOCAB_HEADER_BYTES]);
                let tok_text_off = buf.len() as u64;
                for &so in &vs.0 {
                    buf.extend_from_slice(&so.to_le_bytes());
                }
                let tok_score_off = if !v.scores.is_empty() {
                    let o = buf.len() as u64;
                    for &sc in &v.scores {
                        buf.extend_from_slice(&sc.to_le_bytes());
                    }
                    o
                } else {
                    0
                };
                let tok_type_off = if !v.types.is_empty() {
                    let o = buf.len() as u64;
                    buf.extend_from_slice(&v.types);
                    align_up(buf, 8);
                    o
                } else {
                    0
                };
                let merge_off = if !v.merges.is_empty() {
                    align_up(buf, 8);
                    let o = buf.len() as u64;
                    for &(a, b) in &v.merges {
                        buf.extend_from_slice(&a.to_le_bytes());
                        buf.extend_from_slice(&b.to_le_bytes());
                    }
                    o
                } else {
                    0
                };
                let step_off = if !v.steps.is_empty() {
                    align_up(buf, 8);
                    let o = buf.len() as u64;
                    for (i, st) in v.steps.iter().enumerate() {
                        buf.extend_from_slice(&st.kind.to_le_bytes());
                        buf.extend_from_slice(&st.flags.to_le_bytes());
                        buf.extend_from_slice(&vs.1[i].0.to_le_bytes());
                        buf.extend_from_slice(&vs.1[i].1.to_le_bytes());
                        buf.extend_from_slice(&st.iarg.to_le_bytes());
                    }
                    o
                } else {
                    0
                };
                let v_bytes = (buf.len() as u64) - v_off;
                let h = v_off as usize;
                buf[h..h + 4].copy_from_slice(&v.kind.to_le_bytes());
                buf[h + 4..h + 8].copy_from_slice(&(v.tokens.len() as u32).to_le_bytes());
                buf[h + 8..h + 12].copy_from_slice(&(v.merges.len() as u32).to_le_bytes());
                buf[h + 12..h + 16].copy_from_slice(&(v.steps.len() as u32).to_le_bytes());
                buf[h + 16..h + 24].copy_from_slice(&tok_text_off.to_le_bytes());
                buf[h + 24..h + 32].copy_from_slice(&tok_score_off.to_le_bytes());
                buf[h + 32..h + 40].copy_from_slice(&tok_type_off.to_le_bytes());
                buf[h + 40..h + 48].copy_from_slice(&merge_off.to_le_bytes());
                buf[h + 48..h + 56].copy_from_slice(&step_off.to_le_bytes());
                buf[h + 56..h + 60].copy_from_slice(&v.bos.to_le_bytes());
                buf[h + 60..h + 64].copy_from_slice(&v.eos.to_le_bytes());
                buf[h + 64..h + 68].copy_from_slice(&v.eot.to_le_bytes());
                buf[h + 68..h + 72].copy_from_slice(&v.pad_id.to_le_bytes());
                buf[h + 72..h + 76].copy_from_slice(&v.unk.to_le_bytes());
                buf[h + 76..h + 80].copy_from_slice(&v.sep.to_le_bytes());
                buf[h + 80..h + 84].copy_from_slice(&(if v.add_bos { 1u32 } else { 0u32 }).to_le_bytes());
                buf[h + 84..h + 88].copy_from_slice(&(if v.add_eos { 1u32 } else { 0u32 }).to_le_bytes());
                buf[h + 88..h + 96].copy_from_slice(&vs.2.to_le_bytes());
                buf[h + 96..h + 104].copy_from_slice(&v.flags.to_le_bytes());
                (v_off, v_bytes)
            };

            let mut data_off = 0u64;
            let mut data_bytes = 0u64;
            let mut plane_records: Vec<(u64, u64)> = Vec::new();
            let mut dir_records: Vec<(usize, u64, u64, u64)> = Vec::new();

            let write_data = |buf: &mut Vec<u8>,
                              plane_recs: &mut Vec<(u64, u64)>,
                              dir_recs: &mut Vec<(usize, u64, u64, u64)>|
             -> (u64, u64) {
                align_up(buf, 256);
                let d_off = buf.len() as u64;
                for (_, _, _, planes) in &self.tensors {
                    align_up(buf, 256);
                    let e_off = buf.len() as u64;
                    let p_first = plane_recs.len();
                    for pb in planes {
                        align_up(buf, 256);
                        let p_off = buf.len() as u64;
                        buf.extend_from_slice(pb);
                        plane_recs.push((p_off, pb.len() as u64));
                    }
                    let e_bytes = (buf.len() as u64) - e_off;
                    dir_recs.push((p_first, planes.len() as u64, e_off, e_bytes));
                }
                let d_bytes = (buf.len() as u64) - d_off;
                (d_off, d_bytes)
            };

            let mut vocab_off_pos = 0u64;
            let mut vocab_len_pos = 0u64;

            if self.table_at_end {
                let (doff, dbytes) = write_data(&mut out, &mut plane_records, &mut dir_records);
                data_off = doff;
                data_bytes = dbytes;
            }

            align_up(&mut out, 8);
            let str_off_pos = out.len() as u64;
            out.extend_from_slice(&str_blob);

            align_up(&mut out, 8);
            let meta_off_pos = out.len() as u64;
            out.extend_from_slice(&kv_bytes);

            align_up(&mut out, 8);
            let enc_off_pos = out.len() as u64;
            out.extend_from_slice(&enc_bytes);

            if let (Some(v), Some(vs)) = (&self.vocab, &vocab_strings) {
                let (vo, vb) = write_vocab(&mut out, v, vs);
                vocab_off_pos = vo;
                vocab_len_pos = vb;
            }

            let dir_off_pos;
            let plane_off_pos;
            if !self.table_at_end {
                align_up(&mut out, 8);
                dir_off_pos = out.len() as u64;
                out.extend_from_slice(&vec![0u8; self.tensors.len() * ENTRY_BYTES]);
                align_up(&mut out, 8);
                plane_off_pos = out.len() as u64;
                let total_planes: usize = self.tensors.iter().map(|t| t.3.len()).sum();
                out.extend_from_slice(&vec![0u8; total_planes * PLANE_BYTES]);
                let (doff, dbytes) = write_data(&mut out, &mut plane_records, &mut dir_records);
                data_off = doff;
                data_bytes = dbytes;
            } else {
                align_up(&mut out, 8);
                dir_off_pos = out.len() as u64;
                out.extend_from_slice(&vec![0u8; self.tensors.len() * ENTRY_BYTES]);
                align_up(&mut out, 8);
                plane_off_pos = out.len() as u64;
                out.extend_from_slice(&vec![0u8; plane_records.len() * PLANE_BYTES]);
            }

            for (i, (_, enc, shape, _)) in self.tensors.iter().enumerate() {
                let base = (dir_off_pos as usize) + i * ENTRY_BYTES;
                let (p_first, n_planes, e_off, e_bytes) = dir_records[i];
                out[base..base + 8].copy_from_slice(&entry_name_offs[i].to_le_bytes());
                out[base + 24..base + 28].copy_from_slice(&enc.to_le_bytes());
                out[base + 28..base + 32].copy_from_slice(&(shape.len() as u32).to_le_bytes());
                for (d, &dim) in shape.iter().enumerate() {
                    let s = base + 32 + d * 8;
                    out[s..s + 8].copy_from_slice(&(dim as i64).to_le_bytes());
                }
                out[base + 80..base + 84].copy_from_slice(&(-1i32).to_le_bytes());
                out[base + 84..base + 88].copy_from_slice(&(-1i32).to_le_bytes());
                out[base + 92..base + 96].copy_from_slice(&(n_planes as u32).to_le_bytes());
                out[base + 96..base + 104].copy_from_slice(&(p_first as u64).to_le_bytes());
                out[base + 104..base + 112].copy_from_slice(&e_off.to_le_bytes());
                out[base + 112..base + 120].copy_from_slice(&e_bytes.to_le_bytes());
            }

            for (i, &(po, pb)) in plane_records.iter().enumerate() {
                let base = (plane_off_pos as usize) + i * PLANE_BYTES;
                out[base..base + 8].copy_from_slice(&po.to_le_bytes());
                out[base + 8..base + 16].copy_from_slice(&pb.to_le_bytes());
            }

            let file_bytes = out.len() as u64;
            out[0..4].copy_from_slice(&RAD_MAGIC.to_le_bytes());
            out[4..8].copy_from_slice(&RAD_FORMAT_VER.to_le_bytes());
            out[8..16].copy_from_slice(&file_bytes.to_le_bytes());
            out[16..24].copy_from_slice(&arch_off.to_le_bytes());
            out[24..32].copy_from_slice(&name_off.to_le_bytes());
            out[32..40].copy_from_slice(&quant_off.to_le_bytes());
            out[40..48].copy_from_slice(&recipe_off.to_le_bytes());
            out[48..56].copy_from_slice(&created_off.to_le_bytes());
            out[56..64].copy_from_slice(&str_off_pos.to_le_bytes());
            out[64..72].copy_from_slice(&(str_blob.len() as u64).to_le_bytes());
            out[72..80].copy_from_slice(&meta_off_pos.to_le_bytes());
            out[80..88].copy_from_slice(&(self.kvs.len() as u64).to_le_bytes());
            out[88..96].copy_from_slice(&dir_off_pos.to_le_bytes());
            out[96..104].copy_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out[104..112].copy_from_slice(&plane_off_pos.to_le_bytes());
            out[112..120].copy_from_slice(&(plane_records.len() as u64).to_le_bytes());
            out[120..128].copy_from_slice(&enc_off_pos.to_le_bytes());
            out[128..136].copy_from_slice(&(self.encodings.len() as u64).to_le_bytes());
            out[136..144].copy_from_slice(&vocab_off_pos.to_le_bytes());
            out[144..152].copy_from_slice(&vocab_len_pos.to_le_bytes());
            out[168..176].copy_from_slice(&data_off.to_le_bytes());
            out[176..184].copy_from_slice(&data_bytes.to_le_bytes());
            out
        }
    }

    fn pack_bits_rows(rows: &[Vec<u32>], bits: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for row in rows {
            let rb = (row.len() * bits).div_ceil(8);
            let mut buf = vec![0u8; rb];
            for (c, &v) in row.iter().enumerate() {
                let bit = c * bits;
                let bi = bit >> 3;
                let sh = bit & 7;
                let masked = v & ((1u32 << bits) - 1);
                buf[bi] |= (masked << sh) as u8;
                if sh + bits > 8 && bi + 1 < rb {
                    buf[bi + 1] |= (masked >> (8 - sh)) as u8;
                }
            }
            out.extend_from_slice(&buf);
        }
        out
    }

    #[test]
    fn test_plain_and_append_layout() {
        for &at_end in &[false, true] {
            let mut b = TestRadBuilder::new("llama");
            b.table_at_end = at_end;
            b.kv_int("n_layers", 2).kv_str("custom.key", "hello").kv_f64("rms_eps", 1e-6);
            let e_f32 = b.add_enc(RadEncoding {
                scheme: "plain".to_string(),
                transform: String::new(),
                planes: vec![RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                }],
            });
            let e_bf16 = b.add_enc(RadEncoding {
                scheme: "plain".to_string(),
                transform: String::new(),
                planes: vec![RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_BF16,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                }],
            });
            let e_f16 = b.add_enc(RadEncoding {
                scheme: "plain".to_string(),
                transform: String::new(),
                planes: vec![RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_F16,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                }],
            });
            let vals = vec![1.5f32, -2.25, 3.0, 0.5];
            let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bf16_bytes: Vec<u8> = vals.iter().flat_map(|&v| f32_to_bf16_rtne(v).to_le_bytes()).collect();
            let f16_bytes: Vec<u8> = vals.iter().flat_map(|&v| dequant::f32_to_f16(v).to_le_bytes()).collect();
            b.add_tensor("t.f32", e_f32, vec![2, 2], vec![f32_bytes]);
            b.add_tensor("t.bf16", e_bf16, vec![2, 2], vec![bf16_bytes]);
            b.add_tensor("t.f16", e_f16, vec![2, 2], vec![f16_bytes]);

            let rf = RadFile::from_bytes(b.build()).unwrap();
            assert_eq!(rf.header.arch_id, "llama");
            assert_eq!(rf.kv_int("n_layers"), Some(2));
            assert_eq!(rf.kv_str("custom.key"), Some("hello"));
            assert!((rf.kv_f64("rms_eps").unwrap() - 1e-6).abs() < 1e-12);
            assert_eq!(rf.load_f32("t.f32").unwrap(), vals);
            assert_eq!(rf.load_f32("t.bf16").unwrap(), vals);
            assert_eq!(rf.load_f32("t.f16").unwrap(), vals);
        }
    }

    #[test]
    fn test_affine_iq8r_w4nl_fp8_u2_mxfp4_nvfp4() {
        let mut b = TestRadBuilder::new("qwen4exp");

        let e_iq8r = b.add_enc(RadEncoding {
            scheme: "affine".to_string(),
            transform: "fwht128".to_string(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_I8,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_BF16,
                    kind: RAD_PLANE_TILED,
                    block: [1, 128],
                    extent: [0, 0],
                },
            ],
        });
        let mut codes_iq8 = vec![0u8; 256];
        codes_iq8[0] = 8u8;
        codes_iq8[128] = (-4i8) as u8;
        let sc0 = f32_to_bf16_rtne(1.0 / 128.0);
        let sc1 = f32_to_bf16_rtne(2.0 / 128.0);
        let mut sc_bytes = Vec::new();
        sc_bytes.extend_from_slice(&sc0.to_le_bytes());
        sc_bytes.extend_from_slice(&sc1.to_le_bytes());
        b.add_tensor("iq8r", e_iq8r, vec![1, 256], vec![codes_iq8, sc_bytes]);

        let e_w4nl = b.add_enc(RadEncoding {
            scheme: "affine".to_string(),
            transform: "fwht128".to_string(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_U4,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "table".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TABLE,
                    block: [0, 0],
                    extent: [1, 16],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_F8E4M3,
                    kind: RAD_PLANE_TILED,
                    block: [1, 64],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale.1".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [0, 0],
                    extent: [0, 0],
                },
            ],
        });
        let mut tbl = vec![0.0f32; 16];
        tbl[1] = 2.0;
        let tbl_bytes: Vec<u8> = tbl.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut w4_row = vec![0u32; 128];
        w4_row[0] = 1;
        let w4_codes = pack_bits_rows(&[w4_row], 4);
        let w4_s0 = vec![0x38u8, 0x38u8];
        let w4_s1 = (0.5f32 / 128.0).to_le_bytes().to_vec();
        b.add_tensor("w4nl", e_w4nl, vec![1, 128], vec![w4_codes, tbl_bytes, w4_s0, w4_s1]);

        let e_u2 = b.add_enc(RadEncoding {
            scheme: "affine".to_string(),
            transform: String::new(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_U2,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [1, 0],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "min".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [1, 0],
                    extent: [0, 0],
                },
            ],
        });
        let u2_codes = pack_bits_rows(&[vec![0, 1, 2, 3]], 2);
        b.add_tensor(
            "u2_head",
            e_u2,
            vec![1, 4],
            vec![u2_codes, 0.5f32.to_le_bytes().to_vec(), 1.0f32.to_le_bytes().to_vec()],
        );

        let e_mxfp4 = b.add_enc(RadEncoding {
            scheme: "affine".to_string(),
            transform: String::new(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_FP4E2M1,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_E8M0,
                    kind: RAD_PLANE_TILED,
                    block: [1, 32],
                    extent: [0, 0],
                },
            ],
        });
        let mut mx_row = vec![0u32; 32];
        mx_row[0] = 3;
        mx_row[1] = 8 | 4;
        b.add_tensor("mxfp4", e_mxfp4, vec![1, 32], vec![pack_bits_rows(&[mx_row], 4), vec![128u8]]);

        let e_nvfp4 = b.add_enc(RadEncoding {
            scheme: "affine".to_string(),
            transform: String::new(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_FP4E2M1,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_F8E4M3,
                    kind: RAD_PLANE_TILED,
                    block: [1, 16],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale.1".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [0, 0],
                    extent: [0, 0],
                },
            ],
        });
        let mut nv_row = vec![0u32; 16];
        nv_row[0] = 4;
        b.add_tensor(
            "nvfp4",
            e_nvfp4,
            vec![1, 16],
            vec![pack_bits_rows(&[nv_row], 4), vec![0x40u8], 0.25f32.to_le_bytes().to_vec()],
        );

        let rf = RadFile::from_bytes(b.build()).unwrap();

        let iq8 = rf.load_f32("iq8r").unwrap();
        let exp0 = 8.0 * bf16_to_f32(sc0);
        let exp1 = -4.0 * bf16_to_f32(sc1);
        for c in 0..128 {
            assert!((iq8[c] - exp0).abs() < 1e-6);
            assert!((iq8[128 + c] - exp1).abs() < 1e-6);
        }

        let w4 = rf.load_f32("w4nl").unwrap();
        let exp_w4 = 2.0 * fp8_e4m3_to_f32(0x38) * (0.5 / 128.0);
        for c in 0..128 {
            assert!((w4[c] - exp_w4).abs() < 1e-6);
        }

        let u2 = rf.load_f32("u2_head").unwrap();
        assert_eq!(u2, vec![-1.0, -0.5, 0.0, 0.5]);

        let mx = rf.load_f32("mxfp4").unwrap();
        assert!((mx[0] - 3.0).abs() < 1e-6);
        assert!((mx[1] - (-4.0)).abs() < 1e-6);

        let nv = rf.load_f32("nvfp4").unwrap();
        assert!((nv[0] - (2.0 * 2.0 * 0.25)).abs() < 1e-6);
    }

    #[test]
    fn test_trellis_iq4r_v2_and_v4_mad() {
        let mut b = TestRadBuilder::new("qwen4exp");

        let e_v2 = b.add_enc(RadEncoding {
            scheme: "trellis".to_string(),
            transform: String::new(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_U4,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_F8E4M3,
                    kind: RAD_PLANE_TILED,
                    block: [1, 4],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale.1".to_string(),
                    dtype: RAD_BF16,
                    kind: RAD_PLANE_TILED,
                    block: [0, 0],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "trellis".to_string(),
                    dtype: RAD_I8,
                    kind: RAD_PLANE_TABLE,
                    block: [4, 1],
                    extent: [256, 1],
                },
            ],
        });
        let rows_v2 = vec![
            vec![1, 2, 3, 4],
            vec![5, 6, 7, 8],
            vec![9, 10, 11, 12],
            vec![13, 14, 15, 0],
        ];
        let mut lut_v2 = vec![0u8; 256];
        for i in 0..256 {
            lut_v2[i] = ((i as i32 - 128).clamp(-127, 127) as i8) as u8;
        }
        let s0_v2 = vec![0x38u8; 4];
        let s1_v2 = f32_to_bf16_rtne(0.5).to_le_bytes().to_vec();
        b.add_tensor(
            "iq4r_v2",
            e_v2,
            vec![4, 4],
            vec![pack_bits_rows(&rows_v2, 4), s0_v2, s1_v2, lut_v2],
        );

        let e_v4 = b.add_enc(RadEncoding {
            scheme: "trellis".to_string(),
            transform: "fwht128".to_string(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_U4,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [1, 0],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "trellis".to_string(),
                    dtype: RAD_I8,
                    kind: RAD_PLANE_TABLE,
                    block: [4, 1],
                    extent: [256, 1],
                },
                RadEncPlane {
                    role: "trellis.mad".to_string(),
                    dtype: RAD_U32,
                    kind: RAD_PLANE_TABLE,
                    block: [0, 0],
                    extent: [2, 1],
                },
                RadEncPlane {
                    role: "scale.col".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [0, 128],
                    extent: [0, 0],
                },
            ],
        });
        let rows_v4 = vec![
            vec![1u32; 128],
            vec![2u32; 128],
            vec![3u32; 128],
            vec![4u32; 128],
        ];
        let s0_v4: Vec<u8> = [1.0f32 / 128.0; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let dummy_lut = vec![0u8; 256];
        let a_mad: u32 = 0x00B5_297B;
        let b_mad: u32 = 0x2545_F491;
        let mut mad_bytes = Vec::new();
        mad_bytes.extend_from_slice(&a_mad.to_le_bytes());
        mad_bytes.extend_from_slice(&b_mad.to_le_bytes());
        let sc_col = 2.0f32.to_le_bytes().to_vec();
        b.add_tensor(
            "iq4r_v4",
            e_v4,
            vec![4, 128],
            vec![pack_bits_rows(&rows_v4, 4), s0_v4, dummy_lut, mad_bytes, sc_col],
        );

        let rf = RadFile::from_bytes(b.build()).unwrap();

        let v2 = rf.load_f32("iq4r_v2").unwrap();
        let st_r0_c0 = ((13usize << 4) | 1usize) & 0xFF;
        let expected_v2_00 = ((st_r0_c0 as i32 - 128) as f32) * 0.5;
        assert!((v2[0] - expected_v2_00).abs() < 1e-5);

        let v4 = rf.load_f32("iq4r_v4").unwrap();
        let st0 = ((4usize << 4) | 1usize) & 0xFF;
        let h = (((st0 as u32) & 0x00FF_FFFF).wrapping_mul(a_mad).wrapping_add(b_mad)) & 0x3F3F_3F3F;
        let mad_val = ((h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)) as i32 - 126;
        let per_elem = (mad_val as f32) * (1.0 / 128.0) * 2.0;
        assert!((v4[0] - per_elem * 128.0).abs() < 1e-4);
        assert!(v4[1].abs() < 1e-5);
    }

    #[test]
    fn test_m2xfp4_and_virtual_split() {
        let mut b = TestRadBuilder::new("museglimmer");
        let e_m2 = b.add_enc(RadEncoding {
            scheme: "m2xfp4".to_string(),
            transform: String::new(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_FP4E2M1,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_E8M0,
                    kind: RAD_PLANE_TILED,
                    block: [1, 32],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "meta".to_string(),
                    dtype: RAD_U8,
                    kind: RAD_PLANE_TILED,
                    block: [1, 32],
                    extent: [0, 0],
                },
            ],
        });
        let mut r0 = vec![2u32; 32];
        r0[8] = 4;
        let r1 = vec![8 | 2u32; 32];
        let meta = vec![(0u8) | (2u8 << 2), 3u8];
        b.add_tensor(
            "blk.0.ffn_gate_up.weight",
            e_m2,
            vec![2, 32],
            vec![pack_bits_rows(&[r0, r1], 4), vec![127u8, 128u8], meta],
        );

        let rf = RadFile::from_bytes(b.build()).unwrap();
        assert!(rf.has_tensor("blk.0.ffn_gate.weight"));
        assert!(rf.has_tensor("blk.0.ffn_up.weight"));
        assert_eq!(rf.tensor_shape("blk.0.ffn_gate.weight").unwrap(), vec![1, 32]);
        assert_eq!(rf.tensor_shape("blk.0.ffn_up.weight").unwrap(), vec![1, 32]);
        let gate = rf.load_f32("blk.0.ffn_gate.weight").unwrap();
        let up = rf.load_f32("blk.0.ffn_up.weight").unwrap();
        assert!((gate[0] - 1.0).abs() < 1e-6);
        assert!((gate[8] - 3.0).abs() < 1e-6);
        assert!((up[0] - (-3.5)).abs() < 1e-6);
    }

    #[test]
    fn test_config_and_tokenizer_roundtrip() {
        let mut b = TestRadBuilder::new("museglimmer");
        b.kv_int("n_layers", 4)
            .kv_int("n_embd", 256)
            .kv_int("n_head", 4)
            .kv_int("n_head_kv", 2)
            .kv_int("head_dim", 64)
            .kv_int("n_ff", 512)
            .kv_int("n_vocab", 16)
            .kv_f64("rms_eps", 1e-6)
            .kv_f64("post_norm_eps", 1e-5)
            .kv_f64("output_multiplier", 0.5)
            .kv_f64("final_logit_softcapping", 30.0)
            .kv_f64("qk_scale_factor", 1.25)
            .kv_str("layer_types", "sliding_attention,full_attention,sliding_attention,full_attention")
            .kv_int("sliding_window", 512);

        b.vocab = Some(RadVocab {
            kind: RAD_TOK_BPE,
            tokens: vec![
                "<bos>".to_string(),
                "<eos>".to_string(),
                "h".to_string(),
                "e".to_string(),
                "l".to_string(),
                "o".to_string(),
                "he".to_string(),
                "ll".to_string(),
                "hell".to_string(),
                "hello".to_string(),
            ],
            scores: Vec::new(),
            types: vec![
                RAD_TT_CONTROL,
                RAD_TT_CONTROL,
                RAD_TT_NORMAL,
                RAD_TT_NORMAL,
                RAD_TT_NORMAL,
                RAD_TT_NORMAL,
                RAD_TT_NORMAL,
                RAD_TT_NORMAL,
                RAD_TT_NORMAL,
                RAD_TT_NORMAL,
            ],
            merges: vec![(2, 3), (4, 4), (6, 7), (8, 5)],
            steps: vec![
                RadVocabStep {
                    kind: RAD_PRE_BYTELEVEL,
                    flags: 0,
                    arg0: String::new(),
                    arg1: String::new(),
                    iarg: 0,
                },
                RadVocabStep {
                    kind: RAD_DEC_BYTELEVEL,
                    flags: 0,
                    arg0: String::new(),
                    arg1: String::new(),
                    iarg: 0,
                },
            ],
            bos: 0,
            eos: 1,
            eot: 1,
            pad_id: 0,
            unk: -1,
            sep: -1,
            add_bos: true,
            add_eos: false,
            chat_template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".to_string()),
            flags: 0,
        });

        let rf = RadFile::from_bytes(b.build()).unwrap();
        let cfg = LlmConfig::from_radfile(&rf).unwrap();
        assert_eq!(cfg.arch, ArchKind::MuseGlimmer);
        assert_eq!(cfg.n_layer, 4);
        assert_eq!(cfg.n_embd, 256);
        assert_eq!(cfg.layer_is_swa, vec![true, false, true, false]);
        assert!((cfg.logit_scale - 0.5).abs() < 1e-6);
        assert!((cfg.final_logit_softcap - 30.0).abs() < 1e-6);
        assert!((cfg.qk_scale_factor - 1.25).abs() < 1e-6);
        assert!((cfg.post_norm_eps - 1e-5).abs() < 1e-8);
        assert_eq!(rf.chat_template(), Some("{% for m in messages %}{{ m.content }}{% endfor %}"));

        let tok = load_tokenizer_from_radfile(&rf).unwrap();
        let enc = tok.encode("hello", false).unwrap();
        assert_eq!(enc.get_ids(), &[9]);
        let dec = tok.decode(enc.get_ids(), false).unwrap();
        assert_eq!(dec, "hello");

        let mut bq = TestRadBuilder::new("qwen4exp");
        bq.kv_int("n_layers", 4)
            .kv_int("n_embd", 2048)
            .kv_int("n_head", 16)
            .kv_int("n_head_kv", 4)
            .kv_int("head_dim", 128)
            .kv_int("n_ff", 512)
            .kv_int("n_expert", 64)
            .kv_int("n_expert_used", 8)
            .kv_int("qwen4exp.hc_count", 4)
            .kv_int("qwen4exp.hc_lowrank", 256)
            .kv_int("full_attention_interval", 4);
        let rfq = RadFile::from_bytes(bq.build()).unwrap();
        let cfgq = LlmConfig::from_radfile(&rfq).unwrap();
        assert_eq!(cfgq.arch, ArchKind::Qwen4Moe);
        assert_eq!(cfgq.n_expert, 64);
        assert_eq!(cfgq.n_expert_used, 8);
        assert_eq!(cfgq.hc_mult, 4);
        assert_eq!(cfgq.hc_low_rank, 256);
        assert_eq!(cfgq.layer_is_linear, vec![true, true, true, false]);
    }

    #[test]
    fn test_iq8r_g256_fp8_perm_givens_trellis_v3_and_helpers() {
        let mut b = TestRadBuilder::new("qwen4exp");
        b.kv_int("draft.num_hidden_layers", 2)
            .kv_int("draft.hidden_size", 128)
            .kv_int("draft.block_size", 8)
            .kv_str("draft.dflash_config.target_layer_ids", "0,4,8")
            .kv_int("vision_config.depth", 4)
            .kv_int("vision_config.hidden_size", 64)
            .kv_int("vision_config.patch_size", 14)
            .kv_int("qwen4exp.ple_ngram", 3)
            .kv_int("qwen4exp.ple_embed_dim", 16);

        let e_g256 = b.add_enc(RadEncoding {
            scheme: "affine".to_string(),
            transform: "fwht128".to_string(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_I8,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_BF16,
                    kind: RAD_PLANE_TILED,
                    block: [1, 256],
                    extent: [0, 0],
                },
            ],
        });
        let mut c256 = vec![0u8; 256];
        c256[0] = 10u8;
        c256[128] = 6u8;
        let sc256 = f32_to_bf16_rtne(1.0 / 128.0);
        b.add_tensor("iq8r_g256", e_g256, vec![1, 256], vec![c256, sc256.to_le_bytes().to_vec()]);

        let e_fp8 = b.add_enc(RadEncoding {
            scheme: "affine".to_string(),
            transform: String::new(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_F8E4M3,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_BF16,
                    kind: RAD_PLANE_TILED,
                    block: [0, 0],
                    extent: [0, 0],
                },
            ],
        });
        b.add_tensor(
            "blk.1.ple_ngram.weight",
            e_fp8,
            vec![2, 4],
            vec![vec![0x38u8; 8], f32_to_bf16_rtne(0.25).to_le_bytes().to_vec()],
        );

        let e_perm = b.add_enc(RadEncoding {
            scheme: "affine".to_string(),
            transform: "perm".to_string(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "t.perm".to_string(),
                    dtype: RAD_I32,
                    kind: RAD_PLANE_TABLE,
                    block: [0, 0],
                    extent: [1, 4],
                },
            ],
        });
        let p_in: Vec<u8> = [10.0f32, 20.0, 30.0, 40.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let p_map: Vec<u8> = [3i32, 1, 0, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        b.add_tensor("dflash.fc.weight", e_perm, vec![1, 4], vec![p_in, p_map]);

        let e_giv = b.add_enc(RadEncoding {
            scheme: "affine".to_string(),
            transform: "givens".to_string(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "t.pairs".to_string(),
                    dtype: RAD_I32,
                    kind: RAD_PLANE_TABLE,
                    block: [0, 0],
                    extent: [1, 2],
                },
                RadEncPlane {
                    role: "t.angle".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TABLE,
                    block: [0, 0],
                    extent: [1, 1],
                },
            ],
        });
        let g_in: Vec<u8> = [1.0f32, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let g_pairs: Vec<u8> = [0i32, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        let g_ang = (std::f32::consts::FRAC_PI_2).to_le_bytes().to_vec();
        b.add_tensor("v.patch.weight", e_giv, vec![1, 2], vec![g_in, g_pairs, g_ang]);

        let e_v3 = b.add_enc(RadEncoding {
            scheme: "trellis".to_string(),
            transform: String::new(),
            planes: vec![
                RadEncPlane {
                    role: "codes".to_string(),
                    dtype: RAD_U4,
                    kind: RAD_PLANE_TILED,
                    block: [1, 1],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "scale".to_string(),
                    dtype: RAD_F32,
                    kind: RAD_PLANE_TILED,
                    block: [1, 4],
                    extent: [0, 0],
                },
                RadEncPlane {
                    role: "trellis".to_string(),
                    dtype: RAD_I8,
                    kind: RAD_PLANE_TABLE,
                    block: [4, 2],
                    extent: [256, 1],
                },
            ],
        });
        let mut lut_v3 = vec![0u8; 256];
        for i in 0..256 {
            lut_v3[i] = ((i as i32 - 128).clamp(-127, 127) as i8) as u8;
        }
        let rows_v3 = vec![vec![1, 1, 1, 1], vec![2, 2, 2, 2], vec![3, 3, 3, 3], vec![4, 4, 4, 4]];
        let sc_v3: Vec<u8> = [1.0f32, 2.0, 0.5, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        b.add_tensor("iq4r_v3", e_v3, vec![4, 4], vec![pack_bits_rows(&rows_v3, 4), sc_v3, lut_v3]);

        let rf = RadFile::from_bytes(b.build()).unwrap();

        let g256 = rf.load_f32("iq8r_g256").unwrap();
        let sv = bf16_to_f32(sc256);
        assert!((g256[0] - 10.0 * sv).abs() < 1e-6);
        assert!((g256[128] - 6.0 * sv).abs() < 1e-6);

        let pm = rf.load_f32("dflash.fc.weight").unwrap();
        assert_eq!(pm, vec![30.0, 20.0, 40.0, 10.0]);

        let gv = rf.load_f32("v.patch.weight").unwrap();
        assert!(gv[0].abs() < 1e-5);
        assert!((gv[1] - 1.0).abs() < 1e-5);

        let v3 = rf.load_f32("iq4r_v3").unwrap();
        let st_r0 = ((4usize << 4) | 1usize) & 0xFF;
        let expected_v3_r0 = (((st_r0 as i32 - 128) as f32) * 0.5).round_ties_even() * 2.0;
        assert!((v3[0] - expected_v3_r0).abs() < 1e-5);

        assert!(rf.has_dflash());
        let dm = rf.draft_meta().unwrap();
        assert_eq!(dm.n_layers, 2);
        assert_eq!(dm.block_size, 8);
        assert_eq!(dm.target_layer_ids, vec![0, 4, 8]);
        assert!(dm.has_fc);

        assert!(rf.has_vision());
        let vm = rf.vision_meta().unwrap();
        assert_eq!(vm.n_layers, 4);
        assert_eq!(vm.hidden_size, 64);
        assert_eq!(vm.patch_size, 14);

        assert!(rf.has_ple());
        let pi = rf.ple_table_info().unwrap();
        assert_eq!(pi.layer, 1);
        assert_eq!(pi.rows, 2);
        assert_eq!(pi.head_dim, 4);
        assert!(!pi.is_bf16);
        assert!((pi.scale_value - 0.25).abs() < 1e-5);
    }
}
