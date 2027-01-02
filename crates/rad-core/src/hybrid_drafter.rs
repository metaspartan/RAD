use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use memmap2::Mmap;
use crate::suffix_spec::{AdaptiveSuffixStats, SuffixCorpus, SuffixIndex};
use crate::ubtree::UBTreeProposal;

pub const VARIANT_SLOTS: usize = 18;
pub const HYBRID_MAX_DRAFT: usize = 160;
const STATIC_NGRAM_REC_BYTES: usize = 44;
const STATIC_NGRAM_HEADER_BYTES: usize = 32;
const STATIC_NGRAM_MAX_K: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TokSeq {
    pub ids: [i32; 4],
    pub len: u8,
}

impl TokSeq {
    pub const EMPTY: Self = Self {
        ids: [-1; 4],
        len: 0,
    };

    #[inline]
    pub fn one(id: i32) -> Self {
        Self {
            ids: [id, -1, -1, -1],
            len: 1,
        }
    }

    #[inline]
    pub fn from_slice(sl: &[i32]) -> Self {
        let mut ids = [-1i32; 4];
        let n = sl.len().min(4);
        for i in 0..n {
            ids[i] = sl[i];
        }
        Self { ids, len: n as u8 }
    }
}

pub type VariantRow = [TokSeq; VARIANT_SLOTS];

#[derive(Clone, Copy)]
struct BakerRule {
    src: TokSeq,
    dst: TokSeq,
}

impl Default for BakerRule {
    fn default() -> Self {
        Self {
            src: TokSeq::EMPTY,
            dst: TokSeq::EMPTY,
        }
    }
}

#[derive(Clone, Copy)]
struct LockstepBakerRule {
    src1: TokSeq,
    src2: TokSeq,
    dst: TokSeq,
    confirmed: bool,
}

impl Default for LockstepBakerRule {
    fn default() -> Self {
        Self {
            src1: TokSeq::EMPTY,
            src2: TokSeq::EMPTY,
            dst: TokSeq::EMPTY,
            confirmed: false,
        }
    }
}

#[derive(Clone, Copy)]
struct SamEntry {
    pos: [i32; 8],
    next_idx: u8,
    hits: u8,
}

impl Default for SamEntry {
    fn default() -> Self {
        Self {
            pos: [-1; 8],
            next_idx: 0,
            hits: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct GapEntry {
    pos: [i32; 16],
    next_idx: u8,
    hits: u8,
}

impl Default for GapEntry {
    fn default() -> Self {
        Self {
            pos: [-1; 16],
            next_idx: 0,
            hits: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Lit2Entry {
    pos: [i32; 8],
    next_idx: u8,
    hits: u8,
}

impl Default for Lit2Entry {
    fn default() -> Self {
        Self {
            pos: [-1; 8],
            next_idx: 0,
            hits: 0,
        }
    }
}

#[derive(Clone)]
pub struct FlatHashTable<V: Copy + Default> {
    keys: Vec<u64>,
    gens: Vec<u32>,
    vals: Vec<V>,
    mask: usize,
    cur_gen: u32,
}

impl<V: Copy + Default> FlatHashTable<V> {
    pub fn with_power_of_two(cap: usize) -> Self {
        let sz = cap.max(64).next_power_of_two();
        Self {
            keys: vec![0u64; sz],
            gens: vec![0u32; sz],
            vals: vec![V::default(); sz],
            mask: sz - 1,
            cur_gen: 1,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    #[inline]
    pub fn reset(&mut self) {
        if self.cur_gen == u32::MAX {
            self.gens.fill(0);
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
    }

    #[inline]
    fn slot_index(&self, key: u64) -> usize {
        let mixed = key ^ (key >> 33);
        (mixed as usize) & self.mask
    }

    #[inline]
    pub fn get(&self, key: u64) -> Option<&V> {
        let base = self.slot_index(key);
        let g = self.cur_gen;
        for p in 0..8usize {
            let idx = (base + p) & self.mask;
            let sg = self.gens[idx];
            if sg != g {
                return None;
            }
            if self.keys[idx] == key {
                return Some(&self.vals[idx]);
            }
        }
        None
    }

    #[inline]
    pub fn get_or_insert_default(&mut self, key: u64) -> &mut V {
        let base = self.slot_index(key);
        let g = self.cur_gen;
        for p in 0..8usize {
            let idx = (base + p) & self.mask;
            if self.gens[idx] != g {
                self.gens[idx] = g;
                self.keys[idx] = key;
                self.vals[idx] = V::default();
                return &mut self.vals[idx];
            }
            if self.keys[idx] == key {
                return &mut self.vals[idx];
            }
        }
        self.gens[base] = g;
        self.keys[base] = key;
        self.vals[base] = V::default();
        &mut self.vals[base]
    }
}

pub fn build_tok_succ(tok: &tokenizers::Tokenizer, vocab_size: usize) -> Vec<i32> {
    let mut succ = vec![-1i32; vocab_size];
    let vocab = tok.get_vocab(false);
    for (s, &id_u32) in &vocab {
        let id = id_u32 as usize;
        if id >= vocab_size || s.is_empty() || s.len() > 16 {
            continue;
        }
        let bytes = s.as_bytes();
        let mut d_start = bytes.len();
        while d_start > 0 && bytes[d_start - 1].is_ascii_digit() {
            d_start -= 1;
        }
        let d_len = bytes.len() - d_start;
        if d_len == 0 || d_len > 4 {
            continue;
        }
        let prefix = &s[..d_start];
        if prefix.chars().any(|c| c.is_control() || c == '\n' || c == '\r' || c == '\t') {
            continue;
        }
        let digits = &s[d_start..];
        let Ok(val) = digits.parse::<u32>() else {
            continue;
        };
        let next_digits = if d_len > 1 && digits.starts_with('0') {
            let cap = 10u32.pow(d_len as u32);
            if val + 1 < cap {
                format!("{:0width$}", val + 1, width = d_len)
            } else {
                continue;
            }
        } else if d_len == 1 {
            if val < 9 || !prefix.is_empty() {
                format!("{}", val + 1)
            } else {
                continue;
            }
        } else {
            format!("{}", val + 1)
        };
        let next_key = format!("{prefix}{next_digits}");
        if let Some(&nid_u32) = vocab.get(&next_key) {
            let nid = nid_u32 as usize;
            if nid < vocab_size && nid != id {
                succ[id] = nid as i32;
            }
        }
    }
    succ
}

pub fn build_tok_case_variants(
    tok: &tokenizers::Tokenizer,
    vocab_size: usize,
) -> (Vec<VariantRow>, HashMap<TokSeq, VariantRow>) {
    let mut variants = vec![[TokSeq::EMPTY; VARIANT_SLOTS]; vocab_size];
    let mut seq_variants: HashMap<TokSeq, VariantRow> = HashMap::new();
    let mut seq_best_score: HashMap<TokSeq, u16> = HashMap::new();
    let mut best_score = vec![0u16; vocab_size];
    let vocab = tok.get_vocab(false);
    let sp = if vocab.contains_key("\u{0120}the") || vocab.contains_key("\u{0120}a") {
        "\u{0120}"
    } else {
        " "
    };
    let mut seen = HashSet::<String>::with_capacity(vocab.len() / 2);
    for (s, &id_u32) in &vocab {
        let id = id_u32 as usize;
        if id >= vocab_size || s.is_empty() {
            continue;
        }
        let body = if let Some(rest) = s.strip_prefix(sp) {
            rest
        } else {
            s.as_str()
        };
        if body.len() < 2 || body.len() > 24 || !body.is_ascii() {
            continue;
        }
        let bb = body.as_bytes();
        let all_lo = bb.iter().all(|b| b.is_ascii_lowercase());
        let is_title = bb[0].is_ascii_uppercase() && bb[1..].iter().all(|b| b.is_ascii_lowercase());
        if !all_lo && !is_title {
            continue;
        }
        let lower = body.to_ascii_lowercase();
        if !seen.insert(lower.clone()) {
            continue;
        }
        let mut title_b = lower.as_bytes().to_vec();
        title_b[0] = title_b[0].to_ascii_uppercase();
        let title = unsafe { String::from_utf8_unchecked(title_b) };
        let sp_lower = format!("{sp}{lower}");
        let sp_title = format!("{sp}{title}");
        let can_plural = lower.len() >= 3 && !lower.ends_with('s');
        let pl_lower = if can_plural { format!("{lower}s") } else { String::new() };
        let pl_title = if can_plural { format!("{title}s") } else { String::new() };
        let sp_pl_lower = if can_plural { format!("{sp}{pl_lower}") } else { String::new() };
        let sp_pl_title = if can_plural { format!("{sp}{pl_title}") } else { String::new() };
        let us_lower = format!("_{lower}");
        let us_pl_lower = if can_plural { format!("_{pl_lower}") } else { String::new() };
        let lp_lower = format!("({lower}");
        let lb_lower = format!("[{lower}");
        let lc_lower = format!("{{{lower}");
        let sl_lower = format!("/{lower}");
        let sl_pl_lower = if can_plural { format!("/{pl_lower}") } else { String::new() };
        let lp_pl_lower = if can_plural { format!("({pl_lower}") } else { String::new() };
        let dot_lower = format!(".{lower}");
        let dot_title = format!(".{title}");
        let keys = [
            lower.as_str(),
            title.as_str(),
            sp_lower.as_str(),
            sp_title.as_str(),
            pl_lower.as_str(),
            pl_title.as_str(),
            sp_pl_lower.as_str(),
            sp_pl_title.as_str(),
            us_lower.as_str(),
            us_pl_lower.as_str(),
            lp_lower.as_str(),
            lb_lower.as_str(),
            lc_lower.as_str(),
            sl_lower.as_str(),
            sl_pl_lower.as_str(),
            lp_pl_lower.as_str(),
            dot_lower.as_str(),
            dot_title.as_str(),
        ];
        let mut row = [TokSeq::EMPTY; VARIANT_SLOTS];
        let mut single_cnt = 0u16;
        let mut total_cnt = 0u16;
        for (slot, k) in keys.iter().enumerate() {
            if k.is_empty() {
                continue;
            }
            if let Some(&vid_u32) = vocab.get(*k) {
                let vid = vid_u32 as usize;
                if vid < vocab_size {
                    row[slot] = TokSeq::one(vid as i32);
                    if slot < 8 {
                        single_cnt += 1;
                    }
                    total_cnt += 1;
                }
            }
        }
        if single_cnt >= 2 {
            let plain_sp_lo = format!(" {lower}");
            let plain_sp_ti = format!(" {title}");
            let plain_sp_pl_lo = if can_plural { format!(" {pl_lower}") } else { String::new() };
            let plain_sp_pl_ti = if can_plural { format!(" {pl_title}") } else { String::new() };
            let plain_keys = [
                lower.as_str(),
                title.as_str(),
                plain_sp_lo.as_str(),
                plain_sp_ti.as_str(),
                pl_lower.as_str(),
                pl_title.as_str(),
                plain_sp_pl_lo.as_str(),
                plain_sp_pl_ti.as_str(),
                us_lower.as_str(),
                us_pl_lower.as_str(),
                lp_lower.as_str(),
                lb_lower.as_str(),
                lc_lower.as_str(),
                sl_lower.as_str(),
                sl_pl_lower.as_str(),
                lp_pl_lower.as_str(),
                dot_lower.as_str(),
                dot_title.as_str(),
            ];
            for (slot, pk) in plain_keys.iter().enumerate() {
                if row[slot].len > 0 || pk.is_empty() {
                    continue;
                }
                if let Ok(enc) = tok.encode(*pk, false) {
                    let ids = enc.get_ids();
                    if ids.len() >= 2
                        && ids.len() <= 4
                        && ids.iter().all(|&x| (x as usize) < vocab_size)
                    {
                        if let Ok(dec) = tok.decode(ids, false) {
                            if dec == *pk {
                                let mut arr = [-1i32; 4];
                                for (k, &x) in ids.iter().enumerate() {
                                    arr[k] = x as i32;
                                }
                                row[slot] = TokSeq {
                                    ids: arr,
                                    len: ids.len() as u8,
                                };
                                total_cnt += 1;
                            }
                        }
                    }
                }
            }
            let score = (single_cnt << 5) | total_cnt;
            for &seq in &row {
                if seq.len == 1 {
                    let vid = seq.ids[0] as usize;
                    if score > best_score[vid] {
                        best_score[vid] = score;
                        variants[vid] = row;
                    }
                } else if seq.len >= 2 {
                    let prev = seq_best_score.get(&seq).copied().unwrap_or(0);
                    if score > prev {
                        seq_best_score.insert(seq, score);
                        seq_variants.insert(seq, row);
                    }
                }
            }
        }
    }
    (variants, seq_variants)
}

#[derive(Clone, Debug)]
pub struct DigitCodec {
    pub tok_digits: Vec<Option<String>>,
    pub digit_tok: [i32; 10],
    pub minus_tok: Option<i32>,
    multi_map: HashMap<String, i32>,
    max_chunk_len: usize,
}

impl Default for DigitCodec {
    fn default() -> Self {
        Self {
            tok_digits: Vec::new(),
            digit_tok: [-1; 10],
            minus_tok: None,
            multi_map: HashMap::new(),
            max_chunk_len: 1,
        }
    }
}

#[derive(Clone, Copy)]
struct ParsedNum {
    val: i128,
    tok_len: usize,
    all_single_digit: bool,
    digit_width: usize,
    leading_zero: bool,
}

impl DigitCodec {
    #[inline]
    pub fn digits_of(&self, tok: i32) -> Option<&str> {
        if tok >= 0 && (tok as usize) < self.tok_digits.len() {
            self.tok_digits[tok as usize].as_deref()
        } else {
            None
        }
    }

    #[inline]
    pub fn is_digit_tok(&self, tok: i32) -> bool {
        self.digits_of(tok).is_some()
    }

    #[inline]
    pub fn is_minus_tok(&self, tok: i32) -> bool {
        self.minus_tok == Some(tok)
    }

    pub fn encode_i64_into(
        &self,
        val: i64,
        single_only: bool,
        zero_pad_width: usize,
        out: &mut [i32],
    ) -> usize {
        let mut written = 0usize;
        if val < 0 {
            let Some(mt) = self.minus_tok else {
                return 0;
            };
            if written >= out.len() {
                return 0;
            }
            out[written] = mt;
            written += 1;
        }
        let mut abs_v = (val as i128).unsigned_abs();
        let mut rev = [0u8; 24];
        let mut dlen = 0usize;
        if abs_v == 0 {
            rev[0] = b'0';
            dlen = 1;
        } else {
            while abs_v > 0 && dlen < 24 {
                rev[dlen] = b'0' + (abs_v % 10) as u8;
                abs_v /= 10;
                dlen += 1;
            }
        }
        let target_w = zero_pad_width.max(dlen).min(24);
        let mut digits = [b'0'; 24];
        let pad = target_w - dlen;
        for i in 0..dlen {
            digits[pad + i] = rev[dlen - 1 - i];
        }
        let s = unsafe { std::str::from_utf8_unchecked(&digits[..target_w]) };
        let mut i = 0usize;
        while i < target_w {
            let mut matched = false;
            if !single_only && self.max_chunk_len > 1 {
                let max_l = self.max_chunk_len.min(target_w - i);
                for l in (2..=max_l).rev() {
                    if let Some(&tid) = self.multi_map.get(&s[i..i + l]) {
                        if written >= out.len() {
                            return 0;
                        }
                        out[written] = tid;
                        written += 1;
                        i += l;
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                let d = (digits[i] - b'0') as usize;
                let tid = self.digit_tok[d];
                if tid < 0 || written >= out.len() {
                    return 0;
                }
                out[written] = tid;
                written += 1;
                i += 1;
            }
        }
        written
    }

    #[inline]
    fn is_num_start<F: Fn(usize) -> i32>(&self, at: &F, stream_end: usize, pos: usize) -> bool {
        if pos >= stream_end {
            return false;
        }
        if pos > 0 && self.is_digit_tok(at(pos - 1)) {
            return false;
        }
        let t = at(pos);
        if self.is_digit_tok(t) {
            return true;
        }
        self.is_minus_tok(t) && pos + 1 < stream_end && self.is_digit_tok(at(pos + 1))
    }

    fn parse_num_span<F: Fn(usize) -> i32>(&self, at: &F, stream_end: usize, pos: usize) -> Option<ParsedNum> {
        if !self.is_num_start(at, stream_end, pos) {
            return None;
        }
        let mut cur = pos;
        let mut neg = false;
        if self.is_minus_tok(at(cur)) {
            neg = true;
            cur += 1;
        }
        let mut val: i128 = 0;
        let mut tok_len = if neg { 1usize } else { 0usize };
        let mut digit_width = 0usize;
        let mut all_single_digit = true;
        let mut first_digit = 0u8;
        let mut n_dig_toks = 0usize;
        while cur < stream_end && tok_len < 12 {
            let Some(ds) = self.digits_of(at(cur)) else {
                break;
            };
            if ds.len() != 1 {
                all_single_digit = false;
            }
            for &b in ds.as_bytes() {
                if digit_width == 0 {
                    first_digit = b;
                }
                digit_width += 1;
                if digit_width > 18 {
                    return None;
                }
                val = val.checked_mul(10)?.checked_add((b - b'0') as i128)?;
            }
            cur += 1;
            tok_len += 1;
            n_dig_toks += 1;
        }
        if n_dig_toks == 0 {
            return None;
        }
        if cur < stream_end && self.is_digit_tok(at(cur)) {
            return None;
        }
        let signed_val = if neg { -val } else { val };
        Some(ParsedNum {
            val: signed_val,
            tok_len,
            all_single_digit,
            digit_width,
            leading_zero: digit_width > 1 && first_digit == b'0',
        })
    }
}

pub fn build_digit_codec(vocab_pieces: &[String]) -> DigitCodec {
    let n = vocab_pieces.len();
    let mut tok_digits = vec![None; n];
    let mut digit_tok = [-1i32; 10];
    let mut minus_tok = None;
    let mut multi_map = HashMap::new();
    let mut max_chunk_len = 1usize;
    for (id, s) in vocab_pieces.iter().enumerate() {
        if s == "-" {
            if minus_tok.is_none() {
                minus_tok = Some(id as i32);
            }
        } else if !s.is_empty() && s.len() <= 8 && s.bytes().all(|b| b.is_ascii_digit()) {
            tok_digits[id] = Some(s.clone());
            if s.len() == 1 {
                let d = (s.as_bytes()[0] - b'0') as usize;
                if digit_tok[d] < 0 {
                    digit_tok[d] = id as i32;
                }
            } else {
                multi_map.entry(s.clone()).or_insert(id as i32);
                if s.len() > max_chunk_len {
                    max_chunk_len = s.len();
                }
            }
        }
    }
    DigitCodec {
        tok_digits,
        digit_tok,
        minus_tok,
        multi_map,
        max_chunk_len,
    }
}

pub fn build_digit_codec_from_tokenizer(tok: &tokenizers::Tokenizer, vocab_size: usize) -> DigitCodec {
    let mut pieces = vec![String::new(); vocab_size];
    for (s, id_u32) in tok.get_vocab(false) {
        let id = id_u32 as usize;
        if id < vocab_size {
            pieces[id] = s;
        }
    }
    build_digit_codec(&pieces)
}

pub fn extrapolate_numeric_sequence(
    v1: i128,
    v2: i128,
    v3_opt: Option<i128>,
    v4_opt: Option<i128>,
) -> Option<i64> {
    if v1 == v2 {
        return None;
    }
    let pred = if let Some(v3) = v3_opt {
        let d1 = v1 - v2;
        let d2 = v2 - v3;
        if d1 == d2 {
            Some(v1 + d1)
        } else {
            let dd = d1 - d2;
            if dd != 0 {
                let quad_ok = if let Some(v4) = v4_opt {
                    (v2 - v3) - (v3 - v4) == dd
                } else {
                    dd.abs() <= 16 && ((d1 > 0 && d2 > 0) || (d1 < 0 && d2 < 0))
                };
                if quad_ok {
                    Some(v1 + d1 + dd)
                } else {
                    None
                }
            } else {
                None
            }
        }
    } else {
        let d = v1 - v2;
        if (1..=16).contains(&d.abs()) || (d != 0 && d % 10 == 0 && d.abs() <= 1000) {
            Some(v1 + d)
        } else {
            None
        }
    };
    pred.and_then(|v| i64::try_from(v).ok())
}

fn collect_cadence_occs(cands_desc: &[usize], r1: usize, r2: usize) -> ([usize; 4], usize) {
    let mut out = [0usize; 4];
    out[0] = r1;
    out[1] = r2;
    let mut cnt = 2usize;
    let mut prev_stride = r1.saturating_sub(r2);
    let mut prev = r2;
    while cnt < 4 && prev_stride > 0 {
        let mut found: Option<usize> = None;
        for &c in cands_desc {
            if c >= prev {
                continue;
            }
            let diff = ((prev - c) as isize - prev_stride as isize).abs();
            if diff <= 6 {
                found = Some(c);
                break;
            }
        }
        if let Some(c) = found {
            prev_stride = prev - c;
            prev = c;
            out[cnt] = c;
            cnt += 1;
        } else {
            break;
        }
    }
    (out, cnt)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamProbeMeta {
    pub len: usize,
    pub match_len: usize,
    pub diff_verified: bool,
}

#[derive(Clone)]
pub struct SkeletonSam {
    hist: Vec<i32>,
    indexed_len: usize,
    index4: FlatHashTable<SamEntry>,
    index3: FlatHashTable<SamEntry>,
    index_gap: FlatHashTable<GapEntry>,
    index_lit2: FlatHashTable<Lit2Entry>,
    tok_freq: FlatHashTable<u32>,
    last_match_end: Cell<usize>,
    tok_succ: Arc<Vec<i32>>,
    tok_variants: Arc<Vec<VariantRow>>,
    tok_seq_variants: Arc<HashMap<TokSeq, VariantRow>>,
    digit_codec: Option<Arc<DigitCodec>>,
}

impl Default for SkeletonSam {
    fn default() -> Self {
        Self::new()
    }
}

impl SkeletonSam {
    pub fn new() -> Self {
        Self {
            hist: Vec::with_capacity(4096),
            indexed_len: 0,
            index4: FlatHashTable::with_power_of_two(16384),
            index3: FlatHashTable::with_power_of_two(16384),
            index_gap: FlatHashTable::with_power_of_two(16384),
            index_lit2: FlatHashTable::with_power_of_two(8192),
            tok_freq: FlatHashTable::with_power_of_two(8192),
            last_match_end: Cell::new(0),
            tok_succ: Arc::new(Vec::new()),
            tok_variants: Arc::new(Vec::new()),
            tok_seq_variants: Arc::new(HashMap::new()),
            digit_codec: None,
        }
    }

    pub fn with_tables(
        tok_succ: Arc<Vec<i32>>,
        tok_variants: Arc<Vec<VariantRow>>,
        tok_seq_variants: Arc<HashMap<TokSeq, VariantRow>>,
        digit_codec: Option<Arc<DigitCodec>>,
    ) -> Self {
        let mut s = Self::new();
        s.tok_succ = tok_succ;
        s.tok_variants = tok_variants;
        s.tok_seq_variants = tok_seq_variants;
        s.digit_codec = digit_codec;
        s
    }

    pub fn set_digit_codec(&mut self, codec: Arc<DigitCodec>) {
        self.digit_codec = Some(codec);
    }

    pub fn set_variants(
        &mut self,
        tok_variants: Arc<Vec<VariantRow>>,
        tok_seq_variants: Arc<HashMap<TokSeq, VariantRow>>,
    ) {
        self.tok_variants = tok_variants;
        self.tok_seq_variants = tok_seq_variants;
    }

    pub fn set_tok_succ(&mut self, tok_succ: Arc<Vec<i32>>) {
        self.tok_succ = tok_succ;
    }

    pub fn hist(&self) -> &[i32] {
        &self.hist
    }

    pub fn reset(&mut self) {
        self.hist.clear();
        self.indexed_len = 0;
        self.index4.reset();
        self.index3.reset();
        self.index_gap.reset();
        self.index_lit2.reset();
        self.tok_freq.reset();
        self.last_match_end.set(0);
    }

    #[inline]
    fn hash4(a: i32, b: i32, c: i32, d: i32) -> u64 {
        let mut h: u64 = 14695981039346656037u64;
        for &v in &[a, b, c, d] {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(1099511628211u64);
        }
        if h == 0 { 1 } else { h }
    }

    #[inline]
    fn hash3(a: i32, b: i32, c: i32) -> u64 {
        let mut h: u64 = 14695981039346656037u64;
        for &v in &[a, b, c] {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(1099511628211u64);
        }
        if h == 0 { 1 } else { h }
    }

    #[inline]
    fn lookup_variant_row(&self, seq: TokSeq) -> Option<VariantRow> {
        if seq.len == 1 {
            let t0 = seq.ids[0];
            if t0 >= 0 && (t0 as usize) < self.tok_variants.len() {
                let row = self.tok_variants[t0 as usize];
                if row.iter().any(|&p| p.len > 0) {
                    return Some(row);
                }
            }
        } else if seq.len >= 2 {
            if let Some(&row) = self.tok_seq_variants.get(&seq) {
                return Some(row);
            }
        }
        None
    }

    pub fn feed(&mut self, tokens: &[i32]) {
        if tokens.is_empty() {
            return;
        }
        let gap_start = tokens.len().saturating_sub(4096);
        for (i, &t) in tokens.iter().enumerate() {
            self.feed_one(t, i >= gap_start);
        }
    }

    pub fn feed_one(&mut self, tok: i32, index_gap: bool) {
        let pos = self.hist.len();
        self.hist.push(tok);
        self.indexed_len = self.hist.len();
        let freq = self.tok_freq.get_or_insert_default((tok as u32) as u64 ^ 0x517cc1b727220a95u64);
        *freq = freq.saturating_add(1);
        let pos_i32 = pos as i32;
        if pos >= 2 {
            let k3 = Self::hash3(self.hist[pos - 2], self.hist[pos - 1], self.hist[pos]);
            let e3 = self.index3.get_or_insert_default(k3);
            e3.pos[(e3.next_idx & 7) as usize] = pos_i32;
            e3.next_idx = (e3.next_idx + 1) & 7;
            if e3.hits < 255 {
                e3.hits += 1;
            }
        }
        if pos >= 3 {
            let k4 = Self::hash4(
                self.hist[pos - 3],
                self.hist[pos - 2],
                self.hist[pos - 1],
                self.hist[pos],
            );
            let e4 = self.index4.get_or_insert_default(k4);
            e4.pos[(e4.next_idx & 7) as usize] = pos_i32;
            e4.next_idx = (e4.next_idx + 1) & 7;
            if e4.hits < 255 {
                e4.hits += 1;
            }
        }
        if index_gap && pos >= 1 {
            let prev_t = self.hist[pos - 1];
            let kl2 = (((prev_t as u32) as u64) << 32) | ((tok as u32) as u64);
            let el2 = self.index_lit2.get_or_insert_default(kl2);
            el2.pos[(el2.next_idx & 7) as usize] = pos_i32;
            el2.next_idx = (el2.next_idx + 1) & 7;
            if el2.hits < 255 {
                el2.hits += 1;
            }
        }
        if index_gap && pos >= 4 {
            for g in 1..=12usize {
                if pos < g + 3 {
                    break;
                }
                let kg = Self::hash4(
                    self.hist[pos - g - 3],
                    self.hist[pos - g - 2],
                    self.hist[pos - g - 1],
                    self.hist[pos],
                );
                let eg = self.index_gap.get_or_insert_default(kg);
                let last_s = ((eg.next_idx + 15) & 15) as usize;
                if !(eg.hits > 0 && eg.pos[last_s] == pos_i32) {
                    eg.pos[(eg.next_idx & 15) as usize] = pos_i32;
                    eg.next_idx = (eg.next_idx + 1) & 15;
                    if eg.hits < 255 {
                        eg.hits += 1;
                    }
                }
            }
        }
    }

    fn expand_baker_variants(
        &self,
        rules: &mut [BakerRule; 40],
        n_rm: &mut usize,
        src: TokSeq,
        dst: TokSeq,
    ) -> bool {
        let (Some(sv), Some(dv)) = (
            self.lookup_variant_row(src),
            self.lookup_variant_row(dst),
        ) else {
            return false;
        };
        let mut h_slot = VARIANT_SLOTS;
        let mut q_slot = VARIANT_SLOTS;
        for s in 0..VARIANT_SLOTS {
            if sv[s] == src {
                h_slot = s;
            }
            if dv[s] == dst {
                q_slot = s;
            }
        }
        if h_slot >= VARIANT_SLOTS || h_slot != q_slot {
            return false;
        }
        for s in 0..VARIANT_SLOTS {
            if s == h_slot || *n_rm >= 40 {
                continue;
            }
            let vs = sv[s];
            let vd = dv[s];
            if vs.len == 0 || vd.len == 0 || vs == vd {
                continue;
            }
            let mut clash = false;
            for r in 0..*n_rm {
                if rules[r].src == vs || rules[r].dst == vd {
                    clash = true;
                    break;
                }
            }
            if !clash {
                rules[*n_rm] = BakerRule { src: vs, dst: vd };
                *n_rm += 1;
            }
        }
        true
    }

    fn expand_lockstep_baker_variants(
        &self,
        rules: &mut [LockstepBakerRule; 48],
        n_rm: &mut usize,
        src1: TokSeq,
        src2: TokSeq,
        dst: TokSeq,
        base_confirmed: bool,
    ) {
        let (Some(sv1), Some(dv)) = (
            self.lookup_variant_row(src1),
            self.lookup_variant_row(dst),
        ) else {
            return;
        };
        let sv2_opt = if src2.len > 0 {
            self.lookup_variant_row(src2)
        } else {
            None
        };
        let mut h_slot = VARIANT_SLOTS;
        let mut q_slot = VARIANT_SLOTS;
        for s in 0..VARIANT_SLOTS {
            if sv1[s] == src1 {
                h_slot = s;
            }
            if dv[s] == dst {
                q_slot = s;
            }
        }
        if h_slot >= VARIANT_SLOTS || h_slot != q_slot {
            return;
        }
        let sv2_aligned = sv2_opt.filter(|r2| r2[h_slot] == src2);
        for s in 0..VARIANT_SLOTS {
            if s == h_slot || *n_rm >= 48 {
                continue;
            }
            let vs1 = sv1[s];
            let vd = dv[s];
            if vs1.len == 0 || vd.len == 0 || vs1 == vd {
                continue;
            }
            let vs2 = sv2_aligned.map(|r2| r2[s]).unwrap_or(TokSeq::EMPTY);
            let mut clash = false;
            for r in 0..*n_rm {
                if rules[r].src1 == vs1 || rules[r].dst == vd {
                    clash = true;
                    break;
                }
            }
            if !clash {
                rules[*n_rm] = LockstepBakerRule {
                    src1: vs1,
                    src2: vs2,
                    dst: vd,
                    confirmed: vs2.len > 0 || base_confirmed,
                };
                *n_rm += 1;
            }
        }
    }

    fn extract_lockstep_baker_rules(
        &self,
        extra: &[i32],
        r1: usize,
        r2: usize,
        vtail: usize,
    ) -> ([LockstepBakerRule; 48], usize) {
        const MULTI_PAIRS: &[(usize, usize)] = &[
            (1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2),
            (1, 4), (4, 1), (2, 3), (3, 2), (2, 4), (4, 2),
            (3, 3), (3, 4), (4, 3), (4, 4),
        ];
        let mut rules = [LockstepBakerRule::default(); 48];
        let mut n_rm = 0usize;
        let mut n_sem = 0usize;
        let mut rm_hits = 0usize;
        let mut n_lit = 1usize;
        let n = self.hist.len();
        let at_v = |idx: usize| -> i32 {
            if idx < n { self.hist[idx] } else { extra[idx - n] }
        };
        let max_back = vtail.saturating_sub(r1).min(40);
        if max_back < 2 {
            return (rules, 0);
        }
        let q_lo = vtail.saturating_sub(max_back);
        let mut hi1 = r1;
        let mut hi2 = r2;
        let mut hi2_valid = r2 < r1;
        let mut qi = vtail;
        while qi > q_lo && hi1 > 0 {
            let t1 = self.hist[hi1 - 1];
            let tq = at_v(qi - 1);
            if t1 == tq {
                if hi2_valid {
                    if hi2 > 0 && self.hist[hi2 - 1] == tq {
                        hi2 -= 1;
                    } else {
                        hi2_valid = false;
                    }
                }
                n_lit += 1;
                hi1 -= 1;
                qi -= 1;
                continue;
            }
            if let Some(ref dc) = self.digit_codec {
                if dc.is_digit_tok(t1) && dc.is_digit_tok(tq) {
                    let mut c1 = hi1;
                    let mut cq = qi;
                    while c1 > 0 && dc.is_digit_tok(self.hist[c1 - 1]) && hi1 - c1 < 12 {
                        c1 -= 1;
                    }
                    if c1 > 0 && dc.is_minus_tok(self.hist[c1 - 1]) {
                        c1 -= 1;
                    }
                    while cq > q_lo && dc.is_digit_tok(at_v(cq - 1)) && qi - cq < 12 {
                        cq -= 1;
                    }
                    if cq > q_lo && dc.is_minus_tok(at_v(cq - 1)) {
                        cq -= 1;
                    }
                    if hi2_valid {
                        let mut c2 = hi2;
                        while c2 > 0 && dc.is_digit_tok(self.hist[c2 - 1]) && hi2 - c2 < 12 {
                            c2 -= 1;
                        }
                        if c2 > 0 && dc.is_minus_tok(self.hist[c2 - 1]) {
                            c2 -= 1;
                        }
                        if c2 < hi2 {
                            hi2 = c2;
                        } else {
                            hi2_valid = false;
                        }
                    }
                    hi1 = c1;
                    qi = cq;
                    continue;
                }
            }
            let mut matched_r: i32 = -1;
            let mut conflict = false;
            for &want_sl in &[4u8, 3u8, 2u8, 1u8] {
                for r in 0..n_rm {
                    let rr = rules[r];
                    if rr.src1.len != want_sl {
                        continue;
                    }
                    let sl = rr.src1.len as usize;
                    let dl = rr.dst.len as usize;
                    let mut src_m = hi1 >= sl;
                    if src_m {
                        for k in 0..sl {
                            if self.hist[hi1 - sl + k] != rr.src1.ids[k] {
                                src_m = false;
                                break;
                            }
                        }
                    }
                    let mut dst_m = qi >= q_lo + dl;
                    if dst_m {
                        for k in 0..dl {
                            if at_v(qi - dl + k) != rr.dst.ids[k] {
                                dst_m = false;
                                break;
                            }
                        }
                    }
                    if src_m && dst_m {
                        matched_r = r as i32;
                        break;
                    }
                    if src_m || dst_m {
                        conflict = true;
                    }
                }
                if matched_r >= 0 {
                    break;
                }
            }
            if matched_r >= 0 {
                let rr = rules[matched_r as usize];
                hi1 -= rr.src1.len as usize;
                qi -= rr.dst.len as usize;
                if hi2_valid {
                    if rr.src2.len > 0 && hi2 >= rr.src2.len as usize {
                        let sl2 = rr.src2.len as usize;
                        let mut m2 = true;
                        for k in 0..sl2 {
                            if self.hist[hi2 - sl2 + k] != rr.src2.ids[k] {
                                m2 = false;
                                break;
                            }
                        }
                        if m2 {
                            hi2 -= sl2;
                        } else {
                            hi2_valid = false;
                        }
                    } else {
                        hi2_valid = false;
                    }
                }
                rules[matched_r as usize].confirmed = true;
                rm_hits += 1;
                continue;
            }
            if conflict || n_sem >= 4 || n_rm >= 48 {
                break;
            }
            let mut picked: Option<(usize, usize)> = None;
            for &(sl, dl) in MULTI_PAIRS {
                if hi1 > sl && qi > q_lo + dl && self.hist[hi1 - sl - 1] == at_v(qi - dl - 1) {
                    if (sl == 1 && dl == 1)
                        || (hi1 > sl + 1
                            && qi > q_lo + dl + 1
                            && self.hist[hi1 - sl - 2] == at_v(qi - dl - 2))
                    {
                        picked = Some((sl, dl));
                        break;
                    }
                }
            }
            let Some((sl, dl)) = picked else {
                break;
            };
            let src1 = TokSeq::from_slice(&self.hist[hi1 - sl..hi1]);
            let mut darr = [-1i32; 4];
            for k in 0..dl {
                darr[k] = at_v(qi - dl + k);
            }
            let dst = TokSeq { ids: darr, len: dl as u8 };
            if let Some(ref dc) = self.digit_codec {
                let s1_all_dig = (0..sl).all(|k| dc.is_digit_tok(src1.ids[k]));
                let d_all_dig = (0..dl).all(|k| dc.is_digit_tok(dst.ids[k]));
                if s1_all_dig || d_all_dig {
                    break;
                }
            }
            let mut src2 = TokSeq::EMPTY;
            if hi2_valid && hi1 > sl {
                let left_lit = self.hist[hi1 - sl - 1];
                let mut found_sl2: Option<usize> = None;
                for sl2 in 1..=4usize {
                    if hi2 > sl2 && self.hist[hi2 - sl2 - 1] == left_lit {
                        found_sl2 = Some(sl2);
                        break;
                    }
                }
                if let Some(sl2) = found_sl2 {
                    let cand2 = TokSeq::from_slice(&self.hist[hi2 - sl2..hi2]);
                    if cand2 != src1 {
                        src2 = cand2;
                    }
                    hi2 -= sl2;
                } else {
                    hi2_valid = false;
                }
            }
            let triple_confirmed = src2.len > 0 && src2 != src1 && src1 != dst;
            rules[n_rm] = LockstepBakerRule {
                src1,
                src2,
                dst,
                confirmed: triple_confirmed,
            };
            n_rm += 1;
            n_sem += 1;
            rm_hits += 1;
            self.expand_lockstep_baker_variants(&mut rules, &mut n_rm, src1, src2, dst, triple_confirmed);
            hi1 -= sl;
            qi -= dl;
        }
        if n_rm == 0 || n_lit < 3 {
            return (rules, 0);
        }
        if rm_hits >= n_sem + 1 && n_lit >= 6 {
            for r in 0..n_rm {
                rules[r].confirmed = true;
            }
        }
        (rules, n_rm)
    }

    fn extend_diff_verified_into(
        &self,
        extra: &[i32],
        hist_end: usize,
        occ_anchor: &[usize],
        vtail: usize,
        lim: usize,
        out: &mut [i32],
    ) -> usize {
        if occ_anchor.len() < 2 || lim == 0 || out.is_empty() {
            return 0;
        }
        let max_out = lim.min(out.len());
        let n = self.hist.len();
        let vlen = n + extra.len();
        let mut p = [0usize; 4];
        let mut n_occ = occ_anchor.len().min(4);
        for k in 0..n_occ {
            p[k] = occ_anchor[k] + 1;
        }
        if self.digit_codec.is_some() {
            while n_occ < 4 {
                let pa = p[n_occ - 2];
                let pb = p[n_occ - 1];
                if pa <= pb {
                    break;
                }
                let stride = pa - pb;
                if stride < 4 {
                    break;
                }
                let lo = pb.saturating_sub(stride + 6);
                let hi = pb.saturating_sub(stride.saturating_sub(6));
                let mut best_c: Option<(usize, isize)> = None;
                for cand in lo..=hi {
                    if cand + 3 > pb || pb + 3 > hist_end {
                        continue;
                    }
                    let diff = ((pb - cand) as isize - stride as isize).abs();
                    if diff > 6 {
                        continue;
                    }
                    let m3 = self.hist[cand] == self.hist[pb]
                        && self.hist[cand + 1] == self.hist[pb + 1]
                        && self.hist[cand + 2] == self.hist[pb + 2];
                    let m2_prev = cand > 0
                        && pb > 0
                        && self.hist[cand - 1] == self.hist[pb - 1]
                        && self.hist[cand] == self.hist[pb]
                        && self.hist[cand + 1] == self.hist[pb + 1];
                    if m3 || m2_prev {
                        let better = match best_c {
                            None => true,
                            Some((_, bd)) => diff < bd,
                        };
                        if better {
                            best_c = Some((cand, diff));
                        }
                    }
                }
                if let Some((cand, _)) = best_c {
                    p[n_occ] = cand;
                    n_occ += 1;
                } else {
                    break;
                }
            }
        }
        let mut out_len = 0usize;
        let mut enc_buf = [0i32; 24];
        let mut used_numeric_extrap = false;
        let mut baker_loaded = false;
        let mut baker_rules = [LockstepBakerRule::default(); 48];
        let mut n_baker = 0usize;
        let mut lit_run = 0usize;
        while out_len < max_out {
            let stream_end = if used_numeric_extrap {
                vlen + out_len
            } else {
                hist_end
            };
            if p[0] >= stream_end || p[1] >= stream_end {
                break;
            }
            while n_occ > 2 && p[n_occ - 1] >= stream_end {
                n_occ -= 1;
            }
            let at_s = |idx: usize| -> i32 {
                if idx < n {
                    self.hist[idx]
                } else if idx < vlen {
                    extra[idx - n]
                } else {
                    out[idx - vlen]
                }
            };
            if let Some(ref dc) = self.digit_codec {
                if dc.is_num_start(&at_s, stream_end, p[0]) && dc.is_num_start(&at_s, stream_end, p[1]) {
                    if let (Some(m0), Some(m1)) = (
                        dc.parse_num_span(&at_s, stream_end, p[0]),
                        dc.parse_num_span(&at_s, stream_end, p[1]),
                    ) {
                        let end0 = p[0] + m0.tok_len;
                        let end1 = p[1] + m1.tok_len;
                        if m0.val == m1.val {
                            let same_toks = m0.tok_len == m1.tok_len
                                && (0..m0.tok_len).all(|k| at_s(p[0] + k) == at_s(p[1] + k));
                            if same_toks {
                                let take_k = m0.tok_len;
                                let mut k_emit = 0usize;
                                while k_emit < take_k && out_len < max_out {
                                    let tok_v = if p[0] + k_emit < n {
                                        self.hist[p[0] + k_emit]
                                    } else if p[0] + k_emit < vlen {
                                        extra[p[0] + k_emit - n]
                                    } else {
                                        out[p[0] + k_emit - vlen]
                                    };
                                    out[out_len] = tok_v;
                                    out_len += 1;
                                    k_emit += 1;
                                }
                                let at_s2 = |idx: usize| -> i32 {
                                    if idx < n {
                                        self.hist[idx]
                                    } else if idx < vlen {
                                        extra[idx - n]
                                    } else {
                                        out[idx - vlen]
                                    }
                                };
                                for k in 2..n_occ {
                                    if let Some(mk) = dc.parse_num_span(&at_s2, stream_end, p[k]) {
                                        if mk.val == m0.val {
                                            p[k] += mk.tok_len;
                                        } else {
                                            n_occ = k;
                                            break;
                                        }
                                    } else {
                                        n_occ = k;
                                        break;
                                    }
                                }
                                p[0] += take_k;
                                p[1] += m1.tok_len;
                                lit_run = 0;
                                continue;
                            }
                        } else {
                            if end0 >= stream_end || end1 >= stream_end {
                                break;
                            }
                            let delim0 = at_s(end0);
                            let delim1 = at_s(end1);
                            if delim0 != delim1 || dc.is_digit_tok(delim0) {
                                break;
                            }
                            let mut m2_opt: Option<ParsedNum> = None;
                            let mut m3_opt: Option<ParsedNum> = None;
                            if n_occ >= 3 {
                                if let Some(m2) = dc.parse_num_span(&at_s, stream_end, p[2]) {
                                    let end2 = p[2] + m2.tok_len;
                                    if end2 < stream_end && at_s(end2) == delim0 {
                                        m2_opt = Some(m2);
                                        if n_occ >= 4 {
                                            if let Some(m3) = dc.parse_num_span(&at_s, stream_end, p[3]) {
                                                let end3 = p[3] + m3.tok_len;
                                                if end3 < stream_end && at_s(end3) == delim0 {
                                                    m3_opt = Some(m3);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            let v3_opt = m2_opt.map(|m| m.val);
                            let v4_opt = m3_opt.map(|m| m.val);
                            let Some(v_next) = extrapolate_numeric_sequence(m0.val, m1.val, v3_opt, v4_opt) else {
                                break;
                            };
                            let single_only = m0.all_single_digit && m1.all_single_digit;
                            let pad_w = if m0.leading_zero && m1.leading_zero && m0.digit_width == m1.digit_width {
                                m0.digit_width
                            } else {
                                0
                            };
                            let enc_n = dc.encode_i64_into(v_next, single_only, pad_w, &mut enc_buf);
                            if enc_n == 0 {
                                break;
                            }
                            for k in 0..enc_n {
                                if out_len >= max_out {
                                    break;
                                }
                                out[out_len] = enc_buf[k];
                                out_len += 1;
                            }
                            used_numeric_extrap = true;
                            p[0] += m0.tok_len;
                            p[1] += m1.tok_len;
                            if let Some(m2) = m2_opt {
                                p[2] += m2.tok_len;
                                if let Some(m3) = m3_opt {
                                    p[3] += m3.tok_len;
                                } else if n_occ > 3 {
                                    n_occ = 3;
                                }
                            } else if n_occ > 2 {
                                n_occ = 2;
                            }
                            lit_run = 0;
                            continue;
                        }
                    }
                }
            }
            let t0 = at_s(p[0]);
            let t1 = at_s(p[1]);
            if t0 == t1 {
                let mut keep_occ = n_occ;
                for k in 2..n_occ {
                    if at_s(p[k]) != t0 {
                        keep_occ = k;
                        break;
                    }
                }
                out[out_len] = t0;
                out_len += 1;
                p[0] += 1;
                p[1] += 1;
                for k in 2..keep_occ {
                    p[k] += 1;
                }
                n_occ = keep_occ;
                lit_run += 1;
                continue;
            }
            if t1 >= 0
                && t0 >= 0
                && (t1 as usize) < self.tok_succ.len()
                && (t0 as usize) < self.tok_succ.len()
                && self.tok_succ[t1 as usize] == t0
            {
                let nxt = self.tok_succ[t0 as usize];
                let post_match = if p[0] + 2 < stream_end && p[1] + 2 < stream_end {
                    at_s(p[0] + 1) == at_s(p[1] + 1) && at_s(p[0] + 2) == at_s(p[1] + 2)
                } else if p[0] + 1 < stream_end && p[1] + 1 < stream_end {
                    at_s(p[0] + 1) == at_s(p[1] + 1)
                } else {
                    out_len > 0
                };
                if nxt >= 0 && post_match {
                    let post_tok = if p[0] + 1 < stream_end { Some(at_s(p[0] + 1)) } else { None };
                    let mut keep_occ = n_occ;
                    for k in 2..n_occ {
                        if let Some(pt) = post_tok {
                            if !(p[k] + 1 < stream_end && at_s(p[k] + 1) == pt) {
                                keep_occ = k;
                                break;
                            }
                        } else {
                            keep_occ = k;
                            break;
                        }
                    }
                    out[out_len] = nxt;
                    out_len += 1;
                    p[0] += 1;
                    p[1] += 1;
                    for k in 2..keep_occ {
                        p[k] += 1;
                    }
                    n_occ = keep_occ;
                    lit_run = 0;
                    continue;
                }
            }
            if !baker_loaded {
                baker_loaded = true;
                let (br, nb) = self.extract_lockstep_baker_rules(extra, occ_anchor[0], occ_anchor[1], vtail);
                baker_rules = br;
                n_baker = nb;
            }
            if n_baker > 0 {
                let mut matched_rule: Option<(usize, usize, usize)> = None;
                let max_back = lit_run.min(3).min(out_len);
                for &want_sl in &[4u8, 3u8, 2u8, 1u8] {
                    let sl1 = want_sl as usize;
                    let max_b = max_back.min(sl1.saturating_sub(1));
                    for back in (0..=max_b).rev() {
                        if p[0] < back || p[1] < back {
                            continue;
                        }
                        let bp0 = p[0] - back;
                        let bp1 = p[1] - back;
                        if bp0 + sl1 > stream_end {
                            continue;
                        }
                        for r in 0..n_baker {
                            let rr = baker_rules[r];
                            if rr.src1.len != want_sl {
                                continue;
                            }
                            let mut m1 = true;
                            for k in 0..sl1 {
                                if at_s(bp0 + k) != rr.src1.ids[k] {
                                    m1 = false;
                                    break;
                                }
                            }
                            if !m1 {
                                continue;
                            }
                            if rr.src2.len > 0 {
                                let sl2 = rr.src2.len as usize;
                                if bp1 + sl2 <= stream_end {
                                    let mut m2 = true;
                                    for k in 0..sl2 {
                                        if at_s(bp1 + k) != rr.src2.ids[k] {
                                            m2 = false;
                                            break;
                                        }
                                    }
                                    let boundary_ok = bp0 + sl1 == stream_end
                                        || (bp1 + sl2 < stream_end && at_s(bp0 + sl1) == at_s(bp1 + sl2));
                                    if m2 && boundary_ok {
                                        matched_rule = Some((r, sl2, back));
                                        break;
                                    }
                                }
                            } else if rr.confirmed && bp0 + sl1 < stream_end {
                                let next_lit = at_s(bp0 + sl1);
                                for sl2 in 1..=4usize {
                                    if bp1 + sl2 < stream_end && at_s(bp1 + sl2) == next_lit {
                                        let extra_ok = sl2 == sl1
                                            || bp0 + sl1 + 1 >= stream_end
                                            || (bp1 + sl2 + 1 < stream_end
                                                && at_s(bp0 + sl1 + 1) == at_s(bp1 + sl2 + 1));
                                        if extra_ok {
                                            matched_rule = Some((r, sl2, back));
                                            break;
                                        }
                                    }
                                }
                                if matched_rule.is_some() {
                                    break;
                                }
                            }
                        }
                        if matched_rule.is_some() {
                            break;
                        }
                    }
                    if matched_rule.is_some() {
                        break;
                    }
                }
                if let Some((ri, sl2, back)) = matched_rule {
                    let rr = baker_rules[ri];
                    let sl1 = rr.src1.len as usize;
                    let dl = rr.dst.len as usize;
                    let bp0 = p[0] - back;
                    let bp1 = p[1] - back;
                    let next_lit = if bp0 + sl1 < stream_end { Some(at_s(bp0 + sl1)) } else { None };
                    let mut adv_k = [0usize; 4];
                    let mut keep_occ = n_occ;
                    for k in 2..n_occ {
                        let mut found_sk = None;
                        if p[k] >= back {
                            let bpk = p[k] - back;
                            if let Some(nl) = next_lit {
                                for sk in 1..=4usize {
                                    if bpk + sk < stream_end && at_s(bpk + sk) == nl {
                                        found_sk = Some(sk);
                                        break;
                                    }
                                }
                            }
                        }
                        if let Some(sk) = found_sk {
                            adv_k[k] = sk;
                        } else {
                            keep_occ = k;
                            break;
                        }
                    }
                    out_len -= back;
                    for k in 0..dl {
                        if out_len >= max_out {
                            break;
                        }
                        out[out_len] = rr.dst.ids[k];
                        out_len += 1;
                    }
                    p[0] = bp0 + sl1;
                    p[1] = bp1 + sl2;
                    for k in 2..keep_occ {
                        p[k] = (p[k] - back) + adv_k[k];
                    }
                    n_occ = keep_occ;
                    lit_run = 0;
                    continue;
                }
            }
            break;
        }
        out_len
    }

    pub fn baker_renaming_probe_into(&self, extra: &[i32], max_k: usize, out: &mut [i32]) -> usize {
        let n = self.hist.len();
        let el = extra.len();
        let vlen = n + el;
        let cap = max_k.min(16).min(out.len());
        if n < 12 || vlen < 10 || cap < 2 {
            return 0;
        }
        let at_v = |idx: usize| -> i32 {
            if idx < n { self.hist[idx] } else { extra[idx - n] }
        };
        let stop_p = n.saturating_sub(2);
        let min_baker = if el > 0 { 2usize } else { 3usize };
        let mut best_buf = [0i32; 16];
        for &w in &[8usize, 6usize] {
            if vlen < w + 4 {
                continue;
            }
            let q0 = vlen - w;
            let mut best_len = 0usize;
            let mut anchor_hits = [(0usize, 0usize); 8];
            let mut n_hits = 0usize;
            let mut off = w - 1;
            while off >= 1 {
                let qa = at_v(q0 + off - 1);
                let qb = at_v(q0 + off);
                let kl2 = (((qa as u32) as u64) << 32) | ((qb as u32) as u64);
                n_hits = 0;
                if let Some(el2) = self.index_lit2.get(kl2) {
                    for &pi in &el2.pos {
                        if pi < (off as i32) {
                            continue;
                        }
                        let pu = pi as usize;
                        if pu >= stop_p || pu == 0 {
                            continue;
                        }
                        if self.hist[pu] == qb && self.hist[pu - 1] == qa {
                            anchor_hits[n_hits] = (off, pu);
                            n_hits += 1;
                            if n_hits >= 8 {
                                break;
                            }
                        }
                    }
                }
                if n_hits >= 1 {
                    break;
                }
                off -= 1;
            }
            if n_hits == 0 {
                continue;
            }
            for hi in 0..n_hits {
                let (aoff, p) = anchor_hits[hi];
                if p < aoff {
                    continue;
                }
                let h0 = p - aoff;
                let h_end = h0 + w;
                if h_end >= stop_p || h_end + min_baker > n {
                    continue;
                }
                let mut rules = [BakerRule::default(); 40];
                let mut n_rm = 0usize;
                let mut n_lit = 0usize;
                let mut ok = true;
                for j in 0..w {
                    let ht = self.hist[h0 + j];
                    let qt = at_v(q0 + j);
                    if ht == qt {
                        n_lit += 1;
                    } else {
                        let s_seq = TokSeq::one(ht);
                        let d_seq = TokSeq::one(qt);
                        let mut mapped = false;
                        for r in 0..n_rm {
                            if rules[r].src == s_seq {
                                if rules[r].dst != d_seq {
                                    ok = false;
                                }
                                mapped = true;
                                break;
                            }
                            if rules[r].dst == d_seq {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                        if !mapped {
                            if n_rm >= 40 {
                                ok = false;
                                break;
                            }
                            rules[n_rm] = BakerRule { src: s_seq, dst: d_seq };
                            n_rm += 1;
                            self.expand_baker_variants(&mut rules, &mut n_rm, s_seq, d_seq);
                        }
                    }
                }
                if !ok || n_rm == 0 || n_lit * 3 < w * 2 {
                    continue;
                }
                let lim = cap.min(n - h_end);
                let mut cand = [0i32; 16];
                let mut em = 0usize;
                let mut step = 0usize;
                while step < lim && em < cap {
                    let mut matched_rule: Option<usize> = None;
                    for r in 0..n_rm {
                        let sl = rules[r].src.len as usize;
                        if sl == 0 || h_end + step + sl > n {
                            continue;
                        }
                        let mut m = true;
                        for k in 0..sl {
                            if self.hist[h_end + step + k] != rules[r].src.ids[k] {
                                m = false;
                                break;
                            }
                        }
                        if m {
                            matched_rule = Some(r);
                            break;
                        }
                    }
                    if let Some(ri) = matched_rule {
                        let dl = rules[ri].dst.len as usize;
                        for k in 0..dl {
                            if em >= cap {
                                break;
                            }
                            cand[em] = rules[ri].dst.ids[k];
                            em += 1;
                        }
                        step += rules[ri].src.len as usize;
                    } else {
                        let ht = self.hist[h_end + step];
                        let fk = (ht as u32) as u64 ^ 0x517cc1b727220a95u64;
                        let freq = self.tok_freq.get(fk).copied().unwrap_or(0);
                        if freq >= 2 {
                            cand[em] = ht;
                            em += 1;
                            step += 1;
                        } else {
                            break;
                        }
                    }
                }
                if em > best_len {
                    best_len = em;
                    best_buf[..em].copy_from_slice(&cand[..em]);
                }
            }
            if best_len >= min_baker {
                out[..best_len].copy_from_slice(&best_buf[..best_len]);
                return best_len;
            }
        }
        0
    }

    pub fn probe_into(
        &self,
        extra: &[i32],
        max_k: usize,
        min_match_len: usize,
        in_streak: bool,
        out: &mut [i32],
    ) -> Option<SamProbeMeta> {
        let n = self.hist.len();
        let extra_len = extra.len();
        let vlen = n + extra_len;
        let cap_out = max_k.min(out.len());
        if vlen < 8 || cap_out == 0 {
            return None;
        }
        let at_v = |idx: usize| -> i32 {
            if idx < n { self.hist[idx] } else { extra[idx - n] }
        };
        let vtail = vlen - 1;
        let stop_p = if extra_len == 0 { n.saturating_sub(2) } else { n.saturating_sub(1) };
        let hist_end = if extra_len == 0 { n.saturating_sub(1) } else { n };

        let mut best_pos: i32 = -1;
        let mut prev_pos: i32 = -1;
        let mut best_len: usize = 0;
        let mut exact_multi_hit = false;
        let mut exact_cands_desc = [0usize; 8];
        let mut exact_nc = 0usize;

        let key4 = Self::hash4(
            at_v(vtail - 3),
            at_v(vtail - 2),
            at_v(vtail - 1),
            at_v(vtail),
        );
        if let Some(ent4) = self.index4.get(key4) {
            let mut cand_p = [0i32; 8];
            let mut cand_l = [0usize; 8];
            let mut nc = 0usize;
            for &p_i in &ent4.pos {
                if p_i < 3 || (p_i as usize) >= stop_p {
                    continue;
                }
                let p = p_i as usize;
                if self.hist[p] != at_v(vtail)
                    || self.hist[p - 1] != at_v(vtail - 1)
                    || self.hist[p - 2] != at_v(vtail - 2)
                    || self.hist[p - 3] != at_v(vtail - 3)
                {
                    continue;
                }
                let mut mlen = 4usize;
                while mlen < 64 && p >= mlen && vtail >= mlen && self.hist[p - mlen] == at_v(vtail - mlen) {
                    mlen += 1;
                }
                let mut dup = false;
                for c in 0..nc {
                    if cand_p[c] == p_i {
                        dup = true;
                        break;
                    }
                }
                if !dup && nc < 8 {
                    cand_p[nc] = p_i;
                    cand_l[nc] = mlen;
                    nc += 1;
                }
            }
            let cursor = self.last_match_end.get();
            let near_cur = |p_i: i32| -> bool {
                cursor > 0 && p_i > 0 && (p_i as usize) > cursor && (p_i as usize) <= cursor + 64
            };
            for c in 0..nc {
                let better = if cand_l[c] > best_len {
                    true
                } else if cand_l[c] == best_len {
                    let c_near = near_cur(cand_p[c]);
                    let b_near = best_pos >= 0 && near_cur(best_pos);
                    if c_near != b_near {
                        c_near
                    } else if c_near && b_near {
                        cand_p[c] < best_pos
                    } else {
                        cand_p[c] > best_pos
                    }
                } else {
                    false
                };
                if better {
                    best_len = cand_l[c];
                    best_pos = cand_p[c];
                }
            }
            if nc >= 2 {
                let mut second_best_len = 0usize;
                for c in 0..nc {
                    exact_cands_desc[c] = cand_p[c] as usize;
                    if cand_p[c] == best_pos {
                        continue;
                    }
                    if cand_l[c] > second_best_len {
                        second_best_len = cand_l[c];
                    }
                    if cand_p[c] > prev_pos {
                        prev_pos = cand_p[c];
                    }
                }
                exact_nc = nc;
                exact_cands_desc[..exact_nc].sort_unstable_by(|a, b| b.cmp(a));
                if prev_pos >= 0 && !(best_len >= 16 && second_best_len * 2 < best_len) {
                    exact_multi_hit = true;
                }
            }
        }
        if best_pos < 0 && min_match_len <= 3 {
            let key3 = Self::hash3(at_v(vtail - 2), at_v(vtail - 1), at_v(vtail));
            if let Some(ent3) = self.index3.get(key3) {
                if ent3.hits >= 2 {
                    let mut recent1 = -1i32;
                    for &p_i in &ent3.pos {
                        if p_i < 2 || (p_i as usize) >= stop_p {
                            continue;
                        }
                        let p = p_i as usize;
                        if self.hist[p] != at_v(vtail)
                            || self.hist[p - 1] != at_v(vtail - 1)
                            || self.hist[p - 2] != at_v(vtail - 2)
                        {
                            continue;
                        }
                        if p_i > recent1 {
                            recent1 = p_i;
                        }
                    }
                    if recent1 >= 0 {
                        best_pos = recent1;
                        best_len = 3;
                    }
                }
            }
        }
        let mut short_dv_buf = [0i32; 16];
        let mut short_dv_len = 0usize;
        let mut short_dv_mlen = 0usize;
        let mut weak_pos: Option<(usize, usize, usize)> = None;

        if best_pos >= 0 && best_len >= min_match_len {
            let bp = best_pos as usize;
            if exact_multi_hit && prev_pos >= 0 {
                let pp = prev_pos as usize;
                let (p_rec, p_old) = if bp >= pp { (bp, pp) } else { (pp, bp) };
                let (occs, n_occs) = collect_cadence_occs(&exact_cands_desc[..exact_nc], p_rec, p_old);
                let elen = self.extend_diff_verified_into(extra, hist_end, &occs[..n_occs], vtail, cap_out, out);
                if elen >= 6 {
                    if extra_len <= 1 {
                        self.last_match_end.set(bp + elen);
                    }
                    return Some(SamProbeMeta {
                        len: elen,
                        match_len: best_len.max(6),
                        diff_verified: true,
                    });
                }
                if elen > 0 {
                    let take = elen.min(16);
                    short_dv_buf[..take].copy_from_slice(&out[..take]);
                    short_dv_len = take;
                    short_dv_mlen = best_len.max(6);
                }
            } else {
                let promote = best_len >= 12 || (in_streak && best_len >= 10);
                let safe_cap = if best_len >= 12 {
                    cap_out
                } else if promote {
                    cap_out.min(16)
                } else if best_len <= 4 {
                    cap_out.min(2)
                } else if best_len == 5 {
                    cap_out.min(4)
                } else if best_len <= 7 {
                    cap_out.min(best_len + 2)
                } else {
                    cap_out.min(12)
                };
                let avail = safe_cap.min(hist_end.saturating_sub(bp + 1));
                if avail > 0 {
                    if promote {
                        out[..avail].copy_from_slice(&self.hist[bp + 1..bp + 1 + avail]);
                        if extra_len <= 1 {
                            self.last_match_end.set(bp + avail);
                        }
                        return Some(SamProbeMeta {
                            len: avail,
                            match_len: best_len,
                            diff_verified: true,
                        });
                    }
                    weak_pos = Some((bp, avail, best_len));
                }
            }
        }

        let mut best_gap_len = 0usize;
        let mut best_gap_buf = [0i32; 64];
        let mut gap_scratch = [0i32; 64];
        let tail_tok = at_v(vtail);
        for g in 1..=12usize {
            if vtail < g + 3 {
                break;
            }
            let kg = Self::hash4(
                at_v(vtail - g - 3),
                at_v(vtail - g - 2),
                at_v(vtail - g - 1),
                tail_tok,
            );
            let Some(eg) = self.index_gap.get(kg) else {
                continue;
            };
            if eg.hits < 2 {
                continue;
            }
            let mut cands = [0usize; 16];
            let mut nc = 0usize;
            for &pi in &eg.pos {
                if pi < (g + 3) as i32 || (pi as usize) >= stop_p {
                    continue;
                }
                let pu = pi as usize;
                if self.hist[pu] != tail_tok {
                    continue;
                }
                let mut dup = false;
                for c in 0..nc {
                    if cands[c] == pu {
                        dup = true;
                        break;
                    }
                }
                if !dup && nc < 16 {
                    cands[nc] = pu;
                    nc += 1;
                }
            }
            if nc < 2 {
                continue;
            }
            cands[..nc].sort_unstable_by(|a, b| b.cmp(a));
            let (occs, n_occs) = collect_cadence_occs(&cands[..nc], cands[0], cands[1]);
            let glen = self.extend_diff_verified_into(
                extra,
                hist_end,
                &occs[..n_occs],
                vtail,
                cap_out.min(64),
                &mut gap_scratch,
            );
            if glen > best_gap_len {
                best_gap_len = glen;
                best_gap_buf[..glen].copy_from_slice(&gap_scratch[..glen]);
            }
        }
        if best_gap_len >= 2 && best_gap_len > short_dv_len {
            out[..best_gap_len].copy_from_slice(&best_gap_buf[..best_gap_len]);
            return Some(SamProbeMeta {
                len: best_gap_len,
                match_len: 8,
                diff_verified: true,
            });
        }
        if short_dv_len > 0 {
            out[..short_dv_len].copy_from_slice(&short_dv_buf[..short_dv_len]);
            return Some(SamProbeMeta {
                len: short_dv_len,
                match_len: short_dv_mlen,
                diff_verified: true,
            });
        }
        let baker_len = self.baker_renaming_probe_into(extra, cap_out, out);
        if baker_len >= 2 {
            return Some(SamProbeMeta {
                len: baker_len,
                match_len: 7,
                diff_verified: false,
            });
        }
        if let Some((bp, avail, mlen)) = weak_pos {
            out[..avail].copy_from_slice(&self.hist[bp + 1..bp + 1 + avail]);
            return Some(SamProbeMeta {
                len: avail,
                match_len: mlen,
                diff_verified: false,
            });
        }
        None
    }
}

enum StaticNgramBacking {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl StaticNgramBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

pub struct StaticNgramTable {
    backing: StaticNgramBacking,
    order: usize,
    k_pred: usize,
    count: usize,
    data_offset: usize,
}

impl StaticNgramTable {
    #[inline]
    pub fn hash_ngram(tokens: &[i32]) -> u64 {
        let mut h: u64 = 14695981039346656037u64;
        for &t in tokens {
            h ^= (t as u32) as u64;
            h = h.wrapping_mul(1099511628211u64);
        }
        if h == 0 { 1 } else { h }
    }

    pub fn build_bytes(order: usize, entries: &[(Vec<i32>, Vec<i32>)]) -> Vec<u8> {
        let ord = order.clamp(2, 8);
        let mut recs: Vec<(u64, u8, [i32; STATIC_NGRAM_MAX_K])> = Vec::with_capacity(entries.len());
        for (ctx, pred) in entries {
            if ctx.len() < ord || pred.is_empty() {
                continue;
            }
            let key = Self::hash_ngram(&ctx[ctx.len() - ord..]);
            let mut arr = [0i32; STATIC_NGRAM_MAX_K];
            let l = pred.len().min(STATIC_NGRAM_MAX_K);
            arr[..l].copy_from_slice(&pred[..l]);
            recs.push((key, l as u8, arr));
        }
        recs.sort_unstable_by_key(|r| r.0);
        recs.dedup_by_key(|r| r.0);
        let mut out = Vec::with_capacity(STATIC_NGRAM_HEADER_BYTES + recs.len() * STATIC_NGRAM_REC_BYTES);
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(ord as u32).to_le_bytes());
        out.extend_from_slice(&(STATIC_NGRAM_MAX_K as u32).to_le_bytes());
        out.extend_from_slice(&(recs.len() as u64).to_le_bytes());
        out.extend_from_slice(&(STATIC_NGRAM_HEADER_BYTES as u64).to_le_bytes());
        for (key, len, arr) in recs {
            out.extend_from_slice(&key.to_le_bytes());
            out.push(len);
            out.extend_from_slice(&[0u8; 3]);
            for t in arr {
                out.extend_from_slice(&t.to_le_bytes());
            }
        }
        out
    }

    fn parse_header(bytes: &[u8]) -> Option<(usize, usize, usize, usize)> {
        if bytes.len() < STATIC_NGRAM_HEADER_BYTES {
            return None;
        }
        let magic = &bytes[0..4];
        if magic != b"GGUF" && magic != b"RADN" {
            return None;
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        if ver != 1 {
            return None;
        }
        let order = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
        let k_pred = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let count = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
        let data_offset = u64::from_le_bytes(bytes[24..32].try_into().ok()?) as usize;
        if order < 2 || order > 8 || k_pred == 0 || k_pred > STATIC_NGRAM_MAX_K {
            return None;
        }
        let need = data_offset.checked_add(count.checked_mul(STATIC_NGRAM_REC_BYTES)?)?;
        if bytes.len() < need {
            return None;
        }
        Some((order, k_pred, count, data_offset))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Option<Self> {
        let (order, k_pred, count, data_offset) = Self::parse_header(&bytes)?;
        Some(Self {
            backing: StaticNgramBacking::Owned(bytes),
            order,
            k_pred,
            count,
            data_offset,
        })
    }

    pub fn open(path: &Path) -> Option<Self> {
        let f = File::open(path).ok()?;
        let mmap = unsafe { Mmap::map(&f).ok()? };
        let (order, k_pred, count, data_offset) = Self::parse_header(mmap.as_ref())?;
        Some(Self {
            backing: StaticNgramBacking::Mmap(mmap),
            order,
            k_pred,
            count,
            data_offset,
        })
    }

    pub fn from_env() -> Option<Arc<Self>> {
        if let Ok(p) = std::env::var("RAD_STATIC_NGRAM_PATH") {
            let path = PathBuf::from(p);
            if let Some(tbl) = Self::open(&path) {
                return Some(Arc::new(tbl));
            }
        }
        let dir = Path::new("ngram");
        if dir.is_dir() {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                        if let Some(tbl) = Self::open(&p) {
                            return Some(Arc::new(tbl));
                        }
                    }
                }
            }
        }
        None
    }

    #[inline]
    pub fn order(&self) -> usize {
        self.order
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn lookup_into(&self, history: &[i32], extra: &[i32], max_k: usize, out: &mut [i32]) -> usize {
        let total = history.len() + extra.len();
        if self.count == 0 || total < self.order || max_k == 0 || out.is_empty() {
            return 0;
        }
        let mut ctx = [0i32; 8];
        let start = total - self.order;
        let hn = history.len();
        for i in 0..self.order {
            let idx = start + i;
            ctx[i] = if idx < hn { history[idx] } else { extra[idx - hn] };
        }
        let target = Self::hash_ngram(&ctx[..self.order]);
        let bytes = self.backing.as_bytes();
        let mut lo = 0usize;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = self.data_offset + mid * STATIC_NGRAM_REC_BYTES;
            let k = u64::from_le_bytes([
                bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3],
                bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7],
            ]);
            if k == target {
                let rec_len = (bytes[off + 8] as usize).min(self.k_pred).min(max_k).min(out.len());
                for j in 0..rec_len {
                    let toff = off + 12 + j * 4;
                    out[j] = i32::from_le_bytes([
                        bytes[toff], bytes[toff + 1], bytes[toff + 2], bytes[toff + 3],
                    ]);
                }
                return rec_len;
            } else if k < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridArchProfile {
    Moe { copy_first_short: usize, copy_first_max: usize },
    Dense { copy_first_max: usize },
}

impl HybridArchProfile {
    pub fn moe() -> Self {
        Self::Moe {
            copy_first_short: 7,
            copy_first_max: 15,
        }
    }

    pub fn dense() -> Self {
        Self::Dense { copy_first_max: 31 }
    }

    pub fn from_model_flags(is_moe: bool, is_gdn: bool) -> Self {
        if is_moe || is_gdn {
            Self::moe()
        } else {
            Self::dense()
        }
    }

    #[inline]
    pub fn stage0_cap(&self, strong_streak: bool, avail_ctx: usize) -> usize {
        let base = match *self {
            Self::Moe { copy_first_short, copy_first_max } => {
                if strong_streak { copy_first_max } else { copy_first_short }
            }
            Self::Dense { copy_first_max } => copy_first_max,
        };
        base.min(avail_ctx.saturating_sub(1)).min(HYBRID_MAX_DRAFT)
    }

    #[inline]
    pub fn max_cap(&self) -> usize {
        match *self {
            Self::Moe { copy_first_max, .. } => copy_first_max,
            Self::Dense { copy_first_max } => copy_first_max,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridDraftKind {
    SkeletonSam,
    SuffixIndex,
    StaticNgram,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridDraftMeta {
    pub kind: HybridDraftKind,
    pub len: usize,
    pub match_len: usize,
    pub diff_verified: bool,
}

pub struct HybridDrafter {
    pub sam: SkeletonSam,
    pub suffix: SuffixIndex,
    pub static_ngram: Option<Arc<StaticNgramTable>>,
    pub profile: HybridArchProfile,
    pub copy_mode_active: bool,
    streak_accepted: usize,
    last_kind: Option<HybridDraftKind>,
}

impl Default for HybridDrafter {
    fn default() -> Self {
        Self::new(HybridArchProfile::moe())
    }
}

impl HybridDrafter {
    pub fn new(profile: HybridArchProfile) -> Self {
        Self {
            sam: SkeletonSam::new(),
            suffix: SuffixIndex::new(),
            static_ngram: StaticNgramTable::from_env(),
            profile,
            copy_mode_active: false,
            streak_accepted: 0,
            last_kind: None,
        }
    }

    pub fn with_components(
        profile: HybridArchProfile,
        sam: SkeletonSam,
        static_ngram: Option<Arc<StaticNgramTable>>,
    ) -> Self {
        Self {
            sam,
            suffix: SuffixIndex::new(),
            static_ngram,
            profile,
            copy_mode_active: false,
            streak_accepted: 0,
            last_kind: None,
        }
    }

    pub fn set_profile(&mut self, profile: HybridArchProfile) {
        self.profile = profile;
    }

    pub fn set_static_ngram(&mut self, tbl: Option<Arc<StaticNgramTable>>) {
        self.static_ngram = tbl;
    }

    pub fn reset(&mut self) {
        self.sam.reset();
        self.suffix.reset();
        self.copy_mode_active = false;
        self.streak_accepted = 0;
        self.last_kind = None;
    }

    pub fn index_prompt(&mut self, prompt: &[i32]) {
        self.reset();
        self.sam.feed(prompt);
        self.suffix.index_prompt(prompt);
    }

    pub fn push(&mut self, tok: i32) {
        self.sam.feed_one(tok, true);
        self.suffix.push(tok);
    }

    pub fn extend(&mut self, toks: &[i32]) {
        for &t in toks {
            self.push(t);
        }
    }

    pub fn propose_stage0_into(
        &mut self,
        anchor_tok: i32,
        corpus: Option<&SuffixCorpus>,
        stats: &AdaptiveSuffixStats,
        avail_ctx: usize,
        out: &mut [i32],
    ) -> Option<HybridDraftMeta> {
        let strong = self.copy_mode_active || self.streak_accepted >= 6;
        let cap = self.profile.stage0_cap(strong, avail_ctx).min(out.len());
        if cap < 2 {
            self.last_kind = None;
            return None;
        }
        let sam_extra: &[i32] = if self.sam.hist().last().copied() == Some(anchor_tok) {
            &[]
        } else {
            std::slice::from_ref(&anchor_tok)
        };
        if let Some(meta) = self.sam.probe_into(sam_extra, cap, 4, strong, out) {
            if meta.len >= 2 && (meta.diff_verified || meta.match_len >= 6 || meta.len >= 3) {
                self.last_kind = Some(HybridDraftKind::SkeletonSam);
                return Some(HybridDraftMeta {
                    kind: HybridDraftKind::SkeletonSam,
                    len: meta.len,
                    match_len: meta.match_len,
                    diff_verified: meta.diff_verified,
                });
            }
        }
        if let Some(sd) = self.suffix.propose_adaptive(
            corpus,
            stats,
            cap,
            if self.copy_mode_active { 2 } else { 4 },
            0.20,
            if self.copy_mode_active { 1.5 } else { 2.2 },
        ) {
            let take = sd.tokens.len().min(cap);
            if take >= 2 {
                out[..take].copy_from_slice(&sd.tokens[..take]);
                self.last_kind = Some(HybridDraftKind::SuffixIndex);
                return Some(HybridDraftMeta {
                    kind: HybridDraftKind::SuffixIndex,
                    len: take,
                    match_len: sd.match_len,
                    diff_verified: false,
                });
            }
        }
        if let Some(ref tbl) = self.static_ngram {
            let take = tbl.lookup_into(self.sam.hist(), sam_extra, cap, out);
            if take >= 2 {
                self.last_kind = Some(HybridDraftKind::StaticNgram);
                return Some(HybridDraftMeta {
                    kind: HybridDraftKind::StaticNgram,
                    len: take,
                    match_len: tbl.order(),
                    diff_verified: false,
                });
            }
        }
        self.last_kind = None;
        None
    }

    pub fn propose_stage0_proposal(
        &mut self,
        anchor_tok: i32,
        corpus: Option<&SuffixCorpus>,
        stats: &AdaptiveSuffixStats,
        avail_ctx: usize,
    ) -> Option<(UBTreeProposal, HybridDraftMeta)> {
        let mut buf = [0i32; HYBRID_MAX_DRAFT];
        let meta = self.propose_stage0_into(anchor_tok, corpus, stats, avail_ctx, &mut buf)?;
        let n = 1 + meta.len;
        let mut tokens = Vec::with_capacity(n);
        tokens.push(anchor_tok);
        tokens.extend_from_slice(&buf[..meta.len]);
        let parents: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
        let depths: Vec<i32> = (0..n).map(|i| i as i32).collect();
        let anc: Vec<u64> = (0..n)
            .map(|i| if i >= 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 })
            .collect();
        Some((UBTreeProposal { tokens, parents, depths, anc }, meta))
    }

    pub fn propose_graft_into(
        &self,
        neural_tail: &[i32],
        corpus: Option<&SuffixCorpus>,
        stats: &AdaptiveSuffixStats,
        max_add: usize,
        out: &mut [i32],
    ) -> usize {
        let cap = max_add.min(out.len()).min(self.profile.max_cap());
        if cap < 2 || neural_tail.is_empty() {
            return 0;
        }
        if let Some(meta) = self.sam.probe_into(neural_tail, cap, 4, self.copy_mode_active, out) {
            if meta.len >= 2 {
                return meta.len;
            }
        }
        if let Some(ext) = self.suffix.propose_graft(neural_tail, corpus, stats, cap, 4, 0.25, 2.0) {
            let take = ext.len().min(cap);
            if take >= 2 {
                out[..take].copy_from_slice(&ext[..take]);
                return take;
            }
        }
        if let Some(ref tbl) = self.static_ngram {
            let take = tbl.lookup_into(self.sam.hist(), neural_tail, cap, out);
            if take >= 2 {
                return take;
            }
        }
        0
    }

    pub fn observe_verdict(&mut self, stats: &mut AdaptiveSuffixStats, accepted: usize) {
        if accepted >= 6 {
            self.copy_mode_active = true;
            self.streak_accepted = self.streak_accepted.saturating_add(accepted);
        } else if accepted <= 1 {
            self.streak_accepted = 0;
            if accepted == 0 {
                self.copy_mode_active = false;
            }
        } else {
            self.streak_accepted = accepted;
        }
        if self.last_kind == Some(HybridDraftKind::SuffixIndex) {
            self.suffix.observe_verdict(stats, accepted);
        }
        self.suffix.observe_prompt_verdict(accepted);
        self.last_kind = None;
    }
}

pub const SPEC_BUCKETS: [usize; 6] = [8, 12, 16, 24, 32, 64];

#[derive(Clone, Debug)]
pub struct SpecCostModel {
    pub is_moe: bool,
    pub n_expert: usize,
    pub top_k_expert: usize,
    pub verify_ms_by_bucket: [f32; 6],
    pub verify_obs: [u32; 6],
    pub draft_ms_ema: f32,
    pub draft_obs: u32,
}

impl SpecCostModel {
    pub fn new(is_moe: bool, n_expert: usize, top_k_expert: usize) -> Self {
        let mut model = Self {
            is_moe,
            n_expert: if is_moe { n_expert.max(8) } else { 0 },
            top_k_expert: if is_moe { top_k_expert.clamp(1, n_expert.max(1)) } else { 0 },
            verify_ms_by_bucket: [0.0; 6],
            verify_obs: [0; 6],
            draft_ms_ema: if is_moe { 0.65 } else { 0.55 },
            draft_obs: 0,
        };
        for (i, &m) in SPEC_BUCKETS.iter().enumerate() {
            model.verify_ms_by_bucket[i] = model.analytical_verify_ms(m);
        }
        model
    }

    #[inline]
    pub fn expected_active_experts(&self, m_tokens: usize) -> f32 {
        if !self.is_moe || self.n_expert == 0 {
            return 0.0;
        }
        let e = self.n_expert as f64;
        let k = (self.top_k_expert.min(self.n_expert)) as f64;
        let miss = (1.0 - k / e).powi(m_tokens.max(1) as i32);
        (e * (1.0 - miss)) as f32
    }

    #[inline]
    pub fn analytical_verify_ms(&self, m_tokens: usize) -> f32 {
        let m = m_tokens.max(1) as f32;
        if self.is_moe {
            let e_act = self.expected_active_experts(m_tokens);
            let base_fixed_ms = 8.5f32;
            let per_expert_ms = 0.032f32;
            let per_tok_attn_ms = 0.05f32;
            base_fixed_ms + e_act * per_expert_ms + m * per_tok_attn_ms
        } else {
            let base_dense_ms = 8.5f32;
            let extra = if m <= 32.0 {
                0.015 * (m - 1.0).max(0.0)
            } else {
                0.015 * 31.0 + 0.22 * (m - 32.0)
            };
            base_dense_ms + extra
        }
    }

    #[inline]
    pub fn bucket_index(m_tokens: usize) -> usize {
        for (i, &b) in SPEC_BUCKETS.iter().enumerate() {
            if m_tokens <= b {
                return i;
            }
        }
        SPEC_BUCKETS.len() - 1
    }

    pub fn observe_verify_ms(&mut self, m_tokens: usize, ms: f32) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let bi = Self::bucket_index(m_tokens);
        self.verify_obs[bi] = self.verify_obs[bi].saturating_add(1);
        let alpha = if self.verify_obs[bi] <= 2 { 0.5 } else { 0.2 };
        self.verify_ms_by_bucket[bi] = self.verify_ms_by_bucket[bi] * (1.0 - alpha) + ms * alpha;
    }

    pub fn observe_draft_ms(&mut self, ms: f32) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        self.draft_obs = self.draft_obs.saturating_add(1);
        let alpha = if self.draft_obs <= 2 { 0.5 } else { 0.2 };
        self.draft_ms_ema = self.draft_ms_ema * (1.0 - alpha) + ms * alpha;
    }

    pub fn predict_verify_ms(&self, m_tokens: usize) -> f32 {
        let m = m_tokens.max(1);
        if m <= SPEC_BUCKETS[0] {
            let scale = self.verify_ms_by_bucket[0] / self.analytical_verify_ms(SPEC_BUCKETS[0]).max(1e-3);
            return (self.analytical_verify_ms(m) * scale).max(0.2);
        }
        for i in 0..(SPEC_BUCKETS.len() - 1) {
            let b0 = SPEC_BUCKETS[i];
            let b1 = SPEC_BUCKETS[i + 1];
            if m <= b1 {
                let t0 = self.verify_ms_by_bucket[i];
                let t1 = self.verify_ms_by_bucket[i + 1];
                let a0 = self.analytical_verify_ms(b0);
                let a1 = self.analytical_verify_ms(b1);
                let am = self.analytical_verify_ms(m);
                let frac = if (a1 - a0).abs() > 1e-5 {
                    ((am - a0) / (a1 - a0)).clamp(0.0, 1.0)
                } else {
                    (m - b0) as f32 / (b1 - b0) as f32
                };
                return (t0 + (t1 - t0) * frac).max(0.2);
            }
        }
        let last_i = SPEC_BUCKETS.len() - 1;
        let scale = self.verify_ms_by_bucket[last_i] / self.analytical_verify_ms(SPEC_BUCKETS[last_i]).max(1e-3);
        (self.analytical_verify_ms(m) * scale).max(0.2)
    }

    #[inline]
    pub fn worth(&self, cur_expected_toks: f32, delta_toks: f32, cur_m: usize, next_m: usize, draft_ms: f32) -> bool {
        if delta_toks <= 1e-4 {
            return false;
        }
        let t_cur = draft_ms + self.predict_verify_ms(cur_m);
        let t_next = draft_ms + self.predict_verify_ms(next_m);
        let tps_cur = cur_expected_toks / t_cur.max(1e-4);
        let tps_next = (cur_expected_toks + delta_toks) / t_next.max(1e-4);
        tps_next > tps_cur * 1.005
    }
}

#[derive(Clone, Debug)]
pub struct WorthPlan {
    pub k_vec: Vec<usize>,
    pub total_m: usize,
    pub expected_toks: f32,
}

pub fn plan_worth_hetero_k(
    cost: &SpecCostModel,
    probs: &[f32],
    caps: &[usize],
    copy_hit_lens: &[usize],
    straggler_mult: &[f32],
    init_k: usize,
    hard_b_lim: usize,
) -> WorthPlan {
    let n_u = probs.len();
    if n_u == 0 {
        return WorthPlan { k_vec: Vec::new(), total_m: 0, expected_toks: 0.0 };
    }
    let init_k = init_k.max(1);
    let mut k_vec = Vec::with_capacity(n_u);
    let mut sum_k = 0usize;
    let mut exp_toks = 0.0f32;
    let mut any_neural = false;
    let mut copy_users = 0usize;
    for u in 0..n_u {
        let cu = caps[u].max(1);
        let ch = copy_hit_lens.get(u).copied().unwrap_or(0);
        let ku = if ch >= 2 {
            copy_users += 1;
            ch.min(cu)
        } else {
            let k0 = init_k.min(cu).max(1);
            if k0 >= 2 {
                any_neural = true;
            }
            k0
        };
        k_vec.push(ku);
        sum_k += ku;
        let p = if ch >= 2 { probs[u].max(0.88) } else { probs[u] };
        let mut e_u = 1.0f32;
        let mut pw = p;
        for _ in 1..ku {
            e_u += pw;
            pw *= p;
        }
        exp_toks += e_u;
    }
    let base_k_vec = k_vec.clone();
    let base_sum_k = sum_k;
    let base_exp_toks = exp_toks;
    let base_draft_ms = if any_neural { cost.draft_ms_ema } else { 0.0 };
    let base_tps = base_exp_toks / (base_draft_ms + cost.predict_verify_ms(base_sum_k)).max(1e-4);

    let moe_neural_soft_cap = if cost.is_moe && n_u >= 6 && copy_users == 0 {
        18usize.min(hard_b_lim)
    } else if !cost.is_moe {
        32usize.min(hard_b_lim)
    } else {
        hard_b_lim
    };
    let effective_lim = hard_b_lim.min(moe_neural_soft_cap.max(sum_k));
    while sum_k < effective_lim {
        let mut best_u: Option<usize> = None;
        let mut best_score = -1.0f32;
        let mut best_raw_gain = 0.0f32;
        for u in 0..n_u {
            if k_vec[u] < caps[u] {
                let p = probs[u].clamp(0.05, 0.98);
                let raw_g = p.powi(k_vec[u] as i32);
                let sb = straggler_mult.get(u).copied().unwrap_or(1.0).max(1.0);
                let score = raw_g * sb;
                if score > best_score {
                    best_score = score;
                    best_raw_gain = raw_g;
                    best_u = Some(u);
                }
            }
        }
        let Some(u) = best_u else {
            break;
        };
        let is_copy_u = copy_hit_lens.get(u).copied().unwrap_or(0) >= 2;
        let step_draft_ms = if any_neural || !is_copy_u { cost.draft_ms_ema } else { 0.0 };
        let sb = straggler_mult.get(u).copied().unwrap_or(1.0).max(1.0);
        let eff_gain = best_raw_gain * sb.sqrt();
        if !cost.worth(exp_toks, eff_gain, sum_k, sum_k + 1, step_draft_ms) {
            break;
        }
        k_vec[u] += 1;
        sum_k += 1;
        exp_toks += best_raw_gain;
        if !is_copy_u && k_vec[u] >= 2 {
            any_neural = true;
        }
    }
    let final_draft_ms = if any_neural { cost.draft_ms_ema } else { 0.0 };
    let final_tps = exp_toks / (final_draft_ms + cost.predict_verify_ms(sum_k)).max(1e-4);
    if sum_k > base_sum_k && final_tps <= base_tps * 1.005 {
        return WorthPlan {
            k_vec: base_k_vec,
            total_m: base_sum_k,
            expected_toks: base_exp_toks,
        };
    }
    WorthPlan {
        k_vec,
        total_m: sum_k,
        expected_toks: exp_toks,
    }
}

#[inline]
pub fn splitmix64_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let mant = (z >> 40) as u32;
    (mant as f32) * (1.0f32 / 16_777_216.0f32)
}

pub fn logits_to_filtered_probs(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    if temperature <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let mut probs = vec![0.0f32; n];
        probs[best_i] = 1.0;
        return probs;
    }
    let inv_t = 1.0 / temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, ((l - max_l) * inv_t).exp()))
        .collect();
    let sum_all: f32 = pairs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-30);
    for (_, p) in &mut pairs {
        *p /= sum_all;
    }
    let need_sort = (top_k > 0 && top_k < n) || top_p < 1.0 - 1e-6 || min_p > 0.0;
    if need_sort {
        pairs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if top_k > 0 && top_k < pairs.len() {
            pairs.truncate(top_k);
        }
        if min_p > 0.0 && !pairs.is_empty() {
            let cut = pairs[0].1 * min_p;
            let keep = pairs.iter().take_while(|&&(_, p)| p >= cut).count().max(1);
            pairs.truncate(keep);
        }
        if top_p < 1.0 - 1e-6 && !pairs.is_empty() {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &pairs {
                cum += p;
                keep += 1;
                if cum >= top_p {
                    break;
                }
            }
            pairs.truncate(keep.max(1));
        }
    }
    let norm: f32 = pairs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-30);
    let mut probs = vec![0.0f32; n];
    for (idx, p) in pairs {
        probs[idx] = p / norm;
    }
    probs
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectOutcome {
    Accept(i32),
    RejectResample(i32),
}

pub fn speculative_reject_step(
    draft_tok: i32,
    p_target: &[f32],
    p_draft: &[f32],
    rng_seed: &mut u64,
) -> RejectOutcome {
    let v = p_target.len().min(p_draft.len());
    if v == 0 || draft_tok < 0 || (draft_tok as usize) >= v {
        return RejectOutcome::RejectResample(sample_categorical(p_target, rng_seed));
    }
    let dt = draft_tok as usize;
    let pt = p_target[dt].max(0.0);
    let pd = p_draft[dt].max(0.0);
    let accept_prob = if pd <= 0.0 {
        if pt > 0.0 { 1.0 } else { 0.0 }
    } else {
        (pt / pd).min(1.0)
    };
    let u = splitmix64_f32(rng_seed);
    if u < accept_prob {
        return RejectOutcome::Accept(draft_tok);
    }
    let mut res_sum = 0.0f64;
    for i in 0..v {
        let diff = (p_target[i] - p_draft[i]).max(0.0) as f64;
        res_sum += diff;
    }
    if res_sum <= 1e-12 {
        return RejectOutcome::RejectResample(sample_categorical(p_target, rng_seed));
    }
    let r = (splitmix64_f32(rng_seed) as f64) * res_sum;
    let mut acc = 0.0f64;
    let mut chosen = 0usize;
    for i in 0..v {
        let diff = (p_target[i] - p_draft[i]).max(0.0) as f64;
        if diff > 0.0 {
            acc += diff;
            chosen = i;
            if acc >= r {
                return RejectOutcome::RejectResample(i as i32);
            }
        }
    }
    RejectOutcome::RejectResample(chosen as i32)
}

pub fn speculative_reject_tree_step(
    candidates: &[(i32, &[f32])],
    p_target: &[f32],
    rng_seed: &mut u64,
) -> RejectOutcome {
    let v = p_target.len();
    if v == 0 {
        return RejectOutcome::RejectResample(0);
    }
    let mut p_rem: Vec<f64> = p_target.iter().map(|&x| x.max(0.0) as f64).collect();
    let mut rem_sum: f64 = p_rem.iter().sum();
    if rem_sum <= 1e-12 {
        return RejectOutcome::RejectResample(0);
    }
    for x in &mut p_rem {
        *x /= rem_sum;
    }
    for &(cand_tok, q_dist) in candidates {
        if cand_tok < 0 || (cand_tok as usize) >= v || q_dist.len() < v {
            continue;
        }
        let ci = cand_tok as usize;
        let pt = p_rem[ci].max(0.0);
        let q_c = (q_dist[ci].max(0.0)) as f64;
        let alpha = if q_c <= 0.0 {
            if pt > 0.0 { 1.0 } else { 0.0 }
        } else {
            (pt / q_c).min(1.0)
        };
        let u = splitmix64_f32(rng_seed) as f64;
        if u < alpha {
            return RejectOutcome::Accept(cand_tok);
        }
        rem_sum = 0.0;
        for i in 0..v {
            let diff = (p_rem[i] - (q_dist[i].max(0.0) as f64)).max(0.0);
            p_rem[i] = diff;
            rem_sum += diff;
        }
        if rem_sum <= 1e-12 {
            return RejectOutcome::RejectResample(sample_categorical(p_target, rng_seed));
        }
        for x in &mut p_rem {
            *x /= rem_sum;
        }
    }
    let r = splitmix64_f32(rng_seed) as f64;
    let mut acc = 0.0f64;
    let mut chosen = 0usize;
    for (i, &val) in p_rem.iter().enumerate() {
        if val > 0.0 {
            acc += val;
            chosen = i;
            if acc >= r {
                return RejectOutcome::RejectResample(i as i32);
            }
        }
    }
    RejectOutcome::RejectResample(chosen as i32)
}

pub fn sample_categorical(probs: &[f32], rng_seed: &mut u64) -> i32 {
    if probs.is_empty() {
        return 0;
    }
    let total: f64 = probs.iter().map(|&p| p.max(0.0) as f64).sum();
    if total <= 1e-12 {
        return 0;
    }
    let r = (splitmix64_f32(rng_seed) as f64) * total;
    let mut acc = 0.0f64;
    let mut last_nz = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        let fp = p.max(0.0) as f64;
        if fp > 0.0 {
            acc += fp;
            last_nz = i;
            if acc >= r {
                return i as i32;
            }
        }
    }
    last_nz as i32
}

pub fn speculative_reject_scalar_fallback(
    draft_tok: i32,
    target_sampled_tok: i32,
    p_target_draft_opt: Option<f32>,
    p_draft_opt: Option<f32>,
    rng_seed: &mut u64,
) -> RejectOutcome {
    if draft_tok == target_sampled_tok {
        return RejectOutcome::Accept(draft_tok);
    }
    if let (Some(pt), Some(pd)) = (p_target_draft_opt, p_draft_opt) {
        if pd > 0.0 && pt > 0.0 {
            let alpha = (pt / pd).min(1.0);
            if splitmix64_f32(rng_seed) < alpha {
                return RejectOutcome::Accept(draft_tok);
            }
        }
    }
    RejectOutcome::RejectResample(target_sampled_tok)
}
