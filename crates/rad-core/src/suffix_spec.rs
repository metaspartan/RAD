use std::collections::HashMap;

const HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;
const BUCKET_SLOTS: usize = 8;
const PROMPT_CONTEXT: usize = 3;
const NUM_LEN_BUCKETS: usize = 11;
pub const SUFFIX_MAX_K: usize = 160;
pub const SUFFIX_DEFAULT_MAX_DEPTH: usize = 64;
const STATS_HALF_LIFE: u64 = 1024;

#[inline]
fn len_bucket(l: usize) -> usize {
    if l <= 1 {
        0
    } else if l <= 6 {
        l - 1
    } else if l <= 10 {
        6
    } else if l <= 16 {
        7
    } else if l <= 24 {
        8
    } else if l <= 40 {
        9
    } else {
        10
    }
}

#[inline]
fn hash_bucket(hv: u64, mask: usize) -> usize {
    (((hv >> 29) ^ hv) as usize) & mask
}

#[inline]
fn hash_tail(slice: &[i32], end: usize) -> (u64, u64) {
    let mut hv = 0u64;
    let mut h2 = 0u64;
    for d in 0..4usize {
        let tok = if end > d { slice[end - 1 - d] as i64 as u64 } else { 0u64 };
        hv = (hv ^ tok).wrapping_mul(HASH_MUL);
        if d == 1 {
            h2 = hv;
        }
    }
    (h2, hv)
}

#[derive(Clone, Debug)]
pub struct SuffixDraft {
    pub tokens: Vec<i32>,
    pub match_len: usize,
    pub from_corpus: bool,
    pub bucket: usize,
    pub expected_accepted: f32,
}

#[derive(Clone)]
pub struct AdaptiveSuffixStats {
    counts: [[[u64; 2]; SUFFIX_MAX_K]; 2 * NUM_LEN_BUCKETS],
    steps: u64,
}

impl Default for AdaptiveSuffixStats {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveSuffixStats {
    pub fn new() -> Self {
        Self {
            counts: [[[0u64; 2]; SUFFIX_MAX_K]; 2 * NUM_LEN_BUCKETS],
            steps: 0,
        }
    }

    pub fn reset(&mut self) {
        self.counts = [[[0u64; 2]; SUFFIX_MAX_K]; 2 * NUM_LEN_BUCKETS];
        self.steps = 0;
    }

    pub fn confidence(&self, bucket: usize, pos: usize) -> f32 {
        let b = bucket.min(2 * NUM_LEN_BUCKETS - 1);
        let k = pos.min(SUFFIX_MAX_K - 1);
        let acc = self.counts[b][k][0] as f32;
        let obs = self.counts[b][k][1] as f32;
        let lb = b % NUM_LEN_BUCKETS;
        let (p_acc, p_obs) = if lb >= 9 {
            (1.94f32, 2.0f32)
        } else if lb >= 6 {
            (1.91f32, 2.0f32)
        } else if lb >= 3 {
            (1.86f32, 2.0f32)
        } else {
            (1.65f32, 2.0f32)
        };
        (acc + p_acc) / (obs + p_obs)
    }

    pub fn trim_draft(&self, bucket: usize, raw_len: usize, min_surv: f32) -> (usize, f32) {
        let cap = raw_len.min(SUFFIX_MAX_K);
        if cap == 0 {
            return (0, 0.0);
        }
        let mut surv = 1.0f32;
        let mut expected = 0.0f32;
        let mut kept = 0usize;
        for k in 0..cap {
            let p = self.confidence(bucket, k);
            surv *= p;
            if surv < min_surv {
                break;
            }
            expected += surv;
            kept = k + 1;
        }
        (kept, expected)
    }

    pub fn observe(&mut self, bucket: usize, draft_len: usize, num_accepted: usize) {
        let b = bucket.min(2 * NUM_LEN_BUCKETS - 1);
        let lim = draft_len.min(SUFFIX_MAX_K);
        for k in 0..lim {
            if k <= num_accepted {
                self.counts[b][k][1] = self.counts[b][k][1].saturating_add(1);
                if k < num_accepted {
                    self.counts[b][k][0] = self.counts[b][k][0].saturating_add(1);
                }
            }
        }
        self.steps = self.steps.saturating_add(1);
        if self.steps % STATS_HALF_LIFE == 0 {
            for bb in 0..(2 * NUM_LEN_BUCKETS) {
                for kk in 0..SUFFIX_MAX_K {
                    self.counts[bb][kk][0] >>= 1;
                    self.counts[bb][kk][1] >>= 1;
                }
            }
        }
    }
}

pub struct SuffixCorpus {
    corpus: Vec<i32>,
    table4: Vec<[i64; BUCKET_SLOTS]>,
    table2: Vec<[i64; BUCKET_SLOTS]>,
    bucket_mask: usize,
    head: usize,
    doc_seq: u64,
    max_depth: usize,
}

impl SuffixCorpus {
    pub fn new(corpus_tokens: usize, max_depth: usize) -> Self {
        let cap = corpus_tokens.max(1024);
        let num_buckets = (cap / 4).max(16).next_power_of_two();
        Self {
            corpus: vec![-1i32; cap],
            table4: vec![[-1i64; BUCKET_SLOTS]; num_buckets],
            table2: vec![[-1i64; BUCKET_SLOTS]; num_buckets],
            bucket_mask: num_buckets - 1,
            head: 0,
            doc_seq: 0,
            max_depth: max_depth.clamp(2, 160),
        }
    }

    pub fn from_env() -> Option<Self> {
        let cap = std::env::var("RAD_SUFFIX_CORPUS_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(262_144);
        if cap == 0 {
            return None;
        }
        let max_depth = std::env::var("RAD_SUFFIX_MAX_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(SUFFIX_DEFAULT_MAX_DEPTH);
        Some(Self::new(cap, max_depth))
    }

    pub fn reset(&mut self) {
        self.corpus.fill(-1);
        for slot in &mut self.table4 {
            *slot = [-1; BUCKET_SLOTS];
        }
        for slot in &mut self.table2 {
            *slot = [-1; BUCKET_SLOTS];
        }
        self.head = 0;
        self.doc_seq = 0;
    }

    pub fn ingest_document(&mut self, prompt: &[i32], response: &[i32]) {
        if response.is_empty() {
            return;
        }
        let p_ctx = prompt.len().min(PROMPT_CONTEXT);
        let p_slice = &prompt[prompt.len() - p_ctx..];
        let cap = self.corpus.len();
        let total = p_slice.len() + response.len();
        let keep = total.min(cap - 1);
        if keep < 3 {
            return;
        }
        if self.doc_seq + 1 >= (1u64 << 31) {
            for slot in &mut self.table4 {
                *slot = [-1; BUCKET_SLOTS];
            }
            for slot in &mut self.table2 {
                *slot = [-1; BUCKET_SLOTS];
            }
            self.doc_seq = 0;
        }
        let mut doc = Vec::with_capacity(keep);
        let skip = total - keep;
        if skip < p_slice.len() {
            doc.extend_from_slice(&p_slice[skip..]);
            doc.extend_from_slice(response);
        } else {
            let r_skip = skip - p_slice.len();
            doc.extend_from_slice(&response[r_skip..]);
        }
        let n = doc.len();
        if self.head + n + 1 > cap {
            self.head = 0;
        }
        let base = self.head;
        self.corpus[base..base + n].copy_from_slice(&doc);
        self.corpus[base + n] = -1;
        self.head = base + n + 1;
        let dseq = self.doc_seq;
        self.doc_seq += 1;
        let slot = (dseq as usize) % BUCKET_SLOTS;
        for j in 2..n {
            let (h2, h4) = hash_tail(&doc, j);
            let pos = (base + j) as u64;
            let val = ((dseq << 32) | (pos & 0xFFFF_FFFF)) as i64;
            let b2 = hash_bucket(h2, self.bucket_mask);
            if val > self.table2[b2][slot] {
                self.table2[b2][slot] = val;
            }
            if j >= 4 {
                let b4 = hash_bucket(h4, self.bucket_mask);
                if val > self.table4[b4][slot] {
                    self.table4[b4][slot] = val;
                }
            }
        }
    }

    pub fn propose(&self, history: &[i32], max_k: usize) -> Option<(usize, Vec<i32>)> {
        let seq_len = history.len();
        let k_lim = max_k.min(SUFFIX_MAX_K);
        if seq_len < 2 || k_lim == 0 || self.doc_seq == 0 {
            return None;
        }
        let (h2, h4) = hash_tail(history, seq_len);
        let b2 = hash_bucket(h2, self.bucket_mask);
        let b4 = hash_bucket(h4, self.bucket_mask);
        let cap = self.corpus.len();
        let mut cands: Vec<(i64, usize, usize)> = Vec::with_capacity(2 * BUCKET_SLOTS);
        for s in 0..BUCKET_SLOTS {
            if seq_len >= 4 {
                let v = self.table4[b4][s];
                if v >= 0 {
                    cands.push((v, (v as u64 & 0xFFFF_FFFF) as usize, 4));
                }
            }
            let v2 = self.table2[b2][s];
            if v2 >= 0 {
                cands.push((v2, (v2 as u64 & 0xFFFF_FFFF) as usize, 2));
            }
        }
        if cands.is_empty() {
            return None;
        }
        let mut valid: Vec<(i64, usize, usize, Vec<i32>)> = Vec::with_capacity(cands.len());
        let mut seen_pos: Vec<usize> = Vec::with_capacity(cands.len());
        for (val, cpos, key_len) in cands {
            if cpos >= cap || self.corpus[cpos] < 0 || seen_pos.contains(&cpos) {
                continue;
            }
            let max_d = self.max_depth.min(seq_len).min(cpos);
            let mut mlen = 0usize;
            while mlen < max_d {
                let st = self.corpus[cpos - 1 - mlen];
                if st < 0 || st != history[seq_len - 1 - mlen] {
                    break;
                }
                mlen += 1;
            }
            if mlen < key_len {
                continue;
            }
            seen_pos.push(cpos);
            let mut cont = Vec::with_capacity(k_lim);
            for d in 0..k_lim {
                if cpos + d >= cap {
                    break;
                }
                let tok = self.corpus[cpos + d];
                if tok < 0 {
                    break;
                }
                cont.push(tok);
            }
            if !cont.is_empty() {
                valid.push((val, cpos, mlen, cont));
            }
        }
        if valid.is_empty() {
            return None;
        }
        let mut distinct_lens: Vec<usize> = valid.iter().map(|x| x.2).collect();
        distinct_lens.sort_unstable();
        distinct_lens.dedup();
        let mut best_num: i64 = -1;
        let mut best_den: i64 = 1;
        let mut best_len: usize = 0;
        let mut best_chain: Vec<i32> = Vec::new();
        for l in distinct_lens {
            let mut alive: Vec<usize> = valid
                .iter()
                .enumerate()
                .filter(|(_, x)| x.2 >= l)
                .map(|(i, _)| i)
                .collect();
            let den = alive.len().max(1) as i64;
            let mut num: i64 = 0;
            let mut chain: Vec<i32> = Vec::with_capacity(k_lim);
            for d in 0..k_lim {
                let mut best_tok = -1i32;
                let mut best_cnt = 0usize;
                let mut best_val = -1i64;
                for &ai in &alive {
                    if d >= valid[ai].3.len() {
                        continue;
                    }
                    let tok = valid[ai].3[d];
                    let mut cnt = 0usize;
                    let mut newest = -1i64;
                    for &aj in &alive {
                        if d < valid[aj].3.len() && valid[aj].3[d] == tok {
                            cnt += 1;
                            if valid[aj].0 > newest {
                                newest = valid[aj].0;
                            }
                        }
                    }
                    if cnt > best_cnt || (cnt == best_cnt && newest > best_val) {
                        best_cnt = cnt;
                        best_val = newest;
                        best_tok = tok;
                    }
                }
                if best_cnt == 0 {
                    break;
                }
                num += best_cnt as i64;
                chain.push(best_tok);
                alive.retain(|&ai| d < valid[ai].3.len() && valid[ai].3[d] == best_tok);
                if alive.is_empty() {
                    break;
                }
            }
            let lhs = num * best_den;
            let rhs = best_num * den;
            if lhs > rhs || (lhs == rhs && l > best_len) {
                best_num = num;
                best_den = den;
                best_len = l;
                best_chain = chain;
            }
        }
        if best_chain.is_empty() || best_len == 0 {
            None
        } else {
            Some((best_len, best_chain))
        }
    }
}

pub struct SuffixIndex {
    tokens: Vec<i32>,
    prompt_len: usize,
    max_depth: usize,
    map4: HashMap<u64, Vec<usize>>,
    map2: HashMap<u64, Vec<usize>>,
    last_draft_bucket: Option<usize>,
    last_draft_len: usize,
    last_prompt_cursor: usize,
    pending_prompt_pos: Option<usize>,
    short_misses: usize,
    short_quiet: usize,
    realign_start: Option<usize>,
    realign_delta: usize,
    realign_carry: usize,
}

impl Default for SuffixIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixIndex {
    pub fn new() -> Self {
        let max_depth = std::env::var("RAD_SUFFIX_MAX_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(SUFFIX_DEFAULT_MAX_DEPTH)
            .clamp(4, 128);
        Self {
            tokens: Vec::new(),
            prompt_len: 0,
            max_depth,
            map4: HashMap::new(),
            map2: HashMap::new(),
            last_draft_bucket: None,
            last_draft_len: 0,
            last_prompt_cursor: 0,
            pending_prompt_pos: None,
            short_misses: 0,
            short_quiet: 0,
            realign_start: None,
            realign_delta: 0,
            realign_carry: 0,
        }
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.prompt_len = 0;
        self.map4.clear();
        self.map2.clear();
        self.last_draft_bucket = None;
        self.last_draft_len = 0;
        self.last_prompt_cursor = 0;
        self.pending_prompt_pos = None;
        self.short_misses = 0;
        self.short_quiet = 0;
        self.realign_start = None;
        self.realign_delta = 0;
        self.realign_carry = 0;
    }

    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }

    pub fn prompt_slice(&self) -> &[i32] {
        let n = self.prompt_len.min(self.tokens.len());
        &self.tokens[..n]
    }

    pub fn response_slice(&self) -> &[i32] {
        let n = self.prompt_len.min(self.tokens.len());
        &self.tokens[n..]
    }

    #[inline]
    fn insert_pos(map: &mut HashMap<u64, Vec<usize>>, key: u64, pos: usize) {
        let entry = map.entry(key).or_insert_with(|| Vec::with_capacity(4));
        if entry.len() >= 16 {
            entry.remove(0);
        }
        entry.push(pos);
    }

    fn index_position(&mut self, pos: usize) {
        if pos < 2 || pos >= self.tokens.len() {
            return;
        }
        let (h2, h4) = hash_tail(&self.tokens, pos);
        Self::insert_pos(&mut self.map2, h2, pos);
        if pos >= 4 {
            Self::insert_pos(&mut self.map4, h4, pos);
        }
    }

    pub fn index_prompt(&mut self, prompt: &[i32]) {
        self.reset();
        self.tokens.extend_from_slice(prompt);
        self.prompt_len = prompt.len();
        let cap_hint = prompt.len().min(65536);
        self.map4.reserve(cap_hint);
        self.map2.reserve(cap_hint);
        for pos in 2..prompt.len() {
            self.index_position(pos);
        }
    }

    pub fn push(&mut self, tok: i32) {
        self.tokens.push(tok);
        let n = self.tokens.len();
        if n >= 3 {
            let idx_pos = n - 2;
            if idx_pos >= 2 {
                self.index_position(idx_pos);
            }
        }
    }

    pub fn extend(&mut self, toks: &[i32]) {
        for &t in toks {
            self.push(t);
        }
    }

    pub(crate) fn prompt_len(&self) -> usize {
        self.prompt_len
    }

    #[inline]
    fn is_better_prompt_pos(pos: usize, best_pos: usize, cursor: usize) -> bool {
        let p_fwd = pos >= cursor;
        let b_fwd = best_pos >= cursor;
        if p_fwd != b_fwd {
            p_fwd
        } else {
            pos < best_pos
        }
    }

    pub(crate) fn observe_prompt_verdict(&mut self, num_accepted: usize) {
        if let Some(p) = self.pending_prompt_pos.take() {
            if num_accepted >= 2 {
                self.last_prompt_cursor = (p + num_accepted).min(self.prompt_len);
            }
        }
    }

    pub(crate) fn match_local_prompt(&mut self, max_len: usize, allow_m2: bool, max_m2_hits: usize) -> Option<(usize, bool, Vec<i32>)> {
        let n = self.tokens.len();
        if n < 3 || self.prompt_len < 4 || max_len == 0 {
            return None;
        }
        let cursor = self.last_prompt_cursor;
        let (h2, h4) = hash_tail(&self.tokens, n);
        let mut best_len = 0usize;
        let mut best_pos = 0usize;
        let eval_pos = |pos: usize, best_len: &mut usize, best_pos: &mut usize| {
            if pos == 0 || pos >= self.prompt_len {
                return;
            }
            let max_d = self.max_depth.min(pos).min(n - 1);
            let mut mlen = 0usize;
            while mlen < max_d && self.tokens[pos - 1 - mlen] == self.tokens[n - 1 - mlen] {
                mlen += 1;
            }
            if mlen > *best_len || (mlen == *best_len && mlen > 0 && Self::is_better_prompt_pos(pos, *best_pos, cursor)) {
                *best_len = mlen;
                *best_pos = pos;
            }
        };
        if n >= 4 {
            if let Some(positions) = self.map4.get(&h4) {
                for &p in positions.iter().rev() {
                    if p < self.prompt_len {
                        eval_pos(p, &mut best_len, &mut best_pos);
                    }
                }
            }
        }
        if best_len < 4 {
            if let Some(positions) = self.map2.get(&h2) {
                let p_hits = positions.iter().filter(|&&p| p < self.prompt_len).count();
                for &p in positions.iter().rev() {
                    if p < self.prompt_len {
                        eval_pos(p, &mut best_len, &mut best_pos);
                    }
                }
                if best_len == 2 && (!allow_m2 || p_hits > max_m2_hits) {
                    return None;
                }
            }
        }
        let min_need = if allow_m2 { 2 } else { 3 };
        if best_len < min_need {
            return None;
        }
        let avail = (self.prompt_len - best_pos).min(max_len);
        if avail == 0 {
            return None;
        }
        let is_forward = best_pos >= cursor;
        self.pending_prompt_pos = Some(best_pos);
        Some((best_len, is_forward, self.tokens[best_pos..best_pos + avail].to_vec()))
    }

    pub(crate) fn match_after_tail_prompt(&self, extra_tail: &[i32], max_len: usize, allow_m2: bool, max_m2_hits: usize) -> Option<(usize, Vec<i32>)> {
        let n = self.tokens.len();
        let ext_n = extra_tail.len();
        let tot = n + ext_n;
        if n < 3 || self.prompt_len < 4 || tot < 4 || max_len == 0 {
            return None;
        }
        let cursor = self.last_prompt_cursor;
        let get_tok = |idx: usize| -> i32 {
            if idx < n { self.tokens[idx] } else { extra_tail[idx - n] }
        };
        let mut hv = 0u64;
        let mut h2 = 0u64;
        for d in 0..4usize {
            let tok = if tot > d { get_tok(tot - 1 - d) as i64 as u64 } else { 0u64 };
            hv = (hv ^ tok).wrapping_mul(HASH_MUL);
            if d == 1 {
                h2 = hv;
            }
        }
        let mut best_len = 0usize;
        let mut best_pos = 0usize;
        let eval_pos = |pos: usize, best_len: &mut usize, best_pos: &mut usize| {
            if pos == 0 || pos >= self.prompt_len {
                return;
            }
            let max_d = self.max_depth.min(pos).min(tot - 1);
            let mut mlen = 0usize;
            while mlen < max_d && self.tokens[pos - 1 - mlen] == get_tok(tot - 1 - mlen) {
                mlen += 1;
            }
            if mlen > *best_len || (mlen == *best_len && mlen > 0 && Self::is_better_prompt_pos(pos, *best_pos, cursor)) {
                *best_len = mlen;
                *best_pos = pos;
            }
        };
        if let Some(positions) = self.map4.get(&hv) {
            for &p in positions.iter().rev() {
                if p < self.prompt_len {
                    eval_pos(p, &mut best_len, &mut best_pos);
                }
            }
        }
        if best_len < 4 {
            if let Some(positions) = self.map2.get(&h2) {
                let p_hits = positions.iter().filter(|&&p| p < self.prompt_len).count();
                for &p in positions.iter().rev() {
                    if p < self.prompt_len {
                        eval_pos(p, &mut best_len, &mut best_pos);
                    }
                }
                if best_len == 2 && (!allow_m2 || p_hits > max_m2_hits) {
                    return None;
                }
            }
        }
        let min_need = if allow_m2 { 2 } else { 3 };
        if best_len < min_need {
            return None;
        }
        let avail = (self.prompt_len - best_pos).min(max_len);
        if avail == 0 {
            return None;
        }
        Some((best_len, self.tokens[best_pos..best_pos + avail].to_vec()))
    }

    pub(crate) fn match_local(&self, max_len: usize) -> Option<(usize, Vec<i32>)> {
        let n = self.tokens.len();
        if n < 3 || max_len == 0 {
            return None;
        }
        let (h2, h4) = hash_tail(&self.tokens, n);
        let mut best_len = 0usize;
        let mut best_pos = 0usize;
        let eval_pos = |pos: usize, best_len: &mut usize, best_pos: &mut usize| {
            if pos == 0 || pos >= n {
                return;
            }
            let end_limit = if pos < self.prompt_len { self.prompt_len } else { n };
            if pos >= end_limit {
                return;
            }
            let max_d = self.max_depth.min(pos).min(n - 1);
            let mut mlen = 0usize;
            while mlen < max_d && self.tokens[pos - 1 - mlen] == self.tokens[n - 1 - mlen] {
                mlen += 1;
            }
            if mlen > *best_len || (mlen == *best_len && mlen > 0 && pos > *best_pos) {
                *best_len = mlen;
                *best_pos = pos;
            }
        };
        if n >= 4 {
            if let Some(positions) = self.map4.get(&h4) {
                for &p in positions.iter().rev() {
                    eval_pos(p, &mut best_len, &mut best_pos);
                }
            }
        }
        if best_len < 4 {
            if let Some(positions) = self.map2.get(&h2) {
                for &p in positions.iter().rev() {
                    eval_pos(p, &mut best_len, &mut best_pos);
                }
            }
        }
        if best_len < 2 {
            if let Some((rlen, rtoks)) = self.match_carried_resume(max_len) {
                return Some((rlen, rtoks));
            }
            return None;
        }
        let eff_len = self.carried_match_len(best_len, best_pos, n);
        let end_limit = if best_pos < self.prompt_len { self.prompt_len } else { n };
        let avail = (end_limit - best_pos).min(max_len);
        if avail == 0 {
            return None;
        }
        Some((eff_len, self.tokens[best_pos..best_pos + avail].to_vec()))
    }

    fn carried_match_len(&self, raw_len: usize, pos: usize, n: usize) -> usize {
        if let Some(rstart) = self.realign_start {
            if self.realign_delta > 0 && n >= pos && (n - pos) == self.realign_delta && n >= rstart {
                let run = n - rstart;
                if raw_len >= run && run >= 1 {
                    return (raw_len + self.realign_carry).min(self.max_depth);
                }
            }
        }
        raw_len
    }

    fn match_carried_resume(&self, max_len: usize) -> Option<(usize, Vec<i32>)> {
        let rstart = self.realign_start?;
        let n = self.tokens.len();
        let delta = self.realign_delta;
        if delta == 0 || n <= rstart || rstart < delta || n < delta {
            return None;
        }
        for p in rstart..n {
            if self.tokens[p] != self.tokens[p - delta] {
                return None;
            }
        }
        let pos = n - delta;
        let end_limit = if pos < self.prompt_len { self.prompt_len } else { n };
        let avail = end_limit.saturating_sub(pos).min(max_len);
        if avail < 2 {
            return None;
        }
        let eff_len = (self.realign_carry + (n - rstart)).min(self.max_depth);
        Some((eff_len, self.tokens[pos..pos + avail].to_vec()))
    }

    pub fn has_long_copy_streak(&self, min_match: usize) -> bool {
        if let Some((mlen, toks)) = self.match_local(4) {
            mlen >= min_match && toks.len() >= 2
        } else {
            false
        }
    }

    pub fn match_local_with_len(&self, max_len: usize) -> Option<(usize, Vec<i32>)> {
        self.match_local(max_len)
    }

    pub fn match_local_into(&self, max_len: usize, out: &mut [i32]) -> Option<(usize, usize)> {
        let cap = max_len.min(out.len());
        let n = self.tokens.len();
        if n < 3 || cap == 0 {
            return None;
        }
        let (h2, h4) = hash_tail(&self.tokens, n);
        let mut best_len = 0usize;
        let mut best_pos = 0usize;
        let eval_pos = |pos: usize, best_len: &mut usize, best_pos: &mut usize| {
            if pos == 0 || pos >= n {
                return;
            }
            let end_limit = if pos < self.prompt_len { self.prompt_len } else { n };
            if pos >= end_limit {
                return;
            }
            let max_d = self.max_depth.min(pos).min(n - 1);
            let mut mlen = 0usize;
            while mlen < max_d && self.tokens[pos - 1 - mlen] == self.tokens[n - 1 - mlen] {
                mlen += 1;
            }
            if mlen > *best_len || (mlen == *best_len && mlen > 0 && pos > *best_pos) {
                *best_len = mlen;
                *best_pos = pos;
            }
        };
        if n >= 4 {
            if let Some(positions) = self.map4.get(&h4) {
                for &p in positions.iter().rev() {
                    eval_pos(p, &mut best_len, &mut best_pos);
                }
            }
        }
        if best_len < 4 {
            if let Some(positions) = self.map2.get(&h2) {
                for &p in positions.iter().rev() {
                    eval_pos(p, &mut best_len, &mut best_pos);
                }
            }
        }
        if best_len < 2 {
            return None;
        }
        let eff_len = self.carried_match_len(best_len, best_pos, n);
        let end_limit = if best_pos < self.prompt_len { self.prompt_len } else { n };
        let avail = (end_limit - best_pos).min(cap);
        if avail == 0 {
            return None;
        }
        out[..avail].copy_from_slice(&self.tokens[best_pos..best_pos + avail]);
        Some((eff_len, avail))
    }

    pub fn observe_short_verdict(&mut self, accepted: usize) {
        if accepted == 0 {
            self.short_misses += 1;
            if self.short_misses >= 2 {
                self.short_quiet = 16;
                self.short_misses = 0;
            }
        } else {
            self.short_misses = 0;
        }
    }

    pub fn note_round_without_short_copy(&mut self) {
        if self.short_quiet > 0 {
            self.short_quiet -= 1;
        }
    }

    pub fn propose_short_with_head(&self, head_tok: i32, max_len: usize) -> Option<(usize, Vec<i32>)> {
        if self.short_quiet > 0 || max_len < 2 {
            return None;
        }
        let (mlen, toks) = self.match_local(max_len)?;
        if mlen >= 3 && mlen < 12 && toks.len() >= 2 && toks[0] == head_tok {
            Some((mlen, toks))
        } else {
            None
        }
    }

    pub fn propose_realigned(&mut self, head_tok: i32, max_len: usize) -> Option<Vec<i32>> {
        let n = self.tokens.len();
        const ENTER_MATCH: usize = 12;
        const REALIGN_LOOKBACK: usize = 8;
        const REALIGN_WINDOW: usize = 8;
        if max_len < 2 || n <= ENTER_MATCH + 3 {
            return None;
        }
        let tail = n - 1;
        let mut found: Option<(usize, usize, i32, usize)> = None;
        for since in 0..=REALIGN_LOOKBACK {
            if tail < since + 1 {
                break;
            }
            let prefix_end = tail - since - 1;
            if prefix_end < ENTER_MATCH + 2 {
                break;
            }
            let replaced = self.tokens[tail - since];
            let (_, h4) = hash_tail(&self.tokens, prefix_end + 1);
            let mut best_end: Option<usize> = None;
            let mut best_len = 0usize;
            if let Some(positions) = self.map4.get(&h4) {
                for &p in positions.iter().rev() {
                    if p == 0 || p > prefix_end {
                        continue;
                    }
                    let end = p - 1;
                    if end >= prefix_end {
                        continue;
                    }
                    let cap = self.max_depth.min(end + 1).min(prefix_end + 1);
                    let mut mlen = 0usize;
                    while mlen < cap && self.tokens[end - mlen] == self.tokens[prefix_end - mlen] {
                        mlen += 1;
                    }
                    if mlen >= ENTER_MATCH && end + 1 < n && self.tokens[end + 1] != replaced && mlen > best_len {
                        best_end = Some(end);
                        best_len = mlen;
                    }
                }
            }
            if let Some(bend) = best_end {
                found = Some((since, bend, replaced, best_len));
                break;
            }
        }
        let (since, hit_end, replaced, before_len) = found?;
        let nominal = hit_end + 2 + since;
        let low = nominal.saturating_sub(REALIGN_WINDOW).max(1);
        let high = (nominal + REALIGN_WINDOW).min(tail.saturating_sub(1));
        if low > high {
            return None;
        }
        let mut best_start: Option<usize> = None;
        let mut best_key: (isize, usize, usize) = (0, 0, usize::MAX);
        let mut best_back = 0usize;
        for q in low..=high {
            if self.tokens[q] != head_tok {
                continue;
            }
            let mut back = 0usize;
            while back < since && q >= back + 1 && self.tokens[tail - back] == self.tokens[q - 1 - back] {
                back += 1;
            }
            let fits = q >= since + 1 && self.tokens[q - 1 - since] == replaced;
            let dist = q.abs_diff(nominal);
            let key = (-(back as isize), if fits { 0 } else { 1 }, dist);
            if best_start.is_none() || key < best_key {
                best_start = Some(q);
                best_key = key;
                best_back = back;
            }
        }
        let start = best_start?;
        let end_limit = if start < self.prompt_len { self.prompt_len } else { n };
        let avail = end_limit.saturating_sub(start).min(max_len);
        if avail < 2 {
            return None;
        }
        if n > start {
            let delta = n - start;
            let run_start = n.saturating_sub(best_back);
            if run_start >= delta && before_len >= ENTER_MATCH {
                self.realign_start = Some(run_start);
                self.realign_delta = delta;
                self.realign_carry = before_len;
            }
        }
        Some(self.tokens[start..start + avail].to_vec())
    }

    pub fn propose(&self, max_len: usize) -> Option<Vec<i32>> {
        let (mlen, toks) = self.match_local(max_len)?;
        if mlen >= 3 && toks.len() >= 2 {
            Some(toks)
        } else {
            None
        }
    }

    pub fn propose_adaptive(
        &mut self,
        corpus: Option<&SuffixCorpus>,
        stats: &AdaptiveSuffixStats,
        max_len: usize,
        min_match_len: usize,
        min_surv: f32,
        min_expected: f32,
    ) -> Option<SuffixDraft> {
        let cap = max_len.min(SUFFIX_MAX_K);
        if cap == 0 || self.tokens.len() < 3 {
            self.last_draft_bucket = None;
            self.last_draft_len = 0;
            return None;
        }
        let local = self.match_local(cap);
        let global = corpus.and_then(|c| c.propose(&self.tokens, cap));
        let (match_len, mut tokens, from_corpus) = match (local, global) {
            (Some((ll, lt)), Some((gl, gt))) => {
                if gl > ll {
                    (gl, gt, true)
                } else {
                    (ll, lt, false)
                }
            }
            (Some((ll, lt)), None) => (ll, lt, false),
            (None, Some((gl, gt))) => (gl, gt, true),
            (None, None) => {
                self.last_draft_bucket = None;
                self.last_draft_len = 0;
                return None;
            }
        };
        if match_len < min_match_len || tokens.is_empty() {
            self.last_draft_bucket = None;
            self.last_draft_len = 0;
            return None;
        }
        let source = if from_corpus { 1usize } else { 0usize };
        let bucket = source * NUM_LEN_BUCKETS + len_bucket(match_len);
        let (kept, expected) = stats.trim_draft(bucket, tokens.len(), min_surv);
        if kept == 0 || expected < min_expected {
            self.last_draft_bucket = None;
            self.last_draft_len = 0;
            return None;
        }
        tokens.truncate(kept);
        self.last_draft_bucket = Some(bucket);
        self.last_draft_len = kept;
        Some(SuffixDraft {
            tokens,
            match_len,
            from_corpus,
            bucket,
            expected_accepted: expected,
        })
    }

    pub(crate) fn match_after_tail(&self, extra_tail: &[i32], max_len: usize) -> Option<(usize, Vec<i32>)> {
        let n = self.tokens.len();
        let ext_n = extra_tail.len();
        let tot = n + ext_n;
        if n < 3 || tot < 4 || max_len == 0 {
            return None;
        }
        let get_tok = |idx: usize| -> i32 {
            if idx < n { self.tokens[idx] } else { extra_tail[idx - n] }
        };
        let mut hv = 0u64;
        let mut h2 = 0u64;
        for d in 0..4usize {
            let tok = if tot > d { get_tok(tot - 1 - d) as i64 as u64 } else { 0u64 };
            hv = (hv ^ tok).wrapping_mul(HASH_MUL);
            if d == 1 {
                h2 = hv;
            }
        }
        let mut best_len = 0usize;
        let mut best_pos = 0usize;
        let eval_pos = |pos: usize, best_len: &mut usize, best_pos: &mut usize| {
            if pos == 0 || pos >= n {
                return;
            }
            let end_limit = if pos < self.prompt_len { self.prompt_len } else { n };
            if pos >= end_limit {
                return;
            }
            let max_d = self.max_depth.min(pos).min(tot - 1);
            let mut mlen = 0usize;
            while mlen < max_d && self.tokens[pos - 1 - mlen] == get_tok(tot - 1 - mlen) {
                mlen += 1;
            }
            if mlen > *best_len || (mlen == *best_len && mlen > 0 && pos > *best_pos) {
                *best_len = mlen;
                *best_pos = pos;
            }
        };
        if let Some(positions) = self.map4.get(&hv) {
            for &p in positions.iter().rev() {
                eval_pos(p, &mut best_len, &mut best_pos);
            }
        }
        if best_len < 4 {
            if let Some(positions) = self.map2.get(&h2) {
                for &p in positions.iter().rev() {
                    eval_pos(p, &mut best_len, &mut best_pos);
                }
            }
        }
        if best_len < 3 {
            return None;
        }
        let end_limit = if best_pos < self.prompt_len { self.prompt_len } else { n };
        let avail = (end_limit - best_pos).min(max_len);
        if avail == 0 {
            return None;
        }
        Some((best_len, self.tokens[best_pos..best_pos + avail].to_vec()))
    }

    pub fn propose_graft(
        &self,
        extra_tail: &[i32],
        corpus: Option<&SuffixCorpus>,
        stats: &AdaptiveSuffixStats,
        max_len: usize,
        min_match_len: usize,
        min_surv: f32,
        min_expected: f32,
    ) -> Option<Vec<i32>> {
        let cap = max_len.min(SUFFIX_MAX_K);
        if cap == 0 || extra_tail.is_empty() || self.tokens.len() < 3 {
            return None;
        }
        let local = self.match_after_tail(extra_tail, cap);
        let global = corpus.and_then(|c| {
            let keep_h = self.tokens.len().min(self.max_depth);
            let mut tmp = Vec::with_capacity(keep_h + extra_tail.len());
            tmp.extend_from_slice(&self.tokens[self.tokens.len() - keep_h..]);
            tmp.extend_from_slice(extra_tail);
            c.propose(&tmp, cap)
        });
        let (match_len, mut tokens, from_corpus) = match (local, global) {
            (Some((ll, lt)), Some((gl, gt))) => {
                if gl > ll { (gl, gt, true) } else { (ll, lt, false) }
            }
            (Some((ll, lt)), None) => (ll, lt, false),
            (None, Some((gl, gt))) => (gl, gt, true),
            (None, None) => return None,
        };
        if match_len < min_match_len || tokens.is_empty() {
            return None;
        }
        let source = if from_corpus { 1usize } else { 0usize };
        let bucket = source * NUM_LEN_BUCKETS + len_bucket(match_len);
        let (kept, expected) = stats.trim_draft(bucket, tokens.len(), min_surv);
        if kept == 0 || expected < min_expected {
            return None;
        }
        tokens.truncate(kept);
        Some(tokens)
    }

    pub fn observe_verdict(&mut self, stats: &mut AdaptiveSuffixStats, num_accepted: usize) {
        if let Some(bucket) = self.last_draft_bucket.take() {
            if self.last_draft_len > 0 {
                stats.observe(bucket, self.last_draft_len, num_accepted);
            }
        }
        self.last_draft_len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_variable_length_and_newest_tiebreak() {
        let mut si = SuffixIndex::new();
        let prompt = vec![10, 20, 30, 40, 50, 99, 10, 20, 30, 40, 50, 77, 88, 10, 20, 30, 40, 50];
        si.index_prompt(&prompt);
        let mut stats = AdaptiveSuffixStats::new();
        let d = si.propose_adaptive(None, &stats, 8, 3, 0.1, 0.0).unwrap();
        assert!(!d.from_corpus);
        assert_eq!(d.match_len, 5);
        assert_eq!(d.tokens[0], 77);
        assert_eq!(d.tokens[1], 88);
        si.observe_verdict(&mut stats, 2);
        assert!(stats.confidence(d.bucket, 0) > 0.6);
    }

    #[test]
    fn suffix_cross_request_corpus_voting() {
        let mut corpus = SuffixCorpus::new(4096, 64);
        corpus.ingest_document(&[1, 2, 3], &[10, 20, 30, 40, 50, 60]);
        corpus.ingest_document(&[1, 2, 3], &[10, 20, 30, 40, 50, 60]);
        corpus.ingest_document(&[1, 2, 3], &[10, 20, 30, 99, 98, 97]);
        let mut si = SuffixIndex::new();
        si.index_prompt(&[5, 6, 10, 20, 30]);
        let stats = AdaptiveSuffixStats::new();
        let d = si.propose_adaptive(Some(&corpus), &stats, 8, 2, 0.05, 0.0).unwrap();
        assert!(d.from_corpus);
        assert_eq!(d.match_len, 3);
        assert_eq!(&d.tokens[..3], &[40, 50, 60]);
    }

    #[test]
    fn suffix_adaptive_stats_trim_rejections() {
        let mut stats = AdaptiveSuffixStats::new();
        for _ in 0..20 {
            stats.observe(2, 8, 1);
        }
        let (kept, _) = stats.trim_draft(2, 8, 0.25);
        assert!(kept <= 2);
    }

    #[test]
    fn suffix_adaptive_cold_start_fires_at_ubtree_thresholds() {
        let mut si = SuffixIndex::new();
        let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 10, 20, 30, 40];
        si.index_prompt(&prompt);
        let stats = AdaptiveSuffixStats::new();
        let d = si.propose_adaptive(None, &stats, 15, 4, 0.20, 2.2).unwrap();
        assert_eq!(d.match_len, 4);
        assert!(d.tokens.len() >= 7);
        assert!(d.expected_accepted >= 2.2);
    }

    #[test]
    fn suffix_edit_realignment_substitution_insertion_deletion() {
        let src: Vec<i32> = (100..130).collect();
        let mut si = SuffixIndex::new();
        si.index_prompt(&src);
        let mut sub_seq: Vec<i32> = (100..115).collect();
        sub_seq.push(999);
        si.extend(&sub_seq);
        let prop_sub = si.propose_realigned(116, 8).unwrap();
        assert_eq!(&prop_sub[..4], &[116, 117, 118, 119]);

        let mut si_ins = SuffixIndex::new();
        si_ins.index_prompt(&src);
        let mut ins_seq: Vec<i32> = (100..115).collect();
        ins_seq.push(888);
        si_ins.extend(&ins_seq);
        let prop_ins = si_ins.propose_realigned(115, 8).unwrap();
        assert_eq!(&prop_ins[..4], &[115, 116, 117, 118]);

        let mut si_del = SuffixIndex::new();
        si_del.index_prompt(&src);
        let mut del_seq: Vec<i32> = (100..115).collect();
        del_seq.push(116);
        si_del.extend(&del_seq);
        let prop_del = si_del.propose_realigned(117, 8).unwrap();
        assert_eq!(&prop_del[..4], &[117, 118, 119, 120]);
    }

    #[test]
    fn suffix_short_match_head_agreement_and_long_streak() {
        let mut si = SuffixIndex::new();
        let mut prompt: Vec<i32> = (10..35).collect();
        prompt.extend_from_slice(&[10, 11, 12, 13, 14]);
        si.index_prompt(&prompt);
        assert!(si.propose_short_with_head(999, 8).is_none());
        let (mlen, toks) = si.propose_short_with_head(15, 8).unwrap();
        assert_eq!(mlen, 5);
        assert_eq!(&toks[..3], &[15, 16, 17]);
        assert!(!si.has_long_copy_streak(12));
        si.extend(&[15, 16, 17, 18, 19, 20, 21]);
        assert!(si.has_long_copy_streak(12));
    }
}
