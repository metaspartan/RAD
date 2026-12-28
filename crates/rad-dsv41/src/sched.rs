use crate::engine::{build_sampling_dist, sample_from_dist, verify_coupled_gumbel_token, Dsv41Engine, SamplingParams, MAX_DEC_PREFILL, SW_DEC_SLOT_RING};
use crate::mtp::prediction_draft;
use crate::server::{RadMetrics, ServeEvent, ServeJob};
use crate::vision;
use rad_cuda::comm::Tp2Comm;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokenizers::DecodeStream;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

struct SlotCache {
    seq: Vec<i32>,
    img_sigs: Vec<(usize, usize, u64)>,
    cache_salt: Option<String>,
    last_used: u64,
    dsa_valid: bool,
}

impl SlotCache {
    fn new() -> Self {
        Self {
            seq: Vec::new(),
            img_sigs: Vec::new(),
            cache_salt: None,
            last_used: 0,
            dsa_valid: false,
        }
    }
}

struct InflightPrefill {
    pj: PreparedJob,
    slot: usize,
    base: usize,
    ctx_limit: usize,
    lcp: usize,
    plan: Vec<(usize, usize, u8)>,
    plan_idx: usize,
    dsa_valid: bool,
    req_seed: u64,
    t_pre: Instant,
}

fn trigger_inflight_engram(eng: &mut Dsv41Engine, comm: &mut Tp2Comm, p_ids: &[i32], abs_start: usize, len: usize) {
    if eng.engram_layers.is_empty() || len == 0 {
        return;
    }
    let mut seq = Vec::with_capacity(3 + len);
    for k in 0..3 {
        let back = 3 - k;
        let tok = if abs_start >= back { p_ids[abs_start - back] } else { -1 };
        seq.push(tok);
    }
    seq.extend_from_slice(&p_ids[abs_start..abs_start + len]);
    if eng.engram_host_rank == 0 {
        eng.start_inflight_engram_chunk(&seq);
    } else {
        let _ = comm.broadcast_cmd_i32_vec(32u32, &seq);
    }
}

fn clear_inflight_engram_synced(eng: &mut Dsv41Engine, comm: &mut Tp2Comm) {
    if eng.engram_layers.is_empty() {
        return;
    }
    if eng.engram_host_rank == 0 {
        eng.clear_inflight_engram();
    } else {
        let mut c33 = 33u32;
        let _ = comm.broadcast_u32(&mut c33);
    }
}

fn activate_inflight_engram_synced(eng: &mut Dsv41Engine, comm: &mut Tp2Comm) {
    if eng.engram_layers.is_empty() {
        return;
    }
    if eng.engram_host_rank == 0 {
        eng.activate_inflight_engram();
    } else {
        let mut c34 = 34u32;
        let _ = comm.broadcast_u32(&mut c34);
    }
}

fn prefetch_pending_front_engram(
    eng: &mut Dsv41Engine,
    comm: &mut Tp2Comm,
    pending: &mut VecDeque<PreparedJob>,
    active: &[ActiveReq<'_>],
    extra_busy_slot: Option<usize>,
    slot_caches: &[SlotCache],
    max_slots: usize,
    slot_ctx: usize,
    sw_ring: usize,
    sliding_window: usize,
    interleave_enc_chunk: usize,
    interleave_dec_chunk: usize,
    prefetched_pending_engram: &mut bool,
) {
    if eng.engram_layers.is_empty() || pending.is_empty() || *prefetched_pending_engram {
        return;
    }
    let mut busy = vec![false; max_slots];
    for r in active {
        let spans = if r.exclusive {
            ((r.pos + 256) / slot_ctx).max(1).min(max_slots)
        } else {
            1
        };
        for s in r.slot..(r.slot + spans).min(max_slots) {
            busy[s] = true;
        }
    }
    if let Some(es) = extra_busy_slot {
        if es < max_slots {
            busy[es] = true;
        }
    }
    let free_slots = busy.iter().filter(|&&b| !b).count();
    if free_slots == 0 {
        return;
    }
    if let Some(front) = pending.front_mut() {
        let need_exc = front.p_ids.len() + 64 >= slot_ctx || max_slots == 1;
        if !front.job.tx.is_closed()
            && !front.job.want_prompt_logprobs
            && front.vis_spans.is_empty()
            && !need_exc
            && front.prefetched_engram.is_none()
        {
            if let Some(chosen) = pick_slot_for_job(front, &busy, slot_caches, false, sw_ring, sliding_window) {
                let raw_lcp = compute_lcp(
                    &slot_caches[chosen].seq,
                    &slot_caches[chosen].img_sigs,
                    slot_caches[chosen].cache_salt.as_deref(),
                    &front.p_ids,
                    &front.img_sigs,
                    front.job.cache_salt.as_deref(),
                );
                let mut lcp0 = valid_ring_lcp(raw_lcp, slot_caches[chosen].seq.len(), sw_ring, sliding_window)
                    .min(slot_ctx.saturating_sub(2));
                if lcp0 > 0 && !slot_caches[chosen].dsa_valid && front.p_ids.len() >= LONG_SLOT_THRESHOLD && lcp0 < LONG_SLOT_THRESHOLD {
                    lcp0 = 0;
                }
                let rem0 = front.p_ids.len().saturating_sub(lcp0);
                if rem0 > 1024 {
                    let eff_enc = interleave_enc_chunk.min(eng.prefill_chunk_sizes(comm.rdma_ptrs().is_some()).0.max(1024)) & !63usize;
                    let plan0 = crate::engine::prefill_chunk_plan(rem0, eff_enc.max(1024), interleave_dec_chunk);
                    if let Some(&(cs0, cl0, _)) = plan0.first() {
                        trigger_inflight_engram(eng, comm, &front.p_ids, lcp0 + cs0, cl0);
                        front.prefetched_engram = Some((lcp0 + cs0, cl0));
                        *prefetched_pending_engram = true;
                    }
                }
            }
        }
    }
}

struct PreparedJob {
    job: ServeJob,
    p_ids: Vec<i32>,
    pred_ids: Vec<i32>,
    vis_spans: Vec<(usize, usize, usize)>,
    img_sigs: Vec<(usize, usize, u64)>,
    vis_bytes: Vec<u8>,
    prefetched_engram: Option<(usize, usize)>,
}

struct ActiveReq<'a> {
    slot: usize,
    base: usize,
    ctx_limit: usize,
    pos: usize,
    mtp_synced: bool,
    exclusive: bool,
    dsa_valid: bool,
    seed: u64,
    extra_think_closes: u8,
    job: ServeJob,
    prompt_n: usize,
    cached_n: usize,
    history: Vec<i32>,
    pred_ids: Vec<i32>,
    img_sigs: Vec<(usize, usize, u64)>,
    gen_ids: Vec<u32>,
    next_tok: i32,
    dec_stream: DecodeStream<'a, tokenizers::ModelWrapper, tokenizers::NormalizerWrapper, tokenizers::PreTokenizerWrapper, tokenizers::PostProcessorWrapper, tokenizers::DecoderWrapper>,
    closed_think: bool,
    cycle_start: usize,
    t_dec: Instant,
}

fn compute_lcp(
    cached_seq: &[i32],
    cached_img_sigs: &[(usize, usize, u64)],
    cached_salt: Option<&str>,
    p_ids: &[i32],
    new_img_sigs: &[(usize, usize, u64)],
    new_salt: Option<&str>,
) -> usize {
    if cached_salt != new_salt {
        return 0;
    }
    let mut lcp = 0usize;
    let max_lcp = cached_seq.len().min(p_ids.len().saturating_sub(1));
    while lcp < max_lcp && cached_seq[lcp] == p_ids[lcp] {
        lcp += 1;
    }
    for &(cs, cl, ch) in cached_img_sigs {
        if cs < lcp {
            let matched = new_img_sigs.iter().any(|&(ns, nl, nh)| ns == cs && nl == cl && nh == ch);
            if !matched {
                lcp = lcp.min(cs);
            }
        }
    }
    for &(ns, nl, nh) in new_img_sigs {
        if ns < lcp {
            let matched = cached_img_sigs.iter().any(|&(cs, cl, ch)| cs == ns && cl == nl && ch == nh);
            if !matched || lcp < ns + nl {
                lcp = lcp.min(ns);
            }
        }
    }
    if cached_seq.len() > SW_DEC_SLOT_RING && lcp.saturating_sub(128) + SW_DEC_SLOT_RING < cached_seq.len() {
        return 0;
    }
    lcp
}

struct TokPrefixEntry {
    prefix: String,
    add_special: bool,
    ids: Vec<i32>,
}

struct TokPrefixCache {
    entries: Vec<TokPrefixEntry>,
}

impl TokPrefixCache {
    fn new() -> Self {
        Self { entries: Vec::with_capacity(4) }
    }

    fn encode_cached(&mut self, tok: &Tokenizer, prompt: &str, add_special: bool) -> Result<Vec<i32>, tokenizers::Error> {
        if prompt.len() >= 16384 {
            let mut best: Option<usize> = None;
            for (idx, e) in self.entries.iter().enumerate() {
                if e.add_special == add_special && prompt.len() >= e.prefix.len() && prompt.starts_with(e.prefix.as_str()) {
                    if best.map(|b| e.prefix.len() > self.entries[b].prefix.len()).unwrap_or(true) {
                        best = Some(idx);
                    }
                }
            }
            if let Some(bi) = best {
                let pre_len = self.entries[bi].prefix.len();
                let mut out = self.entries[bi].ids.clone();
                if pre_len < prompt.len() {
                    let tail = tok.encode(&prompt[pre_len..], false)?;
                    out.extend(tail.get_ids().iter().map(|&x| x as i32));
                }
                if bi + 1 < self.entries.len() {
                    let e = self.entries.remove(bi);
                    self.entries.push(e);
                }
                return Ok(out);
            }
            let split_at = prompt.rfind("<｜Assistant｜>")
                .filter(|&p| p >= 8192)
                .or_else(|| prompt.rfind("<｜end▁of▁sentence｜>").filter(|&p| p >= 8192))
                .or_else(|| prompt.rfind("<｜User｜>").filter(|&p| p >= 8192));
            if let Some(cut) = split_at {
                let pre_enc = tok.encode(&prompt[..cut], add_special)?;
                let pre_ids: Vec<i32> = pre_enc.get_ids().iter().map(|&x| x as i32).collect();
                let tail_enc = tok.encode(&prompt[cut..], false)?;
                let mut out = Vec::with_capacity(pre_ids.len() + tail_enc.len());
                out.extend_from_slice(&pre_ids);
                out.extend(tail_enc.get_ids().iter().map(|&x| x as i32));
                if self.entries.len() >= 4 {
                    self.entries.remove(0);
                }
                self.entries.push(TokPrefixEntry {
                    prefix: prompt[..cut].to_string(),
                    add_special,
                    ids: pre_ids,
                });
                return Ok(out);
            }
        }
        let enc = tok.encode(prompt, add_special)?;
        Ok(enc.get_ids().iter().map(|&x| x as i32).collect())
    }
}

fn prepare_job(mut job: ServeJob, tok: &Tokenizer, tok_cache: &mut TokPrefixCache, eng: &Dsv41Engine, metrics: &RadMetrics) -> Option<PreparedJob> {
    if job.tx.is_closed() {
        return None;
    }
    let raw_ids: Vec<i32> = if let Some(ids) = job.prompt_ids.take() {
        ids
    } else {
        match tok_cache.encode_cached(tok, job.prompt.as_str(), job.add_special_tokens) {
            Ok(ids) => ids,
            Err(e) => {
                let _ = job.tx.send(ServeEvent::Error(format!("{e}")));
                return None;
            }
        }
    };
    let mut p_ids: Vec<i32> = Vec::with_capacity(raw_ids.len() + job.images.len() * 1024);
    let mut vis_spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut img_sigs: Vec<(usize, usize, u64)> = Vec::new();
    let mut vis_bytes: Vec<u8> = Vec::new();
    if !job.images.is_empty() {
        let Some(ref vis) = eng.vision else {
            let _ = job.tx.send(ServeEvent::Error("vision encoder not loaded".to_string()));
            return None;
        };
        let mut encoded: Vec<(Vec<u8>, usize, u64)> = Vec::with_capacity(job.images.len());
        for img in &job.images {
            let h = vision::hash_bytes(img);
            match vis.encode_image(img) {
                Ok((bytes, span_n)) => encoded.push((bytes, span_n, h)),
                Err(e) => {
                    let _ = job.tx.send(ServeEvent::Error(format!("{e}")));
                    return None;
                }
            }
        }
        let img_tid = eng.cfg.image_token_id;
        let mut img_i = 0usize;
        let mut row_off = 0usize;
        for &tid in &raw_ids {
            if tid == img_tid && img_i < encoded.len() {
                let seq_start = p_ids.len();
                let (ref bytes, span_n, h) = encoded[img_i];
                for _ in 0..span_n {
                    p_ids.push(img_tid);
                }
                vis_spans.push((seq_start, row_off, span_n));
                img_sigs.push((seq_start, span_n, h));
                vis_bytes.extend_from_slice(bytes);
                row_off += span_n;
                img_i += 1;
            } else {
                p_ids.push(tid);
            }
        }
    } else {
        p_ids = raw_ids;
    }
    if p_ids.len() >= eng.max_ctx {
        let _ = job.tx.send(ServeEvent::Error(format!(
            "prompt length {} exceeds max_ctx {}",
            p_ids.len(),
            eng.max_ctx
        )));
        return None;
    }
    let _ = metrics;
    let pred_ids: Vec<i32> = job
        .prediction
        .as_deref()
        .and_then(|s| tok.encode(s, false).ok())
        .map(|e| e.get_ids().iter().map(|&x| x as i32).collect())
        .unwrap_or_default();
    Some(PreparedJob {
        job,
        p_ids,
        pred_ids,
        vis_spans,
        img_sigs,
        vis_bytes,
        prefetched_engram: None,
    })
}

fn send_vision_spans(eng: &mut Dsv41Engine, comm: &mut Tp2Comm, spans: Vec<(usize, usize, usize)>, bytes: &[u8]) -> anyhow::Result<()> {
    let mut vcmd = 8u32;
    comm.broadcast_u32(&mut vcmd)?;
    let mut hdr = [spans.len() as u32, 0u32];
    comm.broadcast_u32_array(&mut hdr)?;
    if spans.is_empty() {
        eng.clear_vision_spans();
        return Ok(());
    }
    let mut flat: Vec<i32> = Vec::with_capacity(spans.len() * 3);
    for &(s, r, l) in &spans {
        flat.push(s as i32);
        flat.push(r as i32);
        flat.push(l as i32);
    }
    comm.broadcast_i32_vec(&mut flat)?;
    if comm.world_size() > 1 {
        comm.send_bytes(bytes)?;
    }
    eng.set_vision_spans(spans, bytes)
}

fn finish_req(
    req: ActiveReq<'_>,
    finish_reason: &'static str,
    slot_caches: &mut [SlotCache],
    slot_ctx: usize,
    tick: &mut u64,
    metrics: &RadMetrics,
) {
    if req.gen_ids.len() > 1 {
        metrics.decode_us_sum.fetch_add(req.t_dec.elapsed().as_micros() as u64, Ordering::Relaxed);
        metrics.decode_count.fetch_add(1, Ordering::Relaxed);
        metrics.req_gen_tokens_sum.fetch_add(req.gen_ids.len() as u64, Ordering::Relaxed);
        metrics.req_gen_tokens_count.fetch_add(1, Ordering::Relaxed);
    }
    metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
    metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
    *tick += 1;
    if req.exclusive && req.history.len() > slot_ctx {
        for c in slot_caches.iter_mut().skip(1) {
            c.seq.clear();
            c.img_sigs.clear();
            c.dsa_valid = false;
        }
    }
    if req.slot < slot_caches.len() {
        slot_caches[req.slot].seq = req.history;
        slot_caches[req.slot].img_sigs = req.img_sigs;
        slot_caches[req.slot].cache_salt = req.job.cache_salt;
        slot_caches[req.slot].last_used = *tick;
        slot_caches[req.slot].dsa_valid = req.dsa_valid;
    }
    let _ = req.job.tx.send(ServeEvent::Done {
        prompt_n: req.prompt_n,
        cached_n: req.cached_n,
        pred_n: req.gen_ids.len(),
        finish_reason,
    });
}

const LONG_SLOT_THRESHOLD: usize = 4096;

pub(crate) fn valid_ring_lcp(raw_lcp: usize, prev_len: usize, sw_ring: usize, sliding_window: usize) -> usize {
    if raw_lcp == 0 || prev_len <= sw_ring {
        return raw_lcp;
    }
    let keep_win = sw_ring.saturating_sub(sliding_window.min(sw_ring));
    let min_valid = prev_len.saturating_sub(keep_win);
    if raw_lcp < min_valid {
        0
    } else {
        raw_lcp
    }
}

pub(crate) fn pick_slot_for_job_inner(
    prompt_len: usize,
    slot_lcps: &[usize],
    slot_seq_lens: &[usize],
    slot_last_used: &[u64],
    busy: &[bool],
    solo_start: bool,
) -> Option<usize> {
    let mut best_hit: Option<(usize, usize, u64)> = None;
    for (s, &is_busy) in busy.iter().enumerate() {
        if is_busy {
            continue;
        }
        let lcp = slot_lcps[s];
        if lcp > 0 {
            let lu = slot_last_used[s];
            let better = match best_hit {
                None => true,
                Some((bs, blcp, blu)) => {
                    lcp > blcp || (lcp == blcp && ((s == 0 && bs != 0) || (s != 0 && bs != 0 && lu > blu)))
                }
            };
            if better {
                best_hit = Some((s, lcp, lu));
            }
        }
    }
    if let Some((s, _, _)) = best_hit {
        return Some(s);
    }

    let slot0_free = !busy.first().copied().unwrap_or(true);
    let slot0_long = slot_seq_lens.first().copied().unwrap_or(0) >= LONG_SLOT_THRESHOLD;
    let is_long = prompt_len >= LONG_SLOT_THRESHOLD;

    if is_long && slot0_free {
        return Some(0);
    }
    if !is_long && slot0_long {
        let mut best_non0: Option<(usize, u64)> = None;
        for (s, &is_busy) in busy.iter().enumerate().skip(1) {
            if is_busy {
                continue;
            }
            let lu = slot_last_used[s];
            if best_non0.map(|(_, blu)| lu < blu).unwrap_or(true) {
                best_non0 = Some((s, lu));
            }
        }
        if let Some((s, _)) = best_non0 {
            return Some(s);
        }
    }
    if solo_start && slot0_free {
        return Some(0);
    }

    let mut best_lru: Option<(usize, u64)> = None;
    for (s, &is_busy) in busy.iter().enumerate() {
        if is_busy {
            continue;
        }
        let lu = slot_last_used[s];
        if best_lru.map(|(_, blu)| lu < blu).unwrap_or(true) {
            best_lru = Some((s, lu));
        }
    }
    best_lru.map(|(s, _)| s)
}

fn pick_slot_for_job(
    pj: &PreparedJob,
    busy: &[bool],
    slot_caches: &[SlotCache],
    solo_start: bool,
    sw_ring: usize,
    sliding_window: usize,
) -> Option<usize> {
    let n = busy.len();
    let mut lcps = Vec::with_capacity(n);
    let mut lens = Vec::with_capacity(n);
    let mut lus = Vec::with_capacity(n);
    for s in 0..n {
        let lcp = if busy[s] {
            0
        } else {
            let raw = compute_lcp(
                &slot_caches[s].seq,
                &slot_caches[s].img_sigs,
                slot_caches[s].cache_salt.as_deref(),
                &pj.p_ids,
                &pj.img_sigs,
                pj.job.cache_salt.as_deref(),
            );
            valid_ring_lcp(raw, slot_caches[s].seq.len(), sw_ring, sliding_window)
        };
        lcps.push(lcp);
        lens.push(slot_caches[s].seq.len());
        lus.push(slot_caches[s].last_used);
    }
    pick_slot_for_job_inner(pj.p_ids.len(), &lcps, &lens, &lus, busy, solo_start)
}

fn build_active_req<'a>(
    pj: PreparedJob,
    slot: usize,
    base: usize,
    ctx_limit: usize,
    new_pos: usize,
    lcp: usize,
    first_tok: i32,
    exclusive: bool,
    mtp_synced: bool,
    dsa_valid: bool,
    seed: u64,
    eos: i32,
    think_close_id: Option<i32>,
    tok: &'a Tokenizer,
    metrics: &RadMetrics,
) -> (ActiveReq<'a>, Option<&'static str>) {
    let prompt_n = pj.p_ids.len();
    let mut dec_stream = tok.decode_stream(true);
    let mut gen_ids = Vec::new();
    let mut closed_think = !pj.job.enable_thinking;
    let mut cycle_start = 0usize;
    let mut done_reason: Option<&'static str> = None;
    let is_eos = !pj.job.ignore_eos && first_tok == eos;
    if is_eos || pj.job.max_tokens == 0 || pj.job.tx.is_closed() {
        done_reason = Some("stop");
    } else {
        if think_close_id == Some(first_tok) && !closed_think {
            closed_think = true;
            cycle_start = 1;
        }
        gen_ids.push(first_tok as u32);
        metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
        if let Ok(Some(delta)) = dec_stream.step(first_tok as u32) {
            if !delta.is_empty() && pj.job.tx.send(ServeEvent::Token(delta)).is_err() {
                done_reason = Some("stop");
            }
        }
        if done_reason.is_none() && (gen_ids.len() >= pj.job.max_tokens || new_pos + 1 >= ctx_limit) {
            done_reason = Some("length");
        }
    }
    let req = ActiveReq {
        slot,
        base,
        ctx_limit,
        pos: new_pos,
        mtp_synced,
        exclusive,
        dsa_valid,
        seed,
        extra_think_closes: 0,
        job: pj.job,
        prompt_n,
        cached_n: lcp,
        history: pj.p_ids,
        pred_ids: pj.pred_ids,
        img_sigs: pj.img_sigs,
        gen_ids,
        next_tok: first_tok,
        dec_stream,
        closed_think,
        cycle_start,
        t_dec: Instant::now(),
    };
    (req, done_reason)
}

fn seed_slot_spec(eng: &mut Dsv41Engine, slot: usize) {
    if slot < eng.slot_spec.len() {
        let mut st = crate::engine::SlotSpecState::default();
        st.platt_a0 = 0.50f32 * eng.global_platt_a0 + 0.50f32 * 1.0f32;
        st.platt_b0 = 0.50f32 * eng.global_platt_b0 + 0.50f32 * 0.55f32;
        st.platt_a1 = 0.50f32 * eng.global_platt_a1 + 0.50f32 * 1.0f32;
        st.platt_b1 = 0.50f32 * eng.global_platt_b1 + 0.50f32 * 0.55f32;
        st.platt_apg = 0.50f32 * eng.global_platt_apg + 0.50f32 * 1.0f32;
        st.platt_bpg = 0.50f32 * eng.global_platt_bpg + 0.50f32 * 1.65f32;
        st.platt_ab2 = 0.50f32 * eng.global_platt_ab2 + 0.50f32 * 1.0f32;
        st.platt_bb2 = 0.50f32 * eng.global_platt_bb2 + 0.50f32 * 1.50f32;
        st.conf_bias = st.platt_b0;
        st.conf_bias_pg = st.platt_bpg;
        st.conf_bias_b2 = st.platt_bb2;
        eng.slot_spec[slot] = st;
    }
}

pub fn run_scheduler_loop(
    mut eng: Dsv41Engine,
    mut comm: Tp2Comm,
    tok: Arc<Tokenizer>,
    metrics: Arc<RadMetrics>,
    mut job_rx: mpsc::UnboundedReceiver<ServeJob>,
) {
    let digit_codec = Arc::clone(&eng.digit_codec);
    for sam in &mut eng.slot_sams {
        sam.set_digit_codec(Arc::clone(&digit_codec));
    }
    let eos = eng.cfg.eos_token_id;
    let sw_ring = crate::engine::SW_DEC_SLOT_RING;
    let sliding_window = eng.cfg.text_config.sliding_window.max(2048).min(sw_ring);
    let think_close_id = tok.token_to_id("</think>").map(|id| id as i32);
    let slot_ctx = if eng.max_ctx >= 65536 {
        (eng.max_ctx / 8).min(65536)
    } else if eng.max_ctx >= 16384 {
        8192usize
    } else if eng.max_ctx >= 8192 {
        4096usize
    } else {
        eng.max_ctx
    };
    let max_slots = (eng.max_ctx / slot_ctx).clamp(1, crate::engine::MAX_KV_SLOTS);
    let disable_multi_mtp = std::env::var("RAD_NO_MULTI_MTP").map(|v| v == "1").unwrap_or(false);
    let interleave_enc_cap = eng.prefill_chunk_sizes(comm.rdma_ptrs().is_some()).0.max(1024);
    let interleave_enc_chunk = std::env::var("RAD_INTERLEAVE_ENC_CHUNK")
        .or_else(|_| std::env::var("RAD_PREFILL_INTERLEAVE_ENC"))
        .or_else(|_| std::env::var("RAD_PREFILL_INTERLEAVE"))
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(11776)
        .clamp(1024, interleave_enc_cap)
        & !63usize;
    let interleave_dec_chunk = std::env::var("RAD_PREFILL_INTERLEAVE_DEC")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2560)
        .clamp(512, MAX_DEC_PREFILL);
    let mut slot_caches: Vec<SlotCache> = (0..max_slots).map(|_| SlotCache::new()).collect();
    let mut tok_cache = TokPrefixCache::new();
    let mut pending: VecDeque<PreparedJob> = VecDeque::new();
    let mut active: Vec<ActiveReq<'_>> = Vec::new();
    let mut inflight: Option<InflightPrefill> = None;
    let mut prefetched_pending_engram = false;
    let mut tick = 0u64;
    let mut applied_tune_gen = crate::engine::tune_gen();

    loop {
        if active.is_empty() && pending.is_empty() && inflight.is_none() {
            let Some(job) = job_rx.blocking_recv() else {
                break;
            };
            metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
            if let Some(pj) = prepare_job(job, &tok, &mut tok_cache, &eng, &metrics) {
                pending.push_back(pj);
            }
            if max_slots > 1 && pending.front().map(|p| p.p_ids.len() <= 2048).unwrap_or(false) {
                std::thread::sleep(Duration::from_millis(3));
                while let Ok(job) = job_rx.try_recv() {
                    metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
                    if let Some(pj) = prepare_job(job, &tok, &mut tok_cache, &eng, &metrics) {
                        pending.push_back(pj);
                    }
                }
                if pending.len() >= 2 && pending.len() < max_slots {
                    let mut extra = 0u8;
                    let mut empty_polls = 0u8;
                    while extra < 6 && pending.len() < max_slots {
                        let before = pending.len();
                        std::thread::sleep(Duration::from_millis(1));
                        while let Ok(job) = job_rx.try_recv() {
                            metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
                            if let Some(pj) = prepare_job(job, &tok, &mut tok_cache, &eng, &metrics) {
                                pending.push_back(pj);
                            }
                        }
                        if pending.len() == before {
                            empty_polls += 1;
                            if empty_polls >= 2 {
                                break;
                            }
                        } else {
                            empty_polls = 0;
                        }
                        extra += 1;
                    }
                }
            }
        }
        while let Ok(job) = job_rx.try_recv() {
            metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
            if let Some(pj) = prepare_job(job, &tok, &mut tok_cache, &eng, &metrics) {
                pending.push_back(pj);
            }
        }
        if active.is_empty() && inflight.is_none() {
            let cur_tune_gen = crate::engine::tune_gen();
            if cur_tune_gen != applied_tune_gen {
                applied_tune_gen = cur_tune_gen;
                let vals = crate::engine::tune_snapshot();
                let _ = comm.broadcast_cmd_i32_vec(31u32, &vals);
                eng.apply_tune_sync(&vals);
                for c in &mut slot_caches {
                    c.seq.clear();
                    c.img_sigs.clear();
                    c.cache_salt = None;
                    c.dsa_valid = false;
                }
            }
        }

        if let Some(mut ip) = inflight.take() {
            if ip.pj.job.tx.is_closed() {
                clear_inflight_engram_synced(&mut eng, &mut comm);
                slot_caches[ip.slot].seq.clear();
                slot_caches[ip.slot].img_sigs.clear();
                slot_caches[ip.slot].cache_salt = None;
                slot_caches[ip.slot].dsa_valid = false;
                metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
            } else {
                let (cs, cl, mode) = ip.plan[ip.plan_idx];
                let abs_start = ip.lcp + cs;
                let chunk = &ip.pj.p_ids[abs_start..abs_start + cl];
                let is_last = ip.plan_idx + 1 >= ip.plan.len();
                let _ = eng.set_kv_slot_synced_dsa(ip.base, ip.ctx_limit, ip.dsa_valid, &mut comm);
                let _ = eng.set_pos_synced_preserve(abs_start, 0, !active.is_empty(), &mut comm);
                if ip.plan_idx == 0 {
                    if ip.lcp > 0 {
                        let _ = eng.reset_only_slot_spec_state_synced(ip.slot, !active.is_empty(), &mut comm);
                    }
                    if active.is_empty() {
                        eng.ver_base_ms = eng.ver_base_ms.clamp(13.0f32, 27.0f32);
                        eng.ver_slope_ms = eng.ver_slope_ms.clamp(1.2f32, 6.5f32);
                    }
                }
                if !eng.engram_layers.is_empty() {
                    eng.tok_history.clear();
                    eng.tok_history.extend_from_slice(&ip.pj.p_ids[..abs_start]);
                }
                activate_inflight_engram_synced(&mut eng, &mut comm);
                if !is_last {
                    let (ncs, ncl, _) = ip.plan[ip.plan_idx + 1];
                    trigger_inflight_engram(&mut eng, &mut comm, &ip.pj.p_ids, ip.lcp + ncs, ncl);
                } else {
                    prefetch_pending_front_engram(
                        &mut eng,
                        &mut comm,
                        &mut pending,
                        &active,
                        Some(ip.slot),
                        &slot_caches,
                        max_slots,
                        slot_ctx,
                        sw_ring,
                        sliding_window,
                        interleave_enc_chunk,
                        interleave_dec_chunk,
                        &mut prefetched_pending_engram,
                    );
                }
                if is_last {
                    let pre_res = if ip.pj.job.sampling.needs_sampling() {
                        comm.broadcast_cmd_i32_vec(14u32, chunk)
                            .map_err(anyhow::Error::from)
                            .and_then(|_| eng.step_batch_last_topk(chunk, &mut comm))
                            .map(|cands| crate::engine::sample_from_candidates(&cands, &[], None, &ip.pj.job.sampling, ip.req_seed))
                    } else {
                        comm.broadcast_cmd_i32_vec(6u32, chunk)
                            .map_err(anyhow::Error::from)
                            .and_then(|_| eng.step_batch_last(chunk, &mut comm))
                    };
                    match pre_res {
                        Ok(first_tok) => {
                            seed_slot_spec(&mut eng, ip.slot);
                            if active.is_empty() {
                                eng.active_spec_slot = ip.slot;
                            }
                            metrics.ttft_us_sum.fetch_add(ip.t_pre.elapsed().as_micros() as u64, Ordering::Relaxed);
                            metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
                            let new_pos = eng.pos;
                            metrics.kv_pos.store(new_pos as u64, Ordering::Relaxed);
                            let (req, done_reason) = build_active_req(
                                ip.pj,
                                ip.slot,
                                ip.base,
                                ip.ctx_limit,
                                new_pos,
                                ip.lcp,
                                first_tok,
                                false,
                                eng.mtp.is_some(),
                                ip.dsa_valid,
                                ip.req_seed,
                                eos,
                                think_close_id,
                                &tok,
                                &metrics,
                            );
                            if let Some(reason) = done_reason {
                                finish_req(req, reason, &mut slot_caches, slot_ctx, &mut tick, &metrics);
                            } else {
                                for r in &mut active {
                                    if r.exclusive && r.pos + 64 < slot_ctx {
                                        r.exclusive = false;
                                        r.ctx_limit = slot_ctx;
                                    }
                                }
                                active.push(req);
                            }
                        }
                        Err(e) => {
                            clear_inflight_engram_synced(&mut eng, &mut comm);
                            eng.pending_engram.clear();
                            if eng.engram_host_rank != 0 {
                                let mut c19 = 19u32;
                                let _ = comm.broadcast_u32(&mut c19);
                            }
                            if prefetched_pending_engram {
                                prefetched_pending_engram = false;
                                for p in &mut pending {
                                    p.prefetched_engram = None;
                                }
                            }
                            slot_caches[ip.slot].seq.clear();
                            slot_caches[ip.slot].img_sigs.clear();
                            slot_caches[ip.slot].cache_salt = None;
                            slot_caches[ip.slot].dsa_valid = false;
                            metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                            let _ = ip.pj.job.tx.send(ServeEvent::Error(format!("{e}")));
                        }
                    }
                } else {
                    let step_res = if mode == 2 {
                        comm.broadcast_cmd_i32_vec(26u32, chunk)
                            .map_err(anyhow::Error::from)
                            .and_then(|_| eng.step_batch_no_head_shrink(chunk, &mut comm))
                    } else {
                        let need_mtp = mode == 0;
                        let cmd = if need_mtp { 1u32 } else { 7u32 };
                        comm.broadcast_cmd_i32_vec(cmd, chunk)
                            .map_err(anyhow::Error::from)
                            .and_then(|_| eng.step_batch_no_head(chunk, &mut comm, need_mtp))
                    };
                    match step_res {
                        Ok(()) => {
                            ip.plan_idx += 1;
                            inflight = Some(ip);
                        }
                        Err(e) => {
                            clear_inflight_engram_synced(&mut eng, &mut comm);
                            eng.pending_engram.clear();
                            if eng.engram_host_rank != 0 {
                                let mut c19 = 19u32;
                                let _ = comm.broadcast_u32(&mut c19);
                            }
                            if prefetched_pending_engram {
                                prefetched_pending_engram = false;
                                for p in &mut pending {
                                    p.prefetched_engram = None;
                                }
                            }
                            slot_caches[ip.slot].seq.clear();
                            slot_caches[ip.slot].img_sigs.clear();
                            slot_caches[ip.slot].cache_salt = None;
                            slot_caches[ip.slot].dsa_valid = false;
                            metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                            let _ = ip.pj.job.tx.send(ServeEvent::Error(format!("{e}")));
                        }
                    }
                }
            }
        }

        let mut yielded_for_decode = false;
        while !pending.is_empty() && inflight.is_none() {
            if pending.front().map(|p| p.job.want_prompt_logprobs).unwrap_or(false) {
                if !active.is_empty() {
                    break;
                }
                let pj = pending.pop_front().unwrap();
                if pj.job.tx.is_closed() {
                    continue;
                }
                let prompt_n = pj.p_ids.len();
                metrics.requests_active.fetch_add(1, Ordering::Relaxed);
                metrics.prompt_tokens.fetch_add(prompt_n as u64, Ordering::Relaxed);
                for c in &mut slot_caches {
                    c.seq.clear();
                    c.img_sigs.clear();
                    c.cache_salt = None;
                    c.dsa_valid = false;
                }
                let _ = eng.set_kv_slot_synced_dsa(0, eng.max_ctx, true, &mut comm);
                let _ = eng.set_pos_synced(0, 0, &mut comm);
                if !eng.engram_layers.is_empty() {
                    eng.tok_history.clear();
                }
                let lp_res = eng.score_prompt_logprobs(&pj.p_ids, &mut comm);
                metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                match lp_res {
                    Ok(token_logprobs) => {
                        metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
                        let _ = pj.job.tx.send(ServeEvent::PromptLogprobs { prompt_n, token_logprobs });
                    }
                    Err(e) => {
                        let _ = pj.job.tx.send(ServeEvent::Error(format!("{e}")));
                    }
                }
                continue;
            }
            if active.iter().any(|r| r.exclusive && r.pos + 64 >= slot_ctx) {
                break;
            }
            let need_exclusive = pending.front().map(|p| p.p_ids.len() + 64 >= slot_ctx || max_slots == 1).unwrap_or(false);
            if need_exclusive && !active.is_empty() {
                break;
            }
            let mut busy = vec![false; max_slots];
            for r in &active {
                let spans = if r.exclusive {
                    ((r.pos + 256) / slot_ctx).max(1).min(max_slots)
                } else {
                    1
                };
                for s in r.slot..(r.slot + spans).min(max_slots) {
                    busy[s] = true;
                }
            }
            let free_slots = busy.iter().filter(|&&b| !b).count();
            if free_slots == 0 {
                break;
            }

            if !need_exclusive && pending.len() >= 2 && free_slots >= 2 {
                let mut batch: Vec<(PreparedJob, usize, usize, usize)> = Vec::new();
                let mut total_toks = 0usize;
                let max_pack_toks = if active.is_empty() {
                    4096usize.min(SW_DEC_SLOT_RING.saturating_sub(256))
                } else {
                    2048usize.min(SW_DEC_SLOT_RING.saturating_sub(256))
                };
                while let Some(front) = pending.front() {
                    if batch.len() >= free_slots
                        || front.job.want_prompt_logprobs
                        || !front.vis_spans.is_empty()
                        || front.p_ids.len() + 64 >= slot_ctx
                    {
                        break;
                    }
                    let Some(chosen) = pick_slot_for_job(front, &busy, &slot_caches, false, sw_ring, sliding_window) else {
                        break;
                    };
                    let raw_lcp = compute_lcp(
                        &slot_caches[chosen].seq,
                        &slot_caches[chosen].img_sigs,
                        slot_caches[chosen].cache_salt.as_deref(),
                        &front.p_ids,
                        &front.img_sigs,
                        front.job.cache_salt.as_deref(),
                    );
                    let mut lcp = valid_ring_lcp(raw_lcp, slot_caches[chosen].seq.len(), sw_ring, sliding_window)
                        .min(slot_ctx.saturating_sub(2));
                    if lcp > 0 && !slot_caches[chosen].dsa_valid {
                        lcp = 0;
                    }
                    let rem = front.p_ids.len().saturating_sub(lcp).max(1);
                    if !active.is_empty() && rem > 1024 {
                        break;
                    }
                    if !batch.is_empty() && total_toks + rem > max_pack_toks {
                        break;
                    }
                    busy[chosen] = true;
                    let pj = pending.pop_front().unwrap();
                    if pj.job.tx.is_closed() {
                        busy[chosen] = false;
                        continue;
                    }
                    total_toks += rem;
                    batch.push((pj, chosen, chosen * slot_ctx, lcp));
                }
                if batch.len() >= 2 {
                    let n_b = batch.len();
                    let mut flat_toks = Vec::with_capacity(total_toks);
                    let mut flat_bases = Vec::with_capacity(total_toks);
                    let mut flat_pos = Vec::with_capacity(total_toks);
                    let mut last_idx = Vec::with_capacity(n_b);
                    let mut flat_ctx: Vec<[i32; 4]> = Vec::with_capacity(total_toks);
                    for (pj, _, base, lcp) in &batch {
                        let prompt_n = pj.p_ids.len();
                        metrics.requests_active.fetch_add(1, Ordering::Relaxed);
                        metrics.prompt_tokens.fetch_add(prompt_n as u64, Ordering::Relaxed);
                        metrics.prefix_cache_queries.fetch_add(1, Ordering::Relaxed);
                        if *lcp > 0 {
                            metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                            metrics.cached_prompt_tokens.fetch_add(*lcp as u64, Ordering::Relaxed);
                        }
                        for (k, &tid) in pj.p_ids[*lcp..].iter().enumerate() {
                            let pos_k = *lcp + k;
                            let c1 = if pos_k >= 1 { pj.p_ids[pos_k - 1] } else { -1 };
                            let c2 = if pos_k >= 2 { pj.p_ids[pos_k - 2] } else { -1 };
                            let c3 = if pos_k >= 3 { pj.p_ids[pos_k - 3] } else { -1 };
                            flat_ctx.push([tid, c1, c2, c3]);
                            flat_toks.push(tid);
                            flat_bases.push(*base as i32);
                            flat_pos.push(pos_k as i32);
                        }
                        last_idx.push((flat_toks.len() - 1) as i32);
                    }
                    if active.is_empty() {
                        eng.conf_bias = eng.global_conf_bias * 0.90f32 + 0.65f32 * 0.10f32;
                        eng.conf_bias_pg = 1.65f32;
                        eng.conf_bias_b2 = 1.50f32;
                    }
                    if prefetched_pending_engram {
                        clear_inflight_engram_synced(&mut eng, &mut comm);
                        prefetched_pending_engram = false;
                        for p in &mut pending {
                            p.prefetched_engram = None;
                        }
                    }
                    for (_, chosen, _, lcp) in &batch {
                        seed_slot_spec(&mut eng, *chosen);
                        if *lcp == 0 {
                            let _ = comm.broadcast_cmd_u32s(23u32, &[*chosen as u32]);
                            eng.hfd_reset_slot(*chosen);
                        }
                    }
                    eng.multi_engram_ctx = flat_ctx;
                    let t_pre = Instant::now();
                    let pre_res = if flat_toks.len() == n_b {
                        eng.step_multi_synced(&flat_toks, &flat_bases, &flat_pos, slot_ctx, &mut comm)
                    } else {
                        eng.prefill_multi_synced(&flat_toks, &flat_bases, &flat_pos, &last_idx, slot_ctx, &mut comm)
                    };
                    let pre_us = t_pre.elapsed().as_micros() as u64;
                    match pre_res {
                        Ok(first_toks) => {
                            let has_mtp = eng.mtp.is_some();
                            for (u, (pj, chosen, base, lcp)) in batch.into_iter().enumerate() {
                                metrics.ttft_us_sum.fetch_add(pre_us, Ordering::Relaxed);
                                metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
                                let new_pos = pj.p_ids.len();
                                metrics.kv_pos.store(new_pos as u64, Ordering::Relaxed);
                                let req_seed = pj.job.sampling.seed.unwrap_or_else(|| tick.wrapping_add((u + 1) as u64).wrapping_mul(0x9e3779b97f4a7c15));
                                let (req, done_reason) = build_active_req(
                                    pj,
                                    chosen,
                                    base,
                                    slot_ctx,
                                    new_pos,
                                    lcp,
                                    first_toks[u],
                                    false,
                                    has_mtp,
                                    true,
                                    req_seed,
                                    eos,
                                    think_close_id,
                                    &tok,
                                    &metrics,
                                );
                                if let Some(reason) = done_reason {
                                    finish_req(req, reason, &mut slot_caches, slot_ctx, &mut tick, &metrics);
                                } else {
                                    for r in &mut active {
                                        if r.exclusive && r.pos + 64 < slot_ctx {
                                            r.exclusive = false;
                                            r.ctx_limit = slot_ctx;
                                        }
                                    }
                                    active.push(req);
                                }
                            }
                        }
                        Err(e) => {
                            let msg = format!("{e}");
                            for (pj, chosen, _, _) in batch {
                                slot_caches[chosen].seq.clear();
                                slot_caches[chosen].img_sigs.clear();
                                slot_caches[chosen].dsa_valid = false;
                                metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                                let _ = pj.job.tx.send(ServeEvent::Error(msg.clone()));
                            }
                        }
                    }
                    continue;
                } else if let Some((pj, _, _, _)) = batch.pop() {
                    pending.push_front(pj);
                }
            }

            let pj = pending.pop_front().unwrap();
            if pj.job.tx.is_closed() {
                if pj.prefetched_engram.is_some() && prefetched_pending_engram {
                    clear_inflight_engram_synced(&mut eng, &mut comm);
                    prefetched_pending_engram = false;
                    for p in &mut pending {
                        p.prefetched_engram = None;
                    }
                }
                continue;
            }
            let solo_start = active.is_empty() && pending.is_empty();
            let chosen_slot = if need_exclusive {
                0usize
            } else {
                pick_slot_for_job(&pj, &busy, &slot_caches, solo_start, sw_ring, sliding_window).unwrap_or(0)
            };
            let exclusive = need_exclusive || (solo_start && chosen_slot == 0);
            let ctx_limit = if exclusive { eng.max_ctx } else { slot_ctx };
            let base = chosen_slot * slot_ctx;
            let raw_lcp = compute_lcp(
                &slot_caches[chosen_slot].seq,
                &slot_caches[chosen_slot].img_sigs,
                slot_caches[chosen_slot].cache_salt.as_deref(),
                &pj.p_ids,
                &pj.img_sigs,
                pj.job.cache_salt.as_deref(),
            );
            let mut lcp = valid_ring_lcp(raw_lcp, slot_caches[chosen_slot].seq.len(), sw_ring, sliding_window)
                .min(ctx_limit.saturating_sub(2));
            if lcp > 0 && !slot_caches[chosen_slot].dsa_valid && pj.p_ids.len() >= LONG_SLOT_THRESHOLD && lcp < LONG_SLOT_THRESHOLD {
                lcp = 0;
            }
            let dsa_valid = if lcp == 0 {
                true
            } else {
                slot_caches[chosen_slot].dsa_valid
            };
            let req_seed = pj.job.sampling.seed.unwrap_or_else(|| tick.wrapping_add(1).wrapping_mul(0x9e3779b97f4a7c15));
            let prompt_n = pj.p_ids.len();
            metrics.requests_active.fetch_add(1, Ordering::Relaxed);
            metrics.prompt_tokens.fetch_add(prompt_n as u64, Ordering::Relaxed);
            metrics.prefix_cache_queries.fetch_add(1, Ordering::Relaxed);
            if lcp > 0 {
                metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                metrics.cached_prompt_tokens.fetch_add(lcp as u64, Ordering::Relaxed);
            }
            let rem_toks = prompt_n.saturating_sub(lcp);
            if active.is_empty()
                && !eng.engram_layers.is_empty()
                && !pj.job.want_prompt_logprobs
                && pj.vis_spans.is_empty()
                && !need_exclusive
                && rem_toks >= 10240
                && rem_toks <= 16384
            {
                let plan = vec![(0usize, 7680usize, 1u8), (7680usize, rem_toks - 7680, 2u8)];
                let (cs0, cl0, _) = plan[0];
                if pj.prefetched_engram != Some((lcp + cs0, cl0)) {
                    if prefetched_pending_engram {
                        clear_inflight_engram_synced(&mut eng, &mut comm);
                        for p in &mut pending {
                            p.prefetched_engram = None;
                        }
                    }
                    trigger_inflight_engram(&mut eng, &mut comm, &pj.p_ids, lcp + cs0, cl0);
                }
                prefetched_pending_engram = false;
                inflight = Some(InflightPrefill {
                    pj,
                    slot: chosen_slot,
                    base,
                    ctx_limit: slot_ctx,
                    lcp,
                    plan,
                    plan_idx: 0,
                    dsa_valid,
                    req_seed,
                    t_pre: Instant::now(),
                });
                break;
            }
            if !active.is_empty() && !exclusive && pj.vis_spans.is_empty() && rem_toks > interleave_dec_chunk {
                let eff_enc = interleave_enc_chunk.min(eng.prefill_chunk_sizes(comm.rdma_ptrs().is_some()).0.max(1024)) & !63usize;
                let plan = crate::engine::prefill_chunk_plan(rem_toks, eff_enc.max(1024), interleave_dec_chunk);
                if plan.len() > 1 {
                    let (cs0, cl0, _) = plan[0];
                    if pj.prefetched_engram != Some((lcp + cs0, cl0)) {
                        trigger_inflight_engram(&mut eng, &mut comm, &pj.p_ids, lcp + cs0, cl0);
                    }
                    prefetched_pending_engram = false;
                    inflight = Some(InflightPrefill {
                        pj,
                        slot: chosen_slot,
                        base,
                        ctx_limit,
                        lcp,
                        plan,
                        plan_idx: 0,
                        dsa_valid,
                        req_seed,
                        t_pre: Instant::now(),
                    });
                    break;
                }
            }
            let use_lookahead_prefill = !eng.engram_layers.is_empty()
                && pj.vis_spans.is_empty()
                && rem_toks > 0
                && (pj.prefetched_engram.is_some() || !pending.is_empty());
            if !use_lookahead_prefill && prefetched_pending_engram {
                clear_inflight_engram_synced(&mut eng, &mut comm);
                prefetched_pending_engram = false;
                for p in &mut pending {
                    p.prefetched_engram = None;
                }
            }
            let preserve_active = !active.is_empty();
            let saved_spec = if preserve_active {
                Some(eng.snapshot_spec_state())
            } else {
                None
            };
            let _ = eng.set_kv_slot_synced_dsa(base, ctx_limit, dsa_valid, &mut comm);
            let _ = eng.set_pos_synced_preserve(lcp, 0, preserve_active, &mut comm);
            if lcp > 0 {
                let _ = eng.reset_only_slot_spec_state_synced(chosen_slot, preserve_active, &mut comm);
            }
            let need_vis = pj.vis_spans.iter().any(|&(s, _, l)| s + l > lcp);
            if need_vis {
                if let Err(e) = send_vision_spans(&mut eng, &mut comm, pj.vis_spans.clone(), &pj.vis_bytes) {
                    if let Some(st) = saved_spec {
                        eng.restore_spec_state(st);
                    }
                    slot_caches[chosen_slot].seq.clear();
                    slot_caches[chosen_slot].img_sigs.clear();
                    slot_caches[chosen_slot].dsa_valid = false;
                    metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                    let _ = pj.job.tx.send(ServeEvent::Error(format!("{e}")));
                    continue;
                }
            }
            let t_pre = Instant::now();
            if !eng.engram_layers.is_empty() {
                eng.tok_history.clear();
                eng.tok_history.extend_from_slice(&pj.p_ids[..lcp]);
            }
            let pre_res = if use_lookahead_prefill {
                if !preserve_active {
                    eng.sam_dv_cap = 16;
                    eng.sam_hit_streak = 0;
                    eng.sam_miss_cooldown = 0;
                    eng.last_draft_had_sam_dv = false;
                    eng.last_acc = 0;
                    eng.dspark_blocks = 1;
                    eng.ver_base_ms = eng.ver_base_ms.clamp(13.0f32, 27.0f32);
                    eng.ver_slope_ms = eng.ver_slope_ms.clamp(1.2f32, 6.5f32);
                    eng.platt_a0 = 0.50f32 * eng.global_platt_a0 + 0.50f32 * 1.0f32;
                    eng.platt_b0 = 0.50f32 * eng.global_platt_b0 + 0.50f32 * 0.55f32;
                    eng.platt_a1 = 0.50f32 * eng.global_platt_a1 + 0.50f32 * 1.0f32;
                    eng.platt_b1 = 0.50f32 * eng.global_platt_b1 + 0.50f32 * 0.55f32;
                    eng.platt_apg = 0.50f32 * eng.global_platt_apg + 0.50f32 * 1.0f32;
                    eng.platt_bpg = 0.50f32 * eng.global_platt_bpg + 0.50f32 * 1.65f32;
                    eng.platt_ab2 = 0.50f32 * eng.global_platt_ab2 + 0.50f32 * 1.0f32;
                    eng.platt_bb2 = 0.50f32 * eng.global_platt_bb2 + 0.50f32 * 0.45f32;
                    eng.platt_obs = 0;
                    eng.platt_steps = 0;
                    eng.conf_bias = eng.platt_b0;
                    eng.conf_bias_pg = eng.platt_bpg;
                    eng.conf_bias_b2 = eng.platt_bb2;
                    eng.ema_pos_acc = crate::engine::NEUTRAL_EMA_POS_ACC;
                    eng.ema_pos_obs = 0;
                }
                let (enc_sz, dec_sz) = if !active.is_empty() && !exclusive {
                    let eff_enc = interleave_enc_chunk.min(eng.prefill_chunk_sizes(comm.rdma_ptrs().is_some()).0.max(1024)) & !63usize;
                    (eff_enc.max(1024), interleave_dec_chunk)
                } else {
                    eng.prefill_chunk_sizes(comm.rdma_ptrs().is_some())
                };
                let plan_chunks = crate::engine::prefill_chunk_plan(rem_toks, enc_sz.max(1024), dec_sz);
                let n_chunks = plan_chunks.len();
                let mut res_out: anyhow::Result<i32> = Ok(eng.cfg.bos_token_id);
                for (ci, &(cs, cl, mode)) in plan_chunks.iter().enumerate() {
                    let abs_start = lcp + cs;
                    let chunk = &pj.p_ids[abs_start..abs_start + cl];
                    let is_last = ci + 1 == n_chunks;
                    if ci == 0 {
                        if pj.prefetched_engram == Some((abs_start, cl)) {
                            activate_inflight_engram_synced(&mut eng, &mut comm);
                            prefetched_pending_engram = false;
                        } else {
                            if prefetched_pending_engram {
                                clear_inflight_engram_synced(&mut eng, &mut comm);
                                prefetched_pending_engram = false;
                                for p in &mut pending {
                                    p.prefetched_engram = None;
                                }
                            }
                            if cl > 64 || !pending.is_empty() {
                                trigger_inflight_engram(&mut eng, &mut comm, &pj.p_ids, abs_start, cl);
                                activate_inflight_engram_synced(&mut eng, &mut comm);
                            }
                        }
                    } else {
                        activate_inflight_engram_synced(&mut eng, &mut comm);
                    }
                    if !is_last {
                        let (ncs, ncl, _) = plan_chunks[ci + 1];
                        trigger_inflight_engram(&mut eng, &mut comm, &pj.p_ids, lcp + ncs, ncl);
                    } else {
                        prefetch_pending_front_engram(
                            &mut eng,
                            &mut comm,
                            &mut pending,
                            &active,
                            Some(chosen_slot),
                            &slot_caches,
                            max_slots,
                            slot_ctx,
                            sw_ring,
                            sliding_window,
                            interleave_enc_chunk,
                            interleave_dec_chunk,
                            &mut prefetched_pending_engram,
                        );
                    }
                    if is_last {
                        res_out = if pj.job.sampling.needs_sampling() {
                            comm.broadcast_cmd_i32_vec(14u32, chunk)
                                .map_err(anyhow::Error::from)
                                .and_then(|_| eng.step_batch_last_topk(chunk, &mut comm))
                                .map(|cands| crate::engine::sample_from_candidates(&cands, &[], None, &pj.job.sampling, req_seed))
                        } else {
                            comm.broadcast_cmd_i32_vec(6u32, chunk)
                                .map_err(anyhow::Error::from)
                                .and_then(|_| eng.step_batch_last(chunk, &mut comm))
                        };
                    } else {
                        let step_r = if mode == 2 {
                            comm.broadcast_cmd_i32_vec(26u32, chunk)
                                .map_err(anyhow::Error::from)
                                .and_then(|_| eng.step_batch_no_head_shrink(chunk, &mut comm))
                        } else {
                            let need_mtp = mode == 0;
                            let cmd = if need_mtp { 1u32 } else { 7u32 };
                            comm.broadcast_cmd_i32_vec(cmd, chunk)
                                .map_err(anyhow::Error::from)
                                .and_then(|_| eng.step_batch_no_head(chunk, &mut comm, need_mtp))
                        };
                        if let Err(e) = step_r {
                            res_out = Err(e);
                            break;
                        }
                    }
                }
                if res_out.is_err() {
                    clear_inflight_engram_synced(&mut eng, &mut comm);
                    eng.pending_engram.clear();
                    if eng.engram_host_rank != 0 {
                        let mut c19 = 19u32;
                        let _ = comm.broadcast_u32(&mut c19);
                    }
                    if prefetched_pending_engram {
                        prefetched_pending_engram = false;
                        for p in &mut pending {
                            p.prefetched_engram = None;
                        }
                    }
                }
                res_out
            } else {
                eng.prefill_tokens_sampled(&pj.p_ids[lcp..], &pj.job.sampling, req_seed, &mut comm)
            };
            seed_slot_spec(&mut eng, chosen_slot);
            if let Some(st) = saved_spec {
                eng.restore_spec_state(st);
            } else {
                eng.active_spec_slot = chosen_slot;
            }
            if need_vis {
                let _ = send_vision_spans(&mut eng, &mut comm, Vec::new(), &[]);
            }
            let first_tok = match pre_res {
                Ok(t) => t,
                Err(e) => {
                    slot_caches[chosen_slot].seq.clear();
                    slot_caches[chosen_slot].img_sigs.clear();
                    slot_caches[chosen_slot].dsa_valid = false;
                    metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                    let _ = pj.job.tx.send(ServeEvent::Error(format!("{e}")));
                    continue;
                }
            };
            metrics.ttft_us_sum.fetch_add(t_pre.elapsed().as_micros() as u64, Ordering::Relaxed);
            metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
            let new_pos = eng.pos;
            metrics.kv_pos.store(new_pos as u64, Ordering::Relaxed);
            let (req, done_reason) = build_active_req(
                pj,
                chosen_slot,
                base,
                ctx_limit,
                new_pos,
                lcp,
                first_tok,
                exclusive,
                eng.mtp.is_some(),
                dsa_valid,
                req_seed,
                eos,
                think_close_id,
                &tok,
                &metrics,
            );
            if let Some(reason) = done_reason {
                finish_req(req, reason, &mut slot_caches, slot_ctx, &mut tick, &metrics);
            } else {
                if !active.is_empty() {
                    for r in &mut active {
                        if r.exclusive && r.pos + 64 < slot_ctx {
                            r.exclusive = false;
                            r.ctx_limit = slot_ctx;
                        }
                    }
                }
                active.push(req);
                if preserve_active && rem_toks >= 512 {
                    yielded_for_decode = true;
                    break;
                }
            }
        }

        if prefetched_pending_engram && inflight.is_none() && !yielded_for_decode {
            clear_inflight_engram_synced(&mut eng, &mut comm);
            prefetched_pending_engram = false;
            for p in &mut pending {
                p.prefetched_engram = None;
            }
        }

        if active.is_empty() {
            continue;
        }

        let keep_multi_tail = active.len() == 1
            && active[0].slot != 0
            && active[0].job.max_tokens.saturating_sub(active[0].gen_ids.len()) <= 160
            && !disable_multi_mtp
            && eng.mtp.is_some()
            && active[0].pos + 8 < active[0].ctx_limit;
        if active.len() == 1 && active[0].mtp_synced && !keep_multi_tail {
            let req = &mut active[0];
            if req.slot == 0 && !req.exclusive && inflight.is_none() {
                req.exclusive = true;
                req.ctx_limit = eng.max_ctx;
            }
            eng.switch_active_spec_slot(req.slot);
            if eng.kv_slot_base != req.base || eng.kv_slot_ctx != req.ctx_limit || eng.dsa_slot_valid != req.dsa_valid {
                let _ = eng.set_kv_slot_synced_dsa(req.base, req.ctx_limit, req.dsa_valid, &mut comm);
            }
            if eng.pos != req.pos {
                let _ = eng.set_pos_synced_preserve(req.pos, eng.mtp.as_ref().map(|m| m.last_ctx_row).unwrap_or(0), true, &mut comm);
            }
            if !eng.engram_layers.is_empty() && (eng.tok_history.len() < req.history.len() || eng.tok_history.last() != req.history.last()) {
                eng.tok_history.clear();
                eng.tok_history.extend_from_slice(&req.history);
            }
            let res = eng.step_speculative_sampled(
                &req.history,
                &req.pred_ids,
                &req.gen_ids,
                req.cycle_start,
                req.next_tok,
                &req.job.sampling,
                req.seed,
                &mut comm,
            );
            req.history.push(req.next_tok);
            req.pos = eng.pos;
            metrics.kv_pos.store(req.pos as u64, Ordering::Relaxed);
            let mut done_reason: Option<&'static str> = None;
            match res {
                Ok(accepted) => {
                    let drafted = eng.last_draft_len.saturating_sub(1);
                    if drafted > 0 {
                        let acc_draft = accepted.len().saturating_sub(1);
                        metrics.spec_drafted.fetch_add(drafted as u64, Ordering::Relaxed);
                        metrics.spec_accepted.fetch_add(acc_draft as u64, Ordering::Relaxed);
                        metrics.spec_rounds.fetch_add(1, Ordering::Relaxed);
                    }
                    let last = *accepted.last().unwrap_or(&eos);
                    let ign_eos = req.job.ignore_eos;
                    let think_budget = if !req.job.enable_thinking || ign_eos {
                        usize::MAX
                    } else if let Some(b) = req.job.thinking_budget {
                        b.max(1)
                    } else if req.job.max_tokens >= 256 {
                        (req.job.max_tokens * 3) / 4
                    } else {
                        usize::MAX
                    };
                    for &a in &accepted[..accepted.len().saturating_sub(1)] {
                        if (!ign_eos && a == eos) || req.gen_ids.len() >= req.job.max_tokens || req.job.tx.is_closed() {
                            done_reason = Some(if (!ign_eos && a == eos) || req.job.tx.is_closed() { "stop" } else { "length" });
                            break;
                        }
                        let mut skip_emit = false;
                        if think_close_id == Some(a) {
                            if !req.closed_think {
                                req.closed_think = true;
                                req.cycle_start = req.gen_ids.len() + 1;
                            } else {
                                req.extra_think_closes = req.extra_think_closes.saturating_add(1);
                                skip_emit = true;
                            }
                        }
                        req.gen_ids.push(a as u32);
                        metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                        req.history.push(a);
                        if !skip_emit {
                            if let Ok(Some(delta)) = req.dec_stream.step(a as u32) {
                                if !delta.is_empty() && req.job.tx.send(ServeEvent::Token(delta)).is_err() {
                                    done_reason = Some("stop");
                                    break;
                                }
                            }
                        } else if req.extra_think_closes >= 2 {
                            done_reason = Some("stop");
                            break;
                        }
                    }
                    if done_reason.is_none() {
                        if !req.closed_think && req.gen_ids.len() >= think_budget {
                            if let Some(tc_id) = think_close_id {
                                req.closed_think = true;
                                req.cycle_start = req.gen_ids.len() + 1;
                                req.gen_ids.push(tc_id as u32);
                                metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                                if let Ok(Some(delta)) = req.dec_stream.step(tc_id as u32) {
                                    if !delta.is_empty() {
                                        let _ = req.job.tx.send(ServeEvent::Token(delta));
                                    }
                                }
                                eng.last_acc = 0;
                                req.next_tok = tc_id;
                            }
                        } else if !ign_eos && rad_http::detect_degenerate_cycle(&req.gen_ids[req.cycle_start..]) {
                            if !req.closed_think {
                                if let Some(tc_id) = think_close_id {
                                    req.closed_think = true;
                                    req.cycle_start = req.gen_ids.len() + 1;
                                    req.gen_ids.push(tc_id as u32);
                                    metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                                    if let Ok(Some(delta)) = req.dec_stream.step(tc_id as u32) {
                                        if !delta.is_empty() {
                                            let _ = req.job.tx.send(ServeEvent::Token(delta));
                                        }
                                    }
                                    eng.last_acc = 0;
                                    req.next_tok = tc_id;
                                } else {
                                    done_reason = Some("stop");
                                }
                            } else {
                                done_reason = Some("stop");
                            }
                        } else if (!ign_eos && last == eos) || req.job.tx.is_closed() {
                            done_reason = Some("stop");
                        } else if req.gen_ids.len() >= req.job.max_tokens || req.pos + 1 >= req.ctx_limit {
                            done_reason = Some("length");
                        } else {
                            let mut skip_emit = false;
                            if think_close_id == Some(last) {
                                if !req.closed_think {
                                    req.closed_think = true;
                                    req.cycle_start = req.gen_ids.len() + 1;
                                } else {
                                    req.extra_think_closes = req.extra_think_closes.saturating_add(1);
                                    skip_emit = true;
                                }
                            }
                            req.gen_ids.push(last as u32);
                            metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                            if !skip_emit {
                                if let Ok(Some(delta)) = req.dec_stream.step(last as u32) {
                                    if !delta.is_empty() && req.job.tx.send(ServeEvent::Token(delta)).is_err() {
                                        done_reason = Some("stop");
                                    }
                                }
                            } else if req.extra_think_closes >= 2 {
                                done_reason = Some("stop");
                            }
                            req.next_tok = last;
                            if done_reason.is_none() && req.gen_ids.len() >= req.job.max_tokens {
                                done_reason = Some("length");
                            }
                        }
                    }
                }
                Err(e) => {
                    let _ = req.job.tx.send(ServeEvent::Error(format!("{e}")));
                    done_reason = Some("stop");
                }
            }
            if let Some(reason) = done_reason {
                let req = active.remove(0);
                finish_req(req, reason, &mut slot_caches, slot_ctx, &mut tick, &metrics);
            }
            continue;
        }

        let m = active.len();
        let step_ctx = if m == 1 && active[0].exclusive {
            active[0].ctx_limit
        } else {
            slot_ctx
        };
        let can_multi_mtp = !disable_multi_mtp
            && eng.mtp.is_some()
            && active.iter().all(|r| r.mtp_synced && r.pos + 8 < r.ctx_limit);
        if can_multi_mtp {
            let blk = eng.cfg.text_config.dspark_block_size.max(2).min(8);
            let default_k = (blk + 1).min(6);
            let env_multi_k = crate::engine::tune_multi_k_ver();
            let k_ver = env_multi_k.unwrap_or(default_k).clamp(2, blk + 1);
            let bases: Vec<i32> = active.iter().map(|r| r.base as i32).collect();
            let poss: Vec<i32> = active.iter().map(|r| r.pos as i32).collect();
            let mut pre_ngrams: Vec<Option<Vec<i32>>> = Vec::with_capacity(m);
            let mut all_ng = true;
            let sam_lim_u = if m <= 4 { 24usize } else { 12usize };
            for r in active.iter() {
                let ng = prediction_draft(&r.pred_ids, &r.history, r.next_tok, sam_lim_u)
                    .filter(|v| v.len() >= 5)
                    .or_else(|| {
                        eng.probe_slot_sam_streak_mlen(r.slot, &r.history, r.next_tok, sam_lim_u, false)
                            .filter(|(v, mlen, dv)| (*dv && v.len() >= 5) || (*mlen >= 10 && v.len() >= 6))
                            .map(|(v, _, _)| v)
                    });
                if ng.is_none() {
                    all_ng = false;
                }
                pre_ngrams.push(ng);
            }
            let any_sampled = active.iter().any(|r| r.job.sampling.needs_sampling());
            let t_mdraft = Instant::now();
            let has_ng: Vec<bool> = pre_ngrams.iter().map(|ng| ng.is_some()).collect();
            let dspark_idx: Vec<usize> = (0..m).filter(|&u| pre_ngrams[u].is_none()).collect();
            let mut full_l_pg: Vec<Vec<f32>> = vec![Vec::new(); m];
            let (mut drafts, mut _q_dists): (Vec<Vec<i32>>, Vec<Vec<Vec<(i32, f32)>>>) = if all_ng {
                (
                    pre_ngrams.into_iter().map(|ng| ng.unwrap()).collect(),
                    vec![Vec::new(); m],
                )
            } else if any_sampled {
                let anchors: Vec<i32> = dspark_idx.iter().map(|&u| active[u].next_tok).collect();
                let sub_bases: Vec<i32> = dspark_idx.iter().map(|&u| bases[u]).collect();
                let sub_poss: Vec<i32> = dspark_idx.iter().map(|&u| poss[u]).collect();
                let user_params: Vec<SamplingParams> = dspark_idx.iter().map(|&u| active[u].job.sampling.clone()).collect();
                let user_seeds: Vec<u64> = dspark_idx.iter().map(|&u| active[u].seed).collect();
                let draft_res = eng.draft_dspark_multi_sampled_synced(
                    &anchors,
                    &sub_bases,
                    &sub_poss,
                    &user_params,
                    &user_seeds,
                    step_ctx,
                    k_ver - 1,
                    &mut comm,
                );
                let (d_sub, q_sub) = match draft_res {
                    Ok(res) => res,
                    Err(e) => {
                        let msg = format!("{e}");
                        for req in active.drain(..) {
                            let _ = req.job.tx.send(ServeEvent::Error(msg.clone()));
                            metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                        }
                        continue;
                    }
                };
                let mut d_full: Vec<Vec<i32>> = pre_ngrams.into_iter().map(|ng| ng.unwrap_or_default()).collect();
                let mut q_full: Vec<Vec<Vec<(i32, f32)>>> = vec![Vec::new(); m];
                let old_p = std::mem::take(&mut eng.last_multi_p_acc);
                let old_l = std::mem::take(&mut eng.last_multi_logits);
                let mut full_p = vec![Vec::new(); m];
                let mut full_l = vec![Vec::new(); m];
                for (si, &u) in dspark_idx.iter().enumerate() {
                    if let Some(v) = d_sub.get(si) {
                        d_full[u] = v.clone();
                    }
                    if let Some(q) = q_sub.get(si) {
                        q_full[u] = q.clone();
                    }
                    if let Some(p) = old_p.get(si) {
                        full_p[u] = p.clone();
                    }
                    if let Some(l) = old_l.get(si) {
                        full_l[u] = l.clone();
                    }
                }
                eng.last_multi_p_acc = full_p;
                eng.last_multi_logits = full_l;
                (d_full, q_full)
            } else {
                let anchors: Vec<i32> = dspark_idx.iter().map(|&u| active[u].next_tok).collect();
                let sub_bases: Vec<i32> = dspark_idx.iter().map(|&u| bases[u]).collect();
                let sub_poss: Vec<i32> = dspark_idx.iter().map(|&u| poss[u]).collect();
                eng.multi_histories.resize_with(dspark_idx.len(), Vec::new);
                eng.multi_histories.truncate(dspark_idx.len());
                let ring_on = comm.rdma_ring_active();
                let sp_cap_toks = (512usize.saturating_sub(4 + dspark_idx.len() * 28)) / 4;
                let mut sp_used_toks = 0usize;
                for (si, &u) in dspark_idx.iter().enumerate() {
                    let r = &active[u];
                    let su = (r.base / step_ctx.max(1)).min(crate::engine::MAX_KV_SLOTS - 1);
                    let dup = dspark_idx[..si].iter().any(|&pu| (active[pu].base / step_ctx.max(1)).min(crate::engine::MAX_KV_SLOTS - 1) == su);
                    let tail_keep = if ring_on && !dup {
                        let cur_len = r.pos.max(r.history.len());
                        if let Some(delta) = eng.sam_sp_slots.get(su).and_then(|s| s.can_apply_delta(&r.history, cur_len, sp_cap_toks.saturating_sub(sp_used_toks))) {
                            sp_used_toks += delta;
                            (delta + 32).min(771)
                        } else {
                            771usize
                        }
                    } else {
                        771usize
                    };
                    let st = r.history.len().saturating_sub(tail_keep);
                    let dst = &mut eng.multi_histories[si];
                    dst.clear();
                    dst.extend_from_slice(&r.history[st..]);
                }
                let draft_res = eng.draft_dspark_multi_synced(&anchors, &sub_bases, &sub_poss, step_ctx, k_ver - 1, false, &mut comm);
                let d_sub = match draft_res {
                    Ok(d) => d,
                    Err(e) => {
                        let msg = format!("{e}");
                        for req in active.drain(..) {
                            let _ = req.job.tx.send(ServeEvent::Error(msg.clone()));
                            metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                        }
                        continue;
                    }
                };
                let mut d_full: Vec<Vec<i32>> = pre_ngrams.into_iter().map(|ng| ng.unwrap_or_default()).collect();
                let old_p = std::mem::take(&mut eng.last_multi_p_acc);
                let old_l = std::mem::take(&mut eng.last_multi_logits);
                let mut full_p = vec![Vec::new(); m];
                let mut full_l = vec![Vec::new(); m];
                for (si, &u) in dspark_idx.iter().enumerate() {
                    if let Some(v) = d_sub.get(si) {
                        d_full[u] = v.clone();
                    }
                    if let Some(p) = old_p.get(si) {
                        full_p[u] = p.clone();
                    }
                    if let Some(l) = old_l.get(si) {
                        full_l[u] = l.clone();
                    }
                }
                static MULTI_B2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let multi_b2 = *MULTI_B2.get_or_init(|| {
                    std::env::var("RAD_MULTI_B2")
                        .map(|v| v != "0" && v.to_lowercase() != "false")
                        .unwrap_or(true)
                });
                if multi_b2
                    && m >= 1
                    && m <= 4
                    && !dspark_idx.is_empty()
                    && dspark_idx.len() <= 4
                    && k_ver == blk + 1
                    && crate::engine::dspark_pos_shift() == 0
                    && env_multi_k.is_none()
                {
                    let mdraft_b1_ms = t_mdraft.elapsed().as_secs_f32() * 1000.0;
                    let cur_max_pos = poss.iter().copied().max().unwrap_or(0).max(0) as usize;
                    let topk_n = eng.cfg.text_config.index_topk;
                    let dsa_mode = if topk_n == 0 || cur_max_pos + 1 <= topk_n {
                        0
                    } else if cur_max_pos + 1 <= topk_n * 2 {
                        1
                    } else {
                        2
                    };
                    let min_rem = active
                        .iter()
                        .map(|r| r.job.max_tokens.saturating_sub(r.gen_ids.len()).max(1))
                        .min()
                        .unwrap_or(1)
                        .max(1);
                    let lag_w_for = |rem_u: usize| -> f32 {
                        ((rem_u as f32) / (min_rem as f32)).clamp(1.0f32, 3.5f32).powf(1.25f32)
                    };
                    let mut cur_e_w = 0.0f32;
                    for u in 0..m {
                        let rem_u = active[u].job.max_tokens.saturating_sub(active[u].gen_ids.len()).max(1);
                        let mut pc = 1.0f32;
                        let mut ee = 1.0f32;
                        if !has_ng[u] {
                            for &p in &full_p[u] {
                                pc *= p.clamp(0.05f32, 0.99f32);
                                ee += pc;
                            }
                        } else {
                            for _ in 0..d_full[u].len().saturating_sub(1) {
                                pc *= 0.90f32;
                                ee += pc;
                            }
                        }
                        cur_e_w += ee * lag_w_for(rem_u);
                    }
                    let mut b2_cands: Vec<(f32, f32, usize)> = Vec::with_capacity(dspark_idx.len());
                    for &u in &dspark_idx {
                        let r = &active[u];
                        let rem_u = r.job.max_tokens.saturating_sub(r.gen_ids.len()).max(1);
                        if r.pos + 2 * blk + 2 >= r.ctx_limit || rem_u <= blk + 1 {
                            continue;
                        }
                        if d_full[u].len() != blk + 1 || full_p[u].len() != blk {
                            continue;
                        }
                        if *d_full[u].last().unwrap() == eos {
                            continue;
                        }
                        let mut r1_u = 1.0f32;
                        for &p in &full_p[u] {
                            r1_u *= p.clamp(0.05f32, 0.99f32);
                        }
                        let p_blk_u = r1_u.powf(1.0f32 / (blk as f32));
                        let is_straggler = rem_u * 4 >= min_rem * 5;
                        let b2_ok = if dsa_mode == 2 {
                            (r1_u >= 0.30f32 && p_blk_u >= 0.75f32)
                                || (is_straggler && r1_u >= 0.28f32 && p_blk_u >= 0.74f32)
                        } else {
                            (r1_u >= 0.36f32 && p_blk_u >= 0.78f32)
                                || (is_straggler && r1_u >= 0.28f32 && p_blk_u >= 0.74f32)
                        };
                        if b2_ok {
                            let lag_w_b2 = lag_w_for(rem_u);
                            let mut p2_acc = 1.0f32;
                            let mut b2_terms = 0.0f32;
                            let max_b2_u = rem_u.saturating_sub(blk + 1).min(blk);
                            for _ in 0..max_b2_u {
                                b2_terms += p2_acc;
                                p2_acc *= p_blk_u;
                            }
                            let marg_e = r1_u * b2_terms * lag_w_b2;
                            b2_cands.push((marg_e, r1_u * lag_w_b2, u));
                        }
                    }
                    b2_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                    b2_cands.truncate(4);
                    let any_straggler_b2 = b2_cands.iter().any(|&(_, _, u)| {
                        let ru = active[u].job.max_tokens.saturating_sub(active[u].gen_ids.len()).max(1);
                        ru * 4 >= min_rem * 5
                    });
                    let b2_e_w: f32 = b2_cands.iter().map(|&(me, _, _)| me).sum();
                    let cur_m: usize = d_full.iter().map(|v| v.len()).sum();
                    let extra_rows = b2_cands.len() * blk;
                    let est_ver = eng.est_ver_ms_batch_dsa(cur_m, m, dsa_mode);
                    let t_cur = (mdraft_b1_ms.max(1.0f32) + est_ver).max(1.0f32);
                    let b2_ver_delta = (eng.est_ver_ms_batch_dsa(cur_m + extra_rows, m, dsa_mode) - est_ver).max(0.5f32);
                    let dt_b2 = eng.multi_draft_b2_ms_ema.max(5.0f32) + b2_ver_delta;
                    let b2_thresh = if dsa_mode == 2 {
                        if any_straggler_b2 { 0.98f32 } else { 1.00f32 }
                    } else if any_straggler_b2 {
                        0.99f32
                    } else {
                        1.02f32
                    };
                    if !b2_cands.is_empty() && (cur_e_w + b2_e_w) / (t_cur + dt_b2) > (cur_e_w / t_cur) * b2_thresh {
                        let b2_idx: Vec<usize> = b2_cands.into_iter().map(|(_, _, u)| u).collect();
                        if !eng.engram_layers.is_empty() {
                            let mut wflat = Vec::with_capacity(b2_idx.len() * 4);
                            for &u in &b2_idx {
                                let dlen = d_full[u].len();
                                let h = &active[u].history;
                                let hl = h.len();
                                let idx = dlen - 1;
                                for back in 0..4usize {
                                    let tok_v = if idx >= back {
                                        d_full[u][idx - back]
                                    } else {
                                        let hb = back - idx;
                                        if hl >= hb { h[hl - hb] } else { -1 }
                                    };
                                    wflat.push(tok_v);
                                }
                            }
                            if eng.engram_host_rank == 0 {
                                eng.warm_engram_flat(&wflat);
                            } else {
                                let _ = comm.broadcast_cmd_i32_vec(27u32, &wflat);
                            }
                        }
                        let b2_anchors: Vec<i32> = b2_idx.iter().map(|&u| *d_full[u].last().unwrap()).collect();
                        let b2_bases: Vec<i32> = b2_idx.iter().map(|&u| bases[u]).collect();
                        let b2_poss: Vec<i32> = b2_idx.iter().map(|&u| poss[u] + blk as i32).collect();
                        eng.multi_histories.resize_with(b2_idx.len(), Vec::new);
                        eng.multi_histories.truncate(b2_idx.len());
                        let b2_hist_keep = if comm.rdma_ring_active() { 4usize } else { 768usize };
                        for (bi, &u) in b2_idx.iter().enumerate() {
                            let r = &active[u];
                            let st = r.history.len().saturating_sub(b2_hist_keep);
                            let dst = &mut eng.multi_histories[bi];
                            dst.clear();
                            dst.extend_from_slice(&r.history[st..]);
                            dst.extend_from_slice(&d_full[u][..blk]);
                        }
                        let g_b2_before = eng.total_graph_count();
                        let t_b2 = Instant::now();
                        match eng.draft_dspark_multi_synced(&b2_anchors, &b2_bases, &b2_poss, step_ctx, blk, true, &mut comm) {
                            Ok(d_b2) => {
                                let b2_el_ms = t_b2.elapsed().as_secs_f32() * 1000.0;
                                if eng.total_graph_count() == g_b2_before && b2_el_ms > 0.5f32 && b2_el_ms < 40.0f32 {
                                    eng.multi_draft_b2_ms_ema = (0.80f32 * eng.multi_draft_b2_ms_ema + 0.20f32 * b2_el_ms).clamp(4.0f32, 20.0f32);
                                }
                                let b2_l = std::mem::take(&mut eng.last_multi_logits);
                                for (bi, &u) in b2_idx.iter().enumerate() {
                                    if let Some(v2) = d_b2.get(bi) {
                                        if v2.len() > 1 {
                                            d_full[u].extend_from_slice(&v2[1..]);
                                        }
                                    }
                                    if let Some(l2) = b2_l.get(bi) {
                                        let cb_b2 = eng.slot_spec.get(active[u].slot).map(|s| s.conf_bias_b2).unwrap_or(eng.conf_bias_b2);
                                        for &z in l2 {
                                            let p2 = ((1.0f32 / (1.0f32 + (-(z + cb_b2)).exp())) * 0.90f32).clamp(0.05f32, 0.96f32);
                                            full_p[u].push(p2);
                                        }
                                        full_l_pg[u] = l2.clone();
                                    }
                                }
                            }
                            Err(e) => {
                                let msg = format!("{e}");
                                for req in active.drain(..) {
                                    let _ = req.job.tx.send(ServeEvent::Error(msg.clone()));
                                    metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                                }
                                continue;
                            }
                        }
                    }
                }
                eng.last_multi_p_acc = full_p;
                eng.last_multi_logits = full_l;
                (d_full, vec![Vec::new(); m])
            };
            let mdraft_ms = t_mdraft.elapsed().as_secs_f32() * 1000.0;
            let cur_max_pos = poss.iter().copied().max().unwrap_or(0).max(0) as usize;
            let topk_n = eng.cfg.text_config.index_topk;
            eng.last_multi_dsa_mode = if topk_n == 0 || cur_max_pos + 1 <= topk_n {
                0
            } else if cur_max_pos + 1 <= topk_n * 2 {
                1
            } else {
                2
            };
            if !all_ng && crate::engine::tune_multi_k_ver().is_none() && m >= 1 {
                let hists: Vec<&[i32]> = active.iter().map(|r| r.history.as_slice()).collect();
                let slots: Vec<usize> = active.iter().map(|r| r.slot).collect();
                let any_obs = active
                    .iter()
                    .any(|r| eng.slot_spec.get(r.slot).map(|s| s.ema_pos_obs >= 8).unwrap_or(false));
                let rem_toks: Vec<usize> = active
                    .iter()
                    .map(|r| {
                        let rem_u = r.job.max_tokens.saturating_sub(r.gen_ids.len()).max(1);
                        if !any_obs {
                            return rem_u;
                        }
                        let mean_acc = eng
                            .slot_spec
                            .get(r.slot)
                            .filter(|s| s.ema_pos_obs >= 8)
                            .map(|s| {
                                let mut pc = 1.0f32;
                                let mut acc = 1.0f32;
                                for &p in &s.ema_pos_acc[..8] {
                                    pc *= p.clamp(0.05f32, 0.98f32);
                                    acc += pc;
                                }
                                acc
                            })
                            .unwrap_or(2.5f32);
                        let eff_rem = ((rem_u as f32) / mean_acc.clamp(1.0f32, 6.0f32)).ceil() as usize;
                        eff_rem.max(rem_u.min(k_ver)).min(rem_u).max(1)
                    })
                    .collect();
                eng.plan_multi_knapsack(&mut drafts, &mut _q_dists, &hists, &slots, &has_ng, &rem_toks, k_ver, mdraft_ms);
            } else {
                let mut lims: Vec<usize> = (0..m)
                    .map(|u| {
                        let rem = active[u].job.max_tokens.saturating_sub(active[u].gen_ids.len()).max(1);
                        k_ver.min(rem).min(drafts[u].len().max(1))
                    })
                    .collect();
                if m <= 3 {
                    let max_lims: Vec<usize> = (0..m)
                        .map(|u| {
                            let ctx_rem = active[u].ctx_limit.saturating_sub(active[u].pos + 1).max(1);
                            k_ver.min(drafts[u].len().max(1)).min(ctx_rem)
                        })
                        .collect();
                    let mut sum_l: usize = lims.iter().sum();
                    if sum_l < 4 && max_lims.iter().sum::<usize>() >= 4 {
                        while sum_l < 4 {
                            let mut progressed = false;
                            for u in 0..m {
                                if sum_l >= 4 {
                                    break;
                                }
                                if lims[u] < max_lims[u] {
                                    lims[u] += 1;
                                    sum_l += 1;
                                    progressed = true;
                                }
                            }
                            if !progressed {
                                break;
                            }
                        }
                    }
                }
                for u in 0..m {
                    drafts[u].truncate(lims[u]);
                    _q_dists[u].truncate(drafts[u].len().saturating_sub(1));
                }
            }
            let mut ver_lens = Vec::with_capacity(m);
            let mut tot_ver = 0usize;
            for u in 0..m {
                let ku = drafts[u].len().max(1);
                ver_lens.push(ku);
                tot_ver += ku;
            }
            const PREWARMED_MULTI_MS: [usize; 16] = [4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 44, 48];
            if tot_ver >= 4 && !PREWARMED_MULTI_MS.contains(&tot_ver) {
                if let Some(target) = PREWARMED_MULTI_MS.iter().rev().copied().find(|&b| b <= tot_ver && b >= m) {
                    while tot_ver > target {
                        let mut drop_u: Option<usize> = None;
                        let mut best_key = (usize::MAX, 0usize);
                        for u in 0..m {
                            if ver_lens[u] > 1 {
                                let rem_u = active[u].job.max_tokens.saturating_sub(active[u].gen_ids.len()).max(1);
                                let key = (rem_u, usize::MAX - ver_lens[u]);
                                if key < best_key {
                                    best_key = key;
                                    drop_u = Some(u);
                                }
                            }
                        }
                        let Some(u) = drop_u else {
                            break;
                        };
                        ver_lens[u] -= 1;
                        drafts[u].truncate(ver_lens[u]);
                        _q_dists[u].truncate(ver_lens[u].saturating_sub(1));
                        tot_ver -= 1;
                    }
                }
            }
            let pack_order: Vec<usize> = if m == 4 {
                let h0 = ((tot_ver + 1) / 2) as isize;
                let splits: [[usize; 4]; 3] = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]];
                let mut best = splits[0];
                let mut best_diff = ((ver_lens[best[0]] + ver_lens[best[1]]) as isize - h0).abs();
                for cand in splits.iter().skip(1) {
                    let diff = ((ver_lens[cand[0]] + ver_lens[cand[1]]) as isize - h0).abs();
                    if diff < best_diff {
                        best_diff = diff;
                        best = *cand;
                    }
                }
                if (tot_ver & 1) == 1 {
                    let rev_sum = tot_ver - (ver_lens[best[0]] + ver_lens[best[1]]);
                    if (rev_sum as isize - h0).abs() < best_diff {
                        best = [best[2], best[3], best[0], best[1]];
                    }
                }
                best.to_vec()
            } else {
                (0..m).collect()
            };
            let mut ver_offs = vec![0usize; m];
            let mut cur_off = 0usize;
            for &u in &pack_order {
                ver_offs[u] = cur_off;
                cur_off += ver_lens[u];
            }
            let mut ver_toks = Vec::with_capacity(tot_ver);
            let mut ver_bases = Vec::with_capacity(tot_ver);
            let mut ver_pos = Vec::with_capacity(tot_ver);
            let mut ver_ctx: Vec<[i32; 4]> = Vec::with_capacity(tot_ver);
            for &u in &pack_order {
                let h = &active[u].history;
                let hl = h.len();
                let ku = ver_lens[u];
                for j in 0..ku {
                    let mut c = [-1i32; 4];
                    for back in 0..4usize {
                        c[back] = if back <= j {
                            drafts[u][j - back]
                        } else {
                            let h_back = back - j;
                            if hl >= h_back { h[hl - h_back] } else { -1 }
                        };
                    }
                    ver_ctx.push(c);
                    ver_toks.push(drafts[u][j]);
                    ver_bases.push(bases[u]);
                    ver_pos.push(poss[u] + j as i32);
                }
            }
            eng.multi_engram_ctx = ver_ctx;
            let mg_before = eng.total_graph_count();
            let t_mver = Instant::now();
            let preds: Vec<i32> = if any_sampled {
                match eng.step_multi_topk_synced(&ver_toks, &ver_bases, &ver_pos, step_ctx, &mut comm) {
                    Ok(rows) => {
                        let mut sampled = vec![eos; tot_ver];
                        for (u, r) in active.iter().enumerate() {
                            let tail = if r.cycle_start <= r.gen_ids.len() { &r.gen_ids[r.cycle_start..] } else { &r.gen_ids };
                            let mut rolling: Vec<u32> = tail.iter().copied().collect();
                            let off = ver_offs[u];
                            let ku = ver_lens[u];
                            for j in 0..ku {
                                let step_ban = rad_http::detect_loop_next_token(&rolling).map(|t| t as i32);
                                let step_seed = r.seed.wrapping_add((r.pos + j) as u64);
                                let p_dist = build_sampling_dist(&rows[off + j], &rolling, step_ban, &r.job.sampling);
                                if j + 1 < ku {
                                    let (ok, picked) = verify_coupled_gumbel_token(&p_dist, drafts[u][j + 1], step_seed);
                                    sampled[off + j] = picked;
                                    rolling.push(picked as u32);
                                    if !ok {
                                        break;
                                    }
                                } else {
                                    let bonus = sample_from_dist(&p_dist, step_seed);
                                    sampled[off + j] = bonus;
                                    rolling.push(bonus as u32);
                                }
                            }
                        }
                        sampled
                    }
                    Err(e) => {
                        let msg = format!("{e}");
                        for req in active.drain(..) {
                            let _ = req.job.tx.send(ServeEvent::Error(msg.clone()));
                            metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                        }
                        continue;
                    }
                }
            } else {
                match eng.step_multi_synced(&ver_toks, &ver_bases, &ver_pos, step_ctx, &mut comm) {
                    Ok(p) => p,
                    Err(e) => {
                        let msg = format!("{e}");
                        for req in active.drain(..) {
                            let _ = req.job.tx.send(ServeEvent::Error(msg.clone()));
                            metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                        }
                        continue;
                    }
                }
            };
            let ver_el_ms = t_mver.elapsed().as_secs_f32() * 1000.0;
            if eng.total_graph_count() == mg_before {
                eng.observe_verify_ms_batch(tot_ver, m, ver_el_ms);
            }
            let mut max_pos = 0usize;
            let mut done_list: Vec<(usize, &'static str)> = Vec::new();
            let mut hfd_batch: Vec<i32> = Vec::new();
            let mut tot_drafted = 0u64;
            let mut tot_accepted = 0u64;
            for (u, r) in active.iter_mut().enumerate() {
                let off = ver_offs[u];
                let ku = ver_lens[u];
                let rem_emit = r.job.max_tokens.saturating_sub(r.gen_ids.len()).max(1);
                let acc_lim = ku.min(rem_emit);
                let mut n_acc = 1usize;
                let ign_eos = r.job.ignore_eos;
                let think_budget = if !r.job.enable_thinking || ign_eos {
                    usize::MAX
                } else if let Some(b) = r.job.thinking_budget {
                    b.max(1)
                } else if r.job.max_tokens >= 256 {
                    (r.job.max_tokens * 3) / 4
                } else {
                    usize::MAX
                };
                for j in 0..(acc_lim - 1) {
                    let p = preds[off + j];
                    if !ign_eos && p == eos {
                        break;
                    }
                    if p == drafts[u][j + 1] {
                        n_acc += 1;
                    } else {
                        break;
                    }
                }
                let last_pred = preds[off + n_acc - 1];
                if !any_sampled && !has_ng[u] {
                    if let Some(logits) = eng.last_multi_logits.get(u).cloned() {
                        if !logits.is_empty() && ku > 1 {
                            eng.observe_platt_conf_slot(r.slot, &logits, (ku - 1).min(blk), n_acc);
                        }
                    }
                    if ku > 1 {
                        eng.observe_pos_acc_slot(r.slot, ku - 1, n_acc);
                    }
                    if !full_l_pg[u].is_empty() && ku > blk + 1 && n_acc >= blk + 1 {
                        eng.observe_platt_conf_b2_slot(r.slot, &full_l_pg[u], blk, ku - 1, n_acc);
                    }
                }
                if !any_sampled && !has_ng[u] && n_acc < ku {
                    let mi_m = n_acc - 1;
                    let pt = drafts[u][mi_m];
                    let dt = drafts[u][mi_m + 1];
                    let hfd_s = (r.base / step_ctx.max(1)).min(crate::engine::MAX_KV_SLOTS - 1);
                    hfd_batch.extend_from_slice(&[hfd_s as i32, pt, last_pred, dt]);
                    eng.hfd_update_miss(hfd_s, pt, last_pred, dt);
                }
                tot_drafted += (ku - 1) as u64;
                tot_accepted += (n_acc - 1) as u64;
                for j in 0..n_acc {
                    r.history.push(drafts[u][j]);
                }
                r.pos += n_acc;
                if r.pos > max_pos {
                    max_pos = r.pos;
                }
                let mut done_reason: Option<&'static str> = None;
                for &a in &drafts[u][1..n_acc] {
                    if (!ign_eos && a == eos) || r.gen_ids.len() >= r.job.max_tokens || r.job.tx.is_closed() {
                        done_reason = Some(if (!ign_eos && a == eos) || r.job.tx.is_closed() { "stop" } else { "length" });
                        break;
                    }
                    if think_close_id == Some(a) && !r.closed_think {
                        r.closed_think = true;
                        r.cycle_start = r.gen_ids.len() + 1;
                    }
                    r.gen_ids.push(a as u32);
                    metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                    if let Ok(Some(delta)) = r.dec_stream.step(a as u32) {
                        if !delta.is_empty() && r.job.tx.send(ServeEvent::Token(delta)).is_err() {
                            done_reason = Some("stop");
                            break;
                        }
                    }
                }
                if done_reason.is_none() {
                    if !r.closed_think && r.gen_ids.len() >= think_budget {
                        if let Some(tc_id) = think_close_id {
                            r.closed_think = true;
                            r.cycle_start = r.gen_ids.len() + 1;
                            r.gen_ids.push(tc_id as u32);
                            metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                            if let Ok(Some(delta)) = r.dec_stream.step(tc_id as u32) {
                                if !delta.is_empty() {
                                    let _ = r.job.tx.send(ServeEvent::Token(delta));
                                }
                            }
                            r.next_tok = tc_id;
                        }
                    } else if !ign_eos && rad_http::detect_degenerate_cycle(&r.gen_ids[r.cycle_start..]) {
                        if !r.closed_think {
                            if let Some(tc_id) = think_close_id {
                                r.closed_think = true;
                                r.cycle_start = r.gen_ids.len() + 1;
                                r.gen_ids.push(tc_id as u32);
                                metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                                if let Ok(Some(delta)) = r.dec_stream.step(tc_id as u32) {
                                    if !delta.is_empty() {
                                        let _ = r.job.tx.send(ServeEvent::Token(delta));
                                    }
                                }
                                r.next_tok = tc_id;
                            } else {
                                done_reason = Some("stop");
                            }
                        } else {
                            done_reason = Some("stop");
                        }
                    } else if (!ign_eos && last_pred == eos) || r.job.tx.is_closed() {
                        done_reason = Some("stop");
                    } else if r.gen_ids.len() >= r.job.max_tokens || r.pos + 1 >= r.ctx_limit {
                        done_reason = Some("length");
                    } else {
                        if think_close_id == Some(last_pred) && !r.closed_think {
                            r.closed_think = true;
                            r.cycle_start = r.gen_ids.len() + 1;
                        }
                        r.gen_ids.push(last_pred as u32);
                        metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                        if let Ok(Some(delta)) = r.dec_stream.step(last_pred as u32) {
                            if !delta.is_empty() && r.job.tx.send(ServeEvent::Token(delta)).is_err() {
                                done_reason = Some("stop");
                            }
                        }
                        r.next_tok = last_pred;
                        if done_reason.is_none() && r.gen_ids.len() >= r.job.max_tokens {
                            done_reason = Some("length");
                        }
                    }
                }
                if let Some(reason) = done_reason {
                    done_list.push((u, reason));
                }
            }
            if !hfd_batch.is_empty() {
                let _ = comm.broadcast_cmd_i32_vec(24u32, &hfd_batch);
            }
            if crate::engine::tune_trace_spec() {
                println!(
                    "[mspec] m={m} tot_ver={tot_ver} lens={ver_lens:?} acc={tot_accepted}/{tot_drafted} draft_ms={mdraft_ms:.1} ver_ms={ver_el_ms:.1} vb={:.1} vs={:.2} bs={:.2}",
                    eng.ver_base_ms,
                    eng.ver_slope_ms,
                    eng.batch_scale
                );
            }
            metrics.spec_drafted.fetch_add(tot_drafted, Ordering::Relaxed);
            metrics.spec_accepted.fetch_add(tot_accepted, Ordering::Relaxed);
            metrics.spec_rounds.fetch_add(1, Ordering::Relaxed);
            metrics.kv_pos.store(max_pos as u64, Ordering::Relaxed);
            for &(idx, reason) in done_list.iter().rev() {
                let req = active.remove(idx);
                finish_req(req, reason, &mut slot_caches, slot_ctx, &mut tick, &metrics);
            }
            if !eng.engram_layers.is_empty() && !active.is_empty() {
                let mut wflat = Vec::with_capacity(active.len() * 4);
                for r in &active {
                    let hl = r.history.len();
                    wflat.push(r.next_tok);
                    wflat.push(if hl >= 1 { r.history[hl - 1] } else { -1 });
                    wflat.push(if hl >= 2 { r.history[hl - 2] } else { -1 });
                    wflat.push(if hl >= 3 { r.history[hl - 3] } else { -1 });
                }
                if eng.engram_host_rank == 0 {
                    eng.warm_engram_flat(&wflat);
                } else {
                    let _ = comm.broadcast_cmd_i32_vec(27u32, &wflat);
                }
            }
            continue;
        }

        let mut step_toks = Vec::with_capacity(m);
        let mut step_bases = Vec::with_capacity(m);
        let mut step_pos = Vec::with_capacity(m);
        let mut step_ctx_e: Vec<[i32; 4]> = Vec::with_capacity(m);
        let has_mtp = eng.mtp.is_some();
        for r in &mut active {
            r.mtp_synced = has_mtp && r.mtp_synced;
            let hl = r.history.len();
            let c1 = if hl >= 1 { r.history[hl - 1] } else { -1 };
            let c2 = if hl >= 2 { r.history[hl - 2] } else { -1 };
            let c3 = if hl >= 3 { r.history[hl - 3] } else { -1 };
            step_ctx_e.push([r.next_tok, c1, c2, c3]);
            step_toks.push(r.next_tok);
            step_bases.push(r.base as i32);
            step_pos.push(r.pos as i32);
        }
        eng.multi_engram_ctx = step_ctx_e;
        let preds = match eng.step_multi_synced(&step_toks, &step_bases, &step_pos, step_ctx, &mut comm) {
            Ok(p) => p,
            Err(e) => {
                let msg = format!("{e}");
                for req in active.drain(..) {
                    let _ = req.job.tx.send(ServeEvent::Error(msg.clone()));
                    metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                }
                continue;
            }
        };
        let mut max_pos = 0usize;
        let mut done_list: Vec<(usize, &'static str)> = Vec::new();
        for (i, r) in active.iter_mut().enumerate() {
            r.history.push(r.next_tok);
            r.pos += 1;
            if r.pos > max_pos {
                max_pos = r.pos;
            }
            let pred = preds[i];
            let ign_eos = r.job.ignore_eos;
            if (!ign_eos && pred == eos) || r.job.tx.is_closed() {
                done_list.push((i, "stop"));
                continue;
            }
            if r.gen_ids.len() >= r.job.max_tokens || r.pos + 1 >= r.ctx_limit {
                done_list.push((i, "length"));
                continue;
            }
            if think_close_id == Some(pred) && !r.closed_think {
                r.closed_think = true;
                r.cycle_start = r.gen_ids.len() + 1;
            }
            r.gen_ids.push(pred as u32);
            metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
            if let Ok(Some(delta)) = r.dec_stream.step(pred as u32) {
                if !delta.is_empty() && r.job.tx.send(ServeEvent::Token(delta)).is_err() {
                    done_list.push((i, "stop"));
                    continue;
                }
            }
            if !ign_eos && rad_http::detect_degenerate_cycle(&r.gen_ids[r.cycle_start..]) {
                if !r.closed_think {
                    if let Some(tc_id) = think_close_id {
                        r.closed_think = true;
                        r.cycle_start = r.gen_ids.len() + 1;
                        r.gen_ids.push(tc_id as u32);
                        metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                        if let Ok(Some(delta)) = r.dec_stream.step(tc_id as u32) {
                            if !delta.is_empty() {
                                let _ = r.job.tx.send(ServeEvent::Token(delta));
                            }
                        }
                        r.next_tok = tc_id;
                        continue;
                    }
                }
                done_list.push((i, "stop"));
                continue;
            }
            r.next_tok = pred;
            if r.gen_ids.len() >= r.job.max_tokens {
                done_list.push((i, "length"));
            }
        }
        metrics.kv_pos.store(max_pos as u64, Ordering::Relaxed);
        for &(idx, reason) in done_list.iter().rev() {
            let req = active.remove(idx);
            finish_req(req, reason, &mut slot_caches, slot_ctx, &mut tick, &metrics);
        }
    }
    let mut quit = 99u32;
    let _ = comm.broadcast_u32(&mut quit);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{sample_from_candidates, SamplingParams};

    #[test]
    fn solo_long_lcp0_always_uses_slot0_even_when_other_slots_unused() {
        let lcps = [0, 0, 0, 0, 0, 0, 0, 0];
        let lens = [12000, 10500, 10300, 12100, 2100, 0, 0, 0];
        let lus = [1, 2, 3, 4, 5, 0, 0, 0];
        let busy = [false; 8];
        let chosen = pick_slot_for_job_inner(39605, &lcps, &lens, &lus, &busy, true);
        assert_eq!(chosen, Some(0));
    }

    #[test]
    fn short_background_request_does_not_evict_long_slot0_cache() {
        let lcps = [0, 0, 0, 0, 0, 0, 0, 0];
        let lens = [40500, 3000, 0, 0, 0, 0, 0, 0];
        let lus = [1, 2, 0, 0, 0, 0, 0, 0];
        let busy = [false; 8];
        let chosen = pick_slot_for_job_inner(3098, &lcps, &lens, &lus, &busy, true);
        assert_eq!(chosen, Some(2));
    }

    #[test]
    fn interleaved_cybara_turns_keep_slot0_prefix_hit() {
        let busy = [false; 8];
        let lens = [40500, 3098, 2673, 0, 0, 0, 0, 0];
        let lus = [10, 11, 12, 0, 0, 0, 0, 0];
        let lcps_hit = [40482, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(pick_slot_for_job_inner(41135, &lcps_hit, &lens, &lus, &busy, true), Some(0));
        let lcps_miss = [0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(pick_slot_for_job_inner(40766, &lcps_miss, &lens, &lus, &busy, true), Some(0));
        assert_eq!(pick_slot_for_job_inner(2800, &lcps_miss, &lens, &lus, &busy, true), Some(3));
    }

    #[test]
    fn sampling_and_anti_loop_guard_break_repetition() {
        let cands = vec![(12.0f32, 42i32), (10.5f32, 99i32), (8.0f32, 7i32)];
        let greedy = SamplingParams::default();
        assert_eq!(sample_from_candidates(&cands, &[], None, &greedy, 1), 42);
        assert_eq!(sample_from_candidates(&cands, &[], Some(42), &greedy, 1), 99);
        let pen = SamplingParams {
            repetition_penalty: 1.5,
            ..Default::default()
        };
        assert_eq!(sample_from_candidates(&cands, &[42, 42, 42], None, &pen, 1), 99);
        let temp = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            ..Default::default()
        };
        let a = sample_from_candidates(&cands, &[], None, &temp, 12345);
        let b = sample_from_candidates(&cands, &[], None, &temp, 12345);
        assert_eq!(a, b);
        assert!(matches!(a, 42 | 99 | 7));
    }

    #[test]
    fn ring_wraparound_invalidates_stale_prefix_lcp() {
        assert_eq!(valid_ring_lcp(22, 187_807, 4096, 2048), 0);
        assert_eq!(valid_ring_lcp(40_482, 40_500, 4096, 2048), 40_482);
        assert_eq!(valid_ring_lcp(22, 3_500, 4096, 2048), 22);
        assert_eq!(valid_ring_lcp(185_759, 187_807, 4096, 2048), 185_759);
        assert_eq!(valid_ring_lcp(185_758, 187_807, 4096, 2048), 0);
    }

    #[test]
    fn prefill_chunk_never_wraps_sw_slot_ring() {
        let max_safe = crate::engine::SW_SLOT_RING.saturating_sub(256);
        assert!(4096 <= max_safe);
        assert!(max_safe + 128 < crate::engine::SW_SLOT_RING);
        let max_dec_safe = SW_DEC_SLOT_RING.saturating_sub(256);
        assert!(4096 <= max_dec_safe);
        assert!(max_dec_safe + 128 < SW_DEC_SLOT_RING);
        let max_enc_safe = crate::engine::ENC_SCRATCH_RING.saturating_sub(256);
        assert!(crate::engine::MAX_BATCH <= max_enc_safe);
        assert!(max_enc_safe + 128 < crate::engine::ENC_SCRATCH_RING);
    }
}
