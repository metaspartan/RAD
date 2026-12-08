use crate::engine::{Dsv41Engine, MAX_BATCH, SW_SLOT_RING};
use crate::mtp::ngram_draft_cfg;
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
    last_used: u64,
}

impl SlotCache {
    fn new() -> Self {
        Self {
            seq: Vec::new(),
            img_sigs: Vec::new(),
            last_used: 0,
        }
    }
}

struct PreparedJob {
    job: ServeJob,
    p_ids: Vec<i32>,
    vis_spans: Vec<(usize, usize, usize)>,
    img_sigs: Vec<(usize, usize, u64)>,
    vis_bytes: Vec<u8>,
}

struct ActiveReq<'a> {
    slot: usize,
    base: usize,
    ctx_limit: usize,
    pos: usize,
    mtp_synced: bool,
    exclusive: bool,
    job: ServeJob,
    prompt_n: usize,
    cached_n: usize,
    history: Vec<i32>,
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
    p_ids: &[i32],
    new_img_sigs: &[(usize, usize, u64)],
) -> usize {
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
    if cached_seq.len() > SW_SLOT_RING && lcp.saturating_sub(128) + SW_SLOT_RING < cached_seq.len() {
        return 0;
    }
    lcp
}

fn prepare_job(job: ServeJob, tok: &Tokenizer, eng: &Dsv41Engine, metrics: &RadMetrics) -> Option<PreparedJob> {
    if job.tx.is_closed() {
        return None;
    }
    let enc = match tok.encode(job.prompt.as_str(), false) {
        Ok(e) => e,
        Err(e) => {
            let _ = job.tx.send(ServeEvent::Error(format!("{e}")));
            return None;
        }
    };
    let raw_ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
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
    Some(PreparedJob {
        job,
        p_ids,
        vis_spans,
        img_sigs,
        vis_bytes,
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
        }
    }
    if req.slot < slot_caches.len() {
        slot_caches[req.slot].seq = req.history;
        slot_caches[req.slot].img_sigs = req.img_sigs;
        slot_caches[req.slot].last_used = *tick;
    }
    let _ = req.job.tx.send(ServeEvent::Done {
        prompt_n: req.prompt_n,
        cached_n: req.cached_n,
        pred_n: req.gen_ids.len(),
        finish_reason,
    });
}

fn pick_slot_for_job(
    pj: &PreparedJob,
    busy: &[bool],
    slot_caches: &[SlotCache],
    solo_start: bool,
) -> Option<usize> {
    let mut best_slot = None;
    let mut best_lcp = 0usize;
    let mut best_lru = u64::MAX;
    for (s, &is_busy) in busy.iter().enumerate() {
        if is_busy {
            continue;
        }
        let lcp = compute_lcp(&slot_caches[s].seq, &slot_caches[s].img_sigs, &pj.p_ids, &pj.img_sigs);
        if best_slot.is_none()
            || lcp > best_lcp
            || (lcp == best_lcp && ((solo_start && lcp == 0 && s == 0) || (lcp == 0 && slot_caches[s].last_used < best_lru)))
        {
            best_slot = Some(s);
            best_lcp = lcp;
            best_lru = slot_caches[s].last_used;
        }
    }
    best_slot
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
    if first_tok == eos || pj.job.max_tokens == 0 || pj.job.tx.is_closed() {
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
        job: pj.job,
        prompt_n,
        cached_n: lcp,
        history: pj.p_ids,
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

pub fn run_scheduler_loop(
    mut eng: Dsv41Engine,
    mut comm: Tp2Comm,
    tok: Tokenizer,
    metrics: Arc<RadMetrics>,
    mut job_rx: mpsc::UnboundedReceiver<ServeJob>,
) {
    let eos = eng.cfg.eos_token_id;
    let think_close_id = tok.token_to_id("</think>").map(|id| id as i32);
    let slot_ctx = if !eng.engram_layers.is_empty() {
        eng.max_ctx
    } else if eng.max_ctx >= 65536 {
        (eng.max_ctx / 8).min(65536)
    } else if eng.max_ctx >= 16384 {
        8192usize
    } else if eng.max_ctx >= 8192 {
        4096usize
    } else {
        eng.max_ctx
    };
    let max_slots = if !eng.engram_layers.is_empty() {
        1usize
    } else {
        (eng.max_ctx / slot_ctx).clamp(1, 8)
    };
    let env_multi_k: Option<usize> = std::env::var("RAD_MULTI_MTP_K").ok().and_then(|s| s.parse().ok());
    let disable_multi_mtp = std::env::var("RAD_NO_MULTI_MTP").map(|v| v == "1").unwrap_or(false);
    let mut slot_caches: Vec<SlotCache> = (0..max_slots).map(|_| SlotCache::new()).collect();
    let mut pending: VecDeque<PreparedJob> = VecDeque::new();
    let mut active: Vec<ActiveReq<'_>> = Vec::new();
    let mut tick = 0u64;

    loop {
        if active.is_empty() && pending.is_empty() {
            let Some(job) = job_rx.blocking_recv() else {
                break;
            };
            metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
            if let Some(pj) = prepare_job(job, &tok, &eng, &metrics) {
                pending.push_back(pj);
            }
            if max_slots > 1 {
                std::thread::sleep(Duration::from_millis(1));
                while let Ok(job) = job_rx.try_recv() {
                    metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
                    if let Some(pj) = prepare_job(job, &tok, &eng, &metrics) {
                        pending.push_back(pj);
                    }
                }
                if pending.len() >= 2 && pending.len() < max_slots {
                    let mut extra = 0u8;
                    while extra < 3 && pending.len() < max_slots {
                        let before = pending.len();
                        std::thread::sleep(Duration::from_millis(1));
                        while let Ok(job) = job_rx.try_recv() {
                            metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
                            if let Some(pj) = prepare_job(job, &tok, &eng, &metrics) {
                                pending.push_back(pj);
                            }
                        }
                        if pending.len() == before {
                            break;
                        }
                        extra += 1;
                    }
                }
            }
        }
        while let Ok(job) = job_rx.try_recv() {
            metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
            if let Some(pj) = prepare_job(job, &tok, &eng, &metrics) {
                pending.push_back(pj);
            }
        }

        while !pending.is_empty() {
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

            if !need_exclusive && pending.len() >= 2 && free_slots >= 2 && eng.engram_layers.is_empty() {
                let mut batch: Vec<(PreparedJob, usize, usize, usize)> = Vec::new();
                let mut total_toks = 0usize;
                let max_pack_toks = 2048usize.min(MAX_BATCH);
                while let Some(front) = pending.front() {
                    if batch.len() >= free_slots
                        || !front.vis_spans.is_empty()
                        || front.p_ids.len() + 64 >= slot_ctx
                    {
                        break;
                    }
                    let Some(chosen) = pick_slot_for_job(front, &busy, &slot_caches, false) else {
                        break;
                    };
                    let raw_lcp = compute_lcp(&slot_caches[chosen].seq, &slot_caches[chosen].img_sigs, &front.p_ids, &front.img_sigs);
                    let lcp = raw_lcp.min(slot_ctx.saturating_sub(2));
                    let rem = front.p_ids.len().saturating_sub(lcp).max(1);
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
                            flat_toks.push(tid);
                            flat_bases.push(*base as i32);
                            flat_pos.push((*lcp + k) as i32);
                        }
                        last_idx.push((flat_toks.len() - 1) as i32);
                    }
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
                continue;
            }
            let solo_start = active.is_empty() && pending.is_empty();
            let chosen_slot = if need_exclusive {
                0usize
            } else {
                pick_slot_for_job(&pj, &busy, &slot_caches, solo_start).unwrap_or(0)
            };
            let exclusive = need_exclusive || (solo_start && chosen_slot == 0);
            let ctx_limit = if exclusive { eng.max_ctx } else { slot_ctx };
            let base = chosen_slot * slot_ctx;
            let raw_lcp = compute_lcp(
                &slot_caches[chosen_slot].seq,
                &slot_caches[chosen_slot].img_sigs,
                &pj.p_ids,
                &pj.img_sigs,
            );
            let lcp = raw_lcp.min(ctx_limit.saturating_sub(2));
            let prompt_n = pj.p_ids.len();
            metrics.requests_active.fetch_add(1, Ordering::Relaxed);
            metrics.prompt_tokens.fetch_add(prompt_n as u64, Ordering::Relaxed);
            metrics.prefix_cache_queries.fetch_add(1, Ordering::Relaxed);
            if lcp > 0 {
                metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                metrics.cached_prompt_tokens.fetch_add(lcp as u64, Ordering::Relaxed);
            }
            let _ = eng.set_kv_slot_synced(base, ctx_limit, &mut comm);
            let _ = eng.set_pos_synced(lcp, 0, &mut comm);
            let need_vis = pj.vis_spans.iter().any(|&(s, _, l)| s + l > lcp);
            if need_vis {
                if let Err(e) = send_vision_spans(&mut eng, &mut comm, pj.vis_spans.clone(), &pj.vis_bytes) {
                    slot_caches[chosen_slot].seq.clear();
                    slot_caches[chosen_slot].img_sigs.clear();
                    metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                    let _ = pj.job.tx.send(ServeEvent::Error(format!("{e}")));
                    continue;
                }
            }
            let t_pre = Instant::now();
            let pre_res = eng.prefill_tokens(&pj.p_ids[lcp..], &mut comm);
            if need_vis {
                let _ = send_vision_spans(&mut eng, &mut comm, Vec::new(), &[]);
            }
            let first_tok = match pre_res {
                Ok(t) => t,
                Err(e) => {
                    slot_caches[chosen_slot].seq.clear();
                    slot_caches[chosen_slot].img_sigs.clear();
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
            }
        }

        if active.is_empty() {
            continue;
        }

        if active.len() == 1 && active[0].slot == 0 && active[0].mtp_synced {
            let req = &mut active[0];
            if !req.exclusive {
                req.exclusive = true;
                req.ctx_limit = eng.max_ctx;
            }
            if eng.kv_slot_base != 0 || eng.kv_slot_ctx != req.ctx_limit {
                let _ = eng.set_kv_slot_synced(0, req.ctx_limit, &mut comm);
            }
            if eng.pos != req.pos {
                let _ = eng.set_pos_synced(req.pos, eng.mtp.as_ref().map(|m| m.last_ctx_row).unwrap_or(0), &mut comm);
            }
            let res = eng.step_speculative(&req.history, req.next_tok, &mut comm);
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
                    for &a in &accepted[..accepted.len().saturating_sub(1)] {
                        if a == eos || req.gen_ids.len() >= req.job.max_tokens || req.job.tx.is_closed() {
                            done_reason = Some(if a == eos || req.job.tx.is_closed() { "stop" } else { "length" });
                            break;
                        }
                        if think_close_id == Some(a) && !req.closed_think {
                            req.closed_think = true;
                            req.cycle_start = req.gen_ids.len() + 1;
                        }
                        req.gen_ids.push(a as u32);
                        metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                        req.history.push(a);
                        if let Ok(Some(delta)) = req.dec_stream.step(a as u32) {
                            if !delta.is_empty() && req.job.tx.send(ServeEvent::Token(delta)).is_err() {
                                done_reason = Some("stop");
                                break;
                            }
                        }
                    }
                    if done_reason.is_none() {
                        if rad_http::detect_degenerate_cycle(&req.gen_ids[req.cycle_start..]) {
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
                                    req.next_tok = tc_id;
                                } else {
                                    done_reason = Some("stop");
                                }
                            } else {
                                done_reason = Some("stop");
                            }
                        } else if last == eos || req.job.tx.is_closed() {
                            done_reason = Some("stop");
                        } else if req.gen_ids.len() >= req.job.max_tokens || req.pos + 1 >= req.ctx_limit {
                            done_reason = Some("length");
                        } else {
                            if think_close_id == Some(last) && !req.closed_think {
                                req.closed_think = true;
                                req.cycle_start = req.gen_ids.len() + 1;
                            }
                            req.gen_ids.push(last as u32);
                            metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                            if let Ok(Some(delta)) = req.dec_stream.step(last as u32) {
                                if !delta.is_empty() && req.job.tx.send(ServeEvent::Token(delta)).is_err() {
                                    done_reason = Some("stop");
                                }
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
            && eng.engram_layers.is_empty()
            && active.iter().all(|r| r.mtp_synced && r.pos + 8 < r.ctx_limit);
        if can_multi_mtp {
            let blk = eng.cfg.text_config.dspark_block_size.max(2).min(8);
            let default_k = if m <= 4 {
                (blk + 1).min(6)
            } else {
                (blk + 1).min(4)
            };
            let k_ver = env_multi_k.unwrap_or(default_k).clamp(2, blk + 1);
            let bases: Vec<i32> = active.iter().map(|r| r.base as i32).collect();
            let poss: Vec<i32> = active.iter().map(|r| r.pos as i32).collect();
            let mut pre_ngrams: Vec<Option<Vec<i32>>> = Vec::with_capacity(m);
            let mut all_ng = true;
            for r in active.iter() {
                let ng = ngram_draft_cfg(&r.history, r.next_tok, k_ver, false).filter(|v| v.len() >= k_ver);
                if ng.is_none() {
                    all_ng = false;
                }
                pre_ngrams.push(ng);
            }
            let drafts = if all_ng {
                pre_ngrams.into_iter().map(|ng| ng.unwrap()[..k_ver].to_vec()).collect()
            } else {
                let anchors: Vec<i32> = active.iter().map(|r| r.next_tok).collect();
                let draft_res = eng.draft_dspark_multi_synced(&anchors, &bases, &poss, step_ctx, k_ver - 1, &mut comm);
                let mut d = match draft_res {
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
                for (u, ng) in pre_ngrams.into_iter().enumerate() {
                    if let Some(v) = ng {
                        d[u] = v[..k_ver].to_vec();
                    } else {
                        d[u].truncate(k_ver);
                    }
                }
                d
            };
            let mut ver_toks = Vec::with_capacity(m * k_ver);
            let mut ver_bases = Vec::with_capacity(m * k_ver);
            let mut ver_pos = Vec::with_capacity(m * k_ver);
            for u in 0..m {
                for j in 0..k_ver {
                    ver_toks.push(drafts[u][j]);
                    ver_bases.push(bases[u]);
                    ver_pos.push(poss[u] + j as i32);
                }
            }
            let preds = match eng.step_multi_synced(&ver_toks, &ver_bases, &ver_pos, step_ctx, &mut comm) {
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
            let mut tot_drafted = 0u64;
            let mut tot_accepted = 0u64;
            for (u, r) in active.iter_mut().enumerate() {
                let rem_emit = r.job.max_tokens.saturating_sub(r.gen_ids.len()).max(1);
                let acc_lim = k_ver.min(rem_emit);
                let mut n_acc = 1usize;
                for j in 0..(acc_lim - 1) {
                    let p = preds[u * k_ver + j];
                    if p == eos {
                        break;
                    }
                    if p == drafts[u][j + 1] {
                        n_acc += 1;
                    } else {
                        break;
                    }
                }
                let last_pred = preds[u * k_ver + n_acc - 1];
                tot_drafted += (k_ver - 1) as u64;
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
                    if a == eos || r.gen_ids.len() >= r.job.max_tokens || r.job.tx.is_closed() {
                        done_reason = Some(if a == eos || r.job.tx.is_closed() { "stop" } else { "length" });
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
                    if rad_http::detect_degenerate_cycle(&r.gen_ids[r.cycle_start..]) {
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
                    } else if last_pred == eos || r.job.tx.is_closed() {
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
            metrics.spec_drafted.fetch_add(tot_drafted, Ordering::Relaxed);
            metrics.spec_accepted.fetch_add(tot_accepted, Ordering::Relaxed);
            metrics.spec_rounds.fetch_add(1, Ordering::Relaxed);
            metrics.kv_pos.store(max_pos as u64, Ordering::Relaxed);
            for &(idx, reason) in done_list.iter().rev() {
                let req = active.remove(idx);
                finish_req(req, reason, &mut slot_caches, slot_ctx, &mut tick, &metrics);
            }
            continue;
        }

        let mut step_toks = Vec::with_capacity(m);
        let mut step_bases = Vec::with_capacity(m);
        let mut step_pos = Vec::with_capacity(m);
        let has_mtp = eng.mtp.is_some();
        for r in &mut active {
            r.mtp_synced = has_mtp && r.mtp_synced;
            step_toks.push(r.next_tok);
            step_bases.push(r.base as i32);
            step_pos.push(r.pos as i32);
        }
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
            if pred == eos || r.job.tx.is_closed() {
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
            if rad_http::detect_degenerate_cycle(&r.gen_ids[r.cycle_start..]) {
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
