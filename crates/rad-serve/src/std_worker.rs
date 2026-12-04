use rad_core::{ArchKind, QwenMtpDrafter, StandardLlm, SuffixIndex, UBTreeDrafter};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use crate::grammar::{sample_from_logits, JsonGrammarState, VocabGrammarTable};
use crate::metrics::Metrics;
use crate::types::{ChatMessage, GenEvent, GenJob};

pub(crate) fn format_prompt_for_arch(
    arch: ArchKind,
    messages: &[ChatMessage],
    thinking: bool,
) -> String {
    match arch {
        ArchKind::Inkling2 => crate::prompt::format_prompt(messages, thinking),
        ArchKind::Lfm => {
            let mut out = String::from("<|startoftext|>");
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut Vec::new());
                out.push_str("<|im_start|>");
                out.push_str(&m.role);
                out.push('\n');
                out.push_str(&text);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
            if thinking {
                out.push_str("<think>");
            } else {
                out.push_str("<think></think>");
            }
            out
        }
        ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Qwen2 | ArchKind::Phi4 | ArchKind::Olmo | ArchKind::MiniMax | ArchKind::Ernie5 | ArchKind::Bonsai => {
            let mut out = String::new();
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut Vec::new());
                out.push_str("<|im_start|>");
                out.push_str(&m.role);
                out.push('\n');
                out.push_str(&text);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
            if !thinking && matches!(arch, ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Bonsai) {
                out.push_str("<think>\n\n</think>\n\n");
            }
            out
        }
        ArchKind::GlmDsa | ArchKind::Glm5Next => {
            let mut out = String::from("[gMASK]<sop>");
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut Vec::new());
                out.push_str("<|");
                out.push_str(&m.role);
                out.push_str("|>\n");
                out.push_str(&text);
            }
            out.push_str("<|assistant|>\n");
            if !thinking {
                out.push_str("<think></think>");
            }
            out
        }
        ArchKind::Llama | ArchKind::Llama4 | ArchKind::Mistral | ArchKind::Mixtral | ArchKind::DeepSeek | ArchKind::Glm4 | ArchKind::GptOss | ArchKind::Cohere => {
            let mut out = String::from("<|begin_of_text|>");
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut Vec::new());
                out.push_str("<|start_header_id|>");
                out.push_str(&m.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&text);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            out
        }
        ArchKind::Gemma => {
            let mut out = String::from("<bos>");
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut Vec::new());
                let role = if m.role == "assistant" { "model" } else { "user" };
                out.push_str("<start_of_turn>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&text);
                out.push_str("<end_of_turn>\n");
            }
            out.push_str("<start_of_turn>model\n");
            out
        }
    }
}

struct StdActiveSlot {
    seq: usize,
    job: GenJob,
    cur_tok: i32,
    emitted: usize,
    greedy: bool,
    ubtree_synced: bool,
    mtp_synced: bool,
    suffix: Option<SuffixIndex>,
    grammar: Option<JsonGrammarState>,
    recent: Vec<i32>,
    started_at: Instant,
}

pub(crate) fn run_standard_worker(
    mut engine: StandardLlm,
    mut ubtree: Option<UBTreeDrafter>,
    ubtree_nodes: usize,
    mut mtp: Option<QwenMtpDrafter>,
    mtp_depth: usize,
    vocab_grammar: Arc<VocabGrammarTable>,
    metrics: Arc<Metrics>,
    mut rx: mpsc::UnboundedReceiver<GenJob>,
) {
    let want_seqs = std::env::var("RAD_STD_MAX_SEQS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 16);
    let suffix_enabled = ubtree.is_none()
        && mtp.is_none()
        && engine.supports_suffix_spec()
        && std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true);
    let max_seqs = engine.enable_multi(want_seqs).unwrap_or(1);
    let mut free_seqs: Vec<usize> = (0..max_seqs).rev().collect();
    let mut active: Vec<StdActiveSlot> = Vec::new();
    let mut pending: Vec<GenJob> = Vec::new();

    loop {
        if active.is_empty() && pending.is_empty() {
            match rx.blocking_recv() {
                Some(job) => pending.push(job),
                None => break,
            }
        }
        while let Ok(job) = rx.try_recv() {
            pending.push(job);
        }

        while !pending.is_empty() && !free_seqs.is_empty() {
            let mut job = pending.remove(0);
            let prompt_n = job.prompt_ids.len();
            if prompt_n == 0 || prompt_n >= engine.max_ctx {
                let _ = job.tx.send(GenEvent::Error(format!(
                    "prompt length {prompt_n} out of range (max_ctx={})",
                    engine.max_ctx
                )));
                continue;
            }
            let seq = free_seqs.pop().unwrap();
            let tp = Instant::now();
            let greedy = job.sampling.is_greedy() && !job.json_grammar;
            let mut grammar = if job.json_grammar {
                Some(JsonGrammarState::new_json())
            } else {
                None
            };
            let mut ubtree_synced = false;
            let mut mtp_synced = false;
            let mut cur_tok = if seq == 0 && greedy && active.is_empty() && ubtree.is_some() {
                let dr = ubtree.as_mut().unwrap();
                dr.reset();
                match engine.prefill_with_capture(&job.prompt_ids, &dr.target_layer_ids) {
                    Ok((t, feats)) => {
                        if dr.inject_context(&feats, 0, prompt_n).is_ok() {
                            dr.index_prompt(&job.prompt_ids, t);
                            ubtree_synced = true;
                        }
                        t
                    }
                    Err(e) => {
                        let _ = job.tx.send(GenEvent::Error(format!("prefill error: {e}")));
                        engine.reset_seq(seq);
                        free_seqs.push(seq);
                        continue;
                    }
                }
            } else if seq == 0 && !job.json_grammar && active.is_empty() && mtp.is_some() {
                let md = mtp.as_mut().unwrap();
                match engine.prefill_for_mtp(&job.prompt_ids) {
                    Ok((t_arg, d_hid)) => {
                        let first = if greedy {
                            t_arg
                        } else if (job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                            let sd = job.sampling.seed;
                            job.sampling.seed = sd.wrapping_add(1);
                            engine
                                .sample_last_logits_gpu(
                                    job.sampling.temperature,
                                    job.sampling.top_k as i32,
                                    job.sampling.top_p,
                                    job.sampling.min_p,
                                    sd,
                                )
                                .unwrap_or(t_arg)
                        } else if let Ok(logits) = engine.copy_logits() {
                            sample_from_logits(&logits, &[], &mut job.sampling)
                        } else {
                            t_arg
                        };
                        if md.prefill_from_target(&mut engine, &job.prompt_ids, first, &d_hid).is_ok() {
                            mtp_synced = true;
                        }
                        first
                    }
                    Err(e) => {
                        let _ = job.tx.send(GenEvent::Error(format!("prefill error: {e}")));
                        engine.reset_seq(seq);
                        free_seqs.push(seq);
                        continue;
                    }
                }
            } else {
                match engine.prefill_seq(seq, &job.prompt_ids) {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = job.tx.send(GenEvent::Error(format!("prefill error: {e}")));
                        engine.reset_seq(seq);
                        free_seqs.push(seq);
                        continue;
                    }
                }
            };
            if !greedy && !mtp_synced {
                if grammar.is_none() && (job.sampling.repetition_penalty - 1.0).abs() < 1e-4 && seq == 0 {
                    let sd = job.sampling.seed;
                    job.sampling.seed = sd.wrapping_add(1);
                    if let Ok(st) = engine.sample_last_logits_gpu(
                        job.sampling.temperature,
                        job.sampling.top_k as i32,
                        job.sampling.top_p,
                        job.sampling.min_p,
                        sd,
                    ) {
                        cur_tok = st;
                    }
                } else if let Ok(logits) = engine.copy_logits() {
                    if let Some(ref mut g) = grammar {
                        cur_tok = vocab_grammar.select_best_token(&logits, g);
                    } else {
                        cur_tok = sample_from_logits(&logits, &[], &mut job.sampling);
                    }
                }
            }
            let pp_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let _ = job.tx.send(GenEvent::Prefill { prompt_n, cached_n: 0, pp_ms });
            metrics.prompt_tokens_total.fetch_add(prompt_n as u64, Ordering::Relaxed);
            let suffix = if suffix_enabled && grammar.is_none() {
                let mut si = SuffixIndex::new();
                si.index_prompt(&job.prompt_ids);
                si.push(cur_tok);
                Some(si)
            } else {
                None
            };
            active.push(StdActiveSlot {
                seq,
                job,
                cur_tok,
                emitted: 0,
                greedy,
                ubtree_synced,
                mtp_synced,
                suffix,
                grammar,
                recent: Vec::new(),
                started_at: Instant::now(),
            });
        }

        if active.is_empty() {
            continue;
        }

        let mut keep: Vec<StdActiveSlot> = Vec::with_capacity(active.len());
        for mut slot in active.drain(..) {
            if engine.is_eos(slot.cur_tok) {
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "stop", pred_n: slot.emitted, dec_ms });
                engine.reset_seq(slot.seq);
                free_seqs.push(slot.seq);
                continue;
            }
            if slot.job.tx.send(GenEvent::Token(slot.cur_tok as u32)).is_err() {
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                engine.reset_seq(slot.seq);
                free_seqs.push(slot.seq);
                continue;
            }
            slot.recent.push(slot.cur_tok);
            slot.emitted += 1;
            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
            if slot.grammar.as_ref().map(|g| g.is_complete()).unwrap_or(false) {
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "stop", pred_n: slot.emitted, dec_ms });
                engine.reset_seq(slot.seq);
                free_seqs.push(slot.seq);
                continue;
            }
            if slot.emitted >= slot.job.max_tokens || engine.seq_pos(slot.seq) >= engine.max_ctx - 1 {
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "length", pred_n: slot.emitted, dec_ms });
                engine.reset_seq(slot.seq);
                free_seqs.push(slot.seq);
                continue;
            }
            keep.push(slot);
        }
        active = keep;

        if active.is_empty() {
            continue;
        }

        if active.len() == 1 && active[0].seq == 0 && active[0].ubtree_synced && ubtree.is_some() && pending.is_empty() {
            let dr = ubtree.as_mut().unwrap();
            let slot = &mut active[0];
            let n_nodes = if ubtree_nodes >= 2 { ubtree_nodes } else { dr.default_tree_nodes };
            let avail_ctx = engine.max_ctx.saturating_sub(engine.pos + 2);
            if avail_ctx >= 4 && slot.emitted + 1 < slot.job.max_tokens {
                let eff_nodes = n_nodes.min(avail_ctx);
                let step_res = (|| -> anyhow::Result<(Vec<i32>, Vec<i32>, i32)> {
                    let prop = if let Some(sp) = dr.propose_suffix(slot.cur_tok, eff_nodes.max(17) - 1) {
                        sp
                    } else {
                        dr.draft_tree(slot.cur_tok, &mut engine, eff_nodes)?
                    };
                    let pos0 = engine.pos;
                    let preds = engine.verify_ubtree(
                        &prop.tokens,
                        &prop.parents,
                        &prop.depths,
                        &prop.anc,
                        &dr.target_layer_ids,
                    )?;
                    let mut path: Vec<i32> = Vec::with_capacity(dr.block_size.max(prop.tokens.len()));
                    let mut extra: Vec<i32> = Vec::with_capacity(dr.block_size.max(prop.tokens.len()));
                    let mut cur = 0usize;
                    path.push(0);
                    let last_pred;
                    loop {
                        let pred = preds[cur];
                        if engine.is_eos(pred) {
                            last_pred = pred;
                            break;
                        }
                        if slot.emitted + extra.len() + 1 >= slot.job.max_tokens
                            || pos0 + path.len() + 1 >= engine.max_ctx
                        {
                            last_pred = pred;
                            break;
                        }
                        if let Some(ch) = (1..prop.tokens.len()).find(|&c| prop.parents[c] == cur as i32 && prop.tokens[c] == pred) {
                            path.push(ch as i32);
                            extra.push(prop.tokens[ch]);
                            cur = ch;
                        } else {
                            last_pred = pred;
                            break;
                        }
                    }
                    engine.commit_ubtree_async(&path)?;
                    dr.inject_accepted_path_dev(&engine, &path, pos0)?;
                    dr.observe_tokens(&extra);
                    dr.observe_tokens(&[last_pred]);
                    engine.sync_stream();
                    Ok((path, extra, last_pred))
                })();
                match step_res {
                    Ok((_, extra, last_pred)) => {
                        let mut cancelled = false;
                        for tok in extra {
                            if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                                cancelled = true;
                                break;
                            }
                            slot.recent.push(tok);
                            slot.emitted += 1;
                            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                        }
                        if cancelled {
                            let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                            let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                            engine.reset_seq(slot.seq);
                            free_seqs.push(slot.seq);
                            active.clear();
                        } else {
                            slot.cur_tok = last_pred;
                        }
                    }
                    Err(e) => {
                        let _ = slot.job.tx.send(GenEvent::Error(format!("ubtree decode error: {e}")));
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                        engine.reset_seq(slot.seq);
                        free_seqs.push(slot.seq);
                        active.clear();
                    }
                }
                continue;
            } else {
                slot.ubtree_synced = false;
            }
        }

        if active.len() == 1 && active[0].seq == 0 && active[0].mtp_synced && mtp.is_some() && pending.is_empty() {
            let md = mtp.as_mut().unwrap();
            let slot = &mut active[0];
            let depth = if mtp_depth >= 1 { mtp_depth } else { md.default_depth };
            let avail_ctx = engine.max_ctx.saturating_sub(engine.pos + 2);
            let rem_tok = slot.job.max_tokens.saturating_sub(slot.emitted);
            if avail_ctx >= 4 && rem_tok >= 2 {
                let eff_d = depth.min(avail_ctx - 1).min(rem_tok);
                let sample_cfg = if slot.greedy {
                    None
                } else {
                    let sd = slot.job.sampling.seed;
                    slot.job.sampling.seed = sd.wrapping_add(eff_d as u64 + 8);
                    Some((
                        slot.job.sampling.temperature,
                        slot.job.sampling.top_k as i32,
                        slot.job.sampling.top_p,
                        slot.job.sampling.min_p,
                        sd,
                    ))
                };
                let step_res = (|| -> anyhow::Result<(Vec<i32>, i32)> {
                    let drafts = if let Some(suf) = md.propose_suffix(eff_d.max(16).min(avail_ctx - 1).min(rem_tok)) {
                        suf
                    } else {
                        md.sync_and_draft_chain(&mut engine, &[], std::ptr::null(), md.mtp_pos, eff_d, sample_cfg)?
                    };
                    let mut chain = Vec::with_capacity(1 + drafts.len());
                    chain.push(slot.cur_tok);
                    chain.extend_from_slice(&drafts);
                    let pos0 = engine.pos;
                    let preds = engine.verify_mtp_chain(&chain, sample_cfg)?;
                    let mut n_acc = 1usize;
                    let mut extra = Vec::with_capacity(drafts.len());
                    for j in 0..drafts.len() {
                        let p = preds[j];
                        if p == drafts[j]
                            && !engine.is_eos(p)
                            && slot.emitted + extra.len() + 1 < slot.job.max_tokens
                            && pos0 + n_acc + 1 < engine.max_ctx
                        {
                            extra.push(p);
                            n_acc += 1;
                        } else {
                            break;
                        }
                    }
                    let last_pred = preds[n_acc - 1];
                    let path: Vec<i32> = (0..n_acc as i32).collect();
                    engine.commit_ubtree_async(&path)?;
                    let mut next_toks = Vec::with_capacity(n_acc);
                    for j in 0..(n_acc - 1) {
                        next_toks.push(drafts[j]);
                    }
                    next_toks.push(last_pred);
                    md.observe_tokens(&next_toks);
                    let h_ptr = engine.last_hidden_dev_ptr();
                    md.sync_and_draft_chain(&mut engine, &next_toks, h_ptr, pos0, 0, None)?;
                    engine.sync_stream();
                    Ok((extra, last_pred))
                })();
                match step_res {
                    Ok((extra, last_pred)) => {
                        let mut cancelled = false;
                        for tok in extra {
                            if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                                cancelled = true;
                                break;
                            }
                            slot.recent.push(tok);
                            slot.emitted += 1;
                            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                        }
                        if cancelled {
                            let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                            let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                            engine.reset_seq(slot.seq);
                            free_seqs.push(slot.seq);
                            active.clear();
                        } else {
                            slot.cur_tok = last_pred;
                        }
                    }
                    Err(e) => {
                        let _ = slot.job.tx.send(GenEvent::Error(format!("mtp decode error: {e}")));
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                        engine.reset_seq(slot.seq);
                        free_seqs.push(slot.seq);
                        active.clear();
                    }
                }
                continue;
            } else {
                slot.mtp_synced = false;
            }
        }

        if active.len() == 1
            && active[0].seq == 0
            && active[0].suffix.is_some()
            && active[0].grammar.is_none()
            && (active[0].greedy || (active[0].job.sampling.repetition_penalty - 1.0).abs() < 1e-4)
            && pending.is_empty()
        {
            let slot = &mut active[0];
            let avail_ctx = engine.max_ctx.saturating_sub(engine.pos + 2);
            let rem_tok = slot.job.max_tokens.saturating_sub(slot.emitted);
            if avail_ctx >= 4 && rem_tok >= 2 {
                let max_draft = 15usize.min(avail_ctx - 1).min(rem_tok);
                if let Some(drafts) = slot.suffix.as_ref().and_then(|si| si.propose(max_draft)) {
                    let sample_cfg = if slot.greedy {
                        None
                    } else {
                        let sd = slot.job.sampling.seed;
                        slot.job.sampling.seed = sd.wrapping_add(drafts.len() as u64 + 8);
                        Some((
                            slot.job.sampling.temperature,
                            slot.job.sampling.top_k as i32,
                            slot.job.sampling.top_p,
                            slot.job.sampling.min_p,
                            sd,
                        ))
                    };
                    let mut chain = Vec::with_capacity(1 + drafts.len());
                    chain.push(slot.cur_tok);
                    chain.extend_from_slice(&drafts);
                    let pos0 = engine.pos;
                    match engine.verify_mtp_chain(&chain, sample_cfg) {
                        Ok(preds) => {
                            let mut n_acc = 1usize;
                            let mut extra = Vec::with_capacity(drafts.len());
                            for j in 0..drafts.len() {
                                let p = preds[j];
                                if p == drafts[j]
                                    && !engine.is_eos(p)
                                    && slot.emitted + extra.len() + 1 < slot.job.max_tokens
                                    && pos0 + n_acc + 1 < engine.max_ctx
                                {
                                    extra.push(p);
                                    n_acc += 1;
                                } else {
                                    break;
                                }
                            }
                            let last_pred = preds[n_acc - 1];
                            let path: Vec<i32> = (0..n_acc as i32).collect();
                            if let Err(e) = engine.commit_ubtree_async(&path) {
                                let _ = slot.job.tx.send(GenEvent::Error(format!("suffix commit error: {e}")));
                                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                                engine.reset_seq(slot.seq);
                                free_seqs.push(slot.seq);
                                active.clear();
                                continue;
                            }
                            engine.sync_stream();
                            if let Some(ref mut si) = slot.suffix {
                                si.extend(&extra);
                                si.push(last_pred);
                            }
                            let mut cancelled = false;
                            for tok in extra {
                                if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                                    cancelled = true;
                                    break;
                                }
                                slot.recent.push(tok);
                                slot.emitted += 1;
                                metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                            }
                            if cancelled {
                                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                                engine.reset_seq(slot.seq);
                                free_seqs.push(slot.seq);
                                active.clear();
                            } else {
                                slot.cur_tok = last_pred;
                            }
                            continue;
                        }
                        Err(_) => {
                            slot.suffix = None;
                        }
                    }
                }
            }
        }

        if active.len() == 1 {
            active[0].ubtree_synced = false;
            active[0].mtp_synced = false;
            let slot = &mut active[0];
            match engine.step_seq(slot.seq, slot.cur_tok) {
                Ok(t) => {
                    if slot.greedy {
                        slot.cur_tok = t;
                    } else if slot.grammar.is_none() && (slot.job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                        let sd = slot.job.sampling.seed;
                        slot.job.sampling.seed = sd.wrapping_add(1);
                        let st = if slot.seq == 0 {
                            engine.sample_last_logits_gpu(
                                slot.job.sampling.temperature,
                                slot.job.sampling.top_k as i32,
                                slot.job.sampling.top_p,
                                slot.job.sampling.min_p,
                                sd,
                            )
                        } else {
                            engine.sample_multi_logits_gpu(
                                0,
                                slot.job.sampling.temperature,
                                slot.job.sampling.top_k as i32,
                                slot.job.sampling.top_p,
                                slot.job.sampling.min_p,
                                sd,
                            )
                        };
                        slot.cur_tok = st.unwrap_or(t);
                    } else {
                        let lg = if slot.seq == 0 { engine.copy_logits() } else { engine.copy_logits_multi(0) };
                        if let Ok(logits) = lg {
                            if let Some(ref mut g) = slot.grammar {
                                slot.cur_tok = vocab_grammar.select_best_token(&logits, g);
                            } else {
                                slot.cur_tok = sample_from_logits(&logits, &slot.recent, &mut slot.job.sampling);
                            }
                        } else {
                            slot.cur_tok = t;
                        }
                    }
                    if let Some(ref mut si) = slot.suffix {
                        si.push(slot.cur_tok);
                    }
                }
                Err(e) => {
                    let _ = slot.job.tx.send(GenEvent::Error(format!("decode error: {e}")));
                    let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                    let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                    engine.reset_seq(slot.seq);
                    free_seqs.push(slot.seq);
                    active.clear();
                }
            }
        } else {
            for s in &mut active {
                s.ubtree_synced = false;
                s.mtp_synced = false;
            }
            let seqs: Vec<usize> = active.iter().map(|s| s.seq).collect();
            let toks: Vec<i32> = active.iter().map(|s| s.cur_tok).collect();
            match engine.step_multi(&seqs, &toks) {
                Ok(next_toks) => {
                    for (idx, (slot, t)) in active.iter_mut().zip(next_toks.into_iter()).enumerate() {
                        if slot.greedy {
                            slot.cur_tok = t;
                        } else if slot.grammar.is_none() && (slot.job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                            let sd = slot.job.sampling.seed;
                            slot.job.sampling.seed = sd.wrapping_add(1);
                            slot.cur_tok = engine
                                .sample_multi_logits_gpu(
                                    idx,
                                    slot.job.sampling.temperature,
                                    slot.job.sampling.top_k as i32,
                                    slot.job.sampling.top_p,
                                    slot.job.sampling.min_p,
                                    sd,
                                )
                                .unwrap_or(t);
                        } else if let Ok(logits) = engine.copy_logits_multi(idx) {
                            if let Some(ref mut g) = slot.grammar {
                                slot.cur_tok = vocab_grammar.select_best_token(&logits, g);
                            } else {
                                slot.cur_tok = sample_from_logits(&logits, &slot.recent, &mut slot.job.sampling);
                            }
                        } else {
                            slot.cur_tok = t;
                        }
                        if let Some(ref mut si) = slot.suffix {
                            si.push(slot.cur_tok);
                        }
                    }
                }
                Err(e) => {
                    for slot in active.drain(..) {
                        let _ = slot.job.tx.send(GenEvent::Error(format!("decode error: {e}")));
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                        engine.reset_seq(slot.seq);
                        free_seqs.push(slot.seq);
                    }
                }
            }
        }
    }
}
