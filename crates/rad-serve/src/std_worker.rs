use rad_core::{ArchKind, StandardLlm};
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
        ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Qwen2 | ArchKind::Phi4 | ArchKind::Olmo | ArchKind::MiniMax | ArchKind::Bonsai => {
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
    grammar: Option<JsonGrammarState>,
    recent: Vec<i32>,
    started_at: Instant,
}

pub(crate) fn run_standard_worker(
    mut engine: StandardLlm,
    vocab_grammar: Arc<VocabGrammarTable>,
    metrics: Arc<Metrics>,
    mut rx: mpsc::UnboundedReceiver<GenJob>,
) {
    let want_seqs = std::env::var("RAD_STD_MAX_SEQS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 16);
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
            let mut cur_tok = match engine.prefill_seq(seq, &job.prompt_ids) {
                Ok(t) => t,
                Err(e) => {
                    let _ = job.tx.send(GenEvent::Error(format!("prefill error: {e}")));
                    engine.reset_seq(seq);
                    free_seqs.push(seq);
                    continue;
                }
            };
            if !greedy {
                if let Ok(logits) = engine.copy_logits() {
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
            active.push(StdActiveSlot {
                seq,
                job,
                cur_tok,
                emitted: 0,
                greedy,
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

        if active.len() == 1 {
            let slot = &mut active[0];
            match engine.step_seq(slot.seq, slot.cur_tok) {
                Ok(t) => {
                    if slot.greedy {
                        slot.cur_tok = t;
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
            let seqs: Vec<usize> = active.iter().map(|s| s.seq).collect();
            let toks: Vec<i32> = active.iter().map(|s| s.cur_tok).collect();
            match engine.step_multi(&seqs, &toks) {
                Ok(next_toks) => {
                    for (idx, (slot, t)) in active.iter_mut().zip(next_toks.into_iter()).enumerate() {
                        if slot.greedy {
                            slot.cur_tok = t;
                        } else if let Ok(logits) = engine.copy_logits_multi(idx) {
                            if let Some(ref mut g) = slot.grammar {
                                slot.cur_tok = vocab_grammar.select_best_token(&logits, g);
                            } else {
                                slot.cur_tok = sample_from_logits(&logits, &slot.recent, &mut slot.job.sampling);
                            }
                        } else {
                            slot.cur_tok = t;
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
