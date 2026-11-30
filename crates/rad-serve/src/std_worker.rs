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

pub(crate) fn run_standard_worker(
    mut engine: StandardLlm,
    vocab_grammar: Arc<VocabGrammarTable>,
    metrics: Arc<Metrics>,
    mut rx: mpsc::UnboundedReceiver<GenJob>,
) {
    while let Some(mut job) = rx.blocking_recv() {
        let prompt_n = job.prompt_ids.len();
        if prompt_n == 0 || prompt_n >= engine.max_ctx {
            let _ = job.tx.send(GenEvent::Error(format!(
                "prompt length {prompt_n} out of range (max_ctx={})",
                engine.max_ctx
            )));
            continue;
        }
        let tp = Instant::now();
        let greedy = job.sampling.is_greedy() && !job.json_grammar;
        let mut grammar = if job.json_grammar {
            Some(JsonGrammarState::new_json())
        } else {
            None
        };
        let mut cur_tok = match engine.prefill(&job.prompt_ids) {
            Ok(t) => t,
            Err(e) => {
                let _ = job.tx.send(GenEvent::Error(format!("prefill error: {e}")));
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

        let td = Instant::now();
        let mut emitted = 0usize;
        let mut recent: Vec<i32> = Vec::new();
        let mut finish_reason = "length";

        while emitted < job.max_tokens {
            if engine.is_eos(cur_tok) {
                finish_reason = "stop";
                break;
            }
            if job.tx.send(GenEvent::Token(cur_tok as u32)).is_err() {
                finish_reason = "cancelled";
                break;
            }
            recent.push(cur_tok);
            emitted += 1;
            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
            if let Some(ref g) = grammar {
                if g.is_complete() {
                    finish_reason = "stop";
                    break;
                }
            }
            if emitted >= job.max_tokens || engine.pos >= engine.max_ctx - 1 {
                break;
            }
            match engine.step(cur_tok) {
                Ok(t) => {
                    if greedy {
                        cur_tok = t;
                    } else if let Ok(logits) = engine.copy_logits() {
                        if let Some(ref mut g) = grammar {
                            cur_tok = vocab_grammar.select_best_token(&logits, g);
                        } else {
                            cur_tok = sample_from_logits(&logits, &recent, &mut job.sampling);
                        }
                    } else {
                        cur_tok = t;
                    }
                }
                Err(e) => {
                    let _ = job.tx.send(GenEvent::Error(format!("decode error: {e}")));
                    finish_reason = "error";
                    break;
                }
            }
        }
        let dec_ms = td.elapsed().as_secs_f64() * 1000.0;
        let _ = job.tx.send(GenEvent::Done { finish_reason, pred_n: emitted, dec_ms });
        engine.reset();
    }
}
