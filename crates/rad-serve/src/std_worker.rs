use rad_core::{
    plan_worth_hetero_k, speculative_reject_scalar_fallback, AdaptiveSuffixStats, ArchKind,
    DStreamerDrafter, HybridArchProfile, HybridDrafter, MtpPrefixSnap, QwenMtpDrafter,
    RejectOutcome, SpecCostModel, StandardLlm, StdPrefixSnap, SuffixCorpus, SuffixIndex,
    UBTreeDrafter, UbtPrefixSnap, VisionEncoder, HYBRID_MAX_DRAFT,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use crate::grammar::{sample_from_logits, JsonGrammarState, VocabGrammarTable};
use crate::metrics::Metrics;
use crate::prompt::{render_qwen3_tool_calls, render_qwen4_tool_calls, render_tool_defs_block};
use crate::tp_serve::{tp_exec, tp_exec_unit, tp_snap_key, TpCmd, TpCoordinator};
use crate::types::{ChatMessage, GenEvent, GenJob};
use crate::ui_state::UiTelemetry;

struct TtPrefixEntry {
    slot_id: usize,
    salt: u64,
    tokens: Vec<i32>,
    first_tok: Option<i32>,
    last_used: u64,
}

struct TtPrefixCache {
    max_slots: usize,
    clock: u64,
    entries: Vec<TtPrefixEntry>,
}

impl TtPrefixCache {
    fn new(max_slots: usize) -> Self {
        Self {
            max_slots,
            clock: 0,
            entries: Vec::new(),
        }
    }

    fn ensure_max_slots(&mut self, max_slots: usize) {
        if self.max_slots != max_slots {
            self.max_slots = max_slots;
            self.entries.clear();
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn find_best(&mut self, salt: u64, prompt: &[i32], allow_exact: bool) -> Option<(usize, usize, Option<i32>)> {
        if self.max_slots == 0 || prompt.is_empty() {
            return None;
        }
        if allow_exact {
            if let Some(idx) = self.entries.iter().position(|e| {
                e.salt == salt
                    && e.tokens.len() == prompt.len()
                    && e.first_tok.is_some()
                    && e.tokens.as_slice() == prompt
            }) {
                self.clock = self.clock.wrapping_add(1);
                self.entries[idx].last_used = self.clock;
                return Some((self.entries[idx].slot_id, prompt.len(), self.entries[idx].first_tok));
            }
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.salt == salt && e.tokens.len() > best_len && e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                best_len = e.tokens.len();
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            self.clock = self.clock.wrapping_add(1);
            self.entries[idx].last_used = self.clock;
            return Some((self.entries[idx].slot_id, best_len, None));
        }
        None
    }

    fn alloc_for_save(&mut self, salt: u64, tokens: &[i32], first_tok: Option<i32>) -> Option<usize> {
        if self.max_slots == 0 || tokens.is_empty() {
            return None;
        }
        if let Some(idx) = self.entries.iter().position(|e| e.salt == salt && e.tokens.as_slice() == tokens) {
            self.clock = self.clock.wrapping_add(1);
            self.entries[idx].last_used = self.clock;
            if first_tok.is_some() {
                self.entries[idx].first_tok = first_tok;
            }
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        if self.entries.len() < self.max_slots {
            let used: Vec<bool> = (0..self.max_slots)
                .map(|s| self.entries.iter().any(|e| e.slot_id == s))
                .collect();
            let slot_id = used.iter().position(|&u| !u)?;
            self.entries.push(TtPrefixEntry {
                slot_id,
                salt,
                tokens: tokens.to_vec(),
                first_tok,
                last_used: self.clock,
            });
            return Some(slot_id);
        }
        let evict_idx = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(i, _)| i)?;
        let slot_id = self.entries[evict_idx].slot_id;
        self.entries[evict_idx] = TtPrefixEntry {
            slot_id,
            salt,
            tokens: tokens.to_vec(),
            first_tok,
            last_used: self.clock,
        };
        Some(slot_id)
    }

    fn remove_slot(&mut self, slot_id: usize) {
        self.entries.retain(|e| e.slot_id != slot_id);
    }
}

pub(crate) fn format_prompt_for_arch(
    arch: ArchKind,
    messages: &[ChatMessage],
    thinking: bool,
) -> String {
    format_prompt_for_arch_with_tools(arch, messages, None, thinking).0
}

pub(crate) fn format_prompt_for_arch_with_tools(
    arch: ArchKind,
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    thinking: bool,
) -> (String, Vec<String>, Vec<String>) {
    format_prompt_for_arch_with_tools_effort(arch, messages, tools, thinking, None)
}

pub(crate) fn format_prompt_for_arch_with_tools_effort(
    arch: ArchKind,
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    thinking: bool,
    reasoning_effort: Option<&str>,
) -> (String, Vec<String>, Vec<String>) {
    let mut images = Vec::new();
    match arch {
        ArchKind::Inkling2 => crate::prompt::format_prompt_with_tools(messages, tools, thinking),
        ArchKind::Qwen4 | ArchKind::Qwen4Moe => {
            let mut allowed = Vec::new();
            let mut out = String::new();
            let effort = if !thinking {
                "off"
            } else {
                match reasoning_effort.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                    Some("low") => "low",
                    Some("high") => "high",
                    Some("xhigh") => "xhigh",
                    Some("off") | Some("none") => "off",
                    _ => "high",
                }
            };
            out.push_str("<|im_start|>system\nReasoning effort is set to ");
            out.push_str(effort);
            out.push('.');
            if let Some(ts) = tools {
                if !ts.is_empty() {
                    let (tb, names) = render_tool_defs_block(ts, true);
                    allowed = names;
                    out.push_str("\n\n");
                    out.push_str(&tb);
                }
            }
            out.push_str("<|im_end|>\n");
            for m in messages {
                let role = if m.role == "developer" { "system" } else { m.role.as_str() };
                let text = crate::prompt::msg_text_and_images_with_marker(&m.content, &mut images, "<|vision_start|><|image_pad|><|vision_end|>");
                match role {
                    "system" | "user" => {
                        out.push_str("<|im_start|>");
                        out.push_str(role);
                        out.push('\n');
                        out.push_str(&text);
                        out.push_str("<|im_end|>\n");
                    }
                    "assistant" => {
                        let rc = m.reasoning_content.as_deref().unwrap_or("").trim();
                        out.push_str("<|im_start|>assistant\n<think>");
                        out.push_str(rc);
                        out.push_str("</think>");
                        out.push_str(text.trim());
                        if let Some(ref tcs) = m.tool_calls {
                            if !tcs.is_empty() {
                                out.push_str(&render_qwen4_tool_calls(tcs));
                            }
                        }
                        out.push_str("<|im_end|>\n");
                    }
                    "tool" => {
                        out.push_str("<|im_start|>tool\n");
                        out.push_str(&text);
                        out.push_str("\n<|im_end|>\n");
                    }
                    other => {
                        out.push_str("<|im_start|>");
                        out.push_str(other);
                        out.push('\n');
                        out.push_str(&text);
                        out.push_str("<|im_end|>\n");
                    }
                }
            }
            out.push_str("<|im_start|>assistant\n<think>");
            if !thinking || effort == "off" {
                out.push_str("</think>");
            }
            (out, images, allowed)
        }
        ArchKind::Lfm => {
            let mut allowed = Vec::new();
            let mut out = String::from("<|startoftext|>");
            if let Some(ts) = tools {
                if !ts.is_empty() {
                    let (tb, names) = render_tool_defs_block(ts, false);
                    allowed = names;
                    out.push_str("<|im_start|>system\n");
                    out.push_str(&tb);
                    out.push_str("<|im_end|>\n");
                }
            }
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut images);
                out.push_str("<|im_start|>");
                out.push_str(&m.role);
                out.push('\n');
                out.push_str(&text);
                if let Some(ref tcs) = m.tool_calls {
                    if !tcs.is_empty() {
                        out.push_str(&render_qwen3_tool_calls(tcs));
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
            if thinking {
                out.push_str("<think>");
            } else {
                out.push_str("<think></think>");
            }
            (out, images, allowed)
        }
        ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Qwen2 | ArchKind::Phi4 | ArchKind::Olmo | ArchKind::MiniMax | ArchKind::Ernie5 | ArchKind::Bonsai => {
            let mut allowed = Vec::new();
            let mut out = String::new();
            let mut tool_block: Option<String> = None;
            if let Some(ts) = tools {
                if !ts.is_empty() {
                    let (tb, names) = render_tool_defs_block(ts, false);
                    allowed = names;
                    tool_block = Some(tb);
                }
            }
            let qwen_img_marker = if matches!(arch, ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Qwen2) {
                "<|vision_start|><|image_pad|><|vision_end|>"
            } else {
                "<|content_image|>"
            };
            let mut injected = false;
            if let Some(first) = messages.first() {
                if first.role == "system" || first.role == "developer" {
                    let text = crate::prompt::msg_text_and_images_with_marker(&first.content, &mut images, qwen_img_marker);
                    out.push_str("<|im_start|>system\n");
                    out.push_str(&text);
                    if let Some(ref tb) = tool_block {
                        out.push_str("\n\n");
                        out.push_str(tb);
                    }
                    out.push_str("<|im_end|>\n");
                    injected = true;
                }
            }
            if !injected {
                if let Some(ref tb) = tool_block {
                    out.push_str("<|im_start|>system\n");
                    out.push_str(tb);
                    out.push_str("<|im_end|>\n");
                }
            }
            let start_idx = if injected { 1 } else { 0 };
            for m in &messages[start_idx..] {
                let text = crate::prompt::msg_text_and_images_with_marker(&m.content, &mut images, qwen_img_marker);
                let role = if m.role == "developer" { "system" } else { m.role.as_str() };
                if role == "tool" {
                    out.push_str("<|im_start|>user\n<tool_response>\n");
                    out.push_str(&text);
                    out.push_str("\n</tool_response><|im_end|>\n");
                } else {
                    out.push_str("<|im_start|>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(&text);
                    if let Some(ref tcs) = m.tool_calls {
                        if !tcs.is_empty() {
                            if !text.is_empty() {
                                out.push('\n');
                            }
                            out.push_str(&render_qwen3_tool_calls(tcs));
                        }
                    }
                    out.push_str("<|im_end|>\n");
                }
            }
            out.push_str("<|im_start|>assistant\n");
            if !thinking && matches!(arch, ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Bonsai) {
                out.push_str("<think>\n\n</think>\n\n");
            }
            (out, images, allowed)
        }
        ArchKind::GlmDsa | ArchKind::Glm5Next => {
            let mut out = String::from("[gMASK]<sop>");
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut images);
                out.push_str("<|");
                out.push_str(&m.role);
                out.push_str("|>\n");
                out.push_str(&text);
            }
            out.push_str("<|assistant|>\n");
            if !thinking {
                out.push_str("<think></think>");
            }
            (out, images, Vec::new())
        }
        ArchKind::DeepSeek41 => {
            let mut out = String::from("<｜begin▁of▁sentence｜>");
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut images);
                match m.role.as_str() {
                    "system" => {
                        out.push_str(&text);
                        out.push_str("\n\n");
                    }
                    "user" => {
                        out.push_str("<｜User｜>");
                        out.push_str(&text);
                    }
                    "assistant" => {
                        out.push_str("<｜Assistant｜>");
                        out.push_str(&text);
                        out.push_str("<｜end▁of▁sentence｜>");
                    }
                    _ => {
                        out.push_str(&text);
                    }
                }
            }
            out.push_str("<｜Assistant｜>");
            if !thinking {
                out.push_str("<think>\n</think>");
            } else {
                out.push_str("<think>\n");
            }
            (out, images, Vec::new())
        }
        ArchKind::NemoChonk => {
            let mut out = String::from("<s>");
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut images);
                match m.role.as_str() {
                    "system" => {
                        out.push_str("[SYSTEM_PROMPT]");
                        out.push_str(&text);
                        out.push_str("[/SYSTEM_PROMPT]");
                    }
                    "user" => {
                        out.push_str("[INST]");
                        out.push_str(&text);
                        out.push_str("[/INST]");
                    }
                    "assistant" => {
                        out.push_str(&text);
                        out.push_str("</s>");
                    }
                    _ => {
                        out.push_str(&text);
                    }
                }
            }
            (out, images, Vec::new())
        }
        ArchKind::Llama | ArchKind::Llama4 | ArchKind::Mistral | ArchKind::Mixtral | ArchKind::DeepSeek | ArchKind::Glm4 | ArchKind::GptOss | ArchKind::Cohere => {
            let mut out = String::from("<|begin_of_text|>");
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut images);
                out.push_str("<|start_header_id|>");
                out.push_str(&m.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&text);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            (out, images, Vec::new())
        }
        ArchKind::Gemma => {
            let mut out = String::from("<bos>");
            for m in messages {
                let text = crate::prompt::msg_text_and_images(&m.content, &mut images);
                let role = if m.role == "assistant" { "model" } else { "user" };
                out.push_str("<start_of_turn>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&text);
                out.push_str("<end_of_turn>\n");
            }
            out.push_str("<start_of_turn>model\n");
            (out, images, Vec::new())
        }
        ArchKind::MuseGlimmer => {
            format_muse_glimmer_prompt(messages, tools, thinking, reasoning_effort, &mut images)
        }
    }
}

fn mg_esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn mg_esc_header(s: &str) -> String {
    mg_esc(s).replace('\r', " ").replace('\n', " ")
}

fn mg_esc_attr(s: &str) -> String {
    mg_esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn mg_render_content(val: &serde_json::Value, images: &mut Vec<String>) -> String {
    match val {
        serde_json::Value::String(s) => mg_esc(s),
        serde_json::Value::Array(arr) => {
            let mut out = String::new();
            for part in arr {
                let pt = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if matches!(pt, "image" | "input_image" | "image_url") {
                    let extracted = part
                        .get("image_url")
                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|x| x.as_str())))
                        .or_else(|| part.get("url").and_then(|v| v.as_str()))
                        .or_else(|| part.get("image").and_then(|v| v.as_str()))
                        .map(|s| s.to_string())
                        .or_else(|| {
                            part.get("source").and_then(|src| {
                                if let Some(d) = src.get("data").and_then(|v| v.as_str()) {
                                    let mt = src.get("media_type").and_then(|v| v.as_str()).unwrap_or("image/png");
                                    Some(format!("data:{mt};base64,{d}"))
                                } else {
                                    src.get("url").and_then(|v| v.as_str()).map(|s| s.to_string())
                                }
                            })
                        });
                    if let Some(u) = extracted {
                        images.push(u);
                        out.push_str("<|patch|>");
                    }
                } else if matches!(pt, "video" | "input_video" | "video_url") {
                    out.push_str("<|video|>");
                } else if matches!(pt, "text" | "input_text" | "output_text") {
                    if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                        out.push_str(&mg_esc(t));
                    }
                }
            }
            out
        }
        serde_json::Value::Null => String::new(),
        other => mg_esc(&other.to_string()),
    }
}

fn mg_render_atem_call(tc: &serde_json::Value) -> String {
    let f = tc.get("function").unwrap_or(tc);
    let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
    let args_val = match f.get("arguments") {
        Some(serde_json::Value::String(s)) => serde_json::from_str::<serde_json::Value>(s).unwrap_or(serde_json::json!({})),
        Some(v) => v.clone(),
        None => serde_json::json!({}),
    };
    let mut out = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", mg_esc_attr(name));
    if let Some(obj) = args_val.as_object() {
        for (k, v) in obj {
            out.push_str("<atem:parameter name=\"");
            out.push_str(&mg_esc_attr(k));
            out.push_str("\">");
            match v {
                serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                serde_json::Value::Null => out.push_str("null"),
                serde_json::Value::String(s) => out.push_str(&mg_esc(s)),
                serde_json::Value::Number(n) => out.push_str(&n.to_string()),
                _ => out.push_str(&mg_esc(&serde_json::to_string(v).unwrap_or_default())),
            }
            out.push_str("</atem:parameter>\n");
        }
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

fn format_muse_glimmer_prompt(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    thinking: bool,
    reasoning_effort: Option<&str>,
    images: &mut Vec<String>,
) -> (String, Vec<String>, Vec<String>) {
    let mut allowed = Vec::new();
    let strength: u32 = if !thinking {
        8
    } else {
        match reasoning_effort.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("low") => 8,
            Some("medium") => 32,
            Some("high") => 256,
            Some("xhigh") => 512,
            Some("off") | Some("none") => 8,
            _ => 256,
        }
    };

    let mut instructions: Option<String> = None;
    let rest: &[ChatMessage] = if let Some(first) = messages.first() {
        if first.role == "system" || first.role == "developer" {
            let s = mg_render_content(&first.content, images)
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            if !s.is_empty() {
                instructions = Some(s);
            }
            &messages[1..]
        } else {
            messages
        }
    } else {
        messages
    };

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(ref inst) = instructions {
        sys_parts.push(inst.clone());
    }

    let mut first_fn_name: Option<String> = None;
    if let Some(ts) = tools {
        if !ts.is_empty() {
            let mut tb = String::new();
            tb.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
            tb.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
            tb.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
            tb.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
            tb.push_str("Here are the functions available in JSONSchema format:\n");
            tb.push_str("\x2f\x2f Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n\x2f\x2f Function schemas");
            for t in ts {
                let f = t.get("function").unwrap_or(t);
                let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if !name.is_empty() {
                    if first_fn_name.is_none() {
                        first_fn_name = Some(name.clone());
                    }
                    allowed.push(name.clone());
                }
                let desc = f.get("description").and_then(|v| v.as_str()).unwrap_or("");
                let mut params = f.get("parameters").cloned().unwrap_or_else(|| {
                    serde_json::json!({"type": "object", "properties": {}, "additionalProperties": false})
                });
                if let Some(obj) = params.as_object_mut() {
                    if obj.is_empty() {
                        obj.insert("type".to_string(), serde_json::json!("object"));
                        obj.insert("properties".to_string(), serde_json::json!({}));
                        obj.insert("additionalProperties".to_string(), serde_json::json!(false));
                    } else if !obj.contains_key("additionalProperties") {
                        obj.insert("additionalProperties".to_string(), serde_json::json!(false));
                    }
                }
                let name_j = serde_json::to_string(&name).unwrap_or_else(|_| "\"\"".to_string());
                let desc_j = serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".to_string());
                let params_j = serde_json::to_string(&params).unwrap_or_else(|_| "{}".to_string());
                tb.push_str(&format!(
                    "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
                    mg_esc(&name_j),
                    mg_esc(&desc_j),
                    mg_esc(&params_j)
                ));
            }
            tb.push_str("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
            tb.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
            tb.push_str("to=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n");
            tb.push_str("Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
            sys_parts.push(tb);
        }
    }

    let has_strength = instructions
        .as_deref()
        .map(|s| s.to_ascii_lowercase().contains("reasoning strength:"))
        .unwrap_or(false);
    if !has_strength {
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }

    let mut recips = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut rec_block = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if let Some(ref fname) = first_fn_name {
        recips.push(format!("\"[func_name] (e.g., {})\"", mg_esc_header(fname)));
        rec_block.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recips.push("\"user\"".to_string());
    rec_block.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ");
    rec_block.push_str(&recips.join(", "));
    rec_block.push('.');
    sys_parts.push(rec_block);

    let mut out = String::from("<|begin_of_text|><|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (idx, m) in rest.iter().enumerate() {
        let role = m.role.as_str();
        let end_tok = if idx + 1 < rest.len() && rest[idx + 1].role == role {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        match role {
            "system" | "developer" => {
                out.push_str("<|start|>");
                out.push_str(role);
                out.push_str("<|message|>");
                out.push_str(&mg_render_content(&m.content, images));
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&mg_render_content(&m.content, images));
                out.push_str("<|eot|>");
            }
            "tool" => {
                let tname = m
                    .name
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .or_else(|| {
                        let tcid = m.tool_call_id.as_deref()?;
                        for prev in messages {
                            if let Some(ref tcs) = prev.tool_calls {
                                for tc in tcs {
                                    if tc.get("id").and_then(|v| v.as_str()) == Some(tcid) {
                                        if let Some(n) = tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()) {
                                            return Some(n.to_string());
                                        }
                                    }
                                }
                            }
                        }
                        Some(tcid.to_string())
                    })
                    .unwrap_or_else(|| "tool".to_string());
                out.push_str("<|start|>tool ");
                out.push_str(&mg_esc_header(&tname));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&mg_esc_attr(&tname));
                out.push_str("\">\n");
                out.push_str(&mg_render_content(&m.content, images));
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                let reasoning = m.reasoning_content.as_deref().unwrap_or("");
                if !reasoning.is_empty() {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(&mg_esc(reasoning));
                    out.push_str("<|eom|>");
                }
                let body = mg_render_content(&m.content, images);
                if let Some(ref tcs) = m.tool_calls {
                    if !tcs.is_empty() {
                        if !body.is_empty() {
                            out.push_str("<|start|>assistant to=commentary<|message|>");
                            out.push_str(&body);
                            out.push_str("<|eom|>");
                        }
                        for (ti, tc) in tcs.iter().enumerate() {
                            let fname = tc
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("tool");
                            out.push_str("<|start|>assistant to=");
                            out.push_str(&mg_esc_header(fname));
                            out.push_str("<|message|>");
                            out.push_str(&mg_render_atem_call(tc));
                            out.push_str(if ti + 1 == tcs.len() { end_tok } else { "<|eom|>" });
                        }
                        continue;
                    }
                }
                if !body.is_empty() || reasoning.is_empty() {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&body);
                    out.push_str("<|eot|>");
                }
            }
            other => {
                out.push_str("<|start|>");
                out.push_str(&mg_esc_header(other));
                out.push_str("<|message|>");
                out.push_str(&mg_render_content(&m.content, images));
                out.push_str("<|eot|>");
            }
        }
    }

    if thinking || !allowed.is_empty() {
        out.push_str("<|start|>assistant");
    } else {
        out.push_str("<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>");
    }
    (out, images.clone(), allowed)
}

pub(crate) fn compute_active_prefill_chunk(
    prefill_chunk_size: usize,
    max_batch: usize,
    active_len: usize,
    _rem_pf: usize,
    is_tt: bool,
) -> usize {
    let mb = max_batch.max(64);
    if active_len == 0 {
        return mb;
    }
    if prefill_chunk_size > 0 {
        return prefill_chunk_size.clamp(64, mb);
    }
    let def_chunk = if is_tt {
        if active_len >= 4 { 512usize } else { 1024usize }
    } else if active_len >= 4 {
        256usize
    } else {
        512usize
    };
    def_chunk.min(mb)
}

struct StdActiveSlot {
    seq: usize,
    job: GenJob,
    cur_tok: i32,
    emitted: usize,
    prompt_n: usize,
    cached_n: usize,
    pp_ms: f64,
    greedy: bool,
    ubtree_synced: bool,
    mtp_synced: bool,
    suffix: Option<SuffixIndex>,
    hybrid: Option<HybridDrafter>,
    grammar: Option<JsonGrammarState>,
    recent: Vec<i32>,
    started_at: Instant,
    spec_acc_ema: f32,
    spec_ema_m: f32,
    spec_ema_t: f32,
    spec_rounds: u32,
    spec_wide: bool,
    spec_narrow: bool,
    in_thinking: bool,
    think_toks: usize,
    first_emitted: bool,
    loop_detector: rad_http::LoopDetector,
    loop_checked_len: usize,
}

impl StdActiveSlot {
    fn record_token(&mut self, tok: i32, think_open_id: Option<i32>, think_close_id: Option<i32>) {
        if Some(tok) == think_open_id {
            self.in_thinking = true;
            self.think_toks = 0;
        } else if Some(tok) == think_close_id {
            self.in_thinking = false;
            self.recent.push(tok);
            self.loop_detector.reset_segment(self.recent.len());
            return;
        } else if self.in_thinking {
            self.think_toks += 1;
        }
        self.recent.push(tok);
    }

    fn check_loop(&mut self, can_close_thinking: bool) -> rad_http::LoopAction {
        if self.job.ignore_eos {
            self.loop_checked_len = self.recent.len();
            return rad_http::LoopAction::Continue;
        }
        let act = self.loop_detector.check_since(
            &self.recent,
            self.loop_checked_len,
            self.in_thinking,
            can_close_thinking,
        );
        self.loop_checked_len = self.recent.len();
        act
    }
}

struct StdPrefillSlot {
    seq: usize,
    job: GenJob,
    next_pos: usize,
    cached_n: usize,
    started_at: Instant,
    greedy: bool,
    use_ubt: bool,
    grammar: Option<JsonGrammarState>,
    _mf_guard: Option<Arc<rad_core::SnapBundle>>,
}

pub(crate) struct PrefixEntry {
    pub(crate) salt: u64,
    pub(crate) target: StdPrefixSnap,
    pub(crate) mtp: Option<MtpPrefixSnap>,
    pub(crate) ubt: Option<UbtPrefixSnap>,
}

fn find_system_checkpoint(prompt_ids: &[i32], stop_ids: &[i32]) -> Option<usize> {
    let n = prompt_ids.len();
    if n < 256 || stop_ids.is_empty() {
        return None;
    }
    let sys_hdr = if n >= 2 { Some((prompt_ids[0], prompt_ids[1])) } else { None };
    let mut best: Option<usize> = None;
    let mut i = 0usize;
    while i < n {
        if i >= 128 && i + 8 < n && stop_ids.contains(&prompt_ids[i]) {
            best = Some(i + 1);
            let mut next = i + 1;
            while next < n && (prompt_ids[next] == 198 || prompt_ids[next] == 271) {
                next += 1;
            }
            if let Some((h0, h1)) = sys_hdr {
                if next + 2 < n && prompt_ids[next] == h0 && prompt_ids[next + 1] == h1 {
                    i = next + 2;
                    continue;
                }
            }
            break;
        }
        i += 1;
    }
    best
}

fn find_turn_checkpoint(prompt_ids: &[i32], stop_ids: &[i32]) -> Option<usize> {
    let n = prompt_ids.len();
    if n < 72 || stop_ids.is_empty() {
        return None;
    }
    let mut i = n.saturating_sub(2);
    while i >= 64 {
        if stop_ids.contains(&prompt_ids[i]) && i + 1 < n {
            return Some(i + 1);
        }
        i -= 1;
    }
    None
}

fn pick_prefix_entry<'a>(
    sys_snaps: &'a [PrefixEntry],
    last_snap: &'a Option<PrefixEntry>,
    prompt_ids: &[i32],
    need_mtp: bool,
    need_ubt: bool,
    cache_salt: u64,
    allow_in_place: bool,
) -> Option<&'a PrefixEntry> {
    let n = prompt_ids.len();
    let mut best: Option<&PrefixEntry> = None;
    for cand in last_snap.iter().chain(sys_snaps.iter()) {
        let len = cand.target.tokens.len();
        if cand.salt == cache_salt
            && (allow_in_place || !cand.target.kv_in_place)
            && len >= 64
            && len < n
            && (!need_mtp || cand.mtp.is_some())
            && (!need_ubt || cand.ubt.is_some())
            && prompt_ids.starts_with(&cand.target.tokens)
        {
            if best.map(|b| len > b.target.tokens.len()).unwrap_or(true) {
                best = Some(cand);
            }
        }
    }
    best
}

fn push_sys_snap(
    sys_snaps: &mut Vec<PrefixEntry>,
    entry: PrefixEntry,
    mf: Option<&rad_core::SharedMFlashKv>,
    metrics: &Metrics,
    ui: &UiTelemetry,
) {
    crate::mflash_hook::mflash_store_entry(mf, &entry, metrics, ui);
    if let Some(pos) = sys_snaps.iter().position(|e| e.salt == entry.salt && e.target.tokens == entry.target.tokens) {
        sys_snaps[pos] = entry;
        return;
    }
    if sys_snaps.len() >= 4 {
        if let Some((min_i, _)) = sys_snaps.iter().enumerate().min_by_key(|(_, e)| e.target.tokens.len()) {
            if entry.target.tokens.len() >= sys_snaps[min_i].target.tokens.len() {
                sys_snaps[min_i] = entry;
            }
        }
        return;
    }
    sys_snaps.push(entry);
}

pub(crate) struct StdReloadSpec {
    pub(crate) model_path: String,
    pub(crate) ctx: usize,
    pub(crate) prefer_q4: bool,
    pub(crate) use_spec: bool,
    pub(crate) ubt_path: Option<String>,
    pub(crate) dstreamer_path: Option<String>,
    pub(crate) dstreamer_window: usize,
    pub(crate) mtp_path: Option<String>,
    pub(crate) mmproj_path: Option<String>,
    pub(crate) lora_path: Option<String>,
    pub(crate) loop_opts: Option<rad_core::LoopAdapterOpts>,
    pub(crate) dev_id: i32,
}

struct LoadedStdEngine {
    engine: StandardLlm,
    ubtree: Option<UBTreeDrafter>,
    dstreamer: Option<DStreamerDrafter>,
    mtp: Option<QwenMtpDrafter>,
    vision: Option<VisionEncoder>,
    max_seqs: usize,
    suffix_enabled: bool,
}

fn load_std_engine_bundle(spec: &StdReloadSpec, want_seqs: usize) -> anyhow::Result<LoadedStdEngine> {
    let _ = rad_hip::set_device(spec.dev_id);
    let _ = rad_hip::set_device_spin();
    let mut engine = crate::load_standard_with_adapters(
        &spec.model_path,
        spec.ctx,
        spec.prefer_q4,
        spec.lora_path.as_deref(),
        spec.loop_opts.as_ref(),
    )?;
    let dstreamer = if spec.use_spec {
        if let Some(ref dp) = spec.dstreamer_path {
            if std::path::Path::new(dp).exists() {
                match DStreamerDrafter::load(std::path::Path::new(dp), &engine, spec.prefer_q4) {
                    Ok(ds) => {
                        ds.configure_target(&mut engine)?;
                        Some(ds)
                    }
                    Err(e) if spec.ubt_path.is_some() => {
                        eprintln!("rad serve: dStreamer unavailable for {} ({e}), falling back to DFlash-2", dp);
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let mut ubtree = if spec.use_spec && dstreamer.is_none() {
        if let Some(ref up) = spec.ubt_path {
            if std::path::Path::new(up).exists() {
                Some(UBTreeDrafter::load(std::path::Path::new(up), spec.ctx, spec.prefer_q4)?)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let mtp = if spec.use_spec && dstreamer.is_none() && ubtree.is_none() {
        if let Some(ref mp) = spec.mtp_path {
            if std::path::Path::new(mp).exists() {
                QwenMtpDrafter::load(std::path::Path::new(mp), &engine, spec.prefer_q4).ok()
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let vision = if let Some(ref vp) = spec.mmproj_path {
        if std::path::Path::new(vp).exists() {
            Some(VisionEncoder::load(std::path::Path::new(vp))?)
        } else {
            None
        }
    } else {
        None
    };
    let force_suffix = std::env::var("RAD_SUFFIX_SPEC").map(|v| v == "1").unwrap_or(false);
    let suffix_enabled = dstreamer.is_none()
        && ubtree.is_none()
        && mtp.is_none()
        && engine.supports_suffix_spec()
        && (spec.use_spec || force_suffix)
        && std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true);
    let max_seqs = engine.enable_multi(want_seqs).unwrap_or(1);
    if max_seqs > 1 && engine.supports_multi_spec() {
        if let Some(ref mut dr) = ubtree {
            let _ = dr.enable_multi(max_seqs);
        }
    }
    let warm_n = if rad_tenstorrent::resident::is_tt_backend_requested() {
        64usize
    } else if engine.max_batch >= 4096 && engine.max_ctx > 8200 {
        8192usize
    } else if engine.max_batch >= 4096 && engine.max_ctx > 4100 {
        4096usize
    } else {
        128usize
    };
    if engine.max_batch >= 128 && engine.max_ctx > warm_n + 2 && !cfg!(target_os = "macos") {
        let warm_toks = vec![1i32; warm_n];
        if let Ok(t0) = engine.prefill_seq(0, &warm_toks) { let _ = engine.step_seq(0, t0); engine.reset_seq(0); }
    }
    if max_seqs >= 4 && engine.cfg.n_expert >= 64 {
        engine.warm_multi_graphs(&[4, 8]);
        if let Some(ref mut dr) = ubtree {
            dr.share_stream(engine.hip_stream());
            engine.warm_multi_verify_graphs(dr, &[(1, 3), (1, 4), (1, 8), (2, 8), (3, 8), (4, 8), (5, 6), (6, 5), (7, 3), (8, 3), (7, 4), (8, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)]);
        }
    }
    Ok(LoadedStdEngine { engine, ubtree, dstreamer, mtp, vision, max_seqs, suffix_enabled })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_standard_worker(
    mut engine: StandardLlm,
    mut ubtree: Option<UBTreeDrafter>,
    ubtree_nodes: usize,
    dstreamer: Option<DStreamerDrafter>,
    mtp: Option<QwenMtpDrafter>,
    mtp_depth: usize,
    vision: Option<VisionEncoder>,
    image_tok_id: Option<i32>,
    reload_spec: StdReloadSpec,
    vocab_grammar: Arc<VocabGrammarTable>,
    metrics: Arc<Metrics>,
    ui: Arc<UiTelemetry>,
    model_name: String,
    prefill_chunk_size: usize,
    mut rx: mpsc::UnboundedReceiver<GenJob>,
    ready_tx: std::sync::mpsc::SyncSender<()>,
    tp: Option<TpCoordinator>,
) {
    let tp_ref = tp.as_ref();
    let think_topk = std::env::var("RAD_THINK_TOPK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| if engine.cfg.arch_name.contains("qwen4") && engine.cfg.n_expert > 0 { 12 } else { 0 });
    let think_topk_min = std::env::var("RAD_THINK_TOPK_MIN").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(2048);
    let (think_open_id, think_close_id) = if engine.cfg.arch_name.contains("qwen4") {
        (Some(248068i32), Some(248069i32))
    } else {
        (None, None)
    };
    let want_seqs = std::env::var("RAD_STD_MAX_SEQS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 256);
    let force_suffix = std::env::var("RAD_SUFFIX_SPEC").map(|v| v == "1").unwrap_or(false);
    let suffix_enabled = dstreamer.is_none()
        && ubtree.is_none()
        && mtp.is_none()
        && engine.supports_suffix_spec()
        && (reload_spec.use_spec || force_suffix)
        && std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true);
    let max_seqs = tp_exec(tp_ref, || TpCmd::EnableMulti { max_seqs: want_seqs }, || engine.enable_multi(want_seqs)).unwrap_or(1);
    if max_seqs > 1 && engine.supports_multi_spec() {
        if let Some(ref mut dr) = ubtree {
            let _ = dr.enable_multi(max_seqs);
        }
    }
    if tp_ref.is_none() {
        if let Some(ref mut dr) = ubtree {
            dr.share_stream(engine.hip_stream());
        }
    }
    if engine.max_batch >= 128 && engine.max_ctx > 130 && !cfg!(target_os = "macos") {
        let wn = if rad_tenstorrent::resident::is_tt_backend_requested() {
            128usize
        } else if engine.max_batch >= 4096 && engine.max_ctx > 8200 {
            8192usize
        } else {
            engine.max_batch.min(4096).min(engine.max_ctx.saturating_sub(2))
        };
        let warm_toks = vec![1i32; wn];
        if let Ok(t0) = tp_exec(tp_ref, || TpCmd::PrefillSeq { seq: 0, tokens: warm_toks.clone() }, || engine.prefill_seq(0, &warm_toks)) {
            let _ = tp_exec(tp_ref, || TpCmd::StepSeq { seq: 0, tok: t0 }, || engine.step_seq(0, t0));
            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: 0 }, || engine.reset_seq(0));
        }
    }
    if engine.cfg.n_expert >= 64 && tp_ref.is_none() && !rad_tenstorrent::resident::is_tt_backend_requested() {
        if max_seqs >= 4 {
            engine.warm_multi_graphs(&[4, 8]);
        }
        if let Some(ref mut dr) = ubtree {
            engine.warm_multi_verify_graphs(dr, &[(1, 3), (1, 4), (1, 8), (2, 8), (3, 8), (4, 8), (5, 6), (6, 5), (7, 3), (8, 3), (7, 4), (8, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)]);
        }
    }
    let _ = ready_tx.send(());
    let mut loaded: Option<LoadedStdEngine> = Some(LoadedStdEngine {
        engine,
        ubtree,
        dstreamer,
        mtp,
        vision,
        max_seqs,
        suffix_enabled,
    });
    let mut free_seqs: Vec<usize> = (0..max_seqs).rev().collect();
    let mut active: Vec<StdActiveSlot> = Vec::new();
    let mut prefilling: Vec<StdPrefillSlot> = Vec::new();
    let mut pending: Vec<GenJob> = Vec::new();
    let mut sys_snaps: Vec<PrefixEntry> = Vec::new();
    let mut last_snap: Option<PrefixEntry> = None;
    let mut last_ds_ring_snap: Option<(u64, Vec<i32>, rad_core::dstreamer::DStreamerRingSnap)> = None;
    let mut sys_ds_snaps: Vec<(u64, StdPrefixSnap, rad_core::dstreamer::DStreamerRingSnap)> = Vec::new();
    let mut tt_prefix_cache = TtPrefixCache::new(
        loaded.as_ref().map(|b| b.engine.tt_prefix_slot_count()).unwrap_or(0),
    );
    let mut pending_tt_commit: Option<(u64, usize, Vec<i32>)> = None;
    let mut ds_ext_req_uid: u64 = 0;
    let mut ds_ext_cooldown: u32 = 0;
    let mflash = if tp_ref.is_some() {
        None
    } else {
        loaded.as_ref().and_then(|b| {
            crate::mflash_hook::open_mflash_for_std(
                &reload_spec.model_path,
                &b.engine,
                b.ubtree.is_some(),
                b.mtp.is_some(),
                &metrics,
                &ui,
            )
        })
    };
    let mut suffix_corpus: Option<SuffixCorpus> = SuffixCorpus::from_env();
    let mut suffix_stats = AdaptiveSuffixStats::new();
    let mut spec_cost = {
        let (is_moe, n_exp, k_exp) = loaded
            .as_ref()
            .map(|b| (b.engine.cfg.n_expert > 0, b.engine.cfg.n_expert, b.engine.cfg.n_expert_used.max(1)))
            .unwrap_or((false, 0, 0));
        SpecCostModel::new(is_moe, n_exp, k_exp)
    };
    let mut ds_multi_acc_ema: f32 = 2.0;
    let mut ds_multi_rounds: u64 = 0;
    let mut ds_multi_cooldown: u32 = 0;
    let mut last_active = Instant::now();
    let mut last_multi_at: Option<Instant> = None;

    loop {
        if ui.take_clear_cache() {
            sys_snaps.clear();
            last_snap = None;
            last_ds_ring_snap = None;
            sys_ds_snaps.clear();
            tt_prefix_cache.clear();
            if let Some(ref mf) = mflash {
                mf.clear();
                crate::mflash_hook::mflash_sync_telemetry(Some(mf), &metrics, &ui);
            }
            if let Some(ref mut c) = suffix_corpus {
                c.reset();
            }
            suffix_stats.reset();
            ui.set_prefix_cache_stats(0, 0);
        }
        metrics.requests_active.store(active.len() as i64, Ordering::Relaxed);
        metrics.requests_queued.store(pending.len() as i64, Ordering::Relaxed);
        if active.is_empty() && prefilling.is_empty() && ui.has_llm_unload_pending() {
            if ui.take_llm_unload() {
                if let Some(b) = loaded.take() {
                    if let Some(ls) = last_snap.take() {
                        if ls.target.kv_in_place {
                            crate::mflash_hook::mflash_spill_in_place(
                                mflash.as_ref(),
                                &b.engine,
                                b.ubtree.as_ref(),
                                b.mtp.as_ref(),
                                ls,
                                &metrics,
                                &ui,
                            );
                        }
                    }
                    if let Some(ref mf) = mflash {
                        mf.flush();
                        crate::mflash_hook::mflash_sync_telemetry(Some(mf), &metrics, &ui);
                    }
                    sys_snaps.clear();
                    drop(b);
                    rad_core::clear_gpu_caches();
                    ui.set_prefix_cache_stats(0, 0);
                    ui.set_llm_resident(false);
                    ui.release_vram_owner(1);
                    ui.push_log("info", "memory", format!("{model_name} yielded VRAM to other worker"));
                }
            }
        }
        if active.is_empty() && prefilling.is_empty() && pending.is_empty() {
            metrics.requests_prefilling.store(0, Ordering::Relaxed);
            let mut idle_ticks: u32 = 0;
            loop {
                match rx.try_recv() {
                    Ok(job) => {
                        pending.push(job);
                        break;
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        if let Some(ref mf) = mflash {
                            mf.flush();
                        }
                        sys_snaps.clear();
                        let _ = last_snap.take();
                        if loaded.take().is_some() {
                            rad_core::clear_gpu_caches();
                            ui.set_llm_resident(false);
                            ui.release_vram_owner(1);
                        }
                        return;
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {}
                }
                if loaded.is_none() || (idle_ticks % 50) == 0 {
                    if ui.take_clear_cache() {
                        sys_snaps.clear();
                        last_snap = None;
            last_ds_ring_snap = None;
            sys_ds_snaps.clear();
            tt_prefix_cache.clear();
                        if let Some(ref mut b) = loaded {
                            b.engine.clear_gpu_in_place_snap();
                        }
                        if let Some(ref mf) = mflash {
                            mf.clear();
                            crate::mflash_hook::mflash_sync_telemetry(Some(mf), &metrics, &ui);
                        }
                        ui.set_prefix_cache_stats(0, 0);
                    }
                    let rt = ui.get_settings();
                    let should_unload = tp_ref.is_none() && (ui.take_llm_unload()
                        || (loaded.is_some()
                            && rt.smart_unload_enabled
                            && last_active.elapsed().as_secs() >= rt.idle_unload_secs.max(15)));
                    if should_unload {
                        if let Some(b) = loaded.take() {
                            if let Some(ls) = last_snap.take() {
                                if ls.target.kv_in_place {
                                    crate::mflash_hook::mflash_spill_in_place(
                                        mflash.as_ref(),
                                        &b.engine,
                                        b.ubtree.as_ref(),
                                        b.mtp.as_ref(),
                                        ls,
                                        &metrics,
                                        &ui,
                                    );
                                }
                            }
                            if let Some(ref mf) = mflash {
                                mf.flush();
                                crate::mflash_hook::mflash_sync_telemetry(Some(mf), &metrics, &ui);
                            }
                            sys_snaps.clear();
                            drop(b);
                            rad_core::clear_gpu_caches();
                            ui.set_prefix_cache_stats(0, 0);
                            ui.set_llm_resident(false);
                            ui.release_vram_owner(1);
                            ui.push_log("info", "memory", format!("{model_name} unloaded to standby"));
                        }
                    }
                    if ui.take_llm_load() && loaded.is_none() {
                        ui.set_llm_loading(true);
                        if ui.acquire_vram_owner(1, 300_000) {
                            let t0 = Instant::now();
                            match load_std_engine_bundle(&reload_spec, want_seqs) {
                                Ok(b) => {
                                    free_seqs = (0..b.max_seqs).rev().collect();
                                    loaded = Some(b);
                                    last_active = Instant::now();
                                    ui.set_llm_resident(true);
                                    ui.push_log("info", "memory", format!("{model_name} loaded in {:.2}s", t0.elapsed().as_secs_f64()));
                                }
                                Err(e) => {
                                    ui.set_llm_loading(false);
                                    ui.release_vram_owner(1);
                                    ui.push_log("error", "memory", format!("{model_name} load failed: {e}"));
                                }
                            }
                        } else {
                            ui.set_llm_loading(false);
                        }
                    }
                }
                idle_ticks = idle_ticks.wrapping_add(1);
                if loaded.is_some() {
                    std::thread::sleep(std::time::Duration::from_micros(500));
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            }
        }
        while let Ok(job) = rx.try_recv() {
            pending.push(job);
        }
        metrics.requests_queued.store(pending.len() as i64, Ordering::Relaxed);

        if loaded.is_none() && !pending.is_empty() {
            ui.set_llm_loading(true);
            if !ui.acquire_vram_owner(1, 300_000) {
                ui.set_llm_loading(false);
                let msg = format!("{model_name} timed out waiting for image worker to release GPU VRAM");
                ui.push_log("error", "memory", msg.clone());
                for job in pending.drain(..) {
                    let _ = job.tx.send(GenEvent::Error(msg.clone()));
                }
                continue;
            }
            let t0 = Instant::now();
            match load_std_engine_bundle(&reload_spec, want_seqs) {
                Ok(b) => {
                    free_seqs = (0..b.max_seqs).rev().collect();
                    loaded = Some(b);
                    ui.set_llm_resident(true);
                    ui.push_log("info", "memory", format!("{model_name} reloaded on demand in {:.2}s", t0.elapsed().as_secs_f64()));
                }
                Err(e) => {
                    ui.set_llm_loading(false);
                    ui.release_vram_owner(1);
                    let msg = format!("{model_name} reload failed: {e}");
                    ui.push_log("error", "memory", msg.clone());
                    for job in pending.drain(..) {
                        let _ = job.tx.send(GenEvent::Error(msg.clone()));
                    }
                    continue;
                }
            }
        }
        last_active = Instant::now();
        let le = match loaded.as_mut() {
            Some(l) => l,
            None => continue,
        };
        let mut engine = &mut le.engine;
        let ubtree = &mut le.ubtree;
        let dstreamer = &mut le.dstreamer;
        let mtp = &mut le.mtp;
        let vision = &mut le.vision;
        let suffix_enabled = le.suffix_enabled;
        let hybrid_profile = HybridArchProfile::from_model_flags(engine.cfg.n_expert > 0, engine.has_gdn());
        if let Some(ref mut ds) = dstreamer {
            ds.set_hybrid_profile(hybrid_profile);
        }

        let rt_cfg = ui.get_settings();
        let prefix_cache_enabled = rt_cfg.prefix_cache_enabled && engine.tt_qwen4.is_none() && engine.tt_muse().is_none();
        tt_prefix_cache.ensure_max_slots(engine.tt_prefix_slot_count());
        let tt_prefix_enabled = rt_cfg.prefix_cache_enabled
            && engine.tt_qwen4.is_some()
            && engine.tt_prefix_slot_count() > 0
            && std::env::var("RAD_TT_PREFIX_CACHE").map(|v| v != "0").unwrap_or(true);
        let tt_min_prefix = std::env::var("RAD_TT_PREFIX_MIN_TOKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64usize);
        let runtime_spec_enabled = rt_cfg.spec_enabled;
        if let Some((uid, _, _)) = pending_tt_commit {
            let keep_solo_ds = active.len() == 1
                && active[0].seq == 0
                && active[0].job.req_uid == uid
                && pending.is_empty()
                && prefilling.is_empty()
                && dstreamer.is_some()
                && runtime_spec_enabled
                && active[0].grammar.is_none()
                && (active[0].greedy || (active[0].job.sampling.repetition_penalty - 1.0).abs() < 1e-4);
            if !keep_solo_ds {
                if let Some((_, _, p)) = pending_tt_commit.take() {
                    if active.iter().any(|s| s.seq == 0 && s.job.req_uid == uid) {
                        let _ = engine.commit_ubtree_async(&p);
                    }
                }
            }
        }
        if prefix_cache_enabled && !pending.is_empty() {
            crate::mflash_hook::mflash_prefetch_pending(
                mflash.as_ref(),
                &pending,
                runtime_spec_enabled,
                mtp.is_some(),
                ubtree.is_some(),
            );
        }
        let max_multi_spec_users = std::env::var("RAD_MULTI_SPEC_MAX_USERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(256);

        if active.len() >= 2 || pending.len() >= 2 {
            last_multi_at = Some(Instant::now());
        }
        let tt_batch_prefill = engine.tt_qwen4.is_some() || engine.tt_muse().is_some();
        if prefilling.is_empty() && !pending.is_empty() && free_seqs.len() >= 2 && (engine.supports_multi_spec() || tt_batch_prefill) {
            let recent_multi = last_multi_at.map(|t| t.elapsed() < std::time::Duration::from_secs(2)).unwrap_or(false);
            if active.is_empty() && (pending.len() >= 2 || recent_multi) && pending[0].prompt_ids.len() <= 2048 && !pending[0].echo_logprobs && !pending[0].json_grammar {
                let max_polls = if free_seqs.len() >= 32 { 60 } else { 10 };
                let quiet_lim = if free_seqs.len() >= 32 { 5u8 } else { 2u8 };
                let mut quiet = 0u8;
                for _ in 0..max_polls {
                    if pending.len() >= free_seqs.len() { break; }
                    let before = pending.len();
                    std::thread::sleep(std::time::Duration::from_millis(if before == 1 { 2 } else { 1 }));
                    while let Ok(job) = rx.try_recv() { pending.push(job); }
                    if pending.len() >= 2 { last_multi_at = Some(Instant::now()); }
                    if pending.len() >= free_seqs.len() { break; }
                    if pending.len() == before { quiet += 1; if before == 1 || quiet >= quiet_lim { break; } } else { quiet = 0; }
                }
            }
            while !pending.is_empty() && free_seqs.len() >= 2 {
                metrics.requests_queued.store(pending.len() as i64, Ordering::Relaxed);
                let batch_lim = pending.len().min(free_seqs.len()).min(256);
                let mut take_n = 0usize;
                let mut sum_tok = 0usize;
                for j in pending.iter().take(batch_lim) {
                    let pn = j.prompt_ids.len();
                    if pn == 0 || pn > 2048 || pn >= engine.max_ctx || !j.images.is_empty() || j.echo_logprobs || j.json_grammar || (!tt_batch_prefill && sum_tok + pn > engine.max_batch) { break; }
                    sum_tok += pn;
                    take_n += 1;
                }
                if take_n < 2 { break; }
                engine.clear_gpu_in_place_snap();
                if let Some(ls) = last_snap.take() {
                    if ls.target.kv_in_place {
                        crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, ubtree.as_ref(), mtp.as_ref(), ls, &metrics, &ui);
                    } else {
                        last_snap = Some(ls);
                    }
                }
                free_seqs.sort_unstable_by(|a, b| b.cmp(a));
                let jobs: Vec<GenJob> = pending.drain(..take_n).collect();
                let seqs: Vec<usize> = (0..take_n).map(|_| free_seqs.pop().unwrap()).collect();
                let total_after = active.len() + take_n;
                let want_ubt_batch = !tt_batch_prefill && runtime_spec_enabled && total_after <= max_multi_spec_users && ubtree.as_ref().map(|dr| seqs.iter().all(|&sq| sq < dr.multi_max_seqs())).unwrap_or(false);
                let want_ds_batch = runtime_spec_enabled && total_after <= max_multi_spec_users && dstreamer.as_ref().map(|ds| ds.has_tap_ring()).unwrap_or(false);
                let tp = Instant::now();
                metrics.requests_prefilling.store(take_n as i64, Ordering::Relaxed);
                for (idx, j) in jobs.iter().enumerate() { ui.on_slot_prefill_start(seqs[idx], j.endpoint, j.prompt_ids.len(), j.max_tokens); }
                let prompt_slices: Vec<&[i32]> = jobs.iter().map(|j| j.prompt_ids.as_slice()).collect();
                match tp_exec(
                    tp_ref,
                    || TpCmd::PrefillMulti { seqs: seqs.clone(), prompts: jobs.iter().map(|j| j.prompt_ids.clone()).collect() },
                    || engine.prefill_multi_seqs_ext(&seqs, &prompt_slices, if want_ubt_batch { ubtree.as_mut() } else { None }, if want_ds_batch { dstreamer.as_mut() } else { None }),
                ) {
                    Ok(first_toks) => {
                        let pp_s = tp.elapsed().as_secs_f64();
                        let pp_ms = pp_s * 1000.0;
                        metrics.requests_prefilling.store(0, Ordering::Relaxed);
                        let mut gpu_reqs: Vec<(usize, f32, i32, f32, f32, u64)> = Vec::new();
                        let mut jobs = jobs;
                        for (idx, job) in jobs.iter_mut().enumerate() {
                            if !(job.sampling.is_greedy() && !job.json_grammar) && (job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                                let sd = job.sampling.seed;
                                job.sampling.seed = sd.wrapping_add(1);
                                gpu_reqs.push((idx, job.sampling.temperature, job.sampling.top_k as i32, job.sampling.top_p, job.sampling.min_p, sd));
                            }
                        }
                        let gpu_toks = if gpu_reqs.is_empty() {
                            None
                        } else {
                            engine.sample_multi_logits_gpu_batch(&gpu_reqs).ok()
                        };
                        let mut gpu_pos = 0usize;
                        for (idx, (mut job, t_arg)) in jobs.into_iter().zip(first_toks.into_iter()).enumerate() {
                            let seq = seqs[idx];
                            let prompt_n = job.prompt_ids.len();
                            let greedy = job.sampling.is_greedy() && !job.json_grammar;
                            let cur_tok = if greedy {
                                t_arg
                            } else if (job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                                let st = gpu_toks.as_ref().and_then(|v| v.get(gpu_pos).copied()).unwrap_or(t_arg);
                                gpu_pos += 1;
                                st
                            } else if let Ok(logits) = engine.copy_logits_multi(idx) {
                                sample_from_logits(&logits, &[], &mut job.sampling)
                            } else {
                                t_arg
                            };
                            let _ = job.tx.send(GenEvent::Prefill { prompt_n, cached_n: 0, pp_ms });
                            metrics.prompt_tokens_total.fetch_add(prompt_n as u64, Ordering::Relaxed);
                            metrics.prefill_us_total.fetch_add((pp_s * 1e6 / take_n as f64) as u64, Ordering::Relaxed);
                            metrics.observe_ttft(pp_s);
                            ui.on_slot_prefill_done(seq, prompt_n, 0, pp_ms, if want_ds_batch { "dstreamer" } else if want_ubt_batch { "dflash" } else { "none" });
                            let suffix = if runtime_spec_enabled {
                                let mut si = SuffixIndex::new();
                                si.index_prompt(&job.prompt_ids);
                                si.push(cur_tok);
                                Some(si)
                            } else {
                                None
                            };
                            let hybrid = if runtime_spec_enabled {
                                let mut hd = HybridDrafter::new(hybrid_profile);
                                hd.index_prompt(&job.prompt_ids);
                                hd.push(cur_tok);
                                Some(hd)
                            } else {
                                None
                            };
                            let in_thinking = think_open_id.is_some() && job.prompt_ids.last().copied() == think_open_id && Some(cur_tok) != think_close_id;
                            active.push(StdActiveSlot { seq, job, cur_tok, emitted: 0, prompt_n, cached_n: 0, pp_ms, greedy, ubtree_synced: want_ubt_batch, mtp_synced: false, suffix, hybrid, grammar: None, recent: Vec::new(), started_at: Instant::now(), spec_acc_ema: 0.0, spec_ema_m: 1.4, spec_ema_t: 2.0, spec_rounds: 0, spec_wide: false, spec_narrow: false, in_thinking, think_toks: 0, first_emitted: false, loop_detector: rad_http::LoopDetector::new(), loop_checked_len: 0 });
                        }
                        metrics.requests_active.store(active.len() as i64, Ordering::Relaxed);
                        while let Ok(job) = rx.try_recv() { pending.push(job); }
                    }
                    Err(_) => {
                        metrics.requests_prefilling.store(0, Ordering::Relaxed);
                        for sq in seqs { tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: sq }, || engine.reset_seq(sq)); free_seqs.push(sq); }
                        for j in jobs.into_iter().rev() { pending.insert(0, j); }
                        break;
                    }
                }
            }
        }

        let mixed_pf_on = std::env::var("RAD_MIXED_PREFILL_DECODE").map(|v| v != "0").unwrap_or(true);
        let defer_pending_to_mixed = mixed_pf_on
            && prefilling.is_empty()
            && tp_ref.is_none()
            && !active.is_empty()
            && !pending.is_empty()
            && !free_seqs.is_empty()
            && runtime_spec_enabled
            && engine.supports_multi_spec()
            && ubtree.as_ref().map(|dr| {
                active.len() < dr.multi_max_seqs()
                    && active.iter().all(|slot| {
                        slot.ubtree_synced
                            && slot.seq < dr.multi_max_seqs()
                            && slot.grammar.is_none()
                            && (slot.greedy || (slot.job.sampling.repetition_penalty - 1.0).abs() < 1e-4)
                            && engine.seq_pos(slot.seq) + dr.block_size + 2 < engine.slot_max_ctx(slot.seq)
                            && dr.slot_ctx_len(slot.seq) + dr.block_size + 2 < dr.slot_max_ctx(slot.seq)
                    })
                    && pending[0].prompt_ids.len() >= 1
                    && pending[0].prompt_ids.len() <= 512
                    && pending[0].images.is_empty()
                    && !pending[0].echo_logprobs
                    && !pending[0].json_grammar
                    && (pending[0].sampling.is_greedy() || (pending[0].sampling.repetition_penalty - 1.0).abs() < 1e-4)
            }).unwrap_or(false);

        while !defer_pending_to_mixed && !pending.is_empty() && !free_seqs.is_empty() {
            let mut job = pending.remove(0);
            let mut prompt_n = job.prompt_ids.len();
            if rt_cfg.smart_unload_enabled && prompt_n >= 65536 {
                if ui.is_image_resident() { ui.request_image_unload(); }
                if ui.is_audio_resident() { ui.request_audio_unload(); }
                if ui.is_video_resident() { ui.request_video_unload(); }
                if ui.is_mesh3d_resident() { ui.request_mesh3d_unload(); }
            }
            if prompt_n == 0 || prompt_n >= engine.max_ctx {
                let _ = job.tx.send(GenEvent::Error(format!(
                    "prompt length {prompt_n} out of range (max_ctx={})",
                    engine.max_ctx
                )));
                continue;
            }
            free_seqs.sort_unstable_by(|a, b| b.cmp(a));
            let need_ctx = prompt_n + job.max_tokens.min(2048);
            let preserve_seq0 = active.is_empty()
                && free_seqs.len() >= 2
                && free_seqs.last() == Some(&0)
                && !job.echo_logprobs
                && job.images.is_empty()
                && prompt_n <= 4096
                && last_snap
                    .as_ref()
                    .map(|ls| {
                        ls.target.kv_in_place
                            && ls.target.tokens.len() >= 4096
                            && !(ls.salt == job.cache_salt
                                && ls.target.tokens.len() < prompt_n
                                && job.prompt_ids.starts_with(&ls.target.tokens))
                    })
                    .unwrap_or(false);
            let pick_idx = if preserve_seq0 && engine.slot_max_ctx(free_seqs[free_seqs.len() - 2]) > prompt_n {
                Some(free_seqs.len() - 2)
            } else {
                free_seqs
                    .iter()
                    .rposition(|&sq| engine.slot_max_ctx(sq) > need_ctx)
                    .or_else(|| free_seqs.iter().rposition(|&sq| engine.slot_max_ctx(sq) > prompt_n))
            };
            let Some(pick_idx) = pick_idx else {
                pending.insert(0, job);
                break;
            };
            let seq = free_seqs.remove(pick_idx);
            if job.echo_logprobs {
                metrics.requests_prefilling.store(1, Ordering::Relaxed);
                let tp = Instant::now();
                if job.endpoint == "/v1/systemone/choice_logits"
                    && job.max_tokens > 0
                    && job.prompt_ids.len() > job.max_tokens
                    && tp_ref.is_none()
                {
                    let split = job.prompt_ids.len() - job.max_tokens;
                    let prefix_ids = &job.prompt_ids[..split];
                    let cand_ids = &job.prompt_ids[split..];
                    let mut start_pos = 0usize;
                    let mut cached_n = 0usize;
                    if prefix_cache_enabled {
                        if let Some(hit) = pick_prefix_entry(&sys_snaps, &last_snap, prefix_ids, false, false, job.cache_salt, false) {
                            if engine.restore_prefix_seq(seq, &hit.target).is_ok() {
                                start_pos = hit.target.tokens.len();
                                cached_n = start_pos;
                                metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                            }
                        }
                    }
                    let pf_res = if start_pos > 0 {
                        let mut last_r = Ok(0i32);
                        let mut off = start_pos;
                        while off < prefix_ids.len() {
                            let end = (off + engine.max_batch).min(prefix_ids.len());
                            match engine.prefill_seq_chunk(seq, &prefix_ids[off..end], off, end == prefix_ids.len()) {
                                Ok(Some(t)) => last_r = Ok(t),
                                Ok(None) => {}
                                Err(e) => { last_r = Err(e); break; }
                            }
                            off = end;
                        }
                        last_r
                    } else {
                        engine.prefill_seq(seq, prefix_ids)
                    };
                    match pf_res {
                        Ok(_) => {
                            if prefix_cache_enabled && seq == 0 && prefix_ids.len() >= 64 && cached_n + 16 < prefix_ids.len() {
                                if let Ok(snap) = engine.save_prefix_snapshot_ext(prefix_ids, std::ptr::null(), false) {
                                    last_snap = Some(PrefixEntry { salt: job.cache_salt, target: snap, ubt: None, mtp: None });
                                }
                            }
                            let lg_res = if seq == 0 { engine.copy_logits() } else { engine.copy_logits_multi(0) };
                            match lg_res {
                                Ok(logits) => {
                                    let cand_logits: Vec<f32> = cand_ids
                                        .iter()
                                        .map(|&tid| {
                                            if tid >= 0 && (tid as usize) < logits.len() {
                                                logits[tid as usize]
                                            } else {
                                                -1e9f32
                                            }
                                        })
                                        .collect();
                                    let pp_ms = tp.elapsed().as_secs_f64() * 1000.0;
                                    let _ = job.tx.send(GenEvent::Prefill { prompt_n: prefix_ids.len(), cached_n, pp_ms });
                                    let _ = job.tx.send(GenEvent::PromptLogprobs(cand_logits));
                                    let _ = job.tx.send(GenEvent::Done { finish_reason: "stop", pred_n: 0, dec_ms: 0.0 });
                                }
                                Err(e) => {
                                    let _ = job.tx.send(GenEvent::Error(format!("choice logits copy error: {e}")));
                                }
                            }
                        }
                        Err(e) => {
                            let _ = job.tx.send(GenEvent::Error(format!("choice logits prefill error: {e}")));
                        }
                    }
                    metrics.requests_prefilling.store(0, Ordering::Relaxed);
                    engine.reset_seq(seq);
                    free_seqs.push(seq);
                    continue;
                }
                engine.clear_gpu_in_place_snap();
                if let Some(ls) = last_snap.take() {
                    if ls.target.kv_in_place {
                        crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, ubtree.as_ref(), mtp.as_ref(), ls, &metrics, &ui);
                    } else {
                        last_snap = Some(ls);
                    }
                }
                match tp_exec(tp_ref, || TpCmd::EvalLogprobs { tokens: job.prompt_ids.clone() }, || engine.eval_prompt_logprobs(&job.prompt_ids)) {
                    Ok((lps, first_tok)) => {
                        let pp_s = tp.elapsed().as_secs_f64();
                        let pp_ms = pp_s * 1000.0;
                        let _ = job.tx.send(GenEvent::Prefill { prompt_n, cached_n: 0, pp_ms });
                        let _ = job.tx.send(GenEvent::PromptLogprobs(lps));
                        let pred_n = if job.max_tokens >= 1 {
                            let _ = job.tx.send(GenEvent::Token(first_tok as u32));
                            1
                        } else {
                            0
                        };
                        let _ = job.tx.send(GenEvent::Done { finish_reason: "length", pred_n, dec_ms: 0.0 });
                    }
                    Err(e) => {
                        let _ = job.tx.send(GenEvent::Error(format!("logprobs error: {e}")));
                    }
                }
                metrics.requests_prefilling.store(0, Ordering::Relaxed);
                tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq }, || engine.reset_seq(seq));
                free_seqs.push(seq);
                continue;
            }
            metrics.requests_prefilling.store(1, Ordering::Relaxed);
            ui.on_slot_prefill_start(seq, job.endpoint, prompt_n, job.max_tokens);
            let tp = Instant::now();
            let greedy = job.sampling.is_greedy() && !job.json_grammar;
            let mut grammar = if job.json_grammar {
                Some(JsonGrammarState::new_json())
            } else {
                None
            };
            let mut ubtree_synced = false;
            let mut mtp_synced = false;
            let mut cached_n = 0usize;
            let mut first_already_emitted = false;
            let mut early_prefill_s: Option<f64> = None;
            let mut early_decode_start: Option<Instant> = None;
            let mut cur_tok = if !job.images.is_empty() {
                let vis = match vision.as_mut() {
                    Some(v) => v,
                    None => {
                        let _ = job.tx.send(GenEvent::Error(format!(
                            "request includes {} image(s), but vision encoder is not loaded (provide --mmproj / mmproj-F16.gguf)",
                            job.images.len()
                        )));
                        metrics.requests_prefilling.store(0, Ordering::Relaxed);
                        free_seqs.push(seq);
                        continue;
                    }
                };
                let img_id = match image_tok_id {
                    Some(id) => id,
                    None => {
                        let _ = job.tx.send(GenEvent::Error(format!(
                            "request includes {} image(s), but tokenizer has no image pad token",
                            job.images.len()
                        )));
                        metrics.requests_prefilling.store(0, Ordering::Relaxed);
                        free_seqs.push(seq);
                        continue;
                    }
                };
                let mut img_embeds: Vec<(Vec<f32>, usize)> = Vec::with_capacity(job.images.len());
                let mut enc_err: Option<String> = None;
                for url in &job.images {
                    match vis.encode_data_url_dynamic(url) {
                        Ok(pair) => img_embeds.push(pair),
                        Err(e) => {
                            enc_err = Some(format!("vision encode failed: {e}"));
                            break;
                        }
                    }
                }
                if let Some(err) = enc_err {
                    let _ = job.tx.send(GenEvent::Error(err));
                    metrics.requests_prefilling.store(0, Ordering::Relaxed);
                    free_seqs.push(seq);
                    continue;
                }
                let mut exp_toks: Vec<i32> = Vec::with_capacity(
                    job.prompt_ids.len() + img_embeds.iter().map(|(_, n)| *n).sum::<usize>(),
                );
                let mut img_spans: Vec<(usize, usize)> = Vec::new();
                let mut img_idx = 0usize;
                for &tid in &job.prompt_ids {
                    if tid == img_id && img_idx < img_embeds.len() {
                        let start = exp_toks.len();
                        let n_vis = img_embeds[img_idx].1;
                        for _ in 0..n_vis {
                            exp_toks.push(img_id);
                        }
                        img_spans.push((start, img_idx));
                        img_idx += 1;
                    } else {
                        exp_toks.push(tid);
                    }
                }
                if img_spans.is_empty() {
                    let _ = job.tx.send(GenEvent::Error(format!(
                        "request includes {} image(s), but prompt contained no image placeholder token",
                        job.images.len()
                    )));
                    metrics.requests_prefilling.store(0, Ordering::Relaxed);
                    free_seqs.push(seq);
                    continue;
                }
                if exp_toks.len() >= engine.max_ctx {
                    let _ = job.tx.send(GenEvent::Error(format!(
                        "multimodal prompt length {} exceeds max_ctx {}",
                        exp_toks.len(),
                        engine.max_ctx
                    )));
                    metrics.requests_prefilling.store(0, Ordering::Relaxed);
                    free_seqs.push(seq);
                    continue;
                }
                job.prompt_ids = exp_toks;
                prompt_n = job.prompt_ids.len();
                if let Some(ls) = last_snap.take() {
                    if ls.target.kv_in_place {
                        crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, ubtree.as_ref(), mtp.as_ref(), ls, &metrics, &ui);
                    } else {
                        last_snap = Some(ls);
                    }
                }
                if seq == 0 {
                    engine.clear_gpu_in_place_snap();
                    last_ds_ring_snap = None;
                }
                let span_refs: Vec<(usize, &[f32])> = img_spans
                    .iter()
                    .map(|&(start, idx)| (start, img_embeds[idx].0.as_slice()))
                    .collect();
                if dstreamer.as_ref().map(|d| d.has_tap_ring()).unwrap_or(false) && tp_ref.is_none() {
                    let ds = dstreamer.as_mut().unwrap();
                    match engine.prefill_dstreamer_ring_seq_with_embeds(
                        seq,
                        ds,
                        &job.prompt_ids,
                        &span_refs,
                        0,
                        None,
                        |_, t_arg| t_arg,
                    ) {
                        Ok((t_arg, _)) => t_arg,
                        Err(e) => {
                            let _ = job.tx.send(GenEvent::Error(format!("multimodal prefill error: {e}")));
                            metrics.requests_prefilling.store(0, Ordering::Relaxed);
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq }, || engine.reset_seq(seq));
                            free_seqs.push(seq);
                            continue;
                        }
                    }
                } else {
                    let can_ubt = runtime_spec_enabled
                        && !job.json_grammar
                        && job.max_tokens > 1
                        && ubtree
                            .as_ref()
                            .map(|dr| {
                                prompt_n + 64 < dr.max_ctx
                                    && (seq == 0 || (engine.supports_multi_spec() && seq < dr.multi_max_seqs()))
                            })
                            .unwrap_or(false);
                    let use_dr = if can_ubt { ubtree.as_mut() } else { None };
                    match engine.prefill_seq_with_embeds(seq, &job.prompt_ids, &span_refs, use_dr) {
                        Ok(t_arg) => {
                            ubtree_synced = can_ubt;
                            t_arg
                        }
                        Err(e) => {
                            let _ = job.tx.send(GenEvent::Error(format!("multimodal prefill error: {e}")));
                            metrics.requests_prefilling.store(0, Ordering::Relaxed);
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq }, || engine.reset_seq(seq));
                            free_seqs.push(seq);
                            continue;
                        }
                    }
                }
            } else if seq == 0
                && !job.json_grammar
                && job.max_tokens > 8
                && active.is_empty()
                && runtime_spec_enabled
                && ubtree.as_ref().map(|dr| prompt_n + 64 < dr.max_ctx).unwrap_or(false)
            {
                let dr = ubtree.as_mut().unwrap();
                let mut start_pos = 0usize;
                let mut _mf_guard: Option<Arc<rad_core::SnapBundle>> = None;
                let use_gpu_snap = prefix_cache_enabled && engine.gpu_in_place_supported();
                let gpu_match = if use_gpu_snap {
                    engine.gpu_in_place_match_len(job.cache_salt, &job.prompt_ids, true)
                } else {
                    None
                };
                if gpu_match == Some(prompt_n) {
                    if let Ok((n, t_arg)) = engine.restore_gpu_in_place_snap(true) {
                        let us = dr.save_prefix_snapshot_in_place(n);
                        if dr.restore_prefix_snapshot(&us).is_ok() {
                            cached_n = n;
                            metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                            metrics.prefix_cache_tokens_saved_total.fetch_add(n as u64, Ordering::Relaxed);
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
                            dr.index_prompt(&job.prompt_ids, first);
                            ubtree_synced = true;
                            first
                        } else {
                            engine.clear_gpu_in_place_snap();
                            0
                        }
                    } else {
                        engine.clear_gpu_in_place_snap();
                        0
                    }
                } else {
                if prefix_cache_enabled {
                    let best_mem = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, true, job.cache_salt, true)
                        .map(|h| h.target.tokens.len())
                        .unwrap_or(0)
                        .max(gpu_match.unwrap_or(0));
                    let mf_hit = crate::mflash_hook::mflash_load_longer(mflash.as_ref(), job.cache_salt, &job.prompt_ids, best_mem, false, true, &metrics, &ui);
                    let need_spill = mf_hit.is_some()
                        || pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, true, job.cache_salt, true)
                            .map(|h| !h.target.kv_in_place)
                            .unwrap_or(true);
                    if need_spill {
                        if let Some(ls) = last_snap.take() {
                            if ls.target.kv_in_place {
                                crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, Some(dr), mtp.as_ref(), ls, &metrics, &ui);
                            } else {
                                last_snap = Some(ls);
                            }
                        }
                    }
                    if let Some(hit) = mf_hit {
                        if tp_exec(tp_ref, || TpCmd::RestoreSnap { id: tp_snap_key(&hit.target.tokens, hit.target.kv_in_place) }, || engine.restore_prefix_snapshot(&hit.target)).is_ok() {
                            if let Some(ref us) = hit.ubt {
                                if dr.restore_prefix_snapshot(us).is_ok() {
                                    start_pos = hit.target.tokens.len();
                                    cached_n = start_pos;
                                    metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                    metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                                    _mf_guard = Some(hit);
                                }
                            }
                        }
                    } else if let Some(gn) = gpu_match.filter(|&gn| gn < prompt_n && gn >= best_mem) {
                        if engine.restore_gpu_in_place_snap(false).is_ok() {
                            let us = dr.save_prefix_snapshot_in_place(gn);
                            if dr.restore_prefix_snapshot(&us).is_ok() {
                                start_pos = gn;
                                cached_n = gn;
                                metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                metrics.prefix_cache_tokens_saved_total.fetch_add(gn as u64, Ordering::Relaxed);
                            }
                        }
                    } else if let Some(hit) = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, true, job.cache_salt, true) {
                        if tp_exec(tp_ref, || TpCmd::RestoreSnap { id: tp_snap_key(&hit.target.tokens, hit.target.kv_in_place) }, || engine.restore_prefix_snapshot(&hit.target)).is_ok() {
                            if let Some(ref us) = hit.ubt {
                                if dr.restore_prefix_snapshot(us).is_ok() {
                                    start_pos = hit.target.tokens.len();
                                    cached_n = start_pos;
                                    metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                    metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                }
                if start_pos == 0 {
                    engine.clear_gpu_in_place_snap();
                    if let Some(ls) = last_snap.take() {
                        if ls.target.kv_in_place {
                            crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, Some(dr), mtp.as_ref(), ls, &metrics, &ui);
                        } else {
                            last_snap = Some(ls);
                        }
                    }
                }
                let mut stop_cand = engine.cfg.eos_token_ids.clone();
                stop_cand.extend_from_slice(&[248046, 151645, 128009]);
                let sys_cp_lim = if mflash.is_some() { 16384 } else { 4096 };
                let cp_pos = if prefix_cache_enabled && (!use_gpu_snap || prompt_n < 8192) {
                    find_system_checkpoint(&job.prompt_ids, &stop_cand).filter(|&cp| cp > start_pos && cp <= sys_cp_lim)
                } else {
                    None
                };
                let turn_cp_raw = if prefix_cache_enabled && !use_gpu_snap && prompt_n <= 262144 {
                    find_turn_checkpoint(&job.prompt_ids, &stop_cand)
                        .or_else(|| if prompt_n >= 128 { Some(prompt_n - 1) } else { None })
                } else {
                    None
                };
                let turn_cp = turn_cp_raw.filter(|&cp| cp > start_pos && Some(cp) != cp_pos);
                let mut early_emitted = false;
                let mut early_pp_s = 0.0f64;
                let mut early_started_at = tp;
                let mut early_cancelled = false;
                let mut early_t_arg = 0i32;
                rad_core::arch::standard::AUTO_SKIP_LAST_TAIL.store(true, Ordering::Relaxed);
                let pf_res = if tp_ref.is_some() {
                    tp_exec(tp_ref, || TpCmd::PrefillFromPos { tokens: job.prompt_ids.clone(), start_pos, cp_pos, turn_cp }, || engine.prefill_from_pos_with_ubtree(dr, &job.prompt_ids, start_pos, cp_pos, turn_cp))
                } else {
                    engine.prefill_from_pos_with_ubtree_cb(dr, &job.prompt_ids, start_pos, cp_pos, turn_cp, |eng, t_arg| {
                        early_t_arg = t_arg;
                        let first = if greedy {
                            t_arg
                        } else if (job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                            let sd = job.sampling.seed;
                            job.sampling.seed = sd.wrapping_add(1);
                            eng.sample_last_logits_gpu(
                                job.sampling.temperature,
                                job.sampling.top_k as i32,
                                job.sampling.top_p,
                                job.sampling.min_p,
                                sd,
                            )
                            .unwrap_or(t_arg)
                        } else if let Ok(logits) = eng.copy_logits() {
                            sample_from_logits(&logits, &[], &mut job.sampling)
                        } else {
                            t_arg
                        };
                        let pp_s_now = tp.elapsed().as_secs_f64();
                        early_pp_s = pp_s_now;
                        let _ = job.tx.send(GenEvent::Prefill { prompt_n, cached_n, pp_ms: pp_s_now * 1000.0 });
                        if job.ignore_eos || !eng.is_eos(first) {
                            if job.tx.send(GenEvent::Token(first as u32)).is_err() {
                                early_cancelled = true;
                            }
                            early_started_at = Instant::now();
                            early_emitted = true;
                        }
                        first
                    })
                };
                rad_core::arch::standard::AUTO_SKIP_LAST_TAIL.store(false, Ordering::Relaxed);
                match pf_res {
                    Ok((first_or_arg, saved_cp, saved_turn)) => {
                        let t_arg = if tp_ref.is_some() { first_or_arg } else { early_t_arg };
                        if let Some((ts, us)) = saved_cp {
                            push_sys_snap(&mut sys_snaps, PrefixEntry { salt: job.cache_salt, target: ts, mtp: None, ubt: Some(us) }, mflash.as_ref(), &metrics, &ui);
                        }
                        if let Some((ts, us)) = saved_turn {
                            crate::mflash_hook::mflash_store_raw(mflash.as_ref(), job.cache_salt, &ts, Some(&us), None, &metrics, &ui);
                            let keep_last = last_snap
                                .as_ref()
                                .map(|l| job.cache_salt != 0 || ts.tokens.len() >= 1024 || l.target.tokens.len() < 4096)
                                .unwrap_or(true);
                            if keep_last {
                                last_snap = Some(PrefixEntry { salt: job.cache_salt, target: ts, mtp: None, ubt: Some(us) });
                            }
                        } else if use_gpu_snap && prompt_n >= 128 && prompt_n <= 262144 {
                            let _ = engine.save_gpu_in_place_snap(job.cache_salt, &job.prompt_ids, t_arg, true);
                        } else if prefix_cache_enabled && turn_cp_raw.is_none() && prompt_n >= 128 && prompt_n <= 262144 {
                            let keep_last = last_snap
                                .as_ref()
                                .map(|l| job.cache_salt != 0 || prompt_n >= 1024 || l.target.tokens.len() < 4096)
                                .unwrap_or(true);
                            if keep_last {
                                if let Ok(ts) = tp_exec(tp_ref, || TpCmd::SaveSnap { tokens: job.prompt_ids.clone(), kv_in_place: true }, || engine.save_prefix_snapshot_ext(&job.prompt_ids, std::ptr::null(), true)) {
                                    let us = dr.save_prefix_snapshot_in_place(prompt_n);
                                    last_snap = Some(PrefixEntry { salt: job.cache_salt, target: ts, mtp: None, ubt: Some(us) });
                                }
                            }
                        }
                        let first = if tp_ref.is_some() {
                            if greedy {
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
                            }
                        } else {
                            first_or_arg
                        };
                        if early_cancelled {
                            let pp_ms = early_pp_s * 1000.0;
                            metrics.requests_prefilling.store(0, Ordering::Relaxed);
                            ui.on_slot_finish(seq, job.req_uid, job.endpoint, &model_name, prompt_n, cached_n, 0, pp_ms, 0.0, "cancelled");
                            let _ = job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: 0, dec_ms: 0.0 });
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq }, || engine.reset_seq(seq));
                            free_seqs.push(seq);
                            continue;
                        }
                        dr.index_prompt(&job.prompt_ids, first);
                        ubtree_synced = true;
                        first_already_emitted = early_emitted;
                        if early_pp_s > 0.0 {
                            early_prefill_s = Some(early_pp_s);
                            early_decode_start = Some(early_started_at);
                        }
                        first
                    }
                    Err(e) => {
                        let msg = format!("prefill error: {e}");
                        metrics.requests_prefilling.store(0, Ordering::Relaxed);
                        ui.on_slot_error(seq, &msg);
                        let _ = job.tx.send(GenEvent::Error(msg));
                        tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq }, || engine.reset_seq(seq));
                        free_seqs.push(seq);
                        continue;
                    }
                }
                }
            } else if seq == 0 && !job.json_grammar && active.is_empty() && runtime_spec_enabled && mtp.is_some() {
                let md = mtp.as_mut().unwrap();
                let mut start_pos = 0usize;
                let mut prev_hid: Option<Vec<u8>> = None;
                let mut _mf_guard: Option<Arc<rad_core::SnapBundle>> = None;
                if prefix_cache_enabled {
                    let best_mem = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, true, false, job.cache_salt, true)
                        .map(|h| h.target.tokens.len())
                        .unwrap_or(0);
                    let mf_hit = crate::mflash_hook::mflash_load_longer(mflash.as_ref(), job.cache_salt, &job.prompt_ids, best_mem, true, false, &metrics, &ui);
                    let need_spill = mf_hit.is_some()
                        || pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, true, false, job.cache_salt, true)
                            .map(|h| !h.target.kv_in_place)
                            .unwrap_or(true);
                    if need_spill {
                        if let Some(ls) = last_snap.take() {
                            if ls.target.kv_in_place {
                                crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, ubtree.as_ref(), Some(md), ls, &metrics, &ui);
                            } else {
                                last_snap = Some(ls);
                            }
                        }
                    }
                    if let Some(hit) = mf_hit {
                        if tp_exec(tp_ref, || TpCmd::RestoreSnap { id: tp_snap_key(&hit.target.tokens, hit.target.kv_in_place) }, || engine.restore_prefix_snapshot(&hit.target)).is_ok() {
                            if let Some(ref ms) = hit.mtp {
                                if md.restore_prefix_snapshot(ms).is_ok() {
                                    start_pos = hit.target.tokens.len();
                                    cached_n = start_pos;
                                    prev_hid = Some(hit.target.last_hid_host.clone());
                                    metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                    metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                                    _mf_guard = Some(hit);
                                }
                            }
                        }
                    } else if let Some(hit) = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, true, false, job.cache_salt, true) {
                        if tp_exec(tp_ref, || TpCmd::RestoreSnap { id: tp_snap_key(&hit.target.tokens, hit.target.kv_in_place) }, || engine.restore_prefix_snapshot(&hit.target)).is_ok() {
                            if let Some(ref ms) = hit.mtp {
                                if md.restore_prefix_snapshot(ms).is_ok() {
                                    start_pos = hit.target.tokens.len();
                                    cached_n = start_pos;
                                    prev_hid = Some(hit.target.last_hid_host.clone());
                                    metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                    metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                }
                if start_pos == 0 {
                    engine.clear_gpu_in_place_snap();
                    if let Some(ls) = last_snap.take() {
                        if ls.target.kv_in_place {
                            crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, ubtree.as_ref(), Some(md), ls, &metrics, &ui);
                        } else {
                            last_snap = Some(ls);
                        }
                    }
                }
                let mut stop_cand = engine.cfg.eos_token_ids.clone();
                stop_cand.extend_from_slice(&[248046, 151645, 128009]);
                let sys_cp_lim = if mflash.is_some() { 16384 } else { 4096 };
                let cp_pos = if prefix_cache_enabled {
                    find_system_checkpoint(&job.prompt_ids, &stop_cand).filter(|&cp| cp > start_pos && cp <= sys_cp_lim)
                } else {
                    None
                };
                let turn_cp_raw = if prefix_cache_enabled && prompt_n <= 262144 {
                    find_turn_checkpoint(&job.prompt_ids, &stop_cand)
                        .or_else(|| if prompt_n >= 128 { Some(prompt_n - 1) } else { None })
                } else {
                    None
                };
                let turn_cp = turn_cp_raw.filter(|&cp| cp > start_pos && Some(cp) != cp_pos);
                match tp_exec(tp_ref, || TpCmd::PrefillFromPos { tokens: job.prompt_ids.clone(), start_pos, cp_pos, turn_cp }, || engine.prefill_from_pos_with_mtp(Some(md), &job.prompt_ids, start_pos, prev_hid.as_deref(), cp_pos, turn_cp)) {
                    Ok((t_arg, d_last_hid, saved_cp, saved_turn)) => {
                        if let Some((ts, ms)) = saved_cp {
                            push_sys_snap(&mut sys_snaps, PrefixEntry { salt: job.cache_salt, target: ts, mtp: ms, ubt: None }, mflash.as_ref(), &metrics, &ui);
                        }
                        if let Some((ts, ms)) = saved_turn {
                            crate::mflash_hook::mflash_store_raw(mflash.as_ref(), job.cache_salt, &ts, None, ms.as_ref(), &metrics, &ui);
                            let keep_last = last_snap
                                .as_ref()
                                .map(|l| job.cache_salt != 0 || ts.tokens.len() >= 1024 || l.target.tokens.len() < 4096)
                                .unwrap_or(true);
                            if keep_last {
                                last_snap = Some(PrefixEntry { salt: job.cache_salt, target: ts, mtp: ms, ubt: None });
                            }
                        } else if prefix_cache_enabled && turn_cp_raw.is_none() && prompt_n >= 128 && prompt_n <= 262144 {
                            let keep_last = last_snap
                                .as_ref()
                                .map(|l| job.cache_salt != 0 || prompt_n >= 1024 || l.target.tokens.len() < 4096)
                                .unwrap_or(true);
                            if keep_last {
                                if let (Ok(ts), Ok(ms)) = (
                                    tp_exec(tp_ref, || TpCmd::SaveSnap { tokens: job.prompt_ids.clone(), kv_in_place: true }, || engine.save_prefix_snapshot_ext(&job.prompt_ids, d_last_hid.ptr as *const f32, true)),
                                    md.save_prefix_snapshot(prompt_n.saturating_sub(1)),
                                ) {
                                    last_snap = Some(PrefixEntry { salt: job.cache_salt, target: ts, mtp: Some(ms), ubt: None });
                                }
                            }
                        }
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
                        if md.prefill_chunk_from_target(&engine, &[first], d_last_hid.ptr as *const f32, prompt_n - 1, true).is_ok() {
                            md.index_suffix_prompt(&job.prompt_ids, first);
                            mtp_synced = true;
                        }
                        first
                    }
                    Err(e) => {
                        let msg = format!("prefill error: {e}");
                        metrics.requests_prefilling.store(0, Ordering::Relaxed);
                        ui.on_slot_error(seq, &msg);
                        let _ = job.tx.send(GenEvent::Error(msg));
                        tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq }, || engine.reset_seq(seq));
                        free_seqs.push(seq);
                        continue;
                    }
                }
            } else if dstreamer.as_ref().map(|d| d.has_tap_ring()).unwrap_or(false) && tp_ref.is_none() {
                let ds = dstreamer.as_mut().unwrap();
                let mut ds_cached_tok: Option<i32> = None;
                let mut ds_start_pos = 0usize;
                if tt_prefix_enabled {
                    let allow_exact = greedy && grammar.is_none();
                    if let Some((slot_id, hit_n, hit_tok)) = tt_prefix_cache.find_best(job.cache_salt, &job.prompt_ids, allow_exact) {
                        if let Ok(restored_n) = engine.tt_prefix_restore(slot_id, seq, &job.prompt_ids[..hit_n]) {
                            if restored_n == hit_n {
                                cached_n = restored_n;
                                metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                metrics.prefix_cache_tokens_saved_total.fetch_add(restored_n as u64, Ordering::Relaxed);
                                if let Some(t_hit) = hit_tok {
                                    ds_cached_tok = Some(t_hit);
                                } else {
                                    ds_start_pos = restored_n;
                                }
                            }
                        }
                    }
                } else if seq == 0 && active.is_empty() && prefix_cache_enabled && engine.gpu_in_place_supported() {
                    if let Some((rsalt, ref rtoks, ref rsnap)) = last_ds_ring_snap {
                        if rsalt == job.cache_salt
                            && rtoks.len() == prompt_n
                            && rtoks.as_slice() == job.prompt_ids.as_slice()
                            && engine.gpu_in_place_match_len(job.cache_salt, &job.prompt_ids, false) == Some(prompt_n)
                        {
                            if let Ok((n, t_arg)) = engine.restore_gpu_in_place_snap(true) {
                                if ds.restore_ring_snapshot(0, rsnap, engine).is_ok() {
                                    cached_n = n;
                                    metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                    metrics.prefix_cache_tokens_saved_total.fetch_add(n as u64, Ordering::Relaxed);
                                    ds_cached_tok = Some(t_arg);
                                }
                            }
                        }
                    }
                }
                if let Some(t_hit) = ds_cached_tok {
                    t_hit
                } else {
                    if seq == 0 {
                        engine.clear_gpu_in_place_snap();
                        last_ds_ring_snap = None;
                    }
                    if seq == 0 && active.is_empty() && prefix_cache_enabled {
                        let best_sys = sys_ds_snaps
                            .iter()
                            .filter(|(s, ts, _)| *s == job.cache_salt && ts.tokens.len() >= 64 && ts.tokens.len() < prompt_n && job.prompt_ids.starts_with(&ts.tokens))
                            .max_by_key(|(_, ts, _)| ts.tokens.len());
                        if let Some((_, ts, rsnap)) = best_sys {
                            if engine.restore_prefix_snapshot(ts).is_ok() && ds.restore_ring_snapshot(0, rsnap, engine).is_ok() {
                                ds_start_pos = ts.tokens.len();
                                cached_n = ds_start_pos;
                                metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                metrics.prefix_cache_tokens_saved_total.fetch_add(ds_start_pos as u64, Ordering::Relaxed);
                            }
                        }
                    }
                    let mut ds_stop_cand = engine.cfg.eos_token_ids.clone();
                    ds_stop_cand.extend_from_slice(&[248046, 151645, 128009, 200008]);
                    let ds_cp_pos = if seq == 0 && active.is_empty() && prefix_cache_enabled && ds_start_pos == 0 {
                        find_system_checkpoint(&job.prompt_ids, &ds_stop_cand).filter(|&cp| cp > 0 && cp <= 4096)
                    } else {
                        None
                    };
                    let mut ds_early_t_arg = 0i32;
                    let mut ds_early_pp_s = 0.0f64;
                    let mut ds_early_started = Instant::now();
                    let mut ds_early_emitted = false;
                    let mut ds_early_cancelled = false;
                    let pf_res = engine.prefill_dstreamer_ring_seq(seq, ds, &job.prompt_ids, ds_start_pos, ds_cp_pos, |eng, t_arg| {
                        ds_early_t_arg = t_arg;
                        let first = if greedy {
                            t_arg
                        } else if grammar.is_none() && (job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                            let sd = job.sampling.seed;
                            job.sampling.seed = sd.wrapping_add(1);
                            eng.sample_last_logits_gpu(
                                job.sampling.temperature,
                                job.sampling.top_k as i32,
                                job.sampling.top_p,
                                job.sampling.min_p,
                                sd,
                            )
                            .unwrap_or(t_arg)
                        } else if let Ok(logits) = eng.copy_logits() {
                            if let Some(ref mut g) = grammar {
                                vocab_grammar.select_best_token(&logits, g)
                            } else {
                                sample_from_logits(&logits, &[], &mut job.sampling)
                            }
                        } else {
                            t_arg
                        };
                        if eng.tt_qwen4.is_some() || eng.tt_muse().is_some() {
                            while let Ok(j) = rx.try_recv() {
                                pending.push(j);
                            }
                            if !pending.is_empty() || !active.is_empty() {
                                return first;
                            }
                        }
                        let pp_s_now = tp.elapsed().as_secs_f64();
                        ds_early_pp_s = pp_s_now;
                        let _ = job.tx.send(GenEvent::Prefill { prompt_n, cached_n, pp_ms: pp_s_now * 1000.0 });
                        if job.ignore_eos || !eng.is_eos(first) {
                            if job.tx.send(GenEvent::Token(first as u32)).is_err() {
                                ds_early_cancelled = true;
                            }
                            ds_early_started = Instant::now();
                            ds_early_emitted = true;
                        }
                        first
                    });
                    match pf_res {
                        Ok((first, saved_ds_cp)) => {
                            if let Some((ts, rsnap)) = saved_ds_cp {
                                if let Some(idx) = sys_ds_snaps.iter().position(|(s, e, _)| *s == job.cache_salt && e.tokens == ts.tokens) {
                                    sys_ds_snaps[idx] = (job.cache_salt, ts, rsnap);
                                } else {
                                    if sys_ds_snaps.len() >= 4 {
                                        sys_ds_snaps.remove(0);
                                    }
                                    sys_ds_snaps.push((job.cache_salt, ts, rsnap));
                                }
                            }
                            if ds_early_cancelled {
                                let pp_ms = ds_early_pp_s * 1000.0;
                                metrics.requests_prefilling.store(0, Ordering::Relaxed);
                                ui.on_slot_finish(seq, job.req_uid, job.endpoint, &model_name, prompt_n, cached_n, 0, pp_ms, 0.0, "cancelled");
                                let _ = job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: 0, dec_ms: 0.0 });
                                engine.reset_seq(seq);
                                free_seqs.push(seq);
                                continue;
                            }
                            if ds_early_emitted {
                                first_already_emitted = true;
                                early_prefill_s = Some(ds_early_pp_s);
                                early_decode_start = Some(ds_early_started);
                            }
                            if seq == 0 && active.is_empty() && prefix_cache_enabled && engine.gpu_in_place_supported() && prompt_n >= 16 && prompt_n <= 262144 {
                                if engine.save_gpu_in_place_snap(job.cache_salt, &job.prompt_ids, ds_early_t_arg, false).is_ok() {
                                    if let Some(rsnap) = ds.save_ring_snapshot(0) {
                                        last_ds_ring_snap = Some((job.cache_salt, job.prompt_ids.clone(), rsnap));
                                    }
                                }
                            }
                            if tt_prefix_enabled && prompt_n >= tt_min_prefix && prompt_n <= 262144 {
                                if let Some(slot_id) = tt_prefix_cache.alloc_for_save(job.cache_salt, &job.prompt_ids, Some(ds_early_t_arg)) {
                                    if engine.tt_prefix_save(slot_id, seq, prompt_n).is_err() {
                                        tt_prefix_cache.remove_slot(slot_id);
                                    }
                                }
                            }
                            first
                        }
                        Err(e) => {
                            let msg = format!("prefill error: {e}");
                            metrics.requests_prefilling.store(0, Ordering::Relaxed);
                            ui.on_slot_error(seq, &msg);
                            let _ = job.tx.send(GenEvent::Error(msg));
                            engine.reset_seq(seq);
                            free_seqs.push(seq);
                            continue;
                        }
                    }
                }
            } else if seq == 0 && active.is_empty() && prefix_cache_enabled {
                let mut start_pos = 0usize;
                let mut _mf_guard: Option<Arc<rad_core::SnapBundle>> = None;
                let use_gpu_snap = engine.gpu_in_place_supported();
                let gpu_match = if use_gpu_snap {
                    engine.gpu_in_place_match_len(job.cache_salt, &job.prompt_ids, false)
                } else {
                    None
                };
                if gpu_match == Some(prompt_n) {
                    if let Ok((n, t_arg)) = engine.restore_gpu_in_place_snap(true) {
                        cached_n = n;
                        metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                        metrics.prefix_cache_tokens_saved_total.fetch_add(n as u64, Ordering::Relaxed);
                        t_arg
                    } else {
                        engine.clear_gpu_in_place_snap();
                        0
                    }
                } else {
                let best_mem = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, false, job.cache_salt, true)
                    .map(|h| h.target.tokens.len())
                    .unwrap_or(0)
                    .max(gpu_match.unwrap_or(0));
                let mf_hit = crate::mflash_hook::mflash_load_longer(mflash.as_ref(), job.cache_salt, &job.prompt_ids, best_mem, false, false, &metrics, &ui);
                let need_spill = mf_hit.is_some()
                    || pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, false, job.cache_salt, true)
                        .map(|h| !h.target.kv_in_place)
                        .unwrap_or(true);
                if need_spill {
                    if let Some(ls) = last_snap.take() {
                        if ls.target.kv_in_place {
                            crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, ubtree.as_ref(), mtp.as_ref(), ls, &metrics, &ui);
                        } else {
                            last_snap = Some(ls);
                        }
                    }
                }
                if let Some(hit) = mf_hit {
                    if tp_exec(tp_ref, || TpCmd::RestoreSnap { id: tp_snap_key(&hit.target.tokens, hit.target.kv_in_place) }, || engine.restore_prefix_snapshot(&hit.target)).is_ok() {
                        start_pos = hit.target.tokens.len();
                        cached_n = start_pos;
                        metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                        metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                        _mf_guard = Some(hit);
                    }
                } else if let Some(gn) = gpu_match.filter(|&gn| gn < prompt_n && gn >= best_mem) {
                    if engine.restore_gpu_in_place_snap(false).is_ok() {
                        start_pos = gn;
                        cached_n = gn;
                        metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                        metrics.prefix_cache_tokens_saved_total.fetch_add(gn as u64, Ordering::Relaxed);
                    }
                } else if let Some(hit) = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, false, job.cache_salt, true) {
                    if tp_exec(tp_ref, || TpCmd::RestoreSnap { id: tp_snap_key(&hit.target.tokens, hit.target.kv_in_place) }, || engine.restore_prefix_snapshot(&hit.target)).is_ok() {
                        start_pos = hit.target.tokens.len();
                        cached_n = start_pos;
                        metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                        metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                    }
                }
                if start_pos == 0 {
                    engine.clear_gpu_in_place_snap();
                    if let Some(ls) = last_snap.take() {
                        if ls.target.kv_in_place {
                            crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, ubtree.as_ref(), mtp.as_ref(), ls, &metrics, &ui);
                        } else {
                            last_snap = Some(ls);
                        }
                    }
                }
                if use_gpu_snap && start_pos == 0 && prompt_n >= 128 && prompt_n <= 262144 {
                    match engine.prefill(&job.prompt_ids) {
                        Ok(t) => {
                            let _ = engine.save_gpu_in_place_snap(job.cache_salt, &job.prompt_ids, t, false);
                            t
                        }
                        Err(e) => {
                            let msg = format!("prefill error: {e}");
                            metrics.requests_prefilling.store(0, Ordering::Relaxed);
                            ui.on_slot_error(seq, &msg);
                            let _ = job.tx.send(GenEvent::Error(msg));
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq }, || engine.reset_seq(seq));
                            free_seqs.push(seq);
                            continue;
                        }
                    }
                } else {
                let mut stop_cand = engine.cfg.eos_token_ids.clone();
                stop_cand.extend_from_slice(&[248046, 151645, 128009]);
                let sys_cp_lim = if mflash.is_some() { 16384 } else { 4096 };
                let cp_pos = if !use_gpu_snap || prompt_n < 8192 {
                    find_system_checkpoint(&job.prompt_ids, &stop_cand).filter(|&cp| cp > start_pos && cp <= sys_cp_lim)
                } else {
                    None
                };
                let turn_cp_raw = if !use_gpu_snap && prompt_n <= 262144 {
                    find_turn_checkpoint(&job.prompt_ids, &stop_cand)
                        .or_else(|| if prompt_n >= 128 { Some(prompt_n - 1) } else { None })
                } else {
                    None
                };
                let turn_cp = turn_cp_raw.filter(|&cp| cp > start_pos && Some(cp) != cp_pos);
                rad_core::arch::standard::AUTO_SKIP_LAST_TAIL.store(true, Ordering::Relaxed);
                let pf_res = tp_exec(tp_ref, || TpCmd::PrefillFromPos { tokens: job.prompt_ids.clone(), start_pos, cp_pos, turn_cp }, || engine.prefill_from_pos_with_mtp(None, &job.prompt_ids, start_pos, None, cp_pos, turn_cp));
                rad_core::arch::standard::AUTO_SKIP_LAST_TAIL.store(false, Ordering::Relaxed);
                match pf_res {
                    Ok((t, d_last_hid, saved_cp, saved_turn)) => {
                        if let Some((ts, ms)) = saved_cp {
                            push_sys_snap(&mut sys_snaps, PrefixEntry { salt: job.cache_salt, target: ts, mtp: ms, ubt: None }, mflash.as_ref(), &metrics, &ui);
                        }
                        if let Some((ts, _)) = saved_turn {
                            crate::mflash_hook::mflash_store_raw(mflash.as_ref(), job.cache_salt, &ts, None, None, &metrics, &ui);
                            last_snap = Some(PrefixEntry { salt: job.cache_salt, target: ts, mtp: None, ubt: None });
                        } else if use_gpu_snap && prompt_n >= 128 && prompt_n <= 262144 {
                            let _ = engine.save_gpu_in_place_snap(job.cache_salt, &job.prompt_ids, t, false);
                        } else if turn_cp_raw.is_none() && prompt_n >= 128 && prompt_n <= 262144 {
                            if let Ok(ts) = tp_exec(tp_ref, || TpCmd::SaveSnap { tokens: job.prompt_ids.clone(), kv_in_place: true }, || engine.save_prefix_snapshot_ext(&job.prompt_ids, d_last_hid.ptr as *const f32, true)) {
                                last_snap = Some(PrefixEntry { salt: job.cache_salt, target: ts, mtp: None, ubt: None });
                            }
                        }
                        t
                    }
                    Err(e) => {
                        let msg = format!("prefill error: {e}");
                        metrics.requests_prefilling.store(0, Ordering::Relaxed);
                        ui.on_slot_error(seq, &msg);
                        let _ = job.tx.send(GenEvent::Error(msg));
                        tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq }, || engine.reset_seq(seq));
                        free_seqs.push(seq);
                        continue;
                    }
                }
                }
                }
            } else {
                let mut start_pos = 0usize;
                let mut ubt_restored = false;
                let mut mf_guard: Option<Arc<rad_core::SnapBundle>> = None;
                let want_ubt_seq = runtime_spec_enabled
                    && !job.json_grammar
                    && job.max_tokens > 1
                    && engine.supports_multi_spec()
                    && (active.len() + pending.len() + 1) <= max_multi_spec_users
                    && ubtree
                        .as_ref()
                        .map(|dr| seq < dr.multi_max_seqs() && prompt_n + 64 < dr.slot_max_ctx(seq))
                        .unwrap_or(false);
                if seq == 0 {
                    engine.clear_gpu_in_place_snap();
                    if let Some(ls) = last_snap.take() {
                        if ls.target.kv_in_place {
                            crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, ubtree.as_ref(), mtp.as_ref(), ls, &metrics, &ui);
                        } else {
                            last_snap = Some(ls);
                        }
                    }
                }
                let mut tt_exact_tok: Option<i32> = None;
                if tt_prefix_enabled {
                    let allow_exact = greedy && grammar.is_none();
                    if let Some((slot_id, hit_n, hit_tok)) = tt_prefix_cache.find_best(job.cache_salt, &job.prompt_ids, allow_exact) {
                        if let Ok(restored_n) = engine.tt_prefix_restore(slot_id, seq, &job.prompt_ids[..hit_n]) {
                            if restored_n == hit_n {
                                cached_n = restored_n;
                                metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                metrics.prefix_cache_tokens_saved_total.fetch_add(restored_n as u64, Ordering::Relaxed);
                                if let Some(t_hit) = hit_tok {
                                    tt_exact_tok = Some(t_hit);
                                } else {
                                    start_pos = restored_n;
                                }
                            }
                        }
                    }
                }
                if prefix_cache_enabled {
                    let best_mem = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, want_ubt_seq, job.cache_salt, false)
                        .map(|h| h.target.tokens.len())
                        .unwrap_or(0);
                    let mf_hit = crate::mflash_hook::mflash_load_longer(mflash.as_ref(), job.cache_salt, &job.prompt_ids, best_mem, false, want_ubt_seq, &metrics, &ui);
                    if let Some(hit) = mf_hit {
                        let ubt_ok = if want_ubt_seq {
                            if let (Some(dr), Some(us)) = (ubtree.as_mut(), hit.ubt.as_ref()) {
                                !us.kv_in_place && dr.restore_prefix_snapshot_seq(seq, us).is_ok()
                            } else {
                                false
                            }
                        } else {
                            true
                        };
                        if (ubt_ok || hit.target.tokens.len() >= 256) && tp_exec(tp_ref, || TpCmd::RestoreSnapSeq { seq, id: tp_snap_key(&hit.target.tokens, hit.target.kv_in_place) }, || engine.restore_prefix_seq(seq, &hit.target)).is_ok() {
                            start_pos = hit.target.tokens.len();
                            cached_n = start_pos;
                            ubt_restored = ubt_ok && want_ubt_seq;
                            metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                            metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                            mf_guard = Some(hit);
                        }
                    } else if let Some(hit) = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, want_ubt_seq, job.cache_salt, false) {
                        let ubt_ok = if want_ubt_seq {
                            if let (Some(dr), Some(us)) = (ubtree.as_mut(), hit.ubt.as_ref()) {
                                !us.kv_in_place && dr.restore_prefix_snapshot_seq(seq, us).is_ok()
                            } else {
                                false
                            }
                        } else {
                            true
                        };
                        if (ubt_ok || hit.target.tokens.len() >= 256) && tp_exec(tp_ref, || TpCmd::RestoreSnapSeq { seq, id: tp_snap_key(&hit.target.tokens, hit.target.kv_in_place) }, || engine.restore_prefix_seq(seq, &hit.target)).is_ok() {
                            start_pos = hit.target.tokens.len();
                            cached_n = start_pos;
                            ubt_restored = ubt_ok && want_ubt_seq;
                            metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                            metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                        }
                    }
                }
                let rem = prompt_n.saturating_sub(start_pos);
                let can_ubt_seq = want_ubt_seq
                    && (start_pos == 0
                        || ubt_restored
                        || ubtree
                            .as_ref()
                            .and_then(|dr| dr.swa_keep_tail())
                            .map(|w| start_pos + w < prompt_n)
                            .unwrap_or(false));
                let is_tt_pf = engine.tt_qwen4.is_some() || engine.tt_muse().is_some();
                let active_chunk_lim = compute_active_prefill_chunk(
                    prefill_chunk_size,
                    engine.max_batch,
                    active.len().max(1),
                    rem,
                    is_tt_pf,
                );
                if !active.is_empty() && rem > active_chunk_lim {
                    prefilling.push(StdPrefillSlot {
                        seq,
                        job,
                        next_pos: start_pos,
                        cached_n,
                        started_at: tp,
                        greedy,
                        use_ubt: can_ubt_seq,
                        grammar,
                        _mf_guard: mf_guard,
                    });
                    continue;
                }
                let res = if let Some(t_hit) = tt_exact_tok {
                    Ok(t_hit)
                } else if can_ubt_seq {
                    let dr = ubtree.as_mut().unwrap();
                    let mut last_t = Ok(0i32);
                    let mut off = start_pos;
                    while off < prompt_n {
                        let end = (off + engine.max_batch).min(prompt_n);
                        match tp_exec(tp_ref, || TpCmd::PrefillChunk { seq, tokens: job.prompt_ids[off..end].to_vec(), pos0: off, is_last: end == prompt_n }, || engine.prefill_seq_chunk_with_ubtree(seq, dr, &job.prompt_ids[off..end], off, prompt_n, end == prompt_n)) {
                            Ok(Some(t)) => last_t = Ok(t),
                            Ok(None) => {}
                            Err(e) => { last_t = Err(e); break; }
                        }
                        off = end;
                    }
                    if last_t.is_ok() {
                        ubtree_synced = true;
                    }
                    last_t
                } else if start_pos > 0 {
                    let mut last_t = Ok(0i32);
                    let mut off = start_pos;
                    while off < prompt_n {
                        let end = (off + engine.max_batch).min(prompt_n);
                        match tp_exec(tp_ref, || TpCmd::PrefillChunk { seq, tokens: job.prompt_ids[off..end].to_vec(), pos0: off, is_last: end == prompt_n }, || engine.prefill_seq_chunk(seq, &job.prompt_ids[off..end], off, end == prompt_n)) {
                            Ok(Some(t)) => last_t = Ok(t),
                            Ok(None) => {}
                            Err(e) => { last_t = Err(e); break; }
                        }
                        off = end;
                    }
                    last_t
                } else {
                    tp_exec(tp_ref, || TpCmd::PrefillSeq { seq, tokens: job.prompt_ids.clone() }, || engine.prefill_seq(seq, &job.prompt_ids))
                };
                match res {
                    Ok(t) => {
                        if ubtree_synced && !greedy {
                            if (job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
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
                                    .unwrap_or(t)
                            } else if let Ok(logits) = engine.copy_logits() {
                                sample_from_logits(&logits, &[], &mut job.sampling)
                            } else {
                                t
                            }
                        } else {
                            t
                        }
                    }
                    Err(e) => {
                        let msg = format!("prefill error: {e}");
                        metrics.requests_prefilling.store(0, Ordering::Relaxed);
                        ui.on_slot_error(seq, &msg);
                        let _ = job.tx.send(GenEvent::Error(msg));
                        tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq }, || engine.reset_seq(seq));
                        free_seqs.push(seq);
                        continue;
                    }
                }
            };
            let tt_raw_first_tok = cur_tok;
            if !greedy && !mtp_synced && !ubtree_synced && !first_already_emitted {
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
            let pp_s = early_prefill_s.unwrap_or_else(|| tp.elapsed().as_secs_f64());
            let pp_ms = pp_s * 1000.0;
            if early_prefill_s.is_none() {
                let _ = job.tx.send(GenEvent::Prefill { prompt_n, cached_n, pp_ms });
                if tt_prefix_enabled && cached_n < prompt_n && prompt_n >= tt_min_prefix && prompt_n <= 262144 {
                    if let Some(slot_id) = tt_prefix_cache.alloc_for_save(job.cache_salt, &job.prompt_ids, Some(tt_raw_first_tok)) {
                        if engine.tt_prefix_save(slot_id, seq, prompt_n).is_err() {
                            tt_prefix_cache.remove_slot(slot_id);
                        }
                    }
                }
            }
            metrics.requests_prefilling.store(0, Ordering::Relaxed);
            metrics.prompt_tokens_total.fetch_add(prompt_n as u64, Ordering::Relaxed);
            metrics.prefill_us_total.fetch_add((pp_s * 1e6) as u64, Ordering::Relaxed);
            metrics.observe_ttft(pp_s);
            let pc_entries = sys_snaps.len() + usize::from(last_snap.is_some());
            let pc_toks: usize = sys_snaps.iter().map(|e| e.target.tokens.len()).sum::<usize>()
                + last_snap.as_ref().map(|e| e.target.tokens.len()).unwrap_or(0);
            ui.set_prefix_cache_stats(pc_entries, pc_toks);
            let slot_spec = if dstreamer.is_some() && runtime_spec_enabled {
                "dstreamer"
            } else if ubtree_synced {
                "dflash"
            } else if mtp_synced {
                "mtp"
            } else if suffix_enabled {
                "suffix"
            } else {
                "none"
            };
            ui.on_slot_prefill_done(seq, prompt_n, cached_n, pp_ms, slot_spec);
            if seq == 0 {
                if let Some(ref mut ds) = dstreamer {
                    ds.index_prompt(&job.prompt_ids, cur_tok);
                }
            }
            let suffix = if runtime_spec_enabled && grammar.is_none() {
                let mut si = SuffixIndex::new();
                si.index_prompt(&job.prompt_ids);
                si.push(cur_tok);
                Some(si)
            } else {
                None
            };
            let hybrid = if runtime_spec_enabled && grammar.is_none() {
                let mut hd = HybridDrafter::new(hybrid_profile);
                hd.index_prompt(&job.prompt_ids);
                hd.push(cur_tok);
                Some(hd)
            } else {
                None
            };
            let in_thinking = think_open_id.is_some() && job.prompt_ids.last().copied() == think_open_id && Some(cur_tok) != think_close_id;
            let mut init_recent = Vec::new();
            let mut init_emitted = 0usize;
            if first_already_emitted {
                init_recent.push(cur_tok);
                init_emitted = 1;
                metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
            }
            active.push(StdActiveSlot {
                seq,
                job,
                cur_tok,
                emitted: init_emitted,
                prompt_n,
                cached_n,
                pp_ms,
                greedy,
                ubtree_synced,
                mtp_synced,
                suffix,
                hybrid,
                grammar,
                recent: init_recent,
                started_at: early_decode_start.unwrap_or_else(Instant::now),
                spec_acc_ema: 0.0,
                spec_ema_m: 1.4,
                spec_ema_t: 2.0,
                spec_rounds: 0,
                spec_wide: false,
                spec_narrow: false,
                in_thinking,
                think_toks: 0,
                first_emitted: first_already_emitted,
                loop_detector: rad_http::LoopDetector::new(),
                loop_checked_len: 0,
            });
            metrics.requests_active.store(active.len() as i64, Ordering::Relaxed);
            if engine.tt_qwen4.is_some() || engine.tt_muse().is_some() {
                while let Ok(job) = rx.try_recv() {
                    pending.push(job);
                }
                if active.len() >= 2 || pending.len() >= 2 {
                    last_multi_at = Some(Instant::now());
                }
            }
        }

        if !prefilling.is_empty() {
            let mut pf = prefilling.remove(0);
            let prompt_n = pf.job.prompt_ids.len();
            let rem_pf = prompt_n.saturating_sub(pf.next_pos);
            let is_tt_pf = engine.tt_qwen4.is_some() || engine.tt_muse().is_some();
            let chunk_lim = compute_active_prefill_chunk(
                prefill_chunk_size,
                engine.max_batch,
                active.len(),
                rem_pf,
                is_tt_pf,
            );
            let end = (pf.next_pos + chunk_lim).min(prompt_n);
            let is_last = end == prompt_n;
            metrics.requests_prefilling.store(1, Ordering::Relaxed);
            let chunk_res = if pf.use_ubt && ubtree.is_some() {
                tp_exec(tp_ref, || TpCmd::PrefillChunk { seq: pf.seq, tokens: pf.job.prompt_ids[pf.next_pos..end].to_vec(), pos0: pf.next_pos, is_last }, || engine.prefill_seq_chunk_with_ubtree(pf.seq, ubtree.as_mut().unwrap(), &pf.job.prompt_ids[pf.next_pos..end], pf.next_pos, prompt_n, is_last))
            } else {
                tp_exec(tp_ref, || TpCmd::PrefillChunk { seq: pf.seq, tokens: pf.job.prompt_ids[pf.next_pos..end].to_vec(), pos0: pf.next_pos, is_last }, || engine.prefill_seq_chunk(pf.seq, &pf.job.prompt_ids[pf.next_pos..end], pf.next_pos, is_last))
            };
            match chunk_res {
                Ok(Some(t_arg)) => {
                    let mut cur_tok = t_arg;
                    if !pf.greedy {
                        if pf.grammar.is_none() && (pf.job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                            let sd = pf.job.sampling.seed; pf.job.sampling.seed = sd.wrapping_add(1);
                            if let Ok(st) = engine.sample_last_logits_gpu(pf.job.sampling.temperature, pf.job.sampling.top_k as i32, pf.job.sampling.top_p, pf.job.sampling.min_p, sd) { cur_tok = st; }
                        } else if let Ok(logits) = engine.copy_logits() {
                            cur_tok = if let Some(ref mut g) = pf.grammar { vocab_grammar.select_best_token(&logits, g) } else { sample_from_logits(&logits, &[], &mut pf.job.sampling) };
                        }
                    }
                    let pp_s = pf.started_at.elapsed().as_secs_f64();
                    let pp_ms = pp_s * 1000.0;
                    let _ = pf.job.tx.send(GenEvent::Prefill { prompt_n, cached_n: pf.cached_n, pp_ms });
                    metrics.requests_prefilling.store(0, Ordering::Relaxed);
                    metrics.prompt_tokens_total.fetch_add(prompt_n as u64, Ordering::Relaxed);
                    metrics.prefill_us_total.fetch_add((pp_s * 1e6) as u64, Ordering::Relaxed);
                    metrics.observe_ttft(pp_s);
                    let slot_spec = if dstreamer.is_some() && runtime_spec_enabled { "dstreamer" } else if pf.use_ubt && ubtree.is_some() { "dflash" } else if suffix_enabled { "suffix" } else { "none" };
                    ui.on_slot_prefill_done(pf.seq, prompt_n, pf.cached_n, pp_ms, slot_spec);
                    if pf.seq == 0 {
                        if let Some(ref mut ds) = dstreamer {
                            ds.index_prompt(&pf.job.prompt_ids, cur_tok);
                        }
                    }
                    let suffix = if suffix_enabled && runtime_spec_enabled && pf.grammar.is_none() {
                        let mut si = SuffixIndex::new();
                        si.index_prompt(&pf.job.prompt_ids);
                        si.push(cur_tok);
                        Some(si)
                    } else {
                        None
                    };
                    let hybrid = if runtime_spec_enabled && pf.grammar.is_none() {
                        let mut hd = HybridDrafter::new(hybrid_profile);
                        hd.index_prompt(&pf.job.prompt_ids);
                        hd.push(cur_tok);
                        Some(hd)
                    } else {
                        None
                    };
                    let in_thinking = think_open_id.is_some() && pf.job.prompt_ids.last().copied() == think_open_id && Some(cur_tok) != think_close_id;
                    active.push(StdActiveSlot {
                        seq: pf.seq,
                        job: pf.job,
                        cur_tok,
                        emitted: 0,
                        prompt_n,
                        cached_n: pf.cached_n,
                        pp_ms,
                        greedy: pf.greedy,
                        ubtree_synced: pf.use_ubt && ubtree.is_some(),
                        mtp_synced: false,
                        suffix,
                        hybrid,
                        grammar: pf.grammar,
                        recent: Vec::new(),
                        started_at: Instant::now(),
                        spec_acc_ema: 0.0,
                        spec_ema_m: 1.4,
                        spec_ema_t: 2.0,
                        spec_rounds: 0,
                        spec_wide: false,
                        spec_narrow: false,
                        in_thinking,
                        think_toks: 0,
                        first_emitted: false,
                        loop_detector: rad_http::LoopDetector::new(),
                        loop_checked_len: 0,
                    });
                }
                Ok(None) => {
                    pf.next_pos = end;
                    prefilling.insert(0, pf);
                }
                Err(e) => {
                    let msg = format!("prefill error: {e}");
                    metrics.requests_prefilling.store(0, Ordering::Relaxed);
                    ui.on_slot_error(pf.seq, &msg);
                    let _ = pf.job.tx.send(GenEvent::Error(msg));
                    tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: pf.seq }, || engine.reset_seq(pf.seq));
                    free_seqs.push(pf.seq);
                }
            }
            if prefilling.is_empty() {
                metrics.requests_prefilling.store(0, Ordering::Relaxed);
            }
            metrics.requests_active.store(active.len() as i64, Ordering::Relaxed);
        }

        if active.is_empty() {
            metrics.requests_active.store(0, Ordering::Relaxed);
            continue;
        }

        let before_drain = active.len();
        let mut keep: Vec<StdActiveSlot> = Vec::with_capacity(active.len());
        for mut slot in active.drain(..) {
            if slot.first_emitted {
                slot.first_emitted = false;
            } else {
                if !slot.job.ignore_eos && engine.is_eos(slot.cur_tok) {
                    if let Some(ref mut c) = suffix_corpus {
                        if slot.recent.len() >= 4 {
                            c.ingest_document(&slot.job.prompt_ids, &slot.recent);
                        }
                    }
                    let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                    metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                    ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "stop");
                    let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "stop", pred_n: slot.emitted, dec_ms });
                    if slot.seq == 0 {
                        pending_tt_commit = None;
                    }
                    tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                    free_seqs.push(slot.seq);
                    continue;
                }
                if slot.job.tx.send(GenEvent::Token(slot.cur_tok as u32)).is_err() {
                    let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                    metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                    ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                    let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                    if slot.seq == 0 {
                        pending_tt_commit = None;
                    }
                    tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                    free_seqs.push(slot.seq);
                    continue;
                }
                slot.record_token(slot.cur_tok, think_open_id, think_close_id);
                slot.emitted += 1;
                metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
            }
            match slot.check_loop(think_close_id.is_some()) {
                rad_http::LoopAction::Continue => {}
                rad_http::LoopAction::CloseThinking => {
                    if slot.seq == 0 {
                        if let Some((_, _, p)) = pending_tt_commit.take() {
                            let _ = engine.commit_ubtree_async(&p);
                        }
                    }
                    if let Some(close_id) = think_close_id {
                        if slot.job.tx.send(GenEvent::Token(close_id as u32)).is_err() {
                            let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                            metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                            ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                            let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                            if slot.seq == 0 {
                                pending_tt_commit = None;
                            }
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                            free_seqs.push(slot.seq);
                            continue;
                        }
                        slot.record_token(close_id, think_open_id, think_close_id);
                        slot.loop_checked_len = slot.recent.len();
                        slot.emitted += 1;
                        metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                        slot.cur_tok = close_id;
                        slot.ubtree_synced = false;
                        slot.mtp_synced = false;
                        if let Some(ref mut si) = slot.suffix {
                            si.push(close_id);
                        }
                        if let Some(ref mut hd) = slot.hybrid {
                            hd.push(close_id);
                        }
                    }
                }
                rad_http::LoopAction::Stop => {
                    let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                    metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                    ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "stop");
                    let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "stop", pred_n: slot.emitted, dec_ms });
                    if slot.seq == 0 {
                        pending_tt_commit = None;
                    }
                    tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                    free_seqs.push(slot.seq);
                    continue;
                }
            }
            let cur_seq_pos = if slot.seq == 0 {
                pending_tt_commit
                    .as_ref()
                    .map(|(_, p0, p)| p0 + p.len())
                    .unwrap_or_else(|| engine.seq_pos(0))
            } else {
                engine.seq_pos(slot.seq)
            };
            if slot.emitted % 2 == 0 || slot.emitted == 1 {
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                ui.on_slot_decode_progress(slot.seq, slot.emitted, cur_seq_pos, dec_ms, 0, 0);
            }
            if slot.grammar.as_ref().map(|g| g.is_complete()).unwrap_or(false) {
                if let Some(ref mut c) = suffix_corpus {
                    if slot.recent.len() >= 4 {
                        c.ingest_document(&slot.job.prompt_ids, &slot.recent);
                    }
                }
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "stop");
                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "stop", pred_n: slot.emitted, dec_ms });
                if slot.seq == 0 {
                    pending_tt_commit = None;
                }
                tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                free_seqs.push(slot.seq);
                continue;
            }
            if slot.emitted >= slot.job.max_tokens || cur_seq_pos >= engine.slot_max_ctx(slot.seq) - 1 {
                if let Some(ref mut c) = suffix_corpus {
                    if slot.recent.len() >= 4 {
                        c.ingest_document(&slot.job.prompt_ids, &slot.recent);
                    }
                }
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "length");
                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "length", pred_n: slot.emitted, dec_ms });
                if slot.seq == 0 {
                    pending_tt_commit = None;
                }
                tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                free_seqs.push(slot.seq);
                continue;
            }
            keep.push(slot);
        }
        active = keep;
        metrics.requests_active.store(active.len() as i64, Ordering::Relaxed);

        if active.is_empty() {
            continue;
        }

        if active.len() < before_drain
            && active.len() < 8
            && pending.is_empty()
            && !free_seqs.is_empty()
            && prefilling.is_empty()
            && last_multi_at.map(|t| t.elapsed() < std::time::Duration::from_secs(2)).unwrap_or(false)
        {
            for _ in 0..10 {
                while let Ok(job) = rx.try_recv() {
                    pending.push(job);
                }
                if !pending.is_empty() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_micros(150));
            }
        }
        while let Ok(job) = rx.try_recv() {
            pending.push(job);
        }
        if mixed_pf_on
            && prefilling.is_empty()
            && tp_ref.is_none()
            && active.len() >= 1
            && !pending.is_empty()
            && !free_seqs.is_empty()
            && runtime_spec_enabled
            && engine.supports_multi_spec()
            && ubtree.as_ref().map(|dr| {
                active.len() < dr.multi_max_seqs()
                    && active.iter().any(|slot| slot.emitted + 1 < slot.job.max_tokens)
                    && active.iter().all(|slot| {
                        slot.ubtree_synced
                            && slot.seq < dr.multi_max_seqs()
                            && slot.grammar.is_none()
                            && (slot.greedy || (slot.job.sampling.repetition_penalty - 1.0).abs() < 1e-4)
                            && engine.seq_pos(slot.seq) + dr.block_size + 2 < engine.slot_max_ctx(slot.seq)
                            && dr.slot_ctx_len(slot.seq) + dr.block_size + 2 < dr.slot_max_ctx(slot.seq)
                    })
            }).unwrap_or(false)
        {
            free_seqs.sort_unstable_by(|a, b| b.cmp(a));
            let mut take_n = 0usize;
            let mut sum_pf = 0usize;
            let lim_n = pending.len().min(free_seqs.len()).min(4);
            let dr_max_s = ubtree.as_ref().unwrap().multi_max_seqs();
            for j in pending.iter().take(lim_n) {
                let pn = j.prompt_ids.len();
                let cand_seq = free_seqs[free_seqs.len() - 1 - take_n];
                if pn == 0
                    || pn > 512
                    || pn + 64 >= engine.slot_max_ctx(cand_seq)
                    || cand_seq >= dr_max_s
                    || !j.images.is_empty()
                    || j.echo_logprobs
                    || j.json_grammar
                    || !(j.sampling.is_greedy() || (j.sampling.repetition_penalty - 1.0).abs() < 1e-4)
                    || sum_pf + pn > engine.max_batch.min(1024).saturating_sub(36)
                {
                    break;
                }
                sum_pf += pn;
                take_n += 1;
            }
            if take_n >= 1 {
                active.sort_unstable_by_key(|s| s.seq);
                let n_dec = active.len();
                let dr = ubtree.as_mut().unwrap();
                let mut pf_jobs: Vec<GenJob> = pending.drain(..take_n).collect();
                let pf_seqs: Vec<usize> = (0..take_n).map(|_| free_seqs.pop().unwrap()).collect();
                engine.clear_gpu_in_place_snap();
                if let Some(ls) = last_snap.take() {
                    if ls.target.kv_in_place {
                        crate::mflash_hook::mflash_spill_in_place(mflash.as_ref(), engine, Some(dr), mtp.as_ref(), ls, &metrics, &ui);
                    } else {
                        last_snap = Some(ls);
                    }
                }
                let dec_seqs: Vec<usize> = active.iter().map(|s| s.seq).collect();
                let anchor_toks: Vec<i32> = active.iter().map(|s| s.cur_tok).collect();
                let pos0s: Vec<usize> = dec_seqs.iter().map(|&sq| engine.seq_pos(sq)).collect();
                let b_dec_lim = match n_dec {
                    7 => 32usize,
                    6 => 30usize,
                    5 => 26usize,
                    4 => 22usize,
                    3 => 16usize,
                    2 => 12usize,
                    _ => 4usize,
                };
                let env_mk = std::env::var("RAD_HETERO_MAX_K").ok().and_then(|v| v.parse::<usize>().ok());
                let def_mk = match n_dec { 8 => 5, 7 => 6, _ => 8 };
                let hetero_max_k = env_mk.unwrap_or(def_mk).clamp(4, 16).min(dr.block_size);
                let mut caps = Vec::with_capacity(n_dec);
                let mut probs = Vec::with_capacity(n_dec);
                let mut k_vec = Vec::with_capacity(n_dec);
                let mut sum_k = 0usize;
                for u in 0..n_dec {
                    let avail_c = engine.slot_max_ctx(dec_seqs[u]).saturating_sub(pos0s[u] + 2);
                    let rem_t = active[u].job.max_tokens.saturating_sub(active[u].emitted).max(1);
                    let cu = hetero_max_k.min(avail_c).min(rem_t).max(1);
                    caps.push(cu);
                    probs.push((active[u].spec_ema_m / active[u].spec_ema_t.max(1e-3)).clamp(0.15, 0.96));
                    let init_k = 2usize.min(cu).max(1);
                    k_vec.push(init_k);
                    sum_k += init_k;
                }
                while sum_k < b_dec_lim {
                    let mut best_u: Option<usize> = None;
                    let mut best_g = -1.0f32;
                    for u in 0..n_dec {
                        if k_vec[u] < caps[u] {
                            let g = probs[u].powi(k_vec[u] as i32);
                            if g > best_g {
                                best_g = g;
                                best_u = Some(u);
                            }
                        }
                    }
                    if let Some(u) = best_u {
                        k_vec[u] += 1;
                        sum_k += 1;
                    } else {
                        break;
                    }
                }
                let draft_k = (*k_vec.iter().max().unwrap_or(&4)).clamp(2, dr.block_size);
                let dec_sample_cfgs: Vec<Option<(f32, i32, f32, f32, u64)>> = active.iter_mut().map(|slot| {
                    if slot.greedy {
                        None
                    } else {
                        let sd = slot.job.sampling.seed;
                        slot.job.sampling.seed = sd.wrapping_add(draft_k as u64 + 8);
                        Some((slot.job.sampling.temperature, slot.job.sampling.top_k as i32, slot.job.sampling.top_p, slot.job.sampling.min_p, sd))
                    }
                }).collect();
                let pf_sample_cfgs: Vec<Option<(f32, i32, f32, f32, u64)>> = pf_jobs.iter_mut().map(|job| {
                    if job.sampling.is_greedy() && !job.json_grammar {
                        None
                    } else {
                        let sd = job.sampling.seed;
                        job.sampling.seed = sd.wrapping_add(1);
                        Some((job.sampling.temperature, job.sampling.top_k as i32, job.sampling.top_p, job.sampling.min_p, sd))
                    }
                }).collect();
                metrics.requests_prefilling.store(take_n as i64, Ordering::Relaxed);
                for (idx, j) in pf_jobs.iter().enumerate() {
                    ui.on_slot_prefill_start(pf_seqs[idx], j.endpoint, j.prompt_ids.len(), j.max_tokens);
                }
                let pf_slices: Vec<&[i32]> = pf_jobs.iter().map(|j| j.prompt_ids.as_slice()).collect();
                let mix_res = (|| -> anyhow::Result<(Vec<Vec<i32>>, Vec<i32>, Vec<usize>, Vec<i32>, f64)> {
                    let mut dec_chains = if let Some(ch) = dr.draft_multi_packed(&dec_seqs, &anchor_toks, &k_vec, &mut engine)? {
                        ch
                    } else {
                        let mut ch = dr.draft_multi(&dec_seqs, &anchor_toks, &mut engine, draft_k)?;
                        for u in 0..n_dec { ch[u].truncate(k_vec[u].max(1)); }
                        ch
                    };
                    let mut dec_offs = Vec::with_capacity(n_dec);
                    let mut cur_o = 0usize;
                    for u in 0..n_dec {
                        let avail = engine.slot_max_ctx(dec_seqs[u]).saturating_sub(pos0s[u] + 2).max(1);
                        let lim = avail.min(dec_chains[u].len()).max(1);
                        dec_chains[u].truncate(lim);
                        dec_offs.push(cur_o);
                        cur_o += dec_chains[u].len();
                    }
                    let t_f0 = Instant::now();
                    let (dec_preds, pf_first_toks) = engine.mixed_verify_and_prefill(&dec_seqs, &dec_chains, &dec_sample_cfgs, &pf_seqs, &pf_slices, &pf_sample_cfgs, Some(dr))?;
                    let pp_ms = t_f0.elapsed().as_secs_f64() * 1000.0;
                    let k_used: Vec<usize> = dec_chains.iter().map(|c| c.len()).collect();
                    let mut acc_lens = Vec::with_capacity(n_dec);
                    let mut acc_tokens: Vec<Vec<i32>> = Vec::with_capacity(n_dec);
                    let mut extras: Vec<Vec<i32>> = Vec::with_capacity(n_dec);
                    let mut last_preds = Vec::with_capacity(n_dec);
                    for u in 0..n_dec {
                        let slot = &active[u];
                        let ch = &dec_chains[u];
                        let pr = &dec_preds[u];
                        let mut n_acc = 1usize;
                        let mut ex = Vec::with_capacity(ch.len());
                        for j in 0..ch.len() - 1 {
                            let p = pr[j];
                            if p == ch[j + 1]
                                && (slot.job.ignore_eos || !engine.is_eos(p))
                                && slot.emitted + ex.len() + 1 < slot.job.max_tokens
                                && pos0s[u] + n_acc + 1 < engine.slot_max_ctx(dec_seqs[u])
                            {
                                ex.push(p);
                                n_acc += 1;
                            } else {
                                break;
                            }
                        }
                        last_preds.push(pr[n_acc - 1]);
                        acc_lens.push(n_acc);
                        acc_tokens.push(ch[..n_acc].to_vec());
                        extras.push(ex);
                    }
                    engine.commit_multi_chains_async(&dec_seqs, &dec_offs, &acc_lens, &acc_tokens)?;
                    dr.inject_accepted_multi_dev(&engine, &dec_seqs, &dec_offs, &acc_lens, &pos0s)?;
                    Ok((extras, last_preds, k_used, pf_first_toks, pp_ms))
                })();
                metrics.requests_prefilling.store(0, Ordering::Relaxed);
                match mix_res {
                    Ok((extras, last_preds, k_used, pf_first_toks, pp_ms)) => {
                        let pp_s = pp_ms / 1000.0;
                        let mut next_active = Vec::with_capacity(n_dec + take_n);
                        for (((mut slot, ex), last_pred), ku) in active.drain(..).zip(extras.into_iter()).zip(last_preds.into_iter()).zip(k_used.into_iter()) {
                            let round_acc = (ex.len() + 1) as u64;
                            slot.spec_acc_ema = if slot.spec_rounds == 0 { round_acc as f32 } else { 0.7 * slot.spec_acc_ema + 0.3 * round_acc as f32 };
                            if ku >= 2 {
                                let m = ex.len() as f32;
                                let t = if round_acc as usize >= ku { (ku - 1) as f32 } else { round_acc as f32 };
                                slot.spec_ema_m = slot.spec_ema_m * 0.75 + m;
                                slot.spec_ema_t = slot.spec_ema_t * 0.75 + t;
                            }
                            slot.spec_rounds += 1;
                            metrics.spec_rounds_total.fetch_add(1, Ordering::Relaxed);
                            metrics.spec_accepted_tokens_total.fetch_add(round_acc, Ordering::Relaxed);
                            if let Some(ref mut si) = slot.suffix {
                                si.extend(&ex);
                                si.push(last_pred);
                            }
                            let mut cancelled = false;
                            for tok in ex {
                                if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                                    cancelled = true;
                                    break;
                                }
                                slot.record_token(tok, think_open_id, think_close_id);
                                slot.emitted += 1;
                                metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                            }
                            let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                            if cancelled {
                                metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                                ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                                engine.reset_seq(slot.seq);
                                free_seqs.push(slot.seq);
                            } else {
                                ui.on_slot_decode_progress(slot.seq, slot.emitted, engine.seq_pos(slot.seq), dec_ms, 1, round_acc);
                                slot.cur_tok = last_pred;
                                next_active.push(slot);
                            }
                        }
                        for (idx, (job, cur_tok)) in pf_jobs.into_iter().zip(pf_first_toks.into_iter()).enumerate() {
                            let seq = pf_seqs[idx];
                            let prompt_n = job.prompt_ids.len();
                            let greedy = job.sampling.is_greedy() && !job.json_grammar;
                            let _ = job.tx.send(GenEvent::Prefill { prompt_n, cached_n: 0, pp_ms });
                            metrics.prompt_tokens_total.fetch_add(prompt_n as u64, Ordering::Relaxed);
                            metrics.prefill_us_total.fetch_add((pp_s * 1e6 / take_n as f64) as u64, Ordering::Relaxed);
                            metrics.observe_ttft(pp_s);
                            ui.on_slot_prefill_done(seq, prompt_n, 0, pp_ms, "none");
                            let suffix = if runtime_spec_enabled {
                                let mut si = SuffixIndex::new();
                                si.index_prompt(&job.prompt_ids);
                                si.push(cur_tok);
                                Some(si)
                            } else {
                                None
                            };
                            let hybrid = if runtime_spec_enabled {
                                let mut hd = HybridDrafter::new(hybrid_profile);
                                hd.index_prompt(&job.prompt_ids);
                                hd.push(cur_tok);
                                Some(hd)
                            } else {
                                None
                            };
                            let in_thinking = think_open_id.is_some() && job.prompt_ids.last().copied() == think_open_id && Some(cur_tok) != think_close_id;
                            next_active.push(StdActiveSlot { seq, job, cur_tok, emitted: 0, prompt_n, cached_n: 0, pp_ms, greedy, ubtree_synced: true, mtp_synced: false, suffix, hybrid, grammar: None, recent: Vec::new(), started_at: Instant::now(), spec_acc_ema: 0.0, spec_ema_m: 1.4, spec_ema_t: 2.0, spec_rounds: 0, spec_wide: false, spec_narrow: false, in_thinking, think_toks: 0, first_emitted: false, loop_detector: rad_http::LoopDetector::new(), loop_checked_len: 0 });
                        }
                        active = next_active;
                        metrics.requests_active.store(active.len() as i64, Ordering::Relaxed);
                        continue;
                    }
                    Err(e) => {
                        eprintln!("mixed_verify_and_prefill fallback: {e}");
                        for sq in pf_seqs {
                            engine.reset_seq(sq);
                            free_seqs.push(sq);
                        }
                        for j in pf_jobs.into_iter().rev() {
                            pending.insert(0, j);
                        }
                    }
                }
            }
        }
        if !pending.is_empty() && !free_seqs.is_empty() {
            continue;
        }
        if active.len() == 1
            && active[0].seq == 0
            && runtime_spec_enabled
            && dstreamer.is_some()
            && active[0].grammar.is_none()
            && (active[0].greedy || (active[0].job.sampling.repetition_penalty - 1.0).abs() < 1e-4)
            && (pending.is_empty() || free_seqs.is_empty())
        {
            let ds = dstreamer.as_mut().unwrap();
            let slot = &mut active[0];
            let adapt_tree = std::env::var("RAD_DSTREAMER_ADAPT_TREE").map(|v| v != "0").unwrap_or(true);
            let use_gdn_hybrid = reload_spec.dstreamer_window < 2
                && engine.has_gdn()
                && ds.has_tap_ring()
                && ds.has_df2_selector()
                && ds.cfg.n_mask == 8
                && adapt_tree;
            let env_ds_k = std::env::var("RAD_DSTREAMER_K").ok().and_then(|v| v.parse::<usize>().ok());
            let use_dense_adapt = reload_spec.dstreamer_window < 2
                && env_ds_k.is_none()
                && !cfg!(target_os = "macos")
                && !engine.has_gdn()
                && ds.has_tap_ring()
                && ds.cfg.n_mask >= 16;
            let base_k = if reload_spec.dstreamer_window >= 2 {
                reload_spec.dstreamer_window
            } else if use_gdn_hybrid {
                ds.window_size().min(8)
            } else if use_dense_adapt {
                ds.cfg.n_mask.min(6)
            } else if engine.has_gdn() && !cfg!(target_os = "macos") && ds.has_tap_ring() {
                ds.window_size().min(6)
            } else {
                ds.window_size()
            };
            let allow_wide = !engine.has_gdn();
            let wide_n = std::env::var("RAD_WIDE_TREE_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(if use_dense_adapt { ds.cfg.n_mask.min(8) } else if ds.cfg.n_mask >= 16 { 12 } else { 8 });
            let narrow_n = std::env::var("RAD_NARROW_TREE_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4);
            let very_narrow_n = std::env::var("RAD_VERY_NARROW_TREE_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(3);
            let gdn_narrow_k = std::env::var("RAD_DSTREAMER_GDN_NARROW_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(if engine.tt_qwen4.is_some() { 8 } else { 4 });
            let (adapt_k, max_k_cap) = if use_gdn_hybrid {
                if engine.pos >= 16384 {
                    (12usize, 12usize)
                } else if gdn_narrow_k < base_k && slot.spec_narrow {
                    (gdn_narrow_k, ds.cfg.n_mask)
                } else {
                    (base_k, ds.cfg.n_mask)
                }
            } else if reload_spec.dstreamer_window < 2 && ds.has_tap_ring() {
                let ak = if allow_wide && !cfg!(target_os = "macos") && wide_n > base_k && slot.spec_wide {
                    wide_n
                } else if very_narrow_n < narrow_n && slot.spec_rounds >= (if use_dense_adapt { 4 } else { 8 }) && slot.spec_acc_ema < 1.75f32 {
                    very_narrow_n
                } else if narrow_n < base_k && slot.spec_narrow {
                    narrow_n
                } else {
                    base_k
                };
                (ak, ds.cfg.n_mask)
            } else {
                (base_k, ds.cfg.n_mask)
            };
            let cur_pos = pending_tt_commit
                .as_ref()
                .map(|(_, p0, p)| p0 + p.len())
                .unwrap_or(engine.pos);
            let avail_ctx = engine.max_ctx.saturating_sub(cur_pos + 2);
            let rem_tok = slot.job.max_tokens.saturating_sub(slot.emitted);
            if avail_ctx >= 2 && rem_tok >= 2 {
                let eff_k = adapt_k.min(max_k_cap).min(avail_ctx).max(2);
                let sample_cfg = if slot.greedy {
                    None
                } else {
                    let sd = slot.job.sampling.seed;
                    slot.job.sampling.seed = sd.wrapping_add(eff_k as u64 + 8);
                    Some((
                        slot.job.sampling.temperature,
                        slot.job.sampling.top_k as i32,
                        slot.job.sampling.top_p,
                        slot.job.sampling.min_p,
                        sd,
                    ))
                };
                let step_res = (|| -> anyhow::Result<(Vec<i32>, i32, bool)> {
                    let mut used_suffix = false;
                    let is_gdn = engine.has_gdn();
                    let is_dense = !is_gdn && engine.cfg.n_expert == 0;
                    let is_tt = engine.tt_qwen4.is_some() || engine.tt_muse().is_some();
                    let suf_default = if is_dense { 31 } else if is_gdn { 15 } else if use_dense_adapt { 15 } else { 15 };
                    let suf_max = std::env::var("RAD_SUFFIX_CAP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(suf_default);
                    let mut suf_cap = eff_k
                        .max(suf_max)
                        .min(avail_ctx.saturating_sub(1))
                        .min(rem_tok.saturating_sub(1).max(1));
                    if is_tt {
                        let tt_suf_cap = if is_dense { 31 } else { 15 };
                        suf_cap = suf_cap.min(tt_suf_cap);
                    }
                    let g_def = if is_tt {
                        if slot.spec_acc_ema >= 4.0f32 { 16 } else { 8 }
                    } else if is_gdn {
                        6
                    } else if use_dense_adapt {
                        8
                    } else {
                        24
                    };
                    let mut graft_max = std::env::var("RAD_SINGLE_GRAFT_MAX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(g_def);
                    if is_tt {
                        let tt_gcap = if slot.spec_acc_ema >= 4.0f32 { 16 } else { 8 };
                        graft_max = graft_max.min(tt_gcap);
                    }
                    let gpu_direct_on = std::env::var("RAD_DSTREAMER_GPU_DIRECT").map(|v| v != "0").unwrap_or(true);
                    let ext_on = std::env::var("RAD_DSTREAMER_EXT").map(|v| v == "1").unwrap_or(false);
                    let ext_lp = std::env::var("RAD_DSTREAMER_EXT_LP").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(-0.50f32);
                    let ext_min_ema = std::env::var("RAD_DSTREAMER_EXT_MIN_EMA").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(4.5f32);
                    let ext_max_n = std::env::var("RAD_DSTREAMER_EXT_MAX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(15usize);
                    if slot.job.req_uid != ds_ext_req_uid {
                        ds_ext_req_uid = slot.job.req_uid;
                        ds_ext_cooldown = 0;
                    }
                    let ext_ready = if ds_ext_cooldown > 0 {
                        ds_ext_cooldown -= 1;
                        false
                    } else {
                        true
                    };
                    let pos0 = cur_pos;
                    let want_ext = ext_on
                        && ext_ready
                        && is_gdn
                        && !is_tt
                        && tp_ref.is_none()
                        && eff_k == ds.cfg.n_mask
                        && ds.cfg.n_mask == 8
                        && slot.spec_rounds >= 1
                        && slot.spec_acc_ema >= ext_min_ema
                        && avail_ctx >= ext_max_n + 2
                        && rem_tok >= 10;
                    let mut used_ext_p2 = false;
                    let tt_suffix_adapt = std::env::var("RAD_TT_SUFFIX_ADAPT").map(|v| v != "0").unwrap_or(true);
                    let (prop, preds, real_len) = if let Some(mut sp) = if engine.tt_qwen4.is_none() || tt_suffix_adapt {
                        ds.propose_suffix_adaptive(
                            slot.cur_tok,
                            suffix_corpus.as_ref(),
                            &suffix_stats,
                            suf_cap,
                        )
                    } else {
                        None
                    } {
                        if let Some((_, _, pend_p)) = pending_tt_commit.take() {
                            engine.commit_ubtree_async(&pend_p)?;
                        }
                        used_suffix = true;
                        let rlen = sp.tokens.len();
                        if !is_tt && rlen > 16 && rlen <= 64 {
                            let blen = if rlen > 32 { 64 } else { 32 };
                            if blen > rlen {
                                let mut cur_d = sp.depths[rlen - 1];
                                let mut cur_a = sp.anc[rlen - 1];
                                for idx in rlen..blen {
                                    cur_d += 1;
                                    cur_a |= 1u64 << (idx as u32);
                                    sp.tokens.push(0);
                                    sp.parents.push((idx - 1) as i32);
                                    sp.depths.push(cur_d);
                                    sp.anc.push(cur_a);
                                }
                            }
                        }
                        let pr = tp_exec(
                            tp_ref,
                            || TpCmd::VerifyUbtree {
                                tokens: sp.tokens.clone(),
                                parents: sp.parents.clone(),
                                depths: sp.depths.clone(),
                                anc: sp.anc.clone(),
                            },
                            || engine.verify_ubtree_sampled(&sp.tokens, &sp.parents, &sp.depths, &sp.anc, &[], sample_cfg),
                        )?;
                        (sp, pr, rlen)
                    } else if want_ext {
                        let (dp, did_p2) = ds.draft_tree_ext_seq(0, slot.cur_tok, &mut engine, eff_k, ext_max_n, ext_lp)?;
                        used_ext_p2 = did_p2;
                        let rlen = dp.tokens.len();
                        let pr = engine.verify_ubtree_sampled(&dp.tokens, &dp.parents, &dp.depths, &dp.anc, &[], sample_cfg)?;
                        (dp, pr, rlen)
                    } else if gpu_direct_on
                        && !is_tt
                        && tp_ref.is_none()
                        && !engine.has_ple()
                        && (graft_max <= eff_k || (!is_gdn && !slot.spec_wide))
                    {
                        if let Some((d_pack, v_b, is_tree)) = ds.draft_tree_enqueue_dev(0, slot.cur_tok, &mut engine, eff_k)? {
                            let (tokens, parents, depths, anc, pr) = engine.verify_ubtree_dev_tree_sampled(
                                d_pack,
                                v_b,
                                is_tree,
                                &[],
                                sample_cfg,
                            )?;
                            let rlen = tokens.len();
                            (rad_core::UBTreeProposal { tokens, parents, depths, anc }, pr, rlen)
                        } else {
                            let mut dp = ds.draft_tree_seq(0, slot.cur_tok, &mut engine, Some(eff_k))?;
                            ds.try_graft_suffix(&mut dp, suffix_corpus.as_ref(), &suffix_stats, avail_ctx, graft_max);
                            let rlen = dp.tokens.len();
                            let pr = engine.verify_ubtree_sampled(&dp.tokens, &dp.parents, &dp.depths, &dp.anc, &[], sample_cfg)?;
                            (dp, pr, rlen)
                        }
                    } else {
                        let mut dp = if let Some((_, _, pend_p)) = pending_tt_commit.take() {
                            ds.commit_and_draft_tree_seq(0, &pend_p, slot.cur_tok, &mut engine, Some(eff_k))?
                        } else {
                            ds.draft_tree_seq(0, slot.cur_tok, &mut engine, Some(eff_k))?
                        };
                        ds.try_graft_suffix(&mut dp, suffix_corpus.as_ref(), &suffix_stats, avail_ctx, graft_max);
                        let rlen = dp.tokens.len();
                        let pr = tp_exec(
                            tp_ref,
                            || TpCmd::VerifyUbtree {
                                tokens: dp.tokens.clone(),
                                parents: dp.parents.clone(),
                                depths: dp.depths.clone(),
                                anc: dp.anc.clone(),
                            },
                            || engine.verify_ubtree_sampled(&dp.tokens, &dp.parents, &dp.depths, &dp.anc, &[], sample_cfg),
                        )?;
                        (dp, pr, rlen)
                    };
                    let mut path: Vec<i32> = Vec::with_capacity(prop.tokens.len());
                    let mut extra: Vec<i32> = Vec::with_capacity(prop.tokens.len());
                    path.push(0);
                    let mut cur = 0usize;
                    let mut rej_seed = slot.job.sampling.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(pos0 as u64);
                    let last_pred;
                    loop {
                        let pred = preds[cur];
                        if !slot.job.ignore_eos && engine.is_eos(pred) {
                            last_pred = pred;
                            break;
                        }
                        if slot.emitted + extra.len() + 1 >= slot.job.max_tokens
                            || pos0 + path.len() + 1 >= engine.max_ctx
                        {
                            last_pred = pred;
                            break;
                        }
                        if sample_cfg.is_some() {
                            let mut accepted_ch: Option<usize> = None;
                            let mut resampled_tok = pred;
                            for c in 1..real_len {
                                if prop.parents[c] != cur as i32 {
                                    continue;
                                }
                                match speculative_reject_scalar_fallback(prop.tokens[c], pred, None, None, &mut rej_seed) {
                                    RejectOutcome::Accept(_) => {
                                        accepted_ch = Some(c);
                                        break;
                                    }
                                    RejectOutcome::RejectResample(rt) => {
                                        resampled_tok = rt;
                                    }
                                }
                            }
                            if let Some(ch) = accepted_ch {
                                cur = ch;
                                path.push(cur as i32);
                                extra.push(prop.tokens[ch]);
                            } else {
                                last_pred = resampled_tok;
                                break;
                            }
                        } else if let Some(ch) = (1..real_len).find(|&c| prop.parents[c] == cur as i32 && prop.tokens[c] == pred) {
                            cur = ch;
                            path.push(cur as i32);
                            extra.push(pred);
                        } else {
                            last_pred = pred;
                            break;
                        }
                    }
                    let mut cancelled_early = false;
                    for &tok in &extra {
                        if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                            cancelled_early = true;
                            break;
                        }
                    }
                    if !cancelled_early
                        && (slot.job.ignore_eos || !engine.is_eos(last_pred))
                        && slot.emitted + extra.len() < slot.job.max_tokens
                    {
                        if slot.job.tx.send(GenEvent::Token(last_pred as u32)).is_err() {
                            cancelled_early = true;
                        }
                    }
                    if used_ext_p2 {
                        let p2_acc = path.len().saturating_sub(8);
                        ds_ext_cooldown = if p2_acc >= 2 { 0 } else if p2_acc == 1 { 2 } else { 6 };
                    }
                    let defer_tt_commit = is_tt
                        && engine.tt_supports_commit_and_draft_tree()
                        && tp_ref.is_none()
                        && !cancelled_early
                        && (slot.job.ignore_eos || !engine.is_eos(last_pred))
                        && slot.emitted + extra.len() + 1 < slot.job.max_tokens
                        && pos0 + path.len() + 2 < engine.max_ctx
                        && pending.is_empty();
                    if defer_tt_commit {
                        pending_tt_commit = Some((slot.job.req_uid, pos0, path));
                    } else {
                        tp_exec(tp_ref, || TpCmd::CommitUbtree { path: path.clone() }, || engine.commit_ubtree_async(&path))?;
                        ds.inject_ring_accepted_dev(0, &engine, &path, pos0)?;
                    }
                    if used_suffix {
                        ds.observe_suffix_verdict(&mut suffix_stats, extra.len());
                    }
                    ds.observe_tokens(&extra);
                    ds.observe_tokens(&[last_pred]);
                    Ok((extra, last_pred, cancelled_early))
                })();
                match step_res {
                    Ok((extra, last_pred, cancelled)) => {
                        let round_acc = (extra.len() + 1) as u64;
                        let r_f = round_acc as f32;
                        slot.spec_rounds = slot.spec_rounds.saturating_add(1);
                        slot.spec_acc_ema = if slot.spec_rounds == 1 { r_f } else { slot.spec_acc_ema * 0.65 + r_f * 0.35 };
                        if use_dense_adapt && slot.spec_rounds == 1 && r_f >= 3.0 {
                            slot.spec_wide = true;
                            slot.spec_narrow = false;
                        } else if slot.spec_rounds >= 2 {
                            let ema_hi = if use_dense_adapt { 3.2f32 } else if ds.cfg.n_mask >= 16 { 4.4f32 } else { 3.8f32 };
                            let ema_lo = if use_dense_adapt { 2.7f32 } else if ds.cfg.n_mask >= 16 { 3.6f32 } else { 3.1f32 };
                            let nar_hi = if use_dense_adapt { 2.2f32 } else if use_gdn_hybrid { 2.65f32 } else { 2.5f32 };
                            let nar_lo = if use_dense_adapt { 2.7f32 } else { 3.0f32 };
                            if !slot.spec_wide && slot.spec_acc_ema >= ema_hi {
                                slot.spec_wide = true;
                                slot.spec_narrow = false;
                            } else if slot.spec_wide && slot.spec_acc_ema < ema_lo {
                                slot.spec_wide = false;
                            }
                            if !slot.spec_wide && slot.spec_acc_ema < nar_hi && (!use_gdn_hybrid || slot.spec_rounds >= 3) {
                                slot.spec_narrow = true;
                            } else if slot.spec_narrow && slot.spec_acc_ema >= nar_lo {
                                slot.spec_narrow = false;
                            }
                        }
                        metrics.spec_rounds_total.fetch_add(1, Ordering::Relaxed);
                        metrics.spec_accepted_tokens_total.fetch_add(round_acc, Ordering::Relaxed);
                        for tok in extra {
                            slot.record_token(tok, think_open_id, think_close_id);
                            slot.emitted += 1;
                            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                        }
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        if cancelled {
                            metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                            ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                            let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                            pending_tt_commit = None;
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                            free_seqs.push(slot.seq);
                            active.clear();
                        } else {
                            let disp_pos = pending_tt_commit
                                .as_ref()
                                .map(|(_, p0, p)| p0 + p.len())
                                .unwrap_or_else(|| engine.seq_pos(slot.seq));
                            ui.on_slot_decode_progress(slot.seq, slot.emitted, disp_pos, dec_ms, 1, round_acc);
                            let sent_last = (slot.job.ignore_eos || !engine.is_eos(last_pred)) && slot.emitted < slot.job.max_tokens;
                            if sent_last {
                                slot.record_token(last_pred, think_open_id, think_close_id);
                                slot.emitted += 1;
                                metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                                slot.first_emitted = true;
                            }
                            slot.cur_tok = last_pred;
                        }
                    }
                    Err(e) => {
                        let _ = slot.job.tx.send(GenEvent::Error(format!("dstreamer decode error: {e}")));
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
                        let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                        pending_tt_commit = None;
                        tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                        free_seqs.push(slot.seq);
                        active.clear();
                    }
                }
                continue;
            } else if let Some((_, _, pend_p)) = pending_tt_commit.take() {
                let _ = engine.commit_ubtree_async(&pend_p);
            }
        }

        if active.len() == 1 && active[0].seq == 0 && active[0].ubtree_synced && ubtree.is_some() && (pending.is_empty() || free_seqs.is_empty()) {
            let dr = ubtree.as_mut().unwrap();
            let slot = &mut active[0];
            let env_ubt_nodes = std::env::var("RAD_UBTREE_NODES").ok().and_then(|v| v.parse::<usize>().ok());
            let base_nodes = if ubtree_nodes >= 2 {
                ubtree_nodes
            } else if let Some(en) = env_ubt_nodes.filter(|&v| v >= 2) {
                en
            } else if engine.has_gdn() && !cfg!(target_os = "macos") {
                dr.default_tree_nodes.min(6)
            } else {
                dr.default_tree_nodes
            };
            let allow_wide = !engine.has_gdn();
            let wide_n = std::env::var("RAD_WIDE_TREE_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(if dr.block_size >= 16 { 12 } else { 8 });
            let narrow_n = std::env::var("RAD_NARROW_TREE_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4);
            let very_narrow_n = std::env::var("RAD_VERY_NARROW_TREE_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(3);
            let n_nodes = if ubtree_nodes < 2 && allow_wide && !cfg!(target_os = "macos") && wide_n > base_nodes && slot.spec_wide {
                wide_n
            } else if ubtree_nodes < 2 && very_narrow_n < narrow_n && slot.spec_rounds >= 8 && slot.spec_acc_ema < 1.85f32 {
                very_narrow_n
            } else if ubtree_nodes < 2 && narrow_n < base_nodes && slot.spec_narrow {
                narrow_n
            } else {
                base_nodes
            };
            let avail_ctx = engine.max_ctx.min(dr.max_ctx).saturating_sub(engine.pos + 2);
            if avail_ctx >= 4 && slot.emitted + 1 < slot.job.max_tokens {
                let eff_nodes = n_nodes.min(avail_ctx);
                let sample_cfg = if slot.greedy {
                    None
                } else {
                    let sd = slot.job.sampling.seed;
                    slot.job.sampling.seed = sd.wrapping_add(eff_nodes as u64 + 8);
                    Some((
                        slot.job.sampling.temperature,
                        slot.job.sampling.top_k as i32,
                        slot.job.sampling.top_p,
                        slot.job.sampling.min_p,
                        sd,
                    ))
                };
                let step_res = (|| -> anyhow::Result<(Vec<i32>, Vec<i32>, i32, bool)> {
                    let mut used_suffix = false;
                    let is_gdn = engine.has_gdn();
                    let suf_default = if is_gdn { 6 } else { 12 };
                    let suf_max = std::env::var("RAD_SUFFIX_CAP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(suf_default);
                    let suf_cap = eff_nodes
                        .max(suf_max)
                        .min(avail_ctx)
                        .min(slot.job.max_tokens.saturating_sub(slot.emitted).max(2))
                        .saturating_sub(1);
                    let mut prop = if let Some(sp) = dr.propose_suffix_adaptive(
                        slot.cur_tok,
                        suffix_corpus.as_ref(),
                        &suffix_stats,
                        suf_cap,
                    ) {
                        used_suffix = true;
                        sp
                    } else {
                        let mut dp = dr.draft_tree(slot.cur_tok, &mut engine, eff_nodes)?;
                        let g_def = if is_gdn { 6 } else { 24 };
                        let graft_max = std::env::var("RAD_SINGLE_GRAFT_MAX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(g_def);
                        dr.try_graft_suffix(&mut dp, suffix_corpus.as_ref(), &suffix_stats, avail_ctx, graft_max);
                        dp
                    };
                    let real_len = prop.tokens.len();
                    if used_suffix && real_len > 16 && real_len <= 64 {
                        let blen = if real_len > 32 { 64 } else { 32 };
                        if blen > real_len {
                            let mut cur_d = prop.depths[real_len - 1];
                            let mut cur_a = prop.anc[real_len - 1];
                            for idx in real_len..blen {
                                cur_d += 1;
                                cur_a |= 1u64 << (idx as u32);
                                prop.tokens.push(0);
                                prop.parents.push((idx - 1) as i32);
                                prop.depths.push(cur_d);
                                prop.anc.push(cur_a);
                            }
                        }
                    }
                    let pos0 = engine.pos;
                    if think_topk > 0 && slot.in_thinking && slot.think_toks >= think_topk_min && !used_suffix && slot.job.max_tokens >= 1024 {
                        rad_core::arch::standard::DECODE_MOE_TOPK.store(think_topk, Ordering::Relaxed);
                    } else {
                        rad_core::arch::standard::DECODE_MOE_TOPK.store(0, Ordering::Relaxed);
                    }
                    let preds_res = tp_exec(tp_ref, || TpCmd::VerifyUbtree { tokens: prop.tokens.clone(), parents: prop.parents.clone(), depths: prop.depths.clone(), anc: prop.anc.clone() }, || engine.verify_ubtree_sampled(&prop.tokens, &prop.parents, &prop.depths, &prop.anc, &dr.target_layer_ids, sample_cfg));
                    rad_core::arch::standard::DECODE_MOE_TOPK.store(0, Ordering::Relaxed);
                    let preds = preds_res?;
                    let mut path: Vec<i32> = Vec::with_capacity(dr.block_size.max(prop.tokens.len()));
                    let mut extra: Vec<i32> = Vec::with_capacity(dr.block_size.max(prop.tokens.len()));
                    let mut cur = 0usize;
                    path.push(0);
                    let last_pred;
                    loop {
                        let pred = preds[cur];
                        if !slot.job.ignore_eos && engine.is_eos(pred) {
                            last_pred = pred;
                            break;
                        }
                        if slot.emitted + extra.len() + 1 >= slot.job.max_tokens
                            || pos0 + path.len() + 1 >= engine.max_ctx
                        {
                            last_pred = pred;
                            break;
                        }
                        if let Some(ch) = (1..real_len).find(|&c| prop.parents[c] == cur as i32 && prop.tokens[c] == pred) {
                            path.push(ch as i32);
                            extra.push(prop.tokens[ch]);
                            cur = ch;
                        } else {
                            last_pred = pred;
                            break;
                        }
                    }
                    let mut cancelled_early = false;
                    for &tok in &extra {
                        if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                            cancelled_early = true;
                            break;
                        }
                    }
                    if !cancelled_early && (slot.job.ignore_eos || !engine.is_eos(last_pred)) && slot.emitted + extra.len() < slot.job.max_tokens {
                        if slot.job.tx.send(GenEvent::Token(last_pred as u32)).is_err() {
                            cancelled_early = true;
                        }
                    }
                    if used_suffix {
                        dr.observe_suffix_verdict(&mut suffix_stats, extra.len());
                    }
                    tp_exec(tp_ref, || TpCmd::CommitUbtree { path: path.clone() }, || engine.commit_ubtree_async(&path))?;
                    dr.inject_accepted_path_dev(&engine, &path, pos0)?;
                    dr.observe_tokens(&extra);
                    dr.observe_tokens(&[last_pred]);
                    Ok((path, extra, last_pred, cancelled_early))
                })();
                match step_res {
                    Ok((_, extra, last_pred, cancelled)) => {
                        let round_acc = (extra.len() + 1) as u64;
                        let r_f = round_acc as f32;
                        slot.spec_rounds = slot.spec_rounds.saturating_add(1);
                        slot.spec_acc_ema = if slot.spec_rounds == 1 { r_f } else { slot.spec_acc_ema * 0.65 + r_f * 0.35 };
                        if slot.spec_rounds >= 2 {
                            let ema_hi = if dr.block_size >= 16 { 4.4f32 } else { 3.8f32 };
                            let ema_lo = if dr.block_size >= 16 { 3.6f32 } else { 3.1f32 };
                            if !slot.spec_wide && slot.spec_acc_ema >= ema_hi {
                                slot.spec_wide = true;
                                slot.spec_narrow = false;
                            } else if slot.spec_wide && slot.spec_acc_ema < ema_lo {
                                slot.spec_wide = false;
                            }
                            if !slot.spec_wide && slot.spec_acc_ema < 2.5f32 {
                                slot.spec_narrow = true;
                            } else if slot.spec_narrow && slot.spec_acc_ema >= 3.0f32 {
                                slot.spec_narrow = false;
                            }
                        }
                        metrics.spec_rounds_total.fetch_add(1, Ordering::Relaxed);
                        metrics.spec_accepted_tokens_total.fetch_add(round_acc, Ordering::Relaxed);
                        for tok in extra {
                            slot.record_token(tok, think_open_id, think_close_id);
                            slot.emitted += 1;
                            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                        }
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        if cancelled {
                            metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                            ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                            let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                            free_seqs.push(slot.seq);
                            active.clear();
                        } else {
                            ui.on_slot_decode_progress(slot.seq, slot.emitted, engine.seq_pos(slot.seq), dec_ms, 1, round_acc);
                            let sent_last = (slot.job.ignore_eos || !engine.is_eos(last_pred)) && slot.emitted < slot.job.max_tokens;
                            if sent_last {
                                slot.record_token(last_pred, think_open_id, think_close_id);
                                slot.emitted += 1;
                                metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                                slot.first_emitted = true;
                            }
                            slot.cur_tok = last_pred;
                        }
                    }
                    Err(e) => {
                        let _ = slot.job.tx.send(GenEvent::Error(format!("ubtree decode error: {e}")));
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
                        let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                        tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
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
            let depth = if rt_cfg.mtp_depth >= 1 {
                rt_cfg.mtp_depth
            } else if mtp_depth >= 1 {
                mtp_depth
            } else {
                md.default_depth
            };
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
                    let mut used_suffix = false;
                    let drafts = if let Some(suf) = md.propose_suffix_adaptive(
                        suffix_corpus.as_ref(),
                        &suffix_stats,
                        eff_d.max(16).min(avail_ctx - 1).min(rem_tok),
                    ) {
                        used_suffix = true;
                        suf
                    } else {
                        md.sync_and_draft_chain(&mut engine, &[], std::ptr::null(), md.mtp_pos, eff_d, sample_cfg)?
                    };
                    let mut chain = Vec::with_capacity(1 + drafts.len());
                    chain.push(slot.cur_tok);
                    chain.extend_from_slice(&drafts);
                    let pos0 = engine.pos;
                    let preds = tp_exec(tp_ref, || TpCmd::VerifyMtp { chain: chain.clone() }, || engine.verify_mtp_chain(&chain, sample_cfg))?;
                    let mut n_acc = 1usize;
                    let mut extra = Vec::with_capacity(drafts.len());
                    for j in 0..drafts.len() {
                        let p = preds[j];
                        if p == drafts[j]
                            && (slot.job.ignore_eos || !engine.is_eos(p))
                            && slot.emitted + extra.len() + 1 < slot.job.max_tokens
                            && pos0 + n_acc + 1 < engine.max_ctx
                        {
                            extra.push(p);
                            n_acc += 1;
                        } else {
                            break;
                        }
                    }
                    if used_suffix {
                        md.observe_suffix_verdict(&mut suffix_stats, extra.len());
                    }
                    let last_pred = preds[n_acc - 1];
                    let path: Vec<i32> = (0..n_acc as i32).collect();
                    tp_exec(tp_ref, || TpCmd::CommitUbtree { path: path.clone() }, || engine.commit_ubtree_async(&path))?;
                    let mut next_toks = Vec::with_capacity(n_acc);
                    for j in 0..(n_acc - 1) {
                        next_toks.push(drafts[j]);
                    }
                    next_toks.push(last_pred);
                    md.observe_tokens(&next_toks);
                    let h_ptr = engine.last_hidden_dev_ptr();
                    md.sync_and_draft_chain(&mut engine, &next_toks, h_ptr, pos0, 0, None)?;
                    Ok((extra, last_pred))
                })();
                match step_res {
                    Ok((extra, last_pred)) => {
                        let round_acc = (extra.len() + 1) as u64;
                        metrics.spec_rounds_total.fetch_add(1, Ordering::Relaxed);
                        metrics.spec_accepted_tokens_total.fetch_add(round_acc, Ordering::Relaxed);
                        let mut cancelled = false;
                        for tok in extra {
                            if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                                cancelled = true;
                                break;
                            }
                            slot.record_token(tok, think_open_id, think_close_id);
                            slot.emitted += 1;
                            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                        }
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        if cancelled {
                            metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                            ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                            let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                            free_seqs.push(slot.seq);
                            active.clear();
                        } else {
                            ui.on_slot_decode_progress(slot.seq, slot.emitted, engine.seq_pos(slot.seq), dec_ms, 1, round_acc);
                            slot.cur_tok = last_pred;
                        }
                    }
                    Err(e) => {
                        let _ = slot.job.tx.send(GenEvent::Error(format!("mtp decode error: {e}")));
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
                        let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                        tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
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
                let draft_opt = slot.suffix.as_mut().and_then(|si| {
                    si.propose_adaptive(suffix_corpus.as_ref(), &suffix_stats, max_draft, 2, 0.12, 0.0)
                });
                if let Some(draft) = draft_opt {
                    let drafts = draft.tokens;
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
                    match tp_exec(tp_ref, || TpCmd::VerifyMtp { chain: chain.clone() }, || engine.verify_mtp_chain(&chain, sample_cfg)) {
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
                            if let Err(e) = tp_exec(tp_ref, || TpCmd::CommitUbtree { path: path.clone() }, || engine.commit_ubtree_async(&path)) {
                                let _ = slot.job.tx.send(GenEvent::Error(format!("suffix commit error: {e}")));
                                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                                ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
                                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                                tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                                free_seqs.push(slot.seq);
                                active.clear();
                                continue;
                            }
                            engine.sync_stream();
                            let round_acc = (extra.len() + 1) as u64;
                            metrics.spec_rounds_total.fetch_add(1, Ordering::Relaxed);
                            metrics.spec_accepted_tokens_total.fetch_add(round_acc, Ordering::Relaxed);
                            if let Some(ref mut si) = slot.suffix {
                                si.observe_verdict(&mut suffix_stats, extra.len());
                                si.extend(&extra);
                                si.push(last_pred);
                            }
                            let mut cancelled = false;
                            for tok in extra {
                                if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                                    cancelled = true;
                                    break;
                                }
                                slot.record_token(tok, think_open_id, think_close_id);
                                slot.emitted += 1;
                                metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                            }
                            let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                            if cancelled {
                                metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                                ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                                tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                                free_seqs.push(slot.seq);
                                active.clear();
                            } else {
                                ui.on_slot_decode_progress(slot.seq, slot.emitted, engine.seq_pos(slot.seq), dec_ms, 1, round_acc);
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

        let long_k = std::env::var("RAD_MULTI_SPEC_LONG_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4);
        let is_long_multi = active.len() >= 3 && active.iter().any(|slot| engine.seq_pos(slot.seq) >= 4096);
        let ds_has_ring = dstreamer.as_ref().map(|ds| ds.has_tap_ring()).unwrap_or(false);
        let ds_multi_min_acc = std::env::var("RAD_DSTREAMER_MULTI_MIN_ACC")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or_else(|| if !ds_has_ring && engine.cfg.n_expert > 0 && active.len() >= 4 { 1.35 } else { 0.0 });
        let ds_multi_allowed = if ds_multi_min_acc <= 0.0 {
            true
        } else if ds_multi_cooldown > 0 {
            ds_multi_cooldown -= 1;
            if ds_multi_cooldown == 0 {
                ds_multi_rounds = 0;
                ds_multi_acc_ema = 2.0;
            }
            false
        } else {
            true
        };
        let want_multi_ds = runtime_spec_enabled
            && ds_multi_allowed
            && engine.supports_multi_spec()
            && (pending.is_empty() || free_seqs.is_empty())
            && active.len() <= max_multi_spec_users
            && (active.len() >= 2 || (active.len() == 1 && active[0].seq != 0))
            && dstreamer
                .as_ref()
                .map(|ds| {
                    let k_need = if reload_spec.dstreamer_window >= 2 {
                        reload_spec.dstreamer_window.min(ds.cfg.n_mask)
                    } else {
                        ds.window_size()
                    };
                    active.iter().any(|slot| slot.emitted + 1 < slot.job.max_tokens)
                        && active.iter().all(|slot| {
                            slot.grammar.is_none()
                                && (slot.greedy || (slot.job.sampling.repetition_penalty - 1.0).abs() < 1e-4)
                                && engine.seq_pos(slot.seq) + k_need + 2 < engine.slot_max_ctx(slot.seq)
                        })
                })
                .unwrap_or(false);
        if want_multi_ds {
            active.sort_unstable_by_key(|s| s.seq);
            let ds = dstreamer.as_mut().unwrap();
            let n_u = active.len();
            let base_k = if reload_spec.dstreamer_window >= 2 {
                reload_spec.dstreamer_window
            } else {
                ds.window_size()
            };
            let env_mk = std::env::var("RAD_DSTREAMER_MULTI_K").ok().and_then(|s| s.parse::<usize>().ok());
            let default_mk = if ds.has_tap_ring() {
                match n_u {
                    1 => {
                        let lo_k = std::env::var("RAD_NU1_LO_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(3);
                        if active[0].spec_rounds >= 2 && active[0].spec_acc_ema < 2.5 { lo_k } else { base_k }
                    }
                    2..=4 => base_k.min(8),
                    5 => base_k.min(6),
                    6 => base_k.min(5),
                    7..=8 => base_k.min(3),
                    _ => base_k.min(4),
                }
            } else if engine.cfg.n_expert > 0 && n_u >= 4 {
                base_k.min(2)
            } else {
                base_k
            };
            let is_tt_q4 = engine.tt_qwen4.is_some() || engine.tt_muse().is_some();
            let tt_spec_ok = is_tt_q4 && engine.tt_supports_batch_spec();
            let max_k = if is_tt_q4 {
                if tt_spec_ok {
                    std::env::var("RAD_TT_MULTI_SPEC_K")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(if n_u <= 8 { 4usize } else { 2usize })
                        .clamp(2, 4)
                } else {
                    2usize
                }
            } else {
                env_mk.unwrap_or(default_mk).min(ds.cfg.n_mask).max(2)
            };
            let seqs: Vec<usize> = active.iter().map(|s| s.seq).collect();
            let anchor_toks: Vec<i32> = active.iter().map(|s| s.cur_tok).collect();
            let pos0s: Vec<usize> = seqs.iter().map(|&sq| engine.seq_pos(sq)).collect();
            let sample_cfgs: Vec<Option<(f32, i32, f32, f32, u64)>> = active
                .iter_mut()
                .map(|slot| {
                    if slot.greedy {
                        None
                    } else {
                        let sd = slot.job.sampling.seed;
                        slot.job.sampling.seed = sd.wrapping_add(max_k as u64 + 8);
                        Some((
                            slot.job.sampling.temperature,
                            slot.job.sampling.top_k as i32,
                            slot.job.sampling.top_p,
                            slot.job.sampling.min_p,
                            sd,
                        ))
                    }
                })
                .collect();
            let mres = (|| -> anyhow::Result<(Vec<Vec<i32>>, Vec<i32>, Vec<usize>, Vec<bool>)> {
                let hetero_on = std::env::var("RAD_HETERO_K").map(|v| v != "0").unwrap_or(true);
                let env_hmk = std::env::var("RAD_HETERO_MAX_K").ok().and_then(|v| v.parse::<usize>().ok());
                let def_hmk = if is_tt_q4 { 4usize } else { match n_u { 8 => 5, 7 => 6, _ => 8 } };
                let hetero_max_k = if is_tt_q4 {
                    env_hmk.unwrap_or(def_hmk).clamp(2, 4)
                } else {
                    env_hmk.unwrap_or(def_hmk).clamp(4, 16).min(ds.cfg.n_mask)
                };
                let hetero_init_k = std::env::var("RAD_HETERO_INIT_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 4);
                let multi_suf_on = std::env::var("RAD_MULTI_SUFFIX_GRAFT")
                    .map(|v| v != "0")
                    .unwrap_or(true);
                let mut stage0_chains: Vec<Option<Vec<i32>>> = vec![None; n_u];
                let mut copy_hit_lens: Vec<usize> = vec![0usize; n_u];
                if multi_suf_on {
                    let mut s0_buf = [0i32; HYBRID_MAX_DRAFT];
                    for u in 0..n_u {
                        let avail_c = engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2);
                        let rem_t = active[u].job.max_tokens.saturating_sub(active[u].emitted).max(1);
                        let u_lim = avail_c.min(rem_t).min(if is_tt_q4 { 16 } else { 32 });
                        if u_lim >= 3 {
                            if let Some(ref mut hd) = active[u].hybrid {
                                if let Some(meta) = hd.propose_stage0_into(
                                    anchor_toks[u],
                                    suffix_corpus.as_ref(),
                                    &suffix_stats,
                                    u_lim,
                                    &mut s0_buf,
                                ) {
                                    let take = meta.len.min(u_lim.saturating_sub(1));
                                    if take >= 2 {
                                        let mut ch = Vec::with_capacity(1 + take);
                                        ch.push(anchor_toks[u]);
                                        ch.extend_from_slice(&s0_buf[..take]);
                                        copy_hit_lens[u] = ch.len();
                                        stage0_chains[u] = Some(ch);
                                    }
                                }
                            } else if let Some(ref mut si) = active[u].suffix {
                                if let Some(sp) = si.propose_adaptive(suffix_corpus.as_ref(), &suffix_stats, u_lim - 1, 3, 0.15, 0.0) {
                                    let take = sp.tokens.len().min(u_lim - 1);
                                    if take >= 2 {
                                        let mut ch = Vec::with_capacity(1 + take);
                                        ch.push(anchor_toks[u]);
                                        ch.extend_from_slice(&sp.tokens[..take]);
                                        copy_hit_lens[u] = ch.len();
                                        stage0_chains[u] = Some(ch);
                                    }
                                }
                            }
                        }
                    }
                }
                let used_stage0: Vec<bool> = stage0_chains.iter().map(|c| c.is_some()).collect();
                let all_stage0 = used_stage0.iter().all(|&x| x);
                let any_stage0 = used_stage0.iter().any(|&x| x);
                let want_hetero = (!is_tt_q4 || tt_spec_ok)
                    && hetero_on
                    && (is_tt_q4 || (ds.has_tap_ring() && ds.has_df2_selector()))
                    && env_mk.is_none()
                    && tp_ref.is_none()
                    && n_u >= 2
                    && n_u <= 8
                    && active.iter().any(|s| s.spec_rounds >= 1);
                let hetero_lens: Option<Vec<usize>> = if want_hetero && !all_stage0 {
                    let straggler_boost = std::env::var("RAD_STRAGGLER_BOOST").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(if n_u >= 2 && n_u <= 7 && pending.is_empty() && !free_seqs.is_empty() { 2.5 } else { 0.0 });
                    let mut caps = Vec::with_capacity(n_u);
                    let mut probs = Vec::with_capacity(n_u);
                    let mut rem_ts = Vec::with_capacity(n_u);
                    let mut est_st = Vec::with_capacity(n_u);
                    for u in 0..n_u {
                        let avail_c = engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2);
                        let rem_t = active[u].job.max_tokens.saturating_sub(active[u].emitted).max(1);
                        let cu = if copy_hit_lens[u] >= 2 {
                            copy_hit_lens[u].min(avail_c).min(rem_t).max(1)
                        } else {
                            hetero_max_k.min(avail_c).min(rem_t).max(1)
                        };
                        caps.push(cu);
                        rem_ts.push(rem_t);
                        let p = (active[u].spec_ema_m / active[u].spec_ema_t.max(1e-3)).clamp(0.15, 0.96);
                        probs.push(p);
                        est_st.push((rem_t as f32) * (1.0 - p).max(0.08));
                    }
                    let med_steps = if straggler_boost > 1.0 && n_u >= 3 {
                        let mut s_st = est_st.clone();
                        s_st.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        s_st[n_u / 2]
                    } else {
                        f32::INFINITY
                    };
                    let mut strag_mult = vec![1.0f32; n_u];
                    for u in 0..n_u {
                        if straggler_boost > 1.0 && rem_ts[u] >= 400 && est_st[u] > 1.6 * med_steps {
                            strag_mult[u] = straggler_boost;
                        }
                    }
                    let b_lim = if is_tt_q4 { 32 } else { 64 };
                    let plan = plan_worth_hetero_k(
                        &spec_cost,
                        &probs,
                        &caps,
                        &copy_hit_lens,
                        &strag_mult,
                        hetero_init_k,
                        b_lim,
                    );
                    let max_ku = *plan.k_vec.iter().max().unwrap_or(&1);
                    let all_ctx_ok = (0..n_u).all(|u| engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2) >= plan.k_vec[u]);
                    if all_ctx_ok && max_ku >= 2 && plan.total_m <= b_lim {
                        Some(plan.k_vec)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let can_chain_dev = !is_tt_q4
                    && !any_stage0
                    && tp_ref.is_none()
                    && n_u >= 1
                    && !engine.has_ple()
                    && ds.has_df2_selector()
                    && std::env::var("RAD_MULTI_CHAIN_DEV").map(|v| v != "0").unwrap_or(true);
                let t_draft_start = Instant::now();
                let mut did_neural_draft = false;
                let (chains, offsets, preds, verify_ms) = if all_stage0 {
                    let mut chains = Vec::with_capacity(n_u);
                    let mut offsets = Vec::with_capacity(n_u);
                    let mut cur_off = 0usize;
                    for u in 0..n_u {
                        let ch = stage0_chains[u].take().unwrap();
                        offsets.push(cur_off);
                        cur_off += ch.len();
                        chains.push(ch);
                    }
                    let tv = Instant::now();
                    let preds = tp_exec(
                        tp_ref,
                        || TpCmd::VerifyMulti { seqs: seqs.clone(), chains: chains.clone() },
                        || engine.verify_multi_chains(&seqs, &chains, &[], &sample_cfgs),
                    )?;
                    (chains, offsets, preds, tv.elapsed().as_secs_f32() * 1000.0)
                } else if let Some(ref k_vec) = hetero_lens {
                    if is_tt_q4 {
                        let neural_idx: Vec<usize> = (0..n_u).filter(|&u| stage0_chains[u].is_none() && k_vec[u] >= 2).collect();
                        let mut chains: Vec<Vec<i32>> = vec![Vec::new(); n_u];
                        if !neural_idx.is_empty() {
                            did_neural_draft = true;
                            let n_seqs: Vec<usize> = neural_idx.iter().map(|&u| seqs[u]).collect();
                            let n_ancs: Vec<i32> = neural_idx.iter().map(|&u| anchor_toks[u]).collect();
                            let n_ks: Vec<usize> = neural_idx.iter().map(|&u| k_vec[u]).collect();
                            let n_chains = engine.tt_draft_multi_k(&n_seqs, &n_ancs, &n_ks, None)?;
                            for (&u, ch) in neural_idx.iter().zip(n_chains.into_iter()) {
                                chains[u] = ch;
                            }
                        }
                        let mut offsets = Vec::with_capacity(n_u);
                        let mut cur_off = 0usize;
                        for u in 0..n_u {
                            if let Some(ch) = stage0_chains[u].take() {
                                chains[u] = ch;
                            } else if chains[u].is_empty() {
                                chains[u] = vec![anchor_toks[u]];
                            }
                            offsets.push(cur_off);
                            cur_off += chains[u].len();
                        }
                        let tv = Instant::now();
                        let preds = engine.verify_multi_chains(&seqs, &chains, &[], &sample_cfgs)?;
                        (chains, offsets, preds, tv.elapsed().as_secs_f32() * 1000.0)
                    } else {
                        let draft_k = (*k_vec.iter().max().unwrap_or(&4)).clamp(2, ds.cfg.n_mask);
                        if can_chain_dev {
                            did_neural_draft = true;
                            let packed_on = std::env::var("RAD_PACKED_DRAFT").map(|v| v != "0").unwrap_or(true);
                            let dev_draft = if packed_on {
                                if let Some(pt) = ds.draft_multi_enqueue_packed(&seqs, &anchor_toks, k_vec, &mut engine)? {
                                    Some((pt, 0usize))
                                } else {
                                    ds.draft_multi_enqueue(&seqs, &anchor_toks, &mut engine, draft_k)?
                                }
                            } else {
                                ds.draft_multi_enqueue(&seqs, &anchor_toks, &mut engine, draft_k)?
                            };
                            if let Some((d_toks, bs)) = dev_draft {
                                let tv = Instant::now();
                                let (ch, pr) = engine.verify_multi_chains_dev_toks_hetero(&seqs, bs, k_vec, d_toks, std::ptr::null_mut(), &[], &sample_cfgs)?;
                                let vms = tv.elapsed().as_secs_f32() * 1000.0;
                                let mut offs = Vec::with_capacity(n_u);
                                let mut acc_o = 0usize;
                                for &ku in k_vec {
                                    offs.push(acc_o);
                                    acc_o += ku;
                                }
                                (ch, offs, pr, vms)
                            } else {
                                let mut chains = ds.draft_multi(&seqs, &anchor_toks, &mut engine, draft_k)?;
                                let mut offsets = Vec::with_capacity(n_u);
                                let mut cur_off = 0usize;
                                for u in 0..n_u {
                                    let ku = k_vec[u].min(chains[u].len()).max(1);
                                    chains[u].truncate(ku);
                                    offsets.push(cur_off);
                                    cur_off += chains[u].len();
                                }
                                let tv = Instant::now();
                                let preds = engine.verify_multi_chains(&seqs, &chains, &[], &sample_cfgs)?;
                                (chains, offsets, preds, tv.elapsed().as_secs_f32() * 1000.0)
                            }
                        } else {
                            let neural_idx: Vec<usize> = (0..n_u).filter(|&u| stage0_chains[u].is_none() && k_vec[u] >= 2).collect();
                            let mut chains: Vec<Vec<i32>> = vec![Vec::new(); n_u];
                            if !neural_idx.is_empty() {
                                did_neural_draft = true;
                                let n_seqs: Vec<usize> = neural_idx.iter().map(|&u| seqs[u]).collect();
                                let n_ancs: Vec<i32> = neural_idx.iter().map(|&u| anchor_toks[u]).collect();
                                let n_dk = neural_idx.iter().map(|&u| k_vec[u]).max().unwrap_or(2).clamp(2, ds.cfg.n_mask);
                                let n_chains = ds.draft_multi(&n_seqs, &n_ancs, &mut engine, n_dk)?;
                                for (&u, mut ch) in neural_idx.iter().zip(n_chains.into_iter()) {
                                    let ku = k_vec[u].min(ch.len()).max(1);
                                    ch.truncate(ku);
                                    chains[u] = ch;
                                }
                            }
                            let mut offsets = Vec::with_capacity(n_u);
                            let mut cur_off = 0usize;
                            for u in 0..n_u {
                                if let Some(ch) = stage0_chains[u].take() {
                                    chains[u] = ch;
                                } else if chains[u].is_empty() {
                                    chains[u] = vec![anchor_toks[u]];
                                }
                                offsets.push(cur_off);
                                cur_off += chains[u].len();
                            }
                            let tv = Instant::now();
                            let preds = tp_exec(tp_ref, || TpCmd::VerifyMulti { seqs: seqs.clone(), chains: chains.clone() }, || engine.verify_multi_chains(&seqs, &chains, &[], &sample_cfgs))?;
                            (chains, offsets, preds, tv.elapsed().as_secs_f32() * 1000.0)
                        }
                    }
                } else if can_chain_dev && (0..n_u).all(|u| engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2) >= max_k) {
                    did_neural_draft = true;
                    if let Some((d_toks, bs)) = ds.draft_multi_enqueue(&seqs, &anchor_toks, &mut engine, max_k)? {
                        let tv = Instant::now();
                        let (ch, pr) = engine.verify_multi_chains_dev_toks(&seqs, bs, d_toks, std::ptr::null_mut(), &[], &sample_cfgs)?;
                        let vms = tv.elapsed().as_secs_f32() * 1000.0;
                        let offs: Vec<usize> = (0..n_u).map(|u| u * bs).collect();
                        (ch, offs, pr, vms)
                    } else {
                        let mut chains = ds.draft_multi(&seqs, &anchor_toks, &mut engine, max_k)?;
                        let mut offsets = Vec::with_capacity(n_u);
                        let mut cur_off = 0usize;
                        for u in 0..n_u {
                            let avail = engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2).max(1);
                            let lim = avail.min(chains[u].len()).max(1);
                            chains[u].truncate(lim);
                            offsets.push(cur_off);
                            cur_off += chains[u].len();
                        }
                        let tv = Instant::now();
                        let preds = engine.verify_multi_chains(&seqs, &chains, &[], &sample_cfgs)?;
                        (chains, offsets, preds, tv.elapsed().as_secs_f32() * 1000.0)
                    }
                } else {
                    let neural_idx: Vec<usize> = (0..n_u).filter(|&u| stage0_chains[u].is_none()).collect();
                    let mut chains: Vec<Vec<i32>> = vec![Vec::new(); n_u];
                    if !neural_idx.is_empty() {
                        did_neural_draft = true;
                        let n_seqs: Vec<usize> = neural_idx.iter().map(|&u| seqs[u]).collect();
                        let n_ancs: Vec<i32> = neural_idx.iter().map(|&u| anchor_toks[u]).collect();
                        let n_chains = ds.draft_multi(&n_seqs, &n_ancs, &mut engine, max_k)?;
                        for (&u, mut ch) in neural_idx.iter().zip(n_chains.into_iter()) {
                            let avail = engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2).max(1);
                            let lim = avail.min(ch.len()).max(1);
                            ch.truncate(lim);
                            chains[u] = ch;
                        }
                    }
                    let mut offsets = Vec::with_capacity(n_u);
                    let mut cur_off = 0usize;
                    for u in 0..n_u {
                        if let Some(ch) = stage0_chains[u].take() {
                            chains[u] = ch;
                        } else if chains[u].is_empty() {
                            chains[u] = vec![anchor_toks[u]];
                        }
                        offsets.push(cur_off);
                        cur_off += chains[u].len();
                    }
                    let tv = Instant::now();
                    let preds = tp_exec(
                        tp_ref,
                        || TpCmd::VerifyMulti { seqs: seqs.clone(), chains: chains.clone() },
                        || engine.verify_multi_chains(&seqs, &chains, &[], &sample_cfgs),
                    )?;
                    (chains, offsets, preds, tv.elapsed().as_secs_f32() * 1000.0)
                };
                let total_m: usize = chains.iter().map(|c| c.len()).sum();
                let total_elapsed_ms = t_draft_start.elapsed().as_secs_f32() * 1000.0;
                if did_neural_draft {
                    let est_draft_ms = (total_elapsed_ms - verify_ms).max(0.05);
                    spec_cost.observe_draft_ms(est_draft_ms);
                }
                spec_cost.observe_verify_ms(total_m, verify_ms);
                let k_used: Vec<usize> = chains.iter().map(|c| c.len()).collect();
                let mut acc_lens = Vec::with_capacity(n_u);
                let mut acc_tokens: Vec<Vec<i32>> = Vec::with_capacity(n_u);
                let mut extras: Vec<Vec<i32>> = Vec::with_capacity(n_u);
                let mut last_preds = Vec::with_capacity(n_u);
                for u in 0..n_u {
                    let slot = &active[u];
                    let ch = &chains[u];
                    let pr = &preds[u];
                    let mut n_acc = 1usize;
                    let mut ex = Vec::with_capacity(ch.len());
                    let mut rej_seed = slot.job.sampling.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(pos0s[u] as u64);
                    let mut override_last: Option<i32> = None;
                    for j in 0..ch.len() - 1 {
                        let p = pr[j];
                        let can_step = (slot.job.ignore_eos || !engine.is_eos(p))
                            && slot.emitted + ex.len() + 1 < slot.job.max_tokens
                            && pos0s[u] + n_acc + 1 < engine.slot_max_ctx(seqs[u]);
                        if !can_step {
                            break;
                        }
                        if sample_cfgs[u].is_some() {
                            match speculative_reject_scalar_fallback(ch[j + 1], p, None, None, &mut rej_seed) {
                                RejectOutcome::Accept(tok) => {
                                    ex.push(tok);
                                    n_acc += 1;
                                }
                                RejectOutcome::RejectResample(rt) => {
                                    override_last = Some(rt);
                                    break;
                                }
                            }
                        } else if p == ch[j + 1] {
                            ex.push(p);
                            n_acc += 1;
                        } else {
                            break;
                        }
                    }
                    last_preds.push(override_last.unwrap_or(pr[n_acc - 1]));
                    acc_lens.push(n_acc);
                    acc_tokens.push(ch[..n_acc].to_vec());
                    extras.push(ex);
                }
                tp_exec(
                    tp_ref,
                    || TpCmd::CommitMulti {
                        seqs: seqs.clone(),
                        offsets: offsets.clone(),
                        acc_lens: acc_lens.clone(),
                        acc_tokens: acc_tokens.clone(),
                    },
                    || engine.commit_multi_chains_async(&seqs, &offsets, &acc_lens, &acc_tokens),
                )?;
                ds.inject_ring_accepted_multi_dev(&engine, &seqs, &offsets, &acc_lens, &pos0s)?;
                Ok((extras, last_preds, k_used, used_stage0))
            })();
            match mres {
                Ok((extras, last_preds, k_used, used_stage0)) => {
                    let mut sum_acc = 0usize;
                    for ex in &extras {
                        sum_acc += ex.len() + 1;
                    }
                    let batch_acc = sum_acc as f32 / n_u.max(1) as f32;
                    ds_multi_rounds = ds_multi_rounds.saturating_add(1);
                    ds_multi_acc_ema = if ds_multi_rounds == 1 {
                        batch_acc
                    } else {
                        ds_multi_acc_ema * 0.70 + batch_acc * 0.30
                    };
                    if ds_multi_min_acc > 0.0 && ds_multi_rounds >= 4 && ds_multi_acc_ema < ds_multi_min_acc {
                        ds_multi_cooldown = 24;
                    }
                    let mut next_active = Vec::with_capacity(n_u);
                    for ((((mut slot, ex), last_pred), ku), s0) in active
                        .drain(..)
                        .zip(extras.into_iter())
                        .zip(last_preds.into_iter())
                        .zip(k_used.into_iter())
                        .zip(used_stage0.into_iter())
                    {
                        let round_acc = (ex.len() + 1) as u64;
                        slot.spec_acc_ema = if slot.spec_rounds == 0 {
                            round_acc as f32
                        } else {
                            0.7 * slot.spec_acc_ema + 0.3 * round_acc as f32
                        };
                        if ku >= 2 {
                            let m = ex.len() as f32;
                            let t = if round_acc as usize >= ku { (ku - 1) as f32 } else { round_acc as f32 };
                            slot.spec_ema_m = slot.spec_ema_m * 0.75 + m;
                            slot.spec_ema_t = slot.spec_ema_t * 0.75 + t;
                        } else {
                            slot.spec_ema_m = slot.spec_ema_m * 0.85 + 0.18;
                            slot.spec_ema_t = slot.spec_ema_t * 0.85 + 0.30;
                        }
                        slot.spec_rounds += 1;
                        metrics.spec_rounds_total.fetch_add(1, Ordering::Relaxed);
                        metrics.spec_accepted_tokens_total.fetch_add(round_acc, Ordering::Relaxed);
                        if let Some(ref mut si) = slot.suffix {
                            si.extend(&ex);
                            si.push(last_pred);
                        }
                        if let Some(ref mut hd) = slot.hybrid {
                            if s0 {
                                hd.observe_verdict(&mut suffix_stats, ex.len());
                            }
                            hd.extend(&ex);
                            hd.push(last_pred);
                        }
                        let mut cancelled = false;
                        for tok in ex {
                            if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                                cancelled = true;
                                break;
                            }
                            slot.record_token(tok, think_open_id, think_close_id);
                            slot.emitted += 1;
                            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                        }
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        if cancelled {
                            metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                            ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                            let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                            free_seqs.push(slot.seq);
                        } else {
                            ui.on_slot_decode_progress(slot.seq, slot.emitted, engine.seq_pos(slot.seq), dec_ms, 1, round_acc);
                            slot.cur_tok = last_pred;
                            next_active.push(slot);
                        }
                    }
                    active = next_active;
                    continue;
                }
                Err(e) => {
                    eprintln!("multi dstreamer spec fallback: {e}");
                }
            }
        }
        let want_multi_ubt = runtime_spec_enabled
            && engine.supports_multi_spec()
            && (pending.is_empty() || free_seqs.is_empty())
            && active.len() <= max_multi_spec_users
            && !(is_long_multi && long_k < 2)
            && (active.len() >= 2 || (active.len() == 1 && active[0].seq != 0))
            && ubtree
                .as_ref()
                .map(|dr| {
                    active.len() <= dr.multi_max_seqs()
                        && active.iter().any(|slot| slot.emitted + 1 < slot.job.max_tokens)
                        && active.iter().all(|slot| {
                            slot.ubtree_synced
                                && slot.seq < dr.multi_max_seqs()
                                && slot.grammar.is_none()
                                && (slot.greedy || (slot.job.sampling.repetition_penalty - 1.0).abs() < 1e-4)
                                && engine.seq_pos(slot.seq) + dr.block_size + 2 < engine.slot_max_ctx(slot.seq)
                                && dr.slot_ctx_len(slot.seq) + dr.block_size + 2 < dr.slot_max_ctx(slot.seq)
                        })
                })
                .unwrap_or(false);
        if want_multi_ubt {
            active.sort_unstable_by_key(|s| s.seq);
            let dr = ubtree.as_mut().unwrap();
            let n_u = active.len();
            let env_k = std::env::var("RAD_MULTI_SPEC_K").ok().and_then(|v| v.parse::<usize>().ok());
            let env_k_c4 = std::env::var("RAD_MULTI_SPEC_K_C4").ok().and_then(|v| v.parse::<usize>().ok());
            let env_k_c8 = std::env::var("RAD_MULTI_SPEC_K_C8").ok().and_then(|v| v.parse::<usize>().ok());
            let max_k = if is_long_multi {
                long_k.clamp(2, 8)
            } else {
                env_k.unwrap_or(match n_u {
                    1 => {
                        let lo_k = std::env::var("RAD_NU1_LO_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(3);
                        if active[0].spec_rounds >= 2 && active[0].spec_acc_ema < 2.5 { lo_k } else { 8 }
                    }
                    2..=4 => env_k_c4.unwrap_or(8),
                    5 => 6,
                    6 => 5,
                    7..=8 => env_k_c8.unwrap_or(3),
                    9..=128 => 6,
                    _ => if cfg!(target_os = "macos") { 3 } else { 4 },
                })
            };
            let seqs: Vec<usize> = active.iter().map(|s| s.seq).collect();
            let anchor_toks: Vec<i32> = active.iter().map(|s| s.cur_tok).collect();
            let pos0s: Vec<usize> = seqs.iter().map(|&sq| engine.seq_pos(sq)).collect();
            let sample_cfgs: Vec<Option<(f32, i32, f32, f32, u64)>> = active
                .iter_mut()
                .map(|slot| {
                    if slot.greedy {
                        None
                    } else {
                        let sd = slot.job.sampling.seed;
                        slot.job.sampling.seed = sd.wrapping_add(max_k as u64 + 8);
                        Some((
                            slot.job.sampling.temperature,
                            slot.job.sampling.top_k as i32,
                            slot.job.sampling.top_p,
                            slot.job.sampling.min_p,
                            sd,
                        ))
                    }
                })
                .collect();
            let mres = (|| -> anyhow::Result<(Vec<Vec<i32>>, Vec<i32>, Vec<usize>)> {
                let hetero_on = std::env::var("RAD_HETERO_K").map(|v| v != "0").unwrap_or(true);
                let env_mk = std::env::var("RAD_HETERO_MAX_K").ok().and_then(|v| v.parse::<usize>().ok());
                let def_mk = match n_u { 8 => 5, 7 => 6, _ => 8 };
                let hetero_max_k = env_mk.unwrap_or(def_mk).clamp(4, 16).min(dr.block_size);
                let hetero_b_c8 = std::env::var("RAD_HETERO_B_C8").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32).clamp(16, 64);
                let hetero_b_c7 = std::env::var("RAD_HETERO_B_C7").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32).clamp(14, 56);
                let hetero_urg_pow = std::env::var("RAD_HETERO_URG_POW").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
                let hetero_init_k = std::env::var("RAD_HETERO_INIT_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).clamp(1, 4);
                let nu26_boost = std::env::var("RAD_NU26_BOOST").map(|v| v == "1").unwrap_or(false);
                let hetero_min_g = std::env::var("RAD_HETERO_MIN_G").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
                let want_hetero = hetero_on
                    && env_k.is_none()
                    && !is_long_multi
                    && tp_ref.is_none()
                    && n_u >= 2
                    && n_u <= 8
                    && active.iter().any(|s| s.spec_rounds >= 1);
                let hetero_lens: Option<Vec<usize>> = if want_hetero {
                    let b_target = match n_u {
                        8 => hetero_b_c8,
                        7 => hetero_b_c7,
                        6 => 32usize,
                        5 => if nu26_boost { 32usize } else { 28usize },
                        4 => if nu26_boost { 32usize } else { 24usize },
                        3 => if nu26_boost { 24usize } else { 18usize },
                        2 => if nu26_boost { 16usize } else { 14usize },
                        _ => n_u * max_k,
                    };
                    let straggler_boost = std::env::var("RAD_STRAGGLER_BOOST").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(if n_u >= 2 && n_u <= 7 && pending.is_empty() && !free_seqs.is_empty() { 2.5 } else { 0.0 });
                    let mut caps = Vec::with_capacity(n_u);
                    let mut probs = Vec::with_capacity(n_u);
                    let mut urgs = Vec::with_capacity(n_u);
                    let mut rem_ts = Vec::with_capacity(n_u);
                    let mut est_st = Vec::with_capacity(n_u);
                    let mut k_vec = Vec::with_capacity(n_u);
                    let mut sum_k = 0usize;
                    for u in 0..n_u {
                        let avail_c = engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2);
                        let rem_t = active[u].job.max_tokens.saturating_sub(active[u].emitted).max(1);
                        let cu = hetero_max_k.min(avail_c).min(rem_t).max(1);
                        caps.push(cu);
                        rem_ts.push(rem_t);
                        let p = (active[u].spec_ema_m / active[u].spec_ema_t.max(1e-3)).clamp(0.15, 0.96);
                        probs.push(p);
                        let est_steps = (rem_t as f32) * (1.0 - p).max(0.08);
                        est_st.push(est_steps);
                        urgs.push(if hetero_urg_pow > 0.0 { est_steps.powf(hetero_urg_pow) } else { 1.0 });
                        let init_k = hetero_init_k.min(cu).max(1);
                        k_vec.push(init_k);
                        sum_k += init_k;
                    }
                    let med_steps = if straggler_boost > 1.0 && n_u >= 3 {
                        let mut s_st = est_st.clone();
                        s_st.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        s_st[n_u / 2]
                    } else {
                        f32::INFINITY
                    };
                    while sum_k < b_target {
                        let mut best_u: Option<usize> = None;
                        let mut best_g = -1.0f32;
                        for u in 0..n_u {
                            if k_vec[u] < caps[u] {
                                let sb = if straggler_boost > 1.0 && rem_ts[u] >= 400 && est_st[u] > 1.6 * med_steps && k_vec[u] < 4 { straggler_boost } else { 1.0 };
                                let g = probs[u].powi(k_vec[u] as i32) * urgs[u] * sb;
                                if g > best_g {
                                    best_g = g;
                                    best_u = Some(u);
                                }
                            }
                        }
                        if let Some(u) = best_u {
                            if n_u < 7 && hetero_min_g > 0.0 && best_g < hetero_min_g && sum_k >= n_u * 2 {
                                break;
                            }
                            k_vec[u] += 1;
                            sum_k += 1;
                        } else {
                            break;
                        }
                    }
                    let max_ku = *k_vec.iter().max().unwrap_or(&2);
                    let all_ctx_ok = (0..n_u).all(|u| engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2) >= k_vec[u]);
                    if all_ctx_ok && max_ku >= 2 && sum_k <= 64 {
                        Some(k_vec)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let bs_want = max_k.clamp(2, dr.block_size);
                let can_chain_dev = tp_ref.is_none()
                    && n_u >= 1
                    && !engine.has_ple()
                    && std::env::var("RAD_MULTI_CHAIN_DEV").map(|v| v != "0").unwrap_or(true)
                    && (0..n_u).all(|u| engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2) >= bs_want);
                let multi_suf_on = std::env::var("RAD_MULTI_SUFFIX_GRAFT").map(|v| v == "1").unwrap_or(false);
                let (chains, offsets, preds) = if let Some(ref k_vec) = hetero_lens {
                    let draft_k = (*k_vec.iter().max().unwrap_or(&4)).clamp(2, dr.block_size);
                    if !engine.has_ple() && can_chain_dev {
                        let ev = std::ptr::null_mut();
                        let packed_on = std::env::var("RAD_PACKED_DRAFT").map(|v| v != "0").unwrap_or(true);
                        let (d_toks, bs) = if packed_on {
                            if let Some(pt) = dr.draft_multi_enqueue_packed(&seqs, &anchor_toks, k_vec, &mut engine, ev)? {
                                (pt, 0usize)
                            } else {
                                dr.draft_multi_enqueue(&seqs, &anchor_toks, &mut engine, draft_k, ev)?
                            }
                        } else {
                            dr.draft_multi_enqueue(&seqs, &anchor_toks, &mut engine, draft_k, ev)?
                        };
                        if multi_suf_on {
                            let mut patches: Vec<(usize, Vec<i32>)> = Vec::new();
                            let mut cur_o = 0usize;
                            for u in 0..n_u {
                                let ku = k_vec[u];
                                let base_o = if bs == 0 { cur_o } else { u * bs };
                                if ku >= 3 {
                                    if let Some(ref mut si) = active[u].suffix {
                                        if let Some(sp) = si.propose_adaptive(suffix_corpus.as_ref(), &suffix_stats, ku - 1, 3, 0.15, 0.0) {
                                            let take = sp.tokens.len().min(ku - 1);
                                            if take >= 2 {
                                                patches.push((base_o + 1, sp.tokens[..take].to_vec()));
                                            }
                                        }
                                    }
                                }
                                cur_o += ku;
                            }
                            if !patches.is_empty() {
                                dr.patch_draft_toks_slices(&patches);
                            }
                        }
                        let (ch, pr) = engine.verify_multi_chains_dev_toks_hetero(&seqs, bs, k_vec, d_toks, ev, &dr.target_layer_ids, &sample_cfgs)?;
                        let mut offs = Vec::with_capacity(n_u);
                        let mut acc_o = 0usize;
                        for &ku in k_vec {
                            offs.push(acc_o);
                            acc_o += ku;
                        }
                        (ch, offs, pr)
                    } else {
                        let packed_on = std::env::var("RAD_PACKED_DRAFT").map(|v| v != "0").unwrap_or(true);
                        let mut chains = if packed_on {
                            if let Some(ch) = dr.draft_multi_packed(&seqs, &anchor_toks, k_vec, &mut engine)? {
                                ch
                            } else {
                                dr.draft_multi(&seqs, &anchor_toks, &mut engine, draft_k)?
                            }
                        } else {
                            dr.draft_multi(&seqs, &anchor_toks, &mut engine, draft_k)?
                        };
                        let mut offsets = Vec::with_capacity(n_u);
                        let mut cur_off = 0usize;
                        for u in 0..n_u {
                            let ku = k_vec[u].min(chains[u].len()).max(1);
                            chains[u].truncate(ku);
                            if multi_suf_on && ku >= 3 {
                                if let Some(ref mut si) = active[u].suffix {
                                    if let Some(sp) = si.propose_adaptive(suffix_corpus.as_ref(), &suffix_stats, ku - 1, 3, 0.15, 0.0) {
                                        let take = sp.tokens.len().min(ku - 1);
                                        if take >= 2 {
                                            chains[u][1..1 + take].copy_from_slice(&sp.tokens[..take]);
                                        }
                                    }
                                }
                            }
                            offsets.push(cur_off);
                            cur_off += chains[u].len();
                        }
                        let preds = tp_exec(tp_ref, || TpCmd::VerifyMulti { seqs: seqs.clone(), chains: chains.clone() }, || engine.verify_multi_chains(&seqs, &chains, &dr.target_layer_ids, &sample_cfgs))?;
                        (chains, offsets, preds)
                    }
                } else if can_chain_dev {
                    let ev = std::ptr::null_mut();
                    let (d_toks, bs) = dr.draft_multi_enqueue(&seqs, &anchor_toks, &mut engine, max_k, ev)?;
                    let (ch, pr) = engine.verify_multi_chains_dev_toks(&seqs, bs, d_toks, ev, &dr.target_layer_ids, &sample_cfgs)?;
                    let offs: Vec<usize> = (0..n_u).map(|u| u * bs).collect();
                    (ch, offs, pr)
                } else {
                    let packed_on = std::env::var("RAD_PACKED_DRAFT").map(|v| v != "0").unwrap_or(true);
                    let mut chains = if packed_on && n_u == 1 {
                        let k_one = [max_k.clamp(2, dr.block_size)];
                        if let Some(ch) = dr.draft_multi_packed(&seqs, &anchor_toks, &k_one, &mut engine)? {
                            ch
                        } else {
                            dr.draft_multi(&seqs, &anchor_toks, &mut engine, max_k)?
                        }
                    } else {
                        dr.draft_multi(&seqs, &anchor_toks, &mut engine, max_k)?
                    };
                    let mut offsets = Vec::with_capacity(n_u);
                    let mut cur_off = 0usize;
                    for u in 0..n_u {
                        let avail = engine.slot_max_ctx(seqs[u]).saturating_sub(pos0s[u] + 2).max(1);
                        let lim = avail.min(chains[u].len()).max(1);
                        chains[u].truncate(lim);
                        if multi_suf_on && lim >= 3 {
                            if let Some(ref mut si) = active[u].suffix {
                                if let Some(sp) = si.propose_adaptive(suffix_corpus.as_ref(), &suffix_stats, lim - 1, 3, 0.15, 0.0) {
                                    let take = sp.tokens.len().min(lim - 1);
                                    if take >= 2 {
                                        chains[u][1..1 + take].copy_from_slice(&sp.tokens[..take]);
                                    }
                                }
                            }
                        }
                        offsets.push(cur_off);
                        cur_off += chains[u].len();
                    }
                    let preds = tp_exec(tp_ref, || TpCmd::VerifyMulti { seqs: seqs.clone(), chains: chains.clone() }, || engine.verify_multi_chains(&seqs, &chains, &dr.target_layer_ids, &sample_cfgs))?;
                    (chains, offsets, preds)
                };
                let k_used: Vec<usize> = chains.iter().map(|c| c.len()).collect();
                let mut acc_lens = Vec::with_capacity(n_u);
                let mut acc_tokens: Vec<Vec<i32>> = Vec::with_capacity(n_u);
                let mut extras: Vec<Vec<i32>> = Vec::with_capacity(n_u);
                let mut last_preds = Vec::with_capacity(n_u);
                for u in 0..n_u {
                    let slot = &active[u];
                    let ch = &chains[u];
                    let pr = &preds[u];
                    let mut n_acc = 1usize;
                    let mut ex = Vec::with_capacity(ch.len());
                    for j in 0..ch.len() - 1 {
                        let p = pr[j];
                        if p == ch[j + 1]
                            && (slot.job.ignore_eos || !engine.is_eos(p))
                            && slot.emitted + ex.len() + 1 < slot.job.max_tokens
                            && pos0s[u] + n_acc + 1 < engine.slot_max_ctx(seqs[u])
                        {
                            ex.push(p);
                            n_acc += 1;
                        } else {
                            break;
                        }
                    }
                    last_preds.push(pr[n_acc - 1]);
                    acc_lens.push(n_acc);
                    acc_tokens.push(ch[..n_acc].to_vec());
                    extras.push(ex);
                }
                tp_exec(tp_ref, || TpCmd::CommitMulti { seqs: seqs.clone(), offsets: offsets.clone(), acc_lens: acc_lens.clone(), acc_tokens: acc_tokens.clone() }, || engine.commit_multi_chains_async(&seqs, &offsets, &acc_lens, &acc_tokens))?;
                dr.inject_accepted_multi_dev(&engine, &seqs, &offsets, &acc_lens, &pos0s)?;
                Ok((extras, last_preds, k_used))
            })();
            match mres {
                Ok((extras, last_preds, k_used)) => {
                    let mut next_active = Vec::with_capacity(n_u);
                    for (((mut slot, ex), last_pred), ku) in active.drain(..).zip(extras.into_iter()).zip(last_preds.into_iter()).zip(k_used.into_iter()) {
                        let round_acc = (ex.len() + 1) as u64;
                        slot.spec_acc_ema = if slot.spec_rounds == 0 {
                            round_acc as f32
                        } else {
                            0.7 * slot.spec_acc_ema + 0.3 * round_acc as f32
                        };
                        if ku >= 2 {
                            let m = ex.len() as f32;
                            let t = if round_acc as usize >= ku { (ku - 1) as f32 } else { round_acc as f32 };
                            slot.spec_ema_m = slot.spec_ema_m * 0.75 + m;
                            slot.spec_ema_t = slot.spec_ema_t * 0.75 + t;
                        } else {
                            slot.spec_ema_m = slot.spec_ema_m * 0.85 + 0.18;
                            slot.spec_ema_t = slot.spec_ema_t * 0.85 + 0.30;
                        }
                        slot.spec_rounds += 1;
                        metrics.spec_rounds_total.fetch_add(1, Ordering::Relaxed);
                        metrics.spec_accepted_tokens_total.fetch_add(round_acc, Ordering::Relaxed);
                        if let Some(ref mut si) = slot.suffix {
                            si.extend(&ex);
                            si.push(last_pred);
                        }
                        if let Some(ref mut hd) = slot.hybrid {
                            hd.extend(&ex);
                            hd.push(last_pred);
                        }
                        let mut cancelled = false;
                        for tok in ex {
                            if slot.job.tx.send(GenEvent::Token(tok as u32)).is_err() {
                                cancelled = true;
                                break;
                            }
                            slot.record_token(tok, think_open_id, think_close_id);
                            slot.emitted += 1;
                            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
                        }
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        if cancelled {
                            metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                            ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                            let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                            tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                            free_seqs.push(slot.seq);
                        } else {
                            ui.on_slot_decode_progress(slot.seq, slot.emitted, engine.seq_pos(slot.seq), dec_ms, 1, round_acc);
                            slot.cur_tok = last_pred;
                            next_active.push(slot);
                        }
                    }
                    active = next_active;
                    continue;
                }
                Err(e) => {
                    eprintln!("multi ubtree spec fallback: {e}");
                    for s in &mut active {
                        s.ubtree_synced = false;
                    }
                }
            }
        }

        if active.len() == 1 {
            active[0].ubtree_synced = false;
            active[0].mtp_synced = false;
            let slot = &mut active[0];
            match tp_exec(tp_ref, || TpCmd::StepSeq { seq: slot.seq, tok: slot.cur_tok }, || engine.step_seq(slot.seq, slot.cur_tok)) {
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
                    if let Some(ref mut hd) = slot.hybrid {
                        hd.push(slot.cur_tok);
                    }
                }
                Err(e) => {
                    let _ = slot.job.tx.send(GenEvent::Error(format!("decode error: {e}")));
                    let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                    ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
                    let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                    tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                    free_seqs.push(slot.seq);
                    active.clear();
                }
            }
        } else {
            for s in &mut active {
                s.ubtree_synced = false;
                s.mtp_synced = false;
            }
            active.sort_unstable_by_key(|s| s.seq);
            let seqs: Vec<usize> = active.iter().map(|s| s.seq).collect();
            let toks: Vec<i32> = active.iter().map(|s| s.cur_tok).collect();
            let all_gpu_sample = tp_ref.is_none()
                && active.iter().all(|slot| slot.greedy || (slot.grammar.is_none() && (slot.job.sampling.repetition_penalty - 1.0).abs() < 1e-4));
            let any_sampled = active.iter().any(|slot| !slot.greedy);
            let step_res = if all_gpu_sample && any_sampled {
                let cfgs: Vec<Option<(f32, i32, f32, f32, u64)>> = active
                    .iter_mut()
                    .map(|slot| {
                        if slot.greedy {
                            None
                        } else {
                            let sd = slot.job.sampling.seed;
                            slot.job.sampling.seed = sd.wrapping_add(1);
                            Some((
                                slot.job.sampling.temperature,
                                slot.job.sampling.top_k as i32,
                                slot.job.sampling.top_p,
                                slot.job.sampling.min_p,
                                sd,
                            ))
                        }
                    })
                    .collect();
                engine.step_multi_sampled(&seqs, &toks, &cfgs).map(|v| (v, true))
            } else {
                tp_exec(tp_ref, || TpCmd::StepMulti { seqs: seqs.clone(), toks: toks.clone() }, || engine.step_multi(&seqs, &toks)).map(|v| (v, false))
            };
            match step_res {
                Ok((next_toks, already_sampled)) => {
                    if already_sampled {
                        for (slot, t) in active.iter_mut().zip(next_toks.into_iter()) {
                            slot.cur_tok = t;
                            if let Some(ref mut si) = slot.suffix {
                                si.push(slot.cur_tok);
                            }
                            if let Some(ref mut hd) = slot.hybrid {
                                hd.push(slot.cur_tok);
                            }
                        }
                    } else {
                        let mut gpu_reqs: Vec<(usize, f32, i32, f32, f32, u64)> = Vec::new();
                        for (idx, slot) in active.iter_mut().enumerate() {
                            if !slot.greedy && slot.grammar.is_none() && (slot.job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                                let sd = slot.job.sampling.seed;
                                slot.job.sampling.seed = sd.wrapping_add(1);
                                gpu_reqs.push((idx, slot.job.sampling.temperature, slot.job.sampling.top_k as i32, slot.job.sampling.top_p, slot.job.sampling.min_p, sd));
                            }
                        }
                        let gpu_toks = if gpu_reqs.is_empty() {
                            None
                        } else {
                            engine.sample_multi_logits_gpu_batch(&gpu_reqs).ok()
                        };
                        let mut gpu_pos = 0usize;
                        for (idx, (slot, t)) in active.iter_mut().zip(next_toks.into_iter()).enumerate() {
                            if slot.greedy {
                                slot.cur_tok = t;
                            } else if slot.grammar.is_none() && (slot.job.sampling.repetition_penalty - 1.0).abs() < 1e-4 {
                                slot.cur_tok = gpu_toks.as_ref().and_then(|v| v.get(gpu_pos).copied()).unwrap_or(t);
                                gpu_pos += 1;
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
                            if let Some(ref mut hd) = slot.hybrid {
                                hd.push(slot.cur_tok);
                            }
                        }
                    }
                }
                Err(e) => {
                    for slot in active.drain(..) {
                        let _ = slot.job.tx.send(GenEvent::Error(format!("decode error: {e}")));
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
                        let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                        tp_exec_unit(tp_ref, || TpCmd::ResetSeq { seq: slot.seq }, || engine.reset_seq(slot.seq));
                        free_seqs.push(slot.seq);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::SamplingParams;

    fn make_test_slot(in_thinking: bool, ignore_eos: bool) -> StdActiveSlot {
        let (tx, _rx) = mpsc::unbounded_channel();
        StdActiveSlot {
            seq: 0,
            job: GenJob {
                req_uid: 1,
                endpoint: "chat",
                prompt_ids: vec![1, 2, 3],
                images: Vec::new(),
                max_tokens: 256,
                enable_thinking: in_thinking,
                json_grammar: false,
                ignore_eos,
                cache_salt: 0,
                echo_logprobs: false,
                sampling: SamplingParams::greedy(),
                tx,
            },
            cur_tok: 10,
            emitted: 0,
            prompt_n: 3,
            cached_n: 0,
            pp_ms: 1.0,
            greedy: true,
            ubtree_synced: false,
            mtp_synced: false,
            suffix: None,
            hybrid: None,
            grammar: None,
            recent: Vec::new(),
            started_at: Instant::now(),
            spec_acc_ema: 0.0,
            spec_ema_m: 1.4,
            spec_ema_t: 2.0,
            spec_rounds: 0,
            spec_wide: false,
            spec_narrow: false,
            in_thinking,
            think_toks: 0,
            first_emitted: false,
            loop_detector: rad_http::LoopDetector::new(),
            loop_checked_len: 0,
        }
    }

    #[test]
    fn slot_loop_detector_closes_thinking_once_then_stops_content() {
        let open_id = Some(248068i32);
        let close_id = Some(248069i32);
        let mut slot = make_test_slot(true, false);
        let phrase: Vec<i32> = (1000..1019).collect();
        for _ in 0..3 {
            for &t in &phrase {
                slot.record_token(t, open_id, close_id);
            }
        }
        assert_eq!(slot.check_loop(true), rad_http::LoopAction::CloseThinking);
        slot.record_token(248069, open_id, close_id);
        slot.loop_checked_len = slot.recent.len();
        assert!(!slot.in_thinking);

        for t in 2000..2020 {
            slot.record_token(t, open_id, close_id);
        }
        assert_eq!(slot.check_loop(true), rad_http::LoopAction::Continue);

        for _ in 0..3 {
            for &t in &phrase {
                slot.record_token(t, open_id, close_id);
            }
        }
        slot.record_token(9999, open_id, close_id);
        assert_eq!(slot.check_loop(true), rad_http::LoopAction::Stop);
    }

    #[test]
    fn slot_loop_detector_respects_ignore_eos() {
        let mut slot = make_test_slot(false, true);
        for _ in 0..40 {
            slot.record_token(777, None, None);
        }
        assert_eq!(slot.check_loop(false), rad_http::LoopAction::Continue);
    }

    #[test]
    fn qwen4_multiturn_tool_prompt_and_prefix_checkpoints() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "exec",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": { "cmd": { "type": "string" } },
                    "required": ["cmd"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: serde_json::json!("You are Cybara."),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Check directory"),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::json!(""),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "exec", "arguments": "{\"cmd\":\"ls -la\"}" }
                })]),
                tool_call_id: None,
                name: None,
                reasoning_content: Some("Let me inspect the directory.".to_string()),
            },
            ChatMessage {
                role: "tool".to_string(),
                content: serde_json::json!("Cargo.toml\nsrc/"),
                tool_calls: None,
                tool_call_id: Some("call_1".to_string()),
                name: Some("exec".to_string()),
                reasoning_content: None,
            },
            ChatMessage {
                role: "user".to_string(),
                content: serde_json::json!("Summarize files."),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
        ];
        let (prompt, imgs, allowed) = format_prompt_for_arch_with_tools_effort(
            ArchKind::Qwen4Moe,
            &msgs,
            Some(&tools),
            true,
            Some("high"),
        );
        assert!(imgs.is_empty());
        assert_eq!(allowed, vec!["exec".to_string()]);
        assert!(prompt.contains("<|im_start|>tool\nCargo.toml\nsrc/\n<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));

        let mut ids = vec![100i32; 150];
        ids[0] = 248045;
        ids[1] = 8948;
        ids.push(248046);
        ids.push(198);
        ids.push(248045);
        ids.push(872);
        ids.extend(vec![101i32; 136]);
        ids.push(248046);
        ids.extend(vec![102i32; 20]);
        assert_eq!(find_system_checkpoint(&ids, &[248046]), Some(151));
        assert_eq!(find_turn_checkpoint(&ids, &[248046]), Some(291));
    }

    #[test]
    fn chunked_prefill_active_cap_prevents_decode_stall() {
        assert_eq!(compute_active_prefill_chunk(0, 9216, 0, 16384, false), 9216);
        assert_eq!(compute_active_prefill_chunk(0, 8192, 1, 32768, false), 512);
        assert_eq!(compute_active_prefill_chunk(0, 8192, 7, 32768, false), 256);
        assert_eq!(compute_active_prefill_chunk(0, 8192, 2, 32768, true), 1024);
        assert_eq!(compute_active_prefill_chunk(0, 8192, 7, 32768, true), 512);
        assert_eq!(compute_active_prefill_chunk(384, 8192, 7, 32768, false), 384);
        assert_eq!(compute_active_prefill_chunk(640, 8192, 7, 32768, true), 640);
    }

    #[test]
    fn cybara_multi_turn_tool_calling_and_loop_termination_regression() {
        let tools = vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "exec",
                    "description": "Execute a shell command",
                    "parameters": {
                        "type": "object",
                        "properties": { "cmd": { "type": "string" } },
                        "required": ["cmd"]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } },
                        "required": ["path"]
                    }
                }
            }),
        ];
        let allowed = vec!["exec".to_string(), "read_file".to_string()];

        let qwen_out = "<think>Check workspace</think><tool_call>\n<function=exec>\n<parameter=cmd>git status</parameter>\n</function>\n</tool_call>";
        let qwen_parsed = crate::grammar::parse_tool_calls(qwen_out, &allowed);
        let qwen_single = crate::grammar::parse_single_tool_call(
            r#"{"name":"exec","arguments":{"cmd":"git status"}}"#,
            "",
            &allowed,
            "cybara_0".to_string(),
        )
        .expect("parse json tool call");
        assert_eq!(qwen_single.name, "exec");
        assert!(qwen_single.arguments.contains("git status"));
        let _ = qwen_parsed;

        let distinct_msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!("Inspect repo"),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::json!(""),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "exec", "arguments": "{\"cmd\":\"ls\"}" }
                })]),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("Cargo.toml"),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                name: Some("exec".into()),
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::json!(""),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_2",
                    "type": "function",
                    "function": { "name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}" }
                })]),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("[workspace]"),
                tool_calls: None,
                tool_call_id: Some("call_2".into()),
                name: Some("read_file".into()),
                reasoning_content: None,
            },
        ];
        let (rep_distinct, blocked_distinct) = crate::prompt::detect_repeated_tool_loop(&distinct_msgs);
        assert_eq!(rep_distinct, 0);
        assert!(blocked_distinct.is_empty());

        let looping_msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!("Find bug"),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::json!(""),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "c1",
                    "type": "function",
                    "function": { "name": "exec", "arguments": "{\"cmd\":\"rg foo\",\"path\":\"src\"}" }
                })]),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("src/lib.rs:10"),
                tool_calls: None,
                tool_call_id: Some("c1".into()),
                name: Some("exec".into()),
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::json!(""),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "c2",
                    "type": "function",
                    "function": { "name": "exec", "arguments": "{\"path\":\"src\",\"cmd\":\"rg foo\"}" }
                })]),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("src/lib.rs:10"),
                tool_calls: None,
                tool_call_id: Some("c2".into()),
                name: Some("exec".into()),
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::json!(""),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "c3",
                    "type": "function",
                    "function": { "name": "exec", "arguments": "{\"cmd\":\"rg foo\",\"path\":\"src\"}" }
                })]),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("src/lib.rs:10"),
                tool_calls: None,
                tool_call_id: Some("c3".into()),
                name: Some("exec".into()),
                reasoning_content: None,
            },
        ];
        let (rep_cnt, blocked) = crate::prompt::detect_repeated_tool_loop(&looping_msgs);
        assert!(rep_cnt >= 2, "expected loop detector to catch 3x identical calls, got {rep_cnt}");
        assert_eq!(blocked.len(), 1);

        let (mut q4_prompt, _, q4_allowed) = format_prompt_for_arch_with_tools_effort(
            ArchKind::Qwen4Moe,
            &looping_msgs,
            Some(&tools),
            false,
            None,
        );
        assert_eq!(q4_allowed, allowed);
        let mut samp = SamplingParams::greedy();
        crate::prompt::apply_tool_loop_guard(&mut q4_prompt, &mut samp, rep_cnt);
        assert!(q4_prompt.contains("STOP: You have repeated the same tool calls"));
        assert!(samp.temperature >= 0.7);
        assert!(samp.repetition_penalty >= 1.08);

        let (muse_prompt, _, muse_allowed) = format_prompt_for_arch_with_tools_effort(
            ArchKind::MuseGlimmer,
            &distinct_msgs,
            Some(&tools),
            true,
            Some("high"),
        );
        assert_eq!(muse_allowed, allowed);
        assert!(muse_prompt.contains("exec"));
        assert!(muse_prompt.contains("read_file"));
    }

    #[test]
    fn vision_multimodal_image_url_and_cybara_vision_tool_regression() {
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let data_url = format!("data:image/png;base64,{png_b64}");
        let raw_png = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, png_b64)
            .expect("decode valid base64 png");
        assert_eq!(&raw_png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "inspect_ui",
                "description": "Inspect UI coordinates from screenshot",
                "parameters": {
                    "type": "object",
                    "properties": { "element": { "type": "string" } },
                    "required": ["element"]
                }
            }
        })];

        let vision_tool_msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: serde_json::json!("You are Cybara, a multimodal coding assistant."),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!([
                    { "type": "text", "text": "Inspect this screenshot and check the red pixel." },
                    { "type": "image_url", "image_url": { "url": data_url } }
                ]),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::json!(""),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "vcall_1",
                    "type": "function",
                    "function": { "name": "inspect_ui", "arguments": "{\"element\":\"red_pixel\"}" }
                })]),
                tool_call_id: None,
                name: None,
                reasoning_content: Some("Checking screenshot element.".into()),
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("{\"rgb\":[255,0,0],\"x\":0,\"y\":0}"),
                tool_calls: None,
                tool_call_id: Some("vcall_1".into()),
                name: Some("inspect_ui".into()),
                reasoning_content: None,
            },
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!([
                    { "type": "text", "text": "Compare with this Anthropic-encoded screenshot." },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": png_b64
                        }
                    }
                ]),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
        ];

        for arch in [ArchKind::Qwen4, ArchKind::Qwen4Moe] {
            let (prompt, imgs, allowed) = format_prompt_for_arch_with_tools_effort(
                arch,
                &vision_tool_msgs,
                Some(&tools),
                true,
                Some("high"),
            );
            assert_eq!(allowed, vec!["inspect_ui".to_string()]);
            assert_eq!(imgs.len(), 2, "expected 2 extracted PNG data URLs for {:?}", arch);
            assert_eq!(imgs[0], data_url);
            assert_eq!(imgs[1], data_url);
            assert_eq!(
                prompt.matches("<|vision_start|><|image_pad|><|vision_end|>").count(),
                2,
                "expected 2 Qwen4 vision markers for {:?}",
                arch
            );
            assert!(prompt.contains("<|im_start|>tool\n{\"rgb\":[255,0,0],\"x\":0,\"y\":0}\n<|im_end|>\n"));
            assert!(prompt.contains("inspect_ui"));
        }

        let (mg_prompt, mg_imgs, mg_allowed) = format_prompt_for_arch_with_tools_effort(
            ArchKind::MuseGlimmer,
            &vision_tool_msgs,
            Some(&tools),
            true,
            Some("high"),
        );
        assert_eq!(mg_allowed, vec!["inspect_ui".to_string()]);
        assert_eq!(mg_imgs.len(), 2, "expected 2 extracted PNG data URLs for MuseGlimmer");
        assert_eq!(mg_imgs[0], data_url);
        assert_eq!(mg_imgs[1], data_url);
        assert_eq!(mg_prompt.matches("<|patch|>").count(), 2);
        assert!(mg_prompt.contains("inspect_ui"));

        let (ink_prompt, ink_imgs, ink_allowed) = format_prompt_for_arch_with_tools_effort(
            ArchKind::Inkling2,
            &vision_tool_msgs,
            Some(&tools),
            false,
            None,
        );
        assert_eq!(ink_allowed, vec!["inspect_ui".to_string()]);
        assert_eq!(ink_imgs.len(), 2);
        assert_eq!(ink_prompt.matches("<|content_image|>").count(), 2);
    }

    #[test]
    fn multimodal_prompt_formats_qwen4_and_muse_glimmer() {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: serde_json::json!([
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAA" } },
                { "type": "input_image", "url": "data:image/jpeg;base64,BBB" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "CCC" } },
                { "type": "text", "text": "Read the text." }
            ]),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }];

        let (q_prompt, q_imgs, _) = format_prompt_for_arch_with_tools_effort(
            ArchKind::Qwen4Moe,
            &msgs,
            None,
            false,
            None,
        );
        assert_eq!(q_imgs.len(), 3);
        assert_eq!(q_imgs[0], "data:image/png;base64,AAA");
        assert_eq!(q_imgs[1], "data:image/jpeg;base64,BBB");
        assert_eq!(q_imgs[2], "data:image/png;base64,CCC");
        assert_eq!(q_prompt.matches("<|vision_start|><|image_pad|><|vision_end|>").count(), 3);
        assert!(q_prompt.contains("Read the text."));

        let (m_prompt, m_imgs, _) = format_prompt_for_arch_with_tools_effort(
            ArchKind::MuseGlimmer,
            &msgs,
            None,
            false,
            None,
        );
        assert_eq!(m_imgs.len(), 3);
        assert_eq!(m_imgs[0], "data:image/png;base64,AAA");
        assert_eq!(m_imgs[1], "data:image/jpeg;base64,BBB");
        assert_eq!(m_imgs[2], "data:image/png;base64,CCC");
        assert_eq!(m_prompt.matches("<|patch|>").count(), 3);
        assert!(m_prompt.contains("Read the text."));
    }
}
