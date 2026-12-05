use rad_core::{
    AdaptiveSuffixStats, ArchKind, MtpPrefixSnap, QwenMtpDrafter, StandardLlm, StdPrefixSnap,
    SuffixCorpus, SuffixIndex, UBTreeDrafter, UbtPrefixSnap,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use crate::grammar::{sample_from_logits, JsonGrammarState, VocabGrammarTable};
use crate::metrics::Metrics;
use crate::types::{ChatMessage, GenEvent, GenJob};
use crate::ui_state::UiTelemetry;

pub(crate) fn format_prompt_for_arch(
    arch: ArchKind,
    messages: &[ChatMessage],
    thinking: bool,
) -> String {
    format_prompt_for_arch_with_tools(arch, messages, None, thinking).0
}

fn render_qwen4_tool_calls(tool_calls: &[serde_json::Value]) -> String {
    let mut s = String::new();
    for tc in tool_calls {
        let fn_obj = tc.get("function").unwrap_or(tc);
        let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let args_val = fn_obj
            .get("arguments")
            .or_else(|| fn_obj.get("args"))
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let args_obj = match args_val {
            serde_json::Value::String(ref st) => serde_json::from_str::<serde_json::Value>(st).unwrap_or(serde_json::Value::Null),
            other => other,
        };
        s.push_str("<tool_call>\n<function=");
        s.push_str(name);
        s.push_str(">\n");
        if let Some(map) = args_obj.as_object() {
            for (k, v) in map {
                s.push_str("<parameter=");
                s.push_str(k);
                s.push_str(">\n");
                match v {
                    serde_json::Value::String(vs) => s.push_str(vs),
                    other => s.push_str(&serde_json::to_string(other).unwrap_or_default()),
                }
                s.push_str("\n</parameter>\n");
            }
        }
        s.push_str("</function>\n</tool_call>");
    }
    s
}

fn render_qwen3_tool_calls(tool_calls: &[serde_json::Value]) -> String {
    let mut s = String::new();
    for tc in tool_calls {
        let fn_obj = tc.get("function").unwrap_or(tc);
        let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let args_val = fn_obj
            .get("arguments")
            .or_else(|| fn_obj.get("args"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let args_obj = match args_val {
            serde_json::Value::String(ref st) => serde_json::from_str::<serde_json::Value>(st).unwrap_or_else(|_| serde_json::json!({})),
            other => other,
        };
        s.push_str("<tool_call>\n");
        s.push_str(&serde_json::json!({"name": name, "arguments": args_obj}).to_string());
        s.push_str("\n</tool_call>\n");
    }
    s
}

fn render_tool_defs_block(tools: &[serde_json::Value], qwen4_xml: bool) -> (String, Vec<String>) {
    let mut names = Vec::new();
    let mut s = String::from("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for t in tools {
        let fn_obj = t.get("function").unwrap_or(t);
        if let Some(n) = fn_obj.get("name").and_then(|v| v.as_str()) {
            names.push(n.to_string());
        }
        if t.get("type").and_then(|v| v.as_str()) == Some("function") && t.get("function").is_some() {
            s.push_str(&t.to_string());
        } else if let Some(f) = t.get("function") {
            s.push_str(&serde_json::json!({"type": "function", "function": f}).to_string());
        } else {
            s.push_str(&serde_json::json!({"type": "function", "function": t}).to_string());
        }
        s.push('\n');
    }
    if qwen4_xml {
        s.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    } else {
        s.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    }
    (s, names)
}

pub(crate) fn format_prompt_for_arch_with_tools(
    arch: ArchKind,
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    thinking: bool,
) -> (String, Vec<String>, Vec<String>) {
    let mut images = Vec::new();
    match arch {
        ArchKind::Inkling2 => crate::prompt::format_prompt_with_tools(messages, tools, thinking),
        ArchKind::Qwen4 | ArchKind::Qwen4Moe => {
            let mut allowed = Vec::new();
            let mut out = String::new();
            let effort = if thinking { "medium" } else { "off" };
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
                let text = crate::prompt::msg_text_and_images(&m.content, &mut images);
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
            if !thinking {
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
            let mut injected = false;
            if let Some(first) = messages.first() {
                if first.role == "system" || first.role == "developer" {
                    let text = crate::prompt::msg_text_and_images(&first.content, &mut images);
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
                let text = crate::prompt::msg_text_and_images(&m.content, &mut images);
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
    }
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
    grammar: Option<JsonGrammarState>,
    recent: Vec<i32>,
    started_at: Instant,
}

struct PrefixEntry {
    target: StdPrefixSnap,
    mtp: Option<MtpPrefixSnap>,
    ubt: Option<UbtPrefixSnap>,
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
) -> Option<&'a PrefixEntry> {
    let n = prompt_ids.len();
    let mut best: Option<&PrefixEntry> = None;
    for cand in last_snap.iter().chain(sys_snaps.iter()) {
        let len = cand.target.tokens.len();
        if len >= 64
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

fn push_sys_snap(sys_snaps: &mut Vec<PrefixEntry>, entry: PrefixEntry) {
    if let Some(pos) = sys_snaps.iter().position(|e| e.target.tokens == entry.target.tokens) {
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
    pub(crate) mtp_path: Option<String>,
    pub(crate) lora_path: Option<String>,
    pub(crate) loop_opts: Option<rad_core::LoopAdapterOpts>,
    pub(crate) dev_id: i32,
}

struct LoadedStdEngine {
    engine: StandardLlm,
    ubtree: Option<UBTreeDrafter>,
    mtp: Option<QwenMtpDrafter>,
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
    let ubtree = if spec.use_spec {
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
    let mtp = if spec.use_spec && ubtree.is_none() {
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
    let force_suffix = std::env::var("RAD_SUFFIX_SPEC").map(|v| v == "1").unwrap_or(false);
    let suffix_enabled = ubtree.is_none()
        && mtp.is_none()
        && engine.supports_suffix_spec()
        && (spec.use_spec || force_suffix)
        && std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true);
    let max_seqs = engine.enable_multi(want_seqs).unwrap_or(1);
    Ok(LoadedStdEngine { engine, ubtree, mtp, max_seqs, suffix_enabled })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_standard_worker(
    mut engine: StandardLlm,
    ubtree: Option<UBTreeDrafter>,
    ubtree_nodes: usize,
    mtp: Option<QwenMtpDrafter>,
    mtp_depth: usize,
    reload_spec: StdReloadSpec,
    vocab_grammar: Arc<VocabGrammarTable>,
    metrics: Arc<Metrics>,
    ui: Arc<UiTelemetry>,
    model_name: String,
    mut rx: mpsc::UnboundedReceiver<GenJob>,
) {
    let want_seqs = std::env::var("RAD_STD_MAX_SEQS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 16);
    let force_suffix = std::env::var("RAD_SUFFIX_SPEC").map(|v| v == "1").unwrap_or(false);
    let suffix_enabled = ubtree.is_none()
        && mtp.is_none()
        && engine.supports_suffix_spec()
        && (reload_spec.use_spec || force_suffix)
        && std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true);
    let max_seqs = engine.enable_multi(want_seqs).unwrap_or(1);
    let mut loaded: Option<LoadedStdEngine> = Some(LoadedStdEngine {
        engine,
        ubtree,
        mtp,
        max_seqs,
        suffix_enabled,
    });
    let mut free_seqs: Vec<usize> = (0..max_seqs).rev().collect();
    let mut active: Vec<StdActiveSlot> = Vec::new();
    let mut pending: Vec<GenJob> = Vec::new();
    let mut sys_snaps: Vec<PrefixEntry> = Vec::new();
    let mut last_snap: Option<PrefixEntry> = None;
    let mut suffix_corpus: Option<SuffixCorpus> = SuffixCorpus::from_env();
    let mut suffix_stats = AdaptiveSuffixStats::new();
    let mut last_active = Instant::now();

    loop {
        if ui.take_clear_cache() {
            sys_snaps.clear();
            last_snap = None;
            if let Some(ref mut c) = suffix_corpus {
                c.reset();
            }
            suffix_stats.reset();
            ui.set_prefix_cache_stats(0, 0);
        }
        metrics.requests_active.store(active.len() as i64, Ordering::Relaxed);
        metrics.requests_queued.store(pending.len() as i64, Ordering::Relaxed);
        if active.is_empty() && pending.is_empty() {
            metrics.requests_prefilling.store(0, Ordering::Relaxed);
            loop {
                match rx.try_recv() {
                    Ok(job) => {
                        pending.push(job);
                        break;
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return,
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {}
                }
                if ui.take_clear_cache() {
                    sys_snaps.clear();
                    last_snap = None;
                    ui.set_prefix_cache_stats(0, 0);
                }
                let rt = ui.get_settings();
                let should_unload = ui.take_llm_unload()
                    || (loaded.is_some()
                        && rt.smart_unload_enabled
                        && last_active.elapsed().as_secs() >= rt.idle_unload_secs.max(15));
                if should_unload && loaded.take().is_some() {
                    sys_snaps.clear();
                    last_snap = None;
                    ui.set_prefix_cache_stats(0, 0);
                    ui.set_llm_resident(false);
                    ui.push_log("info", "memory", format!("{model_name} unloaded to standby"));
                }
                if ui.take_llm_load() && loaded.is_none() {
                    ui.set_llm_loading(true);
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
                            ui.push_log("error", "memory", format!("{model_name} load failed: {e}"));
                        }
                    }
                }
                let sleep_ms = if loaded.is_some() { 25 } else { 200 };
                std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
            }
        }
        while let Ok(job) = rx.try_recv() {
            pending.push(job);
        }
        metrics.requests_queued.store(pending.len() as i64, Ordering::Relaxed);

        if loaded.is_none() && !pending.is_empty() {
            ui.set_llm_loading(true);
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
        let mtp = &mut le.mtp;
        let suffix_enabled = le.suffix_enabled;

        let rt_cfg = ui.get_settings();
        let prefix_cache_enabled = rt_cfg.prefix_cache_enabled;
        let runtime_spec_enabled = rt_cfg.spec_enabled;

        while !pending.is_empty() && !free_seqs.is_empty() {
            let mut job = pending.remove(0);
            let prompt_n = job.prompt_ids.len();
            if rt_cfg.smart_unload_enabled && prompt_n >= 65536 && ui.is_image_resident() {
                ui.request_image_unload();
            }
            if prompt_n == 0 || prompt_n >= engine.max_ctx {
                let _ = job.tx.send(GenEvent::Error(format!(
                    "prompt length {prompt_n} out of range (max_ctx={})",
                    engine.max_ctx
                )));
                continue;
            }
            let seq = free_seqs.pop().unwrap();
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
            let mut cur_tok = if seq == 0
                && !job.json_grammar
                && active.is_empty()
                && runtime_spec_enabled
                && ubtree.as_ref().map(|dr| prompt_n + 64 < dr.max_ctx).unwrap_or(false)
            {
                let dr = ubtree.as_mut().unwrap();
                let mut start_pos = 0usize;
                if prefix_cache_enabled {
                    if let Some(hit) = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, true) {
                        if engine.restore_prefix_snapshot(&hit.target).is_ok() {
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
                let mut stop_cand = engine.cfg.eos_token_ids.clone();
                stop_cand.extend_from_slice(&[248046, 151645, 128009]);
                let cp_pos = if prefix_cache_enabled {
                    find_system_checkpoint(&job.prompt_ids, &stop_cand).filter(|&cp| cp > start_pos)
                } else {
                    None
                };
                let turn_cp_raw = if prefix_cache_enabled && prompt_n <= 262144 {
                    find_turn_checkpoint(&job.prompt_ids, &stop_cand)
                } else {
                    None
                };
                let turn_cp = turn_cp_raw.filter(|&cp| cp > start_pos && Some(cp) != cp_pos);
                match engine.prefill_from_pos_with_ubtree(dr, &job.prompt_ids, start_pos, cp_pos, turn_cp) {
                    Ok((t_arg, saved_cp, saved_turn)) => {
                        if let Some((ts, us)) = saved_cp {
                            push_sys_snap(&mut sys_snaps, PrefixEntry { target: ts, mtp: None, ubt: Some(us) });
                        }
                        if let Some((ts, us)) = saved_turn {
                            let keep_last = last_snap
                                .as_ref()
                                .map(|l| ts.tokens.len() >= 1024 || l.target.tokens.len() < 4096)
                                .unwrap_or(true);
                            if keep_last {
                                last_snap = Some(PrefixEntry { target: ts, mtp: None, ubt: Some(us) });
                            }
                        } else if prefix_cache_enabled && turn_cp_raw.is_none() && prompt_n >= 128 && prompt_n <= 262144 {
                            let keep_last = last_snap
                                .as_ref()
                                .map(|l| prompt_n >= 1024 || l.target.tokens.len() < 4096)
                                .unwrap_or(true);
                            if keep_last {
                                if let (Ok(ts), Ok(us)) = (
                                    engine.save_prefix_snapshot(&job.prompt_ids, std::ptr::null()),
                                    dr.save_prefix_snapshot(prompt_n),
                                ) {
                                    last_snap = Some(PrefixEntry { target: ts, mtp: None, ubt: Some(us) });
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
                        dr.index_prompt(&job.prompt_ids, first);
                        ubtree_synced = true;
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
            } else if seq == 0 && !job.json_grammar && active.is_empty() && runtime_spec_enabled && mtp.is_some() {
                let md = mtp.as_mut().unwrap();
                let mut start_pos = 0usize;
                let mut prev_hid: Option<Vec<u8>> = None;
                if prefix_cache_enabled {
                    if let Some(hit) = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, true, false) {
                        if engine.restore_prefix_snapshot(&hit.target).is_ok() {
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
                let mut stop_cand = engine.cfg.eos_token_ids.clone();
                stop_cand.extend_from_slice(&[248046, 151645, 128009]);
                let cp_pos = if prefix_cache_enabled {
                    find_system_checkpoint(&job.prompt_ids, &stop_cand).filter(|&cp| cp > start_pos)
                } else {
                    None
                };
                let turn_cp_raw = if prefix_cache_enabled && prompt_n <= 262144 {
                    find_turn_checkpoint(&job.prompt_ids, &stop_cand)
                } else {
                    None
                };
                let turn_cp = turn_cp_raw.filter(|&cp| cp > start_pos && Some(cp) != cp_pos);
                match engine.prefill_from_pos_with_mtp(Some(md), &job.prompt_ids, start_pos, prev_hid.as_deref(), cp_pos, turn_cp) {
                    Ok((t_arg, d_last_hid, saved_cp, saved_turn)) => {
                        if let Some((ts, ms)) = saved_cp {
                            push_sys_snap(&mut sys_snaps, PrefixEntry { target: ts, mtp: ms, ubt: None });
                        }
                        if let Some((ts, ms)) = saved_turn {
                            let keep_last = last_snap
                                .as_ref()
                                .map(|l| ts.tokens.len() >= 1024 || l.target.tokens.len() < 4096)
                                .unwrap_or(true);
                            if keep_last {
                                last_snap = Some(PrefixEntry { target: ts, mtp: ms, ubt: None });
                            }
                        } else if prefix_cache_enabled && turn_cp_raw.is_none() && prompt_n >= 128 && prompt_n <= 262144 {
                            let keep_last = last_snap
                                .as_ref()
                                .map(|l| prompt_n >= 1024 || l.target.tokens.len() < 4096)
                                .unwrap_or(true);
                            if keep_last {
                                if let (Ok(ts), Ok(ms)) = (
                                    engine.save_prefix_snapshot(&job.prompt_ids, d_last_hid.ptr as *const f32),
                                    md.save_prefix_snapshot(prompt_n.saturating_sub(1)),
                                ) {
                                    last_snap = Some(PrefixEntry { target: ts, mtp: Some(ms), ubt: None });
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
                        engine.reset_seq(seq);
                        free_seqs.push(seq);
                        continue;
                    }
                }
            } else if seq == 0 && active.is_empty() && prefix_cache_enabled {
                let mut start_pos = 0usize;
                if let Some(hit) = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, false) {
                    if engine.restore_prefix_snapshot(&hit.target).is_ok() {
                        start_pos = hit.target.tokens.len();
                        cached_n = start_pos;
                        metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                        metrics.prefix_cache_tokens_saved_total.fetch_add(start_pos as u64, Ordering::Relaxed);
                    }
                }
                let mut stop_cand = engine.cfg.eos_token_ids.clone();
                stop_cand.extend_from_slice(&[248046, 151645, 128009]);
                let cp_pos = find_system_checkpoint(&job.prompt_ids, &stop_cand).filter(|&cp| cp > start_pos);
                let turn_cp_raw = if prompt_n <= 131072 {
                    find_turn_checkpoint(&job.prompt_ids, &stop_cand)
                } else {
                    None
                };
                let turn_cp = turn_cp_raw.filter(|&cp| cp > start_pos && Some(cp) != cp_pos);
                match engine.prefill_from_pos_with_mtp(None, &job.prompt_ids, start_pos, None, cp_pos, turn_cp) {
                    Ok((t, d_last_hid, saved_cp, saved_turn)) => {
                        if let Some((ts, ms)) = saved_cp {
                            push_sys_snap(&mut sys_snaps, PrefixEntry { target: ts, mtp: ms, ubt: None });
                        }
                        if let Some((ts, _)) = saved_turn {
                            last_snap = Some(PrefixEntry { target: ts, mtp: None, ubt: None });
                        } else if turn_cp_raw.is_none() && prompt_n >= 128 && prompt_n <= 131072 {
                            if let Ok(ts) = engine.save_prefix_snapshot(&job.prompt_ids, d_last_hid.ptr as *const f32) {
                                last_snap = Some(PrefixEntry { target: ts, mtp: None, ubt: None });
                            }
                        }
                        t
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
            } else {
                let mut res_opt: Option<anyhow::Result<i32>> = None;
                if prefix_cache_enabled {
                    if let Some(hit) = pick_prefix_entry(&sys_snaps, &last_snap, &job.prompt_ids, false, false) {
                        let c_len = hit.target.tokens.len();
                        let r = engine.prefill_seq_with_prefix(seq, &job.prompt_ids, &hit.target);
                        if r.is_ok() {
                            cached_n = c_len;
                            metrics.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                            metrics.prefix_cache_tokens_saved_total.fetch_add(c_len as u64, Ordering::Relaxed);
                        }
                        res_opt = Some(r);
                    }
                }
                match res_opt.unwrap_or_else(|| engine.prefill_seq(seq, &job.prompt_ids)) {
                    Ok(t) => t,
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
            };
            if !greedy && !mtp_synced && !ubtree_synced {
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
            let pp_s = tp.elapsed().as_secs_f64();
            let pp_ms = pp_s * 1000.0;
            let _ = job.tx.send(GenEvent::Prefill { prompt_n, cached_n, pp_ms });
            metrics.requests_prefilling.store(0, Ordering::Relaxed);
            metrics.prompt_tokens_total.fetch_add(prompt_n as u64, Ordering::Relaxed);
            metrics.prefill_us_total.fetch_add((pp_s * 1e6) as u64, Ordering::Relaxed);
            metrics.observe_ttft(pp_s);
            let pc_entries = sys_snaps.len() + usize::from(last_snap.is_some());
            let pc_toks: usize = sys_snaps.iter().map(|e| e.target.tokens.len()).sum::<usize>()
                + last_snap.as_ref().map(|e| e.target.tokens.len()).unwrap_or(0);
            ui.set_prefix_cache_stats(pc_entries, pc_toks);
            let slot_spec = if ubtree_synced {
                "dflash"
            } else if mtp_synced {
                "mtp"
            } else if suffix_enabled {
                "suffix"
            } else {
                "none"
            };
            ui.on_slot_prefill_done(seq, prompt_n, cached_n, pp_ms, slot_spec);
            let suffix = if suffix_enabled && runtime_spec_enabled && grammar.is_none() {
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
                prompt_n,
                cached_n,
                pp_ms,
                greedy,
                ubtree_synced,
                mtp_synced,
                suffix,
                grammar,
                recent: Vec::new(),
                started_at: Instant::now(),
            });
            metrics.requests_active.store(active.len() as i64, Ordering::Relaxed);
        }

        if active.is_empty() {
            metrics.requests_active.store(0, Ordering::Relaxed);
            continue;
        }

        let mut keep: Vec<StdActiveSlot> = Vec::with_capacity(active.len());
        for mut slot in active.drain(..) {
            if engine.is_eos(slot.cur_tok) {
                if let Some(ref mut c) = suffix_corpus {
                    if slot.recent.len() >= 4 {
                        c.ingest_document(&slot.job.prompt_ids, &slot.recent);
                    }
                }
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "stop");
                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "stop", pred_n: slot.emitted, dec_ms });
                engine.reset_seq(slot.seq);
                free_seqs.push(slot.seq);
                continue;
            }
            if slot.job.tx.send(GenEvent::Token(slot.cur_tok as u32)).is_err() {
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                engine.reset_seq(slot.seq);
                free_seqs.push(slot.seq);
                continue;
            }
            slot.recent.push(slot.cur_tok);
            slot.emitted += 1;
            metrics.generated_tokens_total.fetch_add(1, Ordering::Relaxed);
            if slot.emitted % 2 == 0 || slot.emitted == 1 {
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                ui.on_slot_decode_progress(slot.seq, slot.emitted, engine.seq_pos(slot.seq), dec_ms, 0, 0);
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
                engine.reset_seq(slot.seq);
                free_seqs.push(slot.seq);
                continue;
            }
            if slot.emitted >= slot.job.max_tokens || engine.seq_pos(slot.seq) >= engine.max_ctx - 1 {
                if let Some(ref mut c) = suffix_corpus {
                    if slot.recent.len() >= 4 {
                        c.ingest_document(&slot.job.prompt_ids, &slot.recent);
                    }
                }
                let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "length");
                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "length", pred_n: slot.emitted, dec_ms });
                engine.reset_seq(slot.seq);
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

        if active.len() == 1 && active[0].seq == 0 && active[0].ubtree_synced && ubtree.is_some() && pending.is_empty() {
            let dr = ubtree.as_mut().unwrap();
            let slot = &mut active[0];
            let n_nodes = if ubtree_nodes >= 2 { ubtree_nodes } else { dr.default_tree_nodes };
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
                let step_res = (|| -> anyhow::Result<(Vec<i32>, Vec<i32>, i32)> {
                    let mut used_suffix = false;
                    let prop = if let Some(sp) = dr.propose_suffix_adaptive(
                        slot.cur_tok,
                        suffix_corpus.as_ref(),
                        &suffix_stats,
                        eff_nodes.max(17) - 1,
                    ) {
                        used_suffix = true;
                        sp
                    } else {
                        dr.draft_tree(slot.cur_tok, &mut engine, eff_nodes)?
                    };
                    let pos0 = engine.pos;
                    let preds = engine.verify_ubtree_sampled(
                        &prop.tokens,
                        &prop.parents,
                        &prop.depths,
                        &prop.anc,
                        &dr.target_layer_ids,
                        sample_cfg,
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
                    if used_suffix {
                        dr.observe_suffix_verdict(&mut suffix_stats, extra.len());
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
                        let round_acc = (extra.len() + 1) as u64;
                        metrics.spec_rounds_total.fetch_add(1, Ordering::Relaxed);
                        metrics.spec_accepted_tokens_total.fetch_add(round_acc, Ordering::Relaxed);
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
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        if cancelled {
                            metrics.decode_us_total.fetch_add((dec_ms * 1000.0) as u64, Ordering::Relaxed);
                            ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "cancelled");
                            let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "cancelled", pred_n: slot.emitted, dec_ms });
                            engine.reset_seq(slot.seq);
                            free_seqs.push(slot.seq);
                            active.clear();
                        } else {
                            ui.on_slot_decode_progress(slot.seq, slot.emitted, engine.seq_pos(slot.seq), dec_ms, 1, round_acc);
                            slot.cur_tok = last_pred;
                        }
                    }
                    Err(e) => {
                        let _ = slot.job.tx.send(GenEvent::Error(format!("ubtree decode error: {e}")));
                        let dec_ms = slot.started_at.elapsed().as_secs_f64() * 1000.0;
                        ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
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
                    if used_suffix {
                        md.observe_suffix_verdict(&mut suffix_stats, extra.len());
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
                            slot.recent.push(tok);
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
                                ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
                                let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                                engine.reset_seq(slot.seq);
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
                                slot.recent.push(tok);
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
                    ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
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
                        ui.on_slot_finish(slot.seq, slot.job.req_uid, slot.job.endpoint, &model_name, slot.prompt_n, slot.cached_n, slot.emitted, slot.pp_ms, dec_ms, "error");
                        let _ = slot.job.tx.send(GenEvent::Done { finish_reason: "error", pred_n: slot.emitted, dec_ms });
                        engine.reset_seq(slot.seq);
                        free_seqs.push(slot.seq);
                    }
                }
            }
        }
    }
}
