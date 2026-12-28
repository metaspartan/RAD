use crate::engine::SamplingParams;
use crate::vision::extract_content_and_images;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
pub use rad_http::RadMetrics;
use rad_http::{
    apply_common_layers, extract_content_str, now_unix, parse_reasoning_effort,
    ping_handler, prometheus_response, unauthorized_response, version_handler, ChatTemplateKwargs,
    SecurityManager,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);
static TC_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TokPrefixEntry {
    tok_ptr: usize,
    prefix: String,
    add_special: bool,
    ids: Vec<i32>,
}

struct TokPrefixCache {
    entries: Vec<TokPrefixEntry>,
}

impl TokPrefixCache {
    fn new() -> Self {
        Self { entries: Vec::with_capacity(8) }
    }

    fn find_prefix(&mut self, tok_ptr: usize, prompt: &str, add_special: bool) -> Option<(usize, Vec<i32>)> {
        let mut best: Option<usize> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.tok_ptr == tok_ptr
                && e.add_special == add_special
                && prompt.len() >= e.prefix.len()
                && prompt.starts_with(e.prefix.as_str())
            {
                if best.map(|b| e.prefix.len() > self.entries[b].prefix.len()).unwrap_or(true) {
                    best = Some(idx);
                }
            }
        }
        if let Some(bi) = best {
            let pre_len = self.entries[bi].prefix.len();
            let ids = self.entries[bi].ids.clone();
            if bi + 1 < self.entries.len() {
                let e = self.entries.remove(bi);
                self.entries.push(e);
            }
            Some((pre_len, ids))
        } else {
            None
        }
    }

    fn insert_prefix(&mut self, tok_ptr: usize, prefix: String, add_special: bool, ids: Vec<i32>) {
        if let Some(pos) = self.entries.iter().position(|e| {
            e.tok_ptr == tok_ptr && e.add_special == add_special && e.prefix == prefix
        }) {
            let e = self.entries.remove(pos);
            self.entries.push(e);
            return;
        }
        if self.entries.len() >= 8 {
            self.entries.remove(0);
        }
        self.entries.push(TokPrefixEntry {
            tok_ptr,
            prefix,
            add_special,
            ids,
        });
    }
}

fn server_tok_cache() -> &'static Mutex<TokPrefixCache> {
    static CACHE: OnceLock<Mutex<TokPrefixCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(TokPrefixCache::new()))
}

pub(crate) fn encode_prompt_cached(
    tok: &Arc<tokenizers::Tokenizer>,
    prompt: &str,
    add_special: bool,
) -> Result<Vec<i32>, tokenizers::Error> {
    let tok_ptr = Arc::as_ptr(tok) as usize;
    if prompt.len() >= 16384 {
        let hit = server_tok_cache()
            .lock()
            .ok()
            .and_then(|mut c| c.find_prefix(tok_ptr, prompt, add_special));
        if let Some((pre_len, mut out)) = hit {
            if pre_len < prompt.len() {
                let tail = tok.encode(&prompt[pre_len..], false)?;
                out.extend(tail.get_ids().iter().map(|&x| x as i32));
            }
            return Ok(out);
        }
        let split_at = prompt
            .rfind("<｜Assistant｜>")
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
            if let Ok(mut c) = server_tok_cache().lock() {
                c.insert_prefix(tok_ptr, prompt[..cut].to_string(), add_special, pre_ids);
            }
            return Ok(out);
        }
    }
    let enc = tok.encode(prompt, add_special)?;
    Ok(enc.get_ids().iter().map(|&x| x as i32).collect())
}

pub struct ServerState {
    pub model_name: String,
    pub model_path: String,
    pub security: Arc<SecurityManager>,
    pub fleet: Arc<rad_http::FleetManager>,
    pub updater: Arc<rad_http::UpdateManager>,
    pub hf: Arc<rad_http::HfManager>,
    pub api_port: u16,
    pub ui_port: u16,
    pub max_ctx: usize,
    pub n_layers: usize,
    pub world_size: usize,
    pub tp_addr: Option<String>,
    pub peer_host: Option<String>,
    pub started_unix: u64,
    pub vision_enabled: bool,
    pub mtp_enabled: bool,
    pub tokenizer: Arc<tokenizers::Tokenizer>,
    pub metrics: Arc<RadMetrics>,
    pub job_tx: mpsc::UnboundedSender<ServeJob>,
    pub ui_state: Arc<crate::ui::Dsv41UiState>,
}

pub struct ServeJob {
    pub prompt: String,
    pub prompt_ids: Option<Vec<i32>>,
    pub add_special_tokens: bool,
    pub images: Vec<Vec<u8>>,
    pub prediction: Option<String>,
    pub max_tokens: usize,
    pub enable_thinking: bool,
    pub thinking_budget: Option<usize>,
    pub ignore_eos: bool,
    pub cache_salt: Option<String>,
    pub want_prompt_logprobs: bool,
    pub sampling: SamplingParams,
    pub tx: mpsc::UnboundedSender<ServeEvent>,
}

pub enum ServeEvent {
    Token(String),
    PromptLogprobs { prompt_n: usize, token_logprobs: Vec<Option<f32>> },
    Done { prompt_n: usize, cached_n: usize, pred_n: usize, finish_reason: &'static str },
    Error(String),
}

#[derive(Deserialize, Default)]
pub struct StreamOptions {
    pub include_usage: Option<bool>,
}

#[derive(Deserialize)]
pub struct ChatReq {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<Value>,
    #[serde(alias = "reasoning_budget")]
    pub thinking_budget: Option<usize>,
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub prediction: Option<Value>,
    pub ignore_eos: Option<bool>,
    pub cache_salt: Option<String>,
}

#[derive(Deserialize)]
pub struct TokenizeReq {
    #[serde(alias = "text")]
    pub prompt: Option<String>,
    pub content: Option<String>,
    pub add_special_tokens: Option<bool>,
}

#[derive(Deserialize)]
pub struct CompletionReq {
    pub model: Option<String>,
    pub prompt: Value,
    pub max_tokens: Option<usize>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub echo: Option<bool>,
    pub logprobs: Option<Value>,
    pub prompt_logprobs: Option<Value>,
    pub add_special_tokens: Option<bool>,
    pub ignore_eos: Option<bool>,
    pub cache_salt: Option<String>,
}

pub(crate) async fn health(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "engine": "rad-cuda",
        "model": st.model_name,
        "world_size": st.world_size,
        "max_ctx": st.max_ctx,
        "vision_enabled": st.vision_enabled
    }))
}

async fn metrics(State(st): State<Arc<ServerState>>) -> Response {
    prometheus_response(st.metrics.render_prometheus(&st.model_name, st.max_ctx))
}

async fn models_inner(st: Arc<ServerState>, headers: HeaderMap, allow_ui: bool) -> Response {
    let authed = if allow_ui {
        st.security.check_ui_access(&headers, None) || st.security.check_api_headers(&headers)
    } else {
        st.security.check_api_headers(&headers)
    };
    if !authed {
        return unauthorized_response();
    }
    let now = now_unix();
    let mut data = vec![json!({
        "id": st.model_name,
        "object": "model",
        "created": now,
        "owned_by": "rad-cuda"
    })];
    if st.fleet.routing_enabled() {
        for (remote_id, peer_name) in st.fleet.remote_models() {
            let exists = data
                .iter()
                .any(|m| m.get("id").and_then(|v| v.as_str()).map(|s| s.eq_ignore_ascii_case(&remote_id)).unwrap_or(false));
            if !exists {
                data.push(json!({
                    "id": remote_id,
                    "object": "model",
                    "created": now,
                    "owned_by": format!("rad-fleet:{peer_name}"),
                    "routed": true
                }));
            }
        }
    }
    Json(json!({
        "object": "list",
        "data": data
    }))
    .into_response()
}

async fn model_by_id(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !st.security.check_api_headers(&headers) {
        return unauthorized_response();
    }
    Json(json!({
        "id": id,
        "object": "model",
        "created": now_unix(),
        "owned_by": "rad-cuda"
    }))
    .into_response()
}

pub(crate) async fn models(State(st): State<Arc<ServerState>>, headers: HeaderMap) -> Response {
    models_inner(st, headers, false).await
}

pub(crate) async fn models_ui(State(st): State<Arc<ServerState>>, headers: HeaderMap) -> Response {
    models_inner(st, headers, true).await
}

fn render_tools_block(ts: &[Value]) -> String {
    let mut s = String::from(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n",
    );
    for t in ts {
        let schema = t.get("function").unwrap_or(t);
        s.push_str(&schema.to_string());
        s.push('\n');
    }
    s.push_str("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    s
}

pub fn format_dsv41_prompt(
    messages: &[Value],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    reasoning_effort: u32,
) -> String {
    format_dsv41_prompt_with_images(messages, tools, enable_thinking, reasoning_effort).0
}

pub fn format_dsv41_prompt_with_images(
    messages: &[Value],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    reasoning_effort: u32,
) -> (String, Vec<Vec<u8>>) {
    let effort = reasoning_effort.clamp(1, 100);
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);
    let drop_thinking = !has_tools;
    let mut images: Vec<Vec<u8>> = Vec::new();

    struct NormMsg {
        role: String,
        parts: Vec<String>,
        reasoning_content: Option<String>,
        tool_calls: Option<Vec<Value>>,
    }

    let mut norm: Vec<NormMsg> = Vec::new();
    for m in messages {
        let role_raw = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let role = if role_raw == "developer" { "system" } else { role_raw };
        if role == "user" || role == "tool" {
            let part = if role == "tool" {
                format!("<tool_result>{}</tool_result>", extract_content_and_images(m, &mut images))
            } else {
                extract_content_and_images(m, &mut images)
            };
            if let Some(last) = norm.last_mut() {
                if last.role == "user" {
                    last.parts.push(part);
                    continue;
                }
            }
            norm.push(NormMsg {
                role: "user".to_string(),
                parts: vec![part],
                reasoning_content: None,
                tool_calls: None,
            });
        } else {
            let rc = m
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let tcs = m
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty())
                .cloned();
            norm.push(NormMsg {
                role: role.to_string(),
                parts: vec![extract_content_str(m)],
                reasoning_content: rc,
                tool_calls: tcs,
            });
        }
    }

    let mut last_user: isize = -1;
    for (idx, m) in norm.iter().enumerate() {
        if m.role == "user" || (m.role == "system" && idx > 0) {
            last_user = idx as isize;
        }
    }

    let tools_tmpl = tools.filter(|t| !t.is_empty()).map(render_tools_block);
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    let total = norm.len();

    for (idx, m) in norm.iter().enumerate() {
        if idx == 0 && (enable_thinking || m.role == "system") {
            out.push_str("<｜System｜>");
        }
        if idx == 0 && enable_thinking {
            out.push_str(&format!(
                "Reasoning Effort: {effort} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            ));
        }

        match m.role.as_str() {
            "system" => {
                if idx > 0 {
                    out.push_str("<｜System｜>");
                }
                if let Some(t) = m.parts.first() {
                    out.push_str(t);
                }
                if idx == 0 {
                    if let Some(ref tt) = tools_tmpl {
                        out.push_str("\n\n");
                        out.push_str(tt);
                    }
                }
            }
            "user" => {
                if idx == 0 {
                    if let Some(ref tt) = tools_tmpl {
                        if !enable_thinking {
                            out.push_str("<｜System｜>");
                        }
                        out.push_str(tt);
                    }
                }
                out.push_str("<｜User｜>");
                out.push_str(&m.parts.join("\n\n"));
            }
            "latest_reminder" => {
                out.push_str("<｜latest_reminder｜>");
                if let Some(t) = m.parts.first() {
                    out.push_str(t);
                }
            }
            "assistant" => {
                let has_rc = m
                    .reasoning_content
                    .as_deref()
                    .map(|s| !s.trim().is_empty())
                    .unwrap_or(false);
                if enable_thinking && has_rc && (!drop_thinking || (idx as isize) > last_user) {
                    if let Some(ref rc) = m.reasoning_content {
                        out.push_str(rc);
                    }
                    out.push_str("</think>");
                }
                if let Some(ref tcs) = m.tool_calls {
                    if let Some(t) = m.parts.first() {
                        let trimmed = t.trim();
                        if !trimmed.is_empty() {
                            out.push_str(trimmed);
                        }
                    }
                    out.push_str("\n\n<｜DSML｜ calls>\n");
                    for (ti, tc) in tcs.iter().enumerate() {
                        let fn_obj = tc.get("function").unwrap_or(tc);
                        let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        out.push_str(&format!("<｜DSML｜ invoke name=\"{name}\">\n"));
                        let args_val = match fn_obj.get("arguments") {
                            Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or(Value::String(s.clone())),
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        if let Some(obj) = args_val.as_object() {
                            let n_k = obj.len();
                            for (ki, (k, v)) in obj.iter().enumerate() {
                                let (is_str, val_str) = match v {
                                    Value::String(s) => ("true", s.clone()),
                                    other => ("false", other.to_string()),
                                };
                                out.push_str(&format!("<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{val_str}</｜DSML｜ parameter>"));
                                if ki + 1 < n_k {
                                    out.push('\n');
                                }
                            }
                        } else if let Some(s) = args_val.as_str() {
                            out.push_str(&format!("<｜DSML｜ parameter name=\"arguments\" string=\"true\">{s}</｜DSML｜ parameter>"));
                        }
                        out.push_str("\n</｜DSML｜ invoke>");
                        if ti + 1 < tcs.len() {
                            out.push('\n');
                        }
                    }
                    out.push_str("\n</｜DSML｜ calls>");
                } else if let Some(t) = m.parts.first() {
                    out.push_str(t);
                }
                out.push_str("<｜end▁of▁sentence｜>");
            }
            _ => {}
        }

        let is_last = idx + 1 == total;
        let next_is_asst = !is_last && matches!(norm[idx + 1].role.as_str(), "assistant" | "latest_reminder");
        if is_last || next_is_asst {
            if m.role == "user" || (m.role == "system" && idx > 0) {
                out.push_str("<｜Assistant｜>");
                let next_has_rc = if is_last {
                    true
                } else if norm[idx + 1].role == "assistant" {
                    norm[idx + 1]
                        .reasoning_content
                        .as_deref()
                        .map(|s| !s.trim().is_empty())
                        .unwrap_or(false)
                } else {
                    false
                };
                if enable_thinking && next_has_rc && (!drop_thinking || (idx as isize) >= last_user) {
                    out.push_str("<think>");
                } else {
                    out.push_str("</think>");
                }
            }
        }
    }

    if total == 0 {
        out.push_str("<｜Assistant｜>");
        if enable_thinking {
            out.push_str("<think>");
        } else {
            out.push_str("</think>");
        }
    }
    (out, images)
}

fn extract_xml_attr(attrs: &str, key: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let kbytes = key.as_bytes();
    let mut i = 0usize;
    while i + kbytes.len() + 2 <= bytes.len() {
        if &bytes[i..i + kbytes.len()] == kbytes {
            let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            let mut j = i + kbytes.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if prev_ok && j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let quote = bytes[j];
                    let start = j + 1;
                    if let Some(rel_end) = attrs[start..].find(quote as char) {
                        return Some(attrs[start..start + rel_end].to_string());
                    }
                }
            }
        }
        i += 1;
    }
    None
}

fn find_tag_gt(s: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    let mut quoted_gt: Option<usize> = None;
    let bytes = s.as_bytes();
    let dsml_open = "<｜DSML｜".as_bytes();
    let dsml_close = "</｜DSML｜".as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                    quoted_gt = None;
                } else if b == b'>' && quoted_gt.is_none() {
                    quoted_gt = Some(i);
                } else if b == b'\n'
                    || bytes[i..].starts_with(dsml_open)
                    || bytes[i..].starts_with(dsml_close)
                {
                    if let Some(gt) = quoted_gt {
                        return Some(gt);
                    }
                    quote = None;
                }
            }
            None => {
                if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    return Some(i);
                }
            }
        }
    }
    quoted_gt
}

fn find_dsml_tag(haystack: &str, tag_names: &[&str]) -> Option<(usize, usize, String)> {
    let prefix = "<｜DSML｜";
    let mut off = 0usize;
    while let Some(rel) = haystack[off..].find(prefix) {
        let pos = off + rel;
        let after_p = &haystack[pos + prefix.len()..];
        let trimmed = after_p.trim_start();
        let ws_len = after_p.len() - trimmed.len();
        for &tn in tag_names {
            if let Some(rem) = trimmed.strip_prefix(tn) {
                let next_ok = rem.is_empty()
                    || rem.starts_with('>')
                    || rem.starts_with('/')
                    || rem.chars().next().map(|c| c.is_whitespace()).unwrap_or(false);
                if next_ok {
                    let head_end = pos + prefix.len() + ws_len + tn.len();
                    return Some((pos, head_end, tn.to_string()));
                }
            }
        }
        off = pos + prefix.len();
    }
    None
}

fn find_dsml_close(haystack: &str, tag_names: &[&str]) -> Option<(usize, usize)> {
    let prefix = "</｜DSML｜";
    let mut off = 0usize;
    while let Some(rel) = haystack[off..].find(prefix) {
        let pos = off + rel;
        let after_p = &haystack[pos + prefix.len()..];
        let trimmed = after_p.trim_start();
        for &tn in tag_names {
            if let Some(rem) = trimmed.strip_prefix(tn) {
                if let Some(gt) = rem.find('>') {
                    let end = pos + prefix.len() + (after_p.len() - trimmed.len()) + tn.len() + gt + 1;
                    return Some((pos, end));
                }
            }
        }
        off = pos + prefix.len();
    }
    None
}

fn strip_stray_think_tags(s: &str) -> String {
    if !s.contains("</think>") && !s.contains("<think>") {
        return s.to_string();
    }
    s.replace("</think>", "").replace("<think>", "")
}

pub(crate) fn canonical_tool_sig(name: &str, raw_args: &str) -> String {
    let norm_args = match serde_json::from_str::<Value>(raw_args.trim()) {
        Ok(v) => serde_json::to_string(&v).unwrap_or_else(|_| raw_args.trim().to_string()),
        Err(_) => raw_args.trim().to_string(),
    };
    format!("{}:{}", name.trim(), norm_args)
}

fn extract_tc_sig(tc: &Value) -> String {
    let fn_obj = tc.get("function").unwrap_or(tc);
    let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let args = fn_obj
        .get("arguments")
        .or_else(|| fn_obj.get("args"))
        .map(|v| match v {
            Value::String(s) => s.clone(),
            other => serde_json::to_string(other).unwrap_or_default(),
        })
        .unwrap_or_default();
    canonical_tool_sig(name, &args)
}

pub(crate) fn detect_repeated_tool_loop(messages: &[Value]) -> (usize, Vec<String>) {
    let mut turn_pairs: Vec<Vec<(String, String)>> = Vec::new();
    let mut pending_tools: Vec<(Option<String>, String)> = Vec::new();
    for m in messages.iter().rev() {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "tool" => {
                let tid = m.get("tool_call_id").and_then(|v| v.as_str()).map(|s| s.to_string());
                let res = extract_content_str(m).trim().to_string();
                pending_tools.push((tid, res));
            }
            "assistant" => {
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()).filter(|a| !a.is_empty()) {
                    let mut turn_tools = std::mem::take(&mut pending_tools);
                    turn_tools.reverse();
                    let mut pairs: Vec<(String, String)> = Vec::new();
                    for (idx, tc) in tcs.iter().enumerate() {
                        let sig = extract_tc_sig(tc);
                        let tc_id = tc.get("id").and_then(|v| v.as_str());
                        let res = tc_id
                            .and_then(|id| turn_tools.iter().find(|(tid, _)| tid.as_deref() == Some(id)))
                            .or_else(|| turn_tools.get(idx))
                            .map(|(_, c)| c.clone())
                            .unwrap_or_default();
                        let pair = (sig, res);
                        if !pairs.iter().any(|p| p == &pair) {
                            pairs.push(pair);
                        }
                    }
                    if !pairs.is_empty() {
                        turn_pairs.push(pairs);
                        if turn_pairs.len() >= 8 {
                            break;
                        }
                    }
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    if turn_pairs.len() < 3 {
        return (0, Vec::new());
    }
    let last_turn = &turn_pairs[0];
    let mut consecutive = 0usize;
    let mut blocked = Vec::new();
    for pair in last_turn {
        let mut c = 0usize;
        for prev in turn_pairs.iter().skip(1) {
            if prev.iter().any(|p| p == pair) {
                c += 1;
            } else {
                break;
            }
        }
        if c > consecutive {
            consecutive = c;
        }
        if c >= 2 && !blocked.iter().any(|s| s == &pair.0) {
            blocked.push(pair.0.clone());
        }
    }
    if consecutive < 2 {
        return (0, Vec::new());
    }
    blocked.sort();
    (consecutive, blocked)
}

pub(crate) fn apply_dsv41_tool_loop_guard(
    prompt: &mut String,
    sampling: &mut SamplingParams,
    repeat_count: usize,
) {
    if repeat_count == 0 {
        return;
    }
    let msg = if repeat_count == 1 {
        sampling.temperature = sampling.temperature.max(0.6);
        sampling.top_p = sampling.top_p.min(0.9);
        if sampling.top_k == 0 {
            sampling.top_k = 20;
        }
        sampling.repetition_penalty = sampling.repetition_penalty.max(1.05);
        "You already ran those exact tool calls and received their outputs above. Do NOT repeat the same failing command, path typo, or URL again. Fix the command or take one distinct next step."
    } else {
        sampling.temperature = sampling.temperature.max(0.7);
        sampling.top_p = sampling.top_p.min(0.9);
        if sampling.top_k == 0 {
            sampling.top_k = 20;
        }
        sampling.repetition_penalty = sampling.repetition_penalty.max(1.08);
        "STOP: You have repeated the exact same failing tool calls multiple turns in a row. Those repeated tool calls are now blocked. Do NOT emit them again. Either fix the command/path/URL to something genuinely different, or answer the user directly in plain text using the information already gathered."
    };
    if let Some(pos) = prompt.rfind("<｜Assistant｜>") {
        let nudge = format!("<｜System｜>{msg}");
        prompt.insert_str(pos, &nudge);
    }
}

pub(crate) fn filter_dsv41_tool_calls(tool_calls: &mut Vec<Value>, blocked_sigs: &[String]) {
    let mut seen: Vec<String> = Vec::new();
    let mut kept = Vec::with_capacity(tool_calls.len());
    for tc in tool_calls.drain(..) {
        let sig = extract_tc_sig(&tc);
        if blocked_sigs.iter().any(|b| b == &sig) || seen.iter().any(|s| s == &sig) {
            continue;
        }
        seen.push(sig);
        kept.push(tc);
    }
    *tool_calls = kept;
}

pub(crate) struct SseContentFilter {
    pending: String,
    started: bool,
    in_dsml: bool,
}

impl SseContentFilter {
    pub(crate) fn new() -> Self {
        Self {
            pending: String::new(),
            started: false,
            in_dsml: false,
        }
    }

    pub(crate) fn is_in_dsml(&self) -> bool {
        self.in_dsml
    }

    pub(crate) fn push(&mut self, s: &str) -> String {
        if self.in_dsml {
            return String::new();
        }
        self.pending.push_str(s);
        if self.pending.contains("</think>") || self.pending.contains("<think>") {
            self.pending = strip_stray_think_tags(&self.pending);
        }
        if !self.started {
            let trimmed_len = self.pending.len() - self.pending.trim_start().len();
            if trimmed_len > 0 {
                self.pending.drain(..trimmed_len);
            }
            if self.pending.is_empty() {
                return String::new();
            }
        }
        if let Some(pos) = self.pending.find("<｜DSML｜") {
            let raw_before = strip_stray_think_tags(&self.pending[..pos]);
            let safe = if self.started {
                raw_before.trim_end().to_string()
            } else {
                raw_before.trim().to_string()
            };
            self.pending.clear();
            self.in_dsml = true;
            if !safe.is_empty() {
                self.started = true;
            }
            return safe;
        }
        let markers = ["<｜DSML｜", "</think>", "<think>"];
        let mut keep = 0usize;
        for (bi, _) in self.pending.char_indices() {
            let tail = &self.pending[bi..];
            if markers.iter().any(|m| tail.len() < m.len() && m.starts_with(tail)) {
                keep = tail.len();
                break;
            }
        }
        let non_marker_len = self.pending.len() - keep;
        let ws_tail = self.pending[..non_marker_len].len()
            - self.pending[..non_marker_len].trim_end().len();
        let flush_len = non_marker_len - ws_tail;
        if flush_len > 0 {
            let safe = self.pending[..flush_len].to_string();
            self.pending.drain(..flush_len);
            self.started = true;
            return safe;
        }
        String::new()
    }

    pub(crate) fn finish(&mut self) -> String {
        if self.in_dsml || self.pending.is_empty() {
            self.pending.clear();
            return String::new();
        }
        let rem = strip_stray_think_tags(&std::mem::take(&mut self.pending));
        if self.started {
            rem
        } else {
            rem.trim_start().to_string()
        }
    }
}

pub fn split_think_and_dsml(raw: &str) -> (Option<String>, String, Vec<Value>) {
    let (reasoning, rest) = if let Some(idx) = raw.find("</think>") {
        let r = raw[..idx].trim().to_string();
        let after = raw[idx + "</think>".len()..].trim_start();
        (if r.is_empty() { None } else { Some(r) }, after)
    } else {
        (None, raw)
    };
    let outer = find_dsml_tag(rest, &["calls", "function_calls"]);
    let direct_inv = if outer.is_none() {
        find_dsml_tag(rest, &["invoke", "call"])
    } else {
        None
    };
    let mut tool_calls = Vec::new();
    let content = if outer.is_some() || direct_inv.is_some() {
        let (cut_pos, block) = if let Some((s, head_end, _)) = outer {
            let after_head = &rest[head_end..];
            let body = if let Some(gt) = after_head.find('>') {
                &after_head[gt + 1..]
            } else {
                after_head
            };
            let blk = find_dsml_close(body, &["calls", "function_calls"])
                .map(|(e, _)| &body[..e])
                .unwrap_or(body);
            (s, blk)
        } else {
            let (s, _, _) = direct_inv.unwrap();
            (s, &rest[s..])
        };
        let before = rest[..cut_pos].trim().to_string();
        let mut cursor = block;
        while let Some((_, head_end, _)) = find_dsml_tag(cursor, &["invoke", "call"]) {
            let after_head = &cursor[head_end..];
            let Some(gt) = find_tag_gt(after_head) else { break };
            let attrs = &after_head[..gt];
            let Some(fn_name) = extract_xml_attr(attrs, "name") else {
                cursor = &after_head[gt + 1..];
                continue;
            };
            let inv_body_start = &after_head[gt + 1..];
            let (inv_body, next_cur) = if let Some((ic, ie)) = find_dsml_close(inv_body_start, &["invoke", "call"]) {
                (&inv_body_start[..ic], &inv_body_start[ie..])
            } else {
                (inv_body_start, "")
            };
            let mut args_map = serde_json::Map::new();
            let mut pcur = inv_body;
            while let Some((_, phead_end, _)) = find_dsml_tag(pcur, &["parameter", "param"]) {
                let pa = &pcur[phead_end..];
                let Some(pgt) = find_tag_gt(pa) else { break };
                let pattrs = &pa[..pgt];
                let Some(pname) = extract_xml_attr(pattrs, "name") else {
                    pcur = &pa[pgt + 1..];
                    continue;
                };
                let str_attr = extract_xml_attr(pattrs, "string").map(|sv| {
                    let cut = sv
                        .find("</｜DSML｜")
                        .or_else(|| sv.find("<｜DSML｜"))
                        .unwrap_or(sv.len());
                    sv[..cut].to_string()
                });
                let is_str = str_attr.as_deref().map(|v| v != "false").unwrap_or(true);
                let self_closing = pattrs.trim_end().ends_with('/');
                let val_start = &pa[pgt + 1..];
                let (vraw, np) = if let Some(cut) = pattrs.find("</｜DSML｜") {
                    let close_m = find_dsml_close(&pa[cut..], &["parameter", "param"]);
                    let after_close = close_m.map(|(_, pe)| &pa[cut + pe..]).unwrap_or(&pa[pgt + 1..]);
                    let inline_val = pattrs[..cut]
                        .split("string=")
                        .nth(1)
                        .map(|r| r.trim_start().trim_start_matches(['"', '\'']))
                        .unwrap_or("");
                    (inline_val, after_close)
                } else if self_closing {
                    ("", val_start)
                } else {
                    let close_m = find_dsml_close(val_start, &["parameter", "param"]);
                    let next_m = find_dsml_tag(val_start, &["parameter", "param"]);
                    match (close_m, next_m) {
                        (Some((pc, _pe)), Some((np_pos, _, _))) if np_pos < pc => {
                            (&val_start[..np_pos], &val_start[np_pos..])
                        }
                        (Some((pc, pe)), _) => (&val_start[..pc], &val_start[pe..]),
                        (None, Some((np_pos, _, _))) => (&val_start[..np_pos], &val_start[np_pos..]),
                        (None, None) => (val_start, ""),
                    }
                };
                let jval = if vraw.trim().is_empty() {
                    if let Some(sv) = str_attr.filter(|v| v != "true" && v != "false") {
                        Value::String(sv)
                    } else {
                        Value::String(String::new())
                    }
                } else if is_str {
                    let trimmed = vraw.trim();
                    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
                        serde_json::from_str::<String>(trimmed)
                            .map(Value::String)
                            .unwrap_or_else(|_| Value::String(vraw.to_string()))
                    } else {
                        Value::String(vraw.to_string())
                    }
                } else {
                    serde_json::from_str::<Value>(vraw.trim()).unwrap_or_else(|_| Value::String(vraw.to_string()))
                };
                args_map.insert(pname, jval);
                pcur = np;
            }
            let tc_id = TC_COUNTER.fetch_add(1, Ordering::Relaxed);
            tool_calls.push(json!({
                "id": format!("call_rad_{tc_id}"),
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": Value::Object(args_map).to_string()
                }
            }));
            cursor = next_cur;
        }
        if tool_calls.is_empty() {
            eprintln!("[rad-dsv41] unparsed DSML block: {:?}", &block[..block.len().min(300)]);
        }
        strip_stray_think_tags(&before).trim().to_string()
    } else {
        strip_stray_think_tags(rest).trim_start().to_string()
    };
    (reasoning, content, tool_calls)
}

pub(crate) async fn chat_completions(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    chat_completions_inner(st, headers, body, false).await
}

pub(crate) async fn chat_completions_ui(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    chat_completions_inner(st, headers, body, true).await
}

async fn chat_completions_inner(
    st: Arc<ServerState>,
    headers: HeaderMap,
    body: axum::body::Bytes,
    allow_ui: bool,
) -> Response {
    let authed = if allow_ui {
        st.security.check_ui_access(&headers, None) || st.security.check_api_headers(&headers)
    } else {
        st.security.check_api_headers(&headers)
    };
    if !authed {
        return unauthorized_response();
    }
    let req: ChatReq = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("invalid request JSON: {e}")}))).into_response();
        }
    };
    let ui_cfg = st
        .ui_state
        .settings
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| crate::ui::Dsv41UiSettings::with_defaults(st.mtp_enabled));
    let model_id = req.model.unwrap_or_else(|| st.model_name.clone());
    if let Some(peer) = st.fleet.select_peer_for_model(&model_id, &[st.model_name.clone()]) {
        st.fleet.record_routed();
        st.ui_state.push_log("info", "fleet", format!("Routed /v1/chat/completions ({model_id}) -> {}", peer.name));
        return rad_http::proxy_post_json_to_peer(
            peer,
            "/v1/chat/completions".to_string(),
            body.to_vec(),
            rad_http::extract_auth_header(&headers),
        )
        .await;
    }
    let default_max_tok = if ui_cfg.override_sampling || ui_cfg.force_override_all {
        ui_cfg.default_max_tokens
    } else {
        2048
    };
    let max_tokens = if ui_cfg.force_override_all {
        ui_cfg.default_max_tokens.min(32768)
    } else {
        req.max_tokens.or(req.max_completion_tokens).unwrap_or(default_max_tok).min(32768)
    };
    let stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().and_then(|o| o.include_usage).unwrap_or(false);
    let req_think = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.enable_thinking)
        .or(req.enable_thinking);
    let enable_thinking = if ui_cfg.force_override_all {
        ui_cfg.default_thinking
    } else if ui_cfg.override_sampling {
        req_think.unwrap_or(ui_cfg.default_thinking)
    } else {
        req_think.unwrap_or(true)
    };
    let effort_opt = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.reasoning_effort.as_ref())
        .or(req.reasoning_effort.as_ref());
    let reasoning_effort = if effort_opt.is_some() {
        parse_reasoning_effort(effort_opt)
    } else {
        75
    };
    let mut messages = req.messages;
    if !ui_cfg.default_system_prompt.trim().is_empty() {
        let has_sys = messages
            .iter()
            .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"));
        if !has_sys {
            messages.insert(0, json!({"role": "system", "content": ui_cfg.default_system_prompt}));
        }
    }
    let (mut prompt, images) = format_dsv41_prompt_with_images(&messages, req.tools.as_deref(), enable_thinking, reasoning_effort);
    let (eff_temp, eff_top_p, eff_top_k, eff_rep) = if ui_cfg.force_override_all {
        (
            ui_cfg.default_temperature,
            ui_cfg.default_top_p,
            ui_cfg.default_top_k,
            ui_cfg.default_repetition_penalty,
        )
    } else if ui_cfg.override_sampling {
        (
            req.temperature.unwrap_or(ui_cfg.default_temperature),
            req.top_p.unwrap_or(ui_cfg.default_top_p),
            req.top_k.unwrap_or(ui_cfg.default_top_k),
            req.repetition_penalty.unwrap_or(ui_cfg.default_repetition_penalty),
        )
    } else {
        (
            req.temperature.unwrap_or(0.0),
            req.top_p.unwrap_or(1.0),
            req.top_k.unwrap_or(0),
            req.repetition_penalty.unwrap_or(1.0),
        )
    };
    let mut sampling = SamplingParams {
        temperature: eff_temp.clamp(0.0, 2.0),
        top_p: eff_top_p.clamp(0.01, 1.0),
        top_k: eff_top_k,
        repetition_penalty: eff_rep.clamp(0.5, 2.5),
        presence_penalty: req.presence_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
        seed: req.seed,
    };
    let (loop_repeats, blocked_sigs) = if req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false) {
        detect_repeated_tool_loop(&messages)
    } else {
        (0, Vec::new())
    };
    let explicit_greedy = req.temperature == Some(0.0);
    let guard_active = loop_repeats > 0 && (!explicit_greedy || loop_repeats >= 3);
    if guard_active {
        apply_dsv41_tool_loop_guard(&mut prompt, &mut sampling, loop_repeats);
    }
    let req_id = format!("chatcmpl-rad-{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
    let created = now_unix();

    let prediction = req.prediction.as_ref().and_then(|pv| {
        if let Some(s) = pv.as_str() {
            Some(s.to_string())
        } else if let Some(c) = pv.get("content") {
            if let Some(s) = c.as_str() {
                Some(s.to_string())
            } else if let Some(arr) = c.as_array() {
                let mut acc = String::new();
                for part in arr {
                    if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                        acc.push_str(t);
                    }
                }
                if acc.is_empty() { None } else { Some(acc) }
            } else {
                None
            }
        } else {
            None
        }
    });
    let thinking_budget = req
        .thinking_budget
        .or_else(|| req.chat_template_kwargs.as_ref().and_then(|k| k.thinking_budget));
    let ignore_eos = req.ignore_eos.unwrap_or(false);
    let cache_salt = req.cache_salt;
    let tok_for_enc = Arc::clone(&st.tokenizer);
    let prompt_for_enc = prompt.clone();
    let prompt_ids = match tokio::task::spawn_blocking(move || {
        encode_prompt_cached(&tok_for_enc, &prompt_for_enc, false)
    })
    .await
    {
        Ok(Ok(ids)) => Some(ids),
        Ok(Err(e)) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{e}")}))).into_response();
        }
        Err(e) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("tokenize failed: {e}")}))).into_response();
        }
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    st.metrics.requests_queued.fetch_add(1, Ordering::Relaxed);
    if st
        .job_tx
        .send(ServeJob {
            prompt,
            prompt_ids,
            add_special_tokens: false,
            images,
            prediction,
            max_tokens,
            enable_thinking,
            thinking_budget,
            ignore_eos,
            cache_salt,
            want_prompt_logprobs: false,
            sampling,
            tx,
        })
        .is_err()
    {
        st.metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "engine closed"}))).into_response();
    }

    if stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut sent_role = false;
            let mut in_think = enable_thinking;
            let mut raw_acc = String::new();
            let mut cfilter = SseContentFilter::new();
            let emit_content = |txt: &str, sent_role: &mut bool, sse_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, req_id: &str, created: u64, model_id: &str| -> bool {
                if txt.is_empty() {
                    return true;
                }
                let d_obj = if !*sent_role {
                    *sent_role = true;
                    json!({"role": "assistant", "content": txt})
                } else {
                    json!({"content": txt})
                };
                let chunk = json!({
                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                    "choices": [{"index": 0, "delta": d_obj, "finish_reason": null}]
                });
                sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_ok()
            };
            while let Some(ev) = rx.recv().await {
                if sse_tx.is_closed() {
                    break;
                }
                match ev {
                    ServeEvent::Token(delta) => {
                        raw_acc.push_str(&delta);
                        if cfilter.is_in_dsml() {
                            continue;
                        }
                        if in_think {
                            if let Some(pos) = delta.find("</think>") {
                                let r_part = &delta[..pos];
                                let c_part = &delta[pos + "</think>".len()..];
                                in_think = false;
                                if !r_part.is_empty() {
                                    let d_obj = if !sent_role {
                                        sent_role = true;
                                        json!({"role": "assistant", "reasoning_content": r_part})
                                    } else {
                                        json!({"reasoning_content": r_part})
                                    };
                                    let chunk = json!({
                                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                        "choices": [{"index": 0, "delta": d_obj, "finish_reason": null}]
                                    });
                                    if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() { return; }
                                }
                                if !c_part.is_empty() {
                                    let out_s = cfilter.push(c_part);
                                    if !emit_content(&out_s, &mut sent_role, &sse_tx, &req_id, created, &model_id) {
                                        return;
                                    }
                                }
                            } else {
                                let d_obj = if !sent_role {
                                    sent_role = true;
                                    json!({"role": "assistant", "reasoning_content": delta})
                                } else {
                                    json!({"reasoning_content": delta})
                                };
                                let chunk = json!({
                                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                    "choices": [{"index": 0, "delta": d_obj, "finish_reason": null}]
                                });
                                if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() { return; }
                            }
                        } else {
                            let out_s = cfilter.push(&delta);
                            if !emit_content(&out_s, &mut sent_role, &sse_tx, &req_id, created, &model_id) {
                                return;
                            }
                        }
                    }
                    ServeEvent::Done { prompt_n, cached_n, pred_n, finish_reason } => {
                        let rem = cfilter.finish();
                        if !rem.is_empty() {
                            let _ = emit_content(&rem, &mut sent_role, &sse_tx, &req_id, created, &model_id);
                        }
                        let (_, _, mut tool_calls) = split_think_and_dsml(&raw_acc);
                        if !tool_calls.is_empty() {
                            let active_blocked = if guard_active && loop_repeats >= 2 { &blocked_sigs[..] } else { &[] };
                            filter_dsv41_tool_calls(&mut tool_calls, active_blocked);
                        }
                        let mut fr = finish_reason;
                        if !tool_calls.is_empty() {
                            fr = "tool_calls";
                            let tc_deltas: Vec<Value> = tool_calls
                                .into_iter()
                                .enumerate()
                                .map(|(idx, mut tc)| {
                                    if let Some(obj) = tc.as_object_mut() {
                                        obj.insert("index".to_string(), json!(idx));
                                    }
                                    tc
                                })
                                .collect();
                            let d_obj = if !sent_role {
                                json!({"role": "assistant", "tool_calls": tc_deltas})
                            } else {
                                json!({"tool_calls": tc_deltas})
                            };
                            let chunk = json!({
                                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                "choices": [{"index": 0, "delta": d_obj, "finish_reason": null}]
                            });
                            let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
                        }
                        let done = json!({
                            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": fr}]
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(done.to_string())));
                        if include_usage {
                            let usage_chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_n,
                                    "completion_tokens": pred_n,
                                    "total_tokens": prompt_n + pred_n,
                                    "prompt_tokens_details": {"cached_tokens": cached_n}
                                }
                            });
                            let _ = sse_tx.send(Ok(Event::default().data(usage_chunk.to_string())));
                        }
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    ServeEvent::PromptLogprobs { .. } => {}
                    ServeEvent::Error(e) => {
                        let _ = sse_tx.send(Ok(Event::default().data(json!({"error": e}).to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                }
            }
        });
        return Sse::new(UnboundedReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let mut raw = String::new();
    let mut prompt_n = 0usize;
    let mut cached_n = 0usize;
    let mut pred_n = 0usize;
    let mut finish_reason = "stop";
    while let Some(ev) = rx.recv().await {
        match ev {
            ServeEvent::Token(s) => raw.push_str(&s),
            ServeEvent::Done { prompt_n: pn, cached_n: cn, pred_n: gn, finish_reason: fr } => {
                prompt_n = pn;
                cached_n = cn;
                pred_n = gn;
                finish_reason = fr;
                break;
            }
            ServeEvent::PromptLogprobs { .. } => {}
            ServeEvent::Error(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response();
            }
        }
    }
    let (reasoning, content, mut tool_calls) = if enable_thinking && !raw.contains("</think>") {
        let r = raw.trim().to_string();
        (if r.is_empty() { None } else { Some(r) }, String::new(), Vec::new())
    } else {
        split_think_and_dsml(&raw)
    };
    if !tool_calls.is_empty() {
        let active_blocked = if guard_active && loop_repeats >= 2 { &blocked_sigs[..] } else { &[] };
        filter_dsv41_tool_calls(&mut tool_calls, active_blocked);
    }
    if !tool_calls.is_empty() {
        finish_reason = "tool_calls";
    }
    let reasoning_tokens = reasoning
        .as_deref()
        .and_then(|r| st.tokenizer.encode(r, false).ok())
        .map(|e| e.len())
        .unwrap_or(0usize);
    let mut msg = json!({"role": "assistant", "content": content});
    if let Some(rc) = reasoning {
        msg["reasoning_content"] = json!(rc);
    }
    if !tool_calls.is_empty() {
        msg["tool_calls"] = Value::Array(tool_calls);
    }
    Json(json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": prompt_n,
            "completion_tokens": pred_n,
            "total_tokens": prompt_n + pred_n,
            "prompt_tokens_details": {"cached_tokens": cached_n},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}
        },
        "rad": {
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "thinking_budget": thinking_budget
        }
    }))
    .into_response()
}

pub(crate) async fn tokenize_handler(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(req): Json<TokenizeReq>,
) -> Response {
    if !st.security.check_api_headers(&headers) {
        return unauthorized_response();
    }
    let text = req.prompt.or(req.content).unwrap_or_default();
    let add_special = req.add_special_tokens.unwrap_or(false);
    match st.tokenizer.encode(text.as_str(), add_special) {
        Ok(enc) => {
            let toks: Vec<u32> = enc.get_ids().to_vec();
            let count = toks.len();
            Json(json!({
                "tokens": toks,
                "count": count,
                "max_model_len": st.max_ctx
            }))
            .into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e}")}))).into_response(),
    }
}

pub(crate) async fn completions(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(req): Json<CompletionReq>,
) -> Response {
    if !st.security.check_api_headers(&headers) {
        return unauthorized_response();
    }
    let model_id = req.model.unwrap_or_else(|| st.model_name.clone());
    let max_tokens = req.max_tokens.unwrap_or(16).min(32768);
    let stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().and_then(|o| o.include_usage).unwrap_or(false);
    let add_special_tokens = req.add_special_tokens.unwrap_or(true);
    let ignore_eos = req.ignore_eos.unwrap_or(false);
    let want_prompt_logprobs = (req.echo.unwrap_or(false) && req.logprobs.is_some())
        || req.prompt_logprobs.is_some();

    let (prompt_str, prompt_ids) = match req.prompt {
        Value::String(s) => (s, None),
        Value::Array(arr) => {
            if arr.first().map(|v| v.is_i64() || v.is_u64()).unwrap_or(false) {
                let ids: Vec<i32> = arr.iter().filter_map(|v| v.as_i64().map(|x| x as i32)).collect();
                (String::new(), Some(ids))
            } else if arr.first().map(|v| v.is_string()).unwrap_or(false) {
                let s = arr.first().and_then(|v| v.as_str()).unwrap_or("").to_string();
                (s, None)
            } else if let Some(inner) = arr.first().and_then(|v| v.as_array()) {
                let ids: Vec<i32> = inner.iter().filter_map(|v| v.as_i64().map(|x| x as i32)).collect();
                (String::new(), Some(ids))
            } else {
                (String::new(), None)
            }
        }
        _ => (String::new(), None),
    };

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0).clamp(0.0, 2.0),
        top_p: req.top_p.unwrap_or(1.0).clamp(0.01, 1.0),
        top_k: req.top_k.unwrap_or(0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0).clamp(0.5, 2.5),
        presence_penalty: req.presence_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
        seed: req.seed,
    };

    let prompt_ids = if prompt_ids.is_some() {
        prompt_ids
    } else {
        let tok_for_enc = Arc::clone(&st.tokenizer);
        let prompt_for_enc = prompt_str.clone();
        match tokio::task::spawn_blocking(move || {
            encode_prompt_cached(&tok_for_enc, &prompt_for_enc, add_special_tokens)
        })
        .await
        {
            Ok(Ok(ids)) => Some(ids),
            Ok(Err(e)) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{e}")}))).into_response();
            }
            Err(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("tokenize failed: {e}")}))).into_response();
            }
        }
    };

    let req_id = format!("cmpl-rad-{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
    let created = now_unix();
    let (tx, mut rx) = mpsc::unbounded_channel();
    st.metrics.requests_queued.fetch_add(1, Ordering::Relaxed);
    if st
        .job_tx
        .send(ServeJob {
            prompt: prompt_str.clone(),
            prompt_ids,
            add_special_tokens,
            images: Vec::new(),
            prediction: None,
            max_tokens,
            enable_thinking: false,
            thinking_budget: None,
            ignore_eos,
            cache_salt: req.cache_salt,
            want_prompt_logprobs,
            sampling,
            tx,
        })
        .is_err()
    {
        st.metrics.requests_queued.fetch_sub(1, Ordering::Relaxed);
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "engine closed"}))).into_response();
    }

    if stream && !want_prompt_logprobs {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                if sse_tx.is_closed() {
                    break;
                }
                match ev {
                    ServeEvent::Token(delta) => {
                        let chunk = json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "text": delta, "logprobs": null, "finish_reason": null}]
                        });
                        if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                            return;
                        }
                    }
                    ServeEvent::PromptLogprobs { .. } => {}
                    ServeEvent::Done { prompt_n, cached_n, pred_n, finish_reason } => {
                        let done = json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "text": "", "logprobs": null, "finish_reason": finish_reason}]
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(done.to_string())));
                        if include_usage {
                            let usage_chunk = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_n,
                                    "completion_tokens": pred_n,
                                    "total_tokens": prompt_n + pred_n,
                                    "prompt_tokens_details": {"cached_tokens": cached_n}
                                }
                            });
                            let _ = sse_tx.send(Ok(Event::default().data(usage_chunk.to_string())));
                        }
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    ServeEvent::Error(e) => {
                        let _ = sse_tx.send(Ok(Event::default().data(json!({"error": e}).to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                }
            }
        });
        return Sse::new(UnboundedReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let mut raw = String::new();
    let mut prompt_n = 0usize;
    let mut cached_n = 0usize;
    let mut pred_n = 0usize;
    let mut finish_reason = "stop";
    let mut prompt_lps: Option<Vec<Option<f32>>> = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            ServeEvent::Token(s) => raw.push_str(&s),
            ServeEvent::PromptLogprobs { prompt_n: pn, token_logprobs } => {
                prompt_n = pn;
                prompt_lps = Some(token_logprobs);
                finish_reason = "length";
                break;
            }
            ServeEvent::Done { prompt_n: pn, cached_n: cn, pred_n: gn, finish_reason: fr } => {
                prompt_n = pn;
                cached_n = cn;
                pred_n = gn;
                finish_reason = fr;
                break;
            }
            ServeEvent::Error(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response();
            }
        }
    }

    let mut choice = json!({
        "index": 0,
        "text": if req.echo.unwrap_or(false) { format!("{prompt_str}{raw}") } else { raw },
        "logprobs": null,
        "finish_reason": finish_reason
    });
    if let Some(lps) = prompt_lps {
        let lp_vals: Vec<Value> = lps.iter().map(|opt| match opt {
            Some(v) => json!(v),
            None => Value::Null,
        }).collect();
        let plp_vals: Vec<Value> = lps.iter().enumerate().map(|(i, opt)| match opt {
            Some(v) => json!({ i.to_string(): { "logprob": v } }),
            None => Value::Null,
        }).collect();
        choice["logprobs"] = json!({ "token_logprobs": lp_vals });
        choice["prompt_logprobs"] = Value::Array(plp_vals);
    }

    Json(json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model_id,
        "choices": [choice],
        "usage": {
            "prompt_tokens": prompt_n,
            "completion_tokens": pred_n,
            "total_tokens": prompt_n + pred_n,
            "prompt_tokens_details": {"cached_tokens": cached_n}
        }
    }))
    .into_response()
}

async fn debug_tune_get(State(st): State<Arc<ServerState>>, headers: HeaderMap) -> Response {
    if !(st.security.check_ui_access(&headers, None) || st.security.check_api_headers(&headers)) {
        return unauthorized_response();
    }
    Json(crate::engine::tune_json()).into_response()
}

async fn debug_tune_post(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !(st.security.check_ui_access(&headers, None) || st.security.check_api_headers(&headers)) {
        return unauthorized_response();
    }
    Json(crate::engine::tune_update_json(&body)).into_response()
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    apply_common_layers(
        Router::new()
            .route("/health", get(health))
            .route("/ping", get(ping_handler))
            .route("/ready", get(ping_handler))
            .route("/live", get(ping_handler))
            .route("/version", get(version_handler))
            .route("/metrics", get(metrics))
            .route("/debug/tune", get(debug_tune_get).post(debug_tune_post))
            .route("/models", get(models))
            .route("/v1/models", get(models))
            .route("/v1/models/:id", get(model_by_id))
            .route("/tokenize", post(tokenize_handler))
            .route("/v1/tokenize", post(tokenize_handler))
            .route("/v1/completions", post(completions))
            .route("/v1/chat/completions", post(chat_completions)),
    )
    .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_think_and_dsml_tool_calls() {
        let raw = "Let me check.\n</think>I will run it.\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"exec\">\n<｜DSML｜ parameter name=\"cmd\" string=\"true\">\"ls -la\"</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"timeout\" string=\"false\">30</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (rc, content, tcs) = split_think_and_dsml(raw);
        assert_eq!(rc.as_deref(), Some("Let me check."));
        assert_eq!(content, "I will run it.");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0]["function"]["name"], "exec");
        let args: Value = serde_json::from_str(tcs[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["cmd"], "ls -la");
        assert_eq!(args["timeout"], 30);
    }

    #[test]
    fn parses_unclosed_and_inline_string_dsml_params() {
        let raw = "</think><｜DSML｜ calls>\n<｜DSML｜ invoke name=\"exec\">\n<｜DSML｜ parameter name=\"workdir\" string=\"/tmp/work\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">echo ok</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (_, _, tcs) = split_think_and_dsml(raw);
        assert_eq!(tcs.len(), 1);
        let args: Value = serde_json::from_str(tcs[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["workdir"], "/tmp/work");
        assert_eq!(args["command"], "echo ok");
    }

    #[test]
    fn parses_unclosed_quote_in_dsml_param_header() {
        let raw1 = "</think><｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_cluster_telemetry\">\n<｜DSML｜ parameter name=\"node\" string=\"spark-1</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"metric\" string=\"true\">all</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (_, _, tcs1) = split_think_and_dsml(raw1);
        assert_eq!(tcs1.len(), 1);
        let a1: Value = serde_json::from_str(tcs1[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(a1["node"], "spark-1");
        assert_eq!(a1["metric"], "all");

        let raw2 = "</think><｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_cluster_telemetry\">\n<｜DSML｜ parameter name=\"node\" string=\"true>spark-1</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"metric\" string=\"true\">all</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (_, _, tcs2) = split_think_and_dsml(raw2);
        assert_eq!(tcs2.len(), 1);
        let a2: Value = serde_json::from_str(tcs2[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(a2["node"], "spark-1");
        assert_eq!(a2["metric"], "all");
    }

    #[test]
    fn strips_stray_think_tags_from_content() {
        let raw = "initial thought</think>Hello world.</think>\n\nMore text.<think>still clean";
        let (rc, content, tcs) = split_think_and_dsml(raw);
        assert_eq!(rc.as_deref(), Some("initial thought"));
        assert!(!content.contains("</think>"));
        assert!(!content.contains("<think>"));
        assert_eq!(content, "Hello world.\n\nMore text.still clean");
        assert!(tcs.is_empty());
    }

    #[test]
    fn no_empty_think_pairs_or_newline_snowball_when_reasoning_omitted() {
        let tools = vec![json!({"type": "function", "function": {"name": "exec", "parameters": {"type": "object"}}})];
        let mut msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "run check"}),
        ];
        for i in 0..6 {
            msgs.push(json!({
                "role": "assistant",
                "content": "\n\n\n\n",
                "tool_calls": [{
                    "id": format!("c{i}"),
                    "type": "function",
                    "function": {"name": "exec", "arguments": "{\"command\":\"ls\"}"}
                }]
            }));
            msgs.push(json!({"role": "tool", "tool_call_id": format!("c{i}"), "content": "ok"}));
        }
        let prompt = format_dsv41_prompt(&msgs, Some(&tools), true, 75);
        assert!(!prompt.contains("<think></think>"));
        assert!(!prompt.contains("</think>\n\n\n"));
        assert!(prompt.contains("<｜Assistant｜></think>\n\n<｜DSML｜ calls>"));
        assert!(prompt.ends_with("<｜Assistant｜><think>"));
    }

    #[test]
    fn sse_content_filter_drops_leading_and_pre_dsml_whitespace() {
        let mut f = SseContentFilter::new();
        let mut out = String::new();
        for tok in ["\n", "\n", "<", "｜DSML｜", " calls>\n<｜DSML｜ invoke name=\"exec\"></｜DSML｜ invoke>\n</｜DSML｜ calls>"] {
            out.push_str(&f.push(tok));
        }
        out.push_str(&f.finish());
        assert_eq!(out, "");
        assert!(f.is_in_dsml());

        let mut f2 = SseContentFilter::new();
        let mut out2 = String::new();
        for tok in ["\n\n", "Checking", " repo", ".\n\n", "<｜DSML｜", " calls>"] {
            out2.push_str(&f2.push(tok));
        }
        out2.push_str(&f2.finish());
        assert_eq!(out2, "Checking repo.");
        assert!(f2.is_in_dsml());

        let mut f3 = SseContentFilter::new();
        let mut out3 = String::new();
        for tok in ["\n\n", "Final ", "answer", "!\n"] {
            out3.push_str(&f3.push(tok));
        }
        out3.push_str(&f3.finish());
        assert_eq!(out3, "Final answer!\n");
        assert!(!f3.is_in_dsml());
    }

    #[test]
    fn detects_nudges_and_blocks_repeated_tool_call_loops() {
        let tools = vec![json!({"type": "function", "function": {"name": "exec", "parameters": {"type": "object"}}})];
        let mut msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "run probe"}),
        ];
        for i in 0..3 {
            msgs.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": format!("c{i}"),
                    "type": "function",
                    "function": {"name": "exec", "arguments": "{\"command\":\"bun run scrath/probe.ts\"}"}
                }]
            }));
            msgs.push(json!({"role": "tool", "tool_call_id": format!("c{i}"), "content": "Module not found"}));
        }
        let (repeats, blocked) = detect_repeated_tool_loop(&msgs);
        assert!(repeats >= 2);
        assert_eq!(blocked.len(), 1);
        let mut prompt = format_dsv41_prompt(&msgs, Some(&tools), true, 75);
        let prefix_before = prompt.rfind("<｜Assistant｜>").unwrap();
        let prefix_copy = prompt[..prefix_before].to_string();
        let mut sampling = SamplingParams::default();
        apply_dsv41_tool_loop_guard(&mut prompt, &mut sampling, repeats);
        assert!(prompt.starts_with(&prefix_copy));
        assert!(prompt.contains("<｜System｜>STOP:"));
        assert!(prompt.ends_with("<｜Assistant｜><think>"));
        assert!(sampling.temperature >= 0.7);
        assert!(sampling.repetition_penalty >= 1.08);
        let mut emitted = vec![
            json!({"id": "1", "type": "function", "function": {"name": "exec", "arguments": "{\"command\":\"bun run scrath/probe.ts\"}"}}),
            json!({"id": "2", "type": "function", "function": {"name": "exec", "arguments": "{\"command\":\"bun run scratch/probe.ts\"}"}}),
            json!({"id": "3", "type": "function", "function": {"name": "exec", "arguments": "{\"command\":\"bun run scratch/probe.ts\"}"}}),
        ];
        filter_dsv41_tool_calls(&mut emitted, &blocked);
        assert_eq!(emitted.len(), 1);
        assert!(emitted[0]["function"]["arguments"].as_str().unwrap().contains("scratch/probe.ts"));
    }

    #[test]
    fn payment_recovery_retry_after_timeout_not_flagged() {
        let msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "submit invoice INV-B"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "payment_submit", "arguments": "{\"invoice_id\":\"INV-B\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "timeout"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "payment_lookup", "arguments": "{\"invoice_id\":\"INV-B\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c2", "content": "missing"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c3",
                    "type": "function",
                    "function": {"name": "payment_submit", "arguments": "{\"invoice_id\":\"INV-B\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c3", "content": "committed"}),
        ];
        assert_eq!(detect_repeated_tool_loop(&msgs), (0, Vec::<String>::new()));
    }

    #[test]
    fn re_running_tests_after_edit_not_flagged() {
        let msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "fix bug and run tests"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_tests", "arguments": "{}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "FAIL"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "write_file", "arguments": "{\"path\":\"main.go\",\"content\":\"fixed\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c2", "content": "ok"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c3",
                    "type": "function",
                    "function": {"name": "run_tests", "arguments": "{}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c3", "content": "PASS"}),
        ];
        assert_eq!(detect_repeated_tool_loop(&msgs), (0, Vec::<String>::new()));
    }
}
