pub mod fleet;
pub mod hf;
pub mod pqc;
pub mod security;
pub mod updater;
pub use fleet::{
    detect_local_link_info, extract_auth_header, proxy_post_json_to_peer, FleetManager, FleetPeer,
    LocalNodeInfo,
};
pub use hf::{default_hf_cache_dir, default_models_dir, expand_tilde_path, HfManager};
pub use security::{ApiKeyEntry, ApiKeyPublic, SecurityManager};
pub use updater::UpdateManager;

use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

static REQ_ID_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Deserialize, Default)]
pub struct ChatTemplateKwargs {
    #[serde(alias = "thinking")]
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<Value>,
    #[serde(alias = "reasoning_budget")]
    pub thinking_budget: Option<usize>,
}

pub fn check_api_key(headers: &HeaderMap, keys: &[String]) -> bool {
    if keys.is_empty() {
        return true;
    }
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        if let Some(tok) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
            if keys.iter().any(|k| k == tok.trim()) {
                return true;
            }
        }
    }
    if let Some(k) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if keys.iter().any(|ak| ak == k.trim()) {
            return true;
        }
    }
    false
}

pub fn unauthorized_response() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({"error": {"message": "unauthorized", "type": "authentication_error"}})),
    )
        .into_response()
}

pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn parse_reasoning_effort(v: Option<&Value>) -> u32 {
    match v {
        Some(Value::Number(n)) => n.as_u64().unwrap_or(50).clamp(1, 100) as u32,
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "none" | "minimal" => 10,
            "low" => 25,
            "medium" => 50,
            "high" => 85,
            "max" => 100,
            other => other.parse::<u32>().unwrap_or(50).clamp(1, 100),
        },
        _ => 50,
    }
}

pub fn extract_content_str(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut s = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    s.push_str(t);
                }
            }
            s
        }
        Some(v) if !v.is_null() => v.to_string(),
        _ => String::new(),
    }
}

fn distinct_within_limit<T: Eq>(span: &[T], limit: usize) -> bool {
    let mut distinct = 0usize;
    for (i, tok) in span.iter().enumerate() {
        let mut seen = false;
        for prev in &span[..i] {
            if prev == tok {
                seen = true;
                break;
            }
        }
        if !seen {
            distinct += 1;
            if distinct > limit {
                return false;
            }
        }
    }
    true
}

fn has_drifting_phrase_loop<T: Eq>(
    tokens: &[T],
    ngram_len: usize,
    window_len: usize,
    min_reps: usize,
    min_cov_pct: usize,
    max_distinct: usize,
) -> bool {
    let n = tokens.len();
    if n < ngram_len * min_reps {
        return false;
    }
    let pat = &tokens[n - ngram_len..];
    let win = &tokens[n.saturating_sub(window_len)..];
    let limit = win.len().saturating_sub(ngram_len);
    let mut i = 0usize;
    let mut count = 0usize;
    let mut first_pos = 0usize;
    while i <= limit {
        if win[i] == pat[0] && &win[i..i + ngram_len] == pat {
            if count == 0 {
                first_pos = i;
            }
            count += 1;
            i += ngram_len;
        } else {
            i += 1;
        }
    }
    if count < min_reps {
        return false;
    }
    let span = &win[first_pos..];
    if count * ngram_len * 100 < span.len() * min_cov_pct {
        return false;
    }
    distinct_within_limit(span, max_distinct)
}

pub fn detect_degenerate_cycle<T: Eq>(tokens: &[T]) -> bool {
    let n = tokens.len();
    if n < 24 {
        return false;
    }
    for p in 1..=160usize {
        let min_reps = if p == 1 {
            24
        } else if p <= 4 {
            8
        } else if p <= 8 {
            6
        } else if p <= 16 {
            4
        } else {
            3
        };
        let need = p * min_reps;
        if n < need {
            continue;
        }
        let win = &tokens[n - need..];
        let pat = &win[need - p..];
        if win.chunks_exact(p).all(|c| c == pat) {
            return true;
        }
    }
    has_drifting_phrase_loop(tokens, 16, 384, 5, 45, 48)
        || has_drifting_phrase_loop(tokens, 10, 320, 7, 50, 36)
        || has_drifting_phrase_loop(tokens, 8, 256, 9, 55, 28)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopAction {
    Continue,
    CloseThinking,
    Stop,
}

#[derive(Debug, Clone, Default)]
pub struct LoopDetector {
    window_start: usize,
    thinking_breaks: u8,
}

impl LoopDetector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_segment(&mut self, history_len: usize) {
        self.window_start = history_len;
    }

    pub fn thinking_breaks(&self) -> u8 {
        self.thinking_breaks
    }

    pub fn check<T: Eq>(&mut self, history: &[T], in_thinking: bool, can_close_thinking: bool) -> LoopAction {
        let start = self.window_start.min(history.len());
        if !detect_degenerate_cycle(&history[start..]) {
            return LoopAction::Continue;
        }
        if in_thinking && can_close_thinking && self.thinking_breaks == 0 {
            self.thinking_breaks = 1;
            self.window_start = history.len();
            LoopAction::CloseThinking
        } else {
            LoopAction::Stop
        }
    }

    pub fn check_since<T: Eq>(
        &mut self,
        history: &[T],
        prev_checked_len: usize,
        in_thinking: bool,
        can_close_thinking: bool,
    ) -> LoopAction {
        let len = history.len();
        if len == 0 {
            return LoopAction::Continue;
        }
        let start_end = prev_checked_len.saturating_add(1).min(len);
        for end in start_end..=len {
            let act = self.check(&history[..end], in_thinking, can_close_thinking);
            if act != LoopAction::Continue {
                if act == LoopAction::CloseThinking {
                    self.window_start = len;
                }
                return act;
            }
        }
        LoopAction::Continue
    }
}

pub fn detect_loop_next_token<T: Eq + Copy>(tokens: &[T]) -> Option<T> {
    let n = tokens.len();
    if n < 10 {
        return None;
    }
    for p in 1..=32usize {
        let min_reps = if p == 1 {
            12
        } else if p <= 3 {
            5
        } else if p <= 8 {
            3
        } else {
            2
        };
        let need = p * min_reps;
        if n < need {
            continue;
        }
        let win = &tokens[n - need..];
        let pat = &win[need - p..];
        if win.chunks_exact(p).all(|c| c == pat) {
            return Some(pat[0]);
        }
    }
    None
}

pub async fn ping_handler() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

pub async fn version_handler() -> Json<Value> {
    Json(json!({"version": env!("CARGO_PKG_VERSION"), "engine": "rad"}))
}

pub fn prometheus_response(body: String) -> Response {
    (
        [(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

pub async fn cors_and_req_id(req: axum::extract::Request, next: Next) -> Response {
    let req_id = format!("rad-{}", REQ_ID_SEQ.fetch_add(1, Ordering::Relaxed));
    let mut resp = if req.method() == axum::http::Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    let h = resp.headers_mut();
    h.insert("access-control-allow-origin", HeaderValue::from_static("*"));
    h.insert(
        "access-control-allow-methods",
        HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
    );
    h.insert(
        "access-control-allow-headers",
        HeaderValue::from_static("authorization, content-type, x-api-key, x-rad-session, anthropic-version"),
    );
    h.insert("x-content-type-options", HeaderValue::from_static("nosniff"));
    h.insert("x-frame-options", HeaderValue::from_static("DENY"));
    h.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    if let Ok(v) = HeaderValue::from_str(&req_id) {
        h.insert("x-request-id", v);
    }
    resp
}

pub fn apply_common_layers<S>(router: Router<S>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(axum::middleware::from_fn(cors_and_req_id))
}

#[derive(Default)]
pub struct RadMetrics {
    pub requests_active: AtomicI64,
    pub requests_queued: AtomicI64,
    pub requests_completed: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub generated_tokens: AtomicU64,
    pub cached_prompt_tokens: AtomicU64,
    pub prefix_cache_hits: AtomicU64,
    pub prefix_cache_queries: AtomicU64,
    pub kv_pos: AtomicU64,
    pub spec_accepted: AtomicU64,
    pub spec_drafted: AtomicU64,
    pub spec_rounds: AtomicU64,
    pub ttft_us_sum: AtomicU64,
    pub ttft_count: AtomicU64,
    pub decode_us_sum: AtomicU64,
    pub decode_count: AtomicU64,
    pub req_gen_tokens_sum: AtomicU64,
    pub req_gen_tokens_count: AtomicU64,
}

impl RadMetrics {
    pub fn reset(&self) {
        self.requests_completed.store(0, Ordering::Relaxed);
        self.prompt_tokens.store(0, Ordering::Relaxed);
        self.generated_tokens.store(0, Ordering::Relaxed);
        self.cached_prompt_tokens.store(0, Ordering::Relaxed);
        self.prefix_cache_hits.store(0, Ordering::Relaxed);
        self.prefix_cache_queries.store(0, Ordering::Relaxed);
        self.spec_accepted.store(0, Ordering::Relaxed);
        self.spec_drafted.store(0, Ordering::Relaxed);
        self.spec_rounds.store(0, Ordering::Relaxed);
        self.ttft_us_sum.store(0, Ordering::Relaxed);
        self.ttft_count.store(0, Ordering::Relaxed);
        self.decode_us_sum.store(0, Ordering::Relaxed);
        self.decode_count.store(0, Ordering::Relaxed);
        self.req_gen_tokens_sum.store(0, Ordering::Relaxed);
        self.req_gen_tokens_count.store(0, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self, model: &str, max_ctx: usize) -> String {
        let kv_ratio = (self.kv_pos.load(Ordering::Relaxed) as f64 / max_ctx.max(1) as f64).min(1.0);
        let ttft_s = self.ttft_us_sum.load(Ordering::Relaxed) as f64 / 1e6;
        let dec_s = self.decode_us_sum.load(Ordering::Relaxed) as f64 / 1e6;
        format!(
            "rad_requests_active{{model=\"{model}\"}} {}\n\
rad_requests_queued{{model=\"{model}\"}} {}\n\
rad_requests_completed_total{{model=\"{model}\"}} {}\n\
rad_prompt_tokens_total{{model=\"{model}\"}} {}\n\
rad_generated_tokens_total{{model=\"{model}\"}} {}\n\
rad_prefix_cache_tokens_saved_total{{model=\"{model}\"}} {}\n\
rad_prefix_cache_hits_total{{model=\"{model}\"}} {}\n\
rad_prefix_cache_queries_total{{model=\"{model}\"}} {}\n\
rad_kv_cache_usage_ratio{{model=\"{model}\"}} {:.6}\n\
rad_spec_accepted_tokens_total{{model=\"{model}\"}} {}\n\
rad_spec_drafted_tokens_total{{model=\"{model}\"}} {}\n\
rad_spec_rounds_total{{model=\"{model}\"}} {}\n\
rad_ttft_seconds_sum{{model=\"{model}\"}} {:.6}\n\
rad_ttft_seconds_count{{model=\"{model}\"}} {}\n\
rad_decode_seconds_sum{{model=\"{model}\"}} {:.6}\n\
rad_decode_seconds_count{{model=\"{model}\"}} {}\n\
rad_request_generation_tokens_sum{{model=\"{model}\"}} {}\n\
rad_request_generation_tokens_count{{model=\"{model}\"}} {}\n",
            self.requests_active.load(Ordering::Relaxed),
            self.requests_queued.load(Ordering::Relaxed),
            self.requests_completed.load(Ordering::Relaxed),
            self.prompt_tokens.load(Ordering::Relaxed),
            self.generated_tokens.load(Ordering::Relaxed),
            self.cached_prompt_tokens.load(Ordering::Relaxed),
            self.prefix_cache_hits.load(Ordering::Relaxed),
            self.prefix_cache_queries.load(Ordering::Relaxed),
            kv_ratio,
            self.spec_accepted.load(Ordering::Relaxed),
            self.spec_drafted.load(Ordering::Relaxed),
            self.spec_rounds.load(Ordering::Relaxed),
            ttft_s,
            self.ttft_count.load(Ordering::Relaxed),
            dec_s,
            self.decode_count.load(Ordering::Relaxed),
            self.req_gen_tokens_sum.load(Ordering::Relaxed),
            self.req_gen_tokens_count.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_reasoning_effort_variants() {
        assert_eq!(parse_reasoning_effort(Some(&json!("low"))), 25);
        assert_eq!(parse_reasoning_effort(Some(&json!("high"))), 85);
        assert_eq!(parse_reasoning_effort(Some(&json!(42))), 42);
        assert_eq!(parse_reasoning_effort(None), 50);
    }

    #[test]
    fn detects_short_and_long_cycles() {
        let mut v = vec![1u32, 2, 3, 4];
        for _ in 0..8 {
            v.extend_from_slice(&[10, 20, 30, 40]);
        }
        assert!(detect_degenerate_cycle(&v));
        let mut long_v = Vec::new();
        for _ in 0..3 {
            long_v.extend(100u32..149u32);
        }
        assert!(detect_degenerate_cycle(&long_v));
        let mut sentence_v = vec![999u32, 998];
        for _ in 0..3 {
            sentence_v.extend(200u32..235u32);
        }
        assert!(detect_degenerate_cycle(&sentence_v));
        let normal: Vec<u32> = (0u32..120).collect();
        assert!(!detect_degenerate_cycle(&normal));
        assert_eq!(detect_loop_next_token(&normal), None);
    }

    #[test]
    fn detects_loop_next_token_without_false_positives() {
        let mut pat4 = vec![1u32, 2];
        for _ in 0..3 {
            pat4.extend_from_slice(&[50, 51, 52, 53]);
        }
        assert_eq!(detect_loop_next_token(&pat4), Some(50));
        let mut pat20 = vec![7u32];
        for _ in 0..2 {
            pat20.extend(300u32..320u32);
        }
        assert_eq!(detect_loop_next_token(&pat20), Some(300));
        let table = vec![10u32, 11, 10, 11, 10, 11];
        assert_eq!(detect_loop_next_token(&table), None);
        let dashes = vec![45u32; 8];
        assert_eq!(detect_loop_next_token(&dashes), None);
        let many_dashes = vec![45u32; 12];
        assert_eq!(detect_loop_next_token(&many_dashes), Some(45));
    }

    #[test]
    fn detects_long_and_drifting_sentence_loops() {
        let mut long_para = vec![1u32, 2, 3];
        for _ in 0..3 {
            long_para.extend(1000u32..1125u32);
        }
        assert!(detect_degenerate_cycle(&long_para));

        let core: Vec<u32> = (500u32..517u32).collect();
        let mut drifting = vec![10u32, 11, 12];
        for r in 0..6u32 {
            drifting.push(900 + r);
            drifting.extend_from_slice(&core);
        }
        assert!(detect_degenerate_cycle(&drifting));

        let short_core: Vec<u32> = (700u32..710u32).collect();
        let mut drifting_short = Vec::new();
        for r in 0..7u32 {
            drifting_short.push(800 + (r % 3));
            drifting_short.extend_from_slice(&short_core);
        }
        assert!(detect_degenerate_cycle(&drifting_short));
    }

    #[test]
    fn loop_detector_handles_thinking_close_then_stop_and_spec_batches() {
        let mut det = LoopDetector::new();
        let sentence: Vec<i32> = (100..119).collect();
        let mut hist = vec![1, 2, 3];
        for _ in 0..3 {
            hist.extend_from_slice(&sentence);
        }
        assert_eq!(det.check(&hist, true, true), LoopAction::CloseThinking);
        assert_eq!(det.thinking_breaks(), 1);
        hist.push(248069);
        det.reset_segment(hist.len());

        let prev = hist.len();
        hist.extend(400..425);
        assert_eq!(det.check_since(&hist, prev, false, true), LoopAction::Continue);

        let before_batch = hist.len();
        for _ in 0..3 {
            hist.extend_from_slice(&sentence);
        }
        hist.extend_from_slice(&[9991, 9992]);
        assert_eq!(det.check_since(&hist, before_batch, false, true), LoopAction::Stop);

        let mut det_no_close = LoopDetector::new();
        let mut h2 = Vec::new();
        for _ in 0..3 {
            h2.extend_from_slice(&sentence);
        }
        assert_eq!(det_no_close.check(&h2, true, false), LoopAction::Stop);
    }

    #[test]
    fn no_false_positives_on_code_json_and_markdown_tables() {
        let mut json_tokens = vec![1u32];
        for row in 0..20u32 {
            json_tokens.extend_from_slice(&[10, 11, 12, 13, 2000 + row, 14, 15, 3000 + row, 16, 17, 4000 + row, 18]);
        }
        assert!(!detect_degenerate_cycle(&json_tokens));

        let mut md_table = vec![50u32, 51, 52, 53, 54, 55, 56, 57];
        for row in 0..20u32 {
            md_table.extend_from_slice(&[60, 5000 + row, 60, 6000 + row, 60, 7000 + row, 60, 61]);
        }
        assert!(!detect_degenerate_cycle(&md_table));

        let mut rust_code = Vec::new();
        for arm in 0..16u32 {
            rust_code.extend_from_slice(&[70, 71, 8000 + arm, 72, 73, 74, 9000 + arm, 75, 76, 77]);
        }
        assert!(!detect_degenerate_cycle(&rust_code));
    }
}
