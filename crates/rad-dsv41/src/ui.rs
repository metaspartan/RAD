use crate::server::{chat_completions_ui, health, models_ui, ServerState};
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rad_http::{apply_common_layers, check_api_key};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

const UI_HTML: &str = include_str!("../../rad-serve/assets/ui/index.html");
const UI_CSS: &str = include_str!("../../rad-serve/assets/ui/app.css");
const UI_JS: &str = include_str!("../../rad-serve/assets/ui/app.js");

#[derive(Deserialize, Default)]
struct UiAuthQuery {
    #[serde(default)]
    api_key: Option<String>,
}

fn check_ui_auth(headers: &HeaderMap, query_key: Option<&str>, st: &ServerState) -> bool {
    if st.api_keys.is_empty() || st.ui_no_auth {
        return true;
    }
    if check_api_key(headers, &st.api_keys) {
        return true;
    }
    if let Some(k) = query_key {
        let kt = k.trim();
        if st.api_keys.iter().any(|ak| ak == kt) {
            return true;
        }
    }
    false
}

async fn ui_index() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        UI_HTML,
    )
}

async fn ui_css() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("text/css; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        UI_CSS,
    )
}

async fn ui_js() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/javascript; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        UI_JS,
    )
}

async fn ui_bootstrap(State(st): State<Arc<ServerState>>) -> impl IntoResponse {
    Json(json!({
        "engine": "rad",
        "version": env!("CARGO_PKG_VERSION"),
        "api_port": st.api_port,
        "ui_port": st.ui_port,
        "auth_required": !st.api_keys.is_empty() && !st.ui_no_auth,
        "model_name": st.model_name,
        "llm_loaded": true,
        "image_model": Value::Null,
        "audio_model": Value::Null,
        "video_loaded": false,
        "vision_enabled": st.vision_enabled,
        "spec_enabled": st.mtp_enabled,
        "spec_mode": if st.mtp_enabled { "dspark-mtp" } else { "none" },
        "kv_cache_mode": "f16",
        "max_ctx": st.max_ctx,
        "max_seqs": 8,
        "arch": {
            "arch": "DeepSeek-V4.1-Flash",
            "n_layer": st.n_layers,
            "world_size": st.world_size
        }
    }))
}

fn build_snapshot(st: &ServerState) -> Value {
    let active = st.metrics.requests_active.load(Ordering::Relaxed).max(0) as u64;
    let queued = st.metrics.requests_queued.load(Ordering::Relaxed).max(0) as u64;
    let ok = st.metrics.requests_completed.load(Ordering::Relaxed);
    let prompt_tot = st.metrics.prompt_tokens.load(Ordering::Relaxed);
    let gen_tot = st.metrics.generated_tokens.load(Ordering::Relaxed);
    let spec_rounds = st.metrics.spec_rounds.load(Ordering::Relaxed);
    let spec_acc = st.metrics.spec_accepted.load(Ordering::Relaxed);
    let pc_hits = st.metrics.prefix_cache_hits.load(Ordering::Relaxed);
    let pc_saved = st.metrics.cached_prompt_tokens.load(Ordering::Relaxed);
    let dec_us = st.metrics.decode_us_sum.load(Ordering::Relaxed);
    let gen_tps = if dec_us > 0 {
        gen_tot as f64 / (dec_us as f64 / 1e6)
    } else {
        0.0
    };
    let spec_avg = if spec_rounds > 0 {
        (spec_acc + spec_rounds) as f64 / spec_rounds as f64
    } else {
        0.0
    };
    let (free_b, tot_b) = rad_cuda::mem_info().unwrap_or((0, 0));
    let used_mb = tot_b.saturating_sub(free_b) / (1024 * 1024);
    let tot_mb = tot_b / (1024 * 1024);
    let phase = if active > 0 { "generating" } else { "idle" };
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "api_port": st.api_port,
        "ui_port": st.ui_port,
        "model": {
            "name": st.model_name,
            "path": st.model_path,
            "llm_loaded": true,
            "image_model": Value::Null,
            "audio_model": Value::Null,
            "spec_enabled": st.mtp_enabled,
            "spec_mode": if st.mtp_enabled { "dspark-mtp" } else { "none" },
            "vision_enabled": st.vision_enabled,
            "kv_cache_mode": "f16",
            "kv_block_size": 16,
            "prefill_chunk_size": 512,
            "max_ctx": st.max_ctx,
            "max_seqs": 8,
            "parallel_mode": if st.world_size > 1 { format!("tp{}", st.world_size) } else { "single".to_string() },
            "gpu_count": st.world_size,
            "arch": {
                "arch": "DeepSeek-V4.1-Flash",
                "n_layer": st.n_layers,
                "world_size": st.world_size
            }
        },
        "summary": {
            "phase": phase,
            "active_slots": active,
            "queued_requests": queued,
            "gen_tok_s": gen_tps,
            "prefill_tok_s": 0.0,
            "vram_used_mb": used_mb,
            "vram_total_mb": tot_mb
        },
        "counters": {
            "requests_ok": ok,
            "requests_err": 0,
            "requests_active": active,
            "requests_queued": queued,
            "requests_prefilling": 0,
            "prompt_tokens_total": prompt_tot,
            "generated_tokens_total": gen_tot,
            "spec_rounds_total": spec_rounds,
            "spec_accepted_tokens_total": spec_acc,
            "spec_avg_emit": spec_avg,
            "prefix_cache_hits_total": pc_hits,
            "prefix_cache_tokens_saved_total": pc_saved,
            "kv_blocks_total": st.max_ctx / 16,
            "kv_blocks_used": st.metrics.kv_pos.load(Ordering::Relaxed) / 16,
            "kv_blocks_shared": 0
        },
        "slots": [],
        "image": { "busy": false, "jobs_ok": 0 },
        "history": [],
        "requests": [],
        "logs": [],
        "hardware": {
            "backend": "cuda",
            "gpu_name": format!("NVIDIA GB10 TP={}", st.world_size),
            "vram_used_mb": used_mb,
            "vram_total_mb": tot_mb,
            "gpu_util_pct": if active > 0 { 95.0 } else { 0.0 }
        },
        "settings": {
            "spec_enabled": st.mtp_enabled,
            "smart_unload": false
        }
    })
}

async fn ui_snapshot(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(build_snapshot(&st)).into_response()
}

async fn ui_events(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        loop {
            if tx.is_closed() {
                break;
            }
            let payload = build_snapshot(&st);
            let active = payload["counters"]["requests_active"].as_u64().unwrap_or(0);
            if tx
                .send(Ok(Event::default().event("telemetry").data(payload.to_string())))
                .is_err()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(if active > 0 { 250 } else { 1000 })).await;
        }
    });
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn scan_local_models(model_path: &str) -> Vec<Value> {
    let p = std::path::Path::new(model_path);
    let root = p.parent().unwrap_or(p);
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(root) else {
        return out;
    };
    for ent in rd.flatten() {
        let ep = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        if let Ok(meta) = ent.metadata() {
            if meta.is_file() && name.to_ascii_lowercase().ends_with(".gguf") {
                out.push(json!({
                    "name": name,
                    "path": ep.to_string_lossy(),
                    "size_bytes": meta.len(),
                    "kind": "llm"
                }));
            } else if meta.is_dir() && ep.join("config.json").is_file() {
                out.push(json!({
                    "name": name,
                    "path": ep.to_string_lossy(),
                    "kind": "llm"
                }));
            }
        }
    }
    out
}

async fn ui_models(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let local = scan_local_models(&st.model_path);
    Json(json!({
        "active": {
            "llm": {
                "name": st.model_name,
                "path": st.model_path,
                "loaded": true,
                "vision": st.vision_enabled,
                "spec": st.mtp_enabled
            },
            "image": Value::Null,
            "audio": Value::Null
        },
        "local": local,
        "registry": []
    }))
    .into_response()
}

async fn ui_settings_get(State(st): State<Arc<ServerState>>) -> impl IntoResponse {
    Json(json!({
        "spec_enabled": st.mtp_enabled,
        "smart_unload": false
    }))
}

async fn ui_settings_post(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({"ok": false, "error": "rad-dsv41 runtime settings must be configured via startup CLI flags"})),
    )
        .into_response()
}

async fn ui_cache_clear(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({"ok": false, "error": "rad-dsv41 prefix cache is cleared per-request automatically"})),
    )
        .into_response()
}

async fn ui_stats_reset(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    st.metrics.reset();
    Json(json!({ "ok": true })).into_response()
}

pub fn build_ui_router(state: Arc<ServerState>) -> Router {
    apply_common_layers(
        Router::new()
            .route("/", get(ui_index))
            .route("/app.css", get(ui_css))
            .route("/app.js", get(ui_js))
            .route("/api/ui/bootstrap", get(ui_bootstrap))
            .route("/api/ui/snapshot", get(ui_snapshot))
            .route("/api/ui/events", get(ui_events))
            .route("/api/ui/models", get(ui_models))
            .route("/api/ui/settings", get(ui_settings_get).post(ui_settings_post))
            .route("/api/ui/cache/clear", post(ui_cache_clear))
            .route("/api/ui/stats/reset", post(ui_stats_reset))
            .route("/health", get(health))
            .route("/v1/models", get(models_ui))
            .route("/v1/chat/completions", post(chat_completions_ui)),
    )
    .with_state(state)
}
