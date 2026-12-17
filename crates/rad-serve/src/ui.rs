use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use crate::audio_api::{openai_audio_generations, openai_audio_speech};
use crate::handlers::{chat_completions, cors_and_req_id, health, models};
use crate::image_api::{comfy_view, openai_images_edits, openai_images_generations};
use crate::mesh3d_api::{openai_3d_generations, view_3d_mesh};
use crate::models_hub::MODEL_REGISTRY;
use crate::types::{check_auth_keys, check_key_str, AppState};
use crate::ui_state::UiRuntimeSettings;
use crate::video_cluster::openai_videos_generations;

const UI_HTML: &str = include_str!("../assets/ui/index.html");
const UI_CSS: &str = include_str!("../assets/ui/app.css");
const UI_JS: &str = include_str!("../assets/ui/app.js");
const UI_VIEWER3D_JS: &str = include_str!("../assets/ui/viewer3d.js");

#[derive(Deserialize, Default)]
pub(crate) struct UiAuthQuery {
    #[serde(default)]
    pub(crate) api_key: Option<String>,
}

fn check_ui_auth(headers: &HeaderMap, query_key: Option<&str>, st: &AppState) -> bool {
    if st.api_keys.is_empty() || st.ui_no_auth {
        return true;
    }
    check_auth_keys(headers, &st.api_keys) || check_key_str(query_key, &st.api_keys)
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

async fn ui_viewer3d_js() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/javascript; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        UI_VIEWER3D_JS,
    )
}

async fn ui_bootstrap(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(json!({
        "engine": "rad",
        "version": env!("CARGO_PKG_VERSION"),
        "api_port": st.port,
        "ui_port": st.ui.ui_port,
        "auth_required": !st.api_keys.is_empty() && !st.ui_no_auth,
        "model_name": st.model_name,
        "llm_loaded": !st.workers.is_empty(),
        "image_model": st.image_worker.as_ref().map(|w| w.model_id.clone()),
        "audio_model": st.audio_worker.as_ref().map(|w| w.model_id.clone()),
        "video_loaded": st.video_worker.is_some(),
        "video_model": st.video_worker.as_ref().map(|w| w.model_id.clone()),
        "mesh3d_loaded": st.mesh3d_worker.is_some(),
        "mesh3d_model": st.mesh3d_worker.as_ref().map(|w| w.model_id.clone()),
        "vision_enabled": st.vision_enabled,
        "spec_enabled": st.spec_enabled,
        "spec_mode": st.spec_mode,
        "kv_cache_mode": st.ui.kv_cache_mode,
        "max_ctx": st.max_ctx,
        "max_seqs": st.ui.max_seqs,
        "arch": st.ui.arch_meta,
    }))
}

fn build_snapshot_json(st: &AppState, do_tick: bool) -> serde_json::Value {
    let active = st.metrics.requests_active.load(Ordering::Relaxed);
    let queued = st.metrics.requests_queued.load(Ordering::Relaxed);
    let prefilling = st.metrics.requests_prefilling.load(Ordering::Relaxed);
    let hw = if do_tick {
        st.ui.sample_tick(active)
    } else {
        st.ui.collect_hardware()
    };
    let (slots, image, history, requests, logs, summary) = st.ui.snapshot_parts();
    let req_ok = st.metrics.requests_ok.load(Ordering::Relaxed);
    let req_err = st.metrics.requests_err.load(Ordering::Relaxed);
    let prompt_total = st.metrics.prompt_tokens_total.load(Ordering::Relaxed);
    let gen_total = st.metrics.generated_tokens_total.load(Ordering::Relaxed);
    let spec_rounds = st.metrics.spec_rounds_total.load(Ordering::Relaxed);
    let spec_acc = st.metrics.spec_accepted_tokens_total.load(Ordering::Relaxed);
    let pc_hits = st.metrics.prefix_cache_hits_total.load(Ordering::Relaxed);
    let pc_saved = st.metrics.prefix_cache_tokens_saved_total.load(Ordering::Relaxed);
    let kv_total = st.metrics.kv_blocks_total.load(Ordering::Relaxed);
    let kv_used = st.metrics.kv_blocks_used.load(Ordering::Relaxed);
    let kv_shared = st.metrics.kv_blocks_shared.load(Ordering::Relaxed);
    let spec_avg = if spec_rounds > 0 {
        spec_acc as f64 / spec_rounds as f64
    } else {
        0.0
    };
    let mflashkv = st.ui.mflashkv_snapshot();
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "api_port": st.port,
        "ui_port": st.ui.ui_port,
        "model": {
            "name": st.model_name,
            "path": st.ui.model_path,
            "llm_loaded": !st.workers.is_empty(),
            "image_model": st.image_worker.as_ref().map(|w| w.model_id.clone()),
            "image_model_path": st.ui.image_model_path,
            "audio_model": st.audio_worker.as_ref().map(|w| w.model_id.clone()),
            "audio_model_path": st.ui.audio_model_path,
            "video_model": st.video_worker.as_ref().map(|w| w.model_id.clone()),
            "video_model_path": st.ui.video_model_path,
            "mesh3d_model": st.mesh3d_worker.as_ref().map(|w| w.model_id.clone()),
            "mesh3d_model_path": st.ui.mesh3d_model_path,
            "spec_enabled": st.spec_enabled,
            "spec_mode": st.spec_mode,
            "vision_enabled": st.vision_enabled,
            "kv_cache_mode": st.ui.kv_cache_mode,
            "kv_block_size": st.kv_block_size,
            "prefill_chunk_size": st.prefill_chunk_size,
            "max_ctx": st.max_ctx,
            "max_seqs": st.ui.max_seqs,
            "parallel_mode": st.parallel_mode,
            "gpu_count": st.gpu_ids.len(),
            "arch": st.ui.arch_meta,
        },
        "summary": summary,
        "mflashkv": mflashkv,
        "counters": {
            "requests_ok": req_ok,
            "requests_err": req_err,
            "requests_active": active,
            "requests_queued": queued,
            "requests_prefilling": prefilling,
            "prompt_tokens_total": prompt_total,
            "generated_tokens_total": gen_total,
            "spec_rounds_total": spec_rounds,
            "spec_accepted_tokens_total": spec_acc,
            "spec_avg_emit": spec_avg,
            "prefix_cache_hits_total": pc_hits,
            "prefix_cache_tokens_saved_total": pc_saved,
            "kv_blocks_total": kv_total,
            "kv_blocks_used": kv_used,
            "kv_blocks_shared": kv_shared,
        },
        "slots": slots,
        "image": image,
        "audio": st.ui.audio_snapshot(),
        "history": history,
        "requests": requests,
        "logs": logs,
        "hardware": hw,
        "settings": st.ui.get_settings(),
    })
}

async fn ui_snapshot(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(build_snapshot_json(&st, false)).into_response()
}

async fn ui_events(
    State(st): State<Arc<AppState>>,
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
            let notified = st.ui.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let payload = build_snapshot_json(&st, false);
            let phase = payload["summary"]["phase"].as_str().unwrap_or("idle");
            if tx
                .send(Ok(Event::default().event("telemetry").data(payload.to_string())))
                .is_err()
            {
                break;
            }
            let sleep_ms = match phase {
                "prefilling" | "generating" | "imaging" => 120,
                "tool_wait" => 400,
                _ => 1000,
            };
            tokio::select! {
                _ = notified => {}
                _ = tokio::time::sleep(Duration::from_millis(sleep_ms)) => {}
            }
        }
    });
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn ui_models(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let local = st.ui.scan_local_models();
    let catalog: Vec<serde_json::Value> = MODEL_REGISTRY
        .iter()
        .map(|e| {
            json!({
                "name": e.name,
                "modality": e.modality.as_str(),
                "repo": e.repo,
                "description": e.description,
                "companion_repo": e.companion_repo,
            })
        })
        .collect();
    Json(json!({
        "models_dir": st.ui.models_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "loaded": {
            "llm": if !st.workers.is_empty() {
                Some(json!({
                    "name": st.model_name,
                    "path": st.ui.model_path,
                    "arch": st.ui.arch_meta.arch_name,
                    "max_ctx": st.max_ctx,
                    "kv_cache": st.ui.kv_cache_mode,
                    "spec_mode": st.spec_mode,
                    "resident": st.ui.is_llm_resident(),
                    "loading": st.ui.is_llm_loading(),
                }))
            } else {
                None
            },
            "image": st.image_worker.as_ref().map(|w| json!({
                "name": w.model_id,
                "path": st.ui.image_model_path,
                "resident": st.ui.is_image_resident(),
                "loading": st.ui.is_image_loading(),
            })),
            "audio": st.audio_worker.as_ref().map(|w| json!({
                "name": w.model_id,
                "path": st.ui.audio_model_path,
                "sample_rate": w.cfg.sample_rate,
                "resident": st.ui.is_audio_resident(),
                "loading": st.ui.is_audio_loading(),
            })),
            "video": st.video_worker.as_ref().map(|w| json!({
                "name": w.model_id,
                "path": st.ui.video_model_path,
                "resident": st.ui.is_video_resident(),
                "loading": st.ui.is_video_loading(),
            })),
            "mesh3d": st.mesh3d_worker.as_ref().map(|w| json!({
                "name": w.model_id,
                "path": st.ui.mesh3d_model_path,
                "resident": st.ui.is_mesh3d_resident(),
                "loading": st.ui.is_mesh3d_loading(),
            })),
        },
        "local": local,
        "catalog": catalog,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct ModelTargetReq {
    target: String,
}

async fn ui_model_unload(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ModelTargetReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match req.target.as_str() {
        "llm" => {
            st.ui.request_llm_unload();
            Json(json!({"ok": true, "target": "llm", "action": "unload"})).into_response()
        }
        "image" => {
            st.ui.request_image_unload();
            Json(json!({"ok": true, "target": "image", "action": "unload"})).into_response()
        }
        "audio" => {
            st.ui.request_audio_unload();
            Json(json!({"ok": true, "target": "audio", "action": "unload"})).into_response()
        }
        "video" => {
            st.ui.request_video_unload();
            Json(json!({"ok": true, "target": "video", "action": "unload"})).into_response()
        }
        "3d" | "mesh3d" => {
            st.ui.request_mesh3d_unload();
            Json(json!({"ok": true, "target": "mesh3d", "action": "unload"})).into_response()
        }
        _ => (StatusCode::BAD_REQUEST, Json(json!({"error": "invalid target"}))).into_response(),
    }
}

async fn ui_model_load(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ModelTargetReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match req.target.as_str() {
        "llm" => {
            st.ui.request_llm_load();
            Json(json!({"ok": true, "target": "llm", "action": "load"})).into_response()
        }
        "image" => {
            st.ui.request_image_load();
            Json(json!({"ok": true, "target": "image", "action": "load"})).into_response()
        }
        "audio" => {
            st.ui.request_audio_load();
            Json(json!({"ok": true, "target": "audio", "action": "load"})).into_response()
        }
        "video" => {
            st.ui.request_video_load();
            Json(json!({"ok": true, "target": "video", "action": "load"})).into_response()
        }
        "3d" | "mesh3d" => {
            st.ui.request_mesh3d_load();
            Json(json!({"ok": true, "target": "mesh3d", "action": "load"})).into_response()
        }
        _ => (StatusCode::BAD_REQUEST, Json(json!({"error": "invalid target"}))).into_response(),
    }
}

async fn ui_get_settings(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(st.ui.get_settings()).into_response()
}

async fn ui_post_settings(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(next): Json<UiRuntimeSettings>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let saved = st.ui.update_settings(next);
    Json(json!({"ok": true, "settings": saved})).into_response()
}

async fn ui_models_unload_all(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    st.ui.request_unload_all();
    Json(json!({"ok": true, "action": "unload_all"})).into_response()
}

async fn ui_reset_settings(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let restored = st.ui.reset_settings();
    Json(json!({"ok": true, "settings": restored})).into_response()
}

async fn ui_diagnostics(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let snap = build_snapshot_json(&st, false);
    let body = serde_json::to_string_pretty(&snap).unwrap_or_else(|_| "{}".to_string());
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/json; charset=utf-8")),
            (
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("attachment; filename=\"rad-diagnostics.json\""),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        body,
    )
        .into_response()
}

async fn ui_clear_cache(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    st.ui.request_clear_cache();
    Json(json!({"ok": true})).into_response()
}

async fn ui_reset_stats(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    st.ui.reset_stats();
    Json(json!({"ok": true})).into_response()
}

pub(crate) fn spawn_ui_sampler(st: Arc<AppState>) {
    tokio::spawn(async move {
        loop {
            let active = st.metrics.requests_active.load(Ordering::Relaxed);
            let busy = active > 0 || st.ui.is_busy();
            let _ = st.ui.sample_tick(active);
            let sleep_ms = if busy { 250 } else { 1000 };
            tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
        }
    });
}

async fn ui_no_auth_mw(
    State(st): State<Arc<AppState>>,
    mut req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if st.ui_no_auth {
        if let Some(first_key) = st.api_keys.first() {
            if !req.headers().contains_key("x-api-key") && !req.headers().contains_key("authorization") {
                if let Ok(val) = HeaderValue::from_str(first_key) {
                    req.headers_mut().insert("x-api-key", val);
                }
            }
        }
    }
    next.run(req).await
}

pub(crate) fn build_ui_router(state: Arc<AppState>) -> Router {
    let mw_state = state.clone();
    Router::new()
        .route("/", get(ui_index))
        .route("/app.css", get(ui_css))
        .route("/app.js", get(ui_js))
        .route("/viewer3d.js", get(ui_viewer3d_js))
        .route("/api/ui/bootstrap", get(ui_bootstrap))
        .route("/api/ui/snapshot", get(ui_snapshot))
        .route("/api/ui/events", get(ui_events))
        .route("/api/ui/models", get(ui_models))
        .route("/api/ui/models/unload", post(ui_model_unload))
        .route("/api/ui/models/unload_all", post(ui_models_unload_all))
        .route("/api/ui/models/load", post(ui_model_load))
        .route("/api/ui/settings", get(ui_get_settings).post(ui_post_settings))
        .route("/api/ui/settings/reset", post(ui_reset_settings))
        .route("/api/ui/diagnostics", get(ui_diagnostics))
        .route("/api/ui/cache/clear", post(ui_clear_cache))
        .route("/api/ui/stats/reset", post(ui_reset_stats))
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/images/generations", post(openai_images_generations))
        .route("/v1/images/edits", post(openai_images_edits))
        .route("/v1/videos/generations", post(openai_videos_generations))
        .route("/v1/3d/generations", post(openai_3d_generations))
        .route("/v1/3d/view/:id", get(view_3d_mesh))
        .route("/v1/audio/speech", post(openai_audio_speech))
        .route("/v1/audio/generations", post(openai_audio_generations))
        .route("/view", get(comfy_view))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(mw_state, ui_no_auth_mw))
        .layer(middleware::from_fn(cors_and_req_id))
        .with_state(state)
}
