use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rad_core::weights::weightdojo::{
    codebook_name, convert_model, inspect_any, parse_codebook, parse_weight_format,
    verify_any_against_ref, WeightDojoConfig, WeightFormat,
};
use rad_core::{InklingEngine, Tokenizer};
use rad_train::{
    builtin_distill_prompts, distill_from_teacher, load_jsonl, train_lora_inkling, TeacherConfig,
    TrainConfig, TrainExample,
};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use crate::audio_api::{openai_audio_generations, openai_audio_speech, spawn_audio_worker_from_path};
use crate::handlers::{chat_completions, cors_and_req_id, health, models};
use crate::image_api::{comfy_view, openai_images_edits, openai_images_generations, ImageWorker};
use crate::mesh3d_api::{openai_3d_generations, spawn_mesh3d_worker_from_path, view_3d_mesh};
use crate::models_hub::MODEL_REGISTRY;
use crate::resolve_sibling;
use crate::types::AppState;
use crate::ui_state::UiRuntimeSettings;
use crate::video_cluster::{openai_videos_generations, spawn_video_worker_from_path};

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
    st.security.check_ui_access(headers, query_key)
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
    let llm = st.get_llm();
    Json(json!({
        "engine": "rad",
        "version": env!("CARGO_PKG_VERSION"),
        "api_port": st.port,
        "ui_port": st.ui.ui_port,
        "auth_required": st.security.ui_auth_required(),
        "ui_password_set": st.security.has_ui_password(),
        "require_api_key": st.security.require_api_key(),
        "model_name": llm.model_name,
        "llm_loaded": !llm.workers.is_empty(),
        "image_model": st.get_image_worker().map(|w| w.model_id.clone()),
        "audio_model": st.get_audio_worker().map(|w| w.model_id.clone()),
        "video_loaded": st.get_video_worker().is_some(),
        "video_model": st.get_video_worker().map(|w| w.model_id.clone()),
        "mesh3d_loaded": st.get_mesh3d_worker().is_some(),
        "mesh3d_model": st.get_mesh3d_worker().map(|w| w.model_id.clone()),
        "decision_model": st.get_decision_engine().map(|d| d.model_id.clone()),
        "vision_enabled": llm.vision_enabled,
        "spec_enabled": llm.spec_enabled,
        "spec_mode": llm.spec_mode,
        "kv_cache_mode": st.ui.kv_cache_mode,
        "max_ctx": llm.max_ctx,
        "max_seqs": st.ui.max_seqs,
        "arch": st.ui.get_arch_meta(),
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
    let mut hw_val = serde_json::to_value(&hw).unwrap_or_else(|_| json!({}));
    let peers_env = std::env::var("RAD_CLUSTER_PEERS").unwrap_or_default();
    let peer_list: Vec<String> = peers_env
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let tt_devs = rad_tenstorrent::discover_devices();
    let tt_multi = tt_devs.len() >= 2;
    let tt_mesh_active = rad_tenstorrent::resident::mesh_is_tp2_active();
    let tt_active_channels: usize = tt_devs.iter().map(|d| d.active_eth_channels()).max().unwrap_or(0);
    let tt_retrains: u32 = tt_devs.iter().map(|d| d.eth_retrains()).sum();
    let tt_fabric_up = tt_mesh_active || tt_active_channels > 0;
    let tt_link_badge = if tt_multi {
        if tt_fabric_up {
            "800G QSFP-DD TT-Fabric"
        } else if st.parallel_mode == "data-parallel" {
            "DP=2"
        } else {
            "800G Unlinked"
        }
    } else if st.parallel_mode == "data-parallel" && st.gpu_ids.len() > 1 {
        "DP=2"
    } else {
        "Local P2P / Multi-GPU"
    };
    if st.gpu_ids.len() > 1 || !peer_list.is_empty() || tt_multi {
        let mut nodes = Vec::new();
        for (i, g) in hw.gpus.iter().enumerate() {
            let is_tt = g.vendor.eq_ignore_ascii_case("Tenstorrent");
            let node_link_speed = if is_tt && tt_multi {
                if tt_fabric_up {
                    let ch = g.eth_active_channels.unwrap_or(tt_active_channels).max(2);
                    format!("800G ({}x400G)", ch)
                } else if st.parallel_mode == "data-parallel" {
                    "DP=2".to_string()
                } else {
                    "800G Unlinked".to_string()
                }
            } else {
                st.parallel_mode.to_string()
            };
            nodes.push(json!({
                "rank": i,
                "role": if i == 0 { "master" } else if is_tt { "tt_mesh_peer" } else { "local_gpu" },
                "host": "local",
                "card": g.card,
                "gpu_name": g.name,
                "vendor": g.vendor,
                "vram_used_bytes": g.vram_used_bytes,
                "vram_total_bytes": g.vram_total_bytes,
                "l1_used_bytes": g.l1_used_bytes,
                "l1_total_bytes": g.l1_total_bytes,
                "worker_tensix_cores": g.worker_tensix_cores,
                "gpu_util_pct": g.gpu_util_pct,
                "temp_c": g.temp_c,
                "power_w": g.power_w,
                "sclk_mhz": g.sclk_mhz,
                "eth_active_channels": g.eth_active_channels,
                "eth_retrains": g.eth_retrains,
                "status": "online",
                "interconnect": if is_tt && tt_multi { tt_link_badge } else { st.parallel_mode },
                "link_speed": node_link_speed,
                "link_badge": if is_tt && tt_multi { tt_link_badge } else { st.parallel_mode },
            }));
        }
        for (pi, peer) in peer_list.iter().enumerate() {
            nodes.push(json!({
                "rank": hw.gpus.len() + pi,
                "role": "peer",
                "host": peer,
                "gpu_name": "Remote RAD Peer",
                "vram_used_bytes": 0,
                "vram_total_bytes": 0,
                "gpu_util_pct": 0.0,
                "temp_c": serde_json::Value::Null,
                "power_w": serde_json::Value::Null,
                "status": "connected",
                "interconnect": "RAD Cluster",
            }));
        }
        let combined_vram_used: u64 = hw.gpus.iter().map(|g| g.vram_used_bytes).sum();
        let combined_vram_total: u64 = hw.gpus.iter().map(|g| g.vram_total_bytes).sum();
        let combined_l1_used: u64 = hw.gpus.iter().filter_map(|g| g.l1_used_bytes).sum();
        let combined_l1_total: u64 = hw.gpus.iter().filter_map(|g| g.l1_total_bytes).sum();
        let topology_str = if tt_multi {
            if tt_fabric_up {
                format!("1x2 Blackhole Mesh TP=2 ({} devices)", nodes.len())
            } else if st.parallel_mode == "data-parallel" {
                format!("2x Blackhole DP=2 ({} devices)", nodes.len())
            } else {
                format!("2x Blackhole ({} devices · 800G Unlinked)", nodes.len())
            }
        } else {
            format!("{} ({} devices)", st.parallel_mode, nodes.len())
        };
        let interconnect_str = if !peer_list.is_empty() {
            "RAD Cluster Network"
        } else {
            tt_link_badge
        };
        if let Some(obj) = hw_val.as_object_mut() {
            obj.insert(
                "cluster".to_string(),
                json!({
                    "enabled": true,
                    "world_size": nodes.len(),
                    "topology": topology_str,
                    "interconnect": interconnect_str,
                    "link_badge": tt_link_badge,
                    "active_channels": tt_active_channels,
                    "retrains": tt_retrains,
                    "fabric_active": tt_fabric_up,
                    "combined_vram_used_bytes": combined_vram_used,
                    "combined_vram_total_bytes": combined_vram_total,
                    "combined_l1_used_bytes": combined_l1_used,
                    "combined_l1_total_bytes": combined_l1_total,
                    "nodes": nodes,
                }),
            );
        }
    }
    let llm = st.get_llm();
    let tls_port = st.ui.ui_tls_port.load(std::sync::atomic::Ordering::Relaxed);
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "api_port": st.port,
        "ui_port": st.ui.ui_port,
        "ui_tls_port": if tls_port > 0 { Some(tls_port) } else { None::<u16> },
        "model": {
            "name": llm.model_name,
            "path": st.ui.active_llm_path(),
            "llm_loaded": !llm.workers.is_empty(),
            "drafter_path": llm.drafter_path,
            "image_model": st.get_image_worker().map(|w| w.model_id.clone()),
            "image_model_path": st.ui.active_model_path("image"),
            "audio_model": st.get_audio_worker().map(|w| w.model_id.clone()),
            "audio_model_path": st.ui.active_model_path("audio"),
            "video_model": st.get_video_worker().map(|w| w.model_id.clone()),
            "video_model_path": st.ui.active_model_path("video"),
            "mesh3d_model": st.get_mesh3d_worker().map(|w| w.model_id.clone()),
            "mesh3d_model_path": st.ui.active_model_path("mesh3d"),
            "spec_enabled": llm.spec_enabled,
            "spec_mode": llm.spec_mode,
            "vision_enabled": llm.vision_enabled,
            "kv_cache_mode": st.ui.kv_cache_mode,
            "kv_block_size": st.kv_block_size,
            "prefill_chunk_size": st.prefill_chunk_size,
            "max_ctx": llm.max_ctx,
            "max_seqs": st.ui.max_seqs,
            "parallel_mode": st.parallel_mode,
            "gpu_count": st.gpu_ids.len(),
            "arch": st.ui.get_arch_meta(),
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
        "hardware": hw_val,
        "settings": st.ui.get_settings(),
        "security": st.security.snapshot_json(),
        "fleet": st.fleet.snapshot_json(),
        "update": st.updater.snapshot_json(),
        "hf": st.hf.snapshot_json(),
        "dojo_jobs": st.ui.list_dojo_jobs(),
        "train_jobs": st.ui.list_train_jobs(),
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
            let role = if e.modality.as_str() == "audio" {
                Some(crate::ui_state::classify_audio_role(Path::new(e.name), &e.name.to_ascii_lowercase()))
            } else {
                None
            };
            let dest_subdir = if e.repo.eq_ignore_ascii_case("apple/dStreamer") {
                "dstreamer"
            } else {
                e.name
            };
            json!({
                "name": e.name,
                "aliases": e.aliases,
                "modality": e.modality.as_str(),
                "audio_role": role,
                "repo": e.repo,
                "files": e.files,
                "primary_file": e.primary_file,
                "dest_subdir": dest_subdir,
                "description": e.description,
                "companion_repo": e.companion_repo,
            })
        })
        .collect();
    let llm = st.get_llm();
    let arch_meta = st.ui.get_arch_meta();
    let storage = st.ui.storage_info(&local);
    let cur_dir = st.ui.get_models_dir();
    Json(json!({
        "models_dir": cur_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "hf_cache_dir": rad_http::default_hf_cache_dir().to_string_lossy(),
        "storage": storage,
        "loaded": {
            "llm": if !llm.workers.is_empty() {
                Some(json!({
                    "name": llm.model_name,
                    "path": st.ui.active_llm_path(),
                    "drafter_path": llm.drafter_path,
                    "arch": arch_meta.arch_name,
                    "max_ctx": llm.max_ctx,
                    "kv_cache": st.ui.kv_cache_mode,
                    "spec_mode": llm.spec_mode,
                    "vision": llm.vision_enabled,
                    "resident": st.ui.is_llm_resident(),
                    "loading": st.ui.is_llm_loading(),
                }))
            } else {
                None
            },
            "image": st.get_image_worker().map(|w| json!({
                "name": w.model_id,
                "path": st.ui.active_model_path("image"),
                "resident": st.ui.is_image_resident(),
                "loading": st.ui.is_image_loading(),
            })),
            "audio": st.get_audio_worker().map(|w| {
                let mut voices: Vec<String> = w.cfg.voices.keys().cloned().collect();
                voices.sort();
                let mut languages: Vec<String> = w.cfg.languages.keys().cloned().collect();
                languages.sort();
                let role = crate::ui_state::audio_role_for_arch(w.arch, w.cfg.modality);
                let default_voice = if !w.cfg.default_voice.is_empty() && voices.iter().any(|v| v == &w.cfg.default_voice) {
                    w.cfg.default_voice.clone()
                } else {
                    voices.first().cloned().unwrap_or_default()
                };
                json!({
                    "name": w.model_id,
                    "path": st.ui.active_model_path("audio"),
                    "sample_rate": w.cfg.sample_rate,
                    "audio_role": role,
                    "voices": voices,
                    "default_voice": default_voice,
                    "languages": languages,
                    "supports_voice_clone": matches!(w.arch, rad_audio::AudioArch::Haru4B | rad_audio::AudioArch::VoxCpm2 | rad_audio::AudioArch::Qwen3Tts),
                    "resident": st.ui.is_audio_resident(),
                    "loading": st.ui.is_audio_loading(),
                })
            }),
            "video": st.get_video_worker().map(|w| json!({
                "name": w.model_id,
                "path": st.ui.active_model_path("video"),
                "resident": st.ui.is_video_resident(),
                "loading": st.ui.is_video_loading(),
            })),
            "mesh3d": st.get_mesh3d_worker().map(|w| json!({
                "name": w.model_id,
                "path": st.ui.active_model_path("mesh3d"),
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

#[derive(Deserialize)]
struct ModelSwitchReq {
    target: String,
    path: String,
    #[serde(default = "default_true")]
    unload_others: bool,
    #[serde(default)]
    model_name: Option<String>,
    #[serde(default)]
    drafter_path: Option<String>,
    #[serde(default)]
    max_ctx: Option<usize>,
}

#[derive(Deserialize)]
struct ModelAliasReq {
    model_name: String,
}

async fn ui_model_alias(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ModelAliasReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let clean = req.model_name.trim().to_string();
    if clean.is_empty() || clean.len() > 128 {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "alias must be 1..128 characters"}))).into_response();
    }
    let saved = st.set_model_alias(clean);
    st.ui.push_log("info", "memory", format!("Renamed active LLM alias to {saved}"));
    Json(json!({"ok": true, "model_name": saved})).into_response()
}

#[derive(Deserialize)]
struct ModelsDirReq {
    #[serde(default)]
    path: String,
    #[serde(default)]
    use_hf_cache: bool,
}

#[derive(Deserialize)]
struct ModelDeleteReq {
    path: String,
}

async fn ui_models_set_dir(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ModelsDirReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let next_dir = if req.use_hf_cache {
        rad_http::default_hf_cache_dir()
    } else {
        let t = req.path.trim();
        if t.is_empty() {
            return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "directory path is required"}))).into_response();
        }
        rad_http::expand_tilde_path(t)
    };
    match st.ui.set_models_dir(next_dir) {
        Ok(saved) => {
            st.hf.set_models_dir(saved.clone());
            let local = st.ui.scan_local_models();
            let storage = st.ui.storage_info(&local);
            Json(json!({
                "ok": true,
                "models_dir": saved.to_string_lossy(),
                "hf_cache_dir": rad_http::default_hf_cache_dir().to_string_lossy(),
                "storage": storage,
                "local": local,
                "hf": st.hf.snapshot_json(),
            }))
            .into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_models_delete(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ModelDeleteReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let target = match validate_local_model_path(&st, &req.path) {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    };
    let Some(root_raw) = st.ui.get_models_dir() else {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "models directory is not configured"}))).into_response();
    };
    let Ok(root_c) = std::fs::canonicalize(&root_raw) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "models directory unavailable"}))).into_response();
    };
    if !target.starts_with(&root_c) || target == root_c {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "refusing to delete path outside models directory"}))).into_response();
    }
    let mut del_path = target.clone();
    if let Ok(rel) = target.strip_prefix(&root_c) {
        if let Some(first_comp) = rel.components().next() {
            let first_s = first_comp.as_os_str().to_string_lossy();
            if first_s.starts_with("models--") {
                del_path = root_c.join(first_comp.as_os_str());
            }
        }
    }
    for cur in [
        st.ui.active_model_path("llm"),
        st.ui.active_model_path("image"),
        st.ui.active_model_path("audio"),
        st.ui.active_model_path("video"),
        st.ui.active_model_path("mesh3d"),
    ]
    .into_iter()
    .flatten()
    {
        if let Ok(cur_c) = std::fs::canonicalize(&cur) {
            if cur_c.starts_with(&del_path) || del_path.starts_with(&cur_c) {
                return (
                    StatusCode::CONFLICT,
                    Json(json!({"ok": false, "error": "cannot delete an active model — unload or switch away first"})),
                )
                    .into_response();
            }
        }
    }
    let del_clone = del_path.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(), String> {
        if del_clone.is_dir() {
            std::fs::remove_dir_all(&del_clone).map_err(|e| format!("failed to delete directory: {e}"))
        } else {
            std::fs::remove_file(&del_clone).map_err(|e| format!("failed to delete file: {e}"))
        }
    })
    .await;
    match res {
        Ok(Ok(())) => {
            st.ui.push_log("warn", "models", format!("Deleted local model {}", del_path.display()));
            let local = st.ui.scan_local_models();
            let storage = st.ui.storage_info(&local);
            Json(json!({
                "ok": true,
                "deleted_path": del_path.to_string_lossy(),
                "storage": storage,
                "local": local,
            }))
            .into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

fn validate_local_model_path(st: &AppState, raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("missing model path".to_string());
    }
    let candidate = PathBuf::from(trimmed);
    if !candidate.exists() {
        return Err(format!("model path does not exist: {trimmed}"));
    }
    let canon = std::fs::canonicalize(&candidate).map_err(|e| format!("invalid path: {e}"))?;
    let mut allowed = false;
    if let Some(root) = st.ui.get_models_dir() {
        if let Ok(root_c) = std::fs::canonicalize(&root) {
            if canon.starts_with(&root_c) {
                allowed = true;
            }
        }
    }
    if !allowed {
        for item in st.ui.scan_local_models() {
            if let Ok(item_c) = std::fs::canonicalize(&item.path) {
                if item_c == canon {
                    allowed = true;
                    break;
                }
            }
        }
    }
    if !allowed {
        for cur in [
            st.ui.active_model_path("llm"),
            st.ui.active_model_path("image"),
            st.ui.active_model_path("audio"),
            st.ui.active_model_path("video"),
            st.ui.active_model_path("mesh3d"),
        ]
        .into_iter()
        .flatten()
        {
            if let Ok(cur_c) = std::fs::canonicalize(&cur) {
                if cur_c == canon {
                    allowed = true;
                    break;
                }
            }
        }
    }
    if !allowed {
        return Err("model path is outside configured models directory".to_string());
    }
    Ok(canon)
}

async fn ui_model_switch(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ModelSwitchReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let _switch_guard = st.switch_lock.lock().await;
    let target_norm = match req.target.to_ascii_lowercase().as_str() {
        "llm" => "llm",
        "image" => "image",
        "audio" => "audio",
        "video" => "video",
        "3d" | "mesh3d" => "mesh3d",
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"ok": false, "error": "unsupported switch target (use llm, image, audio, video, or mesh3d)"})),
            )
                .into_response();
        }
    };
    let model_path = match validate_local_model_path(&st, &req.path) {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    };
    let validated_drafter = match req.drafter_path.as_deref().map(|s| s.trim()) {
        None | Some("") => None,
        Some("auto") | Some("auto:dstreamer") => Some("auto".to_string()),
        Some("auto:dflash2") => Some("auto:dflash2".to_string()),
        Some("none") | Some("off") => Some("none".to_string()),
        Some(raw_d) => {
            let (prefix, inner) = if let Some(rest) = raw_d.strip_prefix("dstreamer:") {
                ("dstreamer:", rest.trim())
            } else {
                ("", raw_d)
            };
            match validate_local_model_path(&st, inner) {
                Ok(dp) => Some(format!("{prefix}{}", dp.to_string_lossy())),
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": format!("drafter: {e}")}))).into_response(),
            }
        }
    };
    let alias_override = req.model_name.clone();
    let ctx_override = req.max_ctx;
    let unload_others = req.unload_others;
    let st_bg = st.clone();
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<(String, String)> {
        st_bg.ui.set_vram_swap(true);
        let path_str = model_path.to_string_lossy().into_owned();
        if unload_others {
            st_bg.ui.request_unload_all();
            st_bg.ui.wait_for_vram_clear(6000);
        }
        match target_norm {
            "llm" => {
                let prev_llm = st_bg.get_llm();
                let eff_ctx = ctx_override.unwrap_or(prev_llm.max_ctx).clamp(2048, 1_048_576);
                let eff_seqs = prev_llm.max_seqs.max(1);
                if !prev_llm.workers.is_empty() {
                    st_bg.clear_llm_workers();
                    drop(prev_llm);
                    st_bg.ui.wait_for_vram_clear(6000);
                    std::thread::sleep(Duration::from_millis(250));
                }
                let _ = st_bg.ui.take_llm_unload();
                let _ = st_bg.ui.take_llm_load();
                let (next_llm, arch_meta) = crate::spawn_llm_runtime_from_path(
                    model_path,
                    alias_override,
                    validated_drafter,
                    eff_ctx,
                    eff_seqs,
                    &st_bg.gpu_ids,
                    st_bg.prefer_q4,
                    st_bg.use_spec,
                    st_bg.ubtree_nodes,
                    st_bg.mtp_depth,
                    st_bg.prefill_chunk_size,
                    st_bg.metrics.clone(),
                    st_bg.ui.clone(),
                )?;
                let id = next_llm.model_name.clone();
                let final_path = next_llm.model_path.clone();
                let next_drafter = next_llm.drafter_path.clone();
                let spec_m = next_llm.spec_mode;
                st_bg.set_llm(next_llm);
                st_bg.ui.set_active_drafter_path(next_drafter);
                st_bg.ui.set_llm_meta(final_path.clone(), arch_meta, eff_ctx, spec_m);
                st_bg.ui.push_log("info", "memory", format!("Switched active LLM to {id} (ctx={eff_ctx}, spec={spec_m})"));
                Ok((id, final_path))
            }
            "image" => {
                if st_bg.get_image_worker().is_some() {
                    st_bg.set_image_worker(None);
                    std::thread::sleep(Duration::from_millis(180));
                }
                let _ = st_bg.ui.take_image_unload();
                let _ = st_bg.ui.take_image_load();
                let w = ImageWorker::spawn_from_path(
                    model_path,
                    st_bg.prefer_q4,
                    st_bg.ui.get_models_dir(),
                    st_bg.ui.clone(),
                    false,
                )?;
                let id = w.model_id.clone();
                st_bg.set_image_worker(Some(w));
                st_bg.ui.set_active_model_path("image", Some(path_str.clone()));
                st_bg.ui.push_log("info", "memory", format!("Switched active image model to {id}"));
                Ok((id, path_str))
            }
            "audio" => {
                if let Some(old_w) = st_bg.get_audio_worker() {
                    let old_exited = old_w.exited.clone();
                    st_bg.set_audio_worker(None);
                    drop(old_w);
                    let wait_t0 = Instant::now();
                    while !old_exited.load(Ordering::SeqCst) && wait_t0.elapsed() < Duration::from_secs(15) {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    std::thread::sleep(Duration::from_millis(80));
                }
                let _ = st_bg.ui.take_audio_unload();
                let _ = st_bg.ui.take_audio_load();
                let w = spawn_audio_worker_from_path(model_path, st_bg.ui.clone(), false, !unload_others)?;
                let id = w.model_id.clone();
                st_bg.set_audio_worker(Some(w));
                st_bg.ui.set_active_model_path("audio", Some(path_str.clone()));
                st_bg.ui.push_log("info", "memory", format!("Switched active audio model to {id}"));
                Ok((id, path_str))
            }
            "video" => {
                if st_bg.get_video_worker().is_some() {
                    st_bg.set_video_worker(None);
                    std::thread::sleep(Duration::from_millis(180));
                }
                let _ = st_bg.ui.take_video_unload();
                let _ = st_bg.ui.take_video_load();
                let w = spawn_video_worker_from_path(model_path, st_bg.prefer_q4, st_bg.ui.clone(), false)?;
                let id = w.model_id.clone();
                st_bg.set_video_worker(Some(w));
                st_bg.ui.set_active_model_path("video", Some(path_str.clone()));
                st_bg.ui.push_log("info", "memory", format!("Switched active video model to {id}"));
                Ok((id, path_str))
            }
            "mesh3d" => {
                if st_bg.get_mesh3d_worker().is_some() {
                    st_bg.set_mesh3d_worker(None);
                    std::thread::sleep(Duration::from_millis(180));
                }
                let _ = st_bg.ui.take_mesh3d_unload();
                let _ = st_bg.ui.take_mesh3d_load();
                let w = spawn_mesh3d_worker_from_path(
                    model_path,
                    None,
                    None,
                    st_bg.prefer_q4,
                    st_bg.ui.clone(),
                    false,
                )?;
                let id = w.model_id.clone();
                st_bg.set_mesh3d_worker(Some(w));
                st_bg.ui.set_active_model_path("mesh3d", Some(path_str.clone()));
                st_bg.ui.push_log("info", "memory", format!("Switched active 3D model to {id}"));
                Ok((id, path_str))
            }
            _ => anyhow::bail!("unsupported target"),
        }
    })
    .await;
    match res {
        Ok(Ok((model_id, path))) => Json(json!({
            "ok": true,
            "target": target_norm,
            "model_id": model_id,
            "path": path,
            "resident": true,
        }))
        .into_response(),
        Ok(Err(e)) => {
            st.ui.push_log("error", "memory", format!("Model switch ({target_norm}) failed: {e:#}"));
            (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": format!("{e:#}")}))).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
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

#[derive(Deserialize)]
struct DojoInspectReq {
    path: String,
}

#[derive(Deserialize)]
struct DojoConvertReq {
    input: String,
    output: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    codebook: Option<String>,
    #[serde(default)]
    bits: Option<f32>,
    #[serde(default)]
    expert_bits: Option<f32>,
    #[serde(default)]
    dense_bits: Option<f32>,
    #[serde(default)]
    head_bits: Option<f32>,
    #[serde(default)]
    beam: Option<usize>,
    #[serde(default)]
    adaptive_eb: Option<bool>,
    #[serde(default)]
    expert_format: Option<String>,
    #[serde(default)]
    dense_format: Option<String>,
    #[serde(default)]
    head_format: Option<String>,
    #[serde(default)]
    embd_format: Option<String>,
    #[serde(default)]
    overlay_path: Option<String>,
    #[serde(default)]
    only_overlay: Option<bool>,
    #[serde(default)]
    keep_names: Option<bool>,
    #[serde(default)]
    threads: Option<usize>,
}

#[derive(Deserialize)]
struct DojoVerifyReq {
    ref_path: String,
    quant_path: String,
    #[serde(default)]
    max_tensors: Option<usize>,
}

async fn ui_dojo_inspect(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<DojoInspectReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let path_str = req.path.trim().to_string();
    if path_str.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "missing model path"}))).into_response();
    }
    let res = tokio::task::spawn_blocking(move || inspect_any(Path::new(&path_str))).await;
    match res {
        Ok(Ok(rep)) => Json(json!({
            "ok": true,
            "report": {
                "container": rep.container,
                "architecture": rep.architecture,
                "total_tensors": rep.total_tensors,
                "total_bytes": rep.total_bytes,
                "dtype_hist": rep.dtype_hist,
                "categories": rep.categories,
                "exl3_matrices": rep.exl3_matrices,
                "codebooks": rep.codebooks,
                "bpw_hist": rep.bpw_hist,
            }
        }))
        .into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_dojo_convert(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<DojoConvertReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let inp_s = req.input.trim().to_string();
    let out_s = req.output.trim().to_string();
    if inp_s.is_empty() || out_s.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "input and output paths are required"}))).into_response();
    }
    let mut cfg = WeightDojoConfig::default();
    if let Some(ref fmt) = req.format {
        if !fmt.trim().is_empty() {
            match parse_weight_format(fmt.trim()) {
                Ok(f) => cfg.format = f,
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e}")}))).into_response(),
            }
        }
    } else if out_s.to_ascii_lowercase().ends_with(".gguf") {
        cfg.format = WeightFormat::GgufQ4KM;
    }
    if let Some(ref cb) = req.codebook {
        if !cb.trim().is_empty() {
            match parse_codebook(cb.trim()) {
                Ok(c) => cfg.codebook = c,
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e}")}))).into_response(),
            }
        }
    }
    if let Some(b) = req.bits {
        cfg.default_bits = b;
    }
    cfg.expert_bits = req.expert_bits;
    cfg.dense_bits = req.dense_bits;
    cfg.head_bits = req.head_bits;
    if let Some(bw) = req.beam {
        cfg.beam_width = bw.clamp(8, 1024);
    }
    if let Some(ae) = req.adaptive_eb {
        cfg.adaptive_eb = ae;
    }
    if let Some(ref s) = req.expert_format {
        if !s.trim().is_empty() {
            match parse_weight_format(s.trim()) {
                Ok(f) => cfg.expert_format = Some(f),
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e}")}))).into_response(),
            }
        }
    }
    if let Some(ref s) = req.dense_format {
        if !s.trim().is_empty() {
            match parse_weight_format(s.trim()) {
                Ok(f) => cfg.dense_format = Some(f),
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e}")}))).into_response(),
            }
        }
    }
    if let Some(ref s) = req.head_format {
        if !s.trim().is_empty() {
            match parse_weight_format(s.trim()) {
                Ok(f) => cfg.head_format = Some(f),
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e}")}))).into_response(),
            }
        }
    }
    if let Some(ref s) = req.embd_format {
        if !s.trim().is_empty() {
            match parse_weight_format(s.trim()) {
                Ok(f) => cfg.embd_format = Some(f),
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{e}")}))).into_response(),
            }
        }
    }
    if let Some(ref ov) = req.overlay_path {
        if !ov.trim().is_empty() {
            cfg.overlay_path = Some(PathBuf::from(ov.trim()));
        }
    }
    if let Some(oo) = req.only_overlay {
        cfg.only_overlay = oo;
    }
    if let Some(kn) = req.keep_names {
        cfg.keep_names = kn;
    }
    if let Some(th) = req.threads {
        if th > 0 {
            cfg.threads = th.clamp(1, 64);
        }
    }
    let fmt_name = cfg.format.name().to_string();
    let cb_name = if cfg.format == WeightFormat::Exl3 {
        codebook_name(cfg.codebook).to_string()
    } else {
        "-".to_string()
    };
    let job = st.ui.start_dojo_job("convert", inp_s.clone(), out_s.clone(), fmt_name, cb_name);
    let job_id = job.id.clone();
    let st_bg = st.clone();
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        match convert_model(Path::new(&inp_s), Path::new(&out_s), &cfg) {
            Ok(stats) => {
                let val = serde_json::to_value(&stats).ok();
                st_bg.ui.finish_dojo_job(&job_id, t0.elapsed().as_secs_f64(), val, None);
            }
            Err(e) => {
                st_bg.ui.finish_dojo_job(&job_id, t0.elapsed().as_secs_f64(), None, Some(format!("{e}")));
            }
        }
    });
    Json(json!({"ok": true, "job": job})).into_response()
}

async fn ui_dojo_verify(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<DojoVerifyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let ref_s = req.ref_path.trim().to_string();
    let quant_s = req.quant_path.trim().to_string();
    if ref_s.is_empty() || quant_s.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "ref_path and quant_path are required"}))).into_response();
    }
    let max_t = req.max_tensors.unwrap_or(0);
    let job = st.ui.start_dojo_job("verify", ref_s.clone(), quant_s.clone(), "verify".to_string(), "-".to_string());
    let job_id = job.id.clone();
    let st_bg = st.clone();
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        match verify_any_against_ref(Path::new(&ref_s), Path::new(&quant_s), max_t) {
            Ok(rep) => {
                let val = serde_json::to_value(&rep).ok();
                st_bg.ui.finish_dojo_job(&job_id, t0.elapsed().as_secs_f64(), val, None);
            }
            Err(e) => {
                st_bg.ui.finish_dojo_job(&job_id, t0.elapsed().as_secs_f64(), None, Some(format!("{e}")));
            }
        }
    });
    Json(json!({"ok": true, "job": job})).into_response()
}

async fn ui_dojo_jobs(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(json!({"jobs": st.ui.list_dojo_jobs()})).into_response()
}

#[derive(Deserialize)]
struct TrainLoraReq {
    model: String,
    #[serde(default)]
    tokenizer: Option<String>,
    #[serde(default)]
    dataset_path: Option<String>,
    #[serde(default)]
    inline_jsonl: Option<String>,
    output: String,
    #[serde(default)]
    rank: Option<usize>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    epochs: Option<usize>,
    #[serde(default)]
    lr: Option<f32>,
    #[serde(default)]
    max_seq_len: Option<usize>,
    #[serde(default)]
    ctx: Option<usize>,
}

#[derive(Deserialize)]
struct TrainDistillReq {
    endpoint: String,
    model: String,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    prompts_path: Option<String>,
    #[serde(default)]
    inline_prompts: Option<String>,
    output: String,
    #[serde(default)]
    concurrency: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    limit: Option<usize>,
}

async fn ui_train_lora(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<TrainLoraReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let model_s = req.model.trim().to_string();
    let out_s = req.output.trim().to_string();
    if model_s.is_empty() || out_s.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "model and output paths are required"}))).into_response();
    }
    let ds_path = req.dataset_path.as_deref().map(|s| s.trim().to_string()).unwrap_or_default();
    let inline_s = req.inline_jsonl.as_deref().map(|s| s.trim().to_string()).unwrap_or_default();
    if ds_path.is_empty() && inline_s.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "provide dataset_path or inline_jsonl"}))).into_response();
    }
    let mut cfg = TrainConfig::default();
    if let Some(r) = req.rank {
        cfg.rank = r.clamp(4, 128);
    }
    if let Some(a) = req.alpha {
        cfg.alpha = a.clamp(1.0, 256.0);
    }
    if let Some(ep) = req.epochs {
        cfg.epochs = ep.clamp(1, 200);
    }
    if let Some(lr) = req.lr {
        cfg.lr = lr.clamp(1e-6, 1.0);
    }
    if let Some(msl) = req.max_seq_len {
        cfg.max_seq_len = msl.clamp(64, 8192);
    }
    cfg.base_model_name = Path::new(&model_s)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("rad")
        .to_string();
    let ctx = req.ctx.unwrap_or(4096).clamp(512, 32768);
    let tok_opt = req.tokenizer.clone().filter(|s| !s.trim().is_empty());
    let ds_label = if !ds_path.is_empty() {
        ds_path.clone()
    } else {
        "inline JSONL".to_string()
    };
    let job = st.ui.start_train_job(
        "lora",
        model_s.clone(),
        ds_label,
        out_s.clone(),
        cfg.rank,
        cfg.alpha,
        cfg.epochs,
        cfg.lr,
    );
    let job_id = job.id.clone();
    let st_bg = st.clone();
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let res: anyhow::Result<serde_json::Value> = (|| {
            let tok_p = tok_opt
                .or_else(|| resolve_sibling(&model_s, &["tokenizer.json", "tokenizer-compat/tokenizer.json"]))
                .ok_or_else(|| anyhow::anyhow!("tokenizer.json not found next to model; specify tokenizer path"))?;
            let examples: Vec<TrainExample> = if !ds_path.is_empty() {
                load_jsonl(Path::new(&ds_path))?
            } else {
                let mut exs = Vec::new();
                for line in inline_s.lines() {
                    let t = line.trim();
                    if t.is_empty() {
                        continue;
                    }
                    exs.push(serde_json::from_str::<TrainExample>(t)?);
                }
                if exs.is_empty() {
                    return Err(anyhow::anyhow!("inline_jsonl contained no valid examples"));
                }
                exs
            };
            let tokenizer = Tokenizer::from_file(&tok_p).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut engine = InklingEngine::load_multi(Path::new(&model_s), ctx, 1)?;
            let (_, rep) = train_lora_inkling(&mut engine, &tokenizer, &examples, &cfg, Path::new(&out_s))?;
            Ok(serde_json::to_value(&rep)?)
        })();
        match res {
            Ok(val) => st_bg.ui.finish_train_job(&job_id, t0.elapsed().as_secs_f64(), Some(val), None),
            Err(e) => st_bg.ui.finish_train_job(&job_id, t0.elapsed().as_secs_f64(), None, Some(format!("{e}"))),
        }
    });
    Json(json!({"ok": true, "job": job})).into_response()
}

async fn ui_train_distill(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<TrainDistillReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let ep_s = req.endpoint.trim().to_string();
    let model_s = req.model.trim().to_string();
    let out_s = req.output.trim().to_string();
    if ep_s.is_empty() || model_s.is_empty() || out_s.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "endpoint, model, and output are required"}))).into_response();
    }
    let mut cfg = TeacherConfig::default();
    cfg.endpoint = ep_s.clone();
    cfg.model = model_s.clone();
    cfg.api_key = req
        .api_key
        .filter(|s| !s.trim().is_empty())
        .or_else(|| st.security.first_active_key());
    if let Some(c) = req.concurrency {
        cfg.concurrency = c.clamp(1, 32);
    }
    if let Some(mt) = req.max_tokens {
        cfg.max_tokens = mt.clamp(16, 8192);
    }
    if let Some(temp) = req.temperature {
        cfg.temperature = temp.clamp(0.0, 2.0);
    }
    if let Some(th) = req.enable_thinking {
        cfg.enable_thinking = th;
    }
    let prompts_path = req.prompts_path.clone().filter(|s| !s.trim().is_empty());
    let inline_prompts = req.inline_prompts.clone().filter(|s| !s.trim().is_empty());
    let limit = req.limit;
    let src_label = prompts_path
        .clone()
        .unwrap_or_else(|| if inline_prompts.is_some() { "inline prompts".to_string() } else { "builtin prompts".to_string() });
    let job = st.ui.start_train_job("distill", model_s, src_label, out_s.clone(), 0, 0.0, 0, 0.0);
    let job_id = job.id.clone();
    let st_bg = st.clone();
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let res: anyhow::Result<serde_json::Value> = (|| {
            let mut prompts = if let Some(ref pf) = prompts_path {
                let text = std::fs::read_to_string(pf)?;
                text.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect::<Vec<_>>()
            } else if let Some(ref ip) = inline_prompts {
                ip.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect::<Vec<_>>()
            } else {
                builtin_distill_prompts()
            };
            if let Some(lim) = limit {
                if lim > 0 {
                    prompts.truncate(lim);
                }
            }
            let (_, stats) = distill_from_teacher(&cfg, &prompts, Path::new(&out_s))?;
            Ok(json!({
                "total_prompts": stats.total_prompts,
                "succeeded": stats.succeeded,
                "total_chars": stats.total_chars,
                "elapsed_secs": stats.elapsed_secs,
                "avg_latency_ms": stats.avg_latency_ms,
                "output": out_s,
            }))
        })();
        match res {
            Ok(val) => st_bg.ui.finish_train_job(&job_id, t0.elapsed().as_secs_f64(), Some(val), None),
            Err(e) => st_bg.ui.finish_train_job(&job_id, t0.elapsed().as_secs_f64(), None, Some(format!("{e}"))),
        }
    });
    Json(json!({"ok": true, "job": job})).into_response()
}

async fn ui_train_jobs(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(json!({
        "jobs": st.ui.list_train_jobs(),
        "loras": st.ui.scan_local_loras(),
    }))
    .into_response()
}

pub(crate) fn spawn_ui_sampler(st: Arc<AppState>) {
    tokio::spawn(async move {
        let mut tick_n: u64 = 0;
        loop {
            let active = st.metrics.requests_active.load(Ordering::Relaxed);
            let busy = active > 0 || st.ui.is_busy();
            let hw = st.ui.sample_tick(active);
            if tick_n % 3 == 0 {
                let all_tt = !hw.gpus.is_empty() && hw.gpus.iter().all(|g| g.vendor.eq_ignore_ascii_case("Tenstorrent"));
                let active_n = if all_tt {
                    hw.gpus.len()
                } else {
                    st.gpu_ids.len().max(1).min(hw.gpus.len().max(1))
                };
                let active_gpus = if hw.gpus.len() > active_n {
                    &hw.gpus[..active_n]
                } else {
                    &hw.gpus[..]
                };
                let mut v_used = 0u64;
                let mut v_tot = 0u64;
                for g in active_gpus {
                    v_used = v_used.saturating_add(g.vram_used_bytes);
                    v_tot = v_tot.saturating_add(g.vram_total_bytes);
                }
                let gsum = if active_gpus.len() > 1 {
                    format!("{}x {}", active_gpus.len(), active_gpus[0].name)
                } else {
                    active_gpus.first().map(|g| g.name.clone()).unwrap_or_else(|| "CPU".to_string())
                };
                let mut local_models = Vec::new();
                let llm = st.get_llm();
                if !llm.workers.is_empty() {
                    local_models.push(llm.model_name.clone());
                }
                if let Some(iw) = st.get_image_worker() {
                    local_models.push(iw.model_id.clone());
                }
                if let Some(aw) = st.get_audio_worker() {
                    local_models.push(aw.model_id.clone());
                }
                if let Some(vw) = st.get_video_worker() {
                    local_models.push(vw.model_id.clone());
                }
                if let Some(m3) = st.get_mesh3d_worker() {
                    local_models.push(m3.model_id.clone());
                }
                let (_, _, _, _, _, sum) = st.ui.snapshot_parts();
                let node_name = std::env::var("HOSTNAME")
                    .or_else(|_| std::env::var("COMPUTERNAME"))
                    .unwrap_or_else(|_| format!("rad-{}", st.port));
                st.fleet.update_local(rad_http::LocalNodeInfo {
                    node_id: String::new(),
                    name: node_name,
                    host: String::new(),
                    api_port: st.port,
                    ui_port: st.ui.ui_port,
                    backend: hw.backend.clone(),
                    gpu_count: active_gpus.len().max(1),
                    gpu_summary: gsum,
                    vram_used_bytes: v_used,
                    vram_total_bytes: v_tot,
                    models: local_models,
                    active_reqs: active.max(0) as u64,
                    decode_tps: sum.get("display_decode_tps").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    prefill_tps: sum.get("last_prefill_tps").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    pqc_fingerprint: st.security.pqc_fingerprint(),
                    open_endpoint: !st.security.require_api_key(),
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    git_commit: st.updater.current_commit_short(),
                    link_speed_mbps: 0,
                    link_label: String::new(),
                });
            }
            tick_n = tick_n.wrapping_add(1);
            let sleep_ms = if busy { 250 } else { 1000 };
            tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
        }
    });
}

#[derive(Deserialize)]
struct AuthLoginReq {
    secret: String,
}

#[derive(Deserialize)]
struct SecurityPolicyReq {
    require_api_key: bool,
}

#[derive(Deserialize)]
struct CreateApiKeyReq {
    #[serde(default)]
    label: String,
    #[serde(default)]
    custom_key: Option<String>,
}

#[derive(Deserialize)]
struct ToggleApiKeyReq {
    id: String,
    enabled: bool,
}

#[derive(Deserialize)]
struct RevokeApiKeyReq {
    id: String,
}

#[derive(Deserialize)]
struct SetPasswordReq {
    #[serde(default)]
    current_password: Option<String>,
    new_password: String,
}

#[derive(Deserialize)]
struct ClearPasswordReq {
    #[serde(default)]
    current_password: String,
}

async fn ui_auth_login(
    State(st): State<Arc<AppState>>,
    Json(req): Json<AuthLoginReq>,
) -> Response {
    match st.security.login(&req.secret) {
        Ok(tok) => {
            let mut resp = Json(json!({
                "ok": true,
                "token": tok,
                "security": st.security.snapshot_json(),
            }))
            .into_response();
            if let Ok(c) = HeaderValue::from_str(&format!(
                "rad_session={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age=86400"
            )) {
                resp.headers_mut().insert(header::SET_COOKIE, c);
            }
            st.ui.push_log("info", "security", "Web UI session unlocked");
            resp
        }
        Err(msg) => (StatusCode::UNAUTHORIZED, Json(json!({"ok": false, "error": msg}))).into_response(),
    }
}

async fn ui_auth_logout(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    st.security.logout(&headers);
    let mut resp = Json(json!({"ok": true})).into_response();
    if let Ok(c) = HeaderValue::from_str("rad_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0") {
        resp.headers_mut().insert(header::SET_COOKIE, c);
    }
    st.ui.push_log("info", "security", "Web UI session signed out");
    resp
}

async fn ui_security_get(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(st.security.snapshot_json()).into_response()
}

async fn ui_security_policy(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<SecurityPolicyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let val = st.security.set_require_api_key(req.require_api_key);
    st.ui.push_log(
        "info",
        "security",
        if val {
            "API endpoint authentication enabled (API key required)"
        } else {
            "API endpoint set to open local-net mode (no key required)"
        },
    );
    Json(json!({"ok": true, "security": st.security.snapshot_json()})).into_response()
}

async fn ui_security_create_key(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<CreateApiKeyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.create_key(&req.label, req.custom_key.as_deref()) {
        Ok(created) => {
            st.ui.push_log("info", "security", format!("Created API key '{}' ({})", created.label, created.masked));
            Json(json!({"ok": true, "key": created, "security": st.security.snapshot_json()})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_toggle_key(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ToggleApiKeyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.toggle_key(&req.id, req.enabled) {
        Ok(()) => {
            st.ui.push_log("info", "security", format!("API key {} {}", req.id, if req.enabled { "enabled" } else { "disabled" }));
            Json(json!({"ok": true, "security": st.security.snapshot_json()})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_revoke_key(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<RevokeApiKeyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.revoke_key(&req.id) {
        Ok(()) => {
            st.ui.push_log("warn", "security", format!("Revoked API key {}", req.id));
            Json(json!({"ok": true, "security": st.security.snapshot_json()})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_set_password(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<SetPasswordReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.set_ui_password(req.current_password.as_deref(), &req.new_password) {
        Ok(tok) => {
            let mut resp = Json(json!({
                "ok": true,
                "token": tok,
                "security": st.security.snapshot_json(),
            }))
            .into_response();
            if let Ok(c) = HeaderValue::from_str(&format!(
                "rad_session={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age=86400"
            )) {
                resp.headers_mut().insert(header::SET_COOKIE, c);
            }
            st.ui.push_log("info", "security", "Web UI password protection enabled/updated");
            resp
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_clear_password(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ClearPasswordReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.clear_ui_password(&req.current_password) {
        Ok(()) => {
            let mut resp = Json(json!({
                "ok": true,
                "security": st.security.snapshot_json(),
            }))
            .into_response();
            if let Ok(c) = HeaderValue::from_str("rad_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0") {
                resp.headers_mut().insert(header::SET_COOKIE, c);
            }
            st.ui.push_log("warn", "security", "Web UI password protection removed");
            resp
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

#[derive(Deserialize)]
struct PqcHandshakeReq {
    ciphertext_hex: String,
    #[serde(default)]
    client_nonce: String,
}

#[derive(Deserialize)]
struct FleetConfigReq {
    #[serde(default)]
    discovery_enabled: Option<bool>,
    #[serde(default)]
    routing_enabled: Option<bool>,
    #[serde(default)]
    require_fleet_secret: Option<bool>,
    #[serde(default)]
    allow_private_lan_only: Option<bool>,
    #[serde(default)]
    routing_strategy: Option<String>,
    #[serde(default)]
    fleet_secret: Option<String>,
    #[serde(default)]
    generate_secret: bool,
}

#[derive(Deserialize)]
struct FleetAddPeerReq {
    #[serde(default)]
    name: String,
    api_url: String,
    #[serde(default)]
    ui_url: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
}

#[derive(Deserialize)]
struct FleetRemovePeerReq {
    id: String,
}

async fn ui_security_pqc_info(State(st): State<Arc<AppState>>) -> Response {
    Json(st.security.pqc_info_json()).into_response()
}

async fn ui_security_pqc_handshake(
    State(st): State<Arc<AppState>>,
    Json(req): Json<PqcHandshakeReq>,
) -> Response {
    match st.security.pqc_decapsulate(&req.ciphertext_hex, &req.client_nonce) {
        Ok(val) => Json(val).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_pqc_selftest(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.pqc_self_test() {
        Ok(val) => {
            st.ui.push_log("info", "security", format!("ML-KEM-1024 post-quantum self-test verified ({})", st.security.pqc_fingerprint()));
            Json(val).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_fleet_get(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(st.fleet.snapshot_json()).into_response()
}

async fn ui_fleet_config(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetConfigReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let snap = st.fleet.update_config_full(
        req.discovery_enabled,
        req.routing_enabled,
        req.require_fleet_secret,
        req.allow_private_lan_only,
        req.routing_strategy,
        req.fleet_secret,
        req.generate_secret,
    );
    st.ui.push_log("info", "fleet", "Updated LAN Fleet discovery & routing policy");
    Json(json!({"ok": true, "fleet": snap})).into_response()
}

async fn ui_fleet_add_peer(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetAddPeerReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let res = tokio::task::spawn_blocking(move || {
        fleet.add_manual_peer(req.name, req.api_url, req.ui_url, req.api_key)
    })
    .await;
    match res {
        Ok(Ok(snap)) => {
            st.ui.push_log("info", "fleet", "Added manual LAN Fleet peer");
            Json(json!({"ok": true, "fleet": snap})).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_fleet_remove_peer(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetRemovePeerReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.fleet.remove_peer(&req.id) {
        Ok(snap) => {
            st.ui.push_log("warn", "fleet", format!("Removed LAN Fleet peer {}", req.id));
            Json(json!({"ok": true, "fleet": snap})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_fleet_probe(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let _ = tokio::task::spawn_blocking(move || fleet.probe_all_peers()).await;
    Json(json!({"ok": true, "fleet": st.fleet.snapshot_json()})).into_response()
}

#[derive(Deserialize)]
struct UpdateApplyReq {
    #[serde(default)]
    auto_restart: bool,
    #[serde(default)]
    force_reset: bool,
}

#[derive(Deserialize)]
struct FleetPeerUpdateReq {
    id: String,
    #[serde(default = "default_true")]
    auto_restart: bool,
    #[serde(default)]
    force_reset: bool,
}

fn default_true() -> bool {
    true
}

async fn ui_update_status(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(json!({"ok": true, "update": st.updater.snapshot_json()})).into_response()
}

async fn ui_update_check(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let updater = st.updater.clone();
    let res = tokio::task::spawn_blocking(move || updater.check_github()).await;
    match res {
        Ok(snap) => {
            st.ui.push_log("info", "update", "Checked GitHub metaspartan/RAD for updates");
            Json(json!({"ok": true, "update": snap})).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_update_apply(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<UpdateApplyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.updater.start_update(req.auto_restart, req.force_reset) {
        Ok(snap) => {
            st.ui.push_log("info", "update", "Started GitHub pull & release rebuild job");
            Json(json!({"ok": true, "update": snap})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_update_restart(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    st.ui.push_log("warn", "update", "Restarting RAD server to apply updated binary");
    match st.updater.trigger_restart() {
        Ok(val) => Json(val).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_fleet_peer_update(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetPeerUpdateReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let id = req.id.clone();
    let res = tokio::task::spawn_blocking(move || {
        fleet.trigger_peer_update(&id, req.auto_restart, req.force_reset)
    })
    .await;
    match res {
        Ok(Ok(v)) => {
            st.ui.push_log("info", "fleet", format!("Triggered remote update on peer {}", req.id));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

#[derive(Deserialize)]
struct FleetPeerPolicyReq {
    id: String,
    #[serde(default)]
    routing_enabled: Option<bool>,
    #[serde(default)]
    priority: Option<u8>,
    #[serde(default)]
    tags: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Deserialize)]
struct FleetLinkTestReq {
    id: String,
    #[serde(default = "default_link_mb")]
    mb: u32,
}

fn default_link_mb() -> u32 {
    4
}

#[derive(Deserialize)]
struct FleetLinkPayloadQuery {
    #[serde(default = "default_link_mb")]
    mb: u32,
}

#[derive(Deserialize)]
struct FleetRemoteConfigReq {
    id: String,
    #[serde(default)]
    discovery_enabled: Option<bool>,
    #[serde(default)]
    routing_enabled: Option<bool>,
    #[serde(default)]
    require_api_key: Option<bool>,
    #[serde(default)]
    idle_unload_secs: Option<u64>,
}

#[derive(Deserialize)]
struct FleetRemoteActionReq {
    id: String,
    action: String,
}

#[derive(Deserialize)]
struct FleetUpdateAllReq {
    #[serde(default = "default_true")]
    auto_restart: bool,
    #[serde(default)]
    force_reset: bool,
}

#[derive(Deserialize)]
struct HfSearchQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    filter: String,
    #[serde(default = "default_hf_limit")]
    limit: usize,
    #[serde(default)]
    api_key: Option<String>,
}

fn default_hf_limit() -> usize {
    15
}

#[derive(Deserialize)]
struct HfFilesQuery {
    repo: String,
    #[serde(default)]
    rev: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
}

#[derive(Deserialize)]
struct HfDownloadReq {
    repo_id: String,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    dest_subdir: Option<String>,
    #[serde(default)]
    revision: Option<String>,
}

#[derive(Deserialize)]
struct HfCancelReq {
    job_id: String,
}

#[derive(Deserialize)]
struct HfTokenReq {
    #[serde(default)]
    token: Option<String>,
}

async fn ui_fleet_peer_policy(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetPeerPolicyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.fleet.update_peer_policy(&req.id, req.routing_enabled, req.priority, req.tags, req.name) {
        Ok(snap) => {
            st.ui.push_log("info", "fleet", format!("Updated routing policy for peer {}", req.id));
            Json(json!({"ok": true, "fleet": snap})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_fleet_linkpayload(Query(q): Query<FleetLinkPayloadQuery>) -> Response {
    let mb = q.mb.clamp(1, 16) as usize;
    let buf = vec![0x5Au8; mb * 1024 * 1024];
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/octet-stream")],
        buf,
    )
        .into_response()
}

async fn ui_fleet_peer_linktest(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetLinkTestReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let res = tokio::task::spawn_blocking(move || fleet.measure_peer_link_speed(&req.id, req.mb)).await;
    match res {
        Ok(Ok(v)) => {
            st.ui.push_log("info", "fleet", format!("Measured link speed to {}: {:.1} Mbps", v["peer_name"].as_str().unwrap_or("peer"), v["measured_mbps"].as_f64().unwrap_or(0.0)));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_fleet_peer_remote_config(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetRemoteConfigReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let res = tokio::task::spawn_blocking(move || {
        fleet.remote_update_peer_config(
            &req.id,
            req.discovery_enabled,
            req.routing_enabled,
            req.require_api_key,
            req.idle_unload_secs,
        )
    })
    .await;
    match res {
        Ok(Ok(v)) => {
            st.ui.push_log("info", "fleet", format!("Applied remote settings to peer {}", v["peer"].as_str().unwrap_or("peer")));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_fleet_peer_remote_action(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetRemoteActionReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let act = req.action.clone();
    let res = tokio::task::spawn_blocking(move || fleet.remote_peer_action(&req.id, &act)).await;
    match res {
        Ok(Ok(v)) => {
            st.ui.push_log("info", "fleet", format!("Executed remote action {} on {}", req.action, v["peer"].as_str().unwrap_or("peer")));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_fleet_update_all(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetUpdateAllReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let res = tokio::task::spawn_blocking(move || fleet.update_all_online_peers(req.auto_restart, req.force_reset)).await;
    match res {
        Ok(v) => {
            st.ui.push_log("info", "fleet", format!("Triggered fleet-wide update on {} peers", v["triggered"].as_u64().unwrap_or(0)));
            Json(v).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_hf_status(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(json!({"ok": true, "hf": st.hf.snapshot_json()})).into_response()
}

async fn ui_hf_search(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HfSearchQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let hf = st.hf.clone();
    let res = tokio::task::spawn_blocking(move || hf.search_models(&q.q, &q.filter, q.limit)).await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_hf_files(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HfFilesQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let hf = st.hf.clone();
    let res = tokio::task::spawn_blocking(move || hf.list_repo_files(&q.repo, q.rev.as_deref())).await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_hf_download(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<HfDownloadReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let hf = st.hf.clone();
    let repo_log = req.repo_id.clone();
    let res = tokio::task::spawn_blocking(move || {
        hf.start_download(&req.repo_id, req.files, req.dest_subdir, req.revision)
    })
    .await;
    match res {
        Ok(Ok(v)) => {
            st.ui.push_log("info", "hub", format!("Started HuggingFace download: {repo_log}"));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_hf_cancel(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<HfCancelReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.hf.cancel_download(&req.job_id) {
        Ok(v) => {
            st.ui.push_log("warn", "hub", format!("Cancelled HuggingFace download {}", req.job_id));
            Json(v).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_hf_token(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<HfTokenReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.hf.set_token(req.token) {
        Ok(hf) => {
            st.ui.push_log("info", "hub", "Updated HuggingFace access token");
            Json(json!({"ok": true, "hf": hf})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

#[derive(Deserialize)]
struct ToolExecReq {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

async fn ui_tools_list(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(json!({
        "tools": crate::builtin_tools::builtin_tool_definitions()
    }))
    .into_response()
}

async fn ui_tools_exec(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ToolExecReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let t0 = Instant::now();
    let result = crate::builtin_tools::execute_builtin_tool(
        st.clone(),
        req.name.clone(),
        req.arguments,
    )
    .await;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Json(json!({
        "ok": true,
        "name": req.name,
        "result": result,
        "elapsed_ms": elapsed_ms
    }))
    .into_response()
}

async fn ui_no_auth_mw(
    State(st): State<Arc<AppState>>,
    mut req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if st.security.check_ui_access(req.headers(), None) {
        if let Some(first_key) = st.security.first_active_key() {
            if !req.headers().contains_key("x-api-key") && !req.headers().contains_key("authorization") {
                if let Ok(val) = HeaderValue::from_str(&first_key) {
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
        .route("/api/ui/models/dir", post(ui_models_set_dir))
        .route("/api/ui/models/delete", post(ui_models_delete))
        .route("/api/ui/models/unload", post(ui_model_unload))
        .route("/api/ui/models/unload_all", post(ui_models_unload_all))
        .route("/api/ui/models/load", post(ui_model_load))
        .route("/api/ui/models/switch", post(ui_model_switch))
        .route("/api/ui/models/alias", post(ui_model_alias))
        .route("/api/ui/settings", get(ui_get_settings).post(ui_post_settings))
        .route("/api/ui/settings/reset", post(ui_reset_settings))
        .route("/api/ui/diagnostics", get(ui_diagnostics))
        .route("/api/ui/cache/clear", post(ui_clear_cache))
        .route("/api/ui/stats/reset", post(ui_reset_stats))
        .route("/api/ui/weightdojo/inspect", post(ui_dojo_inspect))
        .route("/api/ui/weightdojo/convert", post(ui_dojo_convert))
        .route("/api/ui/weightdojo/verify", post(ui_dojo_verify))
        .route("/api/ui/weightdojo/jobs", get(ui_dojo_jobs))
        .route("/api/ui/train/lora", post(ui_train_lora))
        .route("/api/ui/train/distill", post(ui_train_distill))
        .route("/api/ui/train/jobs", get(ui_train_jobs))
        .route("/api/ui/auth/login", post(ui_auth_login))
        .route("/api/ui/auth/logout", post(ui_auth_logout))
        .route("/api/ui/security", get(ui_security_get))
        .route("/api/ui/security/policy", post(ui_security_policy))
        .route("/api/ui/security/keys", post(ui_security_create_key))
        .route("/api/ui/security/keys/toggle", post(ui_security_toggle_key))
        .route("/api/ui/security/keys/revoke", post(ui_security_revoke_key))
        .route("/api/ui/security/password", post(ui_security_set_password))
        .route("/api/ui/security/password/clear", post(ui_security_clear_password))
        .route("/api/ui/security/pqc", get(ui_security_pqc_info))
        .route("/api/ui/security/pqc/handshake", post(ui_security_pqc_handshake))
        .route("/api/ui/security/pqc/selftest", post(ui_security_pqc_selftest))
        .route("/api/ui/fleet", get(ui_fleet_get))
        .route("/api/ui/fleet/config", post(ui_fleet_config))
        .route("/api/ui/fleet/peers/add", post(ui_fleet_add_peer))
        .route("/api/ui/fleet/peers/remove", post(ui_fleet_remove_peer))
        .route("/api/ui/fleet/peers/update", post(ui_fleet_peer_update))
        .route("/api/ui/fleet/peers/policy", post(ui_fleet_peer_policy))
        .route("/api/ui/fleet/peers/linktest", post(ui_fleet_peer_linktest))
        .route("/api/ui/fleet/peers/remote_config", post(ui_fleet_peer_remote_config))
        .route("/api/ui/fleet/peers/remote_action", post(ui_fleet_peer_remote_action))
        .route("/api/ui/fleet/linkpayload", get(ui_fleet_linkpayload))
        .route("/api/ui/fleet/update_all", post(ui_fleet_update_all))
        .route("/api/ui/fleet/probe", post(ui_fleet_probe))
        .route("/api/ui/hf/status", get(ui_hf_status))
        .route("/api/ui/hf/search", get(ui_hf_search))
        .route("/api/ui/hf/files", get(ui_hf_files))
        .route("/api/ui/hf/download", post(ui_hf_download))
        .route("/api/ui/hf/cancel", post(ui_hf_cancel))
        .route("/api/ui/hf/token", post(ui_hf_token))
        .route("/api/ui/tools", get(ui_tools_list))
        .route("/api/ui/tools/exec", post(ui_tools_exec))
        .route("/api/ui/decisions/models", get(crate::decision_api::ui_decisions_models))
        .route("/api/ui/decisions/switch", post(crate::decision_api::ui_decisions_switch))
        .route("/api/ui/update/status", get(ui_update_status))
        .route("/api/ui/update/check", get(ui_update_check).post(ui_update_check))
        .route("/api/ui/update/apply", post(ui_update_apply))
        .route("/api/ui/update/restart", post(ui_update_restart))
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/systemone", post(crate::decision_api::handle_systemone))
        .route("/v1/decisions", post(crate::decision_api::handle_systemone))
        .route("/v1/classify", post(crate::decision_api::handle_classify))
        .route("/v1/images/generations", post(openai_images_generations))
        .route("/v1/images/edits", post(openai_images_edits))
        .route("/v1/videos/generations", post(openai_videos_generations))
        .route("/v1/3d/generations", post(openai_3d_generations))
        .route("/v1/3d/view/:id", get(view_3d_mesh))
        .route("/v1/audio/speech", post(openai_audio_speech))
        .route("/v1/audio/generations", post(openai_audio_generations))
        .route("/v1/realtime", get(crate::realtime_api::openai_realtime_ws))
        .route("/api/ui/realtime", get(crate::realtime_api::openai_realtime_ws))
        .route("/view", get(comfy_view))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(mw_state, ui_no_auth_mw))
        .layer(middleware::from_fn(cors_and_req_id))
        .with_state(state)
}
