use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use axum::extract::{Path as AxPath, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::IntoResponse;
use axum::Json;
use base64::Engine;
use rad_3d::{Mesh3DFormat, Mesh3DGenRequest, Mesh3DGenResult, Mesh3DPipeline};
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot};

use crate::types::AppState;
use crate::ui_state::UiTelemetry;
use crate::CliOpts;

pub(crate) struct Mesh3DJob {
    pub(crate) req: Mesh3DGenRequest,
    pub(crate) tx: oneshot::Sender<Result<Mesh3DGenResult, String>>,
}

#[derive(Clone)]
pub(crate) struct Mesh3DWorkerHandle {
    pub(crate) tx: mpsc::UnboundedSender<Mesh3DJob>,
    pub(crate) model_id: String,
    pub(crate) cache: Arc<Mutex<HashMap<String, (Vec<u8>, &'static str)>>>,
}

fn infer_mesh3d_label(path: &Path) -> String {
    let base = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    };
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if base.join("shape_transformers_512").is_dir() || lower.contains("direct3d") {
        "Direct3DV3".to_string()
    } else {
        "Trellis2".to_string()
    }
}

pub(crate) fn spawn_mesh3d_worker(
    opts: &CliOpts,
    ui: Arc<UiTelemetry>,
    start_standby: bool,
) -> anyhow::Result<Option<Mesh3DWorkerHandle>> {
    let Some(ref mpath) = opts.mesh3d_model else {
        return Ok(None);
    };
    spawn_mesh3d_worker_from_path(
        PathBuf::from(mpath),
        opts.mesh3d_dino.as_ref().map(PathBuf::from),
        opts.vae.as_ref().map(PathBuf::from),
        opts.prefer_q4,
        ui,
        start_standby,
    )
    .map(Some)
}

pub(crate) fn spawn_mesh3d_worker_from_path(
    model_path: PathBuf,
    dino_path: Option<PathBuf>,
    vae_path: Option<PathBuf>,
    prefer_q4: bool,
    ui: Arc<UiTelemetry>,
    start_standby: bool,
) -> anyhow::Result<Mesh3DWorkerHandle> {
    let init_label = infer_mesh3d_label(&model_path);
    let (tx, mut rx) = mpsc::unbounded_channel::<Mesh3DJob>();
    let (init_tx, init_rx) = std::sync::mpsc::channel::<anyhow::Result<String>>();
    std::thread::spawn(move || {
        let mut model_id = init_label;
        let mut pipe: Option<Mesh3DPipeline> = if start_standby {
            ui.set_mesh3d_model_id(model_id.clone());
            ui.set_mesh3d_resident(false);
            ui.push_log(
                "info",
                "memory",
                format!("3D model ready in standby (smart VRAM swap): {model_id}"),
            );
            let _ = init_tx.send(Ok(model_id.clone()));
            None
        } else {
            ui.set_mesh3d_loading(true);
            let _ = ui.acquire_vram_owner(5, 180_000);
            let t0 = Instant::now();
            match Mesh3DPipeline::load(
                &model_path,
                dino_path.as_deref(),
                vae_path.as_deref(),
                prefer_q4,
            ) {
                Ok(p) => {
                    model_id = format!("{:?}", p.arch);
                    eprintln!(
                        "rad-3d {:?} pipeline ready in {:.2}s (q4={})",
                        p.arch,
                        t0.elapsed().as_secs_f64(),
                        prefer_q4
                    );
                    ui.set_mesh3d_model_id(model_id.clone());
                    ui.set_mesh3d_resident(true);
                    let _ = init_tx.send(Ok(model_id.clone()));
                    Some(p)
                }
                Err(e) => {
                    ui.set_mesh3d_loading(false);
                    ui.release_vram_owner(5);
                    let _ = init_tx.send(Err(e));
                    return;
                }
            }
        };
        let mut last_active = Instant::now();
        loop {
            let job = match rx.try_recv() {
                Ok(j) => Some(j),
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => None,
            };
            if let Some(job) = job {
                if pipe.is_none() {
                    ui.set_mesh3d_loading(true);
                    let was_other = ui.is_llm_resident()
                        || ui.is_image_resident()
                        || ui.is_audio_resident()
                        || ui.is_video_resident();
                    if !ui.acquire_vram_owner(5, 180_000) {
                        ui.set_mesh3d_loading(false);
                        let _ = job.tx.send(Err("timed out waiting for GPU VRAM".to_string()));
                        continue;
                    }
                    if was_other {
                        std::thread::sleep(Duration::from_millis(150));
                    }
                    let t0 = Instant::now();
                    match Mesh3DPipeline::load(
                        &model_path,
                        dino_path.as_deref(),
                        vae_path.as_deref(),
                        prefer_q4,
                    ) {
                        Ok(p) => {
                            model_id = format!("{:?}", p.arch);
                            ui.set_mesh3d_model_id(model_id.clone());
                            ui.set_mesh3d_resident(true);
                            ui.push_log(
                                "info",
                                "memory",
                                format!("{model_id} loaded on demand in {:.2}s", t0.elapsed().as_secs_f64()),
                            );
                            pipe = Some(p);
                        }
                        Err(e) => {
                            ui.set_mesh3d_loading(false);
                            ui.release_vram_owner(5);
                            ui.push_log("error", "memory", format!("{model_id} load failed: {e:#}"));
                            let _ = job.tx.send(Err(format!("{e:#}")));
                            continue;
                        }
                    }
                }
                ui.on_mesh3d_start(job.req.resolution);
                let res = pipe.as_ref().unwrap().generate(&job.req).map_err(|e| format!("{e:#}"));
                match &res {
                    Ok(r) => ui.on_mesh3d_finish(&model_id, r.vertices, r.faces, r.elapsed_secs),
                    Err(e) => ui.on_mesh3d_error(e),
                }
                last_active = Instant::now();
                let _ = job.tx.send(res);
                if ui.has_mesh3d_unload_pending() && pipe.take().is_some() {
                    let _ = ui.take_mesh3d_unload();
                    if !ui.is_llm_resident() {
                        rad_core::clear_gpu_caches();
                    }
                    ui.set_mesh3d_resident(false);
                    ui.release_vram_owner(5);
                    ui.push_log("info", "memory", format!("{model_id} yielded VRAM"));
                }
                continue;
            }
            let rt = ui.get_settings();
            let should_unload = ui.take_mesh3d_unload()
                || (pipe.is_some()
                    && rt.smart_unload_enabled
                    && last_active.elapsed().as_secs() >= rt.idle_unload_secs.max(15));
            if should_unload && pipe.take().is_some() {
                if !ui.is_llm_resident() {
                    rad_core::clear_gpu_caches();
                }
                ui.set_mesh3d_resident(false);
                ui.release_vram_owner(5);
                ui.push_log("info", "memory", format!("{model_id} unloaded to standby"));
            }
            if ui.take_mesh3d_load() && pipe.is_none() {
                ui.set_mesh3d_loading(true);
                let was_other = ui.is_llm_resident()
                    || ui.is_image_resident()
                    || ui.is_audio_resident()
                    || ui.is_video_resident();
                if ui.acquire_vram_owner(5, 180_000) {
                    if was_other {
                        std::thread::sleep(Duration::from_millis(150));
                    }
                    let t0 = Instant::now();
                    match Mesh3DPipeline::load(
                        &model_path,
                        dino_path.as_deref(),
                        vae_path.as_deref(),
                        prefer_q4,
                    ) {
                        Ok(p) => {
                            model_id = format!("{:?}", p.arch);
                            pipe = Some(p);
                            last_active = Instant::now();
                            ui.set_mesh3d_model_id(model_id.clone());
                            ui.set_mesh3d_resident(true);
                            ui.push_log(
                                "info",
                                "memory",
                                format!("{model_id} loaded in {:.2}s", t0.elapsed().as_secs_f64()),
                            );
                        }
                        Err(e) => {
                            ui.set_mesh3d_loading(false);
                            ui.release_vram_owner(5);
                            ui.push_log("error", "memory", format!("{model_id} load failed: {e:#}"));
                        }
                    }
                } else {
                    ui.set_mesh3d_loading(false);
                }
            }
            let sleep_ms = if pipe.is_some() { 25 } else { 200 };
            std::thread::sleep(Duration::from_millis(sleep_ms));
        }
        if pipe.take().is_some() {
            if !ui.is_llm_resident() {
                rad_core::clear_gpu_caches();
            }
            ui.set_mesh3d_resident(false);
            ui.release_vram_owner(5);
        }
    });
    let model_id = init_rx
        .recv()
        .map_err(|_| anyhow::anyhow!("3D worker exited during init"))??;
    Ok(Mesh3DWorkerHandle {
        tx,
        model_id,
        cache: Arc::new(Mutex::new(HashMap::new())),
    })
}

pub(crate) fn run_mesh3d_cli(opts: &CliOpts) -> anyhow::Result<()> {
    let mpath = opts
        .mesh3d_model
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("rad 3d requires --mesh3d-model <PATH>"))?;
    let img_path = opts
        .image
        .as_deref()
        .or_else(|| opts.images.first().map(|s| s.as_str()))
        .ok_or_else(|| anyhow::anyhow!("rad 3d requires -i <INPUT_IMAGE>"))?;
    let img_bytes = rad_image::decode_b64_or_path(img_path)?;
    let out_path = if opts.out_path == "out.png" {
        "out.glb".to_string()
    } else {
        opts.out_path.clone()
    };
    let fmt = Mesh3DFormat::from_ext(&out_path);
    let pipe = Mesh3DPipeline::load(
        Path::new(mpath),
        opts.mesh3d_dino.as_deref().map(Path::new),
        opts.vae.as_deref().map(Path::new),
        opts.prefer_q4,
    )?;
    let res = pipe.generate(&Mesh3DGenRequest {
        image_bytes: img_bytes,
        resolution: opts.mesh3d_resolution,
        steps: opts.steps,
        guidance: opts.guidance,
        seed: opts.seed.unwrap_or(42),
        generate_texture: !opts.mesh3d_no_texture,
        format: fmt,
        render_preview_png: true,
    })?;
    std::fs::write(&out_path, &res.bytes)?;
    if let Some(ref png) = res.preview_png {
        let prev_path = format!("{out_path}.preview.png");
        let _ = std::fs::write(&prev_path, png);
        println!("wrote preview {prev_path}");
    }
    println!(
        "wrote {} ({:?}, {} verts, {} faces, {} bytes, {:.2}s)",
        out_path,
        res.arch,
        res.vertices,
        res.faces,
        res.bytes.len(),
        res.elapsed_secs
    );
    Ok(())
}

#[derive(Debug, Deserialize)]
pub(crate) struct Mesh3DHttpReq {
    pub image: Option<String>,
    pub resolution: Option<usize>,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub seed: Option<u64>,
    pub generate_texture: Option<bool>,
    pub output_format: Option<String>,
    pub include_b64: Option<bool>,
}

pub(crate) async fn openai_3d_generations(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Mesh3DHttpReq>,
) -> impl IntoResponse {
    let Some(mw) = st.get_mesh3d_worker() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": "no 3D model loaded (select one in 3D tab or pass --mesh3d-model)"})),
        )
            .into_response();
    };
    let Some(img_str) = body.image.as_deref() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "image field (base64 or data URL) is required"})),
        )
            .into_response();
    };
    let img_bytes = match rad_image::decode_b64_or_path(img_str) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": format!("invalid image: {e}")})),
            )
                .into_response();
        }
    };
    let fmt = Mesh3DFormat::from_ext(body.output_format.as_deref().unwrap_or("glb"));
    let req = Mesh3DGenRequest {
        image_bytes: img_bytes,
        resolution: body.resolution.unwrap_or(512),
        steps: body.steps,
        guidance: body.guidance,
        seed: body.seed.unwrap_or(42),
        generate_texture: body.generate_texture.unwrap_or(true),
        format: fmt,
        render_preview_png: true,
    };
    let (tx, rx) = oneshot::channel();
    if mw.tx.send(Mesh3DJob { req, tx }).is_err() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": "3D worker closed"})),
        )
            .into_response();
    }
    let want_b64 = body.include_b64;
    match rx.await {
        Ok(Ok(res)) => {
            let emit_b64 = want_b64.unwrap_or(res.bytes.len() <= 4 * 1024 * 1024);
            let b64 = if emit_b64 {
                Some(base64::engine::general_purpose::STANDARD.encode(&res.bytes))
            } else {
                None
            };
            let prev_b64 = res
                .preview_png
                .as_ref()
                .map(|p| base64::engine::general_purpose::STANDARD.encode(p));
            let mesh_id = format!(
                "mesh_{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0)
            );
            let byte_len = res.bytes.len();
            let ctype = res.format.content_type();
            if let Ok(mut guard) = mw.cache.lock() {
                if guard.len() > 8 {
                    guard.clear();
                }
                guard.insert(mesh_id.clone(), (res.bytes, ctype));
            }
            let view_url = format!("/v1/3d/view/{mesh_id}");
            let data_arr = if let Some(b) = b64 {
                serde_json::json!([{ "url": view_url, "b64_json": b }])
            } else {
                serde_json::json!([{ "url": view_url }])
            };
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "model": mw.model_id,
                    "arch": format!("{:?}", res.arch),
                    "mesh_id": mesh_id,
                    "url": view_url,
                    "model_url": view_url,
                    "bytes": byte_len,
                    "vertices": res.vertices,
                    "faces": res.faces,
                    "content_type": ctype,
                    "elapsed_secs": res.elapsed_secs,
                    "preview_png_b64": prev_b64,
                    "data": data_arr
                })),
            )
                .into_response()
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e})),
        )
            .into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": "3D worker dropped job"})),
        )
            .into_response(),
    }
}

pub(crate) async fn view_3d_mesh(
    State(st): State<Arc<AppState>>,
    AxPath(id): AxPath<String>,
) -> impl IntoResponse {
    let Some(mw) = st.get_mesh3d_worker() else {
        return (StatusCode::NOT_FOUND, "no 3D worker").into_response();
    };
    if let Ok(guard) = mw.cache.lock() {
        if let Some((bytes, ctype)) = guard.get(&id) {
            return (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, HeaderValue::from_static(ctype)),
                    (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
                ],
                bytes.clone(),
            )
                .into_response();
        }
    }
    (StatusCode::NOT_FOUND, "mesh not found").into_response()
}
