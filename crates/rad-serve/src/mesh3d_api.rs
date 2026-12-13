use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use axum::extract::{Path as AxPath, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::IntoResponse;
use axum::Json;
use base64::Engine;
use rad_3d::{Mesh3DFormat, Mesh3DGenRequest, Mesh3DGenResult, Mesh3DPipeline};
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot};

use crate::types::AppState;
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

pub(crate) fn spawn_mesh3d_worker(opts: &CliOpts) -> anyhow::Result<Option<Mesh3DWorkerHandle>> {
    let Some(ref mpath) = opts.mesh3d_model else {
        return Ok(None);
    };
    let t0 = std::time::Instant::now();
    let pipe = Mesh3DPipeline::load(
        Path::new(mpath),
        opts.mesh3d_dino.as_deref().map(Path::new),
        opts.vae.as_deref().map(Path::new),
        opts.prefer_q4,
    )?;
    let model_id = format!("{:?}", pipe.arch);
    eprintln!(
        "rad-3d {:?} pipeline ready in {:.2}s (q4={})",
        pipe.arch,
        t0.elapsed().as_secs_f64(),
        opts.prefer_q4
    );
    let (tx, mut rx) = mpsc::unbounded_channel::<Mesh3DJob>();
    std::thread::spawn(move || {
        while let Some(job) = rx.blocking_recv() {
            let res = pipe.generate(&job.req).map_err(|e| format!("{e:#}"));
            let _ = job.tx.send(res);
        }
    });
    Ok(Some(Mesh3DWorkerHandle {
        tx,
        model_id,
        cache: Arc::new(Mutex::new(HashMap::new())),
    }))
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
    let Some(ref mw) = st.mesh3d_worker else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": "no 3D model loaded (pass --mesh3d-model <PATH>)"})),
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
    let Some(ref mw) = st.mesh3d_worker else {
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
