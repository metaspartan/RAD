use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use base64::Engine;
use rad_cluster::{build_hat_tp_plan, ClusterRuntime, DEFAULT_DISCOVERY_PORT};
use rad_video::{detect_video_arch, H3VideoPipeline, MuseTalkPipeline, MuseTalkRequest, VideoFormat, VideoGenRequest, VideoGenResult};
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot};
use crate::types::AppState;
use crate::ui_state::UiTelemetry;
use crate::CliOpts;

pub(crate) struct VideoJob {
    pub(crate) req: VideoGenRequest,
    pub(crate) tx: oneshot::Sender<Result<VideoGenResult, String>>,
}

#[derive(Clone)]
pub(crate) struct VideoWorkerHandle {
    pub(crate) tx: mpsc::UnboundedSender<VideoJob>,
    pub(crate) model_id: String,
}

fn resolve_video_aux_paths(dit_p: &Path, opts: &CliOpts) -> (std::path::PathBuf, Option<std::path::PathBuf>, Option<std::path::PathBuf>) {
    let base = if dit_p.is_dir() { dit_p } else { dit_p.parent().unwrap_or(Path::new(".")) };
    let vae_p = if let Some(ref v) = opts.vae {
        std::path::PathBuf::from(v)
    } else if base.join("vae").is_dir() {
        base.join("vae")
    } else if base.join("Wan2.2_VAE.pth").is_file() {
        base.join("Wan2.2_VAE.pth")
    } else if let Some(found) = std::fs::read_dir(base).ok().and_then(|rd| {
        rd.flatten().map(|e| e.path()).find(|p| {
            let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            p.is_file() && n.ends_with(".safetensors") && n.contains("vae") && !n.contains("audio")
        })
    }) {
        found
    } else {
        dit_p.to_path_buf()
    };
    let te_p = opts.text_encoder.as_deref().map(std::path::PathBuf::from).or_else(|| {
        if base.join("text_encoder").is_dir() {
            Some(base.join("text_encoder"))
        } else {
            std::fs::read_dir(base).ok().and_then(|rd| {
                rd.flatten().map(|e| e.path()).find(|p| {
                    let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                    p.is_file() && (n.ends_with(".gguf") || n.ends_with(".safetensors"))
                        && (n.contains("umt5") || n.contains("t5") || n.contains("gemma") || n.contains("qwen"))
                })
            })
        }
    });
    let tok_p = opts.te_tokenizer.as_deref().map(std::path::PathBuf::from).or_else(|| {
        let cands = [
            base.join("tokenizer/tokenizer.json"),
            base.join("text_encoder/tokenizer.json"),
            base.join("tokenizer.json"),
        ];
        cands.into_iter().find(|p| p.is_file())
    });
    (vae_p, te_p, tok_p)
}

pub(crate) fn run_lipsync_cli(opts: &CliOpts) -> anyhow::Result<()> {
    let mpath = opts
        .lipsync_model
        .as_deref()
        .or(opts.video_model.as_deref())
        .ok_or_else(|| anyhow::anyhow!("rad lipsync requires --lipsync-model <DIR>"))?;
    let vpath = opts
        .lipsync_video
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("rad lipsync requires --video <IN.mp4>"))?;
    let apath = opts
        .lipsync_audio
        .as_deref()
        .or(opts.audio_ref.as_deref())
        .ok_or_else(|| anyhow::anyhow!("rad lipsync requires --audio <IN.wav>"))?;
    let face_box = match opts.lipsync_face_box.as_deref() {
        Some(spec) => {
            let p: Vec<usize> = spec
                .split(',')
                .map(|s| s.trim().parse::<usize>())
                .collect::<Result<Vec<_>, _>>()?;
            if p.len() != 4 {
                anyhow::bail!("--face-box expects x1,y1,x2,y2");
            }
            Some([p[0], p[1], p[2], p[3]])
        }
        None => None,
    };
    let out_path = if opts.out_path == "out.png" {
        "out_lipsync.mp4".to_string()
    } else {
        opts.out_path.clone()
    };
    let fmt = VideoFormat::from_ext(&out_path);
    let pipe = MuseTalkPipeline::load(Path::new(mpath))?;
    let res = pipe.lipsync(&MuseTalkRequest {
        video_path: Path::new(vpath),
        audio_path: Path::new(apath),
        face_box,
        fps_override: None,
        format: fmt,
    })?;
    std::fs::write(&out_path, &res.bytes)?;
    println!(
        "wrote {} ({}x{}, {} frames @ {}fps, {:.2}s, {:.1} fps)",
        out_path,
        res.width,
        res.height,
        res.num_frames,
        res.fps,
        res.elapsed_secs,
        res.num_frames as f64 / res.elapsed_secs.max(1e-6)
    );
    Ok(())
}

fn resolve_video_dit_in_dir(dir: &Path) -> PathBuf {
    if !dir.is_dir() {
        return dir.to_path_buf();
    }
    if dir.join("transformer").is_dir() {
        return dir.join("transformer");
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return dir.to_path_buf();
    };
    let mut cands: Vec<(i32, PathBuf)> = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        if !p.is_file() {
            continue;
        }
        let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let is_gguf = n.ends_with(".gguf");
        let is_st = n.ends_with(".safetensors");
        if !is_gguf && !is_st {
            continue;
        }
        if n.contains("vae")
            || n.contains("lora")
            || n.contains("umt5")
            || n.contains("t5-")
            || n.contains("t5_")
            || n.contains("encoder")
            || n.contains("qwen")
            || n.contains("gemma")
            || n.contains("mistral")
            || n.contains("upscal")
            || n.contains("tokenizer")
        {
            continue;
        }
        let mut score = if is_gguf { 100 } else { 50 };
        if n.contains("high_noise") {
            score += 40;
        } else if n.contains("low_noise") {
            score -= 25;
        }
        if n.contains("turbo") || n.contains("fl2va") || n.contains("ref2va") || n.contains("ti2v") || n.contains("i2v") || n.contains("t2v") || n.contains("dit") {
            score += 20;
        }
        if n.contains("minimax") || n.contains("wan") || n.contains("ltx") {
            score += 10;
        }
        cands.push((score, p));
    }
    cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    cands.into_iter().next().map(|(_, p)| p).unwrap_or_else(|| dir.to_path_buf())
}

fn resolve_video_aux_paths_bare(
    dit_p: &Path,
) -> (PathBuf, Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) {
    let base = if dit_p.is_dir() { dit_p } else { dit_p.parent().unwrap_or(Path::new(".")) };
    let vae_p = if base.join("vae").is_dir() {
        base.join("vae")
    } else if base.join("Wan2.2_VAE.pth").is_file() {
        base.join("Wan2.2_VAE.pth")
    } else if let Some(found) = std::fs::read_dir(base).ok().and_then(|rd| {
        rd.flatten().map(|e| e.path()).find(|p| {
            let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            p.is_file() && n.ends_with(".safetensors") && n.contains("vae") && !n.contains("audio")
        })
    }) {
        found
    } else {
        dit_p.to_path_buf()
    };
    let audio_vae_p = if base.join("audio_vae").is_dir() {
        Some(base.join("audio_vae"))
    } else {
        std::fs::read_dir(base).ok().and_then(|rd| {
            rd.flatten().map(|e| e.path()).find(|p| {
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                p.is_file() && n.ends_with(".safetensors") && n.contains("audio") && n.contains("vae")
            })
        })
    };
    let te_p = if base.join("text_encoder").is_dir() {
        Some(base.join("text_encoder"))
    } else {
        std::fs::read_dir(base).ok().and_then(|rd| {
            rd.flatten().map(|e| e.path()).find(|p| {
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                p.is_file() && (n.ends_with(".gguf") || n.ends_with(".safetensors"))
                    && (n.contains("umt5") || n.contains("t5") || n.contains("gemma") || n.contains("qwen"))
            })
        })
    };
    let tok_p = [
        base.join("tokenizer/tokenizer.json"),
        base.join("text_encoder/tokenizer.json"),
        base.join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file());
    (vae_p, audio_vae_p, te_p, tok_p)
}

pub(crate) fn spawn_video_worker_from_path(
    model_path: PathBuf,
    prefer_q4: bool,
    ui: Arc<UiTelemetry>,
    start_standby: bool,
) -> anyhow::Result<VideoWorkerHandle> {
    let dit_p = resolve_video_dit_in_dir(&model_path);
    let (vae_p, audio_vae_p, te_p, tok_p) = resolve_video_aux_paths_bare(&dit_p);
    spawn_video_worker_inner(dit_p, vae_p, audio_vae_p, te_p, tok_p, prefer_q4, true, None, None, ui, start_standby)
}

pub(crate) fn spawn_video_worker(
    opts: &CliOpts,
    ui: Arc<UiTelemetry>,
    start_standby: bool,
) -> anyhow::Result<Option<VideoWorkerHandle>> {
    let Some(ref vpath) = opts.video_model else {
        return Ok(None);
    };
    let dit_p = PathBuf::from(vpath);
    let (vae_p, te_p, tok_p) = resolve_video_aux_paths(&dit_p, opts);
    let audio_vae_p = opts.audio_vae.as_ref().map(PathBuf::from);
    spawn_video_worker_inner(
        dit_p,
        vae_p,
        audio_vae_p,
        te_p,
        tok_p,
        opts.prefer_q4,
        opts.video_turbo,
        opts.steps,
        opts.lora.clone(),
        ui,
        start_standby,
    )
    .map(Some)
}

#[allow(clippy::too_many_arguments)]
fn spawn_video_worker_inner(
    dit_p: PathBuf,
    vae_p: PathBuf,
    audio_vae_p: Option<PathBuf>,
    te_p: Option<PathBuf>,
    tok_p: Option<PathBuf>,
    prefer_q4: bool,
    video_turbo: bool,
    steps: Option<usize>,
    lora: Option<String>,
    ui: Arc<UiTelemetry>,
    start_standby: bool,
) -> anyhow::Result<VideoWorkerHandle> {
    let init_label = detect_video_arch(&dit_p)
        .map(|a| format!("{a:?}/{}", if video_turbo { "turbo" } else { "full" }))
        .unwrap_or_else(|_| "Video".to_string());
    let (tx, mut rx) = mpsc::unbounded_channel::<VideoJob>();
    let (init_tx, init_rx) = std::sync::mpsc::channel::<anyhow::Result<String>>();
    std::thread::spawn(move || {
        let mut model_id = init_label;
        let mut pipe: Option<H3VideoPipeline> = if start_standby {
            ui.set_video_model_id(model_id.clone());
            ui.set_video_resident(false);
            ui.push_log(
                "info",
                "memory",
                format!("Video model ready in standby (smart VRAM swap): {model_id}"),
            );
            let _ = init_tx.send(Ok(model_id.clone()));
            None
        } else {
            ui.set_video_loading(true);
            let _ = ui.acquire_vram_owner(4, 180_000);
            let t0 = Instant::now();
            match H3VideoPipeline::load_with_options(
                &dit_p,
                &vae_p,
                audio_vae_p.as_deref(),
                te_p.as_deref(),
                tok_p.as_deref(),
                prefer_q4,
                Some(video_turbo),
                steps,
                lora.as_deref(),
            ) {
                Ok(p) => {
                    model_id = format!("{:?}/{}", p.arch, p.variant.name());
                    eprintln!(
                        "rad-video {:?} pipeline ready in {:.2}s (variant={}, q4={}, lora={})",
                        p.arch,
                        t0.elapsed().as_secs_f64(),
                        model_id,
                        prefer_q4,
                        lora.as_deref().unwrap_or("none")
                    );
                    ui.set_video_model_id(model_id.clone());
                    ui.set_video_resident(true);
                    let _ = init_tx.send(Ok(model_id.clone()));
                    Some(p)
                }
                Err(e) => {
                    ui.set_video_loading(false);
                    ui.release_vram_owner(4);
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
                    ui.set_video_loading(true);
                    let was_other = ui.is_llm_resident()
                        || ui.is_image_resident()
                        || ui.is_audio_resident()
                        || ui.is_mesh3d_resident();
                    if !ui.acquire_vram_owner(4, 180_000) {
                        ui.set_video_loading(false);
                        let _ = job.tx.send(Err("timed out waiting for GPU VRAM".to_string()));
                        continue;
                    }
                    if was_other {
                        std::thread::sleep(Duration::from_millis(150));
                    }
                    let t0 = Instant::now();
                    match H3VideoPipeline::load_with_options(
                        &dit_p,
                        &vae_p,
                        audio_vae_p.as_deref(),
                        te_p.as_deref(),
                        tok_p.as_deref(),
                        prefer_q4,
                        Some(video_turbo),
                        steps,
                        lora.as_deref(),
                    ) {
                        Ok(p) => {
                            model_id = format!("{:?}/{}", p.arch, p.variant.name());
                            ui.set_video_model_id(model_id.clone());
                            ui.set_video_resident(true);
                            ui.push_log(
                                "info",
                                "memory",
                                format!("{model_id} loaded on demand in {:.2}s", t0.elapsed().as_secs_f64()),
                            );
                            pipe = Some(p);
                        }
                        Err(e) => {
                            ui.set_video_loading(false);
                            ui.release_vram_owner(4);
                            ui.push_log("error", "memory", format!("{model_id} load failed: {e:#}"));
                            let _ = job.tx.send(Err(format!("{e:#}")));
                            continue;
                        }
                    }
                }
                ui.on_video_start(&job.req.prompt);
                let res = pipe.as_mut().unwrap().generate(&job.req).map_err(|e| format!("{e:#}"));
                match &res {
                    Ok(r) => ui.on_video_finish(&model_id, r.width, r.height, r.num_frames, r.elapsed_secs, r.dit_secs, r.vae_secs),
                    Err(e) => ui.on_video_error(e),
                }
                last_active = Instant::now();
                let _ = job.tx.send(res);
                if ui.has_video_unload_pending() && pipe.take().is_some() {
                    let _ = ui.take_video_unload();
                    if !ui.is_llm_resident() {
                        rad_core::clear_gpu_caches();
                    }
                    ui.set_video_resident(false);
                    ui.release_vram_owner(4);
                    ui.push_log("info", "memory", format!("{model_id} yielded VRAM"));
                }
                continue;
            }
            let rt = ui.get_settings();
            let should_unload = ui.take_video_unload()
                || (pipe.is_some()
                    && rt.smart_unload_enabled
                    && last_active.elapsed().as_secs() >= rt.idle_unload_secs.max(15));
            if should_unload && pipe.take().is_some() {
                if !ui.is_llm_resident() {
                    rad_core::clear_gpu_caches();
                }
                ui.set_video_resident(false);
                ui.release_vram_owner(4);
                ui.push_log("info", "memory", format!("{model_id} unloaded to standby"));
            }
            if ui.take_video_load() && pipe.is_none() {
                ui.set_video_loading(true);
                let was_other = ui.is_llm_resident()
                    || ui.is_image_resident()
                    || ui.is_audio_resident()
                    || ui.is_mesh3d_resident();
                if ui.acquire_vram_owner(4, 180_000) {
                    if was_other {
                        std::thread::sleep(Duration::from_millis(150));
                    }
                    let t0 = Instant::now();
                    match H3VideoPipeline::load_with_options(
                        &dit_p,
                        &vae_p,
                        audio_vae_p.as_deref(),
                        te_p.as_deref(),
                        tok_p.as_deref(),
                        prefer_q4,
                        Some(video_turbo),
                        steps,
                        lora.as_deref(),
                    ) {
                        Ok(p) => {
                            model_id = format!("{:?}/{}", p.arch, p.variant.name());
                            pipe = Some(p);
                            last_active = Instant::now();
                            ui.set_video_model_id(model_id.clone());
                            ui.set_video_resident(true);
                            ui.push_log(
                                "info",
                                "memory",
                                format!("{model_id} loaded in {:.2}s", t0.elapsed().as_secs_f64()),
                            );
                        }
                        Err(e) => {
                            ui.set_video_loading(false);
                            ui.release_vram_owner(4);
                            ui.push_log("error", "memory", format!("{model_id} load failed: {e:#}"));
                        }
                    }
                } else {
                    ui.set_video_loading(false);
                }
            }
            let sleep_ms = if pipe.is_some() { 25 } else { 200 };
            std::thread::sleep(Duration::from_millis(sleep_ms));
        }
        if pipe.take().is_some() {
            if !ui.is_llm_resident() {
                rad_core::clear_gpu_caches();
            }
            ui.set_video_resident(false);
            ui.release_vram_owner(4);
        }
    });
    let model_id = init_rx
        .recv()
        .map_err(|_| anyhow::anyhow!("video worker exited during init"))??;
    Ok(VideoWorkerHandle { tx, model_id })
}

pub(crate) fn run_video_cli(opts: &CliOpts) -> anyhow::Result<()> {
    let prompt = opts
        .prompt
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("rad video requires a prompt"))?;
    let vpath = opts
        .video_model
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("rad video requires --video-model <PATH>"))?;
    let dit_p = Path::new(vpath);
    let (vae_p, te_p, tok_p) = resolve_video_aux_paths(dit_p, opts);
    let mut pipe = H3VideoPipeline::load_with_options(
        dit_p,
        &vae_p,
        opts.audio_vae.as_deref().map(Path::new),
        te_p.as_deref(),
        tok_p.as_deref(),
        opts.prefer_q4,
        Some(opts.video_turbo),
        opts.steps,
        opts.lora.as_deref(),
    )?;
    let out_path = if opts.out_path == "out.png" {
        "out.mp4".to_string()
    } else {
        opts.out_path.clone()
    };
    let mut ref_images = Vec::new();
    for ip in &opts.images {
        ref_images.push(std::fs::read(ip)?);
    }
    let ref_image = if ref_images.len() == 1 {
        Some(ref_images[0].clone())
    } else if let Some(ref ip) = opts.image {
        Some(std::fs::read(ip)?)
    } else {
        None
    };
    let ref_audio = match opts.lipsync_audio.as_deref().or(opts.audio_ref.as_deref()) {
        Some(ap) => Some(std::fs::read(ap)?),
        None => None,
    };
    let req = VideoGenRequest {
        prompt: prompt.to_string(),
        negative_prompt: None,
        width: opts.width,
        height: opts.height,
        num_frames: opts.video_frames,
        fps: opts.video_fps,
        steps: opts.steps,
        guidance: opts.guidance,
        seed: opts.seed,
        turbo: Some(opts.video_turbo),
        format: VideoFormat::from_ext(&out_path),
        ref_image,
        ref_images,
        ref_audio,
        ref2va: opts.video_ref2va,
        cond_latent_path: None,
        save_last_latent_path: None,
    };
    let res = pipe.generate(&req)?;
    std::fs::write(&out_path, &res.bytes)?;
    println!(
        "wrote {} ({}x{}, {} frames @ {}fps, arch={:?}, variant={}, steps={}, total={:.2}s, dit={:.2}s, vae={:.2}s)",
        out_path,
        res.width,
        res.height,
        res.num_frames,
        res.fps,
        pipe.arch,
        res.variant.name(),
        res.steps,
        res.elapsed_secs,
        res.dit_secs,
        res.vae_secs,
    );
    Ok(())
}

#[derive(Debug, Deserialize)]
pub(crate) struct VideoGenHttpReq {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub num_frames: Option<usize>,
    pub fps: Option<usize>,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub seed: Option<u64>,
    pub turbo: Option<bool>,
    pub output_format: Option<String>,
    pub image: Option<String>,
    pub images: Option<Vec<String>>,
    pub audio: Option<String>,
    pub ref2va: Option<bool>,
    pub cond_latent_path: Option<String>,
    pub save_last_latent_path: Option<String>,
}

pub(crate) async fn openai_videos_generations(
    State(st): State<Arc<AppState>>,
    Json(body): Json<VideoGenHttpReq>,
) -> impl IntoResponse {
    let Some(vw) = st.get_video_worker() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": "no video model loaded (select one in Video tab or pass --video-model)"})),
        )
            .into_response();
    };
    let fmt = VideoFormat::from_ext(body.output_format.as_deref().unwrap_or("mp4"));
    let ref_image = body.image.as_deref().and_then(|s| rad_image::decode_b64_or_path(s).ok());
    let ref_images: Vec<Vec<u8>> = body
        .images
        .unwrap_or_default()
        .iter()
        .filter_map(|s| rad_image::decode_b64_or_path(s).ok())
        .collect();
    let ref_audio = body.audio.as_deref().and_then(|s| rad_image::decode_b64_or_path(s).ok());
    let req = VideoGenRequest {
        prompt: body.prompt,
        negative_prompt: body.negative_prompt,
        width: body.width.unwrap_or(768),
        height: body.height.unwrap_or(448),
        num_frames: body.num_frames.unwrap_or(49),
        fps: body.fps.unwrap_or(24),
        steps: body.steps,
        guidance: body.guidance,
        seed: body.seed,
        turbo: body.turbo.or(Some(true)),
        format: fmt,
        ref_image,
        ref_images,
        ref_audio,
        ref2va: body.ref2va.unwrap_or(false),
        cond_latent_path: body.cond_latent_path,
        save_last_latent_path: body.save_last_latent_path,
    };
    let (tx, rx) = oneshot::channel();
    if vw.tx.send(VideoJob { req, tx }).is_err() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": "video worker closed"})),
        )
            .into_response();
    }
    match rx.await {
        Ok(Ok(res)) => {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&res.bytes);
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "model": vw.model_id,
                    "variant": res.variant.name(),
                    "width": res.width,
                    "height": res.height,
                    "num_frames": res.num_frames,
                    "fps": res.fps,
                    "steps": res.steps,
                    "content_type": res.format.content_type(),
                    "elapsed_secs": res.elapsed_secs,
                    "dit_secs": res.dit_secs,
                    "vae_secs": res.vae_secs,
                    "data": [{ "b64_json": b64 }]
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
            Json(serde_json::json!({"error": "video worker cancelled"})),
        )
            .into_response(),
    }
}

fn estimate_model_bytes_on_disk(path: &str) -> u64 {
    let p = Path::new(path);
    if let Ok(meta) = std::fs::metadata(p) {
        if meta.is_file() {
            return meta.len();
        }
        if meta.is_dir() {
            if let Ok(rd) = std::fs::read_dir(p) {
                let mut total = 0u64;
                for ent in rd.flatten() {
                    if let Ok(em) = ent.metadata() {
                        if em.is_file() {
                            let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
                            if name.ends_with(".gguf") || name.ends_with(".safetensors") || name.ends_with(".bin") {
                                total = total.saturating_add(em.len());
                            }
                        }
                    }
                }
                if total > 0 {
                    return total;
                }
            }
        }
    }
    0
}

pub(crate) async fn cluster_status_endpoint(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let Some(ref cl) = st.cluster else {
        return Json(serde_json::json!({
            "enabled": false,
            "mode": "single-node",
            "hint": "pass --cluster (or RAD_CLUSTER=1) to enable optional HAT-TP multi-device auto-discovery"
        }));
    };
    let peers = cl.snapshot_peers();
    let m = st.ui.get_arch_meta();
    let plan = if m.n_layer > 0 && m.n_embd > 0 {
        let n_head = m.n_head.max(1);
        let n_head_kv = m.n_head_kv.max(1);
        let n_ff = m.n_embd.saturating_mul(3);
        let disk_bytes = estimate_model_bytes_on_disk(&st.ui.active_llm_path());
        let model_bytes = if disk_bytes > 0 {
            disk_bytes
        } else {
            (m.n_layer as u64)
                .saturating_mul(m.n_embd as u64)
                .saturating_mul(m.n_embd as u64)
                .saturating_mul(4)
        };
        Some(build_hat_tp_plan(
            &cl.local,
            &peers,
            n_head,
            n_head_kv,
            n_ff,
            m.n_layer,
            m.n_embd,
            model_bytes,
        ))
    } else {
        None
    };
    Json(serde_json::json!({
        "enabled": true,
        "local": cl.local,
        "peers": peers,
        "plan": plan,
    }))
}

pub(crate) fn run_cluster_cli(opts: &CliOpts, tok_path: &str) -> anyhow::Result<()> {
    let sub = opts.prompt.as_deref().unwrap_or("bench");
    let joins: Vec<String> = opts
        .cluster_join
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let default_model = if opts.model_explicit { Some(opts.model.clone()) } else { None };
    let handler = Arc::new(crate::cluster_run::GpuClusterWorker::new(default_model));
    let rt = ClusterRuntime::start_with_handler(opts.cluster_port, DEFAULT_DISCOVERY_PORT, opts.port, &joins, handler)?;
    eprintln!(
        "rad cluster node={} chip=\"{}\" backend={} bw={:.1} GB/s link={} rpc_port={}",
        rt.local.node_id,
        rt.local.chip,
        rt.local.backend,
        rt.local.mem_bw_gbps,
        rt.local.link.name(),
        rt.local.rpc_port
    );
    match sub {
        "serve" | "worker" | "join" => {
            eprintln!("rad cluster worker listening on 0.0.0.0:{} (auto-discovery UDP:{}, GPU HAT-TP/HAT-PP ready, Ctrl-C to stop)", rt.local.rpc_port, DEFAULT_DISCOVERY_PORT);
            loop {
                std::thread::sleep(std::time::Duration::from_secs(5));
                let ps = rt.snapshot_peers();
                if !ps.is_empty() {
                    eprintln!("rad cluster peers={}", ps.len());
                }
            }
        }
        "run" => crate::cluster_run::run_cluster_e2e(opts, &rt, tok_path),
        _ => {
            let discovered = if joins.is_empty() {
                rt.wait_for_discovery(2500)
            } else {
                rt.snapshot_peers()
            };
            eprintln!("rad cluster discovered {} peer(s)", discovered.len());
            let rep = rt.benchmark_collectives(4096, 60, 18.0)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
    }
}
