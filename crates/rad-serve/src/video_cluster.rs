use std::path::Path;
use std::sync::Arc;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use base64::Engine;
use rad_cluster::{build_hat_tp_plan, ClusterRuntime, DEFAULT_DISCOVERY_PORT};
use rad_video::{H3VideoPipeline, VideoFormat, VideoGenRequest, VideoGenResult};
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot};
use crate::types::AppState;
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

pub(crate) fn spawn_video_worker(opts: &CliOpts) -> anyhow::Result<Option<VideoWorkerHandle>> {
    let Some(ref vpath) = opts.video_model else {
        return Ok(None);
    };
    let dit_p = Path::new(vpath);
    let vae_str = opts.vae.clone().unwrap_or_else(|| {
        let base = if dit_p.is_dir() { dit_p } else { dit_p.parent().unwrap_or(Path::new(".")) };
        base.join("vae").to_string_lossy().into_owned()
    });
    let te_p = opts.text_encoder.as_deref().map(Path::new);
    let tok_p = opts.te_tokenizer.as_deref().map(Path::new);
    let t0 = std::time::Instant::now();
    let mut pipe = H3VideoPipeline::load(
        dit_p,
        Path::new(&vae_str),
        te_p,
        tok_p,
        opts.prefer_q4,
        Some(opts.video_turbo),
        opts.steps,
    )?;
    let variant_name = pipe.variant.name().to_string();
    eprintln!(
        "rad-video H3VideoPipeline ready in {:.2}s (variant={}, q4={})",
        t0.elapsed().as_secs_f64(),
        variant_name,
        opts.prefer_q4
    );
    let (tx, mut rx) = mpsc::unbounded_channel::<VideoJob>();
    std::thread::spawn(move || {
        while let Some(job) = rx.blocking_recv() {
            let res = pipe.generate(&job.req).map_err(|e| format!("{e:#}"));
            let _ = job.tx.send(res);
        }
    });
    Ok(Some(VideoWorkerHandle {
        tx,
        model_id: variant_name,
    }))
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
    let vae_str = opts.vae.clone().unwrap_or_else(|| {
        let base = if dit_p.is_dir() { dit_p } else { dit_p.parent().unwrap_or(Path::new(".")) };
        base.join("vae").to_string_lossy().into_owned()
    });
    let mut pipe = H3VideoPipeline::load(
        dit_p,
        Path::new(&vae_str),
        opts.text_encoder.as_deref().map(Path::new),
        opts.te_tokenizer.as_deref().map(Path::new),
        opts.prefer_q4,
        Some(opts.video_turbo),
        opts.steps,
    )?;
    let out_path = if opts.out_path == "out.png" {
        "out.mp4".to_string()
    } else {
        opts.out_path.clone()
    };
    let req = VideoGenRequest {
        prompt: prompt.to_string(),
        width: opts.width,
        height: opts.height,
        num_frames: opts.video_frames,
        fps: opts.video_fps,
        steps: opts.steps,
        guidance: opts.guidance,
        seed: opts.seed,
        turbo: Some(opts.video_turbo),
        format: VideoFormat::from_ext(&out_path),
    };
    let res = pipe.generate(&req)?;
    std::fs::write(&out_path, &res.bytes)?;
    println!(
        "wrote {} ({}x{}, {} frames @ {}fps, variant={}, steps={}, total={:.2}s, dit={:.2}s, vae={:.2}s)",
        out_path,
        res.width,
        res.height,
        res.num_frames,
        res.fps,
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
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub num_frames: Option<usize>,
    pub fps: Option<usize>,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub seed: Option<u64>,
    pub turbo: Option<bool>,
    pub output_format: Option<String>,
}

pub(crate) async fn openai_videos_generations(
    State(st): State<Arc<AppState>>,
    Json(body): Json<VideoGenHttpReq>,
) -> impl IntoResponse {
    let Some(ref vw) = st.video_worker else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": "no video model loaded (pass --video-model <PATH>)"})),
        )
            .into_response();
    };
    let fmt = VideoFormat::from_ext(body.output_format.as_deref().unwrap_or("mp4"));
    let req = VideoGenRequest {
        prompt: body.prompt,
        width: body.width.unwrap_or(768),
        height: body.height.unwrap_or(448),
        num_frames: body.num_frames.unwrap_or(49),
        fps: body.fps.unwrap_or(24),
        steps: body.steps,
        guidance: body.guidance,
        seed: body.seed,
        turbo: body.turbo.or(Some(true)),
        format: fmt,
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

pub(crate) async fn cluster_status_endpoint(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let Some(ref cl) = st.cluster else {
        return Json(serde_json::json!({
            "enabled": false,
            "mode": "single-node",
            "hint": "pass --cluster (or RAD_CLUSTER=1) to enable optional HAT-TP multi-device auto-discovery"
        }));
    };
    let peers = cl.snapshot_peers();
    let plan = build_hat_tp_plan(&cl.local, &peers, 32, 8, 12288, 48, 4096, 18_000_000_000);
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
