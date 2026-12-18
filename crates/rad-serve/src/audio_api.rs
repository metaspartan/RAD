use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine;
use rad_audio::wav::{decode_wav_f32, resample_linear};
use rad_audio::{AudioArch, AudioConfig, AudioFormat, AudioPipeline, AudioRequest, AudioResult};
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot};
use crate::types::AppState;
use crate::ui_state::UiTelemetry;
use crate::CliOpts;

pub(crate) struct AudioJob {
    pub(crate) req: AudioRequest,
    pub(crate) tx: oneshot::Sender<Result<AudioResult, String>>,
}

pub(crate) struct RealtimeAudioJob {
    pub(crate) pcm_i16: Vec<i16>,
    pub(crate) sample_rate: u32,
    pub(crate) prompt: Option<String>,
    pub(crate) voice: Option<String>,
    pub(crate) reset: bool,
    pub(crate) seed: u64,
    pub(crate) tx: oneshot::Sender<Result<(Vec<i16>, u32, String), String>>,
}

#[derive(Clone)]
pub(crate) struct AudioWorkerHandle {
    pub(crate) tx: mpsc::UnboundedSender<AudioJob>,
    pub(crate) rt_tx: mpsc::UnboundedSender<RealtimeAudioJob>,
    pub(crate) model_id: String,
    pub(crate) arch: AudioArch,
    pub(crate) cfg: AudioConfig,
    pub(crate) exited: Arc<AtomicBool>,
}

fn decode_ref_audio(input: &str, target_sr: u32) -> Option<Vec<f32>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let bytes = if Path::new(trimmed).is_file() {
        std::fs::read(trimmed).ok()?
    } else {
        let stripped = trimmed
            .split_once(",")
            .map(|(_, b)| b)
            .unwrap_or(trimmed);
        base64::engine::general_purpose::STANDARD.decode(stripped).ok()?
    };
    let (pcm, sr, ch) = decode_wav_f32(&bytes).ok()?;
    let mono = if ch <= 1 {
        pcm
    } else {
        let c = ch as usize;
        let frames = pcm.len() / c;
        let mut m = Vec::with_capacity(frames);
        for f in 0..frames {
            let mut sum = 0.0f32;
            for k in 0..c {
                sum += pcm[f * c + k];
            }
            m.push(sum / c as f32);
        }
        m
    };
    if sr == target_sr || sr == 0 {
        Some(mono)
    } else {
        Some(resample_linear(&mono, 1, sr, target_sr))
    }
}

pub(crate) fn spawn_audio_worker(
    opts: &CliOpts,
    ui: Arc<UiTelemetry>,
    start_standby: bool,
) -> anyhow::Result<Option<AudioWorkerHandle>> {
    let Some(ref apath) = opts.audio_model else {
        return Ok(None);
    };
    spawn_audio_worker_from_path(PathBuf::from(apath), ui, start_standby, false).map(Some)
}

fn free_vram_bytes() -> Option<usize> {
    let mut free_b: usize = 0;
    let mut tot_b: usize = 0;
    let rc = unsafe { rad_hip::hipMemGetInfo(&mut free_b, &mut tot_b) };
    if rc == rad_hip::HIP_SUCCESS && tot_b > 0 {
        Some(free_b)
    } else {
        None
    }
}

pub(crate) fn spawn_audio_worker_from_path(
    model_path: PathBuf,
    ui: Arc<UiTelemetry>,
    start_standby: bool,
    coexist_llm: bool,
) -> anyhow::Result<AudioWorkerHandle> {
    let cfg = AudioConfig::detect_from_dir(&model_path)?;
    let arch = cfg.arch;
    let model_id = arch.id().to_string();
    let sample_rate = cfg.sample_rate;
    let allow_coexist = coexist_llm
        && cfg.modality == rad_audio::AudioModality::Speech
        && free_vram_bytes().map(|f| f >= 5 * 1024 * 1024 * 1024).unwrap_or(false);
    let (tx, mut rx) = mpsc::unbounded_channel::<AudioJob>();
    let (rt_tx, mut rt_rx) = mpsc::unbounded_channel::<RealtimeAudioJob>();
    let (init_tx, init_rx) = std::sync::mpsc::channel::<anyhow::Result<()>>();
    let exited = Arc::new(AtomicBool::new(false));
    let exited_worker = exited.clone();
    let worker_model_id = model_id.clone();
    std::thread::spawn(move || {
        let mut pipe: Option<AudioPipeline> = if start_standby {
            ui.set_audio_model_id(worker_model_id.clone(), sample_rate);
            ui.set_audio_resident(false);
            ui.push_log(
                "info",
                "memory",
                format!("Audio model ready in standby (smart VRAM swap): {worker_model_id}"),
            );
            let _ = init_tx.send(Ok(()));
            None
        } else {
            ui.set_audio_loading(true);
            if !allow_coexist {
                let _ = ui.acquire_vram_owner(3, 180_000);
            }
            match AudioPipeline::load(&model_path) {
                Ok(p) => {
                    ui.set_audio_model_id(worker_model_id.clone(), p.cfg.sample_rate);
                    ui.set_audio_resident(true);
                    let _ = init_tx.send(Ok(()));
                    Some(p)
                }
                Err(e) => {
                    ui.set_audio_loading(false);
                    if !allow_coexist {
                        ui.release_vram_owner(3);
                    }
                    let _ = init_tx.send(Err(e));
                    exited_worker.store(true, Ordering::SeqCst);
                    return;
                }
            }
        };
        let mut last_active = Instant::now();
        loop {
            let rt_job = match rt_rx.try_recv() {
                Ok(j) => Some(j),
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => None,
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => None,
            };
            if let Some(rjob) = rt_job {
                if pipe.is_none() {
                    ui.set_audio_loading(true);
                    let can_coexist_now = cfg.modality == rad_audio::AudioModality::Speech
                        && free_vram_bytes().map(|f| f >= 5 * 1024 * 1024 * 1024).unwrap_or(false);
                    let was_other = !can_coexist_now && (ui.is_llm_resident() || ui.is_image_resident());
                    if !can_coexist_now && !ui.acquire_vram_owner(3, 180_000) {
                        ui.set_audio_loading(false);
                        ui.push_log("error", "realtime", format!("Timed out waiting for VRAM to load {worker_model_id}"));
                        let _ = rjob.tx.send(Err("timed out waiting for GPU VRAM".to_string()));
                        continue;
                    }
                    if was_other {
                        std::thread::sleep(Duration::from_millis(150));
                    }
                    match AudioPipeline::load(&model_path) {
                        Ok(p) => {
                            ui.set_audio_model_id(worker_model_id.clone(), p.cfg.sample_rate);
                            ui.set_audio_resident(true);
                            pipe = Some(p);
                        }
                        Err(e) => {
                            ui.set_audio_loading(false);
                            if !can_coexist_now {
                                ui.release_vram_owner(3);
                            }
                            ui.push_log("error", "realtime", format!("Audio load failed for {worker_model_id}: {e:#}"));
                            let _ = rjob.tx.send(Err(format!("{e:#}")));
                            continue;
                        }
                    }
                }
                let p_ref = pipe.as_ref().unwrap();
                if rjob.reset {
                    p_ref.reset_realtime_session();
                }
                let res = p_ref
                    .step_realtime_pcm(
                        &rjob.pcm_i16,
                        rjob.sample_rate,
                        rjob.prompt.as_deref(),
                        rjob.voice.as_deref(),
                        rjob.seed,
                    )
                    .map_err(|e| {
                        ui.push_log("error", "realtime", format!("TTS/realtime synthesis failed: {e:#}"));
                        format!("{e:#}")
                    });
                last_active = Instant::now();
                let _ = rjob.tx.send(res);
                continue;
            }
            let job = match rx.try_recv() {
                Ok(j) => Some(j),
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => None,
            };
            if let Some(job) = job {
                if pipe.is_none() {
                    ui.set_audio_loading(true);
                    let was_other = ui.is_llm_resident() || ui.is_image_resident();
                    if !ui.acquire_vram_owner(3, 180_000) {
                        ui.set_audio_loading(false);
                        let _ = job.tx.send(Err("timed out waiting for GPU VRAM".to_string()));
                        continue;
                    }
                    if was_other {
                        std::thread::sleep(Duration::from_millis(150));
                    }
                    let t0 = Instant::now();
                    match AudioPipeline::load(&model_path) {
                        Ok(p) => {
                            ui.set_audio_model_id(worker_model_id.clone(), p.cfg.sample_rate);
                            ui.set_audio_resident(true);
                            ui.push_log(
                                "info",
                                "memory",
                                format!("{worker_model_id} loaded on demand in {:.2}s", t0.elapsed().as_secs_f64()),
                            );
                            pipe = Some(p);
                        }
                        Err(e) => {
                            ui.set_audio_loading(false);
                            ui.release_vram_owner(3);
                            ui.push_log("error", "memory", format!("{worker_model_id} load failed: {e:#}"));
                            let _ = job.tx.send(Err(format!("{e:#}")));
                            continue;
                        }
                    }
                }
                ui.on_audio_start(&job.req.input);
                let res = pipe.as_ref().unwrap().generate(&job.req).map_err(|e| format!("{e:#}"));
                match &res {
                    Ok(r) => ui.on_audio_finish(&worker_model_id, r.sample_rate, r.duration_seconds, r.elapsed_ms, r.rtf),
                    Err(e) => ui.on_audio_error(e),
                }
                last_active = Instant::now();
                let _ = job.tx.send(res);
                if ui.has_audio_unload_pending() && pipe.take().is_some() {
                    let _ = ui.take_audio_unload();
                    if !ui.is_llm_resident() {
                        rad_core::clear_gpu_caches();
                    }
                    ui.set_audio_resident(false);
                    ui.release_vram_owner(3);
                    ui.push_log("info", "memory", format!("{worker_model_id} yielded VRAM"));
                }
                continue;
            }
            let rt = ui.get_settings();
            let should_unload = ui.take_audio_unload()
                || (pipe.is_some()
                    && rt.smart_unload_enabled
                    && last_active.elapsed().as_secs() >= rt.idle_unload_secs.max(15));
            if should_unload && pipe.take().is_some() {
                if !ui.is_llm_resident() {
                    rad_core::clear_gpu_caches();
                }
                ui.set_audio_resident(false);
                ui.release_vram_owner(3);
                ui.push_log("info", "memory", format!("{worker_model_id} unloaded to standby"));
            }
            if ui.take_audio_load() && pipe.is_none() {
                ui.set_audio_loading(true);
                let was_other = ui.is_llm_resident() || ui.is_image_resident();
                if ui.acquire_vram_owner(3, 180_000) {
                    if was_other {
                        std::thread::sleep(Duration::from_millis(150));
                    }
                    let t0 = Instant::now();
                    match AudioPipeline::load(&model_path) {
                        Ok(p) => {
                            pipe = Some(p);
                            last_active = Instant::now();
                            ui.set_audio_model_id(worker_model_id.clone(), sample_rate);
                            ui.set_audio_resident(true);
                            ui.push_log(
                                "info",
                                "memory",
                                format!("{worker_model_id} loaded in {:.2}s", t0.elapsed().as_secs_f64()),
                            );
                        }
                        Err(e) => {
                            ui.set_audio_loading(false);
                            ui.release_vram_owner(3);
                            ui.push_log("error", "memory", format!("{worker_model_id} load failed: {e:#}"));
                        }
                    }
                } else {
                    ui.set_audio_loading(false);
                }
            }
            let sleep_ms = if pipe.is_some() { 25 } else { 200 };
            std::thread::sleep(Duration::from_millis(sleep_ms));
        }
        if pipe.take().is_some() {
            if !ui.is_llm_resident() {
                rad_core::clear_gpu_caches();
            }
            ui.set_audio_resident(false);
            ui.release_vram_owner(3);
        }
        exited_worker.store(true, Ordering::SeqCst);
    });
    init_rx.recv().map_err(|_| anyhow::anyhow!("audio worker init channel dropped"))??;
    Ok(AudioWorkerHandle {
        tx,
        rt_tx,
        model_id,
        arch,
        cfg,
        exited,
    })
}

pub(crate) fn run_audio_cli(opts: &CliOpts) -> anyhow::Result<()> {
    let input_raw = opts
        .prompt
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("rad {} requires text or prompt input", opts.cmd))?;
    let input = if let Some(p) = input_raw.strip_prefix('@') {
        std::fs::read_to_string(p)?
    } else {
        input_raw.to_string()
    };
    let lyrics = match opts.audio_lyrics.as_deref() {
        Some(raw) => {
            if let Some(p) = raw.strip_prefix('@') {
                Some(std::fs::read_to_string(p)?)
            } else {
                Some(raw.to_string())
            }
        }
        None => None,
    };
    let apath = opts
        .audio_model
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("rad {} requires --audio-model <PATH|ALIAS>", opts.cmd))?;
    let pipe = AudioPipeline::load(Path::new(apath))?;
    let out_path = if opts.out_path == "out.png" {
        "out.wav".to_string()
    } else {
        opts.out_path.clone()
    };
    let fmt = AudioFormat::from_str_opt(Path::new(&out_path).extension().and_then(|s| s.to_str()));
    let reference_audio = opts
        .audio_ref
        .as_deref()
        .and_then(|r| decode_ref_audio(r, pipe.cfg.sample_rate));
    let req = AudioRequest {
        input,
        voice: opts.audio_voice.clone(),
        language: opts.audio_language.clone(),
        instructions: opts.audio_instructions.clone(),
        lyrics,
        reference_audio,
        reference_sample_rate: None,
        reference_text: None,
        duration_seconds: opts.audio_duration,
        steps: opts.steps,
        guidance_scale: opts.guidance,
        speed: opts.audio_speed,
        bpm: opts.audio_bpm,
        temperature: None,
        top_k: None,
        repetition_penalty: None,
        seed: opts.seed,
        format: fmt,
        midi_pitches: None,
    };
    let res = pipe.generate(&req)?;
    std::fs::write(&out_path, &res.encoded)?;
    println!(
        "wrote {} ({:?}, {}Hz, {}ch, {:.2}s audio, {} frames, {:.0}ms, RTF={:.3})",
        out_path,
        res.arch,
        res.sample_rate,
        res.channels,
        res.duration_seconds,
        res.frames,
        res.elapsed_ms,
        res.rtf
    );
    Ok(())
}

#[derive(Debug, Deserialize)]
pub(crate) struct SpeechHttpReq {
    #[serde(default)]
    pub model: Option<String>,
    pub input: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub reference_audio: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AudioGenHttpReq {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub lyrics: Option<String>,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub duration_seconds: Option<f32>,
    #[serde(default)]
    pub duration: Option<f32>,
    #[serde(default)]
    pub steps: Option<usize>,
    #[serde(default)]
    pub num_inference_steps: Option<usize>,
    #[serde(default)]
    pub guidance_scale: Option<f32>,
    #[serde(default)]
    pub bpm: Option<f32>,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub reference_audio: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub midi_pitches: Option<Vec<u8>>,
}

fn attach_audio_headers(headers: &mut HeaderMap, res: &AudioResult, model_id: &str) {
    if let Ok(v) = HeaderValue::from_str(res.format.content_type()) {
        headers.insert(header::CONTENT_TYPE, v);
    }
    if let Ok(v) = HeaderValue::from_str(model_id) {
        headers.insert("x-rad-audio-model", v);
    }
    if let Ok(v) = HeaderValue::from_str(&res.sample_rate.to_string()) {
        headers.insert("x-rad-audio-sample-rate", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{:.3}", res.duration_seconds)) {
        headers.insert("x-rad-audio-duration", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{:.1}", res.elapsed_ms)) {
        headers.insert("x-rad-audio-elapsed-ms", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{:.3}", res.rtf)) {
        headers.insert("x-rad-audio-rtf", v);
    }
}

pub(crate) async fn openai_audio_speech(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<SpeechHttpReq>,
) -> Response {
    if !st.security.check_api_headers(&headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"}))).into_response();
    }
    let Some(aw) = st.get_audio_worker() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": "no audio model loaded (select one in Audio Studio or pass --audio-model)"})),
        )
            .into_response();
    };
    let _ = &body.model;
    let want_json = body
        .response_format
        .as_deref()
        .map(|s| s.eq_ignore_ascii_case("b64_json") || s.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    let fmt = AudioFormat::from_str_opt(body.response_format.as_deref());
    let reference_audio = body
        .reference_audio
        .as_deref()
        .and_then(|r| decode_ref_audio(r, aw.cfg.sample_rate));
    let req = AudioRequest {
        input: body.input,
        voice: body.voice,
        language: body.language,
        instructions: body.instructions,
        lyrics: None,
        reference_audio,
        reference_sample_rate: None,
        reference_text: body.reference_text,
        duration_seconds: None,
        steps: None,
        guidance_scale: None,
        speed: body.speed,
        bpm: None,
        temperature: body.temperature,
        top_k: body.top_k,
        repetition_penalty: body.repetition_penalty,
        seed: body.seed,
        format: fmt,
        midi_pitches: None,
    };
    let (tx, rx) = oneshot::channel();
    if aw.tx.send(AudioJob { req, tx }).is_err() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": "audio worker closed"})),
        )
            .into_response();
    }
    match rx.await {
        Ok(Ok(res)) => {
            if want_json {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&res.encoded);
                return (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "model": aw.model_id,
                        "arch": res.arch.id(),
                        "sample_rate": res.sample_rate,
                        "channels": res.channels,
                        "duration_seconds": res.duration_seconds,
                        "frames": res.frames,
                        "elapsed_ms": res.elapsed_ms,
                        "rtf": res.rtf,
                        "content_type": res.format.content_type(),
                        "data": [{ "b64_json": b64 }]
                    })),
                )
                    .into_response();
            }
            let mut resp = (StatusCode::OK, res.encoded.clone()).into_response();
            attach_audio_headers(resp.headers_mut(), &res, &aw.model_id);
            resp
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e})),
        )
            .into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": "audio worker cancelled"})),
        )
            .into_response(),
    }
}

pub(crate) async fn openai_audio_generations(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<AudioGenHttpReq>,
) -> Response {
    if !st.security.check_api_headers(&headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"}))).into_response();
    }
    let Some(aw) = st.get_audio_worker() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": "no audio model loaded (select one in Audio Studio or pass --audio-model)"})),
        )
            .into_response();
    };
    let _ = &body.model;
    let prompt_text = body
        .prompt
        .or(body.input)
        .or(body.text)
        .unwrap_or_default();
    let want_raw = body
        .response_format
        .as_deref()
        .map(|s| s.eq_ignore_ascii_case("wav") || s.eq_ignore_ascii_case("pcm") || s.eq_ignore_ascii_case("raw"))
        .unwrap_or(false);
    let fmt = AudioFormat::from_str_opt(body.response_format.as_deref());
    let reference_audio = body
        .reference_audio
        .as_deref()
        .and_then(|r| decode_ref_audio(r, aw.cfg.sample_rate));
    let req = AudioRequest {
        input: prompt_text,
        voice: body.voice,
        language: body.language,
        instructions: body.instructions,
        lyrics: body.lyrics,
        reference_audio,
        reference_sample_rate: None,
        reference_text: body.reference_text,
        duration_seconds: body.duration_seconds.or(body.duration),
        steps: body.steps.or(body.num_inference_steps),
        guidance_scale: body.guidance_scale,
        speed: body.speed,
        bpm: body.bpm,
        temperature: body.temperature,
        top_k: body.top_k,
        repetition_penalty: body.repetition_penalty,
        seed: body.seed,
        format: fmt,
        midi_pitches: body.midi_pitches,
    };
    let (tx, rx) = oneshot::channel();
    if aw.tx.send(AudioJob { req, tx }).is_err() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": "audio worker closed"})),
        )
            .into_response();
    }
    match rx.await {
        Ok(Ok(res)) => {
            if want_raw {
                let mut resp = (StatusCode::OK, res.encoded.clone()).into_response();
                attach_audio_headers(resp.headers_mut(), &res, &aw.model_id);
                return resp;
            }
            let b64 = base64::engine::general_purpose::STANDARD.encode(&res.encoded);
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "model": aw.model_id,
                    "arch": res.arch.id(),
                    "sample_rate": res.sample_rate,
                    "channels": res.channels,
                    "duration_seconds": res.duration_seconds,
                    "frames": res.frames,
                    "elapsed_ms": res.elapsed_ms,
                    "rtf": res.rtf,
                    "content_type": res.format.content_type(),
                    "audio": {
                        "url": format!("data:{};base64,{}", res.format.content_type(), b64),
                        "content_type": res.format.content_type(),
                        "sample_rate": res.sample_rate,
                        "channels": res.channels,
                        "duration_seconds": res.duration_seconds
                    },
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
            Json(serde_json::json!({"error": "audio worker cancelled"})),
        )
            .into_response(),
    }
}

pub(crate) async fn audio_voices_endpoint(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !st.security.check_api_headers(&headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"}))).into_response();
    }
    let Some(aw) = st.get_audio_worker() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": "no audio model loaded"})),
        )
            .into_response();
    };
    Json(serde_json::json!({
        "model": aw.model_id,
        "arch": aw.arch.id(),
        "modality": format!("{:?}", aw.cfg.modality).to_ascii_lowercase(),
        "sample_rate": aw.cfg.sample_rate,
        "channels": aw.cfg.channels,
        "frame_rate": aw.cfg.frame_rate,
        "voices": aw.cfg.voices,
        "languages": aw.cfg.languages,
        "styles": aw.cfg.styles
    }))
    .into_response()
}
