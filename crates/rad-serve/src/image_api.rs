use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use rad_image::{decode_b64_or_path, Flux3Pipeline, ImageFormat, ImageGenRequest, ImageGenResult};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};
use crate::types::{check_auth_keys, next_id, now_unix, AppState};
use crate::ui_state::UiTelemetry;

pub(crate) struct StoredImage {
    pub(crate) bytes: Vec<u8>,
    pub(crate) content_type: &'static str,
}

pub(crate) struct ImageJob {
    pub(crate) req: ImageGenRequest,
    pub(crate) resp_tx: oneshot::Sender<anyhow::Result<ImageGenResult>>,
}

pub(crate) struct ImageWorker {
    pub(crate) model_id: String,
    pub(crate) job_tx: mpsc::UnboundedSender<ImageJob>,
    pub(crate) store: Arc<RwLock<HashMap<String, StoredImage>>>,
    pub(crate) history: Arc<RwLock<HashMap<String, serde_json::Value>>>,
    pub(crate) prompt_num: AtomicU64,
}

impl ImageWorker {
    pub(crate) fn spawn(
        dit_path: PathBuf,
        vae_path: PathBuf,
        te_path: PathBuf,
        tok_path: PathBuf,
        prefer_q4: bool,
        lora_spec: Option<String>,
        ui: Arc<UiTelemetry>,
    ) -> anyhow::Result<Arc<Self>> {
        let model_id = dit_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("flux-3-klein")
            .to_string();
        let worker_id = model_id.clone();
        let (job_tx, mut job_rx) = mpsc::unbounded_channel::<ImageJob>();
        let (init_tx, init_rx) = std::sync::mpsc::channel::<anyhow::Result<()>>();
        std::thread::spawn(move || {
            let mut pipe: Option<Flux3Pipeline> = match Flux3Pipeline::load_with_lora(&dit_path, &vae_path, &te_path, &tok_path, prefer_q4, lora_spec.as_deref()) {
                Ok(p) => {
                    ui.set_image_model_id(worker_id.clone());
                    let _ = init_tx.send(Ok(()));
                    Some(p)
                }
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };
            let mut last_active = Instant::now();
            loop {
                let job = match job_rx.try_recv() {
                    Ok(j) => Some(j),
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => None,
                };
                if let Some(job) = job {
                    if pipe.is_none() {
                        ui.set_image_loading(true);
                        let t0 = Instant::now();
                        match Flux3Pipeline::load_with_lora(&dit_path, &vae_path, &te_path, &tok_path, prefer_q4, lora_spec.as_deref()) {
                            Ok(p) => {
                                pipe = Some(p);
                                ui.set_image_resident(true);
                                ui.push_log("info", "memory", format!("{worker_id} reloaded on demand in {:.2}s", t0.elapsed().as_secs_f64()));
                            }
                            Err(e) => {
                                ui.set_image_loading(false);
                                ui.push_log("error", "memory", format!("{worker_id} reload failed: {e}"));
                                let _ = job.resp_tx.send(Err(e));
                                continue;
                            }
                        }
                    }
                    let res = pipe.as_mut().unwrap().generate(&job.req);
                    last_active = Instant::now();
                    let _ = job.resp_tx.send(res);
                    continue;
                }
                let rt = ui.get_settings();
                let should_unload = ui.take_image_unload()
                    || (pipe.is_some()
                        && rt.smart_unload_enabled
                        && last_active.elapsed().as_secs() >= rt.idle_unload_secs.max(15));
                if should_unload && pipe.take().is_some() {
                    ui.set_image_resident(false);
                    ui.push_log("info", "memory", format!("{worker_id} unloaded to standby"));
                }
                if ui.take_image_load() && pipe.is_none() {
                    ui.set_image_loading(true);
                    let t0 = Instant::now();
                    match Flux3Pipeline::load_with_lora(&dit_path, &vae_path, &te_path, &tok_path, prefer_q4, lora_spec.as_deref()) {
                        Ok(p) => {
                            pipe = Some(p);
                            last_active = Instant::now();
                            ui.set_image_resident(true);
                            ui.push_log("info", "memory", format!("{worker_id} loaded in {:.2}s", t0.elapsed().as_secs_f64()));
                        }
                        Err(e) => {
                            ui.set_image_loading(false);
                            ui.push_log("error", "memory", format!("{worker_id} load failed: {e}"));
                        }
                    }
                }
                let sleep_ms = if pipe.is_some() { 25 } else { 200 };
                std::thread::sleep(Duration::from_millis(sleep_ms));
            }
        });
        init_rx.recv().map_err(|_| anyhow::anyhow!("image worker init channel dropped"))??;
        Ok(Arc::new(Self {
            model_id,
            job_tx,
            store: Arc::new(RwLock::new(HashMap::new())),
            history: Arc::new(RwLock::new(HashMap::new())),
            prompt_num: AtomicU64::new(1),
        }))
    }

    pub(crate) async fn submit(&self, req: ImageGenRequest) -> anyhow::Result<ImageGenResult> {
        let (tx, rx) = oneshot::channel();
        self.job_tx
            .send(ImageJob { req, resp_tx: tx })
            .map_err(|_| anyhow::anyhow!("image worker channel closed"))?;
        rx.await.map_err(|_| anyhow::anyhow!("image worker dropped response"))?
    }

    pub(crate) fn save_image(&self, bytes: Vec<u8>, fmt: ImageFormat) -> String {
        let fname = format!("{}.{}", next_id("img"), fmt.ext());
        if let Ok(mut guard) = self.store.write() {
            if guard.len() > 256 {
                if let Some(old_k) = guard.keys().next().cloned() {
                    guard.remove(&old_k);
                }
            }
            guard.insert(
                fname.clone(),
                StoredImage { bytes, content_type: fmt.content_type() },
            );
        }
        fname
    }
}

pub(crate) fn resolve_flux3_paths(
    image_model: &str,
    vae: Option<&str>,
    text_encoder: Option<&str>,
    te_tokenizer: Option<&str>,
) -> anyhow::Result<(PathBuf, PathBuf, PathBuf, PathBuf)> {
    let mp = Path::new(image_model);
    let root = if mp.is_dir() { mp } else { mp.parent().unwrap_or(Path::new(".")) };
    let find_by_hint = |dir: &Path, hints: &[&str], ext: &str| -> Option<PathBuf> {
        let rd = std::fs::read_dir(dir).ok()?;
        let mut matches: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case(ext)).unwrap_or(false)
                    && {
                        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                        hints.iter().any(|h| name.contains(h))
                    }
            })
            .collect();
        matches.sort();
        matches.into_iter().next()
    };
    let dit_path = if mp.is_file() {
        mp.to_path_buf()
    } else if mp.join("transformer").is_dir() {
        mp.join("transformer")
    } else if let Some(p) = find_by_hint(mp, &["flux2", "flux-2", "flux-3", "flux3", "z-image", "z_image", "qwen-image", "qwen_image", "krea", "minimax", "moss", "sensenova", "mot"], "gguf")
        .or_else(|| find_by_hint(mp, &["flux2", "flux-2", "flux-3", "flux3", "z-image", "z_image", "qwen-image", "qwen_image", "krea", "minimax", "moss", "sensenova", "mot"], "safetensors"))
    {
        p
    } else {
        mp.to_path_buf()
    };
    let is_all_in_one = {
        let low = image_model.to_ascii_lowercase();
        low.contains("sensenova") || low.contains("mot")
    };
    let vae_path = if let Some(v) = vae {
        PathBuf::from(v)
    } else if root.join("vae").is_dir() {
        root.join("vae")
    } else if root.join("ae.safetensors").is_file() {
        root.join("ae.safetensors")
    } else if root.join("flux2-vae.safetensors").is_file() {
        root.join("flux2-vae.safetensors")
    } else if root.join("vae.safetensors").is_file() {
        root.join("vae.safetensors")
    } else if let Some(p) = find_by_hint(root, &["vae", "ae"], "safetensors") {
        p
    } else if is_all_in_one {
        dit_path.clone()
    } else {
        anyhow::bail!("missing --vae path (could not auto-detect vae/ or flux2-vae.safetensors near {image_model})");
    };
    let te_path = if let Some(te) = text_encoder {
        PathBuf::from(te)
    } else if root.join("text_encoder").is_dir() {
        root.join("text_encoder")
    } else if let Some(p) = find_by_hint(root, &["mistral", "qwen", "t5", "gemma"], "gguf") {
        p
    } else if is_all_in_one {
        dit_path.clone()
    } else {
        anyhow::bail!("missing --text-encoder path (could not auto-detect text_encoder/ or text encoder gguf near {image_model})");
    };
    let tok_path = if let Some(tk) = te_tokenizer {
        PathBuf::from(tk)
    } else {
        let te_dir = if te_path.is_dir() { te_path.as_path() } else { te_path.parent().unwrap_or(root) };
        let candidates = [
            te_dir.join("tokenizer.json"),
            root.join("tokenizer/tokenizer.json"),
            root.join("processor/tokenizer.json"),
            root.join("text_encoder/tokenizer.json"),
            root.join("tokenizer.json"),
        ];
        if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
            found
        } else if te_path.is_file()
            && te_path.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")).unwrap_or(false)
        {
            te_path.clone()
        } else {
            anyhow::bail!("missing --te-tokenizer (could not find tokenizer.json)")
        }
    };
    Ok((dit_path, vae_path, te_path, tok_path))
}

fn parse_size_str(s: &str) -> (usize, usize) {
    match s {
        "square_hd" => (1024, 1024),
        "square" => (512, 512),
        "portrait_4_3" => (768, 1024),
        "portrait_16_9" => (576, 1024),
        "landscape_4_3" => (1024, 768),
        "landscape_16_9" => (1024, 576),
        "2k" => (2048, 2048),
        "4k" | "4k_uhd" | "uhd" => (3840, 2160),
        "4k_square" => (4096, 4096),
        "4k_portrait" => (2160, 3840),
        other => {
            if let Some((a, b)) = other.split_once('x').or_else(|| other.split_once('X')) {
                let w = a.trim().parse::<usize>().unwrap_or(1024);
                let h = b.trim().parse::<usize>().unwrap_or(1024);
                (w, h)
            } else {
                (1024, 1024)
            }
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct OpenAiImageReq {
    #[serde(default)]
    pub(crate) prompt: String,
    #[serde(default)]
    pub(crate) negative_prompt: Option<String>,
    #[serde(default)]
    pub(crate) n: Option<usize>,
    #[serde(default)]
    pub(crate) size: Option<String>,
    #[serde(default)]
    pub(crate) width: Option<usize>,
    #[serde(default)]
    pub(crate) height: Option<usize>,
    #[serde(default)]
    pub(crate) response_format: Option<String>,
    #[serde(default)]
    pub(crate) output_format: Option<String>,
    #[serde(default)]
    pub(crate) steps: Option<usize>,
    #[serde(default)]
    pub(crate) num_inference_steps: Option<usize>,
    #[serde(default)]
    pub(crate) guidance_scale: Option<f32>,
    #[serde(default)]
    pub(crate) seed: Option<u64>,
    #[serde(default)]
    pub(crate) image: Option<String>,
    #[serde(default)]
    pub(crate) images: Option<Vec<String>>,
    #[serde(default)]
    pub(crate) mask: Option<String>,
}

pub(crate) async fn openai_images_generations(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<OpenAiImageReq>,
) -> Response {
    if !check_auth_keys(&headers, &st.api_keys) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": {"message": "invalid api key"}}))).into_response();
    }
    let Some(ref worker) = st.image_worker else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": "no image model loaded; start rad serve with --image-model"}})),
        )
            .into_response();
    };
    let ui_cfg = st.ui.get_settings();
    let default_wh = (ui_cfg.flux_default_width, ui_cfg.flux_default_height);
    let (sw, sh) = req.size.as_deref().map(parse_size_str).unwrap_or(default_wh);
    let width = req.width.unwrap_or(sw);
    let height = req.height.unwrap_or(sh);
    let fmt = ImageFormat::from_str_opt(req.output_format.as_deref());
    let resp_fmt = req.response_format.as_deref().unwrap_or("b64_json");
    let count = req.n.unwrap_or(1).clamp(1, 8);
    let steps = req.steps.or(req.num_inference_steps).or(Some(ui_cfg.flux_default_steps));
    let eff_steps = steps.unwrap_or(16);

    let mut refs = Vec::new();
    if let Some(ref single) = req.image {
        if let Ok(b) = decode_b64_or_path(single) {
            refs.push(b);
        }
    }
    if let Some(ref list) = req.images {
        for item in list {
            if let Ok(b) = decode_b64_or_path(item) {
                refs.push(b);
            }
        }
    }

    let mask_image = req.mask.as_deref().and_then(|m| decode_b64_or_path(m).ok());

    let mut data = Vec::with_capacity(count);
    let mut last_timings = json!({});
    for idx in 0..count {
        st.ui.on_image_start(&req.prompt, width, height, eff_steps);
        let gen_req = ImageGenRequest {
            prompt: req.prompt.clone(),
            negative_prompt: req.negative_prompt.clone(),
            width,
            height,
            steps,
            guidance_scale: req.guidance_scale,
            seed: req.seed.map(|s| s.wrapping_add(idx as u64)),
            format: fmt,
            reference_images: refs.clone(),
            mask_image: mask_image.clone(),
        };
        match worker.submit(gen_req).await {
            Ok(res) => {
                last_timings = json!({
                    "text_ms": res.text_ms,
                    "denoise_ms": res.denoise_ms,
                    "vae_ms": res.vae_ms,
                    "total_ms": res.total_ms,
                    "seed": res.seed,
                    "width": res.width,
                    "height": res.height,
                });
                let saved_fname = worker.save_image(res.encoded.clone(), res.format);
                let view_url = format!("/view?filename={saved_fname}");
                st.ui.on_image_finish(
                    &worker.model_id,
                    res.width,
                    res.height,
                    eff_steps,
                    res.text_ms,
                    res.denoise_ms,
                    res.vae_ms,
                    res.total_ms,
                    res.seed,
                    Some(view_url.clone()),
                );
                if resp_fmt == "url" {
                    data.push(json!({
                        "url": view_url,
                        "revised_prompt": req.prompt,
                    }));
                } else {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&res.encoded);
                    data.push(json!({
                        "b64_json": b64,
                        "url": view_url,
                        "revised_prompt": req.prompt,
                    }));
                }
            }
            Err(e) => {
                st.ui.on_image_error(&format!("{e}"));
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": format!("{e}")}})),
                )
                    .into_response();
            }
        }
    }
    Json(json!({
        "created": now_unix(),
        "data": data,
        "timings": last_timings,
    }))
    .into_response()
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum FalImageSize {
    Preset(String),
    Custom { width: usize, height: usize },
}

#[derive(Deserialize)]
pub(crate) struct FalRequest {
    pub(crate) prompt: String,
    #[serde(default)]
    pub(crate) negative_prompt: Option<String>,
    #[serde(default)]
    pub(crate) image_size: Option<FalImageSize>,
    #[serde(default)]
    pub(crate) num_inference_steps: Option<usize>,
    #[serde(default)]
    pub(crate) guidance_scale: Option<f32>,
    #[serde(default)]
    pub(crate) num_images: Option<usize>,
    #[serde(default)]
    pub(crate) seed: Option<u64>,
    #[serde(default)]
    pub(crate) output_format: Option<String>,
    #[serde(default)]
    pub(crate) image_urls: Option<Vec<String>>,
    #[serde(default)]
    pub(crate) mask_url: Option<String>,
    #[serde(default)]
    pub(crate) sync_mode: Option<bool>,
}

pub(crate) async fn fal_flux3_generate(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<FalRequest>,
) -> Response {
    if !check_auth_keys(&headers, &st.api_keys) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "invalid api key"}))).into_response();
    }
    let Some(ref worker) = st.image_worker else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "no image model loaded; start rad serve with --image-model"})),
        )
            .into_response();
    };
    let ui_cfg = st.ui.get_settings();
    let (width, height) = match req.image_size {
        Some(FalImageSize::Preset(ref s)) => parse_size_str(s),
        Some(FalImageSize::Custom { width, height }) => (width, height),
        None => (ui_cfg.flux_default_width, ui_cfg.flux_default_height),
    };
    let eff_steps = req.num_inference_steps.unwrap_or(ui_cfg.flux_default_steps);
    let fmt = ImageFormat::from_str_opt(req.output_format.as_deref());
    let count = req.num_images.unwrap_or(1).clamp(1, 4);
    let inline_data = req.sync_mode.unwrap_or(false);
    let mut refs = Vec::new();
    if let Some(ref urls) = req.image_urls {
        for u in urls {
            if let Ok(b) = decode_b64_or_path(u) {
                refs.push(b);
            }
        }
    }
    let mask_image = req.mask_url.as_deref().and_then(|m| decode_b64_or_path(m).ok());
    let mut images_out = Vec::with_capacity(count);
    let mut last_seed = 0u64;
    let mut total_s = 0.0f64;
    let mut te_s = 0.0f64;
    let mut den_s = 0.0f64;
    let mut vae_s = 0.0f64;
    for idx in 0..count {
        st.ui.on_image_start(&req.prompt, width, height, eff_steps);
        let gen_req = ImageGenRequest {
            prompt: req.prompt.clone(),
            negative_prompt: req.negative_prompt.clone(),
            width,
            height,
            steps: req.num_inference_steps.or(Some(ui_cfg.flux_default_steps)),
            guidance_scale: req.guidance_scale,
            seed: req.seed.map(|s| s.wrapping_add(idx as u64)),
            format: fmt,
            reference_images: refs.clone(),
            mask_image: mask_image.clone(),
        };
        match worker.submit(gen_req).await {
            Ok(res) => {
                last_seed = res.seed;
                total_s += res.total_ms / 1000.0;
                te_s += res.text_ms / 1000.0;
                den_s += res.denoise_ms / 1000.0;
                vae_s += res.vae_ms / 1000.0;
                let saved_fname = worker.save_image(res.encoded.clone(), res.format);
                let view_url = format!("/view?filename={saved_fname}");
                st.ui.on_image_finish(
                    &worker.model_id,
                    res.width,
                    res.height,
                    eff_steps,
                    res.text_ms,
                    res.denoise_ms,
                    res.vae_ms,
                    res.total_ms,
                    res.seed,
                    Some(view_url.clone()),
                );
                let url = if inline_data {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&res.encoded);
                    format!("data:{};base64,{b64}", res.format.content_type())
                } else {
                    view_url
                };
                images_out.push(json!({
                    "url": url,
                    "width": res.width,
                    "height": res.height,
                    "content_type": res.format.content_type(),
                }));
            }
            Err(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{e}")}))).into_response();
            }
        }
    }
    Json(json!({
        "images": images_out,
        "timings": {
            "inference": total_s,
            "text_encoder": te_s,
            "denoise": den_s,
            "vae": vae_s,
        },
        "seed": last_seed,
        "has_nsfw_concepts": vec![false; images_out.len()],
        "prompt": req.prompt,
    }))
    .into_response()
}

#[derive(Deserialize)]
pub(crate) struct ComfyPromptReq {
    pub(crate) prompt: serde_json::Value,
    #[serde(default)]
    #[allow(dead_code)]
    pub(crate) client_id: Option<String>,
}

fn parse_comfy_graph(graph: &serde_json::Value) -> ImageGenRequest {
    let mut pos_prompt = String::new();
    let mut neg_prompt: Option<String> = None;
    let mut width = 1024usize;
    let mut height = 1024usize;
    let mut steps: Option<usize> = None;
    let mut guidance: Option<f32> = None;
    let mut seed: Option<u64> = None;
    if let Some(nodes) = graph.as_object() {
        for (_id, node) in nodes {
            let ct = node.get("class_type").and_then(|v| v.as_str()).unwrap_or("");
            let inp = node.get("inputs");
            if ct.contains("CLIPTextEncode") || ct == "RADFlux3Klein" {
                if let Some(txt) = inp.and_then(|i| i.get("text").or_else(|| i.get("prompt"))).and_then(|v| v.as_str()) {
                    if pos_prompt.is_empty() {
                        pos_prompt = txt.to_string();
                    } else if neg_prompt.is_none() {
                        neg_prompt = Some(txt.to_string());
                    }
                }
            }
            if let Some(i) = inp {
                if let Some(w) = i.get("width").and_then(|v| v.as_u64()) { width = w as usize; }
                if let Some(h) = i.get("height").and_then(|v| v.as_u64()) { height = h as usize; }
                if let Some(s) = i.get("steps").and_then(|v| v.as_u64()) { steps = Some(s as usize); }
                if let Some(c) = i.get("cfg").or_else(|| i.get("guidance")).and_then(|v| v.as_f64()) {
                    guidance = Some(c as f32);
                }
                if let Some(sd) = i.get("seed").or_else(|| i.get("noise_seed")).and_then(|v| v.as_u64()) {
                    seed = Some(sd);
                }
            }
        }
    }
    ImageGenRequest {
        prompt: pos_prompt,
        negative_prompt: neg_prompt,
        width,
        height,
        steps,
        guidance_scale: guidance,
        seed,
        format: ImageFormat::Png,
        reference_images: Vec::new(),
        mask_image: None,
    }
}

pub(crate) async fn comfy_prompt(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ComfyPromptReq>,
) -> Response {
    if !check_auth_keys(&headers, &st.api_keys) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "invalid api key"}))).into_response();
    }
    let Some(ref worker) = st.image_worker else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "no image model loaded; start rad serve with --image-model"})),
        )
            .into_response();
    };
    let prompt_id = next_id("comfy");
    let number = worker.prompt_num.fetch_add(1, Ordering::Relaxed);
    let gen_req = parse_comfy_graph(&req.prompt);
    match worker.submit(gen_req).await {
        Ok(res) => {
            let fname = worker.save_image(res.encoded, res.format);
            let entry = json!({
                "prompt": [number, prompt_id, req.prompt, {}, ["save_image"]],
                "outputs": {
                    "save_image": {
                        "images": [{
                            "filename": fname,
                            "subfolder": "",
                            "type": "output"
                        }]
                    }
                },
                "status": {
                    "status_str": "success",
                    "completed": true,
                    "timings_ms": {
                        "text": res.text_ms,
                        "denoise": res.denoise_ms,
                        "vae": res.vae_ms,
                        "total": res.total_ms,
                    }
                }
            });
            if let Ok(mut h) = worker.history.write() {
                h.insert(prompt_id.clone(), entry);
            }
            Json(json!({
                "prompt_id": prompt_id,
                "number": number,
                "node_errors": {},
            }))
            .into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{e}")}))).into_response(),
    }
}

pub(crate) async fn comfy_history_all(State(st): State<Arc<AppState>>) -> Response {
    let Some(ref worker) = st.image_worker else {
        return Json(json!({})).into_response();
    };
    let map = worker.history.read().map(|g| g.clone()).unwrap_or_default();
    Json(serde_json::Value::Object(map.into_iter().collect())).into_response()
}

pub(crate) async fn comfy_history_one(
    State(st): State<Arc<AppState>>,
    AxumPath(prompt_id): AxumPath<String>,
) -> Response {
    let Some(ref worker) = st.image_worker else {
        return Json(json!({})).into_response();
    };
    if let Ok(g) = worker.history.read() {
        if let Some(v) = g.get(&prompt_id) {
            return Json(json!({ prompt_id: v })).into_response();
        }
    }
    Json(json!({})).into_response()
}

#[derive(Deserialize)]
pub(crate) struct ComfyViewQuery {
    pub(crate) filename: String,
}

pub(crate) async fn comfy_view(
    State(st): State<Arc<AppState>>,
    Query(q): Query<ComfyViewQuery>,
) -> Response {
    let Some(ref worker) = st.image_worker else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if let Ok(g) = worker.store.read() {
        if let Some(img) = g.get(&q.filename) {
            return (
                [(header::CONTENT_TYPE, img.content_type)],
                img.bytes.clone(),
            )
                .into_response();
        }
    }
    StatusCode::NOT_FOUND.into_response()
}

pub(crate) async fn comfy_object_info(State(st): State<Arc<AppState>>) -> Response {
    let loaded = st.image_worker.as_ref().map(|w| w.model_id.as_str()).unwrap_or("none");
    Json(json!({
        "RADFlux3Klein": {
            "input": {
                "required": {
                    "prompt": ["STRING", {"multiline": true}],
                    "width": ["INT", {"default": 1024, "min": 64, "max": 2048, "step": 16}],
                    "height": ["INT", {"default": 1024, "min": 64, "max": 2048, "step": 16}],
                    "steps": ["INT", {"default": 16, "min": 1, "max": 100}],
                    "seed": ["INT", {"default": 0, "min": 0, "max": 18446744073709551615u64}],
                }
            },
            "output": ["IMAGE"],
            "name": "RADFlux3Klein",
            "display_name": format!("RAD FLUX.3 Klein ({loaded})"),
            "category": "RAD",
        }
    }))
    .into_response()
}

pub(crate) async fn comfy_system_stats(State(st): State<Arc<AppState>>) -> Response {
    Json(json!({
        "system": {
            "os": std::env::consts::OS,
            "rad_version": env!("CARGO_PKG_VERSION"),
            "image_model": st.image_worker.as_ref().map(|w| w.model_id.as_str()),
        }
    }))
    .into_response()
}
