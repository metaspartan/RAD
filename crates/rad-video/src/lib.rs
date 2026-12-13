pub mod config;
pub mod dit;
pub mod gemma4_te;
pub mod h3_audio_vae;
pub mod h3_upscaler;
pub mod ltx25;
pub mod ltx25_vae;
pub mod musetalk;
pub mod mux;
pub mod umt5;
pub mod vae;
pub mod wan22;
pub mod wan22_vae;

use anyhow::Result;
use rad_core::weights::WeightSource;
use rad_core::{StandardLlm, Tokenizer};
use std::path::Path;
use std::time::Instant;
pub use config::{
    align_h3_frame_count, h3_video_latent_t, res_multistep_step, time_shift_sigma, time_shift_slope,
    H3Scheduler, H3TransformerConfig, H3VaeConfig, H3Variant, H3_IMAGENET_MEAN, H3_IMAGENET_STD,
    H3_LATENTS_MEAN, H3_LATENTS_STD,
};
pub use dit::H3DiT;
pub use gemma4_te::Gemma4TextEncoder;
pub use h3_audio_vae::{decode_wav_stereo_f32, H3AudioVae, H3_AUDIO_SAMPLE_RATE};
pub use h3_upscaler::H3LatentUpscaler;
pub use ltx25::{Ltx25Config, Ltx25DiT, LTX25_DISTILLED_SIGMAS};
pub use ltx25_vae::Ltx25VideoVae;
pub use musetalk::{MuseTalkPipeline, MuseTalkRequest, MuseTalkResult};
pub use mux::{encode_uncompressed_avi, encode_video, encode_video_with_audio, encode_wav_pcm16, VideoFormat};
pub use umt5::Umt5Encoder;
pub use vae::H3Vae3D;
pub use wan22::{Wan22Config, Wan22DiT};
pub use wan22_vae::Wan22Vae3D;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoArch {
    MiniMaxH3,
    Wan22,
    Ltx25,
}

#[derive(Debug, Clone)]
pub struct VideoGenRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: usize,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub seed: Option<u64>,
    pub turbo: Option<bool>,
    pub format: VideoFormat,
    pub ref_image: Option<Vec<u8>>,
    pub ref_images: Vec<Vec<u8>>,
    pub ref_audio: Option<Vec<u8>>,
    pub ref2va: bool,
    pub cond_latent_path: Option<String>,
    pub save_last_latent_path: Option<String>,
}

impl Default for VideoGenRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: None,
            width: 768,
            height: 448,
            num_frames: 49,
            fps: 24,
            steps: None,
            guidance: None,
            seed: None,
            turbo: Some(true),
            format: VideoFormat::Mp4,
            ref_image: None,
            ref_images: Vec::new(),
            ref_audio: None,
            ref2va: false,
            cond_latent_path: None,
            save_last_latent_path: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VideoGenResult {
    pub bytes: Vec<u8>,
    pub format: VideoFormat,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: usize,
    pub steps: usize,
    pub variant: H3Variant,
    pub elapsed_secs: f64,
    pub dit_secs: f64,
    pub vae_secs: f64,
}

enum VideoBackend {
    MiniMaxH3 {
        dit: H3DiT,
        vae: H3Vae3D,
        audio_vae: Option<H3AudioVae>,
        latent_upscaler: Option<H3LatentUpscaler>,
        is_ref2va: bool,
    },
    Wan22 {
        dit: Wan22DiT,
        low_dit: Option<Wan22DiT>,
        vae: Wan22Vae3D,
        umt5: Option<(Umt5Encoder, Tokenizer)>,
    },
    Ltx25 {
        dit: Ltx25DiT,
        vae: Ltx25VideoVae,
        gemma4: Option<(Gemma4TextEncoder, Tokenizer)>,
    },
}

pub struct H3VideoPipeline {
    pub arch: VideoArch,
    pub variant: H3Variant,
    backend: VideoBackend,
    pub scheduler: H3Scheduler,
    text_enc: Option<(StandardLlm, Tokenizer)>,
    prompt_cache: Option<(String, Vec<f32>, usize)>,
}

unsafe impl Send for H3VideoPipeline {}

pub(crate) fn randn_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = ((next_u64() >> 11) as f64 / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < n {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

pub fn detect_video_arch(dit_path: &Path) -> Result<VideoArch> {
    let src = WeightSource::open(dit_path)?;
    if src.has_tensor("patchify_proj.weight")
        || src.has_tensor("model.diffusion_model.patchify_proj.weight")
        || src.has_tensor("diffusion_model.patchify_proj.weight")
        || src.has_tensor("audio_patchify_proj.weight")
    {
        return Ok(VideoArch::Ltx25);
    }
    if src.has_tensor("patch_embedding.weight")
        || src.has_tensor("model.diffusion_model.patch_embedding.weight")
        || src.has_tensor("diffusion_model.patch_embedding.weight")
    {
        return Ok(VideoArch::Wan22);
    }
    Ok(VideoArch::MiniMaxH3)
}

fn detect_wan22_low_path(high_path: &Path) -> Option<std::path::PathBuf> {
    if let Ok(env_p) = std::env::var("RAD_VIDEO_MODEL_LOW") {
        let p = std::path::PathBuf::from(env_p);
        if p.exists() {
            return Some(p);
        }
    }
    let s = high_path.to_string_lossy();
    let pairs = [
        ("high_noise", "low_noise"),
        ("HighNoise", "LowNoise"),
        ("high-noise", "low-noise"),
        ("HIGH_NOISE", "LOW_NOISE"),
    ];
    for (hi, lo) in pairs {
        if s.contains(hi) {
            let cand = std::path::PathBuf::from(s.replace(hi, lo));
            if cand != high_path && cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

fn detect_wan22_low_lora(lora_spec: Option<&str>) -> Option<String> {
    if let Ok(env_l) = std::env::var("RAD_LORA_LOW") {
        if !env_l.trim().is_empty() {
            return Some(env_l);
        }
    }
    let spec = lora_spec?;
    let pairs = [
        ("high_noise", "low_noise"),
        ("HighNoise", "LowNoise"),
        ("high-noise", "low-noise"),
        ("HIGH_NOISE", "LOW_NOISE"),
    ];
    for (hi, lo) in pairs {
        if spec.contains(hi) {
            let cand = spec.replace(hi, lo);
            let path_part = cand.rsplit_once(':').map(|(p, sc)| {
                if sc.parse::<f32>().is_ok() { p } else { cand.as_str() }
            }).unwrap_or(cand.as_str());
            if Path::new(path_part).exists() {
                return Some(cand);
            }
        }
    }
    None
}

const WAN22_LIGHTX2V_4STEP_SIGMAS: [f32; 5] = [1.0, 0.9375001, 0.8333333, 0.625, 0.0];

fn fit_ref_image_rgb(img: image::DynamicImage, width: u32, height: u32, preserve_aspect: bool) -> image::RgbImage {
    let sw = img.width().max(1);
    let sh = img.height().max(1);
    let src_ar = (sw as f32) / (sh as f32);
    let dst_ar = (width.max(1) as f32) / (height.max(1) as f32);
    if !preserve_aspect || (src_ar - dst_ar).abs() / dst_ar <= 0.03 {
        return img.resize_exact(width, height, image::imageops::FilterType::Lanczos3).to_rgb8();
    }
    let scale = ((width as f32) / (sw as f32)).min((height as f32) / (sh as f32));
    let nw = ((sw as f32 * scale).round() as u32).clamp(1, width);
    let nh = ((sh as f32 * scale).round() as u32).clamp(1, height);
    let resized = img.resize_exact(nw, nh, image::imageops::FilterType::Lanczos3).to_rgb8();
    let mut canvas = image::RgbImage::from_pixel(width, height, image::Rgb([8, 8, 10]));
    let ox = (width - nw) / 2;
    let oy = (height - nh) / 2;
    image::imageops::overlay(&mut canvas, &resized, ox as i64, oy as i64);
    canvas
}

fn detect_h3_audio_vae_path(dit_path: &Path, vae_path: &Path) -> Option<std::path::PathBuf> {
    if let Ok(env_p) = std::env::var("RAD_H3_AUDIO_VAE") {
        let p = std::path::PathBuf::from(env_p);
        if p.exists() {
            return Some(p);
        }
    }
    let mut dirs = Vec::new();
    for p in [vae_path, dit_path] {
        let d = if p.is_dir() { p } else { p.parent().unwrap_or(Path::new(".")) };
        if !dirs.iter().any(|x| x == d) {
            dirs.push(d.to_path_buf());
        }
    }
    let names = [
        "minimax_h3_audio_vae_fp32.safetensors",
        "minimax_h3_audio_vae.safetensors",
        "audio_vae.safetensors",
        "audio_vae/diffusion_pytorch_model.safetensors",
        "audio_vae",
    ];
    for d in &dirs {
        for name in &names {
            let cand = d.join(name);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

impl H3VideoPipeline {
    pub fn load(
        dit_path: &Path,
        vae_path: &Path,
        text_enc_path: Option<&Path>,
        tokenizer_path: Option<&Path>,
        prefer_q4: bool,
        turbo: Option<bool>,
        steps: Option<usize>,
    ) -> Result<Self> {
        Self::load_with_lora(dit_path, vae_path, text_enc_path, tokenizer_path, prefer_q4, turbo, steps, None)
    }

    pub fn load_with_lora(
        dit_path: &Path,
        vae_path: &Path,
        text_enc_path: Option<&Path>,
        tokenizer_path: Option<&Path>,
        prefer_q4: bool,
        turbo: Option<bool>,
        steps: Option<usize>,
        lora_spec: Option<&str>,
    ) -> Result<Self> {
        Self::load_with_options(
            dit_path, vae_path, None, text_enc_path, tokenizer_path, prefer_q4, turbo, steps, lora_spec,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_options(
        dit_path: &Path,
        vae_path: &Path,
        audio_vae_path: Option<&Path>,
        text_enc_path: Option<&Path>,
        tokenizer_path: Option<&Path>,
        prefer_q4: bool,
        turbo: Option<bool>,
        steps: Option<usize>,
        lora_spec: Option<&str>,
    ) -> Result<Self> {
        let arch = detect_video_arch(dit_path)?;
        let variant = H3Variant::detect_from_path(dit_path, turbo, steps);
        let (backend, text_enc) = match arch {
            VideoArch::Wan22 => {
                let dit = Wan22DiT::load(dit_path, prefer_q4, lora_spec)?;
                let allow_dual = crate::dit::gpu_total_mem_bytes() >= (40usize << 30)
                    || std::env::var("RAD_WAN22_FORCE_DUAL").map(|v| v == "1").unwrap_or(false);
                let low_dit = match detect_wan22_low_path(dit_path) {
                    Some(lp) if allow_dual => {
                        let low_lora = detect_wan22_low_lora(lora_spec);
                        let is_high_specific = lora_spec
                            .map(|s| s.to_ascii_lowercase().contains("high"))
                            .unwrap_or(false);
                        let eff_low_lora = match low_lora.as_deref() {
                            Some(ll) => Some(ll),
                            None if is_high_specific => None,
                            None => lora_spec,
                        };
                        Some(Wan22DiT::load(&lp, prefer_q4, eff_low_lora)?)
                    }
                    Some(lp) => {
                        eprintln!(
                            "[rad-video] skipping dual-MoE low_dit {} to fit GPU VRAM (<40 GB; set RAD_WAN22_FORCE_DUAL=1 to override)",
                            lp.display()
                        );
                        None
                    }
                    None => None,
                };
                let vae = Wan22Vae3D::load(vae_path)?;
                let umt5 = match (text_enc_path, tokenizer_path) {
                    (Some(tp), Some(tokp)) if tp.exists() && tokp.exists() => {
                        let enc = Umt5Encoder::load(tp, prefer_q4)?;
                        let tok = Tokenizer::from_file(tokp)
                            .map_err(|e| anyhow::anyhow!("wan22 tokenizer {}: {e}", tokp.display()))?;
                        Some((enc, tok))
                    }
                    _ => None,
                };
                (VideoBackend::Wan22 { dit, low_dit, vae, umt5 }, None)
            }
            VideoArch::Ltx25 => {
                let dit = Ltx25DiT::load(dit_path, prefer_q4, lora_spec)?;
                let vae = Ltx25VideoVae::load(vae_path)?;
                let mut gemma4 = None;
                let mut text_enc = None;
                if let Some(tp) = text_enc_path {
                    if tp.exists() {
                        let is_gemma4_st = WeightSource::open(tp)
                            .map(|ws| ws.has_tensor("text_embedding_projection.video_aggregate_embed.weight"))
                            .unwrap_or(false);
                        if is_gemma4_st {
                            let enc = Gemma4TextEncoder::load(tp, prefer_q4)?;
                            let tok = if let Some(tokp) = tokenizer_path.filter(|p| p.exists()) {
                                Tokenizer::from_file(tokp)
                                    .map_err(|e| anyhow::anyhow!("ltx25 tokenizer {}: {e}", tokp.display()))?
                            } else if let Some(ref raw_tok) = enc.embedded_tokenizer_json {
                                Tokenizer::from_bytes(raw_tok)
                                    .map_err(|e| anyhow::anyhow!("ltx25 embedded tokenizer: {e}"))?
                            } else {
                                anyhow::bail!("ltx25 requires tokenizer_json in text encoder or --te-tokenizer");
                            };
                            gemma4 = Some((enc, tok));
                        } else if let Some(tokp) = tokenizer_path.filter(|p| p.exists()) {
                            let llm = StandardLlm::load_encoder(tp, 512, 48, prefer_q4)?;
                            let tok = Tokenizer::from_file(tokp)
                                .map_err(|e| anyhow::anyhow!("ltx25 tokenizer {}: {e}", tokp.display()))?;
                            text_enc = Some((llm, tok));
                        }
                    }
                }
                (VideoBackend::Ltx25 { dit, vae, gemma4 }, text_enc)
            }
            VideoArch::MiniMaxH3 => {
                let dit = H3DiT::load(dit_path, prefer_q4, lora_spec)?;
                let vae = H3Vae3D::load(vae_path, prefer_q4)?;
                let avae_p = audio_vae_path
                    .filter(|p| p.exists())
                    .map(|p| p.to_path_buf())
                    .or_else(|| detect_h3_audio_vae_path(dit_path, vae_path));
                let audio_vae = match avae_p {
                    Some(ref p) => Some(H3AudioVae::load(p, true)?),
                    None => None,
                };
                let latent_upscaler = match std::env::var("RAD_H3_LATENT_UPSCALER") {
                    Ok(p) if !p.trim().is_empty() && Path::new(p.trim()).exists() => {
                        Some(H3LatentUpscaler::load(Path::new(p.trim()))?)
                    }
                    _ => None,
                };
                let dit_low = dit_path.to_string_lossy().to_ascii_lowercase();
                let is_ref2va = dit_low.contains("ref2v") || dit_low.contains("r2v");
                let text_enc = match (text_enc_path, tokenizer_path) {
                    (Some(tp), Some(tokp)) => {
                        let force_te_q8 = std::env::var("RAD_H3_TE_Q8").map(|v| v == "1").unwrap_or(false)
                            || std::env::var("RAD_H3_Q8").map(|v| v == "1").unwrap_or(false);
                        let force_te_q4 = std::env::var("RAD_H3_Q4").map(|v| v == "1").unwrap_or(false);
                        let te_q4 = if force_te_q8 {
                            false
                        } else if force_te_q4 {
                            true
                        } else {
                            prefer_q4
                        };
                        let llm = StandardLlm::load_encoder(tp, 1024, 50, te_q4)?;
                        let tok = Tokenizer::from_file(tokp)
                            .map_err(|e| anyhow::anyhow!("h3 tokenizer {}: {e}", tokp.display()))?;
                        Some((llm, tok))
                    }
                    _ => None,
                };
                (VideoBackend::MiniMaxH3 { dit, vae, audio_vae, latent_upscaler, is_ref2va }, text_enc)
            }
        };
        let h3_shift = std::env::var("RAD_H3_SHIFT")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|&v| v > 0.0)
            .unwrap_or_else(|| {
                let lora_hi = lora_spec
                    .map(|s| {
                        let lo = s.to_ascii_lowercase();
                        lo.contains("768p") || lo.contains("720p")
                    })
                    .unwrap_or(false);
                let dit_hi = {
                    let lo = dit_path.to_string_lossy().to_ascii_lowercase();
                    lo.contains("768p") || lo.contains("720p")
                };
                if lora_hi || dit_hi {
                    6.0
                } else {
                    12.0
                }
            });
        let scheduler = H3Scheduler::new(variant, match arch {
            VideoArch::Wan22 => 5.0,
            VideoArch::Ltx25 => 2.05,
            VideoArch::MiniMaxH3 => h3_shift,
        });
        Ok(Self { arch, variant, backend, scheduler, text_enc, prompt_cache: None })
    }

    fn encode_prompt_dim(&mut self, prompt: &str, text_dim: usize) -> Result<(Vec<f32>, usize)> {
        if let Some((ref cached_p, ref cached_e, cached_n)) = self.prompt_cache {
            if cached_p == prompt && cached_e.len() == cached_n * text_dim {
                return Ok((cached_e.clone(), cached_n));
            }
        }
        if let VideoBackend::Wan22 { ref umt5, .. } = self.backend {
            if let Some((ref enc, ref tok)) = umt5 {
                let e = tok.encode(prompt, true).map_err(|err| anyhow::anyhow!("umt5 encode: {err}"))?;
                let mut ids: Vec<i32> = e.get_ids().iter().map(|&x| x as i32).collect();
                if ids.len() >= 512 { ids.truncate(511); }
                if ids.last().copied() != Some(1) { ids.push(1); }
                let hs = enc.encode_ids(&ids)?;
                let pad_len = 512usize;
                let mut padded = vec![0.0f32; pad_len * text_dim];
                let copy_n = hs.len().min(padded.len());
                padded[..copy_n].copy_from_slice(&hs[..copy_n]);
                self.prompt_cache = Some((prompt.to_string(), padded.clone(), pad_len));
                return Ok((padded, pad_len));
            }
        }
        if let Some((ref mut llm, ref tok)) = self.text_enc {
            let enc = tok
                .encode(prompt, false)
                .map_err(|e| anyhow::anyhow!("video encode failed: {e}"))?;
            let mut ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
            if ids.is_empty() {
                ids.push(llm.cfg.pad_token_id);
            }
            if ids.len() > 1024 {
                ids.truncate(1024);
            }
            let seq = ids.len();
            let pos_ids: Vec<i32> = (0..seq as i32).collect();
            let attn_mask = vec![1i32; seq];
            let target_layer = llm.cfg.n_layer;
            let hs = llm.encode_hidden_layers(&ids, &pos_ids, &attn_mask, &[target_layer])?;
            let mut out = vec![0.0f32; seq * text_dim];
            let src_d = llm.cfg.n_embd.min(text_dim);
            for t in 0..seq {
                let s_off = t * llm.cfg.n_embd;
                let d_off = t * text_dim;
                if s_off + src_d <= hs.len() {
                    out[d_off..d_off + src_d].copy_from_slice(&hs[s_off..s_off + src_d]);
                }
            }
            self.prompt_cache = Some((prompt.to_string(), out.clone(), seq));
            return Ok((out, seq));
        }
        Err(anyhow::anyhow!(
            "no text encoder loaded for {:?}; provide --text-encoder weights",
            self.arch
        ))
    }

    pub fn generate(&mut self, req: &VideoGenRequest) -> Result<VideoGenResult> {
        let t0 = Instant::now();
        let seed = req.seed.unwrap_or(42);
        match self.arch {
            VideoArch::Wan22 => {
                let text_dim = match self.backend {
                    VideoBackend::Wan22 { ref dit, .. } => dit.cfg.text_dim,
                    _ => unreachable!(),
                };
                let (txt_emb, txt_len) = self.encode_prompt_dim(&req.prompt, text_dim)?;
                let guidance = match self.backend {
                    VideoBackend::Wan22 { ref dit, .. } => req.guidance.unwrap_or(dit.cfg.default_guidance),
                    _ => unreachable!(),
                };
                let neg_emb = if guidance > 1.01 {
                    let np = req.negative_prompt.as_deref().unwrap_or("");
                    Some(self.encode_prompt_dim(np, text_dim)?.0)
                } else {
                    None
                };
                let VideoBackend::Wan22 { ref mut dit, ref mut low_dit, ref vae, .. } = self.backend else { unreachable!() };
                let sd = vae.spatial_downsample;
                let td = vae.temporal_downsample;
                let align = sd * dit.cfg.patch_size[1].max(dit.cfg.patch_size[2]);
                let width = ((req.width.max(align) + align / 2) / align) * align;
                let height = ((req.height.max(align) + align / 2) / align) * align;
                let f_lat = ((req.num_frames.max(1) - 1) / td) + 1;
                let h_lat = height / sd;
                let w_lat = width / sd;
                let steps = req.steps.unwrap_or(dit.cfg.default_steps).max(1);
                let sigmas = if steps == 4 && dit.cfg.default_steps == 4 {
                    WAN22_LIGHTX2V_4STEP_SIGMAS.to_vec()
                } else {
                    let sched = H3Scheduler::new(self.variant, dit.cfg.shift);
                    sched.build_sigmas(steps)
                };
                let is_i2v_concat = dit.cfg.in_dim == dit.cfg.out_dim * 2 + 4;
                let init_lat = randn_vec(dit.cfg.out_dim * f_lat * h_lat * w_lat, seed);
                let ref_img_bytes = req.ref_image.as_deref().or_else(|| req.ref_images.first().map(|v| v.as_slice()));
                let (first_frame_lat, i2v_cond) = if let Some(ref_bytes) = ref_img_bytes {
                    let img = image::load_from_memory(ref_bytes)?
                        .resize_exact(width as u32, height as u32, image::imageops::FilterType::Lanczos3)
                        .to_rgb8();
                    if is_i2v_concat {
                        let cy = vae.encode_i2v_cond_rgb(img.as_raw(), width, height, req.num_frames, f_lat, h_lat, w_lat)?;
                        (None, Some(cy))
                    } else {
                        (Some(vae.encode_first_frame_rgb(img.as_raw(), width, height, h_lat, w_lat)?), None)
                    }
                } else {
                    (None, None)
                };
                let boundary_ratio = std::env::var("RAD_WAN_BOUNDARY")
                    .ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(if is_i2v_concat { 0.900 } else { 0.875 });
                let uncond = neg_emb;
                let t_dit0 = Instant::now();
                let latents = dit.denoise_latents_moe(
                    low_dit.as_mut(),
                    &init_lat,
                    first_frame_lat.as_deref(),
                    i2v_cond.as_deref(),
                    f_lat,
                    h_lat,
                    w_lat,
                    &txt_emb,
                    uncond.as_deref(),
                    txt_len,
                    &sigmas,
                    guidance,
                    boundary_ratio,
                )?;
                let dit_secs = t_dit0.elapsed().as_secs_f64();
                let t_vae0 = Instant::now();
                let (frames, out_w, out_h) = vae.decode_frames(&latents, f_lat, h_lat, w_lat)?;
                let vae_secs = t_vae0.elapsed().as_secs_f64();
                let (bytes, actual_fmt) = encode_video(&frames, out_w, out_h, req.fps, req.format)?;
                Ok(VideoGenResult {
                    bytes, format: actual_fmt, width: out_w, height: out_h,
                    num_frames: frames.len(), fps: req.fps, steps, variant: self.variant,
                    elapsed_secs: t0.elapsed().as_secs_f64(), dit_secs, vae_secs,
                })
            }
            VideoArch::Ltx25 => {
                let (v_txt_emb, a_txt_emb, txt_len) = {
                    let g4_out = match self.backend {
                        VideoBackend::Ltx25 { ref gemma4, .. } => {
                            if let Some((ref enc, ref tok)) = gemma4 {
                                let e = tok
                                    .encode(req.prompt.trim(), true)
                                    .map_err(|err| anyhow::anyhow!("gemma4 encode: {err}"))?;
                                let mut ids: Vec<i32> = e.get_ids().iter().map(|&x| x as i32).collect();
                                if ids.first().copied() != Some(2) {
                                    ids.insert(0, 2);
                                }
                                if ids.len() > 1024 {
                                    ids.truncate(1024);
                                }
                                Some(enc.encode_video_audio_projections(&ids)?)
                            } else {
                                None
                            }
                        }
                        _ => unreachable!(),
                    };
                    if let Some((ve, ae, seq)) = g4_out {
                        (ve, ae, seq)
                    } else {
                        let text_dim = match self.backend {
                            VideoBackend::Ltx25 { ref dit, .. } => dit.cfg.caption_dim,
                            _ => unreachable!(),
                        };
                        let (te, tl) = self.encode_prompt_dim(&req.prompt, text_dim)?;
                        (te, None, tl)
                    }
                };
                let VideoBackend::Ltx25 { ref mut dit, ref vae, .. } = self.backend else { unreachable!() };
                let sd = vae.spatial_downsample;
                let td = vae.temporal_downsample;
                let width = ((req.width.max(sd) + sd / 2) / sd) * sd;
                let height = ((req.height.max(sd) + sd / 2) / sd) * sd;
                let f_lat = ((req.num_frames.max(1) - 1) / td) + 1;
                let h_lat = height / sd;
                let w_lat = width / sd;
                let steps = req.steps.unwrap_or(dit.cfg.default_steps).max(1);
                let sigmas = if dit.cfg.is_distilled && steps == 8 {
                    LTX25_DISTILLED_SIGMAS.to_vec()
                } else {
                    H3Scheduler::new(self.variant, 2.05).build_sigmas(steps)
                };
                let v_init = randn_vec(f_lat * h_lat * w_lat * dit.cfg.v_in_ch, seed);
                let duration_s = (req.num_frames.max(1) as f32) / (req.fps.max(1) as f32);
                let a_len = if dit.has_audio() { ((duration_s * 25.0).round() as usize).max(1) } else { 0 };
                let a_init = if a_len > 0 { Some(randn_vec(a_len * dit.cfg.a_in_ch, seed.wrapping_add(1))) } else { None };
                let t_dit0 = Instant::now();
                let (v_lat, a_lat) = dit.denoise_av(
                    &v_init, a_init.as_deref(), f_lat, h_lat, w_lat, a_len,
                    &v_txt_emb, a_txt_emb.as_deref(), txt_len, req.fps as f32, &sigmas,
                )?;
                let dit_secs = t_dit0.elapsed().as_secs_f64();
                let t_vae0 = Instant::now();
                let (frames, out_w, out_h) = vae.decode_frames(&v_lat, f_lat, h_lat, w_lat)?;
                if a_lat.is_some() {
                    eprintln!("rad-video ltx25: audio VAE decoder not loaded; exporting video stream only");
                }
                let vae_secs = t_vae0.elapsed().as_secs_f64();
                let (bytes, actual_fmt) = encode_video_with_audio(&frames, out_w, out_h, req.fps, req.format, None)?;
                Ok(VideoGenResult {
                    bytes, format: actual_fmt, width: out_w, height: out_h,
                    num_frames: frames.len(), fps: req.fps, steps, variant: self.variant,
                    elapsed_secs: t0.elapsed().as_secs_f64(), dit_secs, vae_secs,
                })
            }
            VideoArch::MiniMaxH3 => {
                let (text_dim, backend_ref2va) = match self.backend {
                    VideoBackend::MiniMaxH3 { ref dit, is_ref2va, .. } => (dit.cfg.text_dim, is_ref2va),
                    _ => unreachable!(),
                };
                let use_ref2va = backend_ref2va || req.ref2va;
                let n_img_refs = if !req.ref_images.is_empty() {
                    req.ref_images.len()
                } else if req.ref_image.is_some() {
                    1
                } else {
                    0
                };
                let audio_lock = req.ref_audio.is_some()
                    && std::env::var("RAD_H3_AUDIO_LOCK").map(|v| v != "0").unwrap_or(true);
                let keep_ref_aud = std::env::var("RAD_H3_KEEP_REF_AUD").map(|v| v == "1").unwrap_or(false);
                let has_ref_aud_tag = req.ref_audio.is_some() && (!audio_lock || keep_ref_aud);
                let effective_prompt = if use_ref2va
                    && (n_img_refs > 0 || has_ref_aud_tag)
                    && !req.prompt.trim_start().starts_with("<Picture ")
                    && !req.prompt.trim_start().starts_with("<Audio ")
                {
                    let mut pfx = String::new();
                    for i in 1..=n_img_refs {
                        pfx.push_str(&format!("<Picture {i}>: "));
                    }
                    if has_ref_aud_tag {
                        pfx.push_str("<Audio 1>: ");
                    }
                    format!("{pfx}{}", req.prompt)
                } else {
                    req.prompt.clone()
                };
                let (txt_emb, txt_len) = self.encode_prompt_dim(&effective_prompt, text_dim)?;
                let active_variant = match req.turbo {
                    Some(true) if matches!(self.variant, H3Variant::Base) => match req.steps {
                        Some(s) if s <= 4 => H3Variant::Turbo4Step,
                        Some(s) if s <= 6 => H3Variant::Turbo6Step,
                        _ => H3Variant::Turbo8Step,
                    },
                    _ => self.variant,
                };
                let steps = req.steps.unwrap_or_else(|| active_variant.default_steps());
                let guidance = req.guidance.unwrap_or_else(|| active_variant.default_guidance());
                let uncond = if guidance > 1.01 {
                    let neg_p = req.negative_prompt.as_deref().unwrap_or("");
                    let (mut ne, nl) = self.encode_prompt_dim(neg_p, text_dim)?;
                    if nl < txt_len {
                        ne.resize(txt_len * text_dim, 0.0);
                    } else if nl > txt_len {
                        ne.truncate(txt_len * text_dim);
                    }
                    Some(ne)
                } else {
                    None
                };
                let VideoBackend::MiniMaxH3 { ref mut dit, ref mut vae, ref audio_vae, ref latent_upscaler, .. } = self.backend else { unreachable!() };
                let sd = vae.cfg.spatial_downsample.max(16);
                let td = vae.cfg.temporal_downsample.max(4);
                let p_h = dit.cfg.patch_size[1].max(2);
                let p_w = dit.cfg.patch_size[2].max(2);
                let align = sd * p_h.max(p_w);
                let width = ((req.width.max(align) + align / 2) / align) * align;
                let height = ((req.height.max(align) + align / 2) / align) * align;
                let (aligned_frames, f_lat, audio_t) = if dit.is_fl2va_real {
                    let fc = align_h3_frame_count(req.num_frames);
                    let fl = h3_video_latent_t(fc);
                    let at = (((fc as f32) / (req.fps.max(1) as f32)) * 40.0).round() as usize;
                    (fc, fl, at)
                } else {
                    (req.num_frames, (req.num_frames.max(td) + td - 1) / td, 0)
                };
                let h_lat = height / sd;
                let w_lat = width / sd;
                let c = dit.cfg.in_channels;

                let sched = H3Scheduler::new(active_variant, self.scheduler.shift);
                let sigmas = sched.build_sigmas(steps);
                let latents = randn_vec(c * f_lat * h_lat * w_lat, seed);
                let audio_init = if audio_t > 0 {
                    Some(randn_vec(audio_t * 2 * dit.cfg.audio_in_channels, seed.wrapping_add(1)))
                } else {
                    None
                };
                let cond_path = req.cond_latent_path.clone().or_else(|| std::env::var("RAD_H3_COND_LATENT").ok());
                let ref_img_slices: Vec<&[u8]> = if !req.ref_images.is_empty() {
                    req.ref_images.iter().map(|v| v.as_slice()).collect()
                } else if let Some(ref b) = req.ref_image {
                    vec![b.as_slice()]
                } else {
                    Vec::new()
                };
                let cond_latent_storage: Option<(Vec<f32>, usize)> = if !ref_img_slices.is_empty() {
                    let n_ref = ref_img_slices.len();
                    let hw = h_lat * w_lat;
                    let mut packed = vec![0.0f32; c * n_ref * hw];
                    for (ri, ref_bytes) in ref_img_slices.iter().enumerate() {
                        let decoded = image::load_from_memory(ref_bytes)?;
                        let img = fit_ref_image_rgb(decoded, width as u32, height as u32, use_ref2va);
                        let mut v = vae.encode_first_frame_rgb(img.as_raw(), width, height)?;
                        let noise = randn_vec(v.len(), seed.wrapping_add(ri as u64));
                        for (x, n) in v.iter_mut().zip(noise.iter()) {
                            *x = 0.999 * (*x) + 0.001 * (*n);
                        }
                        for ch in 0..c {
                            let src_off = ch * hw;
                            let dst_off = (ch * n_ref + ri) * hw;
                            packed[dst_off..dst_off + hw].copy_from_slice(&v[src_off..src_off + hw]);
                        }
                    }
                    Some((packed, n_ref))
                } else {
                    cond_path.and_then(|p| {
                        let raw = std::fs::read(&p).ok()?;
                        let expect = c * h_lat * w_lat * 4;
                        if raw.len() != expect { return None; }
                        let mut v = vec![0.0f32; c * h_lat * w_lat];
                        for (i, ch) in raw.chunks_exact(4).enumerate() {
                            v[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        }
                        let noise = randn_vec(v.len(), seed);
                        for (x, n) in v.iter_mut().zip(noise.iter()) {
                            *x = 0.999 * (*x) + 0.001 * (*n);
                        }
                        Some((v, 1usize))
                    })
                };
                let ref_audio_storage: Option<(Vec<f32>, usize)> = if let Some(ref abytes) = req.ref_audio {
                    let av = audio_vae.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("MiniMax-H3 --audio requires H3 Audio VAE (--audio-vae or minimax_h3_audio_vae_fp32.safetensors)")
                    })?;
                    let max_lat = if audio_t > 0 { Some(audio_t) } else { None };
                    Some(av.encode_wav_stereo_bytes(abytes, max_lat)?)
                } else {
                    None
                };
                let _ = aligned_frames;

                let t_dit0 = Instant::now();
                let (latents, gen_aud_lat) = dit.denoise_latents_fl2va_av(
                    &latents,
                    cond_latent_storage.as_ref().map(|(v, cf)| (v.as_slice(), *cf)),
                    ref_audio_storage.as_ref().map(|(v, rt)| (v.as_slice(), *rt)),
                    audio_init.as_deref(),
                    audio_t,
                    f_lat, h_lat, w_lat, &txt_emb, uncond.as_deref(), txt_len, &sigmas, guidance,
                    sched.shift,
                    use_ref2va,
                )?;
                let dit_secs = t_dit0.elapsed().as_secs_f64();

                let save_path = req.save_last_latent_path.clone().or_else(|| std::env::var("RAD_H3_SAVE_LAST_LATENT").ok());
                if let Some(save_p) = save_path {
                    let mut last_f = vec![0u8; c * h_lat * w_lat * 4];
                    let hw = h_lat * w_lat;
                    for ch in 0..c {
                        let src_off = (ch * f_lat + (f_lat - 1)) * hw;
                        let dst_off = ch * hw * 4;
                        for j in 0..hw {
                            let b = latents[src_off + j].to_le_bytes();
                            last_f[dst_off + j * 4..dst_off + j * 4 + 4].copy_from_slice(&b);
                        }
                    }
                    let _ = std::fs::write(&save_p, &last_f);
                }

                let t_vae0 = Instant::now();
                let prof_vid = std::env::var("RAD_VIDEO_PROFILE").map(|v| v != "0").unwrap_or(false);
                let mut t_up_s = 0.0f64;
                let mut t_ref_s = 0.0f64;
                let (dec_lat, dec_h_lat, dec_w_lat) = if let Some(ref up) = latent_upscaler {
                    let (tw, th) = std::env::var("RAD_H3_UPSCALE_SIZE")
                        .ok()
                        .and_then(|s| {
                            let mut it = s.split(['x', 'X', ',']);
                            let wv = it.next()?.trim().parse::<usize>().ok()?;
                            let hv = it.next()?.trim().parse::<usize>().ok()?;
                            Some((wv, hv))
                        })
                        .unwrap_or((1920, 1088));
                    let up_w = ((tw.max(align) + align / 2) / align) * align;
                    let up_h = ((th.max(align) + align / 2) / align) * align;
                    let up_w_lat = up_w / sd;
                    let up_h_lat = up_h / sd;
                    let t_u0 = Instant::now();
                    let mut up_lat = up.upscale_latents(&latents, f_lat, h_lat, w_lat, up_h_lat, up_w_lat)?;
                    t_up_s = t_u0.elapsed().as_secs_f64();
                    let refine_steps = std::env::var("RAD_H3_REFINE_STEPS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(4);
                    if refine_steps > 0 {
                        let t_r0 = Instant::now();
                        let sigma0 = std::env::var("RAD_H3_REFINE_SIGMA")
                            .ok()
                            .and_then(|v| v.parse::<f32>().ok())
                            .unwrap_or(0.55)
                            .clamp(0.05, 0.98);
                        let up_cond: Option<(Vec<f32>, usize)> = if !ref_img_slices.is_empty() {
                            let n_ref = ref_img_slices.len();
                            let hw_u = up_h_lat * up_w_lat;
                            let mut packed = vec![0.0f32; c * n_ref * hw_u];
                            for (ri, ref_bytes) in ref_img_slices.iter().enumerate() {
                                let decoded = image::load_from_memory(ref_bytes)?;
                                let img = fit_ref_image_rgb(decoded, up_w as u32, up_h as u32, use_ref2va);
                                let mut v = vae.encode_first_frame_rgb(img.as_raw(), up_w, up_h)?;
                                let noise = randn_vec(v.len(), seed.wrapping_add(100 + ri as u64));
                                for (x, n) in v.iter_mut().zip(noise.iter()) {
                                    *x = 0.999 * (*x) + 0.001 * (*n);
                                }
                                for ch in 0..c {
                                    let src_off = ch * hw_u;
                                    let dst_off = (ch * n_ref + ri) * hw_u;
                                    packed[dst_off..dst_off + hw_u].copy_from_slice(&v[src_off..src_off + hw_u]);
                                }
                            }
                            Some((packed, n_ref))
                        } else {
                            None
                        };
                        let ref_noise = randn_vec(up_lat.len(), seed.wrapping_add(777));
                        for i in 0..up_lat.len() {
                            up_lat[i] = (1.0 - sigma0) * up_lat[i] + sigma0 * ref_noise[i];
                        }
                        let sigma_a0 = time_shift_sigma(sigma0, sched.shift, 3.0);
                        let ref_aud_init: Option<Vec<f32>> = gen_aud_lat.as_ref().map(|ga| {
                            let an = randn_vec(ga.len(), seed.wrapping_add(778));
                            ga.iter()
                                .zip(an.iter())
                                .map(|(&g, &n)| (1.0 - sigma_a0) * g + sigma_a0 * n)
                                .collect()
                        });
                        let mut ref_sigmas = Vec::with_capacity(refine_steps + 1);
                        let t0 = sigma0 / (sched.shift - (sched.shift - 1.0) * sigma0);
                        for i in 0..refine_steps {
                            let ti = t0 * (1.0 - (i as f32) / (refine_steps as f32));
                            ref_sigmas.push(sched.shifted_sigma(ti));
                        }
                        ref_sigmas.push(0.0);
                        let (refined, _) = dit.denoise_latents_fl2va_av(
                            &up_lat,
                            up_cond.as_ref().map(|(v, cf)| (v.as_slice(), *cf)),
                            ref_audio_storage.as_ref().map(|(v, rt)| (v.as_slice(), *rt)),
                            ref_aud_init.as_deref().or(audio_init.as_deref()),
                            audio_t,
                            f_lat, up_h_lat, up_w_lat, &txt_emb, None, txt_len, &ref_sigmas, 1.0,
                            sched.shift,
                            use_ref2va,
                        )?;
                        up_lat = refined;
                        t_ref_s = t_r0.elapsed().as_secs_f64();
                    }
                    (up_lat, up_h_lat, up_w_lat)
                } else {
                    (latents, h_lat, w_lat)
                };
                let t_vd0 = Instant::now();
                let (mut frames, mut out_w, mut out_h) = vae.decode_frames(&dec_lat, f_lat, dec_h_lat, dec_w_lat)?;
                if prof_vid {
                    eprintln!(
                        "H3 post profile: upscaler={:.3}s refine={:.3}s vae_decode={:.3}s ({}x{}x{})",
                        t_up_s,
                        t_ref_s,
                        t_vd0.elapsed().as_secs_f64(),
                        out_w,
                        out_h,
                        frames.len()
                    );
                }
                if let Some((cw, ch)) = std::env::var("RAD_H3_CROP_SIZE").ok().and_then(|s| {
                    let mut it = s.split(['x', 'X', ',']);
                    let wv = it.next()?.trim().parse::<usize>().ok()?;
                    let hv = it.next()?.trim().parse::<usize>().ok()?;
                    Some((wv, hv))
                }) {
                    if cw > 0 && ch > 0 && cw <= out_w && ch <= out_h && (cw != out_w || ch != out_h) {
                        let x0 = (out_w - cw) / 2;
                        let y0 = (out_h - ch) / 2;
                        for fr in &mut frames {
                            let mut cropped = Vec::with_capacity(cw * ch * 3);
                            for y in 0..ch {
                                let row_off = ((y0 + y) * out_w + x0) * 3;
                                cropped.extend_from_slice(&fr[row_off..row_off + cw * 3]);
                            }
                            *fr = cropped;
                        }
                        out_w = cw;
                        out_h = ch;
                    }
                }
                let force_gen_aud = std::env::var("RAD_H3_DECODE_GEN_AUDIO").map(|v| v == "1").unwrap_or(false);
                let out_audio_pcm: Option<(Vec<f32>, u32, usize)> = if let (Some(ref abytes), false) = (&req.ref_audio, force_gen_aud) {
                    let (l_src, r_src, sr) = decode_wav_stereo_f32(abytes)?;
                    let l32 = h3_audio_vae::resample_mono_linear(&l_src, sr, H3_AUDIO_SAMPLE_RATE);
                    let r32 = h3_audio_vae::resample_mono_linear(&r_src, sr, H3_AUDIO_SAMPLE_RATE);
                    let need_n = ((frames.len() as f64 / req.fps.max(1) as f64) * H3_AUDIO_SAMPLE_RATE as f64).round() as usize;
                    let mut inter = vec![0.0f32; need_n * 2];
                    let copy_n = need_n.min(l32.len()).min(r32.len());
                    for i in 0..copy_n {
                        inter[i * 2] = l32[i];
                        inter[i * 2 + 1] = r32[i];
                    }
                    Some((inter, H3_AUDIO_SAMPLE_RATE, 2))
                } else if let (Some(ref av), Some(ref al)) = (audio_vae, &gen_aud_lat) {
                    if audio_t > 0 {
                        let pcm = av.decode_latents_stereo(al, audio_t)?;
                        Some((pcm, H3_AUDIO_SAMPLE_RATE, 2))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let vae_secs = t_vae0.elapsed().as_secs_f64();
                let (bytes, actual_fmt) = if let Some((ref pcm, sr, ch)) = out_audio_pcm {
                    encode_video_with_audio(&frames, out_w, out_h, req.fps, req.format, Some((pcm.as_slice(), sr, ch)))?
                } else {
                    encode_video(&frames, out_w, out_h, req.fps, req.format)?
                };
                Ok(VideoGenResult {
                    bytes, format: actual_fmt, width: out_w, height: out_h,
                    num_frames: frames.len(), fps: req.fps, steps, variant: active_variant,
                    elapsed_secs: t0.elapsed().as_secs_f64(), dit_secs, vae_secs,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turbo_4step_schedule_and_avi_mux() {
        let s4 = H3Scheduler::new(H3Variant::Turbo4Step, 12.0).build_sigmas(4);
        assert_eq!(s4.len(), 5);
        assert!((s4[0] - 1.0).abs() < 1e-5);
        assert!(s4[4].abs() < 1e-5);
        assert!(s4[1] > s4[2] && s4[2] > s4[3]);

        let s8 = H3Scheduler::new(H3Variant::Turbo8Step, 12.0).build_sigmas(8);
        assert_eq!(s8.len(), 9);

        let frames = vec![vec![128u8; 32 * 16 * 3]; 4];
        let avi = encode_uncompressed_avi(&frames, 32, 16, 24);
        assert_eq!(&avi[0..4], b"RIFF");
        assert_eq!(&avi[8..12], b"AVI ");
        assert!(avi.len() > 4 * 32 * 16 * 3);

        let lat = vec![0.25f32; 24 * 2 * 4 * 4];
        let p = dit::patchify_3d(&lat, 24, 2, 4, 4, 1, 2, 2);
        let u = dit::unpatchify_3d(&p, 24, 2, 4, 4, 1, 2, 2);
        assert_eq!(lat, u);
    }

    #[test]
    fn ltx25_and_wav_pcm16_sanity() {
        assert_eq!(LTX25_DISTILLED_SIGMAS.len(), 9);
        assert!((LTX25_DISTILLED_SIGMAS[0] - 1.0).abs() < 1e-6);
        assert!(LTX25_DISTILLED_SIGMAS[8].abs() < 1e-6);
        let pcm = vec![0.1f32; 64];
        let wav = encode_wav_pcm16(&pcm, 48000, 2);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }

    #[test]
    fn h3_fl2va_schedule_rope_and_vae_math_exact() {
        assert_eq!(align_h3_frame_count(5), 5);
        assert_eq!(align_h3_frame_count(49), 56);
        assert_eq!(align_h3_frame_count(120), 124);
        assert_eq!(h3_video_latent_t(5), 2);
        assert_eq!(h3_video_latent_t(56), 17);
        assert_eq!(h3_video_latent_t(124), 37);

        let s_v = 0.8f32;
        let s_a = time_shift_sigma(s_v, 12.0, 3.0);
        let s_back = time_shift_sigma(s_a, 3.0, 12.0);
        assert!((s_back - s_v).abs() < 1e-5);
        assert!(s_a < s_v);
        let s_a6 = time_shift_sigma(s_v, 6.0, 3.0);
        let s_back6 = time_shift_sigma(s_a6, 3.0, 6.0);
        assert!((s_back6 - s_v).abs() < 1e-5);
        assert!(s_a6 < s_v && s_a6 > s_a);

        let tbl = [0.0f32, 10.0, 2.0, 20.0, 4.0, 30.0];
        assert_eq!(dit::lerp_adaln_table(&tbl, 3, 2, 0.0), vec![0.0, 10.0]);
        assert_eq!(dit::lerp_adaln_table(&tbl, 3, 2, 0.5), vec![2.0, 20.0]);
        assert_eq!(dit::lerp_adaln_table(&tbl, 3, 2, 1.0), vec![4.0, 30.0]);
        assert_eq!(dit::lerp_adaln_table(&tbl, 3, 2, 0.25), vec![1.0, 15.0]);

        let perm = vae::build_head_split_half_perm(2, 8, 6, 8, 0);
        assert_eq!(perm, vec![0, 3, 1, 4, 2, 5, 6, 7, 8, 11, 9, 12, 10, 13, 14, 15]);

        let inv = vec![1.0f32; 16];
        let (cos, sin) = dit::build_h3_fl2va_rope_3d(4, 0, 2, 2, 4, 4, 128, &inv);
        let expected_seq = 4 + 4 + 2 * 2 * 2;
        assert_eq!(cos.len(), expected_seq * 128);
        assert_eq!(sin.len(), expected_seq * 128);
        let (rcos, rsin) = dit::build_h3_av_rope_3d(4, 2, 3, 2, 2, 4, 4, 128, &inv, true);
        let ref_expected = 4 + 2 * 4 + 3 * 2 + 2 * 2 + 2 * 4;
        assert_eq!(rcos.len(), ref_expected * 128);
        assert_eq!(rsin.len(), ref_expected * 128);
        for tok in 0..expected_seq {
            for j in 96..128 {
                assert_eq!(cos[tok * 128 + j], 1.0);
                assert_eq!(sin[tok * 128 + j], 0.0);
            }
        }

        let (vcos, vsin) = vae::build_vae_rope_3d_interleaved(2, 2, 2, 5, 64, 48, 100.0);
        assert_eq!(vcos.len(), (8 + 5) * 64);
        for suf in 8..13 {
            for j in 0..64 {
                assert_eq!(vcos[suf * 64 + j], 1.0);
                assert_eq!(vsin[suf * 64 + j], 0.0);
            }
        }

        let (ys, yl, yo) = vae::split_vae_tiles(448, 256, 64, 16);
        assert_eq!(ys, vec![0, 192]);
        assert_eq!(yl, vec![256, 256]);
        assert_eq!(yo, vec![64]);
        let (xs, xl, xo) = vae::split_vae_tiles(768, 256, 64, 16);
        assert_eq!(xs, vec![0, 160, 336, 512]);
        assert_eq!(xl, vec![256, 256, 256, 256]);
        assert_eq!(xo, vec![96, 80, 80]);
    }

    #[test]
    fn wan22_and_ltx25_rope_and_unpatchify_parity() {
        let (wcos, wsin) = wan22::build_wan_3d_rope(2, 3, 4, 128, 10000.0);
        assert_eq!(wcos.len(), 2 * 3 * 4 * 128);
        assert_eq!(wsin.len(), 2 * 3 * 4 * 128);
        for i in 0..128 {
            assert!((wcos[i] - 1.0).abs() < 1e-6);
            assert!(wsin[i].abs() < 1e-6);
        }
        for tok in 0..(2 * 3 * 4) {
            for j in 0..64 {
                let c = wcos[tok * 128 + 2 * j];
                let s = wsin[tok * 128 + 2 * j];
                assert!((c * c + s * s - 1.0).abs() < 1e-5);
                assert_eq!(wcos[tok * 128 + 2 * j], wcos[tok * 128 + 2 * j + 1]);
            }
        }

        let c = 48usize;
        let (f_lat, h_lat, w_lat) = (2usize, 4usize, 4usize);
        let patches: Vec<f32> = (0..(f_lat * 2 * 2 * 4 * c)).map(|i| i as f32 * 0.01).collect();
        let unp = wan22::unpatchify_wan_3d(&patches, c, f_lat, h_lat, w_lat, 1, 2, 2);
        assert_eq!(unp.len(), c * f_lat * h_lat * w_lat);
        assert!((unp[0] - patches[0]).abs() < 1e-6);
        assert!((unp[1] - patches[c]).abs() < 1e-6);
        assert!((unp[w_lat] - patches[2 * c]).abs() < 1e-6);

        let (vc, vs) = ltx25::build_ltx25_video_split_rope(2, 3, 4, 4096, 24.0, 10000.0);
        assert_eq!(vc.len(), 2 * 3 * 4 * 2048);
        assert_eq!(vs.len(), 2 * 3 * 4 * 2048);
        let pad = 2048 - (4096 / 6) * 3;
        assert_eq!(pad, 2);
        for tok in 0..(2 * 3 * 4) {
            for j in 0..pad {
                assert_eq!(vc[tok * 2048 + j], 1.0);
                assert_eq!(vs[tok * 2048 + j], 0.0);
            }
            for j in 0..2048 {
                let cv = vc[tok * 2048 + j];
                let sv = vs[tok * 2048 + j];
                assert!((cv * cv + sv * sv - 1.0).abs() < 1e-5);
            }
        }

        let (ac, as_) = ltx25::build_ltx25_audio_split_rope(5, 2048, 10000.0);
        assert_eq!(ac.len(), 5 * 1024);
        assert_eq!(as_.len(), 5 * 1024);
        let (cc, cs) = ltx25::build_ltx_connector_split_rope(128, 4096, 4096.0, 10000.0);
        assert_eq!(cc.len(), 128 * 2048);
        assert_eq!(cs.len(), 128 * 2048);

        let mut frame = vec![-1.0f32; 48 * 2 * 2];
        let ps = 4usize;
        for dy in 0..ps {
            for dx in 0..ps {
                let r_ch = 0 * ps * ps + dx * ps + dy;
                frame[r_ch * 4 + 0] = 1.0;
            }
        }
        let (rgb, ow, oh) = ltx25_vae::ltx25_unpatchify_frame(&frame, 2, 2, 48);
        assert_eq!((ow, oh), (8, 8));
        assert_eq!(rgb.len(), 8 * 8 * 3);
        assert_eq!((rgb[0], rgb[1], rgb[2]), (255, 0, 0));

        let full = wan22_vae::causal_chunk_sources(3, 0, 5);
        assert_eq!(full[0], vec![None, None, Some(0)]);
        assert_eq!(full[1], vec![None, Some(0), Some(1)]);
        assert_eq!(full[2], vec![Some(0), Some(1), Some(2)]);
        let mut streamed = Vec::new();
        let mut cache_len = 0usize;
        let mut global_t = 0isize;
        for chunk_len in [1usize, 1, 2, 1] {
            let rows = wan22_vae::causal_chunk_sources(3, cache_len, chunk_len);
            for (local_t, row) in rows.into_iter().enumerate() {
                let mapped: Vec<Option<isize>> = row.into_iter().map(|v| v.map(|o| global_t + o)).collect();
                streamed.push(mapped);
                let _ = local_t;
            }
            cache_len = (cache_len + chunk_len).min(2);
            global_t += chunk_len as isize;
        }
        assert_eq!(streamed, full);
    }

    #[test]
    fn h3_res_multistep_and_sage2_default_off() {
        if std::env::var("RAD_FLUX_SAGE2").map(|v| v == "0").unwrap_or(false) {
            assert!(!vae::use_fused_vae_nax_qkv());
            assert!(!dit::use_fused_nax_qkv());
        }
        let sigmas = H3Scheduler::new(H3Variant::Turbo8Step, 12.0).build_sigmas(8);
        assert_eq!(sigmas.len(), 9);
        assert!((sigmas[0] - 1.0).abs() < 1e-6);
        assert!(sigmas[8].abs() < 1e-6);
        for i in 0..8 {
            let base = (1000 - (i * 1000) / 8) as f32 / 1000.0;
            let expect = (12.0 * base) / (1.0 + 11.0 * base);
            assert!((sigmas[i] - expect).abs() < 1e-5);
        }
        let slope_hi = time_shift_slope(1.0, 12.0, 3.0);
        let slope_lo = time_shift_slope(0.5, 12.0, 3.0);
        assert!(slope_hi > 0.0 && slope_lo > 0.0);
        let x0_true = [0.25f32, -0.75, 1.5, -0.5];
        let eps = [0.8f32, -0.2, -0.6, 1.1];
        let mut x: Vec<f32> = x0_true.iter().zip(eps.iter()).map(|(&a, &b)| (1.0 - sigmas[0]) * a + sigmas[0] * b).collect();
        let mut old_den: Option<Vec<f32>> = None;
        for step in 0..8 {
            let s = sigmas[step];
            let den: Vec<f32> = (0..4).map(|i| x[i] + s * (x0_true[i] - eps[i])).collect();
            x = res_multistep_step(&x, &den, old_den.as_deref(), &sigmas, step);
            old_den = Some(den);
        }
        for i in 0..4 {
            assert!((x[i] - x0_true[i]).abs() < 1e-4, "res_multistep mismatch at {i}: {} vs {}", x[i], x0_true[i]);
        }
    }

    #[test]
    fn wan22_moe_pairing_and_lightx2v_sigmas() {
        assert_eq!(WAN22_LIGHTX2V_4STEP_SIGMAS.len(), 5);
        assert!((WAN22_LIGHTX2V_4STEP_SIGMAS[0] - 1.0).abs() < 1e-6);
        assert!(WAN22_LIGHTX2V_4STEP_SIGMAS[4].abs() < 1e-6);
        for w in WAN22_LIGHTX2V_4STEP_SIGMAS.windows(2) {
            assert!(w[0] > w[1]);
        }
        let dir = std::env::temp_dir().join(format!("rad_wan22_pair_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let hi_model = dir.join("wan2.2_i2v_high_noise_14B_Q4_K_M.gguf");
        let lo_model = dir.join("wan2.2_i2v_low_noise_14B_Q4_K_M.gguf");
        let hi_lora = dir.join("wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors");
        let lo_lora = dir.join("wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors");
        std::fs::write(&hi_model, b"").unwrap();
        std::fs::write(&lo_model, b"").unwrap();
        std::fs::write(&hi_lora, b"").unwrap();
        std::fs::write(&lo_lora, b"").unwrap();
        assert_eq!(detect_wan22_low_path(&hi_model), Some(lo_model.clone()));
        let spec = format!("{}:0.85", hi_lora.to_string_lossy());
        let expected_lo = format!("{}:0.85", lo_lora.to_string_lossy());
        assert_eq!(detect_wan22_low_lora(Some(&spec)), Some(expected_lo));
        let _ = std::fs::remove_file(&hi_model);
        let _ = std::fs::remove_file(&lo_model);
        let _ = std::fs::remove_file(&hi_lora);
        let _ = std::fs::remove_file(&lo_lora);
        let _ = std::fs::remove_dir(&dir);
        let sq = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(64, 64, image::Rgb([200, 100, 50])));
        let lb = fit_ref_image_rgb(sq, 128, 64, true);
        assert_eq!(lb.dimensions(), (128, 64));
        assert_eq!(*lb.get_pixel(0, 32), image::Rgb([8, 8, 10]));
        assert_eq!(*lb.get_pixel(64, 32), image::Rgb([200, 100, 50]));
        let fake_frame = vec![vec![0u8; 4 * 4 * 3]];
        let fake_pcm = vec![0.0f32; 16];
        let avi_audio_res = encode_video_with_audio(&fake_frame, 4, 4, 24, VideoFormat::Avi, Some((&fake_pcm, 48000, 2)));
        assert!(avi_audio_res.is_err());
    }
}
