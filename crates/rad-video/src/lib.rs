pub mod config;
pub mod dit;
pub mod mux;
pub mod vae;

use anyhow::Result;
use rad_core::{StandardLlm, Tokenizer};
use std::path::Path;
use std::time::Instant;
pub use config::{H3Scheduler, H3TransformerConfig, H3VaeConfig, H3Variant};
pub use dit::H3DiT;
pub use mux::{encode_uncompressed_avi, encode_video, VideoFormat};
pub use vae::H3Vae3D;

#[derive(Debug, Clone)]
pub struct VideoGenRequest {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: usize,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub seed: Option<u64>,
    pub turbo: Option<bool>,
    pub format: VideoFormat,
}

impl Default for VideoGenRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            width: 768,
            height: 448,
            num_frames: 49,
            fps: 24,
            steps: None,
            guidance: None,
            seed: None,
            turbo: Some(true),
            format: VideoFormat::Mp4,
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

pub struct H3VideoPipeline {
    pub variant: H3Variant,
    pub dit: H3DiT,
    pub vae: H3Vae3D,
    pub scheduler: H3Scheduler,
    text_enc: Option<(StandardLlm, Tokenizer)>,
    prompt_cache: Option<(String, Vec<f32>, usize)>,
}

fn randn_vec(n: usize, seed: u64) -> Vec<f32> {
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
        let variant = H3Variant::detect_from_path(dit_path, turbo, steps);
        let dit = H3DiT::load(dit_path, prefer_q4)?;
        let vae = H3Vae3D::load(vae_path, prefer_q4)?;
        let text_enc = match (text_enc_path, tokenizer_path) {
            (Some(tp), Some(tokp)) => {
                let llm = StandardLlm::load_encoder(tp, 512, 36, prefer_q4)?;
                let tok = Tokenizer::from_file(tokp)
                    .map_err(|e| anyhow::anyhow!("h3 tokenizer {}: {e}", tokp.display()))?;
                Some((llm, tok))
            }
            _ => None,
        };
        let scheduler = H3Scheduler::new(variant, 12.0);
        Ok(Self { variant, dit, vae, scheduler, text_enc, prompt_cache: None })
    }

    fn encode_prompt(&mut self, prompt: &str) -> Result<(Vec<f32>, usize)> {
        if let Some((ref cached_p, ref cached_e, cached_n)) = self.prompt_cache {
            if cached_p == prompt {
                return Ok((cached_e.clone(), cached_n));
            }
        }
        let text_dim = self.dit.cfg.text_dim;
        if let Some((ref mut llm, ref tok)) = self.text_enc {
            let enc = tok
                .encode(prompt, false)
                .map_err(|e| anyhow::anyhow!("h3 encode failed: {e}"))?;
            let mut ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
            if ids.is_empty() {
                ids.push(llm.cfg.pad_token_id);
            }
            if ids.len() > 256 {
                ids.truncate(256);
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
        let seq = 32usize;
        let mut h = 0x517CC1B727220A95u64;
        for b in prompt.as_bytes() {
            h = h.wrapping_mul(0x100000001B3).wrapping_add(*b as u64);
        }
        let out = randn_vec(seq * text_dim, h);
        self.prompt_cache = Some((prompt.to_string(), out.clone(), seq));
        Ok((out, seq))
    }

    pub fn generate(&mut self, req: &VideoGenRequest) -> Result<VideoGenResult> {
        let t0 = Instant::now();
        let sd = self.vae.cfg.spatial_downsample.max(16);
        let td = self.vae.cfg.temporal_downsample.max(4);
        let p_h = self.dit.cfg.patch_size[1].max(2);
        let p_w = self.dit.cfg.patch_size[2].max(2);
        let align = sd * p_h.max(p_w);
        let width = ((req.width.max(align) + align / 2) / align) * align;
        let height = ((req.height.max(align) + align / 2) / align) * align;
        let f_lat = (req.num_frames.max(td) + td - 1) / td;
        let h_lat = height / sd;
        let w_lat = width / sd;
        let c = self.dit.cfg.in_channels;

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
        let sched = H3Scheduler::new(active_variant, self.scheduler.shift);
        let sigmas = sched.build_sigmas(steps);
        let seed = req.seed.unwrap_or(42);
        let latents = randn_vec(c * f_lat * h_lat * w_lat, seed);
        let (txt_emb, txt_len) = self.encode_prompt(&req.prompt)?;
        let uncond = if guidance > 1.01 { Some(vec![0.0f32; txt_len * self.dit.cfg.text_dim]) } else { None };

        let t_dit0 = Instant::now();
        let latents = self.dit.denoise_latents(
            &latents,
            f_lat,
            h_lat,
            w_lat,
            &txt_emb,
            uncond.as_deref(),
            txt_len,
            &sigmas,
            guidance,
        )?;
        let dit_secs = t_dit0.elapsed().as_secs_f64();

        let t_vae0 = Instant::now();
        let (frames, out_w, out_h) = self.vae.decode_frames(&latents, f_lat, h_lat, w_lat)?;
        let vae_secs = t_vae0.elapsed().as_secs_f64();
        let (bytes, actual_fmt) = encode_video(&frames, out_w, out_h, req.fps, req.format)?;
        Ok(VideoGenResult {
            bytes,
            format: actual_fmt,
            width: out_w,
            height: out_h,
            num_frames: frames.len(),
            fps: req.fps,
            steps,
            variant: active_variant,
            elapsed_secs: t0.elapsed().as_secs_f64(),
            dit_secs,
            vae_secs,
        })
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
}
