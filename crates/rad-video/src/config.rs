use serde::{Deserialize, Serialize};
use std::path::Path;

pub const H3_IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const H3_IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
pub const H3_FRAME_PER_TOKEN: [usize; 5] = [1, 4, 4, 4, 4];
pub const H3_FRAME_RESCALE: f64 = 5.0 / 3.0;
pub const H3_LATENTS_MEAN: [f32; 24] = [
    0.85809034, -0.96065915, 1.066164, -0.50903255,
    -0.2727582, -1.3675414, -0.2553255, -0.26907554,
    -0.5376841, -0.04640973, 0.66573703, 0.19690128,
    -0.5460608, -0.4035342, -0.23683025, 0.25928453,
    -0.30133945, 0.211342, -1.1206849, 0.35819334,
    -0.04225144, 0.260483, 0.22864093, 0.7056032,
];
pub const H3_LATENTS_STD: [f32; 24] = [
    1.2223774, 1.2767264, 1.6831775, 1.7549455,
    1.5636216, 2.1941435, 0.9653138, 1.0569886,
    0.8419489, 0.7729953, 1.8955938, 0.94684184,
    0.79968095, 0.449889, 0.71973997, 0.6936293,
    2.961095, 2.76942, 3.0496185, 2.1088054,
    3.2762263, 3.1627357, 2.2816813, 2.6127844,
];

pub fn align_h3_frame_count(n: usize) -> usize {
    let mut f = n.max(5);
    while f % 17 != 5 {
        f += 1;
    }
    f
}

pub fn h3_video_latent_t(frame_count: usize) -> usize {
    if frame_count <= 5 {
        2
    } else {
        ((frame_count - 5) / 17) * 5 + 2
    }
}

pub fn time_shift_sigma(sigma: f32, from_shift: f32, to_shift: f32) -> f32 {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    (to_shift * base) / (1.0 + (to_shift - 1.0) * base)
}

pub fn time_shift_slope(sigma: f64, from_shift: f64, to_shift: f64) -> f64 {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    let a = 1.0 + (from_shift - 1.0) * base;
    let b = 1.0 + (to_shift - 1.0) * base;
    (to_shift * a * a) / (from_shift * b * b)
}

pub fn res_multistep_step(
    sample: &[f32],
    denoised: &[f32],
    old_denoised: Option<&[f32]>,
    sigmas: &[f32],
    step: usize,
) -> Vec<f32> {
    let n = sample.len();
    let sigma = sigmas[step] as f64;
    let next = sigmas[step + 1] as f64;
    let mut out = vec![0.0f32; n];
    if old_denoised.is_none() || step == 0 || next <= 0.0 {
        let delta = next - sigma;
        for i in 0..n {
            let s = sample[i] as f64;
            let d = (s - denoised[i] as f64) / sigma;
            out[i] = (s + d * delta) as f32;
        }
        return out;
    }
    let prev = old_denoised.unwrap();
    let t = -sigma.ln();
    let t_next = -next.ln();
    let t_prev = -(sigmas[step - 1] as f64).ln();
    let h = t_next - t;
    let c2 = (t_prev - t) / h;
    let phi1 = (-h).exp_m1() / (-h);
    let phi2 = (phi1 - 1.0) / (-h);
    let b1 = phi1 - phi2 / c2;
    let b2 = phi2 / c2;
    let decay = (-h).exp();
    for i in 0..n {
        out[i] = (decay * (sample[i] as f64) + h * (b1 * (denoised[i] as f64) + b2 * (prev[i] as f64))) as f32;
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum H3Variant {
    Base,
    Turbo4Step,
    Turbo6Step,
    Turbo8Step,
}

impl H3Variant {
    pub fn default_steps(self) -> usize {
        match self {
            Self::Base => 28,
            Self::Turbo4Step => 4,
            Self::Turbo6Step => 6,
            Self::Turbo8Step => 8,
        }
    }

    pub fn default_guidance(self) -> f32 {
        match self {
            Self::Base => 5.0,
            Self::Turbo4Step | Self::Turbo6Step | Self::Turbo8Step => 1.0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Base => "minimax-h3-base",
            Self::Turbo4Step => "minimax-h3-turbo-4step",
            Self::Turbo6Step => "minimax-h3-turbo-6step",
            Self::Turbo8Step => "minimax-h3-turbo-8step",
        }
    }

    pub fn detect_from_path(path: &Path, explicit_turbo: Option<bool>, explicit_steps: Option<usize>) -> Self {
        let lower = path.to_string_lossy().to_ascii_lowercase();
        let is_turbo = explicit_turbo.unwrap_or_else(|| lower.contains("turbo") || lower.contains("distill"));
        if !is_turbo {
            return Self::Base;
        }
        match explicit_steps {
            Some(s) if s <= 4 => Self::Turbo4Step,
            Some(s) if s <= 6 => Self::Turbo6Step,
            Some(_) => Self::Turbo8Step,
            None => {
                if lower.contains("4step") || lower.contains("4-step") {
                    Self::Turbo4Step
                } else if lower.contains("6step") || lower.contains("6-step") {
                    Self::Turbo6Step
                } else {
                    Self::Turbo8Step
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H3TransformerConfig {
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_refiner_layers: usize,
    pub ffn_dim: usize,
    pub in_channels: usize,
    pub audio_in_channels: usize,
    pub patch_size: [usize; 3],
    pub text_dim: usize,
    pub freq_dim: usize,
    pub time_embed_hidden_dim: usize,
    pub time_embed_dim: usize,
    pub rope_freq_dim: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub final_norm_eps: f32,
}

impl Default for H3TransformerConfig {
    fn default() -> Self {
        Self {
            num_attention_heads: 56,
            attention_head_dim: 128,
            hidden_size: 5376,
            num_layers: 50,
            num_refiner_layers: 2,
            ffn_dim: 14336,
            in_channels: 24,
            audio_in_channels: 32,
            patch_size: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_embed_hidden_dim: 5376,
            time_embed_dim: 2688,
            rope_freq_dim: 16,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
        }
    }
}

impl H3TransformerConfig {
    pub fn from_json_file(path: &Path) -> Self {
        let Ok(txt) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
            return Self::default();
        };
        let mut c = Self::default();
        if let Some(x) = v.get("num_attention_heads").and_then(|x| x.as_u64()) { c.num_attention_heads = x as usize; }
        if let Some(x) = v.get("attention_head_dim").and_then(|x| x.as_u64()) { c.attention_head_dim = x as usize; }
        if let Some(x) = v.get("hidden_size").and_then(|x| x.as_u64()) { c.hidden_size = x as usize; }
        if let Some(x) = v.get("num_layers").and_then(|x| x.as_u64()) { c.num_layers = x as usize; }
        if let Some(x) = v.get("num_refiner_layers").or_else(|| v.get("token_refiner_num_layers")).and_then(|x| x.as_u64()) { c.num_refiner_layers = x as usize; }
        if let Some(x) = v.get("ffn_dim").or_else(|| v.get("ffn_hidden_size")).and_then(|x| x.as_u64()) { c.ffn_dim = x as usize; }
        if let Some(x) = v.get("in_channels").or_else(|| v.get("latents_dim")).and_then(|x| x.as_u64()) { c.in_channels = x as usize; }
        if let Some(x) = v.get("audio_in_channels").or_else(|| v.get("audio_latents_dim")).and_then(|x| x.as_u64()) { c.audio_in_channels = x as usize; }
        if let Some(arr) = v.get("patch_size").and_then(|x| x.as_array()) {
            if arr.len() == 3 {
                c.patch_size = [
                    arr[0].as_u64().unwrap_or(1) as usize,
                    arr[1].as_u64().unwrap_or(2) as usize,
                    arr[2].as_u64().unwrap_or(2) as usize,
                ];
            }
        }
        if let Some(x) = v.get("text_dim").and_then(|x| x.as_u64()) { c.text_dim = x as usize; }
        if let Some(x) = v.get("freq_dim").or_else(|| v.get("timestep_input_dim")).and_then(|x| x.as_u64()) { c.freq_dim = x as usize; }
        if let Some(x) = v.get("time_embed_hidden_dim").or_else(|| v.get("time_embed_hidden_size")).and_then(|x| x.as_u64()) { c.time_embed_hidden_dim = x as usize; }
        if let Some(x) = v.get("time_embed_dim").and_then(|x| x.as_u64()) { c.time_embed_dim = x as usize; }
        if let Some(x) = v.get("rope_freq_dim").or_else(|| v.get("rope_inv_freq_len")).and_then(|x| x.as_u64()) { c.rope_freq_dim = x as usize; }
        if let Some(x) = v.get("rope_theta").and_then(|x| x.as_f64()) { c.rope_theta = x as f32; }
        if let Some(x) = v.get("norm_eps").and_then(|x| x.as_f64()) { c.norm_eps = x as f32; }
        if let Some(x) = v.get("qk_norm_eps").and_then(|x| x.as_f64()) { c.qk_norm_eps = x as f32; }
        if let Some(x) = v.get("final_norm_eps").and_then(|x| x.as_f64()) { c.final_norm_eps = x as f32; }
        c
    }

    pub fn patch_in_dim(&self) -> usize {
        self.in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H3VaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub spatial_downsample: usize,
    pub temporal_downsample: usize,
    pub decoder_num_layers: usize,
    pub decoder_num_attention_heads: usize,
    pub decoder_attention_head_dim: usize,
    pub decoder_num_register_tokens: usize,
    pub decoder_ffn_mult: usize,
    pub decoder_rope_theta: f32,
    pub decoder_rope_dim_ratio: f32,
    pub decoder_norm_eps: f32,
    pub clip_length: usize,
    pub token_drop: usize,
    pub tile_size: usize,
    pub tile_overlap_min: usize,
    pub decoder_tiling: bool,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl Default for H3VaeConfig {
    fn default() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 24,
            spatial_downsample: 16,
            temporal_downsample: 4,
            decoder_num_layers: 36,
            decoder_num_attention_heads: 32,
            decoder_attention_head_dim: 64,
            decoder_num_register_tokens: 4,
            decoder_ffn_mult: 4,
            decoder_rope_theta: 100.0,
            decoder_rope_dim_ratio: 0.75,
            decoder_norm_eps: 1e-5,
            clip_length: 17,
            token_drop: 3,
            tile_size: 256,
            tile_overlap_min: 64,
            decoder_tiling: true,
            latents_mean: H3_LATENTS_MEAN.to_vec(),
            latents_std: H3_LATENTS_STD.to_vec(),
        }
    }
}

impl H3VaeConfig {
    pub fn from_json_file(path: &Path) -> Self {
        let Ok(txt) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
            return Self::default();
        };
        let mut c = Self::default();
        if let Some(x) = v.get("latent_channels").and_then(|x| x.as_u64()) { c.latent_channels = x as usize; }
        if let Some(x) = v.get("decoder_num_layers").and_then(|x| x.as_u64()) { c.decoder_num_layers = x as usize; }
        if let Some(x) = v.get("decoder_num_attention_heads").and_then(|x| x.as_u64()) { c.decoder_num_attention_heads = x as usize; }
        if let Some(x) = v.get("decoder_attention_head_dim").and_then(|x| x.as_u64()) { c.decoder_attention_head_dim = x as usize; }
        if let Some(x) = v.get("decoder_num_register_tokens").and_then(|x| x.as_u64()) { c.decoder_num_register_tokens = x as usize; }
        if let Some(x) = v.get("decoder_ffn_mult").and_then(|x| x.as_u64()) { c.decoder_ffn_mult = x as usize; }
        if let Some(x) = v.get("decoder_rope_theta").and_then(|x| x.as_f64()) { c.decoder_rope_theta = x as f32; }
        if let Some(x) = v.get("decoder_rope_dim_ratio").and_then(|x| x.as_f64()) { c.decoder_rope_dim_ratio = x as f32; }
        if let Some(x) = v.get("decoder_norm_eps").and_then(|x| x.as_f64()) { c.decoder_norm_eps = x as f32; }
        if let Some(x) = v.get("clip_length").or_else(|| v.get("vae_clip_length")).and_then(|x| x.as_u64()) { c.clip_length = x as usize; }
        if let Some(x) = v.get("token_drop").or_else(|| v.get("vae_token_drop")).and_then(|x| x.as_u64()) { c.token_drop = x as usize; }
        if let Some(x) = v.get("vae_tile_size").and_then(|x| x.as_u64()) { c.tile_size = x as usize; }
        if let Some(x) = v.get("vae_tile_overlap_min").and_then(|x| x.as_u64()) { c.tile_overlap_min = x as usize; }
        if let Some(x) = v.get("vae_decoder_tiling").and_then(|x| x.as_u64()) { c.decoder_tiling = x != 0; }
        if let Some(x) = v.get("vae_decoder_tiling").and_then(|x| x.as_bool()) { c.decoder_tiling = x; }
        if let Some(arr) = v.get("spatial_downsample_factors").and_then(|x| x.as_array()) {
            let p: usize = arr.iter().filter_map(|x| x.as_u64()).map(|u| u as usize).product();
            if p > 0 { c.spatial_downsample = p; }
        }
        if let Some(arr) = v.get("temporal_downsample_factors").and_then(|x| x.as_array()) {
            let p: usize = arr.iter().filter_map(|x| x.as_u64()).map(|u| u as usize).product();
            if p > 0 { c.temporal_downsample = p; }
        }
        if let Some(arr) = v.get("latents_mean").and_then(|x| x.as_array()) {
            c.latents_mean = arr.iter().filter_map(|x| x.as_f64()).map(|f| f as f32).collect();
        }
        if let Some(arr) = v.get("latents_std").and_then(|x| x.as_array()) {
            c.latents_std = arr.iter().filter_map(|x| x.as_f64()).map(|f| f as f32).collect();
        }
        c
    }

    pub fn decoder_hidden(&self) -> usize {
        self.decoder_num_attention_heads * self.decoder_attention_head_dim
    }
}

#[derive(Debug, Clone)]
pub struct H3Scheduler {
    pub shift: f32,
    pub variant: H3Variant,
}

impl H3Scheduler {
    pub fn new(variant: H3Variant, shift: f32) -> Self {
        Self { shift: if shift > 0.0 { shift } else { 12.0 }, variant }
    }

    pub fn shifted_sigma(&self, t: f32) -> f32 {
        let s = self.shift;
        (s * t) / (1.0 + (s - 1.0) * t)
    }

    pub fn build_sigmas(&self, num_steps: usize) -> Vec<f32> {
        let n = num_steps.max(1);
        match self.variant {
            H3Variant::Turbo4Step if n == 4 => {
                let grid = 256usize;
                let block = grid / 4;
                let mut out = Vec::with_capacity(5);
                for i in 0..=4 {
                    let t = 1.0 - ((i * block) as f32 / grid as f32);
                    out.push(self.shifted_sigma(t));
                }
                out
            }
            _ => {
                let mut out = Vec::with_capacity(n + 1);
                for i in 0..=n {
                    let t = 1.0 - (i as f32 / n as f32);
                    out.push(self.shifted_sigma(t));
                }
                out
            }
        }
    }

    pub fn euler_step(latents: &mut [f32], v_pred: &[f32], sigma_cur: f32, sigma_next: f32) {
        let dt = sigma_next - sigma_cur;
        for (x, &v) in latents.iter_mut().zip(v_pred.iter()) {
            *x += dt * v;
        }
    }
}
