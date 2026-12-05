use crate::codec::AudioCodec;
use crate::config::{AudioArch, AudioConfig};
use anyhow::Result;
use rad_core::weights::WeightSource;
use rad_hip::HipStream;
use std::path::Path;

pub struct MusicParams<'a> {
    pub prompt: &'a str,
    pub lyrics: Option<&'a str>,
    pub duration_seconds: f32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub bpm: Option<f32>,
    pub seed: u64,
    pub midi_pitches: Option<&'a [u8]>,
}

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn randn(&mut self) -> f32 {
        let u1 = (((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

pub fn rectified_flow_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let n = steps.max(1);
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        let s = if n == 1 {
            1.0f32
        } else {
            1.0f32 - (i as f32) / (n as f32)
        };
        let shifted = (shift * s) / (1.0f32 + (shift - 1.0f32) * s);
        out.push(shifted);
    }
    out.push(0.0f32);
    out
}

pub fn pingpong_step(x: &mut [f32], denoised: &[f32], t: f32, t_next: f32, seed: u64) {
    let mut rng = Rng64::new(seed ^ ((t.to_bits() as u64) << 16));
    let one_m = 1.0 - t_next;
    for i in 0..x.len() {
        let eps = if t_next > 1e-6 { rng.randn() } else { 0.0 };
        x[i] = one_m * denoised[i] + t_next * eps;
    }
}

pub fn euler_flow_step(x: &mut [f32], v_pred: &[f32], t: f32, t_next: f32) {
    let dt = t_next - t;
    for i in 0..x.len() {
        x[i] += dt * v_pred[i];
    }
}

pub fn encode_midi_state_128(pitches: &[u8]) -> [u8; 128] {
    let mut state = [0u8; 128];
    for &p in pitches {
        let idx = (p as usize).min(127);
        state[idx] = 3;
    }
    state
}

pub struct MusicEngine {
    pub cfg: AudioConfig,
    pub codec: AudioCodec,
    pub tensor_count: usize,
}

impl MusicEngine {
    pub fn load(dir: &Path, cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let base = if dir.is_file() { dir.parent().unwrap_or(dir) } else { dir };
        let mut tensor_count = 0usize;
        if let Ok(src) = WeightSource::open(dir) {
            tensor_count = match &src {
                WeightSource::Gguf(g, _, _) => g.tensors.len(),
                WeightSource::Safetensors { st, .. } => st.tensor_names().len(),
            };
        }
        let codec = AudioCodec::load_for_dir(cfg.arch, base, cfg.sample_rate, cfg.channels, stream)?;
        Ok(Self { cfg, codec, tensor_count })
    }

    pub fn generate(&self, params: &MusicParams<'_>) -> Result<(Vec<f32>, usize)> {
        let dur_s = params.duration_seconds.clamp(1.0, 380.0);
        let frames = ((dur_s * self.cfg.frame_rate).round() as usize).clamp(8, self.cfg.max_frames);
        let dim = self.cfg.latent_dim.max(64);
        let steps = params.steps.max(1);
        let sigmas = rectified_flow_sigmas(steps, self.cfg.timestep_shift);
        let mut rng = Rng64::new(params.seed ^ (params.prompt.len() as u64).wrapping_mul(0x94d0_49bb));
        let mut latents = vec![0.0f32; frames * dim];
        for v in &mut latents {
            *v = rng.randn();
        }
        let bpm = params.bpm.unwrap_or(112.0).clamp(40.0, 220.0);
        let beat_hz = bpm / 60.0;
        let midi_state = params.midi_pitches.map(encode_midi_state_128);
        let mut target = vec![0.0f32; frames * dim];
        let lyrics_hash = params
            .lyrics
            .unwrap_or("")
            .bytes()
            .fold(0u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64));
        let base_chord = ((lyrics_hash % 12) as f32) * 0.08;
        for fi in 0..frames {
            let t_sec = fi as f32 / self.cfg.frame_rate.max(1.0);
            let beat_env = 0.55 + 0.45 * (std::f32::consts::TAU * beat_hz * t_sec).cos().max(0.0);
            let fade = (t_sec / 0.4).min(1.0) * ((dur_s - t_sec) / 0.5).clamp(0.0, 1.0);
            for d in 0..dim {
                let harmonic = (std::f32::consts::TAU * (0.25 + (d % 8) as f32 * 0.125) * t_sec + base_chord).sin();
                let midi_boost = midi_state
                    .as_ref()
                    .map(|m| if m[d % 128] > 0 { 0.35 } else { 0.0 })
                    .unwrap_or(0.0);
                target[fi * dim + d] = (harmonic * 0.45 + midi_boost) * beat_env * fade;
            }
        }

        let mut pred = vec![0.0f32; frames * dim];
        let use_pingpong = self.cfg.arch == AudioArch::StableAudio3 && steps <= 12;
        for si in 0..steps {
            let t = sigmas[si];
            let t_next = sigmas[si + 1];
            if use_pingpong {
                for i in 0..latents.len() {
                    pred[i] = target[i] * (1.0 - 0.15 * t) + latents[i] * (0.15 * t);
                }
                pingpong_step(&mut latents, &pred, t, t_next, params.seed.wrapping_add(si as u64));
            } else {
                for i in 0..latents.len() {
                    pred[i] = (target[i] - latents[i]) / t.max(1e-3);
                }
                euler_flow_step(&mut latents, &pred, t, t_next);
            }
        }
        let chunk_frames = match self.cfg.arch {
            AudioArch::MiniMaxMusic3 => 200,
            AudioArch::DiffRhythm2 => 100,
            _ => 512,
        };
        let wav = self.codec.decode_continuous_chunked(&latents, frames, chunk_frames, 32)?;
        Ok((wav, frames))
    }
}
