use crate::ace_music_flash::{AceMusicFlashEngine, AceMusicFlashParams};
use crate::config::{AudioArch, AudioConfig, AudioFormat, AudioModality};
use crate::fish_rt1::FishRealtime1Engine;
use crate::haru::{Haru4BEngine, HaruParams};
use crate::magenta_rt3::{MagentaRealtime3Engine, MagentaRealtime3Params};
use crate::minimax_music3::{MiniMaxMusic3Engine, MiniMaxMusic3Params};
use crate::sophon_rt::{SophonParams, SophonRealtime2Engine};
use crate::stable_audio3::{StableAudio3Engine, StableAudio3Params};
use crate::tts::{LibraTtsEngine, Qwen3TtsEngine, TtsParams};
use crate::voxcpm2::{VoxCpm2Engine, VoxCpm2Params};
use crate::wav::{encode_audio, resample_linear};
use crate::yue2::{YuE2Engine, YuE2Params};
use anyhow::{anyhow, Result};
use rad_hip::HipStream;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct AudioRequest {
    pub input: String,
    pub voice: Option<String>,
    pub language: Option<String>,
    pub instructions: Option<String>,
    pub lyrics: Option<String>,
    pub reference_audio: Option<Vec<f32>>,
    pub reference_sample_rate: Option<u32>,
    pub reference_text: Option<String>,
    pub duration_seconds: Option<f32>,
    pub steps: Option<usize>,
    pub guidance_scale: Option<f32>,
    pub speed: Option<f32>,
    pub bpm: Option<f32>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub format: AudioFormat,
    pub midi_pitches: Option<Vec<u8>>,
}

impl Default for AudioRequest {
    fn default() -> Self {
        Self {
            input: String::new(),
            voice: None,
            language: None,
            instructions: None,
            lyrics: None,
            reference_audio: None,
            reference_sample_rate: None,
            reference_text: None,
            duration_seconds: None,
            steps: None,
            guidance_scale: None,
            speed: None,
            bpm: None,
            temperature: None,
            top_k: None,
            repetition_penalty: None,
            seed: None,
            format: AudioFormat::Wav,
            midi_pitches: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AudioResult {
    pub encoded: Vec<u8>,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_seconds: f64,
    pub frames: usize,
    pub elapsed_ms: f64,
    pub rtf: f64,
    pub format: AudioFormat,
    pub arch: AudioArch,
}

enum LoadedAudioBackend {
    Libra(LibraTtsEngine),
    Qwen3Tts(Qwen3TtsEngine),
    VoxCpm2(VoxCpm2Engine),
    MiniMaxMusic3(MiniMaxMusic3Engine),
    StableAudio3(StableAudio3Engine),
    AceMusicFlash(AceMusicFlashEngine),
    YuE2(YuE2Engine),
    MagentaRealtime3(MagentaRealtime3Engine),
    Haru4B(Haru4BEngine),
    SophonRealtime2(SophonRealtime2Engine),
    FishRealtime1Mini(FishRealtime1Engine),
}

pub struct AudioPipeline {
    pub cfg: AudioConfig,
    pub model_dir: PathBuf,
    stream: HipStream,
    backend: LoadedAudioBackend,
}

unsafe impl Send for AudioPipeline {}

impl Drop for AudioPipeline {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                rad_hip::hipStreamSynchronize(self.stream);
            }
            self.stream = std::ptr::null_mut();
        }
    }
}

impl AudioPipeline {
    pub fn load(model_path: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let mut cfg = AudioConfig::detect_from_dir(model_path)?;
        let base = if model_path.is_file() {
            model_path.parent().unwrap_or(model_path).to_path_buf()
        } else {
            model_path.to_path_buf()
        };
        extern "C" {
            fn hipStreamCreate(s: *mut HipStream) -> i32;
        }
        let mut stream: HipStream = std::ptr::null_mut();
        unsafe { hipStreamCreate(&mut stream) };

        let backend = match cfg.arch {
            AudioArch::LibraTts if base.join("model.safetensors").is_file() && base.join("codec.safetensors").is_file() => {
                LoadedAudioBackend::Libra(LibraTtsEngine::load(&base, cfg.clone(), stream)?)
            }
            AudioArch::Qwen3Tts
                if base.join("model.safetensors").is_file()
                    && (base.join("speech_tokenizer").join("model.safetensors").is_file()
                        || base.join("codec.safetensors").is_file()) =>
            {
                let eng = Qwen3TtsEngine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::Qwen3Tts(eng)
            }
            AudioArch::VoxCpm2 if base.join("model.safetensors").is_file() && (base.join("audiovae.pth").is_file() || base.join("audiovae.safetensors").is_file()) => {
                let eng = VoxCpm2Engine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::VoxCpm2(eng)
            }
            AudioArch::MiniMaxMusic3
                if base.join("language_model").is_dir()
                    && base.join("rvq_depth_decoder").is_dir()
                    && base.join("condition_encoder").is_dir()
                    && base.join("transformer").is_dir()
                    && base.join("vocoder").is_dir() =>
            {
                let eng = MiniMaxMusic3Engine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::MiniMaxMusic3(eng)
            }
            AudioArch::AceMusicFlash
                if base.join("lm").is_dir()
                    && base.join("dit").is_dir()
                    && base.join("decoder").is_dir() =>
            {
                let eng = AceMusicFlashEngine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::AceMusicFlash(eng)
            }
            AudioArch::YuE2 if base.join("qwen.tiktoken").is_file() => {
                let eng = YuE2Engine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::YuE2(eng)
            }
            AudioArch::StableAudio3 => {
                let eng = StableAudio3Engine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::StableAudio3(eng)
            }
            AudioArch::MagentaRealtime3 => {
                let eng = MagentaRealtime3Engine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::MagentaRealtime3(eng)
            }
            AudioArch::Haru4B => {
                let eng = Haru4BEngine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::Haru4B(eng)
            }
            AudioArch::SophonRealtime2 => {
                let eng = SophonRealtime2Engine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::SophonRealtime2(eng)
            }
            AudioArch::FishRealtime1Mini => {
                let eng = FishRealtime1Engine::load(&base, cfg.clone(), stream)?;
                cfg = eng.cfg.clone();
                LoadedAudioBackend::FishRealtime1Mini(eng)
            }
            AudioArch::LibraTts => {
                return Err(anyhow!("Libra-TTS requires model.safetensors and codec.safetensors in {}", base.display()));
            }
            AudioArch::Qwen3Tts => {
                return Err(anyhow!("Qwen3-TTS requires model.safetensors and speech_tokenizer/model.safetensors in {}", base.display()));
            }
            AudioArch::VoxCpm2 => {
                return Err(anyhow!("VoxCPM2 requires model.safetensors and audiovae.pth (or audiovae.safetensors) in {}", base.display()));
            }
            AudioArch::MiniMaxMusic3 => {
                return Err(anyhow!("MiniMax-Music3 requires language_model, rvq_depth_decoder, condition_encoder, transformer, and vocoder directories in {}", base.display()));
            }
            AudioArch::AceMusicFlash => {
                return Err(anyhow!("ACE-Music-V1-Flash requires lm, dit, and decoder directories in {}", base.display()));
            }
            AudioArch::YuE2 => {
                return Err(anyhow!("YuE2 requires qwen.tiktoken and model weights in {}", base.display()));
            }
            other => {
                return Err(anyhow!(
                    "audio architecture {:?} does not have a native inference backend implemented in RAD (supported native engines: libra-tts, qwen3-tts, voxcpm2, minimax-music3, stable-audio-3, ace-music-v1-flash, yue2-3b, magenta-realtime-3, haru-4b, sophon-realtime-v2-29b)",
                    other
                ));
            }
        };
        eprintln!(
            "rad-audio {:?} pipeline ready in {:.2}s (sr={}Hz, ch={}, frame_rate={:.2}Hz, voices={})",
            cfg.arch,
            t0.elapsed().as_secs_f64(),
            cfg.sample_rate,
            cfg.channels,
            cfg.frame_rate,
            cfg.voices.len()
        );
        Ok(Self { cfg, model_dir: base, stream, backend })
    }

    pub fn generate(&self, req: &AudioRequest) -> Result<AudioResult> {
        let t0 = Instant::now();
        let seed = req.seed.unwrap_or(42);
        let (mut samples, frames) = match &self.backend {
            LoadedAudioBackend::Libra(eng) => {
                let p = TtsParams {
                    text: &req.input,
                    voice: req.voice.as_deref(),
                    language: req.language.as_deref(),
                    instructions: req.instructions.as_deref(),
                    reference_audio: req.reference_audio.as_deref(),
                    reference_text: req.reference_text.as_deref(),
                    speed: req.speed.unwrap_or(1.0),
                    temperature: req.temperature.unwrap_or(0.5),
                    top_k: req.top_k.unwrap_or(50),
                    repetition_penalty: req.repetition_penalty.unwrap_or(1.05),
                    max_frames: self.cfg.max_frames,
                    seed,
                };
                eng.synthesize(&p)?
            }
            LoadedAudioBackend::Qwen3Tts(eng) => {
                let p = TtsParams {
                    text: &req.input,
                    voice: req.voice.as_deref(),
                    language: req.language.as_deref(),
                    instructions: req.instructions.as_deref(),
                    reference_audio: req.reference_audio.as_deref(),
                    reference_text: req.reference_text.as_deref(),
                    speed: req.speed.unwrap_or(1.0),
                    temperature: req.temperature.unwrap_or(0.9),
                    top_k: req.top_k.unwrap_or(50),
                    repetition_penalty: req.repetition_penalty.unwrap_or(1.05),
                    max_frames: self.cfg.max_frames,
                    seed,
                };
                eng.synthesize(&p)?
            }
            LoadedAudioBackend::VoxCpm2(eng) => {
                let ref_sr = req.reference_sample_rate.unwrap_or(self.cfg.sample_rate);
                let ref_16k = req.reference_audio.as_deref().map(|a| {
                    if ref_sr != 16000 && ref_sr > 0 {
                        resample_linear(a, 1, ref_sr, 16000)
                    } else {
                        a.to_vec()
                    }
                });
                let voice_style = req
                    .voice
                    .as_deref()
                    .and_then(|v| self.cfg.styles.get(&v.to_ascii_lowercase()))
                    .map(|s| s.as_str());
                let eff_inst = req.instructions.as_deref().or(voice_style);
                let p = VoxCpm2Params {
                    text: &req.input,
                    instructions: eff_inst,
                    reference_audio_16k: ref_16k.as_deref(),
                    reference_text: req.reference_text.as_deref(),
                    steps: req.steps.unwrap_or(self.cfg.default_steps),
                    cfg_value: req.guidance_scale.unwrap_or(self.cfg.default_guidance),
                    max_patches: self.cfg.max_frames,
                    seed,
                };
                eng.synthesize(&p)?
            }
            LoadedAudioBackend::MiniMaxMusic3(eng) => {
                let p = MiniMaxMusic3Params {
                    prompt: &req.input,
                    lyrics: req.lyrics.as_deref(),
                    duration_seconds: req.duration_seconds.unwrap_or(120.0),
                    steps: req.steps.unwrap_or(self.cfg.default_steps),
                    flow_cfg_scale: req.guidance_scale.unwrap_or(self.cfg.default_guidance),
                    ar_cfg_scale: 1.5,
                    top_k: req.top_k.unwrap_or(50),
                    seed,
                };
                eng.generate(&p)?
            }
            LoadedAudioBackend::StableAudio3(eng) => {
                let p = StableAudio3Params {
                    prompt: &req.input,
                    duration_seconds: req.duration_seconds.unwrap_or(15.0),
                    steps: req.steps.unwrap_or(self.cfg.default_steps),
                    guidance_scale: req.guidance_scale.unwrap_or(self.cfg.default_guidance),
                    seed,
                };
                eng.generate(&p)?
            }
            LoadedAudioBackend::AceMusicFlash(eng) => {
                let use_abc = std::env::var("RAD_ACE_ABC")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true);
                let p = AceMusicFlashParams {
                    prompt: &req.input,
                    lyrics: req.lyrics.as_deref(),
                    duration_seconds: req.duration_seconds,
                    bpm: req.bpm,
                    steps: req.steps.unwrap_or(self.cfg.default_steps),
                    seed,
                    use_abc,
                };
                eng.generate(&p)?
            }
            LoadedAudioBackend::YuE2(eng) => {
                let cot = std::env::var("RAD_YUE2_COT").unwrap_or_else(|_| "full".to_string());
                let cfg_env = std::env::var("RAD_YUE2_CFG")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok());
                let steps = std::env::var("RAD_YUE2_ODE_STEPS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .or(req.steps)
                    .unwrap_or(self.cfg.default_steps);
                let p = YuE2Params {
                    prompt: &req.input,
                    lyrics: req.lyrics.as_deref(),
                    duration_seconds: req.duration_seconds,
                    steps,
                    seed,
                    cot: cot.as_str(),
                    cfg_scale: req.guidance_scale.or(cfg_env),
                };
                eng.generate(&p)?
            }
            LoadedAudioBackend::MagentaRealtime3(eng) => {
                let p = MagentaRealtime3Params {
                    prompt: &req.input,
                    duration_seconds: req.duration_seconds.unwrap_or(10.0),
                    guidance_scale: req.guidance_scale.unwrap_or(self.cfg.default_guidance),
                    temperature: req.temperature.unwrap_or(0.9),
                    top_k: req.top_k.unwrap_or(40),
                    seed,
                    reference_audio: req.reference_audio.as_deref(),
                };
                eng.generate(&p)?
            }
            LoadedAudioBackend::Haru4B(eng) => {
                let p = HaruParams {
                    text: &req.input,
                    reference_audio: req.reference_audio.as_deref(),
                    guidance_scale: req.guidance_scale.unwrap_or(self.cfg.default_guidance),
                    temperature: req.temperature.unwrap_or(0.8),
                    max_frames: self.cfg.max_frames,
                    seed,
                };
                eng.synthesize(&p)?
            }
            LoadedAudioBackend::SophonRealtime2(eng) => {
                let p = SophonParams {
                    text: &req.input,
                    voice: req.voice.as_deref(),
                    language: req.language.as_deref(),
                    reference_audio: req.reference_audio.as_deref(),
                    reference_sample_rate: req.reference_sample_rate,
                    speed: req.speed.unwrap_or(1.0),
                    temperature: req.temperature.unwrap_or(0.85),
                    top_k: req.top_k.unwrap_or(50),
                    max_frames: self.cfg.max_frames,
                    seed,
                };
                eng.synthesize(&p)?
            }
            LoadedAudioBackend::FishRealtime1Mini(eng) => {
                let _ = eng.step_audio_think(
                    req.reference_audio.as_deref().unwrap_or(&[]),
                    req.reference_sample_rate.unwrap_or(16000),
                    Some(&req.input),
                    24,
                )?;
                (vec![0.0f32; 2400], 1)
            }
        };
        let speed = req.speed.unwrap_or(1.0).clamp(0.5, 2.0);
        if (speed - 1.0).abs() > 1e-3 && self.cfg.modality == AudioModality::Speech {
            let eff_sr = ((self.cfg.sample_rate as f32) * speed).round().max(8000.0) as u32;
            samples = resample_linear(&samples, self.cfg.channels, eff_sr, self.cfg.sample_rate);
        }
        let ch = self.cfg.channels.max(1) as usize;
        let duration_seconds = (samples.len() / ch) as f64 / (self.cfg.sample_rate as f64);
        let encoded = encode_audio(&samples, self.cfg.sample_rate, self.cfg.channels, req.format);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rtf = if duration_seconds > 1e-6 {
            (elapsed_ms / 1000.0) / duration_seconds
        } else {
            0.0
        };
        Ok(AudioResult {
            encoded,
            sample_rate: self.cfg.sample_rate,
            channels: self.cfg.channels,
            duration_seconds,
            frames,
            elapsed_ms,
            rtf,
            format: req.format,
            arch: self.cfg.arch,
        })
    }

    pub fn supports_native_realtime(&self) -> bool {
        matches!(
            self.backend,
            LoadedAudioBackend::Haru4B(_)
                | LoadedAudioBackend::SophonRealtime2(_)
                | LoadedAudioBackend::FishRealtime1Mini(_)
                | LoadedAudioBackend::MagentaRealtime3(_)
        )
    }

    pub fn reset_realtime_session(&self) {
        match self.backend {
            LoadedAudioBackend::Haru4B(ref eng) => eng.reset_session(),
            LoadedAudioBackend::FishRealtime1Mini(ref eng) => eng.reset_session(),
            _ => {}
        }
    }

    pub fn step_realtime_pcm(
        &self,
        pcm_i16: &[i16],
        sample_rate: u32,
        prompt: Option<&str>,
        voice: Option<&str>,
        seed: u64,
    ) -> Result<(Vec<i16>, u32, String)> {
        let user_f32: Vec<f32> = pcm_i16.iter().map(|&s| (s as f32) / 32768.0).collect();
        let (out_f32, out_sr, text) = match &self.backend {
            LoadedAudioBackend::Haru4B(eng) => {
                if user_f32.is_empty() {
                    if let Some(txt) = prompt.filter(|s| !s.trim().is_empty()) {
                        let p = HaruParams {
                            text: txt,
                            reference_audio: None,
                            guidance_scale: eng.cfg.default_guidance,
                            temperature: 0.7,
                            max_frames: 36,
                            seed,
                        };
                        let (pcm, _) = eng.synthesize(&p)?;
                        (pcm, 24000u32, txt.to_string())
                    } else {
                        (Vec::new(), 24000u32, String::new())
                    }
                } else {
                    let pcm_24k = if sample_rate != 24000 && sample_rate > 0 {
                        resample_linear(&user_f32, 1, sample_rate, 24000)
                    } else {
                        user_f32
                    };
                    let (pcm, delta) = eng.step_duplex_frame(&pcm_24k, prompt, seed)?;
                    (pcm, 24000u32, delta)
                }
            }
            LoadedAudioBackend::SophonRealtime2(eng) => {
                if user_f32.is_empty() {
                    if let Some(txt) = prompt.filter(|s| !s.trim().is_empty()) {
                        let pcm = eng.synthesize_text(txt, voice, None, seed)?;
                        (pcm, eng.cfg.sample_rate, txt.to_string())
                    } else {
                        (Vec::new(), eng.cfg.sample_rate, String::new())
                    }
                } else {
                    let (pcm, reply) = eng.step_duplex_turn(&user_f32, sample_rate, prompt, voice, seed)?;
                    (pcm, eng.cfg.sample_rate, reply)
                }
            }
            LoadedAudioBackend::FishRealtime1Mini(eng) => {
                let reply = eng.step_audio_think(&user_f32, sample_rate, prompt, 32)?;
                (Vec::new(), eng.cfg.sample_rate, reply)
            }
            LoadedAudioBackend::MagentaRealtime3(eng) => {
                let style = prompt.unwrap_or("ambient realtime electronic groove");
                let ref_a = if user_f32.is_empty() { None } else { Some(user_f32.as_slice()) };
                let pcm = eng.step_realtime_chunk(style, ref_a, seed)?;
                (pcm, eng.cfg.sample_rate, style.to_string())
            }
            _ => {
                let txt = prompt.unwrap_or("").trim();
                if txt.is_empty() {
                    return Ok((Vec::new(), self.cfg.sample_rate, String::new()));
                }
                let req = AudioRequest {
                    input: txt.to_string(),
                    voice: voice.map(|v| v.to_string()),
                    format: AudioFormat::Pcm16,
                    seed: Some(seed),
                    ..Default::default()
                };
                let res = self.generate(&req)?;
                let mut i16_out = Vec::with_capacity(res.encoded.len() / 2);
                for ch in res.encoded.chunks_exact(2) {
                    i16_out.push(i16::from_le_bytes([ch[0], ch[1]]));
                }
                return Ok((i16_out, res.sample_rate, txt.to_string()));
            }
        };
        let out_i16: Vec<i16> = out_f32
            .iter()
            .map(|&v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        Ok((out_i16, out_sr, text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{apply_snake_beta, fold_weight_norm};
    use crate::music::{pingpong_step, rectified_flow_sigmas};
    use crate::tts::split_cjk_chars;
    use crate::wav::{decode_wav_f32, encode_wav_pcm16, stitch_chunks_hann};

    #[test]
    fn wav_roundtrip_and_hann_stitch() {
        let samples: Vec<f32> = (0..480).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let wav = encode_wav_pcm16(&samples, 24000, 1);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let (dec, sr, ch) = decode_wav_f32(&wav).unwrap();
        assert_eq!(sr, 24000);
        assert_eq!(ch, 1);
        assert_eq!(dec.len(), samples.len());
        for (a, b) in samples.iter().zip(dec.iter()) {
            assert!((a - b).abs() < 2e-4);
        }
        let stitched = stitch_chunks_hann(&[vec![1.0; 100], vec![1.0; 100]], 20, 1);
        assert_eq!(stitched.len(), 180);
        assert!((stitched[90] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn snake_weight_norm_pingpong_and_cjk() {
        let mut x = vec![0.5f32, -0.5f32];
        apply_snake_beta(&mut x, 1, 2, &[1.0, 2.0], &[1.0, 0.5]);
        assert!(x[0] > 0.5 && x[1] > -0.5);
        let folded = fold_weight_norm(&[2.0], &[3.0, 4.0], 1);
        assert!((folded[0] - 1.2).abs() < 1e-5 && (folded[1] - 1.6).abs() < 1e-5);
        let sigs = rectified_flow_sigmas(8, 3.0);
        assert_eq!(sigs.len(), 9);
        assert!((sigs[0] - 1.0).abs() < 1e-6 && sigs[8] == 0.0);
        let mut lat = vec![1.0f32; 8];
        pingpong_step(&mut lat, &[0.25; 8], 0.5, 0.0, 7);
        assert!((lat[0] - 0.25).abs() < 1e-6);
        let parts = split_cjk_chars("Hello世界!");
        assert_eq!(parts, vec!["Hello", "世", "界", "!"]);
    }

    #[test]
    fn arch_configs_cover_all_15_models() {
        let all = [
            AudioArch::LibraTts, AudioArch::Qwen3Tts, AudioArch::VoxCpm2, AudioArch::FishDrama3,
            AudioArch::Kokoro82M, AudioArch::OmniVoice, AudioArch::Chatterbox, AudioArch::VibeVoice,
            AudioArch::YuE2, AudioArch::MiniMaxMusic3, AudioArch::StableAudio3, AudioArch::MagentaRealtime2,
            AudioArch::AceStep15, AudioArch::AceMusicFlash, AudioArch::HeartMuLa, AudioArch::DiffRhythm2,
            AudioArch::MagentaRealtime3, AudioArch::Haru4B, AudioArch::SophonRealtime2,
        ];
        for a in all {
            let c = AudioConfig::for_arch(a);
            assert!(c.sample_rate >= 24000);
            assert!(!c.arch_name().is_empty());
        }
        let vox = AudioConfig::for_arch(AudioArch::VoxCpm2);
        assert_eq!(vox.sample_rate, 48000);
        assert_eq!(vox.patch_size, 4);
        assert_eq!(vox.latent_dim, 64);
        assert_eq!(vox.default_steps, 10);
        let m3 = AudioConfig::for_arch(AudioArch::MiniMaxMusic3);
        assert_eq!(m3.sample_rate, 44100);
        assert_eq!(m3.channels, 2);
        assert_eq!(m3.default_steps, 30);
        assert!((m3.default_guidance - 1.7).abs() < 1e-5);
        let cap = crate::minimax_music3::clean_caption("## **Dark Trap**\n- <|bpm 148|>\n---\n*Heavy 808*");
        assert!(cap.contains("Dark Trap"));
        assert!(cap.contains("bpm is 148"));
        assert!(cap.contains("Heavy 808"));
        let lyr = crate::minimax_music3::normalize_lyrics("[Verse 1]\nRise from the ashes\n[Chorus]\nChosen one");
        assert!(lyr.starts_with("[start]\n[verse 1]\nRise from the ashes\n[chorus]\nChosen one"));
        let full = crate::minimax_music3::build_prompt_text("Trap beat", "[Verse]\nGo");
        assert!(full.starts_with("<|im_start|><|caption_start|>"));
        assert!(full.ends_with("<|lyrics_end|><|im_end|><|audio_start|>"));
        let sa3 = AudioConfig::for_arch(AudioArch::StableAudio3);
        assert_eq!(sa3.sample_rate, 44100);
        assert_eq!(sa3.channels, 2);
        assert_eq!(sa3.latent_dim, 256);
        assert_eq!(sa3.default_steps, 8);
        let q3 = AudioConfig::for_arch(AudioArch::Qwen3Tts);
        assert_eq!(q3.sample_rate, 24000);
        assert_eq!(q3.num_codebooks, 16);
        assert_eq!(q3.num_layers, 28);
        assert_eq!(q3.voices.get("vivian").copied(), Some(3065));
        assert_eq!(q3.voices.get("ryan").copied(), Some(3061));
        assert_eq!(q3.languages.get("en").copied(), Some(2050));
    }
}
